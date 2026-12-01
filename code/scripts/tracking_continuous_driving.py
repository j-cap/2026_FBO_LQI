"""Offline continuous-driving campaign. See docs/tracking_continuous_driving.md."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from copy import deepcopy
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import time

for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[variable] = '1'
ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import scipy

from src.tracking_context import stable_minimum
from src.tracking_continuous_reference import (METHODS, MODES, calibrate, context_schedule,
    gain_schedule, geometry_audit, make_reference)
from src.tracking_continuous_simulation import resolved_rollout, window_metrics
from src.tracking_continuous_report import write_report
from src.tracking_task import measurement_noise

CONFIG = ROOT / 'config/runs/tracking_continuous_driving.json'
WORKER = None


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    temporary.replace(path)


def digest(path):
    body = Path(path).read_bytes()
    if Path(path).suffix != '.npz':
        body = body.replace(b'\r\n', b'\n')
    return hashlib.sha256(body).hexdigest()


def body_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def arrays_hash(arrays):
    h = hashlib.sha256()
    for key, value in sorted(arrays.items()):
        value = np.asarray(value)
        dtype = '<f8' if value.dtype.kind == 'f' else ('u1' if value.dtype.kind == 'b' else '<i8')
        value = np.ascontiguousarray(value, dtype=dtype)
        h.update(json.dumps([key, value.shape, dtype]).encode()); h.update(value.tobytes())
    return h.hexdigest()


def atomic_npz(path, arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.npz.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def seed_for(*parts):
    return int.from_bytes(hashlib.sha256('|'.join(map(str, parts)).encode()).digest()[:4], 'little')


def archive_catalogues(cfg):
    """Audit all paid histories and export final incumbents, without validation J."""
    manifests, inputs, catalogues, seen_noise = {}, {}, {}, set()
    common = None
    for group, spec in cfg['sources'].items():
        out = ROOT/'results'/spec['tag']
        path = out/'run_manifest.json'
        if digest(path) != spec['manifest_sha256']:
            raise RuntimeError('Frozen source manifest differs: '+str(path))
        manifest = read(path)
        core = {k: v for k, v in manifest.items() if k not in ('signature', 'git_head', 'runtime')}
        signature = hashlib.sha256(json.dumps(core, sort_keys=True).encode()).hexdigest()
        if signature != spec['signature'] or manifest['signature'] != signature:
            raise RuntimeError('Source study signature differs.')
        if read(out/'completion.json')['signature'] != signature:
            raise RuntimeError('Source study is not complete.')
        for item in (path, out/'completion.json'):
            inputs[item.relative_to(REPO).as_posix()] = digest(item)
        identity = {k: manifest[k] for k in ('physics', 'clients', 'pool')}
        identity['metadata'] = manifest['configuration']['context_metadata']
        if common is not None and common != identity:
            raise RuntimeError('The source studies do not share physics, pool and contexts.')
        common = identity
        contexts = [r['id'] for r in identity['metadata']]
        pool = identity['pool']
        if (len(identity['clients']) != 9 or len(contexts) != 18 or len(pool) != 1292
                or [j['seed'] for j in manifest['jobs']] != list(range(10100, 10110))):
            raise RuntimeError('Source cohort differs from the frozen design.')
        seen_noise.update(manifest['validation_seeds'])
        seen_noise.update(identity['physics']['calibration_seeds']+identity['physics']['validation_seeds'])
        letters = ('A', 'B') if group == 'ab' else ('D', 'E')
        for job in manifest['jobs']:
            seed = job['seed']
            run = out/('runs' if group == 'ab' else 'runs/k1')/f'{seed}.json'
            actual_hash = digest(run)
            if actual_hash != spec['run_sha256'][str(seed)]:
                raise RuntimeError('Pinned source run differs: '+str(run))
            inputs[run.relative_to(REPO).as_posix()] = actual_hash
            data = read(run)
            if (data['signature'] != signature or data['clients'] != identity['clients']
                    or data['state']['round'] != 100 or any(data[k] != v for k, v in job.items())):
                raise RuntimeError('Source run identity or completion differs.')
            for letter in letters:
                method = METHODS[letter]
                if manifest['configuration']['bonus_by_method'][method] != .5:
                    raise RuntimeError('Every deployed catalogue must come from beta=0.5.')
                arm = data['state']['methods'][method]
                snapshot = arm['snapshots']['900']
                if snapshot['round'] != 100 or snapshot['queries_per_client'] != [100]*9:
                    raise RuntimeError('Deployment requires the 100-test paid snapshot.')
                if len(arm['events']) != 900 or len(arm['histories']) != 9:
                    raise RuntimeError('Paid history lengths differ.')
                for client, history in enumerate(arm['histories']):
                    key = f'{seed}/{client}'
                    catalogues.setdefault(key, {})
                    events = [e for e in arm['events'] if e['client'] == client]
                    if len(history) != 100 or [e['local_evaluation'] for e in events] != list(range(1, 101)):
                        raise RuntimeError('Paid query sequence differs.')
                    for observation, event in zip(history, events):
                        if any(observation[k] != event[k] for k in ('action', 'eligible', 'J', 'complete', 'feasible', 'integration_resolved')):
                            raise RuntimeError('Paid event and observation disagree.')
                        ci, gi = divmod(event['action'], len(pool))
                        if event['context'] != contexts[ci] or event['candidate'] != pool[gi]['id']:
                            raise RuntimeError('Paid action coordinates disagree.')
                        if event['eligible'] != bool(event['complete'] and event['feasible'] and event['integration_resolved']):
                            raise RuntimeError('Paid eligibility differs.')
                        seen_noise.add(event['noise_seed'])
                    rows = []
                    for ci, context in enumerate(contexts):
                        eligible = [e for e in events if e['context'] == context and e['eligible']]
                        best = eligible[stable_minimum([e['J'] for e in eligible], [e['candidate'] for e in eligible])] if eligible else None
                        candidate = best['candidate'] if best else None
                        if snapshot['recommendations'][client][ci] != candidate:
                            raise RuntimeError('Saved incumbent is not the eligible paid minimum.')
                        rows.append(dict(context=context, candidate=candidate,
                            gains=pool[best['action'] % len(pool)]['gains'] if best else None,
                            paid_query=best['local_evaluation'] if best else None,
                            source_group=group, beta_bo=.5))
                    catalogues[key][letter] = rows
        manifests[group] = manifest
    if len(catalogues) != 90 or any(set(c) != set(METHODS) for c in catalogues.values()):
        raise RuntimeError('Exactly 90 four-method catalogue sets are required.')
    for name in ('code/src/tracking_task.py', 'code/src/tracking_reference/cfl_dynamics.py',
                 'code/src/tracking_reference/cfl_trajectories.py', 'code/src/tracking_reference/cfl_controller.py'):
        expected = manifests['ab']['source_hashes'][name]
        if digest(REPO/name) != expected:
            raise RuntimeError('Frozen physics implementation changed: '+name)
    return common, catalogues, inputs, seen_noise


def setup(path=CONFIG, smoke=False):
    cfg = read(path)
    if (Path(cfg['tag']).name != cfg['tag'] or not cfg['tag'].startswith('tracking_continuous_driving_')
            or cfg['catalogue_queries'] != 100 or cfg['duration_s'] != 180.
            or cfg['preview_s'] != 5. or cfg['context_update_s'] != .5 or cfg['gain_tau_s'] != .5
            or cfg['routes'] != ['road_bends', 'road_lane_changes'] or cfg['noise_repeats'] != 2
            or cfg['fixed_context'] != 's24_f0.3' or cfg['bootstrap_repeats'] < 1):
        raise ValueError('This protocol fixes the 100-test catalogues and 180-second seven-mode replay.')
    common, catalogues, inputs, old_noise = archive_catalogues(cfg)
    physics, metadata = deepcopy(common['physics']), common['metadata']
    pool_gains = np.asarray([c['gains'] for c in common['pool']])
    gain_bounds = dict(minimum=pool_gains.min(axis=0).tolist(), maximum=pool_gains.max(axis=0).tolist())
    if physics['dt'] != .05 or physics['integration']['substeps'] != [1, 2, 4, 8]:
        raise RuntimeError('Frozen control/integration clocks differ.')
    calibration = calibrate(physics, cfg)
    route_names = ['development'] if smoke else cfg['routes']
    refs = {name: make_reference(name, physics, cfg) for name in route_names}
    geometry = [geometry_audit(r, physics, cfg) for r in refs.values()]
    contexts = {name: context_schedule(r, physics, cfg, metadata, calibration) for name, r in refs.items()}
    assets = {}
    for name, ref in refs.items():
        for field in ('t', 'v', 'kappa', 'r', 'pose', 'ay_ref'):
            assets[f'{name}_{field}'] = ref[field]
        for field, value in contexts[name].items():
            assets[f'{name}_{field}'] = value
    jobs = []
    for seed in range(10100, 10110):
        for client in range(9):
            for route in route_names:
                for repeat in range(1 if smoke else cfg['noise_repeats']):
                    if smoke and (seed != cfg['development_seed'] or client != cfg['development_client']):
                        continue
                    noise_seed = seed_for(cfg['noise_namespace'], seed, client, route, repeat)
                    jobs.append(dict(seed=seed, client=client, route=route, repeat=repeat, noise_seed=noise_seed))
    noise = [j['noise_seed'] for j in jobs]
    if len(set(noise)) != len(jobs) or set(noise) & old_noise:
        raise RuntimeError('Fresh driving noise seeds overlap archived observations or each other.')
    sources = [Path(__file__), Path(path), ROOT/'src/tracking_continuous_reference.py',
               ROOT/'src/tracking_continuous_simulation.py', ROOT/'src/tracking_continuous_report.py',
               ROOT/'src/tracking_task.py', ROOT/'src/tracking_context.py']
    source_hashes = {p.relative_to(REPO).as_posix(): digest(p) for p in sources}
    spec = dict(protocol='continuous_driving_v1', mode='development' if smoke else 'main',
        configuration=cfg, physics=physics, clients=common['clients'], context_metadata=metadata,
        gain_bounds=gain_bounds,
        modes=MODES, jobs=jobs, catalogue_sha256=body_hash(catalogues),
        reference_arrays_sha256=arrays_hash(assets), source_inputs=inputs, source_hashes=source_hashes,
        calibration=calibration, geometry=geometry,
        learning_during_driving=False, held_out_selection=False,
        claim='Frozen-controller deployment on synthetic road-like references; no continuous optimum or hardware claim.',
        initial_state='One on-reference initialization per route; zero applied steering; scheduled gains start at factory.',
        estimator='Planned current speed and 5 s preview RMS(qdot)/(2 pi RMS(q)), q=v_ref^2*kappa_ref; reference-only calibration.',
        scheduler='Speed/log-frequency corner weights; linear physical gains; missing corners use factory; per-tick first-order gain filter.',
        fixed_baselines='Paid incumbent at 24 m/s and 0.3 Hz; factory if absent; not an optimal constant controller.',
        statistical_unit='Programme: average clients, routes and noise repeats before paired bootstrap.',
        representative_rule='Seed 10100, client 0, repeat 0 for each route, chosen before deployment results.')
    return dict(cfg=cfg, signature=body_hash(spec), spec=spec, physics=physics, metadata=metadata,
                clients=common['clients'], catalogues=catalogues, refs=refs, contexts=contexts,
                assets=assets, jobs=jobs, smoke=smoke,
                out=ROOT/'results'/(cfg['tag']+('_development' if smoke else '')))


def job_key(job):
    return f'{job["seed"]}_{job["client"]:02d}_{job["route"]}_{job["repeat"]}'


def representative(job):
    return job['seed'] == 10100 and job['client'] == 0 and job['repeat'] == 0


def run_path(state, job):
    return state['out']/'runs'/(job_key(job)+'.json')


def initialize(state):
    out = state['out']
    manifest_path = out/'run_manifest.json'
    if manifest_path.exists():
        manifest = read(manifest_path)
        if manifest['signature'] != state['signature']:
            raise RuntimeError('Inputs/code/configuration changed. Preserve existing results and use a new result tag.')
        if digest(out/'catalogues.json') != manifest['catalogue_file_sha256'] or digest(out/'references.npz') != manifest['reference_file_sha256']:
            raise RuntimeError('Saved deployment inputs changed.')
    else:
        save(out/'catalogues.json', state['catalogues'])
        atomic_npz(out/'references.npz', state['assets'])
        save(manifest_path, dict(signature=state['signature'], **state['spec'],
            catalogue_file_sha256=digest(out/'catalogues.json'), reference_file_sha256=digest(out/'references.npz'),
            git_head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip(),
            runtime=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, platform=platform.platform())))


def preflight(state):
    initialize(state)
    factory = np.asarray(state['physics']['gains']['nominal'])
    lower, upper = [np.asarray(state['spec']['gain_bounds'][k]) for k in ('minimum', 'maximum')]
    missing = {letter: sum(row['candidate'] is None for c in state['catalogues'].values() for row in c[letter]) for letter in METHODS}
    # Check every schedule without simulating any vehicle or using an outcome.
    max_step = 0.
    for context in state['contexts'].values():
        if not (np.all(context['weights'] >= 0) and np.allclose(context['weights'].sum(axis=1), 1., atol=1e-14)):
            raise RuntimeError('Interpolation weights are not convex.')
    for catalogue in state['catalogues'].values():
        for context in state['contexts'].values():
            scheduled = gain_schedule(catalogue, context, state['physics'], state['cfg'], state['metadata'])
            if (not np.isfinite(scheduled['gains']).all() or np.any(scheduled['gains'] < lower-1e-12)
                    or np.any(scheduled['gains'] > upper+1e-12)):
                raise RuntimeError('Invalid physical gain schedule.')
            max_step = max(max_step, float(np.max(abs(np.diff(scheduled['gains'], axis=0))/factory)))
    result = dict(signature=state['signature'], passed=True, catalogue_sets=90, methods=4,
        missing_paid_corners=missing, jobs=len(state['jobs']), logical_drives=len(state['jobs'])*len(MODES),
        maximum_gain_step_in_factory_units=max_step, calibration=state['spec']['calibration'],
        geometry=state['spec']['geometry'], new_vehicle_rollouts=0, validation_labels_used=0,
        context_diagnostics={name: dict(hold_fraction=float(c['context'][:, 4].mean()),
            frequency_projection_fraction=float(c['context'][:, 5].mean()),
            speed_projection_fraction=float(c['context'][:, 6].mean()),
            frequency_min=float(c['context'][:, 1].min()), frequency_max=float(c['context'][:, 1].max()))
            for name, c in state['contexts'].items()})
    save(state['out']/'preflight.json', result)
    print(f'Preflight passed: {len(state["jobs"])} paired cases, {result["logical_drives"]} logical drives. Missing paid corners: {missing}.', flush=True)
    return result


def worker_payload(state):
    # No archived costs, histories, source runs, surrogates or validation labels.
    return {k: state[k] for k in ('signature', 'cfg', 'physics', 'clients', 'metadata',
        'catalogues', 'refs', 'contexts', 'out')}


def init_worker(state):
    global WORKER
    WORKER = state
    if multiprocessing.current_process().name != 'MainProcess':
        # Parent handles Ctrl+C; active cases can finish their atomic checkpoint.
        signal.signal(signal.SIGINT, signal.SIG_IGN)


def validate_result(state, job, result):
    if body_hash({k: v for k, v in result.items() if k != 'result_sha256'}) != result.get('result_sha256'):
        raise RuntimeError('Driving checkpoint contents changed.')
    if (result.get('signature') != state['signature'] or result.get('job') != job
            or [r['candidate'] for r in result['outcomes']] != MODES):
        raise RuntimeError('Driving result identity or mode ordering differs: '+job_key(job))
    ref = state['refs'][job['route']]
    noise = measurement_noise(state['physics'], ref['id'], job['noise_seed'], ref['drive_steps'])
    if hashlib.sha256(np.ascontiguousarray(noise, dtype='<f8').tobytes()).hexdigest() != result['noise_sha256']:
        raise RuntimeError('Saved driving noise differs from the paired noise stream.')
    for row in result['outcomes']:
        if (row['noise_seed'] != job['noise_seed'] or row['substeps'] not in state['physics']['integration']['substeps'][1:]
                or row['eligible'] != bool(row['complete'] and row['feasible'] and row['integration_resolved'])
                or (not row['complete'] and row['J'] is not None)
                or (row['complete'] and (row['J'] is None or not np.isfinite(row['J'])))):
            raise RuntimeError('Invalid driving result or failure denominator.')
    if representative(job):
        path = state['out']/result['trace_file']
        if not path.exists() or digest(path) != result['trace_sha256']:
            raise RuntimeError('A preselected representative trace is missing or changed.')


def live_worker(job):
    state = WORKER
    started = time.perf_counter()
    ref = state['refs'][job['route']]
    context = state['contexts'][job['route']]
    gains = gain_schedule(state['catalogues'][f'{job["seed"]}/{job["client"]}'], context,
                          state['physics'], state['cfg'], state['metadata'])
    outcomes, trace = resolved_rollout(state['clients'][job['client']]['params'], ref, gains, state['physics'], job['noise_seed'])
    result = dict(signature=state['signature'], job=job, outcomes=outcomes,
        windows=window_metrics(ref, trace, state['physics'], state['cfg']),
        noise_sha256=trace['noise_sha256'], elapsed_seconds=time.perf_counter()-started)
    if representative(job):
        relative = 'traces/'+job_key(job)+'.npz'
        trace.pop('noise_sha256')
        atomic_npz(state['out']/relative, trace | gains)
        result.update(trace_file=relative, trace_sha256=digest(state['out']/relative))
    result['result_sha256'] = body_hash(result)
    save(run_path(state, job), result)
    return job_key(job), result['elapsed_seconds']


def completed(state, require_all=False):
    initialize(state)
    results, missing = [], []
    expected = {run_path(state, j).name for j in state['jobs']}
    extra = {p.name for p in (state['out']/'runs').glob('*.json')}-expected
    if extra:
        raise RuntimeError('Unexpected cases in result directory: '+str(sorted(extra)))
    for job in state['jobs']:
        path = run_path(state, job)
        if not path.exists():
            missing.append(job); continue
        result = read(path)
        validate_result(state, job, result)
        results.append(result)
    if require_all and missing:
        raise RuntimeError(f'{len(missing)} of {len(state["jobs"])} cases are missing; resume the run first.')
    return results, missing


def run(state, workers, limit=None):
    # Cheap resume checks do not regenerate or re-simulate completed cases.
    preflight_path = state['out']/'preflight.json'
    if not preflight_path.exists() or read(preflight_path).get('signature') != state['signature']:
        preflight(state)
    results, pending = completed(state)
    selected = pending if limit is None else pending[:limit]
    print(f'{len(results)}/{len(state["jobs"])} cases already complete; {len(selected)} to run with {workers} workers.', flush=True)
    started = time.perf_counter()
    if workers == 1:
        init_worker(worker_payload(state))
        for i, job in enumerate(selected, 1):
            key, elapsed = live_worker(job)
            print(f'{i}/{len(selected)} saved {key} ({elapsed:.1f} s)', flush=True)
    elif selected:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn'),
                initializer=init_worker, initargs=(worker_payload(state),)) as pool:
            remaining = iter(selected)
            # Bounded submission: interruption never waits for a queued campaign.
            futures = {pool.submit(live_worker, j) for j in list(selected[:workers])}
            for _ in range(min(workers, len(selected))):
                next(remaining)
            i = 0
            try:
                while futures:
                    done, futures = wait(futures, return_when=FIRST_COMPLETED)
                    for future in done:
                        key, elapsed = future.result()
                        i += 1
                        wall = time.perf_counter()-started
                        eta = wall/i*(len(selected)-i)
                        print(f'{i}/{len(selected)} saved {key} ({elapsed:.1f} s); remaining about {eta/60:.1f} min', flush=True)
                        following = next(remaining, None)
                        if following is not None:
                            futures.add(pool.submit(live_worker, following))
            except KeyboardInterrupt:
                print('Stopping after the active cases finish; saved cases will be reused on resume.', flush=True)
                for future in futures:
                    future.cancel()
                raise
    results, pending = completed(state)
    print(f'{len(results)}/{len(state["jobs"])} cases complete.', flush=True)
    if not pending:
        analyze(state, results)


def analyze(state, results=None):
    if results is None:
        results, _ = completed(state, require_all=True)
    write_report(state['out'], read(state['out']/'run_manifest.json'), results, state['refs'], state['contexts'])
    files = sorted(p for p in state['out'].rglob('*') if p.is_file()
                   and p.name not in ('completion.json', 'verification.json') and not p.name.endswith('.tmp'))
    save(state['out']/'verification.json', dict(signature=state['signature'],
        complete_cases=len(results), logical_drives=len(results)*len(MODES),
        all_case_fingerprints_passed=True, files={p.relative_to(state['out']).as_posix(): digest(p) for p in files}))
    save(state['out']/'completion.json', dict(signature=state['signature'], complete_cases=len(results),
        logical_drives=len(results)*len(MODES), report='report.html'))
    print('Report: '+str(state['out']/'report.html'), flush=True)


def collect(state):
    if state['smoke']:
        raise RuntimeError('Collect the main campaign only; development is not confirmatory evidence.')
    analyze(state)
    files = sorted(p for p in state['out'].rglob('*') if p.is_file() and not p.name.endswith('.tmp'))
    # Explicit file allowlist prevents staging unrelated results or old archives.
    relative = [p.relative_to(REPO).as_posix() for p in files]
    for start in range(0, len(relative), 80):
        subprocess.run(['git', 'add', '-f', '--', *relative[start:start+80]], cwd=REPO, check=True)
    print(f'Staged {len(files)} main-campaign files. Commit and push when ready.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['preflight', 'smoke', 'run', 'status', 'analyze', 'collect'])
    parser.add_argument('--config', type=Path, default=CONFIG)
    parser.add_argument('--workers', type=int, default=3, help='Independent paired cases; one BLAS thread per worker.')
    parser.add_argument('--limit', type=int, help='Run at most this many pending main cases, preserving the full protocol.')
    args = parser.parse_args()
    if args.workers < 1 or (args.limit is not None and (args.limit < 1 or args.command != 'run')):
        parser.error('Use workers >= 1; --limit is a positive main-run case count.')
    state = setup(args.config, smoke=args.command == 'smoke')
    if args.command == 'preflight':
        preflight(state)
    elif args.command in ('run', 'smoke'):
        run(state, args.workers, args.limit)
    elif args.command == 'status':
        results, missing = completed(state)
        print(f'{len(results)}/{len(state["jobs"])} paired cases; {len(results)*len(MODES)}/{len(state["jobs"])*len(MODES)} logical drives.')
        if missing:
            print('Next pending case: '+job_key(missing[0]))
    elif args.command == 'analyze':
        analyze(state)
    else:
        collect(state)


if __name__ == '__main__':
    multiprocessing.freeze_support()
    main()

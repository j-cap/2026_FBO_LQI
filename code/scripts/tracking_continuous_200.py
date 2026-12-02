"""Matched road deployment of saved 200-test controllers; no new BO."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from copy import deepcopy
import hashlib
import json
import multiprocessing
from pathlib import Path
import signal
import subprocess
import time

import tracking_continuous_driving as base  # Sets one BLAS thread before NumPy.
import numpy as np

from src.tracking_context import stable_minimum
from src.tracking_continuous_reference import METHODS, gain_schedule, make_reference, geometry_audit
from src import tracking_continuous_200 as simulation
from src.tracking_continuous_200 import MODES, NEW_MODES, OLD_MODES, TRACE_FIELDS, GAIN_FIELDS
from src.tracking_continuous_200_report import write_report

ROOT, REPO = base.ROOT, base.REPO
CONFIG = ROOT / 'config/runs/tracking_continuous_200.json'
read, save, digest, body_hash = base.read, base.save, base.digest, base.body_hash
job_key, run_path, representative = base.job_key, base.run_path, base.representative
WORKER = None
SOURCE_NAMES = ['factory', 'A_scheduled', 'B_scheduled', 'D_scheduled', 'E_scheduled']
SOURCE_TO_MODE = dict(zip(SOURCE_NAMES, OLD_MODES))


def manifest_at(spec, driving=False):
    out = ROOT / 'results' / spec['tag']
    path = out / 'run_manifest.json'
    if digest(path) != spec['manifest_sha256']:
        raise RuntimeError('Pinned source manifest changed: ' + str(path))
    manifest = read(path)
    excluded = {'signature', 'git_head', 'runtime'}
    if driving:
        excluded |= {'catalogue_file_sha256', 'reference_file_sha256'}
    core = {k: v for k, v in manifest.items() if k not in excluded}
    signature = body_hash(core) if driving else hashlib.sha256(json.dumps(core, sort_keys=True).encode()).hexdigest()
    if manifest['signature'] != spec['signature'] or signature != spec['signature']:
        raise RuntimeError('Source study signature differs.')
    if read(out / 'completion.json')['signature'] != signature:
        raise RuntimeError('A verified complete source study is required.')
    return out, manifest


def archive_catalogues(cfg):
    out, manifest = manifest_at(cfg['source_bo'])
    verification = read(out / 'verification.json')
    if (verification['signature'] != manifest['signature'] or not verification['all_new_decisions_and_packets_replayed']
            or not verification['all_prefixes_unchanged'] or verification['total_paid_requests'] != 72000):
        raise RuntimeError('The 200-test decision/packet verification must be complete.')
    if (len(manifest['clients']) != 9 or len(manifest['pool']) != 1292
            or len(manifest['configuration']['context_metadata']) != 18
            or manifest['configuration']['bonus_by_method'] != {m: .5 for m in METHODS.values()}
            or [j['seed'] for j in manifest['jobs']] != list(range(10100, 10110))):
        raise RuntimeError('The frozen common-bonus 200-test cohort differs.')
    inputs = {p.relative_to(REPO).as_posix(): digest(p) for p in
              [out / 'run_manifest.json', out / 'completion.json', out / 'verification.json']}
    pool, metadata = manifest['pool'], manifest['configuration']['context_metadata']
    contexts = [r['id'] for r in metadata]
    catalogues, seen_noise = {}, set(manifest['validation_seeds'])
    seen_noise.update(manifest['physics']['calibration_seeds'] + manifest['physics']['validation_seeds'])
    for job in manifest['jobs']:
        path = out / 'runs' / f'{job["seed"]}.json'
        if digest(path) != cfg['source_bo']['run_sha256'][str(job['seed'])]:
            raise RuntimeError('Pinned 200-test paid run changed: ' + str(path))
        inputs[path.relative_to(REPO).as_posix()] = digest(path)
        result = read(path)
        if (result['signature'] != manifest['signature'] or result['state']['round'] != 200
                or result['clients'] != manifest['clients'] or any(result[k] != v for k, v in job.items())):
            raise RuntimeError('A paid 200-test programme is incomplete or mismatched.')
        for letter, method in METHODS.items():
            data = result['state']['methods'][method]
            snapshot = data['snapshots']['1800']
            if (snapshot['round'] != 200 or snapshot['queries_per_client'] != [200] * 9
                    or len(data['events']) != 1800 or len(data['histories']) != 9):
                raise RuntimeError('The 200-test paid snapshot is required.')
            for i, history in enumerate(data['histories']):
                events = data['events'][i::9]
                if len(history) != 200 or [e['local_evaluation'] for e in events] != list(range(1, 201)):
                    raise RuntimeError('Paid client history is incomplete.')
                for observation, event in zip(history, events):
                    if any(observation[k] != event[k] for k in ('action', 'eligible', 'J', 'complete', 'feasible', 'integration_resolved')):
                        raise RuntimeError('Paid event and observation differ.')
                    ci, gi = divmod(event['action'], len(pool))
                    if event['client'] != i or event['context'] != contexts[ci] or event['candidate'] != pool[gi]['id']:
                        raise RuntimeError('Paid gain/context coordinates differ.')
                    if event['eligible'] != bool(event['complete'] and event['feasible'] and event['integration_resolved']):
                        raise RuntimeError('Paid eligibility differs.')
                    seen_noise.add(event['noise_seed'])
                rows = []
                for ci, context in enumerate(contexts):
                    eligible = [e for e in events if e['context'] == context and e['eligible']]
                    best = eligible[stable_minimum([e['J'] for e in eligible], [e['candidate'] for e in eligible])] if eligible else None
                    if snapshot['recommendations'][i][ci] != (best['candidate'] if best else None):
                        raise RuntimeError('Saved incumbent is not the eligible paid minimum.')
                    rows.append(dict(context=context, candidate=best['candidate'] if best else None,
                        gains=pool[best['action'] % len(pool)]['gains'] if best else None,
                        paid_query=best['local_evaluation'] if best else None, source_group='paid_200', beta_bo=.5))
                catalogues.setdefault(f'{job["seed"]}/{i}', {})[letter] = rows
    if len(catalogues) != 90 or any(set(c) != set(METHODS) for c in catalogues.values()):
        raise RuntimeError('Exactly 90 four-method catalogue sets are required.')
    return manifest, catalogues, inputs, seen_noise


def setup(path=CONFIG, smoke=False):
    cfg = read(path)
    if (Path(cfg['tag']).name != cfg['tag'] or not cfg['tag'].startswith('tracking_continuous_200_')
            or cfg['catalogue_queries'] != 200 or cfg['bootstrap_confidence'] != .95
            or cfg['bootstrap_repeats'] < 1 or cfg['cohorts'] != ['common_completed', 'common_eligible']
            or cfg['primary_estimator'] != 'ratio_of_pooled_paired_case_means'
            or cfg['secondary_estimator'] != 'mean_of_programme_percentage_changes'
            or (cfg['smoke_seed'], cfg['smoke_client'], cfg['smoke_repeat']) != (10100, 0, 0)):
        raise ValueError('Frozen 200-test catalogues, paired original roads, and fixed estimators are required.')
    print('Auditing saved catalogues and original road inputs (no simulations).', flush=True)
    bo, catalogues, inputs, old_noise = archive_catalogues(cfg)
    archived_out, archived = manifest_at(cfg['source_driving'], driving=True)
    verified_path = archived_out / 'verification.json'
    if digest(verified_path) != cfg['source_driving']['verification_sha256']:
        raise RuntimeError('The archived deployment file ledger changed.')
    verified = read(verified_path)
    if (verified['signature'] != archived['signature'] or verified['complete_cases'] != 360
            or not verified['all_case_fingerprints_passed'] or archived['mode'] != 'main'
            or archived['configuration']['catalogue_queries'] != 100
            or len(archived['jobs']) != 360 or any(bo[k] != archived[k] for k in ('physics', 'clients'))
            or bo['configuration']['context_metadata'] != archived['context_metadata']):
        raise RuntimeError('The original matched deployment archive differs.')
    for name in ('run_manifest.json', 'completion.json', 'verification.json', 'references.npz'):
        p = archived_out / name
        inputs[p.relative_to(REPO).as_posix()] = digest(p)
    if digest(archived_out / 'references.npz') != archived['reference_file_sha256']:
        raise RuntimeError('The exact archived reference arrays are required.')
    for name, expected in archived['source_hashes'].items():
        if digest(REPO / name) != expected:
            raise RuntimeError('A frozen deployment implementation changed: ' + name)
    for name in ('code/src/tracking_reference/cfl_dynamics.py', 'code/src/tracking_reference/cfl_trajectories.py',
                 'code/src/tracking_reference/cfl_controller.py'):
        if digest(REPO / name) != bo['source_hashes'][name]:
            raise RuntimeError('The frozen plant/controller implementation changed: ' + name)
    physics, metadata = deepcopy(archived['physics']), deepcopy(archived['context_metadata'])
    driving = deepcopy(archived['configuration'])
    refs = {r: make_reference(r, physics, driving) for r in driving['routes']}
    with np.load(archived_out / 'references.npz', allow_pickle=False) as archive:
        assets = {k: archive[k].copy() for k in archive.files}
    if base.arrays_hash(assets) != archived['reference_arrays_sha256']:
        raise RuntimeError('The reference/context array fingerprint differs.')
    contexts = {}
    for name, ref in refs.items():
        for field in ('t', 'v', 'kappa', 'r', 'pose', 'ay_ref'):
            ref[field] = assets[name + '_' + field].copy()
        contexts[name] = {k[len(name) + 1:]: value.copy() for k, value in assets.items()
                          if k.startswith(name + '_') and k[len(name) + 1:] not in ('t', 'v', 'kappa', 'r', 'pose', 'ay_ref')}
        geometry_audit(ref, physics, driving)
    jobs = [deepcopy(j) for j in archived['jobs'] if not smoke or
            (j['seed'], j['client'], j['repeat']) == (cfg['smoke_seed'], cfg['smoke_client'], cfg['smoke_repeat'])]
    if any(j['noise_seed'] in old_noise for j in jobs):
        raise RuntimeError('An original driving noise seed overlaps a tuning/evaluator seed.')
    archive_hashes = {}
    for j in jobs:
        relative = 'runs/' + job_key(j) + '.json'
        p = archived_out / relative
        expected = verified['files'][relative]
        if digest(p) != expected:
            raise RuntimeError('An archived paired case changed: ' + str(p))
        archive_hashes[job_key(j)] = expected
        inputs[p.relative_to(REPO).as_posix()] = expected
        if representative(j):
            record = read(p)
            trace = archived_out / record['trace_file']
            if digest(trace) != record['trace_sha256']:
                raise RuntimeError('An archived representative trace changed.')
            inputs[trace.relative_to(REPO).as_posix()] = digest(trace)
    files = [Path(__file__), Path(path), ROOT / 'src/tracking_continuous_200.py',
             ROOT / 'src/tracking_continuous_200_report.py']
    hashes = dict(archived['source_hashes'])
    for name in ('code/src/tracking_reference/cfl_dynamics.py', 'code/src/tracking_reference/cfl_trajectories.py',
                 'code/src/tracking_reference/cfl_controller.py'):
        hashes[name] = bo['source_hashes'][name]
    hashes.update({p.relative_to(REPO).as_posix(): digest(p) for p in files})
    gains = np.asarray([c['gains'] for c in bo['pool']])
    spec = dict(protocol='continuous_200_v1', mode='smoke' if smoke else 'main', configuration=cfg,
        driving_configuration=driving, physics=physics, clients=archived['clients'], context_metadata=metadata,
        modes=MODES, new_modes=NEW_MODES, jobs=jobs, catalogue_queries=200,
        source_inputs=inputs, source_hashes=hashes, catalogue_sha256=body_hash(catalogues),
        reference_arrays_sha256=archived['reference_arrays_sha256'], calibration=archived['calibration'],
        geometry=archived['geometry'], gain_bounds=dict(minimum=gains.min(axis=0).tolist(), maximum=gains.max(axis=0).tolist()),
        new_logical_drives=len(jobs) * 4, reused_logical_drives=len(jobs) * 5,
        learning_during_driving=False, held_out_selection=False,
        noise_rule='Same prescribed seeds/generator and exact archived reference/context arrays. Per-runtime noise hashes retained; cross-platform floating-point hash differences are diagnostic.',
        comparison_rule='All catalogues retained. Completed and common-eligible paired cohorts; failures on every case. Programme-cluster bootstrap.',
        representative_rule='Original seed 10100, client 0, repeat 0 on both roads.',
        claim='Empirical deployment of frozen gains under the unchanged common scheduler; no scheduler optimality or stability guarantee.')
    out = ROOT / 'results' / (cfg['tag'] + ('_smoke' if smoke else ''))
    print(f'Input audit passed: {len(jobs)} cases, {len(jobs) * 4} new drives, {len(jobs) * 5} archived drives reused.', flush=True)
    return dict(cfg=cfg, driving=driving, signature=body_hash(spec), spec=spec, physics=physics,
        clients=archived['clients'], metadata=metadata, catalogues=catalogues, refs=refs, contexts=contexts,
        assets=assets, jobs=jobs, out=out, smoke=smoke, archive_dir=archived_out,
        archive_signature=archived['signature'], archive_hashes=archive_hashes)


def initialize(state):
    path = state['out'] / 'run_manifest.json'
    if path.exists():
        saved = read(path)
        excluded = {'signature', 'catalogue_file_sha256', 'reference_file_sha256', 'git_head', 'runtime'}
        core = {k: v for k, v in saved.items() if k not in excluded}
        if saved['signature'] != state['signature'] or body_hash(core) != state['signature']:
            raise RuntimeError('Code or inputs changed; preserve saved results and use a new tag.')
        if digest(state['out'] / 'catalogues.json') != saved['catalogue_file_sha256'] or digest(state['out'] / 'references.npz') != saved['reference_file_sha256']:
            raise RuntimeError('Saved deployment inputs changed.')
    else:
        save(state['out'] / 'catalogues.json', state['catalogues'])
        base.atomic_npz(state['out'] / 'references.npz', state['assets'])
        save(path, dict(signature=state['signature'], **state['spec'],
            catalogue_file_sha256=digest(state['out'] / 'catalogues.json'),
            reference_file_sha256=digest(state['out'] / 'references.npz'),
            git_head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip(),
            runtime=dict(python=base.platform.python_version(), numpy=np.__version__, scipy=base.scipy.__version__, platform=base.platform.platform())))


def verify_inputs(state):
    for key in ('source_inputs', 'source_hashes'):
        for name, expected in state['spec'][key].items():
            if digest(REPO / name) != expected:
                raise RuntimeError('A pinned input or implementation changed: ' + name)


def preflight(state):
    verify_inputs(state)
    initialize(state)
    bounds = state['spec']['gain_bounds']
    for catalogue in state['catalogues'].values():
        for context in state['contexts'].values():
            if not np.allclose(context['weights'].sum(axis=1), 1., atol=1e-14) or np.any(context['weights'] < 0):
                raise RuntimeError('Invalid archived context interpolation weights.')
            schedule = gain_schedule(catalogue, context, state['physics'], state['driving'], state['metadata'])
            gains = schedule['gains'][:, simulation.SCHEDULED_INDICES]
            if not np.isfinite(gains).all() or np.any(gains < np.asarray(bounds['minimum']) - 1e-12) or np.any(gains > np.asarray(bounds['maximum']) + 1e-12):
                raise RuntimeError('An interpolated gain is outside the frozen public pool bounds.')
    missing = {m: sum(r['candidate'] is None for c in state['catalogues'].values() for r in c[m]) for m in METHODS}
    save(state['out'] / 'preflight.json', dict(signature=state['signature'], passed=True,
        cases=len(state['jobs']), new_logical_drives=len(state['jobs']) * 4,
        archived_drives_reused=len(state['jobs']) * 5, missing_paid_corners=missing,
        new_BO_queries=0, new_vehicle_rollouts=0, heldout_labels_used_for_selection=0))
    print(f'Preflight passed. Missing paid corners: {missing}.', flush=True)


def worker_payload(state):
    return {k: state[k] for k in ('signature', 'cfg', 'driving', 'physics', 'clients', 'metadata',
        'catalogues', 'refs', 'contexts', 'out', 'archive_dir', 'archive_signature', 'archive_hashes')}


def init_worker(state):
    global WORKER
    WORKER = state
    if multiprocessing.current_process().name != 'MainProcess':
        signal.signal(signal.SIGINT, signal.SIG_IGN)


def archived_case(state, job):
    path = state['archive_dir'] / 'runs' / (job_key(job) + '.json')
    if digest(path) != state['archive_hashes'][job_key(job)]:
        raise RuntimeError('The archived paired case changed.')
    result = read(path)
    if (result['signature'] != state['archive_signature'] or result['job'] != job
            or body_hash({k: v for k, v in result.items() if k != 'result_sha256'}) != result['result_sha256']):
        raise RuntimeError('Archived case identity or content fingerprint differs.')
    return result


def validate_result(state, job, result):
    if body_hash({k: v for k, v in result.items() if k != 'result_sha256'}) != result.get('result_sha256'):
        raise RuntimeError('Saved case contents changed.')
    if (result.get('signature') != state['signature'] or result.get('job') != job
            or [r['candidate'] for r in result['outcomes']] != MODES
            or result['archive_case_sha256'] != state['archive_hashes'][job_key(job)]):
        raise RuntimeError('Case identity, archived baseline or mode ordering differs.')
    archived = archived_case(state, job)
    expected_old = [dict(next(r for r in archived['outcomes'] if r['candidate'] == name),
                         candidate=SOURCE_TO_MODE[name], origin='archived_100') for name in SOURCE_NAMES]
    old_windows = [dict(r, mode=SOURCE_TO_MODE[r['mode']]) for r in archived['windows'] if r['mode'] in SOURCE_TO_MODE]
    if result['outcomes'][:5] != expected_old or result['windows'][:len(old_windows)] != old_windows:
        raise RuntimeError('An archived factory/100-test outcome or window changed.')
    if result['source_noise_sha256'] != archived['noise_sha256'] or len(result['noise_sha256']) != 64:
        raise RuntimeError('Noise provenance differs.')
    for row in result['outcomes']:
        if (row['noise_seed'] != job['noise_seed'] or row['substeps'] not in state['physics']['integration']['substeps'][1:]
                or row['eligible'] != bool(row['complete'] and row['feasible'] and row['integration_resolved'])
                or (not row['complete'] and row['J'] is not None)):
            raise RuntimeError('Invalid outcome or failure denominator.')
        if row['complete']:
            objective = row['rmse_y'] / state['physics']['score']['lateral_scale_m'] + row['rms_rate_deg_s'] / state['physics']['score']['steer_rate_scale_deg_s']
            if row['J'] is None or not np.isfinite(row['J']) or not np.isclose(row['J'], objective, rtol=1e-11, atol=1e-12):
                raise RuntimeError('The whole-drive cost decomposition differs.')
    if len(result['windows']) != len(state['refs'][job['route']]['events']) * 2 * len(MODES):
        raise RuntimeError('Incomplete boundary-window diagnostics.')
    if representative(job):
        path = state['out'] / result['trace_file']
        if not path.exists() or digest(path) != result['trace_sha256']:
            raise RuntimeError('Preselected representative trace missing or changed.')


def live_worker(job):
    state, started = WORKER, time.perf_counter()
    ref, context = state['refs'][job['route']], state['contexts'][job['route']]
    schedules = gain_schedule(state['catalogues'][f'{job["seed"]}/{job["client"]}'], context,
                              state['physics'], state['driving'], state['metadata'])
    new, trace = simulation.resolved_rollout(state['clients'][job['client']]['params'], ref,
                                            schedules, state['physics'], job['noise_seed'])
    windows = simulation.window_metrics(ref, trace, state['physics'], state['driving'])
    # Archived road costs enter only after the new frozen schedules are simulated.
    archived = archived_case(state, job)
    old = [dict(next(r for r in archived['outcomes'] if r['candidate'] == name),
                candidate=SOURCE_TO_MODE[name], origin='archived_100') for name in SOURCE_NAMES]
    windows = [dict(r, mode=SOURCE_TO_MODE[r['mode']]) for r in archived['windows'] if r['mode'] in SOURCE_TO_MODE] + windows
    result = dict(signature=state['signature'], job=job,
        outcomes=old + [dict(r, origin='new_200') for r in new], windows=windows,
        archive_case_sha256=state['archive_hashes'][job_key(job)],
        source_noise_sha256=archived['noise_sha256'], noise_sha256=trace['noise_sha256'],
        noise_hash_matches_archive=archived['noise_sha256'] == trace['noise_sha256'],
        new_logical_drives=4, archived_drives_reused=5, elapsed_seconds=time.perf_counter() - started)
    if representative(job):
        with np.load(state['archive_dir'] / archived['trace_file'], allow_pickle=False) as archive:
            old_trace = {k: archive[k] for k in archive.files}
        merged = {k: np.concatenate([old_trace[k][:, :5], trace[k]], axis=1) for k in TRACE_FIELDS}
        merged.update({k: np.concatenate([old_trace[k][:, :5], schedules[k][:, simulation.SCHEDULED_INDICES]], axis=1) for k in GAIN_FIELDS})
        relative = 'traces/' + job_key(job) + '.npz'
        base.atomic_npz(state['out'] / relative, merged)
        result.update(trace_file=relative, trace_sha256=digest(state['out'] / relative))
    result['result_sha256'] = body_hash(result)
    validate_result(state, job, result)
    save(run_path(state, job), result)
    return job_key(job), result['elapsed_seconds']


def completed(state, require_all=False):
    initialize(state)
    results, missing = [], []
    expected = {run_path(state, j).name for j in state['jobs']}
    if {p.name for p in (state['out'] / 'runs').glob('*.json')} - expected:
        raise RuntimeError('Unexpected cases in the result directory.')
    for job in state['jobs']:
        path = run_path(state, job)
        if not path.exists():
            missing.append(job)
        else:
            record = read(path)
            validate_result(state, job, record)
            results.append(record)
    if require_all and missing:
        raise RuntimeError(f'{len(missing)} cases are missing; resume run first.')
    return results, missing


def analyze(state, results=None):
    verify_inputs(state)
    if results is None:
        results, _ = completed(state, require_all=True)
    print('Writing paired budget/method reports and programme-cluster intervals.', flush=True)
    write_report(state['out'], read(state['out'] / 'run_manifest.json'), results, state['refs'])
    verify_inputs(state)
    files = sorted(p for p in state['out'].rglob('*') if p.is_file()
                   and p.name not in ('verification.json', 'completion.json') and not p.name.endswith('.tmp'))
    save(state['out'] / 'verification.json', dict(signature=state['signature'], complete_cases=len(results),
        new_logical_drives=len(results) * 4, archived_drives_reused=len(results) * 5,
        all_case_fingerprints_passed=True, new_BO_queries=0,
        files={p.relative_to(state['out']).as_posix(): digest(p) for p in files}))
    save(state['out'] / 'completion.json', dict(signature=state['signature'], complete_cases=len(results),
        new_logical_drives=len(results) * 4, archived_drives_reused=len(results) * 5, report='report.html'))
    print('Report verified: True\nReport: ' + str(state['out'] / 'report.html'), flush=True)


def run(state, workers, limit=None):
    p = state['out'] / 'preflight.json'
    if not p.exists() or read(p).get('signature') != state['signature']:
        preflight(state)
    results, pending = completed(state)
    selected = pending if limit is None else pending[:limit]
    print(f'{len(results)}/{len(state["jobs"])} paired cases saved; {len(selected)} pending cases selected. Four new drives per case.', flush=True)
    started = time.perf_counter()
    if workers == 1:
        init_worker(worker_payload(state))
        for i, job in enumerate(selected, 1):
            key, elapsed = live_worker(job)
            eta = (time.perf_counter() - started) / i * (len(selected) - i)
            print(f'{i}/{len(selected)} saved {key} ({elapsed:.1f} s); remaining about {eta / 60:.1f} min', flush=True)
    elif selected:
        with ProcessPoolExecutor(max_workers=min(workers, len(selected)), mp_context=multiprocessing.get_context('spawn'),
                initializer=init_worker, initargs=(worker_payload(state),)) as pool:
            remaining = iter(selected)
            futures = {pool.submit(live_worker, next(remaining)) for _ in range(min(workers, len(selected)))}
            count = 0
            try:
                while futures:
                    done, futures = wait(futures, return_when=FIRST_COMPLETED)
                    for future in done:
                        key, elapsed = future.result()
                        count += 1
                        eta = (time.perf_counter() - started) / count * (len(selected) - count)
                        print(f'{count}/{len(selected)} saved {key} ({elapsed:.1f} s); remaining about {eta / 60:.1f} min', flush=True)
                        next_job = next(remaining, None)
                        if next_job is not None:
                            futures.add(pool.submit(live_worker, next_job))
            except KeyboardInterrupt:
                print('Stopping after active cases finish. Completed checkpoints will be reused.', flush=True)
                for future in futures:
                    future.cancel()
                raise
    results, missing = completed(state)
    print(f'{len(results)}/{len(state["jobs"])} cases complete.', flush=True)
    if not missing:
        analyze(state, results)


def collect(state):
    if state['smoke']:
        raise RuntimeError('Smoke outputs are separate and cannot be collected as main results.')
    analyze(state)
    files = [p.relative_to(REPO).as_posix() for p in state['out'].rglob('*') if p.is_file() and not p.name.endswith('.tmp')]
    for i in range(0, len(files), 80):
        subprocess.run(['git', 'add', '-f', '--', *files[i:i + 80]], cwd=REPO, check=True)
    print(f'Staged {len(files)} experiment files.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['preflight', 'smoke', 'run', 'status', 'analyze', 'collect'])
    parser.add_argument('--config', type=Path, default=CONFIG)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    if args.workers < 1 or (args.limit is not None and (args.limit < 1 or args.command != 'run')):
        parser.error('Use workers >=1; --limit applies to pending main-run cases.')
    state = setup(args.config, smoke=args.command == 'smoke')
    if args.command == 'preflight':
        preflight(state)
    elif args.command in ('run', 'smoke'):
        run(state, args.workers, args.limit)
    elif args.command == 'status':
        results, missing = completed(state)
        print(f'{len(results)}/{len(state["jobs"])} paired cases; {len(results) * 4}/{len(state["jobs"]) * 4} new logical drives.')
        marker = state['out'] / 'completion.json'
        print('Report verified: ' + str(not missing and marker.exists() and read(marker)['signature'] == state['signature']))
        if missing:
            print('Next pending case: ' + job_key(missing[0]))
    elif args.command == 'analyze':
        analyze(state)
    else:
        collect(state)


if __name__ == '__main__':
    multiprocessing.freeze_support()
    main()

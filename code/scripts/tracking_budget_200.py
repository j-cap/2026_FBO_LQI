"""Resume matched A/B/D/E beta=0.5 histories from 100 to 200 tests per client."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import time
from unittest.mock import patch

import tracking_six_speed as base  # Sets one BLAS thread before NumPy/SciPy imports.
import tracking_ab_small_bonus as previous
import numpy as np

from src import tracking_budget_200 as policy
from src.tracking_budget import domain_from_manifest
from src.tracking_dense_gain import A, B, D, E, METHODS
from src.tracking_spectral import load_bases
from src.tracking_task import references
from src.tracking_budget_200_report import verify_archived_scores, write_report

ROOT, REPO = base.ROOT, base.REPO
CONFIG = ROOT / 'config/runs/tracking_budget_200.json'
initialize, run_path = previous.initialize, previous.run_path
evaluation_path, evaluation_worker = previous.evaluation_path, previous.evaluation_worker
evaluation_tasks = previous.evaluation_tasks
prohibited = previous.prohibited


def body_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def fingerprint(path):
    return previous.fingerprint(path)


def setup(path=CONFIG, smoke=False):
    path = Path(path)
    requested = base.read(path)
    if (Path(requested['tag']).name != requested['tag'] or not requested['tag'].startswith('tracking_budget_200_')
            or requested['source_ab_tag'] != 'tracking_ab_small_bonus_v1'
            or requested['source_de_tag'] != 'tracking_budget_extension_v1'
            or requested['prefix_queries'] != 100 or requested['queries_per_client'] != 200
            or requested['cost_bonus'] != .5 or requested['checkpoints'] != [24, 50, 100, 125, 150, 200]
            or requested['smoke_queries'] != 102 or requested['smoke_seed'] not in range(10100, 10110)
            or requested['bootstrap_confidence'] != .95 or requested['bootstrap_repeats'] < 1
            or requested['validation_batch_size'] < 1 or requested['quality_targets_percent'] != [80, 90]):
        raise ValueError('Fixed design: reuse 100 tests, all beta=0.5, 125/150/200 checkpoints; 102-test smoke.')
    sources, inputs, source_hashes = {}, {}, {}
    for role in ('ab', 'de'):
        out = ROOT / 'results' / requested[f'source_{role}_tag']
        manifest_path = out / 'run_manifest.json'
        if fingerprint(manifest_path) != requested[f'source_{role}_manifest_sha256']:
            raise RuntimeError(f'The frozen {role.upper()} manifest fingerprint differs.')
        manifest = base.read(manifest_path)
        if (manifest['signature'] != requested[f'source_{role}_signature']
                or body_hash({k: v for k, v in manifest.items() if k not in ('signature', 'git_head', 'runtime')}) != manifest['signature']
                or base.read(out / 'completion.json')['signature'] != manifest['signature']
                or manifest['configuration']['queries_per_client'] != 100):
            raise RuntimeError(f'The complete, immutable {role.upper()} 100-test archive is required.')
        for name, expected in manifest['source_hashes'].items():
            if name in source_hashes and source_hashes[name] != expected:
                raise RuntimeError('The two archives pin different implementations: ' + name)
            source_hashes[name] = expected
        sources[role] = dict(out=out, manifest=manifest)
        for p in (manifest_path, out / 'completion.json', out / 'client_outcomes.csv'):
            inputs[p.relative_to(REPO).as_posix()] = fingerprint(p)
    ab, de = (sources[r]['manifest'] for r in ('ab', 'de'))
    for key in ('physics', 'pool', 'clients', 'validation_seeds', 'public_domain_sha256'):
        if ab[key] != de[key]:
            raise RuntimeError('The source designs do not match: ' + key)
    if (ab['configuration']['methods'] != [A, B] or de['configuration']['methods'] != METHODS
            or ab['configuration']['bonus_by_method'] != {A: .5, B: .5}
            or any(de['configuration']['bonus_by_method'][m] != .5 for m in (D, E))
            or ab['configuration']['programmes'] != de['configuration']['programmes']
            or ab['jobs'] != de['jobs'] or [j['seed'] for j in ab['jobs']] != list(range(10100, 10110))
            or len(de['clients']) != 9 or len(de['pool']) != 1292 or len(de['configuration']['context_metadata']) != 18
            or len(de['validation_seeds']) != 4):
        raise RuntimeError('The frozen matched cohort, bonuses or context schedules differ.')
    cfg = deepcopy(de['configuration'])
    programmes = policy.extend_programmes(cfg['programmes'], cfg['context_metadata'])
    cap = requested['smoke_queries'] if smoke else 200
    checkpoints = [24, 50, 100, cap] if smoke else requested['checkpoints']
    cfg.update(tag=requested['tag'], queries_per_client=cap, programmes=programmes,
        bonus_by_method=policy.BONUSES.copy(), acquisition=dict(cfg['acquisition'], confidence_multiplier=.5),
        fleet_budgets=sorted(set(cfg['fleet_budgets'] + [len(de['clients']) * q for q in checkpoints])))
    policy.check_configuration(cfg)
    jobs = [deepcopy(j) for j in de['jobs'] if not smoke or j['seed'] == requested['smoke_seed']]
    prefix_paths = {}
    for j in jobs:
        seed = str(j['seed'])
        prefix_paths[seed] = dict(ab=sources['ab']['out'] / 'runs' / f'{seed}.json',
                                 de=sources['de']['out'] / 'runs/k1' / f'{seed}.json')
        for p in prefix_paths[seed].values():
            inputs[p.relative_to(REPO).as_posix()] = fingerprint(p)
    bank_files = {r: sorted((s['out'] / 'evaluation/validation').glob('*.json')) for r, s in sources.items()}
    if any(not files for files in bank_files.values()):
        raise RuntimeError('Both original four-repeat held-out archives are required.')
    domain_path = sources['de']['out'] / 'public_domain.npz'
    ref_path = sources['de']['out'] / 'empirical_references.csv'
    for p in [domain_path, ref_path] + [p for files in bank_files.values() for p in files]:
        inputs[p.relative_to(REPO).as_posix()] = fingerprint(p)
    # Bind the D/E records and bank to the already frozen A/B study, rather than
    # accepting an arbitrary newly edited parent result as a new prefix.
    for name, expected in ab['source_artifact_hashes'].items():
        if name in inputs and inputs[name] != expected:
            raise RuntimeError('A parent input differs from its frozen A/B provenance: ' + name)
    physics, clients, pool = (deepcopy(de[k]) for k in ('physics', 'clients', 'pool'))
    domain = domain_from_manifest(dict(configuration=physics, candidates=pool,
        references=cfg['context_metadata'], vehicles=[dict(id='common', family='compact')]))
    load_bases(domain_path, [], domain, {})
    with np.load(domain_path, allow_pickle=False) as archive:
        domain.X = archive['domain_X'].copy()
    if hashlib.sha256(np.ascontiguousarray(domain.X, dtype='<f8').tobytes()).hexdigest() != de['public_domain_sha256']:
        raise RuntimeError('The frozen public input coordinates differ.')
    files = [Path(__file__), path, ROOT / 'src/tracking_budget_200.py', ROOT / 'src/tracking_budget_200_report.py']
    source_hashes.update({p.relative_to(REPO).as_posix(): base.digest(p) for p in files})
    spec = dict(configuration=cfg, requested=requested, mode='smoke' if smoke else 'continuation',
        physics=physics, clients=clients, pool=pool, jobs=jobs, checkpoints=checkpoints,
        source_hashes=source_hashes, source_artifact_hashes=inputs,
        source_signatures={r: s['manifest']['signature'] for r, s in sources.items()},
        validation_seeds=de['validation_seeds'], public_domain_sha256=de['public_domain_sha256'],
        reused_paid_prefix_queries=100, historical_training_records=0, worker_evaluation_access=False,
        confirmation_claim=False, primary_scope='fixed_24_contexts',
        study_role='Matched budget continuation on the examined ten-programme cohort; not independent confirmation.',
        method_rule='A/B beta=0.5 states from the matched sensitivity archive; D/E beta=0.5 states from the budget archive. No resets or retuning.',
        context_rule='The first 100 assignments are identical. Append the original per-block frequency/per-trial speed generator without resetting its seeds.',
        evaluator_rule='Keep the frozen references and four repeats. Reuse both held-out banks; simulate missing rows only after live decisions finish.',
        compute_rule='One BLAS thread per worker, one programme per job, batched duplicate simulations, one shared D fit per round, atomic per-round checkpoints.',
        tail_rule='Keep round-100 publication and use it at query 101. Checkpoint traffic excludes its own final publication.',
        stopping_rule='Fixed 200-test cap. Report changes from 100 and successive checkpoints; do not infer convergence from a threshold curve alone.')
    out = ROOT / 'results' / (requested['tag'] + ('_smoke' if smoke else ''))
    state = dict(cfg=cfg, requested=requested, specification=spec, signature=body_hash(spec),
        physics=physics, clients=clients, pool=pool, domain=domain, refs=references(physics), jobs=jobs,
        sources=sources, prefix_paths=prefix_paths, bank_files=bank_files, out=out)
    verify_inputs(state)
    return state


def verify_inputs(state):
    for name, expected in state['specification']['source_hashes'].items():
        if base.digest(REPO / name) != expected:
            raise RuntimeError('A pinned implementation changed: ' + name)
    for name, expected in state['specification']['source_artifact_hashes'].items():
        if fingerprint(REPO / name) != expected:
            raise RuntimeError('A frozen source input changed: ' + name)


def payload(state):
    # No evaluator records, reference winners, parent states or report tables.
    return {k: state[k] for k in ('cfg', 'signature', 'domain', 'physics', 'pool', 'clients', 'refs', 'out')}


def source_prefix(state, job):
    records = {r: base.read(p) for r, p in state['prefix_paths'][str(job['seed'])].items()}
    merged = dict(round=100, methods={}, oracle_cache={})
    for role, methods in (('ab', (A, B)), ('de', (D, E))):
        record = records[role]
        if (record['signature'] != state['specification']['source_signatures'][role]
                or record['clients'] != state['clients'] or record['state']['round'] != 100
                or any(record.get(k) != v for k, v in job.items())):
            raise RuntimeError('A saved prefix identity or completion differs.')
        for method in methods:
            merged['methods'][method] = deepcopy(record['state']['methods'][method])
            for event in merged['methods'][method]['events']:
                key = base.cache_key(event)
                row = record['state']['oracle_cache'][key]
                if key in merged['oracle_cache'] and merged['oracle_cache'][key] != row:
                    raise RuntimeError('The source archives disagree on the same physical observation.')
                merged['oracle_cache'][key] = deepcopy(row)
    return merged


def validate_job(state, job, record, complete=False):
    if (record.get('signature') != state['signature'] or record.get('clients') != state['clients']
            or any(record.get(k) != v for k, v in job.items()) or record['state']['round'] < 100):
        raise RuntimeError('Continuation checkpoint identity or prefix length differs.')
    if body_hash(policy.prefix_view(record['state'], state['clients'])) != record['prefix_view_sha256']:
        raise RuntimeError('The immutable 100-test prefix changed.')
    policy.validate_state(record['state'], state['domain'], state['cfg'], state['clients'], job['seed'], complete)
    for data in record['state']['methods'].values():
        for e in data['events']:
            raw = record['state']['oracle_cache'].get(base.cache_key(e))
            if raw is None or any(raw[k] != e[k] for k in ('client', 'local_evaluation', 'context', 'noise_seed')):
                raise RuntimeError('Paid simulator provenance differs.')
            row = raw['result']
            if row['candidate'] != e['candidate'] or any(row[k] != e[k] for k in ('complete', 'feasible', 'integration_resolved', 'substeps')):
                raise RuntimeError('A paid outcome differs from the simulator cache.')
            if e['eligible'] and not np.isclose(row['J'], e['J'], rtol=1e-12, atol=1e-12):
                raise RuntimeError('A paid cost differs from the simulator cache.')


def import_prefixes(state):
    for job in state['jobs']:
        prefix = source_prefix(state, job)
        expected = body_hash(policy.prefix_view(prefix, state['clients']))
        path = run_path(state, job)
        if path.exists():
            record = base.read(path)
            if record.get('prefix_view_sha256') != expected:
                raise RuntimeError('The checkpoint uses a different 100-test prefix.')
            validate_job(state, job, record)
        else:
            record = dict(**job, signature=state['signature'], clients=state['clients'], state=prefix,
                          prefix_view_sha256=expected, added_elapsed_seconds=0., timing=[])
            validate_job(state, job, record)
            base.save(path, record)


def audit_worker(job):
    state = base.WORKER
    path = state['out'] / 'prefix_audit' / f'{job["seed"]}.json'
    prefix = source_prefix(state, job)
    expected = body_hash(policy.prefix_view(prefix, state['clients']))
    if path.exists():
        saved = base.read(path)
        if saved['signature'] != state['signature'] or saved['prefix_view_sha256'] != expected or not saved['all_choices_identical']:
            raise RuntimeError('The cached prefix audit differs.')
        return
    with patch.object(base, 'resolved_rollout', prohibited), patch('src.tracking_budget.minimize', prohibited), patch('src.tracking_six_speed.minimize', prohibited):
        policy.validate_state(prefix, state['domain'], state['cfg'], state['clients'], job['seed'])
        policy.replay(prefix, state['domain'], state['cfg'], state['clients'], job['seed'])
    base.save(path, dict(signature=state['signature'], prefix_view_sha256=expected,
        all_choices_identical=True, paid_decisions_replayed=100 * len(state['clients']) * len(METHODS),
        new_rollouts=0, new_optimization=0))


def ensure_prefix_gate(state, workers):
    audit = payload(state) | {k: state[k] for k in ('prefix_paths', 'specification')}
    base.parallel(audit_worker, state['jobs'], audit, workers, 'Exact 100-test prefix replay')
    records = [base.read(state['out'] / 'prefix_audit' / f'{j["seed"]}.json') for j in state['jobs']]
    return dict(paid_decisions_replayed=sum(r['paid_decisions_replayed'] for r in records),
                all_choices_identical=True, new_rollouts=0, new_optimization=0)


def frozen_bank(state):
    bank = {}
    for role, files in state['bank_files'].items():
        for path in files:
            batch = base.read(path)
            if (batch['signature'] != state['specification']['source_signatures'][role]
                    or batch['role'] != 'validation' or batch['repeat'] not in range(4)
                    or batch['noise_seed'] != state['specification']['validation_seeds'][batch['repeat']]
                    or [r['candidate'] for r in batch['rows']] != batch['candidates']):
                raise RuntimeError('An archived held-out batch identity differs.')
            base.validate_batch(dict(signature=batch['signature']),
                {k: batch[k] for k in ('role', 'context', 'repeat', 'noise_seed', 'chunk', 'candidates')}, batch)
            for row in batch['rows']:
                key = batch['context'], batch['repeat'], row['candidate']
                if key in bank and bank[key] != row:
                    raise RuntimeError('Conflicting archived held-out observations.')
                bank[key] = row
    previous.aggregate_bank(bank, state['specification']['validation_seeds'])
    return bank


def reference_choices(state):
    return previous.reference_choices(dict(state, source_out=state['sources']['de']['out']))


def load_validation(state, tasks, reuse):
    validation, fresh, reused = previous.load_validation(state, tasks, reuse)
    bank = dict(reuse)
    for task in tasks:
        for row in base.read(evaluation_path(state, task))['rows']:
            bank[task['context'], task['repeat'], row['candidate']] = row
    return validation, bank, fresh, reused


def preflight(state, workers=3):
    verify_inputs(state)
    initialize(state)
    gate = ensure_prefix_gate(state, workers)
    import_prefixes(state)
    prefixes = [dict(seed=j['seed'], state=source_prefix(state, j)) for j in state['jobs']]
    bank = frozen_bank(state)
    validation = previous.aggregate_bank(bank, state['specification']['validation_seeds'])
    chosen = reference_choices(state)
    refs = {c: dict(candidate=k, **validation[c][k]) if k is not None else dict(candidate=None, eligible=False, J=None) for c, k in chosen.items()}
    parity = verify_archived_scores(state, prefixes, validation, refs)
    reused = len(state['jobs']) * len(state['clients']) * 100 * len(METHODS)
    new = len(state['jobs']) * len(state['clients']) * (state['cfg']['queries_per_client'] - 100) * len(METHODS)
    base.save(state['out'] / 'preflight.json', dict(signature=state['signature'], **gate, **parity,
        reused_paid_requests=reused, additional_paid_requests=new, total_paid_requests=reused + new,
        checkpoints=state['specification']['checkpoints'], all_methods_beta=.5, worker_evaluation_access=False))
    print(f'{state["specification"]["mode"]}: {len(state["jobs"])} programmes; {reused:,} reused paid requests; {new:,} new; beta=0.5.', flush=True)


def live_worker(job):
    state = base.WORKER
    path = run_path(state, job)
    previous_record = base.read(path)
    validate_job(state, job, previous_record)
    timing = deepcopy(previous_record['timing'])
    started = time.perf_counter()
    def checkpoint(data):
        base.save(path, dict(**job, signature=state['signature'], clients=state['clients'], state=data,
            prefix_view_sha256=previous_record['prefix_view_sha256'], timing=timing,
            added_elapsed_seconds=previous_record['added_elapsed_seconds'] + time.perf_counter() - started))
        if data['round'] % 5 == 0 or data['round'] == state['cfg']['queries_per_client']:
            print(f'Seed {job["seed"]}: {data["round"]}/{state["cfg"]["queries_per_client"]} tests per client', flush=True)
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        policy.run_fleet(state['domain'], state['cfg'], state['clients'], job['seed'],
            lambda plans, cache: base.observe(plans, cache, state), checkpoint,
            state=previous_record['state'], timing_hook=timing.append)
    validate_job(state, job, base.read(path), complete=True)


def replay_worker(job):
    state = base.WORKER
    record = base.read(run_path(state, job))
    validate_job(state, job, record, complete=True)
    with patch.object(base, 'resolved_rollout', prohibited), patch('src.tracking_budget.minimize', prohibited), patch('src.tracking_six_speed.minimize', prohibited):
        policy.replay(record['state'], state['domain'], state['cfg'], state['clients'], job['seed'],
                      initial=source_prefix(state, job))


def completed_live(state, replay=False, workers=3):
    if replay:
        audit = payload(state) | {k: state[k] for k in ('prefix_paths', 'specification')}
        base.parallel(replay_worker, state['jobs'], audit, workers, 'Continuation decision and packet replay')
    results = [base.read(run_path(state, job)) for job in state['jobs']]
    if not replay:
        for job, result in zip(state['jobs'], results):
            validate_job(state, job, result, complete=True)
    return results


def analyze(state, workers=3):
    verify_inputs(state)
    initialize(state)
    gate = ensure_prefix_gate(state, workers)
    results = completed_live(state, replay=True, workers=workers)
    chosen, reuse = reference_choices(state), frozen_bank(state)
    tasks = evaluation_tasks(state, results, chosen)
    validation, bank, fresh, reused = load_validation(state, tasks, reuse)
    refs = {c: dict(candidate=k, **validation[c][k]) if k is not None else dict(candidate=None, eligible=False, J=None) for c, k in chosen.items()}
    write_report(state, results, validation, refs, bank)
    verify_inputs(state)
    prefix = len(state['jobs']) * len(state['clients']) * 100 * len(METHODS)
    total = len(state['jobs']) * len(state['clients']) * state['cfg']['queries_per_client'] * len(METHODS)
    base.save(state['out'] / 'verification.json', dict(signature=state['signature'], prefix_replay=gate,
        all_new_decisions_and_packets_replayed=True, all_prefixes_unchanged=True, source_inputs_unchanged=True,
        reused_paid_requests=prefix, additional_paid_requests=total - prefix, total_paid_requests=total,
        new_heldout_rollouts=fresh, reused_heldout_rollouts=reused, new_calibration_rollouts=0,
        confirmation_claim=False, all_methods_beta=.5))
    base.save(state['out'] / 'completion.json', dict(signature=state['signature']))
    print('Report: ' + str(state['out'] / 'report.html'), flush=True)


def run(state, workers=3):
    preflight(state, workers)
    pending = [j for j in state['jobs'] if base.read(run_path(state, j))['state']['round'] < state['cfg']['queries_per_client']]
    base.parallel(live_worker, pending, payload(state), workers, '100-to-200 continuations')
    results = completed_live(state)
    tasks = evaluation_tasks(state, results, reference_choices(state))
    base.parallel(evaluation_worker, tasks, payload(state) | dict(validation_reuse=frozen_bank(state)),
                  workers, 'Held-out evaluation: missing rows only')
    analyze(state, workers)


def collect(state, workers=3):
    if state['specification']['mode'] != 'continuation':
        raise RuntimeError('Smoke outputs cannot be collected as the 200-test study.')
    analyze(state, workers)
    subprocess.run(['git', 'add', '-f', '--', state['out'].relative_to(REPO).as_posix()], cwd=REPO, check=True)


def status(state):
    for job in state['jobs']:
        path = run_path(state, job)
        if path.exists():
            record = base.read(path)
            if record['signature'] != state['signature']:
                raise RuntimeError('The saved checkpoint signature differs.')
            progress = str(record['state']['round'])
        else:
            progress = '100 (not imported yet)'
        print(f'Seed {job["seed"]}: {progress}/{state["cfg"]["queries_per_client"]}', flush=True)
    complete = state['out'] / 'completion.json'
    print('Report verified: ' + str(complete.exists() and base.read(complete)['signature'] == state['signature']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['audit', 'preflight', 'smoke', 'run', 'status', 'analyze', 'collect'])
    parser.add_argument('--config', type=Path, default=CONFIG)
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    state = setup(args.config, smoke=args.command == 'smoke')
    if args.command == 'audit':
        initialize(state)
        ensure_prefix_gate(state, args.workers)
    elif args.command == 'preflight':
        preflight(state, args.workers)
    elif args.command in ('smoke', 'run'):
        run(state, args.workers)
    elif args.command == 'analyze':
        analyze(state, args.workers)
    elif args.command == 'status':
        status(state)
    else:
        collect(state, args.workers)


if __name__ == '__main__':
    main()

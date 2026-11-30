"""Fresh A/B beta=0.5 sensitivity study against archived A2/B2/D0.5/E0.5."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import time
from unittest.mock import patch

import tracking_six_speed as base
import numpy as np

from src import tracking_ab_small_bonus as policy
from src import tracking_peer_cost as peer
from src.tracking_budget import domain_from_manifest
from src.tracking_confirmation import aggregate_candidates
from src.tracking_dense_gain import A, B, D, E
from src.tracking_spectral import load_bases, save_bases
from src.tracking_task import references
from src.tracking_ab_small_bonus_report import write_report

ROOT, REPO = base.ROOT, base.REPO
CONFIG = ROOT / 'config/runs/tracking_ab_small_bonus.json'


def body_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def prohibited(*args, **kwargs):
    raise RuntimeError('Replay/collection must not simulate a rollout or optimize GP parameters.')


def fingerprint(path):
    path = Path(path)
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.suffix == '.npz' else base.digest(path)


def setup(path=CONFIG, smoke=False):
    path = Path(path)
    requested = base.read(path)
    if (Path(requested['tag']).name != requested['tag'] or not requested['tag'].startswith('tracking_ab_small_bonus_')
            or requested['source_tag'] != 'tracking_budget_extension_v1' or requested['cost_bonus'] != .5
            or requested['queries_per_client'] != 100 or requested['checkpoints'] != [24, 50, 100]
            or requested['compatibility_queries'] != 24 or requested['smoke_queries'] != 12
            or requested['smoke_checkpoints'] != [6, 12] or requested['bootstrap_confidence'] != .95
            or requested['bootstrap_repeats'] < 1 or requested['validation_batch_size'] < 1):
        raise ValueError('Fixed design: fresh A/B beta=0.5, 24/50/100 checkpoints, 12-test software smoke.')
    source_out = ROOT / 'results' / requested['source_tag']
    manifest_path = source_out / 'run_manifest.json'
    if base.digest(manifest_path) != requested['source_manifest_sha256']:
        raise RuntimeError('Frozen 100-test manifest fingerprint differs.')
    source = base.read(manifest_path)
    if (source['signature'] != requested['source_signature'] or source['mode'] != 'continuation'
            or body_hash({k: v for k, v in source.items() if k not in ('signature', 'git_head', 'runtime')}) != source['signature']
            or base.read(source_out / 'completion.json')['signature'] != source['signature']):
        raise RuntimeError('The completed frozen 100-test study is required.')
    if ([j['seed'] for j in source['jobs']] != list(range(10100, 10110)) or len(source['clients']) != 9
            or len(source['pool']) != 1292 or len(source['configuration']['context_metadata']) != 18
            or len(source['validation_seeds']) != 4 or source['configuration']['methods'] != [A, B, D, E]
            or requested['smoke_seed'] not in range(10100, 10110)):
        raise RuntimeError('Frozen cohort, pool, contexts or held-out repeats differ.')
    for name, expected in source['source_hashes'].items():
        if base.digest(REPO / name) != expected:
            raise RuntimeError('Frozen implementation changed: ' + name)
    cfg = deepcopy(source['configuration'])
    cfg.update(tag=requested['tag'], methods=policy.METHODS.copy(),
        bonus_by_method={m: .5 for m in policy.METHODS},
        queries_per_client=requested['smoke_queries'] if smoke else requested['queries_per_client'])
    checkpoints = requested['smoke_checkpoints'] if smoke else requested['checkpoints']
    cfg['fleet_budgets'] = sorted(set(cfg['fleet_budgets'] + [len(source['clients']) * q for q in checkpoints]))
    cfg['acquisition'] = dict(cfg['acquisition'], confidence_multiplier=.5)
    jobs = [j for j in source['jobs'] if not smoke or j['seed'] == requested['smoke_seed']]
    physics, clients, pool = (deepcopy(source[k]) for k in ('physics', 'clients', 'pool'))
    domain = domain_from_manifest(dict(configuration=physics, candidates=pool,
        references=cfg['context_metadata'], vehicles=[dict(id='common', family='compact')]))
    domain_path = source_out / 'public_domain.npz'
    load_bases(domain_path, [], domain, {})
    with np.load(domain_path, allow_pickle=False) as archive:
        domain.X = archive['domain_X'].copy()
    if hashlib.sha256(np.ascontiguousarray(domain.X, dtype='<f8').tobytes()).hexdigest() != source['public_domain_sha256']:
        raise RuntimeError('Pinned public input coordinates differ.')
    bank_paths = sorted((source_out / 'evaluation/validation').glob('*.json'))
    if not bank_paths:
        raise RuntimeError('The archived four-repeat evaluation bank is required.')
    inputs = [manifest_path, source_out / 'completion.json', domain_path,
        source_out / 'empirical_references.csv', source_out / 'client_outcomes.csv', source_out / 'budget_summary.csv']
    inputs += bank_paths + [source_out / 'runs/k1' / f'{j["seed"]}.json' for j in source['jobs']]
    source_inputs = {p.relative_to(REPO).as_posix(): fingerprint(p) for p in inputs}
    files = [Path(__file__), path, ROOT / 'src/tracking_ab_small_bonus.py', ROOT / 'src/tracking_ab_small_bonus_report.py']
    hashes = dict(source['source_hashes'])
    hashes.update({p.relative_to(REPO).as_posix(): base.digest(p) for p in files})
    spec = dict(configuration=cfg, requested=requested, mode='smoke' if smoke else 'sensitivity',
        physics=physics, clients=clients, pool=pool, jobs=jobs, checkpoints=checkpoints,
        source_signature=source['signature'], source_artifact_hashes=source_inputs, source_hashes=hashes,
        validation_seeds=source['validation_seeds'], public_domain_sha256=source['public_domain_sha256'],
        new_methods=policy.METHODS, archived_control_methods=[A, B, D, E],
        historical_training_records=0, reused_paid_prefix_queries=0, worker_evaluation_access=False,
        primary_scope='fixed_24_contexts', confirmation_claim=False,
        study_role='Paired acquisition sensitivity on the examined cohort; no automatic beta selection.',
        method_rule='Only the A/B acquisition cost-uncertainty multiplier changes from 2 to 0.5. New histories and catalogues start empty.',
        context_rule='Use exactly the archived 100-trial schedules and online noise identities, including the original 24-context denominator.',
        evaluator_rule='Keep the frozen reference gains and four held-out repeats. After live decisions, reuse exact archived rows and simulate missing rows only.',
        control_rule='Archived A2/B2/D0.5/E0.5 are evaluator-only controls. Their histories and fitted states never initialize a new arm.')
    out = ROOT / 'results' / (requested['tag'] + ('_smoke' if smoke else ''))
    return dict(cfg=cfg, requested=requested, specification=spec, signature=body_hash(spec),
        jobs=jobs, physics=physics, clients=clients, pool=pool, domain=domain, refs=references(physics),
        out=out, source_out=source_out, source_manifest=source)


def payload(state):
    """The live-worker allowlist deliberately excludes every archived observation."""
    return {k: state[k] for k in ('cfg', 'signature', 'domain', 'physics', 'pool', 'clients', 'refs', 'out')}


def verify_inputs(state):
    for name, expected in state['specification']['source_hashes'].items():
        if base.digest(REPO / name) != expected:
            raise RuntimeError('Pinned experiment implementation changed: ' + name)
    for name, expected in state['specification']['source_artifact_hashes'].items():
        if fingerprint(REPO / name) != expected:
            raise RuntimeError('An archived control/evaluation input changed: ' + name)


def initialize(state):
    path = state['out'] / 'run_manifest.json'
    if path.exists():
        if base.read(path)['signature'] != state['signature']:
            raise RuntimeError('Source, code or configuration changed; use a fresh result tag.')
    else:
        base.save(path, dict(signature=state['signature'], **state['specification'],
            git_head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip(),
            runtime=dict(python=base.platform.python_version(), numpy=np.__version__, scipy=base.scipy.__version__, platform=base.platform.platform())))
    if not (state['out'] / 'public_domain.npz').exists():
        save_bases(state['out'] / 'public_domain.npz', {}, state['domain'])


def run_path(state, job):
    return state['out'] / 'runs' / f'{job["seed"]}.json'


def source_run(state, job):
    result = base.read(state['source_out'] / 'runs/k1' / f'{job["seed"]}.json')
    expected_signature = state.get('source_manifest', {}).get('signature', state.get('source_signature'))
    if (result['signature'] != expected_signature or result['clients'] != state['clients']
            or result['state']['round'] != 100 or any(result.get(k) != v for k, v in job.items())
            or set(result['state']['methods']) != {A, B, D, E}):
        raise RuntimeError('Archived control identity or completion differs.')
    return result


def validate_job(state, job, result, complete=False, replay=False):
    if result.get('signature') != state['signature'] or result.get('clients') != state['clients'] or any(result.get(k) != v for k, v in job.items()):
        raise RuntimeError('New A/B checkpoint identity differs.')
    policy.validate_state(result['state'], state['domain'], state['cfg'], state['clients'], job['seed'], complete, replay)
    for data in result['state']['methods'].values():
        for event in data['events']:
            raw = result['state']['oracle_cache'].get(base.cache_key(event))
            if raw is None or any(raw[k] != event[k] for k in ('client', 'local_evaluation', 'context', 'noise_seed')):
                raise RuntimeError('Paid simulator provenance differs.')
            row = raw['result']
            if row['candidate'] != event['candidate'] or any(row[k] != event[k] for k in ('complete', 'feasible', 'integration_resolved', 'substeps')):
                raise RuntimeError('Paid observation differs from its raw rollout.')
            if event['eligible'] and not np.isclose(row['J'], event['J'], rtol=1e-12, atol=1e-12):
                raise RuntimeError('Paid cost differs from its raw rollout.')


def live_worker(job):
    state = base.WORKER
    path = run_path(state, job)
    previous = base.read(path) if path.exists() else None
    if previous is not None:
        validate_job(state, job, previous)
    elapsed = previous.get('elapsed_seconds', 0.) if previous else 0.
    started = time.perf_counter()
    def checkpoint(data):
        base.save(path, dict(**job, signature=state['signature'], clients=state['clients'], state=data,
                            elapsed_seconds=elapsed + time.perf_counter() - started))
        if data['round'] % 5 == 0 or data['round'] == state['cfg']['queries_per_client']:
            print(f'Seed {job["seed"]}: fresh A/B {data["round"]}/{state["cfg"]["queries_per_client"]}', flush=True)
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        policy.run_fleet(state['domain'], state['cfg'], state['clients'], job['seed'],
            lambda plans, cache: base.observe(plans, cache, state), checkpoint,
            state=previous['state'] if previous else None)
    validate_job(state, job, base.read(path), complete=True)


def replay_worker(job):
    state = base.WORKER
    with patch.object(base, 'resolved_rollout', prohibited), patch('src.tracking_budget.minimize', prohibited), patch('src.tracking_six_speed.minimize', prohibited):
        validate_job(state, job, base.read(run_path(state, job)), complete=True, replay=True)


def compatibility_worker(job):
    state = base.WORKER
    path = state['out'] / 'compatibility' / f'{job["seed"]}.json'
    if path.exists():
        saved = base.read(path)
        if saved['signature'] != state['signature'] or not saved['all_checks_passed']:
            raise RuntimeError('Compatibility replay signature differs.')
        return
    archived = source_run(state, job)
    cfg = deepcopy(state['source_cfg'])
    cfg.update(methods=policy.METHODS.copy(), bonus_by_method={m: 2. for m in policy.METHODS})
    n, cap = len(state['clients']), 24
    def observe(plans, cache):
        rows = []
        for plan in plans:
            event = archived['state']['methods'][plan['method']]['events'][(plan['round'] - 1) * n + plan['client']]
            policy.local.assert_equivalent(plan, {k: event[k] for k in plan})
            rows.append({k: event[k] for k in peer.OBSERVATION_FIELDS if k != 'action'})
        return rows
    with patch.object(base, 'resolved_rollout', prohibited), patch('src.tracking_budget.minimize', prohibited), patch('src.tracking_six_speed.minimize', prohibited):
        rebuilt = policy.run_fleet(state['domain'], cfg, state['clients'], job['seed'], observe,
                                   stop_round=cap, recorded=archived['state'])
    for method, data in rebuilt['methods'].items():
        old = archived['state']['methods'][method]
        for key in ('events', 'learning'):
            policy.local.assert_equivalent(data[key], old[key][:cap * n if key == 'events' else cap])
        policy.local.assert_equivalent(data['histories'], [h[:cap] for h in old['histories']])
        policy.local.assert_equivalent(data['snapshots'], {k: v for k, v in old['snapshots'].items() if int(k) <= cap * n})
        policy.local.assert_equivalent(data['network']['contacts'], old['network']['contacts'][:cap])
    base.save(path, dict(signature=state['signature'], seed=job['seed'], all_checks_passed=True,
        archived_beta=2., paid_decisions_replayed=cap * n * len(policy.METHODS),
        new_rollouts=0, new_optimization=0))


def preflight(state, workers=3):
    verify_inputs(state)
    initialize(state)
    audit = payload(state) | dict(source_out=state['source_out'], source_signature=state['source_manifest']['signature'],
                                  source_cfg=state['source_manifest']['configuration'])
    base.parallel(compatibility_worker, state['jobs'], audit, workers, 'Archived A/B beta=2 compatibility replay')
    count = len(state['jobs']) * len(state['clients']) * state['cfg']['queries_per_client']
    base.save(state['out'] / 'preflight.json', dict(signature=state['signature'],
        all_compatibility_replays_passed=True, new_paid_requests=count * 2,
        archived_control_requests_not_rerun=count * 4, checkpoints=state['specification']['checkpoints'],
        fresh_initial_histories=True, live_worker_has_archived_observations=False,
        compatibility_paid_decisions=sum(base.read(state['out'] / 'compatibility' / f'{j["seed"]}.json')['paid_decisions_replayed'] for j in state['jobs'])))
    print(f'{state["specification"]["mode"]}: {len(state["jobs"])} programmes; {count * 2:,} new paid A/B requests; archived controls reused for scoring.', flush=True)


def completed_live(state, replay=False, workers=3):
    if replay:
        base.parallel(replay_worker, state['jobs'], payload(state), workers, 'New A/B decision and packet replay')
    results = []
    for job in state['jobs']:
        path = run_path(state, job)
        if not path.exists():
            raise RuntimeError('Missing fresh A/B run: ' + str(path))
        result = base.read(path)
        validate_job(payload(state), job, result, complete=True)
        results.append(result)
    return results


def frozen_bank(state):
    """Evaluator-only access. Never include this bank in a live-worker payload."""
    bank = {}
    signature = state['source_manifest']['signature']
    seeds = state['specification']['validation_seeds']
    for path in sorted((state['source_out'] / 'evaluation/validation').glob('*.json')):
        batch = base.read(path)
        if (batch['signature'] != signature or batch['role'] != 'validation'
                or batch['repeat'] not in range(4) or batch['noise_seed'] != seeds[batch['repeat']]
                or [r['candidate'] for r in batch['rows']] != batch['candidates']):
            raise RuntimeError('Archived held-out repeat identity differs.')
        for row in batch['rows']:
            key = batch['context'], batch['repeat'], row['candidate']
            if key in bank:
                raise RuntimeError('Duplicate archived evaluator observation.')
            bank[key] = row
    aggregate_bank(bank, seeds)
    return bank


def reference_choices(state):
    frame = base.pd.read_csv(state['source_out'] / 'empirical_references.csv')
    if frame.context.duplicated().any() or set(frame.context) != set(state['domain'].contexts):
        raise RuntimeError('Frozen reference context set differs.')
    return {r.context: None if base.pd.isna(r.candidate) else r.candidate for r in frame.itertuples()}


def aggregate_bank(bank, seeds):
    repeats = {}
    for (context, repeat, candidate), row in bank.items():
        repeats.setdefault((context, candidate), set()).add(repeat)
    if any(r != set(range(len(seeds))) for r in repeats.values()):
        raise RuntimeError('An evaluator gain/context pair lacks a declared repeat.')
    grouped = {}
    for (context, repeat, _), row in bank.items():
        grouped.setdefault(context, {}).setdefault(repeat, []).append(row)
    return {c: aggregate_candidates([dict(repeat=r, rows=rows) for r, rows in groups.items()])
            for c, groups in grouped.items()}


def evaluation_tasks(state, results, chosen):
    selection = base.validation_selection(state, results, chosen)
    tasks = []
    width = state['requested']['validation_batch_size']
    for context, candidates in selection.items():
        ids = sorted(candidates)
        for repeat, noise in enumerate(state['specification']['validation_seeds']):
            for start in range(0, len(ids), width):
                tasks.append(dict(role='validation', context=context, repeat=repeat, noise_seed=noise,
                    chunk=start // width, candidates=ids[start:start + width]))
    return tasks


def evaluation_path(state, task):
    return state['out'] / 'evaluation/validation' / f'{task["context"]}__{task["repeat"]}__{task["chunk"]:04d}.json'


def evaluation_worker(task):
    state = base.WORKER
    path = evaluation_path(state, task)
    if path.exists():
        base.validate_batch(state, task, base.read(path))
        return
    reuse = state['validation_reuse']
    missing = [c for c in task['candidates'] if (task['context'], task['repeat'], c) not in reuse]
    fresh = {}
    if missing:
        lookup = {c['id']: c for c in state['pool']}
        ref = next(r for r in state['refs'] if r['id'] == task['context'])
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            rows, _ = base.resolved_rollout(state['clients'][0]['params'], ref,
                [lookup[c] for c in missing], state['physics'], task['noise_seed'])
        fresh = {r['candidate']: r for r in rows}
    rows = [deepcopy(reuse[(task['context'], task['repeat'], c)]) if c not in fresh else fresh[c] for c in task['candidates']]
    batch = dict(signature=state['signature'], **task, rows=rows, new_rollouts=len(missing), reused_rollouts=len(rows) - len(missing))
    base.validate_batch(state, task, batch)
    base.save(path, batch)


def load_validation(state, tasks, reuse):
    bank, new_count, reused_count = dict(reuse), 0, 0
    for task in tasks:
        batch = base.read(evaluation_path(state, task))
        base.validate_batch(state, task, batch)
        expected_reused = sum((task['context'], task['repeat'], c) in reuse for c in task['candidates'])
        if (batch['new_rollouts'], batch['reused_rollouts']) != (len(batch['rows']) - expected_reused, expected_reused):
            raise RuntimeError('Held-out rollout reuse accounting differs.')
        new_count += batch['new_rollouts']
        reused_count += batch['reused_rollouts']
        for row in batch['rows']:
            key = task['context'], task['repeat'], row['candidate']
            if key in reuse and row != reuse[key]:
                raise RuntimeError('An exact archived held-out row was changed.')
            bank[key] = row
    return aggregate_bank(bank, state['specification']['validation_seeds']), new_count, reused_count


def analyze(state, workers=3):
    verify_inputs(state)
    initialize(state)
    results = completed_live(state, replay=True, workers=workers)
    chosen, reuse = reference_choices(state), frozen_bank(state)
    tasks = evaluation_tasks(state, results, chosen)
    validation, fresh, reused = load_validation(state, tasks, reuse)
    refs = {c: dict(candidate=k, **validation[c][k]) if k is not None else dict(candidate=None, eligible=False, J=None) for c, k in chosen.items()}
    controls = [source_run(state, job) for job in state['jobs']]
    write_report(state, results, controls, validation, refs)
    verify_inputs(state)
    n = len(state['jobs']) * len(state['clients']) * state['cfg']['queries_per_client']
    base.save(state['out'] / 'verification.json', dict(signature=state['signature'],
        new_paid_requests=2 * n, archived_control_requests_not_rerun=4 * n,
        reused_paid_prefix_queries=0, new_histories_start_empty=True,
        all_new_decisions_and_packets_replayed=True, logged_fits_used_for_replay=True,
        source_inputs_unchanged=True, archived_control_scores_reproduced=True,
        new_heldout_rollouts=fresh, reused_heldout_rollouts=reused,
        new_calibration_rollouts=0, confirmation_claim=False))
    base.save(state['out'] / 'completion.json', dict(signature=state['signature']))
    print('Report: ' + str(state['out'] / 'report.html'), flush=True)


def run(state, workers=3):
    preflight(state, workers)
    pending = []
    for job in state['jobs']:
        path = run_path(state, job)
        if path.exists():
            result = base.read(path)
            validate_job(payload(state), job, result)
            if result['state']['round'] == state['cfg']['queries_per_client']:
                continue
        pending.append(job)
    base.parallel(live_worker, pending, payload(state), workers, 'Fresh A/B beta=0.5 runs')
    results = completed_live(state)
    chosen = reference_choices(state)
    tasks = evaluation_tasks(state, results, chosen)
    base.parallel(evaluation_worker, tasks, payload(state) | dict(validation_reuse=frozen_bank(state)), workers,
                  'Held-out evaluation: exact archived rows plus missing simulations')
    analyze(state, workers)


def collect(state, workers=3):
    if state['specification']['mode'] == 'smoke':
        raise RuntimeError('Smoke outputs cannot be collected as study results.')
    with patch.object(base, 'resolved_rollout', prohibited), patch('src.tracking_budget.minimize', prohibited), patch('src.tracking_six_speed.minimize', prohibited):
        analyze(state, workers)
    subprocess.run(['git', 'add', '-f', '--', state['out'].relative_to(REPO).as_posix()], cwd=REPO, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['preflight', 'smoke', 'run', 'analyze', 'collect', 'status'])
    parser.add_argument('--config', type=Path, default=CONFIG)
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    state = setup(args.config, smoke=args.command == 'smoke')
    if args.command == 'preflight':
        preflight(state, args.workers)
    elif args.command in ('run', 'smoke'):
        run(state, args.workers)
    elif args.command == 'analyze':
        analyze(state, args.workers)
    elif args.command == 'collect':
        collect(state, args.workers)
    else:
        for job in state['jobs']:
            path = run_path(state, job)
            if path.exists():
                result = base.read(path)
                validate_job(payload(state), job, result)
                done = result['state']['round']
            else:
                done = 0
            print(f'{job["seed"]}: {done}/{state["cfg"]["queries_per_client"]} fresh tests per client/arm')


if __name__ == '__main__':
    main()

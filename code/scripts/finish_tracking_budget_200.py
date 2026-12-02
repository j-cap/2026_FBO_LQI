"""Finish the saved 200-test evaluation with visible, cached decision replay.

The frozen runner, configuration and source fingerprints stay unchanged.
Only progress callbacks and reuse of content-bound replay proofs are added.
No controller simulation or GP hyperparameter optimization is permitted.
"""
import argparse
from pathlib import Path
import time
from unittest.mock import patch

import tracking_budget_200 as runner
from src import tracking_budget_replay_fast as fast

ORIGINAL_REPLAYER = runner.replay_worker


def replay_with_progress(job):
    state = runner.base.WORKER
    path = runner.run_path(state, job)
    proof_path = state['out'] / 'continuation_audit' / f'{job["seed"]}.json'
    binding = dict(signature=state['signature'], run_sha256=runner.base.digest(path),
                   helper_sha256=runner.base.digest(Path(__file__)),
                   prediction_helper_sha256=runner.base.digest(Path(fast.__file__)))
    if proof_path.exists():
        proof = runner.base.read(proof_path)
        if all(proof.get(k) == v for k, v in binding.items()) and proof.get('all_decisions_and_packets_identical'):
            print(f'Seed {job["seed"]}: verified replay reused (unchanged input)', flush=True)
            return
    print(f'Seed {job["seed"]}: checking saved 200-test state', flush=True)
    started = time.perf_counter()
    original_run = runner.policy.run_fleet

    def monitored_run(*args, **kwargs):
        prior_callback = kwargs.get('checkpoint')
        initial = kwargs.get('state')
        first = initial['round'] if initial is not None else 0
        print(f'Seed {job["seed"]}: replaying decisions {first + 1}–200 (no simulations)', flush=True)

        def progress(data):
            if prior_callback:
                prior_callback(data)
            if data['round'] % 10 == 0 or data['round'] == 200:
                print(f'Seed {job["seed"]}: replay {data["round"]}/200', flush=True)

        kwargs['checkpoint'] = progress
        return original_run(*args, **kwargs)

    with fast.scheduled_predictions() as stats, patch.object(runner.policy, 'run_fleet', monitored_run):
        ORIGINAL_REPLAYER(job)
    runner.base.save(proof_path, dict(**binding, seed=job['seed'],
        all_decisions_and_packets_identical=True, paid_decisions_replayed=100 * len(state['clients']) * 4,
        new_rollouts=0, new_optimization=0, prediction_reuse=stats,
        seconds=time.perf_counter() - started))
    print(f'Seed {job["seed"]}: replay verified', flush=True)


def finish(state, workers):
    manifest = runner.base.read(state['out'] / 'run_manifest.json')
    if manifest['signature'] != state['signature']:
        raise RuntimeError('The saved study differs from the frozen source/configuration.')
    for job in state['jobs']:
        record = runner.base.read(runner.run_path(state, job))
        if record['signature'] != state['signature'] or record['state']['round'] != 200:
            raise RuntimeError('Every tuning programme must already have 200 saved tests.')
    print('All tuning programmes are saved at 200 tests. Completing verification only.', flush=True)
    with patch.object(runner, 'replay_worker', replay_with_progress), \
            patch.object(runner.base, 'resolved_rollout', runner.prohibited), \
            patch('src.tracking_budget.minimize', runner.prohibited), \
            patch('src.tracking_six_speed.minimize', runner.prohibited):
        runner.analyze(state, workers)
    proofs = [runner.base.read(state['out'] / 'continuation_audit' / f'{j["seed"]}.json') for j in state['jobs']]
    if any(not p['all_decisions_and_packets_identical'] for p in proofs):
        raise RuntimeError('A continuation proof is missing or incomplete.')
    runner.base.save(state['out'] / 'recovery_verification.json', dict(signature=state['signature'],
        helper_sha256=runner.base.digest(Path(__file__)), workers=workers,
        prediction_helper_sha256=runner.base.digest(Path(fast.__file__)),
        all_continuations_verified=True, paid_decisions_replayed=sum(p['paid_decisions_replayed'] for p in proofs),
        new_rollouts=0, new_optimization=0,
        note='Original analyze/report code; unchanged frozen files. Exact scheduled-context predictions, visible progress and content-bound replay caching.'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=runner.CONFIG)
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    if not 1 <= args.workers <= 10:
        parser.error('--workers must be between 1 and 10')
    finish(runner.setup(args.config), args.workers)


if __name__ == '__main__':
    main()

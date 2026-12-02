"""Audit saved physical outcomes and calibration failures without new simulation."""
import json
from pathlib import Path
import subprocess

import tracking_budget_200 as runner
import numpy as np
import pandas as pd

OUT = runner.REPO / 'docs/analysis/budget_200'


def main():
    state = runner.setup()
    manifest = runner.base.read(state['out'] / 'run_manifest.json')
    if manifest['signature'] != state['signature']:
        raise RuntimeError('The frozen study signature differs.')
    inputs = {str((state['out'] / 'run_manifest.json').relative_to(runner.REPO)):
              runner.base.digest(state['out'] / 'run_manifest.json')}
    requests, physical_rows, decomposition_checks, eligible_checks = 0, 0, 0, 0
    maximum_error = 0.
    rows = []

    def check_physical(row):
        nonlocal decomposition_checks, maximum_error
        if row['complete'] and row['J'] is not None:
            reconstructed = row['rmse_y'] / state['physics']['score']['lateral_scale_m'] + \
                row['rms_rate_deg_s'] / state['physics']['score']['steer_rate_scale_deg_s']
            maximum_error = max(maximum_error, abs(row['J'] - reconstructed))
            if not np.isclose(row['J'], reconstructed, rtol=1e-11, atol=1e-12):
                raise RuntimeError('A physical objective does not match tracking plus steering rate.')
            decomposition_checks += 1
        if row['complete'] and row['feasible'] and row['integration_resolved']:
            for name, limit in [('peak_y', 'peak_lateral_error_m'), ('peak_beta_deg', 'peak_beta_deg'),
                                ('peak_speed_error', 'peak_speed_error_m_s')]:
                if row[name] > state['physics']['feasibility'][limit] + 1e-12:
                    raise RuntimeError('An eligible physical outcome violates its state constraint.')

    for job in state['jobs']:
        path = runner.run_path(state, job)
        record = runner.base.read(path)
        if record['signature'] != state['signature'] or record['state']['round'] != 200:
            raise RuntimeError('A 200-test programme is incomplete.')
        inputs[path.relative_to(runner.REPO).as_posix()] = runner.base.digest(path)
        prefix = runner.source_prefix(state, job)
        actual_prefix = runner.body_hash(runner.policy.prefix_view(record['state'], state['clients']))
        if actual_prefix != runner.body_hash(runner.policy.prefix_view(prefix, state['clients'])):
            raise RuntimeError('The saved 100-test prefix differs from its original A/B and D/E sources.')
        physical_rows += len(record['state']['oracle_cache'])
        for raw in record['state']['oracle_cache'].values():
            check_physical(raw['result'])
        for method, data in record['state']['methods'].items():
            if len(data['events']) != 1800 or any(len(h) != 200 for h in data['histories']):
                raise RuntimeError('An atomic method/client history is incomplete.')
            for event in data['events']:
                requests += 1
                raw = record['state']['oracle_cache'][runner.base.cache_key(event)]
                row = raw['result']
                if any(raw[k] != event[k] for k in ('client', 'local_evaluation', 'context', 'noise_seed')):
                    raise RuntimeError('A paid physical observation has mismatched provenance.')
                eligible = bool(row['complete'] and row['feasible'] and row['integration_resolved'])
                if event['eligible'] != eligible:
                    raise RuntimeError('A paid eligibility label differs from its physical record.')
                if eligible:
                    if not np.isclose(event['J'], row['J'], rtol=1e-12, atol=1e-12):
                        raise RuntimeError('A paid cost differs from its physical record.')
                    eligible_checks += 1
            for lower, upper in [(0, 100), (100, 125), (125, 150), (150, 200), (100, 200), (0, 200)]:
                events = [e for e in data['events'] if lower < e['local_evaluation'] <= upper]
                rows.append(dict(seed=job['seed'], method=method, after_tests=lower, through_tests=upper,
                    paid_requests=len(events), failed_requests=sum(not e['eligible'] for e in events),
                    BO_requests=sum(e['mode'] == 'feasibility_penalized_LCB' for e in events),
                    peer_verification_requests=sum(e['mode'] == 'peer_gain_verification' for e in events)))
        print(f'Physical outcomes and original prefix verified: seed {job["seed"]}', flush=True)
    heldout_rows = 0
    for path in sorted((state['out'] / 'evaluation/validation').glob('*.json')):
        batch = runner.base.read(path)
        if batch['signature'] != state['signature']:
            raise RuntimeError('A held-out batch signature differs.')
        inputs[path.relative_to(runner.REPO).as_posix()] = runner.base.digest(path)
        for row in batch['rows']:
            check_physical(row)
            heldout_rows += 1
    frame = pd.DataFrame(rows)
    summary = frame.groupby(['method', 'after_tests', 'through_tests'], sort=False)[
        ['paid_requests', 'failed_requests', 'BO_requests', 'peer_verification_requests']].sum().reset_index()
    summary['failed_request_percent'] = 100 * summary.failed_requests / summary.paid_requests
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT / 'failure_windows_by_programme.csv', index=False)
    summary.to_csv(OUT / 'failure_windows.csv', index=False)
    outcomes = state['out'] / 'client_outcomes.csv'
    if outcomes.exists():
        units = pd.read_csv(outcomes).query("scope == 'fixed_24_contexts' and queries in [100, 200]").copy()
        units['all_contexts_near_reference'] = units.context_success >= 1 - 1e-12
        units.groupby(['method', 'queries'], sort=False).agg(
            client_catalogues=('client', 'size'), complete_eligible=('complete_eligible', 'sum'),
            all_contexts_near_reference=('all_contexts_near_reference', 'sum')).reset_index().to_csv(
                OUT / 'full_catalogue_quality.csv', index=False)
        inputs[outcomes.relative_to(runner.REPO).as_posix()] = runner.base.digest(outcomes)
    verification = dict(signature=state['signature'], paid_requests=requests, unique_paid_physical_rows=physical_rows,
        eligible_paid_requests_checked=eligible_checks, heldout_rows=heldout_rows,
        physical_cost_decompositions_checked=decomposition_checks, maximum_cost_decomposition_error=maximum_error,
        all_100_test_prefixes_match_original_sources=True, new_rollouts=0, new_optimization=0,
        full_replay_verification='See code/results/tracking_budget_200_v1/recovery_verification.json',
        script_sha256=runner.base.digest(Path(__file__)))
    runner.base.save(OUT / 'physical_outcome_verification.json', verification)
    runner.base.save(OUT / 'input_manifest.json', dict(source_data_commit=subprocess.check_output(
        ['git', 'log', '-1', '--format=%H', '--', 'code/results/tracking_budget_200_v1/runs/10100.json'],
        cwd=runner.REPO, text=True).strip(), source_signature=state['signature'], inputs=inputs))
    print(json.dumps(verification, indent=2), flush=True)


if __name__ == '__main__':
    main()

"""Read-only reconstruction of A/B bonus sensitivity from paid and held-out rows.

No experiment planner, simulator, optimizer or experiment-report function is
imported. Source result directories are only read; derived files go to docs.
"""
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
SOURCE = REPO / 'code/results/tracking_budget_extension_v1'
RESULT = REPO / 'code/results/tracking_ab_small_bonus_v1'
OUT = REPO / 'docs/analysis/ab_small_bonus'
ALIASES = {'peer_gp_bo': ('A0.5', 'A2'), 'peer_local_cost_bo': ('B0.5', 'B2'),
           'peer_exact_shared_bo': (None, 'D0.5'), 'peer_exact_local_bo': (None, 'E0.5')}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    data = path.read_bytes()
    if path.suffix != '.npz':
        data = data.replace(b'\r\n', b'\n')
    return hashlib.sha256(data).hexdigest()


def close(a, b, label):
    np.testing.assert_allclose(a, b, rtol=2e-11, atol=2e-12, equal_nan=True, err_msg=label)


def checked_row(row, physics):
    if row['complete']:
        expected = row['rmse_y'] / physics['score']['lateral_scale_m']
        expected += row['rms_rate_deg_s'] / physics['score']['steer_rate_scale_deg_s']
        close(row['J'], expected, 'physical objective')
    eligible = bool(row['complete'] and row['feasible'] and row['integration_resolved'])
    if eligible:
        for field, cap in [('peak_y', 'peak_lateral_error_m'), ('peak_beta_deg', 'peak_beta_deg'),
                           ('peak_speed_error', 'peak_speed_error_m_s')]:
            assert row[field] <= physics['feasibility'][cap] + 1e-10, field
    return eligible


def load_bank(manifest):
    bank = {}
    counts = dict(archived_heldout_rows=0, new_heldout_rows=0, reused_heldout_rows=0)
    for folder, signature, new in [(SOURCE, manifest['source_signature'], False), (RESULT, manifest['signature'], True)]:
        seen = set()
        for path in sorted((folder / 'evaluation/validation').glob('*.json')):
            batch = read(path)
            assert batch['signature'] == signature and batch['role'] == 'validation'
            assert batch['noise_seed'] == manifest['validation_seeds'][batch['repeat']]
            assert batch['candidates'] == [r['candidate'] for r in batch['rows']]
            fresh = reuse = 0
            for row in batch['rows']:
                key = batch['context'], row['candidate'], batch['repeat']
                assert key not in seen
                seen.add(key)
                checked_row(row, manifest['physics'])
                if key in bank:
                    assert new and row == bank[key], 'Changed archived held-out row'
                    reuse += 1
                else:
                    bank[key] = row
                    fresh += 1
            if new:
                assert (batch['new_rollouts'], batch['reused_rollouts']) == (fresh, reuse)
                counts['new_heldout_rows'] += fresh
                counts['reused_heldout_rows'] += reuse
            else:
                counts['archived_heldout_rows'] += fresh
    groups = {}
    for (context, candidate, repeat), row in bank.items():
        groups.setdefault((context, candidate), {})[repeat] = row
    outcomes = {}
    for key, rows in groups.items():
        assert set(rows) == set(range(4)), 'Incomplete held-out repeats'
        eligible = all(r['complete'] and r['feasible'] and r['integration_resolved'] for r in rows.values())
        outcomes[key] = dict(eligible=eligible, J=float(np.mean([r['J'] for r in rows.values()])) if eligible else None)
    return outcomes, counts


def reconstruct(manifest, outcomes, refs):
    cfg, clients = manifest['configuration'], manifest['clients']
    contexts = [r['id'] for r in cfg['context_metadata']]
    units, cells, paid_counts = [], [], {'new': 0, 'archived': 0, 'new_BO_scores_checked': 0}
    max_score_error = 0.
    for origin, folder in [('new', RESULT), ('archived', SOURCE)]:
        new = origin == 'new'
        for job in manifest['jobs']:
            path = folder / 'runs' / ('' if new else 'k1') / f'{job["seed"]}.json'
            result = read(path)
            assert result['signature'] == (manifest['signature'] if new else manifest['source_signature'])
            assert result['clients'] == clients and result['state']['round'] == 100
            cache = result['state']['oracle_cache']
            for entry in cache.values():
                checked_row(entry['result'], manifest['physics'])
            assert set(result['state']['methods']) == (set(ALIASES) - {'peer_exact_shared_bo', 'peer_exact_local_bo'} if new else set(ALIASES))
            for method, data in result['state']['methods'].items():
                arm = ALIASES[method][0 if new else 1]
                assert len(data['events']) == 900 and all(len(h) == 100 for h in data['histories'])
                assert not new or (data['network']['summaries'] == {} and data['model_payload_bytes'] == 0)
                by_client = [[] for _ in clients]
                tested = [set() for _ in clients]
                for position, event in enumerate(data['events']):
                    r, i = divmod(position, len(clients))
                    assert event['client'] == i and event['local_evaluation'] == r + 1 and event['round'] == r + 1
                    assert event['context'] == cfg['programmes'][str(job['seed'])][clients[i]['id']][r]
                    expected_noise = int.from_bytes(hashlib.sha256('|'.join(map(str,
                        ['six_speed_episode', job['seed'], clients[i]['id'], r])).encode()).digest()[:4], 'little')
                    assert event['noise_seed'] == expected_noise
                    assert event['information_round'] == event['remote_information_round'] == r
                    assert event['remote_age_rounds'] == 0
                    if r == 0:
                        assert event['mode'] == 'factory_initialization' and event['candidate'] == manifest['pool'][0]['id']
                    action = event['context'], event['candidate']
                    assert action not in tested[i]
                    tested[i].add(action)
                    entry = cache[f'{i}__{r+1}__{event["context"]}__{event["candidate"]}']
                    assert entry['noise_seed'] == expected_noise
                    row = entry['result']
                    assert event['candidate'] == row['candidate']
                    eligible = bool(row['complete'] and row['feasible'] and row['integration_resolved'])
                    assert event['eligible'] == eligible
                    if eligible:
                        close(event['J'], row['J'], 'paid cost')
                    else:
                        assert event['J'] is None
                    if new and event['mode'] == 'feasibility_penalized_LCB':
                        expected = event['predicted_log_J'] - .5 * np.sqrt(event['predicted_variance'])
                        expected -= cfg['acquisition']['feasibility_penalty'] * np.log(max(
                            event['eligibility_probability'], cfg['acquisition']['probability_floor']))
                        close(event['acquisition_score'], expected, 'actual A/B beta=0.5')
                        max_score_error = max(max_score_error, abs(event['acquisition_score'] - expected))
                        paid_counts['new_BO_scores_checked'] += 1
                    by_client[i].append(event)
                    paid_counts[origin] += 1
                for q in (24, 50, 100):
                    snapshot = data['snapshots'][str(q * len(clients))]
                    assert snapshot['queries_per_client'] == [q] * len(clients)
                    for i, client in enumerate(clients):
                        programme = cfg['programmes'][str(job['seed'])][client['id']]
                        local = by_client[i][:q]
                        recommendations = snapshot['recommendations'][i]
                        for context, candidate in zip(contexts, recommendations):
                            good = [e for e in local if e['context'] == context and e['eligible']]
                            if not good:
                                assert candidate is None
                            else:
                                best = min(e['J'] for e in good)
                                near = [e for e in good if e['J'] <= best + 1e-12 * max(1., abs(best))]
                                assert candidate == min(e['candidate'] for e in near)
                        for scope, scored in [('fixed_24_contexts', set(programme[:24])),
                                ('encountered_by_budget', set(programme[:q])), ('full_18_contexts', set(contexts))]:
                            values = []
                            for context in contexts:
                                if context not in scored:
                                    continue
                                candidate = recommendations[contexts.index(context)]
                                out = outcomes.get((context, candidate), dict(eligible=False, J=None))
                                gap = out['J'] / refs[context]['J'] - 1 if out['eligible'] else None
                                row = dict(scope=scope, arm=arm, seed=job['seed'], client=client['id'], queries=q,
                                    context=context, candidate=candidate, eligible=out['eligible'], J=out['J'],
                                    relative_gap=gap, success=gap is not None and gap <= .05)
                                cells.append(row)
                                values.append(row)
                            complete = all(v['eligible'] for v in values)
                            units.append(dict(scope=scope, arm=arm, seed=job['seed'], client=client['id'], queries=q,
                                contexts=len(values), context_success=np.mean([v['success'] for v in values]),
                                eligible_coverage=np.mean([v['eligible'] for v in values]), complete_eligible=complete,
                                failed_requests=sum(not e['eligible'] for e in local),
                                J=np.mean([v['J'] for v in values]) if complete else np.nan))
    return pd.DataFrame(units), pd.DataFrame(cells), dict(**paid_counts, maximum_BO_score_error=max_score_error)


def figure(summary, cdf):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'svg.fonttype': 'none', 'axes.spines.top': False,
                         'axes.spines.right': False, 'savefig.bbox': 'tight'})
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8), constrained_layout=True)
    colors = {'A0.5': '#63758b', 'B0.5': '#ad7c31', 'D0.5': '#007f79', 'E0.5': '#8163ac'}
    fixed = summary.loc['fixed_24_contexts']
    for arm, color in colors.items():
        rows = fixed.loc[arm]
        axes[0].plot(rows.index, rows.context_success_percent, 'o-', color=color,
                     label=arm[0], linewidth=1.8, markersize=4)
        end = rows.loc[100]
        x, y = end.context_success_percent, 100 * end.failed_paid_requests / 9000
        axes[1].scatter([x], [y], color=color, s=45, zorder=3)
        axes[1].annotate(arm[0], (x, y), xytext=(6, 5), textcoords='offset points', color=color, weight='bold')
        points = cdf[cdf.arm == arm].sort_values('tolerance')
        axes[2].plot(100 * points.tolerance, points.success_percent, 'o-', color=color, linewidth=1.8, markersize=4)
    axes[0].set(xlabel='Paid tests per client', ylabel='Near-reference context success [%]',
                xticks=[24, 50, 100], ylim=(0, 100), title='Common exploration multiplier')
    axes[0].legend(title='All methods: beta = 0.5', ncol=4, frameon=False, loc='upper left', fontsize=9, title_fontsize=9)
    axes[1].set(xlabel='Near-reference context success [%]', ylabel='Failed paid requests [%]',
                xlim=(64, 83), ylim=(5.5, 13), title='Quality and tuning failures at 100')
    axes[2].set(xlabel='Permitted cost gap to reference [%]', ylabel='Context success [%]',
                xticks=[2.5, 5, 10, 20], ylim=(45, 100), title='Controller-quality distribution at 100')
    axes[2].axvline(5, color='#888888', linestyle=':', linewidth=1)
    for ax in axes:
        ax.grid(alpha=.18)
    fig.savefig(OUT / 'quality_tradeoff.svg')
    plt.close(fig)


def main():
    manifest = read(RESULT / 'run_manifest.json')
    assert manifest['signature'] == read(RESULT / 'completion.json')['signature']
    assert hashlib.sha256(json.dumps({k: v for k, v in manifest.items() if k not in ('signature', 'runtime', 'git_head')}, sort_keys=True).encode()).hexdigest() == manifest['signature']
    for field in ('source_hashes', 'source_artifact_hashes'):
        for name, expected in manifest[field].items():
            assert digest(REPO / name) == expected, name
    tracked = [p for p in RESULT.rglob('*') if p.is_file()]
    tracked += [REPO / n for field in ('source_hashes', 'source_artifact_hashes') for n in manifest[field]]
    before = {str(p): digest(p) for p in tracked}
    source = read(SOURCE / 'run_manifest.json')
    assert manifest['source_signature'] == source['signature']
    for field in ('physics', 'pool', 'clients'):
        assert manifest[field] == source[field]
    assert manifest['configuration']['programmes'] == source['configuration']['programmes']
    for field in ('gp', 'model', 'hierarchical', 'initial_gp_parameters', 'context_metadata'):
        assert manifest['configuration'][field] == source['configuration'][field]
    assert set(manifest['configuration']['bonus_by_method'].values()) == {.5}
    assert manifest['historical_training_records'] == manifest['reused_paid_prefix_queries'] == 0
    outcomes, heldout = load_bank(manifest)
    refs = {r.context: dict(candidate=r.candidate, **outcomes[r.context, r.candidate])
            for r in pd.read_csv(SOURCE / 'empirical_references.csv').itertuples()}
    units, cells, paid = reconstruct(manifest, outcomes, refs)
    expected = pd.read_csv(RESULT / 'client_outcomes.csv')
    keys = ['scope', 'arm', 'queries', 'seed', 'client']
    actual, expected = units.set_index(keys).sort_index(), expected.set_index(keys).sort_index()
    assert actual.index.equals(expected.index)
    for column in ('contexts', 'context_success', 'eligible_coverage', 'failed_requests', 'J'):
        close(actual[column], expected[column], column)
    assert np.array_equal(actual.complete_eligible, expected.complete_eligible)
    summary = units.groupby(['scope', 'arm', 'queries']).agg(
        context_success_percent=('context_success', lambda x: 100 * x.mean()),
        eligible_coverage_percent=('eligible_coverage', lambda x: 100 * x.mean()),
        complete_eligible_policies=('complete_eligible', 'sum'), failed_paid_requests=('failed_requests', 'sum'),
        conditional_mean_J=('J', 'mean'))
    expected_summary = pd.read_csv(RESULT / 'budget_summary.csv').set_index(['scope', 'arm', 'queries']).sort_index()
    summary = summary.sort_index()
    for column in summary:
        close(summary[column], expected_summary[column], column)
    paired = pd.read_csv(RESULT / 'paired_comparisons.csv')
    effects = []
    fixed = units[units.scope == 'fixed_24_contexts']
    for row in paired.itertuples():
        g = fixed[fixed.queries == row.queries]
        a = g[g.arm == row.arm].set_index(['seed', 'client']).sort_index()
        b = g[g.arm == row.baseline].set_index(['seed', 'client']).sort_index()
        assert a.index.equals(b.index) and a.contexts.equals(b.contexts)
        delta = (a.context_success - b.context_success).groupby(level='seed').mean()
        close(row.success_delta_pp, 100 * delta.mean(), 'paired effect')
        assert row.positive_programmes == int((delta > 1e-12).sum())
        assert row.negative_programmes == int((delta < -1e-12).sum())
        assert row.failed_paid_requests_delta == int((a.failed_requests - b.failed_requests).sum())
        common = a.complete_eligible & b.complete_eligible
        assert row.common_complete_eligible_policies == common.sum()
        close(row.paired_mean_J_change_percent, 100 * (a.loc[common, 'J'].mean() / b.loc[common, 'J'].mean() - 1), 'paired cost')
        effects.extend(dict(queries=row.queries, arm=row.arm, baseline=row.baseline, seed=int(s), success_delta_pp=100 * d)
                       for s, d in delta.items())
    effects = pd.DataFrame(effects)
    rng = np.random.default_rng(manifest['requested']['bootstrap_seed'])
    saved_bootstrap = pd.read_csv(RESULT / 'programme_bootstrap.csv').set_index(['queries', 'arm', 'baseline'])
    for identity, group in effects.groupby(['queries', 'arm', 'baseline'], sort=True):
        values = group.sort_values('seed').success_delta_pp.to_numpy()
        draws = values[rng.integers(len(values), size=(manifest['requested']['bootstrap_repeats'], len(values)))].mean(axis=1)
        interval = np.quantile(draws, [.025, .975])
        close(interval, saved_bootstrap.loc[identity, ['lower_percentile_pp', 'upper_percentile_pp']].to_numpy(dtype=float), 'bootstrap interval')
    metadata = pd.DataFrame(manifest['configuration']['context_metadata'])[['id', 'frequency']]
    freq_units = cells.merge(metadata, left_on='context', right_on='id').groupby(
        ['scope', 'arm', 'queries', 'seed', 'client', 'frequency']).agg(success=('success', 'mean'), coverage=('eligible', 'mean'))
    frequency = freq_units.groupby(['scope', 'arm', 'queries', 'frequency']).mean() * 100
    saved_frequency = pd.read_csv(RESULT / 'frequency_summary.csv').set_index(['scope', 'arm', 'queries', 'frequency']).sort_index()
    close(frequency.success, saved_frequency.context_success_percent, 'frequency success')
    close(frequency.coverage, saved_frequency.eligible_coverage_percent, 'frequency eligibility')
    cdf = []
    scored = cells[(cells.scope == 'fixed_24_contexts') & (cells.queries == 100)]
    for tolerance in (.025, .05, .1, .2):
        for arm, group in scored.groupby('arm'):
            means = group.assign(hit=group.eligible & (group.relative_gap <= tolerance)).groupby(['seed', 'client']).hit.mean()
            cdf.append(dict(arm=arm, tolerance=tolerance, success_percent=100 * means.mean()))
    final = fixed[fixed.queries == 100].groupby(['arm', 'seed']).agg(
        context_success_percent=('context_success', lambda x: 100 * x.mean()),
        failed_paid_requests=('failed_requests', 'sum'), complete_eligible_policies=('complete_eligible', 'sum'))
    assert before == {str(p): digest(p) for p in tracked}
    OUT.mkdir(parents=True, exist_ok=True)
    summary.reset_index().to_csv(OUT / 'verified_budget_summary.csv', index=False)
    pd.DataFrame(cdf).to_csv(OUT / 'gap_thresholds_100.csv', index=False)
    final.reset_index().to_csv(OUT / 'programme_quality_100.csv', index=False)
    figure(summary, pd.DataFrame(cdf))
    metrics = dict(results_commit=subprocess.check_output(['git', 'log', '-1', '--format=%H', '--',
        RESULT.relative_to(REPO).as_posix()], cwd=REPO, text=True).strip(), analysis_script_sha256=digest(Path(__file__)),
        signature=manifest['signature'], **paid, **heldout,
        client_checkpoint_rows_reconstructed=len(units), summary_rows_reproduced=len(summary),
        paired_contrasts_checked=len(paired), programme_bootstrap_intervals_checked=len(saved_bootstrap),
        frequency_rows_reproduced=len(saved_frequency), source_fingerprints_unchanged=True,
        new_simulator_calls=0, new_GP_optimizations=0, independent_acquisition_choice_replay=False,
        collection_decision_replay_record=read(RESULT / 'verification.json')['all_new_decisions_and_packets_replayed'])
    (OUT / 'verification.json').write_text(json.dumps(metrics, indent=2) + '\n')
    print(json.dumps(metrics, indent=2))
    print(summary.loc['fixed_24_contexts'].to_string())
    print(pd.DataFrame(cdf).pivot(index='arm', columns='tolerance', values='success_percent').to_string())


if __name__ == '__main__':
    main()

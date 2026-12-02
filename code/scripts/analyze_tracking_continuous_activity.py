"""Read-only activity/tracking analysis of the frozen continuous-driving study.

Reports all completed cases and common eligible cases, both pooled physical
metrics and the original equal-programme percentage estimand. No new rollout.
Tracking margins are illustrative unless explicitly supplied by the user.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

import analyze_tracking_continuous_driving as source

OUT = source.REPO/'docs/analysis/continuous_activity'
PAIRS = source.PAIRS
METRICS = ['rms_rate_deg_s', 'rmse_y', 'peak_y', 'rms_steer_deg', 'J',
           'boundary_mean_rate_deg_s', 'boundary_mean_rmse_y']
REPEATS = 20000
SEED = 59186


def summarize(frame, scope, cohort, candidate, baseline):
    keys = ['case', 'seed', 'client', 'route', 'repeat']
    a = frame[frame['mode'] == candidate]
    b = frame[frame['mode'] == baseline]
    joined = a.merge(b, on=keys, suffixes=('_a', '_b'), validate='one_to_one')
    mask = joined.complete_a & joined.complete_b
    if cohort == 'common_eligible':
        mask &= joined.eligible_a & joined.eligible_b
    selected = joined[mask]
    n = len(selected)
    seeds = list(range(10100, 10110))
    counts = selected.groupby('seed').size().reindex(seeds, fill_value=0).to_numpy()
    identity = '|'.join(map(str, [SEED, scope, cohort, candidate, baseline]))
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(identity.encode()).digest()[:4], 'little'))
    draw = rng.integers(0, 10, (REPEATS, 10))
    draw = draw[counts[draw].sum(axis=1) > 0] if n else None
    rows, units = [], []
    for metric in METRICS:
        x = selected.groupby('seed')[metric+'_a'].sum().reindex(seeds, fill_value=0).to_numpy()
        y = selected.groupby('seed')[metric+'_b'].sum().reindex(seeds, fill_value=0).to_numpy()
        row = dict(scope=scope, cohort=cohort, candidate=candidate, baseline=baseline, metric=metric,
            planned_cases=len(joined), paired_cases=n, programmes_with_pairs=int((counts > 0).sum()),
            candidate_eligible_all_cases=int(joined.eligible_a.sum()), baseline_eligible_all_cases=int(joined.eligible_b.sum()))
        if n:
            px, py = x.sum()/n, y.sum()/n
            bp = 100*(x[draw].sum(axis=1)/y[draw].sum(axis=1)-1)
            bd = (x-y)[draw].sum(axis=1)/counts[draw].sum(axis=1)
            valid = counts > 0
            effects = 100*(x[valid]/y[valid]-1)
            # Separate estimand: average programme-relative changes, as in the
            # original continuous-driving cost comparison.
            selected_draws = np.random.default_rng(int.from_bytes(hashlib.sha256((identity+metric).encode()).digest()[:4], 'little')).integers(0, len(effects), (REPEATS, len(effects)))
            eboot = effects[selected_draws].mean(axis=1)
            row.update(candidate_mean=px, baseline_mean=py, absolute_change=px-py,
                absolute_ci_low=np.quantile(bd, .025), absolute_ci_high=np.quantile(bd, .975),
                absolute_upper_one_sided95=np.quantile(bd, .95),
                pooled_change_percent=100*(px/py-1), pooled_ci_low=np.quantile(bp, .025), pooled_ci_high=np.quantile(bp, .975),
                mean_programme_change_percent=effects.mean(), programme_ci_low=np.quantile(eboot, .025),
                programme_ci_high=np.quantile(eboot, .975), programmes_lower=int((effects < -1e-12).sum()))
        else:
            row.update({name: np.nan for name in ['candidate_mean', 'baseline_mean', 'absolute_change',
                'absolute_ci_low', 'absolute_ci_high', 'absolute_upper_one_sided95', 'pooled_change_percent',
                'pooled_ci_low', 'pooled_ci_high', 'mean_programme_change_percent', 'programme_ci_low', 'programme_ci_high']})
            row['programmes_lower'] = 0
        rows.append(row)
        for i, seed in enumerate(seeds):
            units.append(dict(scope=scope, cohort=cohort, candidate=candidate, baseline=baseline,
                metric=metric, seed=seed, cases=int(counts[i]), candidate_sum=x[i], baseline_sum=y[i]))
    return rows, units, selected


def margin_rows(selected, summary, chosen_margin):
    rmse = next(r for r in summary if r['metric'] == 'rmse_y')
    values = sorted(set([1., 2., 3., 5.] + ([chosen_margin] if chosen_margin is not None else [])))
    tracking = selected.rmse_y_a-selected.rmse_y_b
    activity = selected.rms_rate_deg_s_a-selected.rms_rate_deg_s_b
    rows = []
    for margin in values:
        rows.append(dict(scope=rmse['scope'], cohort=rmse['cohort'], candidate=rmse['candidate'], baseline=rmse['baseline'],
            margin_cm=margin, user_chosen=chosen_margin is not None and margin == chosen_margin,
            paired_cases=len(selected), observed_mean_tracking_delta_cm=100*rmse['absolute_change'],
            tracking_upper_one_sided95_cm=100*rmse['absolute_upper_one_sided95'],
            descriptive_upper_bound_below_margin=bool(rmse['absolute_upper_one_sided95'] < margin/100),
            cases_within_margin=int((tracking <= margin/100).sum()),
            cases_within_margin_and_lower_rate=int(((tracking <= margin/100) & (activity < -1e-12)).sum())))
    return rows


def figures(metrics, programmes):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'svg.fonttype': 'none', 'svg.hashsalt': 'continuous-activity',
                         'axes.spines.top': False, 'axes.spines.right': False})
    primary = metrics[(metrics.scope == 'all_routes') & (metrics.cohort == 'common_eligible')]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for ax, metric, scale, label in [(axes[0], 'rms_rate_deg_s', 1., 'Steering-rate RMS difference (deg/s)'),
                                    (axes[1], 'rmse_y', 100., 'Tracking RMSE difference (cm)')]:
        for i, baseline in enumerate(['E_scheduled', 'A_scheduled', 'B_scheduled']):
            row = primary[(primary.metric == metric) & (primary.baseline == baseline)].iloc[0]
            ax.plot(scale*np.array([row.absolute_ci_low, row.absolute_ci_high]), [i, i], color='#245fb8', lw=2)
            ax.plot(scale*row.absolute_change, i, 'o', color='#245fb8')
        ax.axvline(0, color='#888888', lw=1)
        ax.set(yticks=range(3), yticklabels=['D / E (358 cases)', 'D / A (358 cases)', 'D / B (356 cases)'],
               xlabel=label, ylim=(2.6, -.6)); ax.grid(axis='x', alpha=.15)
    fig.suptitle('Continuous driving: common eligible cases, 95% programme-cluster intervals')
    fig.savefig(OUT/'activity_tracking.svg', bbox_inches='tight', metadata={'Date': None})
    fig.savefig(OUT/'activity_tracking.png', bbox_inches='tight', dpi=160); plt.close(fig)
    data = programmes[(programmes.scope == 'all_routes') & (programmes.cohort == 'common_eligible')
                      & (programmes.candidate == 'D_scheduled') & (programmes.baseline == 'E_scheduled')]
    wide = data.pivot(index='seed', columns='metric', values=['cases', 'candidate_sum', 'baseline_sum'])
    x = 100*(wide['candidate_sum']['rmse_y']-wide['baseline_sum']['rmse_y'])/wide['cases']['rmse_y']
    y = (wide['candidate_sum']['rms_rate_deg_s']-wide['baseline_sum']['rms_rate_deg_s'])/wide['cases']['rms_rate_deg_s']
    fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
    ax.scatter(x, y, color='#245fb8')
    for seed, xx, yy in zip(wide.index, x, y):
        ax.annotate(str(seed), (xx, yy), xytext=(5, 5), textcoords='offset points', fontsize=9)
    ax.axvline(0, color='#888888', lw=1); ax.axhline(0, color='#888888', lw=1)
    ax.set(xlabel='D − E mean tracking RMSE (cm)', ylabel='D − E mean steering-rate RMS (deg/s)',
           title='Paired programme effects: lower activity is not a uniform tracking guarantee')
    ax.grid(alpha=.15)
    fig.savefig(OUT/'programme_tradeoff.svg', bbox_inches='tight', metadata={'Date': None})
    fig.savefig(OUT/'programme_tradeoff.png', bbox_inches='tight', dpi=160); plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tracking-margin-cm', type=float, help='Engineering margin supplied independently of the observed result.')
    args = parser.parse_args()
    if args.tracking_margin_cm is not None and args.tracking_margin_cm <= 0:
        parser.error('Tracking margin must be positive.')
    OUT.mkdir(parents=True, exist_ok=True)
    manifest, catalogues, refs, contexts, results, frame, windows, audit, mismatches = source.audit()
    boundary = windows.groupby(['case', 'mode']).agg(boundary_mean_rate_deg_s=('rms_rate_deg_s', 'mean'),
        boundary_mean_rmse_y=('rmse_y', 'mean')).reset_index()
    frame = frame.merge(boundary, on=['case', 'mode'], validate='one_to_one')
    source.close(frame.rms_rate_deg_s, frame.rms_raw_rate_deg_s, 'rate reduction is not hidden clipping')
    rows, units, margins = [], [], []
    scopes = [('all_routes', frame)] + list(frame.groupby('route'))
    for scope, data in scopes:
        for cohort in ['all_completed', 'common_eligible']:
            for candidate, baseline in PAIRS:
                r, u, selected = summarize(data, scope, cohort, candidate, baseline)
                rows.extend(r); units.extend(u)
                if candidate == 'D_scheduled' and baseline in ['E_scheduled', 'A_scheduled', 'B_scheduled']:
                    margins.extend(margin_rows(selected, r, args.tracking_margin_cm))
    metrics, programmes = pd.DataFrame(rows), pd.DataFrame(units)
    previous = pd.read_csv(source.SOURCE/'paired_comparisons.csv')
    for row in previous.itertuples():
        actual = metrics[(metrics.scope == 'all_routes') & (metrics.cohort == 'common_eligible')
            & (metrics.metric == 'J') & (metrics.candidate == row.candidate) & (metrics.baseline == row.reference)].iloc[0]
        source.close(actual.mean_programme_change_percent, row.relative_J_percent, 'original cost estimand unchanged')
        assert actual.paired_cases == row.common_eligible_cases
    metrics.to_csv(OUT/'paired_metrics.csv', index=False)
    programmes.to_csv(OUT/'programme_sums.csv', index=False)
    pd.DataFrame(margins).to_csv(OUT/'tracking_margin_sensitivity.csv', index=False)
    figures(metrics, programmes)
    verification = source.original.read(source.SOURCE/'verification.json')
    for name, expected in verification['files'].items():
        assert source.original.digest(source.SOURCE/name) == expected, name
    source.original.save(OUT/'verification.json', dict(signature=manifest['signature'], source_commit=source.RESULT_COMMIT,
        original_cases=360, original_outcomes=2520, programme_clusters=10, bootstrap_repeats=REPEATS,
        bootstrap_seed=SEED, chosen_tracking_margin_cm=args.tracking_margin_cm,
        original_cost_point_estimates_reproduced=True, original_outputs_unchanged=True, new_rollouts=0, new_BO_queries=0,
        source_file_checks=audit['output_files'], analysis_script_sha256=source.original.digest(Path(__file__)),
        cohort_rule='All completed paired drives, plus common whole-drive eligible cases. Failed constraints remain in all-case counts.',
        aggregation_rule='Pooled case means/ratios with programme-cluster bootstrap; original mean programme percentages also reported.',
        boundary_rule='Mean of RMS values over predefined ±2.5 s boundary windows, averaged within each drive; not independent windows.',
        margin_rule='1/2/3/5 cm are sensitivity examples, not engineering choices. Optional user margin is recorded separately.'))
    primary = metrics[(metrics.scope == 'all_routes') & (metrics.candidate == 'D_scheduled')
        & (metrics.baseline == 'E_scheduled') & metrics.metric.isin(['rms_rate_deg_s', 'rmse_y'])]
    print(primary[['cohort', 'metric', 'paired_cases', 'candidate_mean', 'baseline_mean', 'pooled_change_percent',
        'pooled_ci_low', 'pooled_ci_high', 'absolute_ci_low', 'absolute_ci_high']].to_string(index=False))
    print('No new vehicle rollout or tuning query; original cost comparisons preserved.')


if __name__ == '__main__':
    main()

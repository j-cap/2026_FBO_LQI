"""Finite-budget quality, physical cost components and matched late improvements."""
import base64
import io
import json

import numpy as np
import pandas as pd

from .tracking_budget_extension_report import evaluate
from .tracking_delta_report import document
from .tracking_dense_gain import A, B, D, E, METHODS

LABELS = dict(zip(METHODS, ['A', 'B', 'D', 'E']))
COMPONENTS = ['rmse_y', 'rms_rate_deg_s', 'rms_steer_deg', 'peak_y']


def verify_archived_scores(state, results, validation, refs):
    check = dict(state, specification=dict(state['specification'], checkpoints=[24, 50, 100]))
    _, actual, _ = evaluate(check, results, validation, refs)
    ab = pd.read_csv(state['sources']['ab']['out'] / 'client_outcomes.csv')
    ab = ab[ab.arm.isin(['A0.5', 'B0.5'])].copy()
    ab['method'] = ab.arm.map({'A0.5': A, 'B0.5': B})
    de = pd.read_csv(state['sources']['de']['out'] / 'client_outcomes.csv')
    de = de[de.method.isin([D, E]) & de.queries.isin([24, 50, 100])]
    expected = pd.concat([ab, de], ignore_index=True)
    expected = expected[expected.seed.isin(actual.seed.unique())]
    keys = ['scope', 'method', 'queries', 'seed', 'client']
    expected, actual = (f.set_index(keys).sort_index() for f in (expected, actual))
    if not expected.index.equals(actual.index):
        raise RuntimeError('The archived checkpoint identities or denominators differ.')
    for key in ['contexts', 'context_success', 'eligible_coverage', 'local_ever_success',
                'fleet_ever_success', 'failed_requests', 'encountered_contexts', 'unvisited_contexts', 'J']:
        np.testing.assert_allclose(actual[key], expected[key], rtol=1e-11, atol=1e-12,
                                   equal_nan=True, err_msg='Archived score mismatch: ' + key)
    np.testing.assert_array_equal(actual.complete_eligible, expected.complete_eligible)
    return dict(archived_scores_reproduced=True, archived_client_checkpoint_rows=len(actual),
                verified_checkpoints=[24, 50, 100])


def add_components(cells, trials, bank, repeats):
    metrics = {}
    for context, _, candidate in bank:
        key = context, candidate
        if key in metrics:
            continue
        rows = [bank[context, repeat, candidate] for repeat in range(repeats)]
        complete = all(r['complete'] and r['integration_resolved'] for r in rows)
        metrics[key] = {m: float(np.mean([r[m] for r in rows])) if complete else np.nan for m in COMPONENTS}
    cells = cells.copy()
    for m in COMPONENTS:
        cells[m] = [metrics.get((r.context, r.candidate), {}).get(m, np.nan) for r in cells.itertuples()]
    eligible = cells[cells.eligible]
    np.testing.assert_allclose(eligible.J, eligible.rmse_y / .25 + eligible.rms_rate_deg_s / 10,
                               rtol=1e-11, atol=1e-12, err_msg='Physical cost decomposition differs.')
    keys = ['scope', 'method', 'queries', 'seed', 'client']
    grouped = cells.groupby(keys, sort=False)[COMPONENTS + ['relative_gap']].mean().reset_index()
    grouped = grouped.rename(columns={'relative_gap': 'mean_reference_gap'})
    trials = trials.merge(grouped, on=keys, validate='one_to_one')
    trials.loc[~trials.complete_eligible, COMPONENTS + ['mean_reference_gap']] = np.nan
    return cells, trials


def summarize(trials):
    return trials.groupby(['scope', 'method', 'queries'], sort=False).agg(
        client_runs=('client', 'size'), programmes=('seed', 'nunique'),
        context_success_percent=('context_success', lambda x: 100 * x.mean()),
        eligible_coverage_percent=('eligible_coverage', lambda x: 100 * x.mean()),
        local_ever_success_percent=('local_ever_success', lambda x: 100 * x.mean()),
        fleet_ever_success_percent=('fleet_ever_success', lambda x: 100 * x.mean()),
        complete_eligible_policies=('complete_eligible', 'sum'), failed_paid_requests=('failed_requests', 'sum'),
        conditional_mean_J=('J', 'mean'), conditional_mean_reference_gap=('mean_reference_gap', 'mean'),
        conditional_mean_rmse_y=('rmse_y', 'mean'), conditional_mean_rms_rate_deg_s=('rms_rate_deg_s', 'mean'),
        conditional_mean_rms_steer_deg=('rms_steer_deg', 'mean'), conditional_mean_peak_y=('peak_y', 'mean'),
        mean_encountered_contexts=('encountered_contexts', 'mean')).reset_index()


def paired_effect(target, control, requested, identity):
    keys = ['seed', 'client']
    t, c = (f.set_index(keys).sort_index() for f in (target, control))
    if not t.index.equals(c.index) or not t.contexts.equals(c.contexts):
        raise RuntimeError('A comparison does not have identical client/context units.')
    effects = (t.context_success - c.context_success).groupby(level='seed').mean()
    rng = np.random.default_rng(requested['bootstrap_seed'])
    draws = rng.integers(len(effects), size=(requested['bootstrap_repeats'], len(effects)))
    q = [(1 - requested['bootstrap_confidence']) / 2, (1 + requested['bootstrap_confidence']) / 2]
    success = 100 * effects.to_numpy()[draws].mean(axis=1)
    lo, hi = np.quantile(success, q)
    common = t.complete_eligible & c.complete_eligible
    row = dict(**identity, matched_client_runs=len(t), programme_units=len(effects),
        success_delta_pp=100 * float(effects.mean()), success_delta_pp_low=float(lo), success_delta_pp_high=float(hi),
        positive_programmes=int((effects > 1e-12).sum()), common_complete_eligible_policies=int(common.sum()),
        failed_requests_delta=int(t.failed_requests.sum() - c.failed_requests.sum()),
        complete_eligible_policies_delta=int(t.complete_eligible.sum() - c.complete_eligible.sum()))
    for metric, effect_name, ratio, scale in [('J', 'J_change_percent', True, 100),
            ('rmse_y', 'rmse_change_cm', False, 100),
            ('rms_rate_deg_s', 'rate_change_percent', True, 100),
            ('rms_steer_deg', 'steer_change_percent', True, 100),
            ('peak_y', 'peak_change_cm', False, 100)]:
        row[effect_name] = row[effect_name + '_low'] = row[effect_name + '_high'] = None
        row[metric + '_target'] = row[metric + '_baseline'] = None
        if not common.any():
            continue
        point_t, point_c = (float(f.loc[common, metric].mean()) for f in (t, c))
        row[metric + '_target'], row[metric + '_baseline'] = point_t, point_c
        sums = pd.DataFrame(dict(target=t.loc[common, metric], baseline=c.loc[common, metric], count=1)).groupby(level='seed').sum()
        sums = sums.reindex(effects.index, fill_value=0)
        bt, bc, counts = (sums[k].to_numpy()[draws].sum(axis=1) for k in ('target', 'baseline', 'count'))
        valid = counts > 0
        with np.errstate(divide='ignore', invalid='ignore'):
            boot = scale * (bt[valid] / bc[valid] - 1 if ratio else (bt[valid] - bc[valid]) / counts[valid])
        lo, hi = np.quantile(boot[np.isfinite(boot)], q)
        row[effect_name] = scale * (point_t / point_c - 1 if ratio else point_t - point_c)
        row[effect_name + '_low'], row[effect_name + '_high'] = float(lo), float(hi)
    return row


def comparison_tables(trials, requested):
    fixed = trials[trials.scope == 'fixed_24_contexts']
    between, changes = [], []
    for queries, group in fixed.groupby('queries', sort=True):
        for baseline in (A, B, E):
            between.append(paired_effect(group[group.method == D], group[group.method == baseline], requested,
                dict(queries=int(queries), method=D, baseline=baseline)))
    late = sorted(q for q in fixed.queries.unique() if q >= 100)
    for method, group in fixed.groupby('method', sort=False):
        for i, queries in enumerate(late[1:], 1):
            for baseline in sorted({100, late[i - 1]}):
                changes.append(paired_effect(group[group.queries == queries], group[group.queries == baseline], requested,
                    dict(method=method, queries=int(queries), baseline_queries=int(baseline),
                         extra_tests=int(queries - baseline))))
    return pd.DataFrame(between), pd.DataFrame(changes)


def balanced_summary(trials):
    """One common complete cohort for every arm and every checkpoint >=100."""
    fixed = trials[(trials.scope == 'fixed_24_contexts') & (trials.queries >= 100)]
    eligible = fixed.groupby(['seed', 'client']).complete_eligible.all()
    kept = set(eligible[eligible].index)
    selected = fixed[[tuple(x) in kept for x in fixed[['seed', 'client']].to_numpy()]].copy()
    return summarize(selected), selected


def table(frame):
    frame = frame.copy()
    for name in ('method', 'baseline'):
        if name in frame:
            frame[name] = frame[name].map(lambda x: LABELS.get(x, x))
    return '<div class="table">' + frame.to_html(index=False, float_format=lambda x: f'{x:.4g}', na_rep='unavailable') + '</div>'


def write_report(state, results, validation, refs, bank):
    parity = verify_archived_scores(state, results, validation, refs)
    cells, trials, traffic = evaluate(state, results, validation, refs)
    cells, trials = add_components(cells, trials, bank, len(state['specification']['validation_seeds']))
    summary = summarize(trials)
    pairs, changes = comparison_tables(trials, state['requested'])
    balanced, balanced_units = balanced_summary(trials)
    fixed = summary[summary.scope == 'fixed_24_contexts']
    targets = []
    for method, group in fixed.groupby('method', sort=False):
        for target in state['requested']['quality_targets_percent']:
            reached = group[group.context_success_percent >= target].sort_values('queries')
            targets.append(dict(method=method, target_success_percent=target,
                first_observed_checkpoint=int(reached.queries.iloc[0]) if len(reached) else None,
                reached=bool(len(reached)), maximum_evaluated_budget=state['cfg']['queries_per_client']))
    gaps = []
    for (method, queries), group in cells[cells.scope == 'fixed_24_contexts'].groupby(['method', 'queries'], sort=False):
        values = group.loc[group.eligible & group.reference_available, 'relative_gap'].dropna()
        gaps.append(dict(method=method, queries=queries, scored_context_cells=len(group), eligible_reference_cells=len(values),
            median_gap=float(values.median()) if len(values) else None,
            q90_gap=float(values.quantile(.9)) if len(values) else None))
    thresholds = []
    for tolerance in (.05, .1, .2):
        frame = cells[cells.scope == 'fixed_24_contexts'].copy()
        frame['hit'] = frame.eligible & frame.reference_available & (frame.relative_gap <= tolerance)
        units = frame.groupby(['method', 'queries', 'seed', 'client']).hit.mean().reset_index()
        for (method, queries), group in units.groupby(['method', 'queries'], sort=False):
            thresholds.append(dict(method=method, queries=queries, tolerance=tolerance,
                context_success_percent=100 * float(group.hit.mean()), declared_primary=tolerance == .05))
    frames = dict(context_outcomes=cells, client_outcomes=trials, budget_summary=summary,
        paired_comparisons=pairs, budget_changes=changes, balanced_budget_summary=balanced,
        balanced_client_outcomes=balanced_units, quality_target_budgets=pd.DataFrame(targets),
        eligible_gap_quantiles=pd.DataFrame(gaps), threshold_sensitivity=pd.DataFrame(thresholds),
        communication_and_query_allocation=traffic,
        empirical_references=pd.DataFrame([dict(context=c, **r) for c, r in refs.items()]))
    out = state['out']
    for name, frame in frames.items():
        frame.to_csv(out / (name + '.csv'), index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    images = []
    for name, specs in [('budget_curves', [('context_success_percent', 'Near-reference context success [%]', fixed),
            ('conditional_mean_J', 'Mean J: common complete cohort', balanced)]),
            ('physical_components', [('conditional_mean_rmse_y', 'Mean lateral RMSE [m]', balanced),
            ('conditional_mean_rms_rate_deg_s', 'Mean steering-rate RMS [deg/s]', balanced)])]:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
        for ax, (metric, ylabel, frame) in zip(axes, specs):
            for method, color in zip(METHODS, ['#64748b', '#b58136', '#007d75', '#8265ad']):
                rows = frame[frame.method == method].sort_values('queries')
                ax.plot(rows.queries, rows[metric], marker='o', label=LABELS[method], color=color)
            ax.set(xlabel='Total paid tests per client and method', ylabel=ylabel)
            ax.axvline(100, color='#88939d', linestyle=':', linewidth=1)
            ax.grid(alpha=.2)
        axes[0].legend(frameon=False, ncol=4)
        fig.savefig(out / (name + '.png'), dpi=160)
        fig.savefig(out / (name + '.svg'))
        buffer = io.BytesIO()
        fig.savefig(buffer, format='png', dpi=120)
        images.append('<img alt="' + name.replace('_', ' ') + '" src="data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode() + '">')
        plt.close(fig)
    body = '<p>Matched continuation of the examined programmes to 200 tests per client. All methods use beta=0.5. A/B reuse the later common-bonus states; D/E reuse the original budget-extension states. Every existing paid history, local fit state and lossless communication cache is retained. The factory test and failed requests count toward every total.</p>'
    body += '<p>The first 100 decisions and their packet states replay without simulation or hyperparameter optimization. Archived 24/50/100 scores are independently reconstructed before new results are reported. This is a budget diagnostic on the existing cohort, not fresh independent confirmation or a certificate of convergence.</p>'
    body += images[0] + images[1]
    body += '<h2>Fixed original-context learning curves</h2><p>The same distinct contexts from each client’s first 24 assignments are scored at every budget, with contexts averaged within clients and programmes weighted equally. Success requires all four held-out repeats to be eligible and mean cost within 5% of the frozen finite-pool reference. Missing and ineligible recommendations remain unsuccessful.</p>' + table(fixed)
    body += '<h2>Matched method comparisons</h2><p>D versus A/B/E at each checkpoint. Success uses all matched clients. Physical costs compare the same common complete eligible policies, with their counts shown. Negative cost, rate and RMSE changes favor D. The intervals resample complete programme clusters; they are descriptive on this examined cohort.</p>' + table(pairs)
    body += '<h2>What do extra tests buy?</h2><p>Changes from 100 and from the previous evaluated checkpoint. Tracking and steering-rate effects distinguish useful physical improvement from merely crossing the success threshold. Each contrast has its own common eligible cohort, so these pairwise cost effects are not a single balanced learning curve.</p>' + table(changes)
    body += '<h2>Balanced late-budget cost components</h2><p>The cost-component plots and table condition on one common client cohort that is complete and eligible for every method at every checkpoint from 100 onward. This keeps the plotting cohort fixed, but conditions on future eligibility. Read it alongside the unconditional success and eligibility counts above; it is not the primary population result.</p>' + table(balanced)
    body += '<h2>Budget to reach a quality level</h2><p>The first observed checkpoint at 80% or 90% aggregate context success is reported. It is not an interpolated crossing time or a guarantee for every client. Unreached targets remain unavailable.</p>' + table(frames['quality_target_budgets'])
    body += '<h2>Cost-gap and threshold diagnostics</h2><p>Gap quantiles are descriptive over eligible context cells with a reference, rather than equal-client averages. The primary success threshold stays 5%; 10% and 20% are sensitivity views. The reference bank remains fixed even if a newly found gain outperforms its empirical reference.</p>' + table(frames['eligible_gap_quantiles']) + table(frames['threshold_sensitivity'])
    body += '<h2>Full-grid and evolving-context coverage</h2>' + table(summary[summary.scope != 'fixed_24_contexts'])
    body += '<h2>Query allocation and communication</h2><p>No local gain/context pair is tested twice. Duplicate physical simulations across method requests may be cached, while every method request remains charged. Only D receives the fleet cost stream. Traffic at a checkpoint excludes its own final publication, which remains available for the next decision.</p>' + table(traffic)
    body += '<h2>Evaluation provenance</h2><p>Both archived four-repeat banks are reused by the evaluator. Only missing rows are simulated, after live decisions finish. Evaluator labels and reference winners are absent from live-worker payloads. Objective decomposition is checked as J = RMSE(e_y)/0.25 m + RMS(applied steering rate)/(10 deg/s). Lower activity is not a measurement of actuator energy.</p>'
    body += '<p>Study signature: <code>' + state['signature'] + '</code>. Counts, paired effects, physical components and provenance accompany this report as CSV/JSON files.</p>'
    title = '100-to-200-test matched budget continuation' if state['specification']['mode'] != 'smoke' else '200-test continuation SMOKE: software checks only'
    (out / 'report.html').write_text(document(title, body), encoding='utf-8')
    (out / 'budget_readout.json').write_text(json.dumps(dict(**parity, confirmation_claim=False,
        primary_scope='fixed_24_contexts', checkpoints=state['specification']['checkpoints'], all_methods_beta=.5,
        convergence_claim=False, quality_target_interpolation=False,
        uncertainty='Programme-cluster percentile bootstrap on the examined cohort.',
        next_step='Assess material cost/component improvements and matched budget effects; do not extend automatically.'), indent=2) + '\n', encoding='utf-8')
    return frames

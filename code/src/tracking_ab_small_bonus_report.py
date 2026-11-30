"""Six-arm sensitivity report with paired costs and fixed context denominators."""
import base64
from html import escape
import io
import json

import numpy as np
import pandas as pd

from .tracking_budget_extension_report import evaluate
from .tracking_delta_report import bootstrap_effects, document
from .tracking_dense_gain import A, B, D, E

ARMS = ['A0.5', 'A2', 'B0.5', 'B2', 'D0.5', 'E0.5']
LABELS = {'A0.5': 'A: local GP, beta=0.5 (new)', 'A2': 'A: local GP, beta=2 (archived)',
    'B0.5': 'B: local mean + GP, beta=0.5 (new)', 'B2': 'B: local mean + GP, beta=2 (archived)',
    'D0.5': 'D: shared-cost GP, beta=0.5 (archived)', 'E0.5': 'E: matched local GP, beta=0.5 (archived)'}
CONTRASTS = [('A0.5', 'A2', 'A exploration sensitivity'), ('B0.5', 'B2', 'B exploration sensitivity'),
    ('D0.5', 'A0.5', 'Common-bonus practical comparison'), ('D0.5', 'B0.5', 'Common-bonus practical comparison'),
    ('D0.5', 'E0.5', 'Existing matched cost-sharing comparison'),
    ('D0.5', 'A2', 'Existing practical comparison'), ('D0.5', 'B2', 'Existing practical comparison')]


def label_frame(frame, new):
    mapping = {A: 'A0.5', B: 'B0.5'} if new else {A: 'A2', B: 'B2', D: 'D0.5', E: 'E0.5'}
    frame = frame.copy()
    frame['arm'] = frame.method.map(mapping)
    if frame.arm.isna().any():
        raise RuntimeError('Unexpected arm in the sensitivity report.')
    frame['cost_bonus'] = frame.arm.map({'A0.5': .5, 'A2': 2., 'B0.5': .5, 'B2': 2., 'D0.5': .5, 'E0.5': .5})
    frame['origin'] = 'new' if new else 'archived'
    return frame


def verify_archived_scores(state, controls, validation, refs):
    """Recompute the archived saved checkpoints before mixing old/new arms."""
    check = dict(state, specification=dict(state['specification'], checkpoints=[24, 25, 50, 100]))
    _, actual, _ = evaluate(check, controls, validation, refs)
    expected = pd.read_csv(state['source_out'] / 'client_outcomes.csv')
    expected = expected[expected.seed.isin([r['seed'] for r in controls])]
    keys = ['scope', 'method', 'queries', 'seed', 'client']
    actual = actual.set_index(keys).sort_index()
    expected = expected.set_index(keys).sort_index()
    if not actual.index.equals(expected.index):
        raise RuntimeError('Archived score identities or context denominators differ.')
    numeric = ['contexts', 'context_success', 'eligible_coverage', 'local_ever_success',
        'fleet_ever_success', 'failed_requests', 'encountered_contexts', 'unvisited_contexts', 'J']
    for key in numeric:
        np.testing.assert_allclose(actual[key], expected[key], rtol=1e-11, atol=1e-12, equal_nan=True,
                                   err_msg='Archived score mismatch: ' + key)
    if not np.array_equal(actual.complete_eligible, expected.complete_eligible):
        raise RuntimeError('Archived complete-policy eligibility differs.')
    return dict(archived_scores_reproduced=True, archived_client_checkpoint_rows=len(actual),
                verified_checkpoints=[24, 25, 50, 100])


def comparisons(trials):
    rows, units = [], []
    fixed = trials[trials.scope == 'fixed_24_contexts']
    for queries, group in fixed.groupby('queries', sort=True):
        for arm, baseline, role in CONTRASTS:
            target = group[group.arm == arm].set_index(['seed', 'client']).sort_index()
            control = group[group.arm == baseline].set_index(['seed', 'client']).sort_index()
            if not target.index.equals(control.index) or not target.contexts.equals(control.contexts):
                raise RuntimeError('Comparison is not paired on identical client/context denominators.')
            effects = (target.context_success - control.context_success).groupby(level='seed').mean()
            common = target.complete_eligible & control.complete_eligible
            jt = float(target.loc[common, 'J'].mean()) if common.any() else None
            jc = float(control.loc[common, 'J'].mean()) if common.any() else None
            rows.append(dict(queries=queries, arm=arm, baseline=baseline, role=role,
                programme_units=len(effects), matched_client_runs=len(target),
                success_delta_pp=100 * float(effects.mean()), worst_programme_delta_pp=100 * float(effects.min()),
                positive_programmes=int((effects > 1e-12).sum()), negative_programmes=int((effects < -1e-12).sum()),
                failed_paid_requests_delta=int(target.failed_requests.sum() - control.failed_requests.sum()),
                eligible_coverage_delta_pp=100 * float((target.eligible_coverage - control.eligible_coverage).mean()),
                complete_eligible_policies_delta=int(target.complete_eligible.sum() - control.complete_eligible.sum()),
                common_complete_eligible_policies=int(common.sum()), paired_mean_J_arm=jt, paired_mean_J_baseline=jc,
                paired_mean_J_change_percent=100 * (jt / jc - 1) if jt is not None else None))
            units.extend(dict(queries=queries, arm=arm, baseline=baseline, seed=int(seed),
                              success_delta_pp=100 * float(effect)) for seed, effect in effects.items())
    return pd.DataFrame(rows), pd.DataFrame(units)


def summary_table(trials):
    return trials.groupby(['scope', 'arm', 'cost_bonus', 'origin', 'queries'], sort=False).agg(
        client_runs=('client', 'size'), programmes=('seed', 'nunique'),
        context_success_percent=('context_success', lambda x: 100 * x.mean()),
        eligible_coverage_percent=('eligible_coverage', lambda x: 100 * x.mean()),
        complete_eligible_policies=('complete_eligible', 'sum'), failed_paid_requests=('failed_requests', 'sum'),
        conditional_mean_J=('J', 'mean'), mean_encountered_contexts=('encountered_contexts', 'mean')).reset_index()


def table(frame):
    frame = frame.copy()
    for key in ('arm', 'baseline'):
        if key in frame:
            frame[key] = frame[key].map(lambda x: LABELS.get(x, x))
    return '<div class="table">' + frame.to_html(index=False, float_format=lambda x: f'{x:.4g}', na_rep='unavailable') + '</div>'


def write_report(state, results, controls, validation, refs):
    parity = verify_archived_scores(state, controls, validation, refs)
    new_frames = evaluate(state, results, validation, refs)
    old_frames = evaluate(state, controls, validation, refs)
    cells, trials, traffic = [pd.concat([label_frame(new, True), label_frame(old, False)], ignore_index=True)
                             for new, old in zip(new_frames, old_frames)]
    summary = summary_table(trials)
    pairs, units = comparisons(trials)
    uncertainty = bootstrap_effects(units, state['requested'], ['queries', 'arm', 'baseline'])
    context = cells.merge(pd.DataFrame(state['cfg']['context_metadata'])[['id', 'speed', 'frequency']],
                          left_on='context', right_on='id', validate='many_to_one')
    frequency_units = context.groupby(['scope', 'arm', 'queries', 'seed', 'client', 'frequency'], sort=False).agg(
        success=('success', 'mean'), eligible_coverage=('eligible', 'mean')).reset_index()
    frequency = frequency_units.groupby(['scope', 'arm', 'queries', 'frequency'], sort=False).agg(
        context_success_percent=('success', lambda x: 100 * x.mean()),
        eligible_coverage_percent=('eligible_coverage', lambda x: 100 * x.mean())).reset_index()
    modes = []
    for new, records in ((True, results), (False, controls)):
        for result in records:
            for method, data in result['state']['methods'].items():
                arm = ({A: 'A0.5', B: 'B0.5'} if new else {A: 'A2', B: 'B2', D: 'D0.5', E: 'E0.5'})[method]
                for queries in state['specification']['checkpoints']:
                    events = data['events'][:queries * len(state['clients'])]
                    for mode in sorted({e['mode'] for e in events}):
                        subset = [e for e in events if e['mode'] == mode]
                        modes.append(dict(arm=arm, seed=result['seed'], queries=queries, mode=mode,
                            paid_requests=len(subset), failed_requests=sum(not e['eligible'] for e in subset)))
    frames = dict(context_outcomes=cells, client_outcomes=trials, budget_summary=summary,
        paired_comparisons=pairs, per_programme_comparisons=units, programme_bootstrap=uncertainty,
        frequency_units=frequency_units, frequency_summary=frequency,
        communication_and_query_allocation=traffic, query_modes=pd.DataFrame(modes),
        empirical_references=pd.DataFrame([dict(context=c, **r) for c, r in refs.items()]))
    out = state['out']
    out.mkdir(parents=True, exist_ok=True)
    for name, frame in frames.items():
        frame.to_csv(out / (name + '.csv'), index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), constrained_layout=True)
    colors = {'A0.5': '#63758b', 'A2': '#63758b', 'B0.5': '#ad7c31', 'B2': '#ad7c31',
              'D0.5': '#007f79', 'E0.5': '#8163ac'}
    fixed = summary[summary.scope == 'fixed_24_contexts']
    for arm in ARMS:
        rows = fixed[fixed.arm == arm].sort_values('queries')
        style = '--' if arm in ('A2', 'B2') else '-'
        label = arm.replace('0.5', ' (beta=0.5)').replace('2', ' (beta=2)')
        axes[0].plot(rows.queries, rows.context_success_percent, style, marker='o', color=colors[arm], label=label)
        denominator = rows.queries * rows.client_runs
        axes[1].plot(rows.queries, 100 * rows.failed_paid_requests / denominator,
                     style, marker='o', color=colors[arm], label=label)
    axes[0].set_ylabel('Near-reference context success [%]')
    axes[0].set_ylim(-2, 102)
    axes[1].set_ylabel('Failed paid requests [%]')
    for ax in axes:
        ax.set_xlabel('Total paid tests per client and arm')
        ax.set_xticks(state['specification']['checkpoints'])
        ax.grid(alpha=.2)
    axes[0].legend(frameon=False, fontsize=8, ncol=2)
    fig.savefig(out / 'bonus_comparison.png', dpi=180)
    image = io.BytesIO()
    fig.savefig(image, format='png', dpi=130)
    plt.close(fig)
    body = '<p><strong>Question:</strong> can A and B use the same cost-uncertainty multiplier, beta=0.5, as D and E? Only A/B0.5 are new physical tuning runs. A2/B2/D0.5/E0.5 are archived matched controls.</p>'
    body += '<p>Each new arm starts with empty histories, unfitted initial GP states and an empty peer catalogue. One factory test is charged. Every failure and paid peer verification consumes the same budget. No archived paid prefix or evaluator label initializes a new learner.</p>'
    body += '<p>Programmes, online noise, public gains, local models, fitting schedules, cost, eligibility rules and every-round lossless peer exchange match the frozen study. Each arm builds its own peer catalogue. All live decisions finish before evaluator labels are accessed.</p>'
    body += table(pd.DataFrame([dict(arm=a, role=LABELS[a]) for a in ARMS]))
    body += '<img alt="Matched bonus sensitivity: context success and failed paid requests" src="data:image/png;base64,' + base64.b64encode(image.getvalue()).decode() + '">'
    body += '<h2>Fixed original-context budget curves</h2><p>Score each vehicle on its distinct contexts from the original first 24 assignments at every checkpoint. Average contexts within each vehicle, then vehicles and programmes equally. A missing or ineligible recommendation remains unsuccessful. Success requires eligibility in all four held-out repeats and mean J within 5% of the fixed empirical reference; this reference is not a certified optimum.</p>'
    body += table(fixed)
    body += '<h2>Paired effects and tradeoffs</h2><p>Read A0.5 minus A2 and B0.5 minus B2 first, then D0.5 against the common-bonus baselines. Success changes are percentage points. Negative failed-request and cost changes favor the first arm. Cost changes compare the ratio of mean J on the same complete eligible client policies, with the denominator shown. Eligibility and failures remain visible even if success improves.</p>'
    body += table(pairs) + table(uncertainty)
    body += '<p>Intervals resample the ten programme-level paired effects, not 90 dependent vehicles. They are descriptive sensitivity evidence on an examined cohort and reused evaluation seeds. This experiment does not select a winning beta automatically or constitute independent confirmation. A tradeoff must be reported as a tradeoff.</p>'
    body += '<h2>Frequency dependence</h2>' + table(frequency[frequency.scope == 'fixed_24_contexts'])
    body += '<h2>Full operating grid</h2>' + table(summary[summary.scope == 'full_18_contexts'])
    body += '<h2>Contexts encountered by the current budget</h2>' + table(summary[summary.scope == 'encountered_by_budget'])
    body += '<h2>Query allocation and traffic</h2><p>Traffic excludes publication after each checkpoint’s final decision. All six arms use paid peer verification; only archived D also shares cost observations.</p>' + table(traffic)
    body += '<h2>Evaluation and implementation checks</h2><p>The beta=2 compatibility gate replays each archived A/B 24-test prefix without a new rollout or GP optimization. New A/B decisions and catalogue packets are replayed with their logged fits. Frozen archived control scores at 24/25/50/100 are recomputed and must agree before this report is written. Exact archived held-out rows are reused, while missing gain/context/repeat rows are simulated only after live decisions.</p>'
    body += '<p>Study signature: <code>' + escape(state['signature']) + '</code>. Machine-readable tables accompany this report. No new calibration bank is generated.</p>'
    title = 'A/B beta=0.5: paired exploration sensitivity' if state['specification']['mode'] != 'smoke' else 'A/B beta=0.5 SMOKE: software verification only'
    (out / 'report.html').write_text(document(title, body), encoding='utf-8')
    readout = dict(confirmation_claim=False, beta_selected_automatically=False,
        primary_scope='fixed_24_contexts', checkpoints=state['specification']['checkpoints'],
        new_methods=['A0.5', 'B0.5'], archived_controls=['A2', 'B2', 'D0.5', 'E0.5'],
        **parity, interpretation='Assess success, failures, complete eligibility and paired costs jointly before freezing deployment baselines.')
    (out / 'sensitivity_readout.json').write_text(json.dumps(readout, indent=2) + '\n', encoding='utf-8')
    return frames

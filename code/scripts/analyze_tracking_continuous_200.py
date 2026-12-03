"""Audit and interpret saved 100/200-test road outcomes, without new rollouts."""
from copy import deepcopy
import json
from pathlib import Path

import tracking_continuous_200 as experiment  # Set BLAS threads before NumPy.
import numpy as np
import pandas as pd

from src.tracking_continuous_200_report import statistics, COLORS
from src.tracking_delta_report import document

OUT = experiment.REPO / 'docs/analysis/continuous_200'
SOURCE_COMMIT = 'b342bfb74d1444fbc2444b20c19cded7a52fc63c'
SOURCE_URL = 'https://github.com/j-cap/2026_FBO_LQI/tree/' + SOURCE_COMMIT


def same_table(actual, path, keys):
    saved = pd.read_csv(path)
    actual = actual.copy()
    for column in actual.select_dtypes(include='object'):
        actual[column] = actual[column].map(lambda x: str(x) if isinstance(x, (list, dict, tuple)) else x)
    pd.testing.assert_frame_equal(
        actual.set_index(keys).sort_index().sort_index(axis=1).fillna(''),
        saved.set_index(keys).sort_index().sort_index(axis=1).fillna(''),
        check_dtype=False, check_exact=False, rtol=1e-10, atol=1e-12)


def ledger_check(state):
    out = state['out']
    verification = experiment.read(out / 'verification.json')
    completion = experiment.read(out / 'completion.json')
    for record in (verification, completion):
        if (record['signature'] != state['signature'] or record['complete_cases'] != 360
                or record['new_logical_drives'] != 1440 or record['archived_drives_reused'] != 1800):
            raise RuntimeError('The complete main-study record differs.')
    if not verification['all_case_fingerprints_passed'] or verification['new_BO_queries'] != 0:
        raise RuntimeError('The frozen source verification is incomplete.')
    actual = {p.relative_to(out).as_posix() for p in out.rglob('*') if p.is_file()
              and p.name not in ('verification.json', 'completion.json') and not p.name.endswith('.tmp')}
    if actual != set(verification['files']):
        raise RuntimeError('The source output ledger is not exhaustive.')
    for name, expected in verification['files'].items():
        if experiment.digest(out / name) != expected:
            raise RuntimeError('A source output changed: ' + name)
    return verification


def audit():
    state = experiment.setup()
    experiment.verify_inputs(state)
    results, _ = experiment.completed(state, require_all=True)
    manifest = experiment.read(state['out'] / 'run_manifest.json')
    verified = ledger_check(state)
    rows, windows = [], []
    trace_checks = 0
    for result in results:
        job = result['job']
        case = f'{job["seed"]}/{job["client"]}/{job["route"]}/{job["repeat"]}'
        rows.extend(dict(case=case, **job, mode=r['candidate'],
            **{k: v for k, v in r.items() if k not in ('candidate', 'noise_seed')}) for r in result['outcomes'])
        windows.extend(dict(case=case, **job, **r) for r in result['windows'])
        if 'trace_file' in result:
            with np.load(state['out'] / result['trace_file'], allow_pickle=False) as archive:
                steering = archive['control'][:, :, 0]
                rate = np.diff(np.vstack([np.zeros((1, len(experiment.MODES))), steering]), axis=0) / state['physics']['dt']
                reconstructed = dict(rmse_y=np.sqrt(np.mean(archive['ey'] ** 2, axis=0)),
                    rms_rate_deg_s=np.rad2deg(np.sqrt(np.mean(rate ** 2, axis=0))),
                    rms_steer_deg=np.rad2deg(np.sqrt(np.mean(steering ** 2, axis=0))))
            for name, values in reconstructed.items():
                np.testing.assert_allclose(values, [r[name] for r in result['outcomes']], rtol=1e-11, atol=1e-12)
                trace_checks += len(values)
    frame, window_frame = pd.DataFrame(rows), pd.DataFrame(windows)
    same_table(frame, state['out'] / 'outcomes.csv', ['case', 'mode'])
    same_table(window_frame, state['out'] / 'transition_windows.csv.gz',
               ['case', 'mode', 'maneuver', 'boundary'])
    summary, paired, units = statistics(frame, manifest)
    same_table(summary, state['out'] / 'summary.csv', ['mode'])
    same_table(paired, state['out'] / 'paired_comparisons.csv', ['candidate', 'reference', 'cohort'])
    same_table(units, state['out'] / 'paired_programme_sums.csv', ['candidate', 'reference', 'cohort', 'seed'])
    for name, limit in [('peak_y', 'peak_lateral_error_m'), ('peak_beta_deg', 'peak_beta_deg'),
                        ('peak_speed_error', 'peak_speed_error_m_s')]:
        if (frame.loc[frame.eligible, name] > state['physics']['feasibility'][limit] + 1e-12).any():
            raise RuntimeError('An eligible drive exceeds a physical state limit.')
    if any(not r['noise_hash_matches_archive'] for r in results):
        raise RuntimeError('This pushed archive unexpectedly contains unmatched noise arrays.')
    print('All 360 case/archive pairs, source file hashes, 3,240 outcomes, boundary windows and bootstrap tables reproduced.', flush=True)
    return state, manifest, results, frame, summary, paired, dict(
        source_signature=state['signature'], source_commit=SOURCE_COMMIT,
        source_output_files_checked=len(verified['files']), cases=360, outcomes=len(frame),
        new_drives=1440, reused_drives=1800, bitwise_noise_matches=360,
        representative_trace_metric_checks=trace_checks, window_rows=len(window_frame),
        all_saved_tables_reproduced=True, new_rollouts=0, new_BO_queries=0,
        programme_clusters=10, bootstrap_repeats=manifest['configuration']['bootstrap_repeats'])


def additional_tables(frame, manifest):
    route_pairs = []
    for route, group in frame.groupby('route', sort=False):
        sub = deepcopy(manifest)
        sub['jobs'] = [j for j in manifest['jobs'] if j['route'] == route]
        _, comparisons, _ = statistics(group, sub)
        comparisons.insert(0, 'route', route)
        route_pairs.append(comparisons)
    programme_rows, leave_one_out, wins, decomposition = [], [], [], []
    for reference in ['E_200', 'A_200', 'B_200', 'D_100']:
        a = frame[frame['mode'] == 'D_200'].set_index('case').sort_index()
        b = frame[frame['mode'] == reference].set_index('case').reindex(a.index)
        if not (a.complete & b.complete).all() or not (a.seed == b.seed).all():
            raise RuntimeError('The intended complete paired diagnostics differ.')
        delta = a[['J', 'rmse_y', 'rms_rate_deg_s']] - b[['J', 'rmse_y', 'rms_rate_deg_s']]
        for seed in sorted(a.seed.unique()):
            select = a.seed == seed
            row = dict(candidate='D_200', reference=reference, seed=int(seed), cases=int(select.sum()))
            for metric in delta:
                ma, mb = a.loc[select, metric].mean(), b.loc[select, metric].mean()
                row[metric + '_delta'] = (ma - mb) * (100 if metric == 'rmse_y' else 1)
                row[metric + '_percent'] = 100 * (ma / mb - 1)
            programme_rows.append(row)
            outside = ~select
            leave_one_out.append(dict(candidate='D_200', reference=reference, omitted_seed=int(seed),
                J_pooled_percent=100 * (a.loc[outside, 'J'].mean() / b.loc[outside, 'J'].mean() - 1)))
        for metric in delta:
            means = delta.assign(seed=a.seed).groupby('seed')[metric].mean()
            wins.append(dict(candidate='D_200', reference=reference, metric=metric,
                drives_lower=int((delta[metric] < -1e-12).sum()), drives=len(delta),
                programmes_lower=int((means < -1e-12).sum()), programmes=len(means)))
        tracking = (a.rmse_y.mean() - b.rmse_y.mean()) / manifest['physics']['score']['lateral_scale_m']
        activity = (a.rms_rate_deg_s.mean() - b.rms_rate_deg_s.mean()) / manifest['physics']['score']['steer_rate_scale_deg_s']
        total = a.J.mean() - b.J.mean()
        np.testing.assert_allclose(tracking + activity, total, rtol=1e-12, atol=1e-12)
        decomposition.append(dict(candidate='D_200', reference=reference,
            tracking_cost_change=tracking, rate_cost_change=activity, total_cost_change=total))
    return pd.concat(route_pairs, ignore_index=True), pd.DataFrame(programme_rows), \
        pd.DataFrame(leave_one_out), pd.DataFrame(wins), pd.DataFrame(decomposition)


def catalogue_changes(state):
    path = state['archive_dir'] / 'catalogues.json'
    if experiment.digest(path) != experiment.read(state['archive_dir'] / 'run_manifest.json')['catalogue_file_sha256']:
        raise RuntimeError('The original paid gain catalogue changed.')
    old = experiment.read(path)
    rows = []
    for identity, methods in state['catalogues'].items():
        for method, catalogue in methods.items():
            previous = {r['context']: r for r in old[identity][method]}
            for current in catalogue:
                before = previous[current['context']]
                rows.append(dict(programme=int(identity.split('/')[0]), client=int(identity.split('/')[1]),
                    method=method, context=current['context'], previous=before['candidate'],
                    current=current['candidate'], changed=current['candidate'] != before['candidate'],
                    paid_query=current['paid_query']))
    return pd.DataFrame(rows)


def figures(summary, paired, programmes):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'svg.fonttype': 'none', 'svg.hashsalt': 'continuous-200-analysis',
                         'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), constrained_layout=True)
    selected = paired[(paired.candidate == 'D_200') & (paired.cohort == 'common_eligible')]
    for ax, metric, suffix, label in [(axes[0], 'J', 'pooled', 'Combined cost change [%]'),
            (axes[1], 'rmse_y', 'delta', 'Tracking RMSE change [cm]'),
            (axes[2], 'rms_rate_deg_s', 'pooled', 'Steering-rate RMS change [%]')]:
        for i, reference in enumerate(['E_200', 'A_200', 'B_200']):
            row = selected[selected.reference == reference].iloc[0]
            point = row[metric + ('_delta' if suffix == 'delta' else '_pooled_percent')]
            low, high = row[metric + '_' + suffix + '_low'], row[metric + '_' + suffix + '_high']
            ax.plot([low, high], [i, i], color=COLORS['D'], lw=2)
            ax.plot(point, i, 'o', color=COLORS['D'])
        ax.axvline(0, color='#888888', lw=1)
        ax.set(yticks=range(3), yticklabels=['D vs E', 'D vs A', 'D vs B'], ylim=(2.6, -.6), xlabel=label)
        ax.grid(axis='x', alpha=.15)
    fig.suptitle('200 tests: matched means and 95% intervals from ten programme clusters')
    save_figure(fig, 'paired_effects', plt)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), constrained_layout=True)
    for method in ['A', 'B', 'D', 'E']:
        values = [summary[summary['mode'] == method + '_' + str(b)].iloc[0] for b in [100, 200]]
        x = [100 * r.completed_rmse_y for r in values]
        y = [r.completed_rms_rate_deg_s for r in values]
        axes[0].annotate('', xy=(x[1], y[1]), xytext=(x[0], y[0]),
                         arrowprops=dict(arrowstyle='->', color=COLORS[method], lw=1.5))
        for i, marker in [(0, 'o'), (1, 's')]:
            axes[0].plot(x[i], y[i], marker, color=COLORS[method],
                         markerfacecolor='white' if i == 0 else COLORS[method], label=f'{method}: {[100, 200][i]}')
    axes[0].set(xlabel='Mean tracking RMSE [cm]', ylabel='Mean steering-rate RMS [deg/s]',
                title='All 360 completed cases: 100 to 200 tests')
    axes[0].legend(ncol=2, fontsize=8)
    data = programmes[programmes.reference == 'E_200']
    axes[1].scatter(data.rmse_y_delta, data.rms_rate_deg_s_delta, color=COLORS['D'])
    for r in data.itertuples():
        offset = {10104: (-6, 12), 10107: (6, -13)}.get(r.seed, (4, 4))
        axes[1].annotate(str(r.seed), (r.rmse_y_delta, r.rms_rate_deg_s_delta),
                         xytext=offset, textcoords='offset points', fontsize=8,
                         ha='right' if offset[0] < 0 else 'left')
    axes[1].axhline(0, color='#888888', lw=1)
    axes[1].axvline(0, color='#888888', lw=1)
    axes[1].set(xlabel='D minus E tracking RMSE [cm]', ylabel='D minus E steering-rate RMS [deg/s]',
                title='200 tests: each point is one programme')
    save_figure(fig, 'budget_and_programmes', plt)


def save_figure(fig, name, plt):
    fig.savefig(OUT / (name + '.svg'), bbox_inches='tight', metadata={'Date': None})
    fig.savefig(OUT / (name + '.png'), bbox_inches='tight', dpi=160)
    plt.close(fig)


def report(summary, paired, routes, wins, changes, verification):
    means = summary[summary['mode'].isin(experiment.NEW_MODES)][
        ['mode', 'cases', 'completed_rmse_y', 'completed_rms_rate_deg_s', 'completed_J', 'failed']].copy()
    means['completed_rmse_y'] *= 100
    means.columns = ['Method', 'Cases', 'Tracking RMSE [cm]', 'Steering-rate RMS [deg/s]', 'Mean J', 'Failures']
    primary = paired[(paired.candidate == 'D_200') & (paired.cohort == 'common_eligible')
                     & paired.reference.isin(['E_200', 'A_200', 'B_200'])]
    columns = ['reference', 'J_pooled_percent', 'J_pooled_low', 'J_pooled_high',
        'rmse_y_delta', 'rmse_y_delta_low', 'rmse_y_delta_high',
        'rms_rate_deg_s_pooled_percent', 'rms_rate_deg_s_pooled_low', 'rms_rate_deg_s_pooled_high']
    route_view = routes[(routes.candidate == 'D_200') & (routes.reference == 'E_200')
                        & (routes.cohort == 'common_eligible')][['route'] + columns[1:]]
    changed = changes.groupby('method').agg(catalogue_entries=('context', 'size'), changed_entries=('changed', 'sum')).reset_index()
    explanation = [
        'D now achieves lower tracking error and combined cost with the 200-test gain catalogues. The previous steering-rate headline does not carry over to this budget.',
        'All 360 paired cases are present: 1,440 new scheduled drives and 1,800 reused factory/100-test outcomes. Every 200-test method completes all cases, satisfies the recorded state limits and passes integration resolution. D and B each had two constraint failures at 100 tests; both now have zero. All 360 new noise-array hashes exactly match the corresponding archive hashes. Source files, archived baselines, raw cases, boundary diagnostics, numerical tables and their bootstrap estimates reproduce without new simulation.',
        'At 200 tests, D versus matched E has 19.02% lower mean combined cost (95% programme-cluster interval: 11.90% to 24.25% lower), and 3.74 cm lower mean tracking RMSE (2.23 to 4.98 cm lower). Its steering-rate RMS point estimate is 3.87% higher, with an interval from 2.44% lower to 8.74% higher. This is no resolved steering-rate reduction and no formal equivalence result. D has lower programme-mean cost and tracking error in 9/10 programmes, and lower drive-level cost in 293/360 pairs. These drive counts are descriptive; uncertainty uses ten programme clusters.',
        'The pooled cost advantage is 13.99% over A and 24.03% over B. The mean of within-programme percentage effects also favors D in cost against each of A/B/E, with its interval below zero. D has 5.10% higher steering-rate RMS than B (interval: 1.42% to 9.35% higher); the D/A activity interval includes zero. A general claim of using less steering input would be unsupported.',
        'D improves from 100 to 200 tests: mean RMSE falls from 16.62 to 10.97 cm, mean J from 0.8390 to 0.6104 (27.24% lower), and steering-rate RMS from 1.742 to 1.715 deg/s (1.58% lower, interval includes zero). All ten programme means improve in cost and tracking. Keeping only the 358 pairs eligible at both budgets still gives 25.96% lower cost and 5.29 cm lower RMSE. The improvement is not explained by removing the earlier two failures.',
        'The effect is present on both roads. D/E cost is lower by about 10.39% on bends and 24.79% on lane changes. Tracking is better on both, while the steering-rate point estimate is approximately unchanged on bends and higher on lane changes. Road-specific tables retain programme-cluster intervals.',
        'At 100 tests, D/E steering-rate RMS was 15.17% lower on all completed cases. At 200, D changes little in rate while E decreases its rate by 19.62%. The useful budget-dependent finding is that the local alternatives catch up in steering activity while the newer D catalogues deliver better tracking on these routes.',
        'No cost model, controller or context estimator learns during driving. The compared object is the locally tested gain catalogue deployed through the identical prescribed scheduler. During tuning, every method receives peer-gain proposals and pays to verify them; D additionally fits its shared/local GP with delivered eligible fleet cost records, whereas matched E fits with own cost observations. D/E therefore supports the value of this additional cost-information channel for the frozen simulated protocol. It does not show that learning or communication is needed online during driving, or that scheduling itself is optimal.',
        'The 27.24% road-cost improvement and the earlier 4.14% held-out tuning-cost improvement concern different tasks and weightings. Sinusoidal context evaluations do not average the nonlinear behavior of interpolated gains on a continuous road. The saved results establish the deployment effect, without identifying which individual gain/context update caused it.',
        'These are descriptive intervals on the examined ten-programme homogeneous simulated cohort and two synthetic roads. The follow-up is not fresh independent confirmation, hardware validation, a stability certificate, or a formal tracking-equivalence test. Zero observed driving failures do not imply a zero future failure probability. Retain the 100-test tradeoff and present both budgets; do not select a favorable budget to preserve an earlier headline.',
        'The planned driving follow-up is complete. A defensible next draft can combine finite-budget tuning-quality coverage with improved deployment tracking and combined cost under a fixed scheduler. Steering-rate activity remains a reported objective component. No additional budget extension is needed to interpret these results.'
    ]
    heading = '# Continuous driving at 200 tests: better tracking and cost, with a different steering tradeoff\n\n'
    markdown_table = '| ' + ' | '.join(means.columns) + ' |\n| ' + ' | '.join(['---'] * len(means.columns)) + ' |\n'
    for row in means.itertuples(index=False, name=None):
        markdown_table += '| ' + ' | '.join(f'{v:.4g}' if isinstance(v, (float, np.floating)) else str(v) for v in row) + ' |\n'
    md = heading + '\n\n'.join(explanation[:2]) + '\n\n' + markdown_table
    md += '\n\n![Paired 200-test effects](paired_effects.svg)\n\n' + '\n\n'.join(explanation[2:6])
    md += '\n\n![Budget and programme effects](budget_and_programmes.svg)\n\n' + '\n\n'.join(explanation[6:])
    md += '\n\nSource: [result commit](' + SOURCE_URL + '), [frozen study report](../../../code/results/tracking_continuous_200_v1/report.html).\n\n'
    md += 'Reproduce with `python code/scripts/analyze_tracking_continuous_200.py`. All original results remain unchanged. See `paired_metrics.csv`, `route_comparisons.csv`, `programme_effects.csv`, `leave_one_programme_out.csv`, `cost_decomposition.csv`, `catalogue_changes.csv` and `verification.json`.\n'
    (OUT / 'report.md').write_text(md, encoding='utf-8')
    html_table = lambda x: '<div class="table">' + x.to_html(index=False, border=0, float_format=lambda x: f'{x:.4g}') + '</div>'
    body = ''.join('<p>' + p + '</p>' for p in explanation[:2]) + html_table(means)
    body += '<svg' + (OUT / 'paired_effects.svg').read_text(encoding='utf-8').split('<svg', 1)[1]
    body += ''.join('<p>' + p + '</p>' for p in explanation[2:6])
    body += '<h2>Paired effects and 95% programme-cluster intervals</h2>' + html_table(primary[columns])
    body += '<h2>Both roads</h2>' + html_table(route_view)
    body += '<svg' + (OUT / 'budget_and_programmes.svg').read_text(encoding='utf-8').split('<svg', 1)[1]
    body += ''.join('<p>' + p + '</p>' for p in explanation[6:])
    body += '<h2>Changed paid incumbents</h2>' + html_table(changed)
    body += '<p>Changed catalogue entries are diagnostics, without causal attribution of individual updates.</p>'
    body += '<h2>Audit</h2>' + html_table(pd.DataFrame([verification]))
    body += '<p>Source: <a href="' + SOURCE_URL + '">frozen result commit</a>. Reproduce with python code/scripts/analyze_tracking_continuous_200.py.</p>'
    (OUT / 'report.html').write_text(document('FedBO: continuous driving at 200 tests', body), encoding='utf-8')


def main():
    state, manifest, results, frame, summary, paired, verification = audit()
    routes, programmes, loo, wins, decomposition = additional_tables(frame, manifest)
    changes = catalogue_changes(state)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, table in [('summary', summary), ('paired_metrics', paired), ('route_comparisons', routes),
            ('programme_effects', programmes), ('leave_one_programme_out', loo), ('wins', wins),
            ('cost_decomposition', decomposition), ('catalogue_changes', changes)]:
        table.to_csv(OUT / (name + '.csv'), index=False)
    figures(summary, paired, programmes)
    verification['analysis_script_sha256'] = experiment.digest(Path(__file__))
    verification['source_outputs_unchanged'] = True
    report(summary, paired, routes, wins, changes, verification)
    experiment.verify_inputs(state)
    ledger_check(state)
    outputs = {p.name: experiment.digest(p) for p in OUT.iterdir() if p.is_file() and p.name != 'verification.json'}
    experiment.save(OUT / 'verification.json', dict(**verification, outputs=outputs))
    print(json.dumps(verification, indent=2), flush=True)
    print('Analysis report: ' + str(OUT / 'report.html'), flush=True)


if __name__ == '__main__':
    main()

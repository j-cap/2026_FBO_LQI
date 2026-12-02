"""Matched 100/200-test deployment metrics with programme-cluster uncertainty."""
import io
import json

import numpy as np
import pandas as pd

from .tracking_continuous_200 import MODES, NEW_MODES
from .tracking_delta_report import document

PAIRS = [('D_200', 'E_200'), ('D_200', 'A_200'), ('D_200', 'B_200'), ('D_200', 'factory')]
PAIRS += [(m, m.replace('_200', '_100')) for m in NEW_MODES]
PAIRS += [('D_100', 'E_100'), ('D_100', 'A_100'), ('D_100', 'B_100')]
COLORS = {'factory': '#59636a', 'A': '#657790', 'B': '#ad7a2c', 'D': '#007d75', 'E': '#8262a5'}


def interval(values, support):
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if support < 2 or not len(values):
        return None, None
    return tuple(float(x) for x in np.quantile(values, [.025, .975]))


def statistics(frame, manifest):
    expected = len(manifest['jobs'])
    if len(frame) != expected * len(MODES) or frame.duplicated(['case', 'mode']).any():
        raise RuntimeError('Outcome rows do not match the paired design.')
    if any(modes != set(MODES) for modes in frame.groupby('case')['mode'].agg(set)):
        raise RuntimeError('Every case must include all nine archived/new modes.')
    seeds = sorted({j['seed'] for j in manifest['jobs']})
    cfg = manifest['configuration']
    rng = np.random.default_rng(cfg['bootstrap_seed'])
    draws = rng.integers(len(seeds), size=(cfg['bootstrap_repeats'], len(seeds)))
    summaries = []
    for mode in MODES:
        group = frame[frame['mode'] == mode]
        complete, eligible = group[group.complete], group[group.eligible]
        row = dict(mode=mode, cases=len(group), completed=int(group.complete.sum()),
            feasible=int(group.feasible.sum()), eligible=int(group.eligible.sum()),
            failed=int((~group.eligible).sum()), terminated=int((~group.complete).sum()),
            unresolved=int((~group.integration_resolved).sum()))
        for prefix, data in [('completed', complete), ('eligible', eligible)]:
            for metric in ('J', 'rmse_y', 'rms_rate_deg_s', 'peak_y'):
                row[prefix + '_' + metric] = float(data[metric].mean()) if len(data) else None
        summaries.append(row)
    contrasts, programme_rows = [], []
    identity = ['case', 'seed', 'client', 'route', 'repeat', 'noise_seed']
    for candidate, reference in PAIRS:
        both = frame[frame['mode'] == candidate].merge(frame[frame['mode'] == reference],
            on=identity, suffixes=('_a', '_b'), validate='one_to_one')
        if len(both) != expected:
            raise RuntimeError('A method/budget comparison lost paired cases.')
        for cohort, field in [('common_completed', 'complete'), ('common_eligible', 'eligible')]:
            keep = both[field + '_a'] & both[field + '_b']
            selected = both[keep]
            units = []
            for seed in seeds:
                group = selected[selected.seed == seed]
                row = dict(candidate=candidate, reference=reference, cohort=cohort, seed=seed, n=len(group))
                for metric in ('J', 'rmse_y', 'rms_rate_deg_s'):
                    row[metric + '_a_sum'] = float(group[metric + '_a'].sum())
                    row[metric + '_b_sum'] = float(group[metric + '_b'].sum())
                units.append(row)
            programme_rows.extend(units)
            units = pd.DataFrame(units)
            counts = units.n.to_numpy()
            support = int((counts > 0).sum())
            row = dict(candidate=candidate, reference=reference, cohort=cohort, expected_cases=expected,
                paired_cases=len(selected), programme_units=len(seeds), programmes_with_paired_cases=support,
                failed_candidate=int((~both.eligible_a).sum()), failed_reference=int((~both.eligible_b).sum()))
            sampled_n = counts[draws].sum(axis=1)
            for metric in ('J', 'rmse_y', 'rms_rate_deg_s'):
                a, b = (units[metric + suffix].to_numpy() for suffix in ('_a_sum', '_b_sum'))
                ma = float(a.sum() / counts.sum()) if counts.sum() else None
                mb = float(b.sum() / counts.sum()) if counts.sum() else None
                row[metric + '_candidate_mean'], row[metric + '_reference_mean'] = ma, mb
                sa, sb = a[draws].sum(axis=1), b[draws].sum(axis=1)
                with np.errstate(divide='ignore', invalid='ignore'):
                    ratio = 100 * (sa / sb - 1)
                    delta = (sa - sb) / sampled_n
                    programme_pct = np.where((counts > 0) & (b > 0), 100 * (a / b - 1), np.nan)
                    sampled_pct = programme_pct[draws]
                    valid_n = np.isfinite(sampled_pct).sum(axis=1)
                    programme_bootstrap = np.nansum(sampled_pct, axis=1) / valid_n
                ratio[sampled_n == 0] = np.nan
                row[metric + '_pooled_percent'] = 100 * (ma / mb - 1) if ma is not None and mb > 0 else None
                row[metric + '_pooled_low'], row[metric + '_pooled_high'] = interval(ratio, support)
                scale = 100 if metric == 'rmse_y' else 1
                row[metric + '_delta'] = scale * (ma - mb) if ma is not None else None
                row[metric + '_delta_low'], row[metric + '_delta_high'] = interval(scale * delta, support)
                finite = programme_pct[np.isfinite(programme_pct)]
                row[metric + '_mean_programme_percent'] = float(finite.mean()) if len(finite) else None
                row[metric + '_programme_low'], row[metric + '_programme_high'] = interval(programme_bootstrap, len(finite))
            contrasts.append(row)
    return pd.DataFrame(summaries), pd.DataFrame(contrasts), pd.DataFrame(programme_rows)


def svg(fig, path):
    import matplotlib.pyplot as plt
    plt.rcParams['svg.hashsalt'] = 'fedbo-continuous-200-v1'
    stream = io.StringIO()
    fig.savefig(stream, format='svg', bbox_inches='tight', metadata={'Date': None})
    plt.close(fig)
    value = stream.getvalue()
    value = value[value.index('<svg'):]
    path.write_text(value, encoding='utf-8')
    return value


def table(frame, columns=None):
    return '<div class="table">' + frame[columns].to_html(index=False, border=0, na_rep='unavailable',
        float_format=lambda x: f'{x:.4g}') + '</div>' if columns else '<div class="table">' + frame.to_html(
        index=False, border=0, na_rep='unavailable', float_format=lambda x: f'{x:.4g}') + '</div>'


def write_report(out, manifest, results, refs):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows, windows = [], []
    for result in results:
        job = result['job']
        case = f'{job["seed"]}/{job["client"]}/{job["route"]}/{job["repeat"]}'
        rows.extend(dict(case=case, **job, mode=r['candidate'],
            **{k: v for k, v in r.items() if k not in ('candidate', 'noise_seed')}) for r in result['outcomes'])
        windows.extend(dict(case=case, **job, **r) for r in result['windows'])
    frame = pd.DataFrame(rows)
    summary, pairs, units = statistics(frame, manifest)
    frame.to_csv(out / 'outcomes.csv', index=False)
    pd.DataFrame(windows).to_csv(out / 'transition_windows.csv.gz', index=False, compression={'method': 'gzip', 'mtime': 0})
    summary.to_csv(out / 'summary.csv', index=False)
    pairs.to_csv(out / 'paired_comparisons.csv', index=False)
    units.to_csv(out / 'paired_programme_sums.csv', index=False)
    route = frame.groupby(['route', 'mode'], sort=False).agg(cases=('case', 'size'),
        completed=('complete', 'sum'), eligible=('eligible', 'sum')).reset_index()
    route['failed'] = route.cases - route.eligible
    route.to_csv(out / 'route_summary.csv', index=False)
    counts = dict(cases=len(results), new_drives=len(results) * 4, reused_drives=len(results) * 5,
                  runtime_noise_hashes_matching_archive=sum(r['noise_hash_matches_archive'] for r in results))
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    x = np.arange(len(MODES))
    axes[0].bar(x, summary.failed, color=[COLORS.get(m[0], COLORS['factory']) for m in MODES])
    axes[0].set(xticks=x, xticklabels=MODES, ylabel='Failed cases (all planned cases)', title='Failures retained')
    axes[0].tick_params(axis='x', labelrotation=45)
    for letter in ('A', 'B', 'D', 'E'):
        a = summary[summary['mode'] == letter + '_100'].iloc[0]
        b = summary[summary['mode'] == letter + '_200'].iloc[0]
        axes[1].plot([100 * a.completed_rmse_y, 100 * b.completed_rmse_y],
                     [a.completed_rms_rate_deg_s, b.completed_rms_rate_deg_s], color=COLORS[letter], alpha=.6)
        for budget, row, marker in [(100, a, 'o'), (200, b, 's')]:
            axes[1].plot(100 * row.completed_rmse_y, row.completed_rms_rate_deg_s,
                         marker, color=COLORS[letter], label=f'{letter} {budget}', linestyle='none',
                         markerfacecolor='white' if budget == 100 else COLORS[letter])
    axes[1].set(xlabel='Mean lateral RMSE [cm]', ylabel='Mean steering-rate RMS [deg/s]',
                title='Descriptive means on completed drives')
    axes[1].legend(ncol=2, fontsize=8)
    figures = [svg(fig, out / 'overview.svg')]
    for name, ref in refs.items():
        selected = next((r for r in results if r['job']['route'] == name and 'trace_file' in r), None)
        if selected is None:
            raise RuntimeError('A preselected representative trace is missing.')
        with np.load(out / selected['trace_file'], allow_pickle=False) as archive:
            tr = {k: archive[k] for k in archive.files}
        n = ref['drive_steps']
        fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True, constrained_layout=True)
        for i, mode in enumerate(MODES):
            color = COLORS.get(mode[0], COLORS['factory'])
            style = '--' if mode.endswith('_100') else '-'
            alpha = .6 if mode.endswith('_100') else .9
            steering = tr['control'][:, i, 0]
            rate = np.rad2deg(np.diff(np.r_[0., steering]) / manifest['physics']['dt'])
            axes[0].plot(ref['t'][:n + 1], tr['ey'][:, i], style, color=color, alpha=alpha, lw=.8, label=mode)
            axes[1].plot(ref['t'][:n], np.rad2deg(steering), style, color=color, alpha=alpha, lw=.8)
            axes[2].plot(ref['t'][:n], rate, style, color=color, alpha=alpha, lw=.7)
        axes[0].set(ylabel='Lateral error [m]', title=name + ': preselected seed 10100, client 0, repeat 0')
        axes[0].legend(ncol=5, fontsize=8)
        axes[1].set(ylabel='Applied steering [deg]')
        axes[2].set(ylabel='Applied rate [deg/s]', xlabel='Time [s]')
        figures.append(svg(fig, out / (name + '_deployment.svg')))
    columns = ['candidate', 'reference', 'cohort', 'paired_cases', 'programmes_with_paired_cases',
        'J_pooled_percent', 'J_pooled_low', 'J_pooled_high',
        'rmse_y_delta', 'rmse_y_delta_low', 'rmse_y_delta_high',
        'rms_rate_deg_s_pooled_percent', 'rms_rate_deg_s_pooled_low', 'rms_rate_deg_s_pooled_high']
    secondary = ['candidate', 'reference', 'cohort', 'J_mean_programme_percent', 'J_programme_low', 'J_programme_high',
        'rms_rate_deg_s_mean_programme_percent', 'rms_rate_deg_s_programme_low', 'rms_rate_deg_s_programme_high']
    smoke = manifest['mode'] == 'smoke'
    title = 'FedBO 200-test continuous deployment' + (' — SMOKE software check' if smoke else '')
    body = '<p><strong>' + str(counts['cases']) + ' paired cases: ' + str(counts['new_drives']) + ' new scheduled-controller drives and ' + str(counts['reused_drives']) + ' archived drives reused.</strong></p>'
    if smoke:
        body += '<p>Software check only: one client/programme, both original roads, repeat 0. No confidence interval is inferred from one programme. This output is separate from the main study.</p>'
    body += '<p>A/B/D/E deploy their 200-test paid incumbents at beta_BO=0.5. Factory and the corresponding 100-test outcomes are archived results. The exact stored planned references and context traces, 180 s duration, noise seeds, controller clocks, gain interpolation/filter and physical limits remain fixed. There is no BO, model fitting or communication during driving.</p>'
    body += figures[0] + '<h2>All-case outcome counts</h2>' + table(summary)
    body += '<p>Completed means reaching the full route. Eligible additionally requires resolved integration and all state constraints, including any recovered violation. Terminated trajectories have no whole-drive RMSE or J. Every case remains in the failure denominator. J = RMSE(e_y)/0.25 m + RMS(applied steering rate)/(10 deg/s). Unpaired descriptive means above can have different completion/eligibility cohorts.</p>'
    body += '<h2>Matched effects</h2><p>The primary estimator is the ratio of pooled paired case means. The bootstrap resamples whole programme clusters, preserving their clients, roads and noise repeats. Both common-completed and common-eligible cohorts are reported; the former includes state-constraint failures when the trajectory completes. RMSE deltas are in centimetres. Negative effects favor the candidate. This is not a formal tracking-equivalence test.</p>' + table(pairs, columns)
    body += '<h2>Original normalization retained as a secondary view</h2><p>The original 100-test cost report averaged within-programme percentage effects. That different estimator is retained here for cost and steering activity. Its point estimate and uncertainty need not agree with the pooled-mean ratio.</p>' + table(pairs, secondary)
    body += '<h2>Route failures</h2>' + table(route)
    body += '<h2>Preselected traces</h2><p>Dashed lines are the 100-test controllers; solid lines are 200-test controllers. Representative cases are fixed before results. Full traces accompany the CSVs. Boundary windows retain their original reference-defined limits and are exported as a compressed CSV.</p>' + ''.join(figures[1:])
    body += '<h2>Information and interpretation</h2><p>All methods used paid peer-gain verification in tuning. A has an adaptive local GP, B adds a local parametric mean, D uses delivered fleet cost records in its shared/local GP, and E fits its matched cost GP to own observations. The deployed output is a tested gain catalogue. The common scheduler is fixed, so comparisons do not establish that scheduling itself is optimal or improves over the best constant controller.</p>'
    body += '<h2>Pairing and provenance</h2><p>Gain selection reads paid histories only, never controller-bank held-out scores or road outcomes. Archived road outcomes enter the worker after the new schedules are simulated. All four new modes share one noise array per case. The same seed/generator protocol is used for archived modes. Runtime noise-hash matches are reported below: bitwise hash differences across numerical platforms can occur despite the same seed; cases are not selected or removed using this diagnostic.</p>' + table(pd.DataFrame([counts]))
    body += '<p>This is a homogeneous simulated fleet on two synthetic roads, not hardware validation or a stability certificate. The 100/200 comparison uses the examined tuning cohort and common road references; it is not fresh independent confirmation.</p><p>Source signatures, paid-controller provenance, exact reference arrays, file fingerprints and the primary/secondary estimators are in run_manifest.json and verification.json.</p>'
    (out / 'report.html').write_text(document(title, body), encoding='utf-8')
    (out / 'readout.json').write_text(json.dumps(dict(**counts, primary_estimator=manifest['configuration']['primary_estimator'],
        secondary_estimator=manifest['configuration']['secondary_estimator'], cohorts=manifest['configuration']['cohorts'],
        confidence_unit='programme', learning_during_driving=False, confirmation_claim=False,
        simulation_check_only=smoke), indent=2) + '\n', encoding='utf-8')

"""Programme-level paired deployment statistics and self-contained HTML."""
import html
import io
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .tracking_continuous_reference import MODES

PAIRS = [('D_scheduled', 'E_scheduled'), ('D_scheduled', 'A_scheduled'),
         ('D_scheduled', 'B_scheduled'), ('D_scheduled', 'factory'),
         ('D_scheduled', 'D_fixed'), ('B_scheduled', 'B_fixed')]
COLORS = dict(zip(MODES, ['#555555', '#df8500', '#008b82', '#265cc5', '#b25ca8', '#79aab0', '#93acd8']))


def interval(values, rng, repeats):
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if len(values) < 2:
        return [None, None]
    sampled = values[rng.integers(0, len(values), size=(repeats, len(values)))].mean(axis=1)
    return [float(v) for v in np.quantile(sampled, [.025, .975])]


def statistics(frame, manifest):
    """All-case failure denominators; conditional costs use common eligible cases."""
    expected_cases = len(manifest['jobs'])
    if len(frame) != expected_cases*len(MODES) or frame.duplicated(['case', 'mode']).any():
        raise RuntimeError('Result rows do not match the complete paired design.')
    counts = frame.groupby('case')['mode'].agg(set)
    if any(v != set(MODES) for v in counts):
        raise RuntimeError('Every paired case must include all seven modes.')
    summaries, units = [], []
    for mode in MODES:
        data = frame[frame['mode'] == mode]
        good = data[data.eligible]
        complete = data[data.complete]
        row = dict(mode=mode, cases=len(data), complete=int(data.complete.sum()),
            feasible=int(data.feasible.sum()), eligible=int(data.eligible.sum()),
            failed=int((~data.eligible).sum()), numerical_terminations=int((~data.complete).sum()),
            unresolved=int((~data.integration_resolved).sum()),
            eligible_J=float(good.J.mean()) if len(good) else None,
            eligible_rmse_y=float(good.rmse_y.mean()) if len(good) else None,
            eligible_rms_rate_deg_s=float(good.rms_rate_deg_s.mean()) if len(good) else None,
            completed_rms_raw_rate_deg_s=float(complete.rms_raw_rate_deg_s.mean()) if len(complete) else None,
            completed_rate_clip_fraction=float(complete.rate_clip_fraction.mean()) if len(complete) else None,
            completed_total_clip_fraction=float(complete.total_clip_fraction.mean()) if len(complete) else None,
            fallback_target_weight=float(data.fallback_target_weight.mean()))
        summaries.append(row)
        for seed, group in data.groupby('seed'):
            units.append(dict(seed=int(seed), mode=mode, cases=len(group),
                eligibility=float(group.eligible.mean()), completion=float(group.complete.mean()),
                eligible_cases=int(group.eligible.sum()),
                conditional_J=float(group.loc[group.eligible, 'J'].mean()) if group.eligible.any() else None))
    rng = np.random.default_rng(manifest['configuration']['bootstrap_seed'])
    comparisons, paired_units = [], []
    identity = ['case', 'seed', 'client', 'route', 'repeat']
    for candidate, reference in PAIRS:
        a = frame[frame['mode'] == candidate]
        b = frame[frame['mode'] == reference]
        both = a.merge(b, on=identity, suffixes=('_a', '_b'), validate='one_to_one')
        if len(both) != expected_cases:
            raise RuntimeError('A comparison lost paired cases.')
        both['common_eligible'] = both.eligible_a & both.eligible_b
        pair_units = []
        for seed, group in both.groupby('seed'):
            common = group[group.common_eligible]
            # Ratio of the two common-case mean costs within each programme.
            change = 100.*(common.J_a.mean()/common.J_b.mean()-1.) if len(common) else None
            unit = dict(candidate=candidate, reference=reference, seed=int(seed),
                cases=len(group), common_eligible_cases=len(common),
                relative_J_percent=float(change) if change is not None else None,
                eligibility_change_pp=float(100.*(group.eligible_a.astype(float)-group.eligible_b.astype(float)).mean()))
            paired_units.append(unit); pair_units.append(unit)
        valid = [u['relative_J_percent'] for u in pair_units if u['relative_J_percent'] is not None]
        eligibility = [u['eligibility_change_pp'] for u in pair_units]
        cost_ci = interval(valid, rng, manifest['configuration']['bootstrap_repeats'])
        eligible_ci = interval(eligibility, rng, manifest['configuration']['bootstrap_repeats'])
        comparisons.append(dict(candidate=candidate, reference=reference,
            expected_cases=expected_cases, common_eligible_cases=int(both.common_eligible.sum()),
            programmes=len(pair_units), programmes_with_common_eligible_cost=len(valid),
            relative_J_percent=float(np.mean(valid)) if valid else None,
            J_ci_low=cost_ci[0], J_ci_high=cost_ci[1],
            eligibility_change_pp=float(np.mean(eligibility)),
            eligibility_ci_low=eligible_ci[0], eligibility_ci_high=eligible_ci[1]))
    return pd.DataFrame(summaries), pd.DataFrame(units), pd.DataFrame(comparisons), pd.DataFrame(paired_units)


def svg(fig, path):
    plt.rcParams['svg.hashsalt'] = 'fedbo-continuous-driving-v1'
    text = io.StringIO()
    fig.savefig(text, format='svg', bbox_inches='tight', metadata={'Date': None})
    plt.close(fig)
    content = text.getvalue()
    content = content[content.index('<svg'):]
    path.write_text(content, encoding='utf-8')
    return content


def table(frame, columns=None):
    if columns is not None:
        frame = frame[columns]
    return frame.to_html(index=False, border=0, na_rep='—', float_format=lambda x: f'{x:.4g}', escape=True)


def write_report(out, manifest, results, refs, contexts):
    out.mkdir(parents=True, exist_ok=True)
    rows, windows = [], []
    for result in results:
        job = result['job']
        case = f'{job["seed"]}/{job["client"]}/{job["route"]}/{job["repeat"]}'
        for row in result['outcomes']:
            rows.append(dict(case=case, **job, mode=row['candidate'],
                             **{k: v for k, v in row.items() if k not in ('candidate', 'noise_seed')}))
        for window in result['windows']:
            windows.append(dict(case=case, **job, **window))
    frame = pd.DataFrame(rows)
    summary, units, pairs, pair_units = statistics(frame, manifest)
    for name, data in [('outcomes', frame), ('transition_windows', pd.DataFrame(windows)),
                       ('summary', summary), ('programme_units', units),
                       ('paired_comparisons', pairs), ('paired_programme_units', pair_units)]:
        data.to_csv(out/(name+'.csv'), index=False)
    route_rows = []
    for (route, mode), data in frame.groupby(['route', 'mode']):
        route_rows.append(dict(route=route, mode=mode, cases=len(data), complete=int(data.complete.sum()),
                               eligible=int(data.eligible.sum()), failed=int((~data.eligible).sum())))
    route_summary = pd.DataFrame(route_rows)
    route_summary.to_csv(out/'route_summary.csv', index=False)
    context_rows = []
    for name, scheduled in contexts.items():
        c = scheduled['context']
        context_rows.append(dict(route=name, low_demand_hold_fraction=float(c[:, 4].mean()),
            frequency_projection_fraction=float(c[:, 5].mean()), speed_projection_fraction=float(c[:, 6].mean()),
            frequency_min_hz=float(c[:, 1].min()), frequency_max_hz=float(c[:, 1].max())))
    context_summary = pd.DataFrame(context_rows)
    context_summary.to_csv(out/'context_summary.csv', index=False)
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    x = np.arange(len(MODES))
    axes[0].bar(x-.18, 100*summary.complete/summary.cases, .36, label='Completed', color='#aec8d2')
    axes[0].bar(x+.18, 100*summary.eligible/summary.cases, .36, label='Eligible', color=[COLORS[m] for m in MODES])
    axes[0].set(xticks=x, xticklabels=MODES, ylabel='Cases (%)', ylim=(0, 105), title='All-case denominators')
    axes[0].tick_params(axis='x', labelrotation=40); axes[0].legend()
    for i, row in pairs.iterrows():
        if pd.notna(row.relative_J_percent):
            axes[1].plot(row.relative_J_percent, i, 'o', color='#265cc5')
            if pd.notna(row.J_ci_low):
                axes[1].plot([row.J_ci_low, row.J_ci_high], [i, i], color='#265cc5')
    axes[1].axvline(0, color='#888888', lw=1)
    axes[1].set(yticks=np.arange(len(pairs)), yticklabels=[f'{r.candidate} / {r.reference}' for r in pairs.itertuples()],
                xlabel='Paired J change (%) — lower is better', title='Programme means and 95% bootstrap CI')
    overview = svg(fig, out/'overview.svg')
    figures = []
    for name, ref in refs.items():
        n = ref['drive_steps']; t = ref['t'][:n]
        context = contexts[name]['context']
        fig, axes = plt.subplots(4, 1, figsize=(11, 9), constrained_layout=True)
        axes[0].plot(ref['pose'][:n+1, 0], ref['pose'][:n+1, 1], color='#333333')
        axes[0].set(xlabel='X (m)', ylabel='Y (m)', title=name+' — synthetic planned path')
        axes[1].plot(t, ref['v'][:n]); axes[1].set(ylabel='Speed (m/s)')
        axes[2].plot(t, ref['ay_ref'][:n]); axes[2].set(ylabel='Planned ay (m/s²)')
        axes[3].plot(t, context[:, 1]); axes[3].set(ylabel='Equivalent f (Hz)', xlabel='Time (s)', ylim=(.08, .62))
        for ax in axes[1:]:
            for event in ref['events']:
                ax.axvspan(event['start_s'], event['end_s'], alpha=.05, color='#265cc5')
        figures.append(svg(fig, out/(name+'_reference.svg')))
        chosen = next((r for r in results if r['job']['route'] == name and 'trace_file' in r), None)
        if chosen is None:
            raise RuntimeError('The preselected representative trace is missing.')
        with np.load(out/chosen['trace_file'], allow_pickle=False) as archive:
            tr = {k: archive[k] for k in archive.files}
        fig, axes = plt.subplots(5, 1, figsize=(12, 12), sharex=True, constrained_layout=True)
        for i, mode in enumerate(MODES):
            axes[0].plot(ref['t'][:n+1], tr['ey'][:, i], label=mode, color=COLORS[mode], lw=.9)
            axes[1].plot(t, np.rad2deg(tr['control'][:, i, 0]), color=COLORS[mode], lw=.8)
            if mode.endswith('_scheduled'):
                for j in range(3):
                    axes[j+2].plot(t, tr['gains'][:, i, j], color=COLORS[mode], lw=1.)
        axes[0].set(ylabel='Lateral error (m)', title=name+' — preselected seed 10100, client 0, repeat 0')
        axes[0].legend(ncol=4, fontsize=8)
        axes[1].set(ylabel='Applied steer (deg)')
        for j, label in enumerate(('K_y (rad/m)', 'K_psi (rad/rad)', 'K_r (s)')):
            axes[j+2].set(ylabel=label)
        axes[-1].set(xlabel='Time (s)')
        figures.append(svg(fig, out/(name+'_deployment.svg')))
    development = manifest['mode'] == 'development'
    title = 'FedBO continuous-driving '+('development check' if development else 'deployment results')
    notice = ('<p class="notice">Development check: one catalogue and one noise repeat. '
              'This checks implementation and numerical resolution; it is not the main comparison.</p>' if development else '')
    body = f'''<h1>{title}</h1>{notice}
<p>{len(results)} paired cases × seven modes = {len(frame)} logical drives. All four learned catalogues use
β<sub>BO</sub> = 0.5 and the paid 100-test snapshot. No learning or controller verification occurs during driving.</p>
<p>Each route starts once and carries vehicle state, applied steering and the gain filter through every maneuver.
The 20 Hz controller holds its commands through RK4 integration. A five-second planned-reference preview
updates a shared context descriptor at 2 Hz. This descriptor measures equivalent demand, rather than a literal
road frequency. Gains interpolate in speed and log frequency, then use a 0.5 s first-order filter.</p>
<h2>Completion, eligibility and cost</h2>
<p>Completion means reaching 180 s without a numerical/state guard. Eligibility additionally requires all original
lateral-error, sideslip and speed-error limits and resolved integration. A recovered violation still fails eligibility.
Ineligible cases stay in the failure denominator. J = RMSE(e<sub>y</sub>)/0.25 m + RMS(δ̇)/(10 deg/s).
Terminated cases have no whole-route J. The old isolated-context 5% success threshold does not define a continuous-route optimum.</p>
{overview}{table(summary)}
<p>Eligible J means in the table are descriptive: each mode can have a different eligible subset.
The comparisons below use the same common eligible cases for both modes within each programme.</p>
<h2>Paired comparisons</h2>
<p>For each programme, average the common eligible case costs for each mode, then compute
100(J<sub>candidate</sub>/J<sub>reference</sub> − 1). Negative values favor the candidate.
Clients, routes and noise repeats are averaged within a programme. Confidence intervals resample
the programmes, giving ten independent comparison units in the full campaign. The all-case eligibility
change is reported separately. A programme with no common eligible cases contributes to eligibility but
cannot contribute a conditional cost estimate; both denominators are shown.</p>
{table(pairs)}
<h2>Route completion</h2>{table(route_summary)}
<h2>Interpretation of the seven modes</h2>
<p>Factory holds the original physical gains fixed. A/B/D/E scheduled deploy their corresponding paid catalogues.
A uses a local GP, B adds a local parametric cost mean, D shares cost observations in its shared/local GP,
and E keeps the matched GP cost observations local. All learned methods had peer-gain verification during tuning.
D therefore represents collaborative cost sharing in this implementation. B_fixed and D_fixed hold the paid
24 m/s, 0.3 Hz incumbent for the whole drive; they are not optimized constant controllers for these routes.</p>
<p>Missing paid corners use the factory gains with their interpolation weight retained. No catalogue is excluded
using held-out outcomes. Interpolated gains were not individually verified during tuning. This experiment
assesses their deployment empirically and does not establish stability of the time-varying controller.</p>
<h2>References and preselected traces</h2>
<p>Context holding and projection fractions below are fractions of total route time, shared by every mode.
Projection onto the training-frequency boundary is expected on sustained bends; these samples remain included.</p>
{table(context_summary)}
<p>These are synthetic road-like references. Representative traces were fixed to seed 10100, client 0,
repeat 0 before results. Boundary-window diagnostics use the same reference-defined maneuver boundaries
for every method, with ±2.5 s windows. Full metrics and all failures are exported to CSV.</p>
{''.join(figures)}
<h2>Protocol and provenance</h2><pre>{html.escape(json.dumps({k: manifest[k] for k in ('signature', 'calibration', 'geometry', 'statistical_unit')}, indent=2))}</pre>
<p>See run_manifest.json, catalogues.json, references.npz and verification.json for frozen inputs,
source fingerprints, controller/estimator settings and file verification.</p>'''
    document = '<!doctype html><html lang="en"><meta charset="utf-8"><title>'+title+'</title><style>' \
        'body{font:16px/1.5 system-ui,sans-serif;max-width:1250px;margin:32px auto;padding:0 20px;color:#192838}' \
        'h1,h2{color:#174a75}table{border-collapse:collapse;font-size:12px;display:block;overflow:auto}' \
        'th,td{padding:7px 10px;border-bottom:1px solid #d5dfe6;text-align:right}th{background:#edf3f7}' \
        'svg{max-width:100%;height:auto}pre{white-space:pre-wrap;background:#f1f5f8;padding:15px;font-size:12px}' \
        '.notice{padding:12px;background:#fff0d6;border-left:4px solid #bd7d1d}</style>'+body+'</html>'
    (out/'report.html').write_text(document, encoding='utf-8')

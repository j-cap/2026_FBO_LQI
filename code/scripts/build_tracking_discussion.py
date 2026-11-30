"""Build the offline colleague discussion document from frozen, verified results."""
import base64
import hashlib
from html import escape
import io
import json
import os
from pathlib import Path
import re

for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / 'code/results/tracking_budget_extension_v1'
CONTACT = ROOT / 'code/results/tracking_delta_catalogue_v1'
AUDIT = ROOT / 'docs/analysis/budget_continuation'
OUT = ROOT / 'docs/fedbo_discussion.html'
TEMPLATE = ROOT / 'docs/fedbo_discussion.template.html'
A, B, D, E = METHODS = ['peer_gp_bo', 'peer_local_cost_bo', 'peer_exact_shared_bo', 'peer_exact_local_bo']
LETTERS = dict(zip(METHODS, ['A', 'B', 'D', 'E']))
COLORS = dict(zip(METHODS, ['#63758b', '#b48135', '#007f79', '#8163ac']))
SOURCES = set()


def read_csv(path):
    SOURCES.add(path)
    return pd.read_csv(path)


def read_json(path):
    SOURCES.add(path)
    return json.loads(path.read_text())


def table(headers, rows, numeric=()):
    head = ''.join('<th scope="col"' + (' class="num"' if i in numeric else '') + '>' + escape(h) + '</th>' for i, h in enumerate(headers))
    body = []
    for row in rows:
        cells = []
        for i, value in enumerate(row):
            tag = 'th scope="row"' if i == 0 else 'td'
            close = 'th' if i == 0 else 'td'
            cls = ' class="num"' if i in numeric else ''
            cells.append('<' + tag + cls + '>' + escape(str(value)) + '</' + close + '>')
        body.append('<tr>' + ''.join(cells) + '</tr>')
    return '<div class="table-wrap"><table><thead><tr>' + head + '</tr></thead><tbody>' + ''.join(body) + '</tbody></table></div>'


def svg_image(fig, alt):
    buf = io.BytesIO()
    fig.savefig(buf, format='svg', bbox_inches='tight', metadata={'Date': None, 'Creator': 'FedBO discussion builder'})
    plt.close(fig)
    return '<img loading="eager" alt="' + escape(alt, quote=True) + '" src="data:image/svg+xml;base64,' + base64.b64encode(buf.getvalue()).decode() + '">'


def style(axes):
    for ax in np.asarray(axes).flat:
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', color='#dce3e9', alpha=.65)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=10)


def budget_figure(curves, effects):
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.0), constrained_layout=True)
    for method in METHODS:
        f = curves[curves.method == method].sort_values('queries')
        axes[0].plot(f.queries, f.context_success_percent, color=COLORS[method], lw=2.3, label=LETTERS[method])
        pts = f[f.queries.isin([24, 50, 100])]
        axes[0].scatter(pts.queries, pts.context_success_percent, color=COLORS[method], s=24, zorder=3)
    axes[0].set(xlabel='Total paid tests per client and method', ylabel='Near-reference success [%]',
        xlim=(0, 103), ylim=(0, 102), xticks=[0, 25, 50, 75, 100], title='Quality on the same original context sets')
    axes[0].legend(ncol=4, frameon=False, loc='upper left')
    for method in (A, B, E):
        f = effects[effects.baseline == method].sort_values('queries')
        axes[1].plot(f.queries, f.success_delta_pp, color=COLORS[method], marker='o', lw=2, label='D − ' + LETTERS[method])
        axes[1].fill_between(f.queries, f.lower_percentile_pp, f.upper_percentile_pp, color=COLORS[method], alpha=.13)
    axes[1].axhline(0, color='#98a6b2', lw=.8)
    axes[1].set(xlabel='Total paid tests per client and method', ylabel='D advantage [percentage points]',
        xticks=[25, 50, 75, 100], ylim=(-2, 37), title='Paired effects across ten programmes')
    axes[1].legend(ncol=3, frameon=False, loc='upper center')
    style(axes)
    return svg_image(fig, 'A, B, D and E learning curves from 1 to 100 paid tests, and D advantages with descriptive programme-level 95 percent bootstrap bands.')


def quality_figure(cells, frequency, physical):
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.9), constrained_layout=True)
    xs = np.linspace(0, .5, 201)
    for method in METHODS:
        f = cells[(cells.scope == 'fixed_24_contexts') & (cells.queries == 100) & (cells.method == method)]
        counts = f.groupby(['seed', 'client']).context.transform('size')
        w = 1 / counts / 90
        ys = [100 * float((w * (f.eligible & f.reference_available & (f.relative_gap <= x))).sum()) for x in xs]
        axes[0].plot(100 * xs, ys, color=COLORS[method], lw=2, label=LETTERS[method])
    axes[0].axvline(5, color='#7e8c9a', linestyle='--', lw=1)
    axes[0].set(xlabel='Allowed cost gap to reference [%]', ylabel='Successful contexts [%]', xlim=(0, 50), ylim=(0, 103), title='Reference-relative quality at 100 tests')
    axes[0].legend(ncol=4, frameon=False, fontsize=9, loc='lower right')
    for j, method in enumerate(METHODS):
        f = frequency[(frequency.scope == 'fixed_24_contexts') & (frequency.queries == 100) & (frequency.method == method)].sort_values('frequency')
        axes[1].bar(np.arange(3) + (j - 1.5) * .19, f.success_percent, width=.19, color=COLORS[method])
    axes[1].set(xticks=[0, 1, 2], xticklabels=['0.1', '0.3', '0.6'], xlabel='Trajectory frequency [Hz]',
        ylabel='Near-reference success [%]', ylim=(0, 105), title='The benefit depends on context')
    metrics = ['J', 'rmse_y', 'rms_rate_deg_s']
    values = [100 * physical['final_' + k].mean() / physical['initial_' + k].mean() for k in metrics]
    axes[2].bar(np.arange(3) - .18, [100] * 3, width=.36, color='#dce3e8', label='Factory gain')
    axes[2].bar(np.arange(3) + .18, values, width=.36, color=COLORS[D], label='D at 100')
    axes[2].axhline(100, color='#9ca9b4', lw=.8)
    for i, value in enumerate(values):
        axes[2].text(i + .18, value + 3, f'{value:.1f}', ha='center', fontsize=9)
    axes[2].set(xticks=[0, 1, 2], xticklabels=['Cost J', 'Lateral\nRMSE', 'Steering-rate\nRMS'],
        ylabel='Relative to factory gain [%]', ylim=(0, 148), title='Physical tradeoff on 840 paired cases')
    axes[2].legend(frameon=False, fontsize=9, loc='upper left')
    style(axes)
    return svg_image(fig, 'At 100 tests: cumulative success versus permitted cost gap; frequency-specific success; and the physical cost, tracking-error and steering-activity tradeoff relative to the initial factory gain on 840 common eligible cases.')


def contact_figure(success, traffic):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.7), constrained_layout=True)
    for method in METHODS:
        f = success[(success.method == method) & (success.fleet_budget == 216)].sort_values('interval')
        axes[0].plot(f.interval, f.context_success_percent, color=COLORS[method], marker='o', lw=2.2, label=LETTERS[method])
    axes[0].set(xticks=[1, 2], xticklabels=['Every round', 'Every two rounds'], xlim=(.8, 2.2), ylim=(0, 50),
        ylabel='Near-reference success [%]', title='Contact frequency at the 24-test budget')
    axes[0].legend(frameon=False, ncol=4, loc='upper right')
    f = traffic[traffic.method == D].sort_values('interval')
    x = np.arange(len(f))
    peer = f.used_peer_application_bytes.to_numpy() / 1000
    cost = f.used_cost_application_bytes.to_numpy() / 1000
    axes[1].bar(x, peer, color='#b8cbd0', label='Changed peer entries')
    axes[1].bar(x, cost, bottom=peer, color=COLORS[D], label='Eligible costs')
    for j, (total, packets) in enumerate(zip(peer + cost, f.used_packet_deliveries)):
        axes[1].text(j, total + 2.2, f'{total:.2f} kB\n{packets:.0f} packet deliveries', ha='center', fontsize=9)
    axes[1].set(xticks=x, xticklabels=['Every round', 'Every two rounds'], ylim=(0, 116),
        ylabel='Application traffic [decimal kB / fleet]', title='D: actual lossless application traffic')
    axes[1].legend(frameon=False, fontsize=9, loc='upper right')
    style(axes)
    return svg_image(fig, 'At 24 paid tests per client: changing contact from every round to every two rounds reduces D success from 40.11 to 27.79 percent and mean used traffic from 87.44 to 76.34 decimal kilobytes per fleet.')


def main():
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.titlesize': 11,
        'axes.labelsize': 10, 'svg.hashsalt': 'fedbo-colleague-discussion-v1'})
    manifest = read_json(STUDY / 'run_manifest.json')
    saved = read_json(STUDY / 'verification.json')
    verified = read_json(AUDIT / 'verification.json')
    if manifest['signature'] != saved['signature'] or verified['signature'] != saved['signature']:
        raise RuntimeError('Study and audit signatures differ.')
    if not verified['source_results_unchanged'] or not all(c['verified'] for c in verified['tables_verified']):
        raise RuntimeError('Verified source tables are required.')
    summary = read_csv(STUDY / 'budget_summary.csv')
    effects = read_csv(STUDY / 'programme_bootstrap.csv')
    cells = read_csv(STUDY / 'context_outcomes.csv')
    frequency = read_csv(STUDY / 'frequency_summary.csv')
    gaps = read_csv(STUDY / 'gap_threshold_diagnostics.csv')
    paired = read_csv(STUDY / 'paired_comparisons.csv')
    curves = read_csv(AUDIT / 'learning_curves.csv')
    physical = read_csv(AUDIT / 'initial_final_common_eligible_contexts.csv')
    costs = read_csv(AUDIT / 'paired_budget_costs.csv')
    policies = read_csv(AUDIT / 'complete_policies.csv')
    changes = read_csv(AUDIT / 'budget_change_uncertainty.csv')
    comm_success = read_csv(CONTACT / 'online_summary.csv')
    comm_traffic = read_csv(CONTACT / 'communication_summary.csv')
    comm_verify = read_json(ROOT / 'docs/analysis/lossless_catalogue/verification.json')
    if not comm_verify['source_results_unchanged'] or comm_verify['signature'] != manifest['source_signature']:
        raise RuntimeError('Verified contact-study inputs are required.')
    # The artifact only consumes archived tables. Verify every consumed table
    # covered by the signed-off budget audit before rendering it.
    for path in SOURCES:
        name = path.relative_to(ROOT).as_posix()
        for audit in (verified, comm_verify):
            if name in audit['source_hashes'] and hashlib.sha256(path.read_bytes()).hexdigest() != audit['source_hashes'][name]:
                raise RuntimeError('Audited source changed: ' + name)
    fixed = summary[summary.scope == 'fixed_24_contexts'].set_index(['method', 'queries'])
    final = lambda m: fixed.loc[(m, 100)]
    score = lambda m, q: float(fixed.loc[(m, q), 'context_success_percent'])
    independently_averaged = cells[(cells.scope == 'fixed_24_contexts') & (cells.queries == 100) & (cells.method == D)].groupby(['seed', 'client']).success.mean().mean() * 100
    np.testing.assert_allclose(score(D, 100), independently_averaged, rtol=1e-12, atol=1e-12)
    if len(physical) != 840 or verified['total_paid_requests'] != 36000:
        raise RuntimeError('Unexpected frozen study size.')
    values = {}
    values['BUDGET_TABLE'] = table(['Total paid tests', 'A', 'B', 'D', 'E'],
        [[q] + [f'{score(m, q):.2f}%' for m in METHODS] for q in [24, 25, 50, 100]], numeric=range(5))
    rows = []
    for method in (A, B, E):
        e = effects[(effects.queries == 100) & (effects.baseline == method)].iloc[0]
        rows.append(['D − ' + LETTERS[method], f'+{e.success_delta_pp:.2f} pp',
            f'+{e.lower_percentile_pp:.2f} to +{e.upper_percentile_pp:.2f} pp', f'{e.positive_programmes}/10'])
    values['EFFECT_TABLE'] = table(['Comparison at 100', 'Mean difference', 'Descriptive 95% interval', 'Positive programmes'], rows, numeric=[1, 2, 3])
    values['FREQUENCY_TABLE'] = table(['Frequency', 'A', 'B', 'D', 'E'],
        [[f'{freq:g} Hz'] + [f'{float(frequency[(frequency.scope == "fixed_24_contexts") & (frequency.method == m) & (frequency.queries == 100) & (frequency.frequency == freq)].success_percent.iloc[0]):.2f}%' for m in METHODS] for freq in [.1, .3, .6]], numeric=[1, 2, 3, 4])
    complete = policies[(policies.scope == 'fixed_24_contexts') & (policies.queries == 100)].set_index('method')
    values['QUALITY_TABLE'] = table(['At 100 tests', 'A', 'B', 'D', 'E'], [
        ['Held-out eligible context coverage'] + [f'{final(m).eligible_coverage_percent:.2f}%' for m in METHODS],
        ['Complete eligible policies / 90'] + [f'{int(final(m).complete_eligible_policies)}/90' for m in METHODS],
        ['Every original context near-reference / 90'] + [f'{int(complete.loc[m,"all_contexts_near_reference"])}/90' for m in METHODS],
        ['Failed paid tests / 9,000'] + [f'{int(final(m).failed_paid_requests):,}' for m in METHODS]], numeric=[1, 2, 3, 4])
    values['DISCOVERY_TABLE'] = table(['Retrospective rate at 100', 'A', 'B', 'D', 'E'], [
        ['Selected local recommendation succeeds'] + [f'{final(m).context_success_percent:.2f}%' for m in METHODS],
        ['A successful gain was tested locally'] + [f'{final(m).local_ever_success_percent:.2f}%' for m in METHODS],
        ['A successful gain was tested in that arm’s fleet'] + [f'{final(m).fleet_ever_success_percent:.2f}%' for m in METHODS]], numeric=[1, 2, 3, 4])
    p = paired[paired.queries == 100]
    values['PAIRED_COST_TABLE'] = table(['D versus', 'Common complete policies', 'Paired mean cost change'],
        [[LETTERS[r.baseline], int(r.common_complete_policies), f'{r.paired_J_change_percent:+.2f}%'] for _, r in p.iterrows()], numeric=[1, 2])
    rows = []
    for k, label, unit in [('J', 'Objective J', ''), ('rmse_y', 'Lateral RMSE', ' m'), ('rms_rate_deg_s', 'Applied steering-rate RMS', ' °/s')]:
        a, b = physical['initial_' + k].mean(), physical['final_' + k].mean()
        rows.append([label, f'{a:.4f}{unit}', f'{b:.4f}{unit}', f'{100*(b/a-1):+.2f}%'])
    values['PHYSICAL_TABLE'] = table(['Same 840 eligible cases', 'Factory gain', 'D at 100', 'Change'], rows, numeric=[1, 2, 3])
    values['COMM_TABLE'] = table(['Contact interval', 'D success at 24', 'Peer traffic', 'Cost traffic', 'Total traffic', 'Packet deliveries'],
        [[f'Every {int(r.interval)} round' + ('s' if r.interval > 1 else ''),
            f'{float(comm_success[(comm_success.method == D) & (comm_success.interval == r.interval) & (comm_success.fleet_budget == 216)].context_success_percent.iloc[0]):.2f}%',
            f'{r.used_peer_application_bytes/1000:.2f} kB', f'{r.used_cost_application_bytes/1000:.2f} kB',
            f'{r.used_application_bytes/1000:.2f} kB', f'{r.used_packet_deliveries:.0f}'] for _, r in comm_traffic[comm_traffic.method == D].sort_values('interval').iterrows()], numeric=[1, 2, 3, 4, 5])
    values['BUDGET_FIGURE'] = budget_figure(curves, effects)
    values['QUALITY_FIGURE'] = quality_figure(cells, frequency, physical)
    values['COMM_FIGURE'] = contact_figure(comm_success, comm_traffic)
    values['D100'] = f'{score(D,100):.2f}%'
    values['E100'] = f'{score(E,100):.2f}%'
    values['DELTA100'] = f'{score(D,100)-score(E,100):.2f}'
    gain = changes[(changes.method == D) & (changes.from_queries == 50) & (changes.to_queries == 100)].iloc[0]
    values['GAIN50_100'] = f'{gain.success_delta_pp:.2f}'
    values['GAP10'] = f'{float(gaps[(gaps.method == D) & (gaps.queries == 100) & (gaps.diagnostic_tolerance == .1)].success_percent.iloc[0]):.2f}%'
    values['GAP20'] = f'{float(gaps[(gaps.method == D) & (gaps.queries == 100) & (gaps.diagnostic_tolerance == .2)].success_percent.iloc[0]):.2f}%'
    row = costs[(costs.method == D) & (costs.from_queries == 24) & (costs.to_queries == 100)].iloc[0]
    values['COST24'] = f'{row.mean_J_before:.4f}'
    values['COST100'] = f'{row.mean_J_after:.4f}'
    values['COST_CHANGE'] = f'{row.change_percent:.2f}%'
    values['SOURCE_COMMIT'] = verified['source_commit']
    values['SIGNATURE'] = verified['signature']
    values['GP_ERROR'] = f'{verified["maximum_GP_mean_error"]:.2e}'
    values['SOURCE_INDEX'] = ''.join('<li><code>' + escape(p.relative_to(ROOT).as_posix()) + '</code></li>' for p in sorted(SOURCES))
    provenance = dict(document_date='2026-11-30', source_commit=verified['source_commit'], signature=verified['signature'],
        content_role='Discussion draft; proposed manuscript framing and figure arrangement; no new experiments.',
        input_sha256={p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(SOURCES)})
    values['PROVENANCE'] = json.dumps(provenance, indent=2).replace('</', '<\\/')
    source = TEMPLATE.read_text()
    html = re.sub(r'@@([A-Z0-9_]+)@@', lambda m: values[m.group(1)], source)
    if '@@' in html or 'https://cdn.' in html:
        raise RuntimeError('Incomplete or externally dependent document.')
    OUT.write_text(html, encoding='utf-8')
    print(f'Wrote {OUT} ({OUT.stat().st_size:,} bytes); {len(SOURCES)} frozen inputs; no new rollouts or optimization.')


if __name__ == '__main__':
    main()

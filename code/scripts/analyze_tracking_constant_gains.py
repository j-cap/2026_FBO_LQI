"""Saved constant-gain quality audit; no simulator, BO or fitted model imported.

Primary: the frozen 100-test recommendations on original sinusoidal contexts.
Secondary: already-saved 24/50-test recommendations. Reconstructs all four
held-out repeats and splits J into tracking error and steering-rate terms.
"""
import gzip
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO/'code/results'
OUT = REPO/'docs/analysis/constant_gain_quality'
BANK_COMMIT = 'c682b7757b2a6bc4467a80fef14717f261038678'
GROUPS = {'ab': 'tracking_ab_small_bonus_v1', 'de': 'tracking_budget_extension_v1'}
METHODS = {'A': 'peer_gp_bo', 'B': 'peer_local_cost_bo', 'D': 'peer_exact_shared_bo', 'E': 'peer_exact_local_bo'}
QUERIES = (24, 50, 100)
SCOPES = ('fixed_24_contexts', 'full_18_contexts')
METRICS = ('J', 'rmse_y', 'rms_rate_deg_s', 'peak_y_mean')
BOOTSTRAP_REPEATS = 20000
BOOTSTRAP_SEED = 59183
INPUTS = {}
FROZEN = {}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def read(path):
    path = Path(path)
    body = path.read_bytes().replace(b'\r\n', b'\n')
    relative = path.relative_to(REPO).as_posix()
    if relative in FROZEN:
        blob = hashlib.sha1(f'blob {len(body)}\0'.encode()+body).hexdigest()
        assert blob == FROZEN[relative], 'Frozen source differs: '+relative
    INPUTS[relative] = hashlib.sha256(body).hexdigest()
    return json.loads(body)


def csv(path):
    path = Path(path)
    read_bytes = path.read_bytes().replace(b'\r\n', b'\n')
    relative = path.relative_to(REPO).as_posix()
    assert hashlib.sha1(f'blob {len(read_bytes)}\0'.encode()+read_bytes).hexdigest() == FROZEN[relative]
    INPUTS[relative] = hashlib.sha256(read_bytes).hexdigest()
    return pd.read_csv(path)


def save(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def close(a, b, label):
    np.testing.assert_allclose(a, b, rtol=2e-10, atol=3e-12, equal_nan=True, err_msg=label)


def load_sources():
    tree = subprocess.check_output(['git', 'ls-tree', '-r', '--format=%(objectname) %(path)', BANK_COMMIT,
        *['code/results/'+tag for tag in GROUPS.values()]], cwd=REPO, text=True)
    FROZEN.update({line.split(' ', 1)[1]: line.split(' ', 1)[0] for line in tree.splitlines()})
    manifests = {g: read(ROOT/tag/'run_manifest.json') for g, tag in GROUPS.items()}
    for group, m in manifests.items():
        core = {k: v for k, v in m.items() if k not in ('signature', 'git_head', 'runtime')}
        assert hashlib.sha256(json.dumps(core, sort_keys=True).encode()).hexdigest() == m['signature']
        assert read(ROOT/GROUPS[group]/'completion.json')['signature'] == m['signature']
    ab, de = manifests['ab'], manifests['de']
    assert ab['source_signature'] == de['signature']
    for field in ('physics', 'pool', 'clients', 'validation_seeds'):
        assert ab[field] == de[field]
    for field in ('context_metadata', 'programmes'):
        assert ab['configuration'][field] == de['configuration'][field]
    assert ab['physics']['duration_s'] == 25. and ab['physics']['dt'] == .05
    assert len(ab['clients']) == 9 and len(ab['validation_seeds']) == 4
    for name, expected in ab['source_hashes'].items():
        assert sha256(REPO/name) == expected, name
        INPUTS[name] = expected
    bank = {}; counts = {}; paths = []
    for group in ('de', 'ab'):
        tag, m = GROUPS[group], manifests[group]
        folder = ROOT/tag/'evaluation/validation'
        actual = sorted(folder.glob('*.json'))
        expected = sorted(p for p in FROZEN if p.startswith('code/results/'+tag+'/evaluation/validation/'))
        assert [p.relative_to(REPO).as_posix() for p in actual] == expected, 'Missing evaluation batches'
        seen = set(); fresh = reused = 0
        for path in actual:
            batch = read(path); paths.append(path)
            assert batch['signature'] == m['signature'] and batch['role'] == 'validation'
            assert batch['noise_seed'] == m['validation_seeds'][batch['repeat']]
            assert batch['candidates'] == [r['candidate'] for r in batch['rows']]
            for row in batch['rows']:
                key = batch['context'], row['candidate'], batch['repeat']
                assert key not in seen; seen.add(key)
                if row['complete']:
                    close(row['J'], row['rmse_y']/.25+row['rms_rate_deg_s']/10., 'raw closed-loop J')
                else:
                    assert row['J'] is None
                feasible = bool(row['complete'] and row['peak_y'] <= 2. and row['peak_beta_deg'] <= 6.
                                and row['peak_speed_error'] <= 2.)
                assert feasible == row['feasible']
                if key in bank:
                    assert group == 'ab' and row == bank[key], 'Changed reused observation'
                    reused += 1
                else:
                    bank[key] = row; fresh += 1
        counts[group] = dict(batches=len(actual), rows=len(seen), unique_added=fresh, reused=reused)
        verification = read(ROOT/tag/'verification.json')
        if group == 'de':
            assert verification['heldout_rollouts'] == len(seen)
        else:
            assert (verification['new_heldout_rollouts'], verification['reused_heldout_rollouts']) == (fresh, reused)
    assert counts['de']['rows'] == 23664 and counts['ab']['rows'] == 11612
    assert counts['ab']['reused'] == 7936 and len(bank) == 27340
    references = csv(ROOT/GROUPS['de']/'empirical_references.csv')
    reference_cost = {}
    for row in references.itertuples():
        repeats = [bank[row.context, row.candidate, i] for i in range(4)]
        assert all(r['complete'] and r['feasible'] and r['integration_resolved'] for r in repeats)
        reference_cost[row.context] = np.mean([r['J'] for r in repeats])
        close(row.J, reference_cost[row.context], 'frozen reference cost')
    return manifests, bank, reference_cost, counts


def reconstruct(manifests, bank, reference_cost):
    main = manifests['ab']; metadata = main['configuration']['context_metadata']
    contexts = [r['id'] for r in metadata]; pool = main['pool']; records = []; used = set()
    gain_by_id = {entry['id']: entry['gains'] for entry in pool}
    deployment = read(ROOT/'tracking_continuous_driving_v1/catalogues.json')
    paid = 0; missing = 0; mapped = 0
    for group, tag in GROUPS.items():
        letters = ('A', 'B') if group == 'ab' else ('D', 'E')
        manifest = manifests[group]
        for job in manifest['jobs']:
            seed = job['seed']
            run = read(ROOT/tag/('runs' if group == 'ab' else 'runs/k1')/f'{seed}.json')
            assert run['signature'] == manifest['signature'] and run['state']['round'] == 100
            assert run['clients'] == manifest['clients']
            for letter in letters:
                method = METHODS[letter]
                assert manifest['configuration']['bonus_by_method'][method] == .5
                data = run['state']['methods'][method]
                assert len(data['events']) == 900
                paid += len(data['events'])
                for i, client in enumerate(main['clients']):
                    events = [e for e in data['events'] if e['client'] == i]
                    assert [e['local_evaluation'] for e in events] == list(range(1, 101))
                    programme = main['configuration']['programmes'][str(seed)][client['id']]
                    fixed = set(programme[:24])
                    for q in QUERIES:
                        snapshot = data['snapshots'][str(q*9)]
                        assert snapshot['queries_per_client'] == [q]*9
                        for ci, meta in enumerate(metadata):
                            context = meta['id']
                            good = [e for e in events[:q] if e['context'] == context and e['eligible']]
                            if good:
                                best = min(e['J'] for e in good)
                                candidate = min(e['candidate'] for e in good if e['J'] <= best+1e-12*max(1., abs(best)))
                            else:
                                candidate = None
                            assert snapshot['recommendations'][i][ci] == candidate
                            if q == 100:
                                saved = deployment[f'{seed}/{i}'][letter][ci]
                                assert saved['candidate'] == candidate and saved['context'] == context
                                assert saved['gains'] == (gain_by_id[candidate] if candidate else None)
                            repeats = [bank[context, candidate, j] for j in range(4)] if candidate else []
                            used.update((context, candidate, j) for j in range(4) if candidate)
                            mapped += len(repeats); missing += not bool(repeats)
                            eligible = bool(repeats) and all(r['complete'] and r['feasible'] and r['integration_resolved'] for r in repeats)
                            row = dict(seed=seed, client=i, arm=letter, queries=q, context=context,
                                speed=meta['speed'], frequency=meta['frequency'], candidate=candidate,
                                in_fixed24=context in fixed, available=bool(repeats), eligible=eligible,
                                eligible_repeats=sum(r['complete'] and r['feasible'] and r['integration_resolved'] for r in repeats),
                                reference_J=reference_cost[context])
                            for field in ('J', 'rmse_y', 'rms_rate_deg_s'):
                                row[field] = float(np.mean([r[field] for r in repeats])) if eligible else np.nan
                            row['peak_y_mean'] = float(np.mean([r['peak_y'] for r in repeats])) if eligible else np.nan
                            row['peak_y_worst'] = float(max(r['peak_y'] for r in repeats)) if eligible else np.nan
                            row['success'] = bool(eligible and row['J']/reference_cost[context]-1 <= .05)
                            if eligible:
                                close(row['J'], row['rmse_y']/.25+row['rms_rate_deg_s']/10., 'mean J decomposition')
                            records.append(row)
    assert paid == 36000 and len(records) == 19440
    return pd.DataFrame(records), dict(paid_observations=paid, recommendation_cells=len(records),
        mapped_repeat_slots=mapped, unavailable_cells=missing, unique_selected_bank_rows=len(used))


def scope_views(cells):
    return pd.concat([cells[cells.in_fixed24].assign(scope='fixed_24_contexts'),
                      cells.assign(scope='full_18_contexts')], ignore_index=True)


def policy_table(views):
    rows = []
    for (scope, q, seed, client, arm), data in views.groupby(['scope', 'queries', 'seed', 'client', 'arm']):
        complete = bool(data.eligible.all())
        row = dict(scope=scope, queries=q, seed=seed, client=client, arm=arm, contexts=len(data),
            context_success=data.success.mean(), eligible_coverage=data.eligible.mean(), complete_eligible=complete)
        row.update({field: data[field].mean() if complete else np.nan for field in METRICS})
        rows.append(row)
    return pd.DataFrame(rows)


def verify_old_tables(views, policies):
    expected_cells = csv(ROOT/GROUPS['ab']/'context_outcomes.csv')
    expected_cells = expected_cells[expected_cells.arm.isin(['A0.5', 'B0.5', 'D0.5', 'E0.5'])
                                    & expected_cells.scope.isin(SCOPES)].copy()
    expected_cells['arm'] = expected_cells.arm.str[0]
    expected_cells['client'] = expected_cells.client.str.rsplit('_', n=1).str[-1].astype(int)
    keys = ['scope', 'queries', 'seed', 'client', 'arm', 'context']
    a = views.set_index(keys).sort_index(); b = expected_cells.set_index(keys).sort_index()
    assert a.index.equals(b.index)
    for key in ('eligible', 'success'):
        assert np.array_equal(a[key], b[key]), key
    assert a.candidate.fillna('').equals(b.candidate.fillna(''))
    close(a.J, b.J, 'all saved context costs')
    expected = csv(ROOT/GROUPS['ab']/'client_outcomes.csv')
    expected = expected[expected.arm.isin(['A0.5', 'B0.5', 'D0.5', 'E0.5']) & expected.scope.isin(SCOPES)].copy()
    expected['arm'] = expected.arm.str[0]
    expected['client'] = expected.client.str.rsplit('_', n=1).str[-1].astype(int)
    keys = ['scope', 'queries', 'seed', 'client', 'arm']
    a = policies.set_index(keys).sort_index(); b = expected.set_index(keys).sort_index()
    assert a.index.equals(b.index)
    for field in ('contexts', 'context_success', 'eligible_coverage', 'J'):
        close(a[field], b[field], 'saved policy '+field)
    assert np.array_equal(a.complete_eligible, b.complete_eligible)
    return len(expected_cells), len(expected)


def paired(data, baseline, unit, label, with_bootstrap=True):
    keys = ['seed', 'client']+(['context'] if unit == 'context' else [])
    a = data[data.arm == 'D'].set_index(keys).sort_index()
    b = data[data.arm == baseline].set_index(keys).sort_index()
    assert a.index.equals(b.index)
    eligibility = 'eligible' if unit == 'context' else 'complete_eligible'
    common = a[eligibility] & b[eligibility]
    x, y = a.loc[common], b.loc[common]
    n = len(x)
    row = dict(**label, baseline=baseline, unit=unit, matched_units=len(a), common_eligible_units=n)
    seeds = list(range(10100, 10110))
    counts = x.groupby(level='seed').size().reindex(seeds, fill_value=0).to_numpy()
    sx = {k: x[k].groupby(level='seed').sum().reindex(seeds, fill_value=0).to_numpy() for k in METRICS}
    sy = {k: y[k].groupby(level='seed').sum().reindex(seeds, fill_value=0).to_numpy() for k in METRICS}
    row['programmes_with_pairs'] = int((counts > 0).sum())
    identity = '|'.join(map(str, [BOOTSTRAP_SEED, unit, baseline, *label.values()]))
    seed = int.from_bytes(hashlib.sha256(identity.encode()).digest()[:4], 'little')
    if with_bootstrap and n:
        draw = np.random.default_rng(seed).integers(0, 10, (BOOTSTRAP_REPEATS, 10))
        valid = counts[draw].sum(axis=1) > 0
        draw = draw[valid]
    else:
        draw = None
    for field in METRICS:
        mean_x = sx[field].sum()/n if n else np.nan
        mean_y = sy[field].sum()/n if n else np.nan
        row[field+'_D'] = mean_x; row[field+'_baseline'] = mean_y
        row[field+'_change_percent'] = 100*(mean_x/mean_y-1) if n else np.nan
        if draw is not None:
            effect = 100*(sx[field][draw].sum(axis=1)/sy[field][draw].sum(axis=1)-1)
            row[field+'_ci_low'], row[field+'_ci_high'] = np.quantile(effect, [.025, .975])
        else:
            row[field+'_ci_low'] = row[field+'_ci_high'] = np.nan
    row['tracking_J_delta'] = (row['rmse_y_D']-row['rmse_y_baseline'])/.25
    row['rate_J_delta'] = (row['rms_rate_deg_s_D']-row['rms_rate_deg_s_baseline'])/10.
    close(row['tracking_J_delta']+row['rate_J_delta'], row['J_D']-row['J_baseline'], 'paired cost terms')
    for field in ('J', 'rmse_y', 'rms_rate_deg_s'):
        tolerance = 1e-12*np.maximum(1., abs(y[field]))
        difference = x[field]-y[field]
        row[field+'_wins'] = int((difference < -tolerance).sum())
        row[field+'_losses'] = int((difference > tolerance).sum())
        row[field+'_ties'] = n-row[field+'_wins']-row[field+'_losses']
    units = [dict(**label, baseline=baseline, unit=unit, seed=seed, count=int(counts[i]),
        **{field+'_D_sum': float(sx[field][i]) for field in METRICS},
        **{field+'_baseline_sum': float(sy[field][i]) for field in METRICS}) for i, seed in enumerate(seeds)]
    return row, units


def comparisons(views, policies):
    primary = []; units = []; cell_rows = []; frequency = []; contexts = []; balanced = []
    for (scope, q), data in policies.groupby(['scope', 'queries']):
        for baseline in ('A', 'B', 'E'):
            row, part = paired(data, baseline, 'policy', dict(scope=scope, queries=q))
            primary.append(row); units.extend(part)
    for (scope, q), data in views.groupby(['scope', 'queries']):
        if q != 100:
            continue
        for baseline in ('A', 'B', 'E'):
            row, part = paired(data, baseline, 'context', dict(scope=scope, queries=q))
            cell_rows.append(row); units.extend(part)
        for freq, group in data.groupby('frequency'):
            for baseline in ('A', 'B', 'E'):
                row, _ = paired(group, baseline, 'context', dict(scope=scope, queries=q, frequency=freq))
                frequency.append(row)
        if scope == 'full_18_contexts':
            for context, group in data.groupby('context'):
                for baseline in ('A', 'B', 'E'):
                    row, _ = paired(group, baseline, 'context', dict(scope=scope, queries=q, context=context), False)
                    contexts.append(row)
    fixed = policies[policies.scope == 'fixed_24_contexts']
    for baseline in ('A', 'B', 'E'):
        cohorts = []
        for q in QUERIES:
            group = fixed[fixed.queries == q]
            a = group[group.arm == 'D'].set_index(['seed', 'client'])
            b = group[group.arm == baseline].set_index(['seed', 'client'])
            cohorts.append(set(a.index[a.complete_eligible & b.complete_eligible]))
        cohort = set.intersection(*cohorts)
        for q in QUERIES:
            group = fixed[fixed.queries == q]
            group = group[[key in cohort for key in zip(group.seed, group.client)]]
            row, _ = paired(group, baseline, 'policy', dict(scope='balanced_fixed24', queries=q))
            balanced.append(row)
    return {name: pd.DataFrame(rows) for name, rows in [('paired_policy_comparisons', primary),
        ('paired_programme_sums', units), ('paired_context_comparisons', cell_rows),
        ('by_frequency', frequency), ('by_context', contexts), ('balanced_budget_comparisons', balanced)]}


def coverage(views, policies):
    rows = []
    for (scope, q, arm), data in views.groupby(['scope', 'queries', 'arm']):
        p = policies[(policies.scope == scope) & (policies.queries == q) & (policies.arm == arm)]
        rows.append(dict(scope=scope, queries=q, arm=arm, contexts=len(data),
            available_contexts=int(data.available.sum()), eligible_contexts=int(data.eligible.sum()),
            unavailable_contexts=int((~data.available).sum()), failed_contexts=int((data.available & ~data.eligible).sum()),
            complete_policies=int(p.complete_eligible.sum()), total_policies=len(p),
            near_reference_percent=100*p.context_success.mean(), eligible_coverage_percent=100*p.eligible_coverage.mean()))
    return pd.DataFrame(rows)


def verify_previous_aggregate(analyses, covered):
    expected = csv(ROOT/GROUPS['ab']/'paired_comparisons.csv')
    p = analyses['paired_policy_comparisons']
    for row in expected[(expected.arm == 'D0.5') & expected.baseline.isin(['A0.5', 'B0.5', 'E0.5'])].itertuples():
        actual = p[(p.scope == 'fixed_24_contexts') & (p.queries == row.queries) & (p.baseline == row.baseline[0])].iloc[0]
        assert actual.common_eligible_units == row.common_complete_eligible_policies
        close([actual.J_D, actual.J_baseline, actual.J_change_percent],
              [row.paired_mean_J_arm, row.paired_mean_J_baseline, row.paired_mean_J_change_percent], 'previous paired cost')
    expected = csv(ROOT/GROUPS['ab']/'budget_summary.csv')
    for row in expected[expected.arm.isin(['A0.5', 'B0.5', 'D0.5', 'E0.5']) & expected.scope.isin(SCOPES)].itertuples():
        actual = covered[(covered.scope == row.scope) & (covered.queries == row.queries) & (covered.arm == row.arm[0])].iloc[0]
        close([actual.near_reference_percent, actual.eligible_coverage_percent, actual.complete_policies],
              [row.context_success_percent, row.eligible_coverage_percent, row.complete_eligible_policies], 'previous coverage')


def compressed_csv(path, frame):
    with Path(path).open('wb') as stream:
        with gzip.GzipFile(filename='', fileobj=stream, mode='wb', mtime=0) as compressed:
            compressed.write(frame.to_csv(index=False).encode())


def figures(analyses):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'svg.fonttype': 'none', 'svg.hashsalt': 'constant-gain-quality',
                         'axes.spines.top': False, 'axes.spines.right': False})
    primary = analyses['paired_policy_comparisons']
    primary = primary[(primary.scope == 'fixed_24_contexts') & (primary.queries == 100)].set_index('baseline').loc[['A', 'B', 'E']]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8), constrained_layout=True)
    for ax, metric, title in zip(axes, ['J', 'rmse_y', 'rms_rate_deg_s'], ['Combined cost J', 'Tracking RMSE', 'Steering-rate RMS']):
        for i, (baseline, row) in enumerate(primary.iterrows()):
            ax.plot([row[metric+'_ci_low'], row[metric+'_ci_high']], [i, i], color='#245fb8', lw=2)
            ax.plot(row[metric+'_change_percent'], i, 'o', color='#245fb8')
        ax.axvline(0, color='#888888', lw=1)
        ax.set(yticks=range(3), yticklabels=['D / A (84 policies)', 'D / B (87 policies)', 'D / E (82 policies)'],
               title=title, xlabel='D change (%) — lower is better', ylim=(2.6, -.6))
        ax.grid(axis='x', alpha=.15)
    fig.suptitle('100 tests, constant gains on matched sinusoidal tasks; 95% programme-cluster intervals')
    fig.savefig(OUT/'matched_quality.svg', bbox_inches='tight', metadata={'Date': None})
    fig.savefig(OUT/'matched_quality.png', bbox_inches='tight', dpi=160); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for i, (base, row) in enumerate(primary.iterrows()):
        axes[0].barh(i-.16, row.tracking_J_delta, .28, color='#b95548', label='Tracking term' if i == 0 else None)
        axes[0].barh(i+.16, row.rate_J_delta, .28, color='#2c8c86', label='Steering-rate term' if i == 0 else None)
        axes[0].plot(row.J_D-row.J_baseline, i, 'ko', label='Total J change' if i == 0 else None)
    axes[0].set(yticks=range(3), yticklabels=['D / A', 'D / B', 'D / E'], xlabel='Absolute J difference', title='Cost components at 100 tests')
    axes[0].invert_yaxis()
    axes[0].axvline(0, color='#888888', lw=1); axes[0].legend(fontsize=9)
    freq = analyses['by_frequency']; freq = freq[(freq.scope == 'fixed_24_contexts') & (freq.baseline == 'A')].sort_values('frequency')
    for metric, label, color in [('J', 'Cost J', '#245fb8'), ('rmse_y', 'Tracking RMSE', '#b95548'), ('rms_rate_deg_s', 'Steering-rate RMS', '#2c8c86')]:
        axes[1].plot(freq.frequency, freq[metric+'_change_percent'], 'o-', label=label, color=color)
    axes[1].axhline(0, color='#888888', lw=1)
    axes[1].set(xlabel='Reference frequency (Hz)', ylabel='D / A change (%)', title='Frequency diagnostic: eligible context pairs', xticks=[.1, .3, .6])
    axes[1].legend(fontsize=9)
    fig.savefig(OUT/'cost_components.svg', bbox_inches='tight', metadata={'Date': None})
    fig.savefig(OUT/'cost_components.png', bbox_inches='tight', dpi=160); plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifests, bank, refs, bank_counts = load_sources()
    cells, reconstructed = reconstruct(manifests, bank, refs)
    views = scope_views(cells); policies = policy_table(views)
    context_rows, policy_rows = verify_old_tables(views, policies)
    analyses = comparisons(views, policies); covered = coverage(views, policies)
    verify_previous_aggregate(analyses, covered)
    compressed_csv(OUT/'controller_context_outcomes.csv.gz', cells)
    compressed_csv(OUT/'policy_outcomes.csv.gz', policies)
    for name, frame in analyses.items():
        frame.to_csv(OUT/(name+'.csv'), index=False)
    covered.to_csv(OUT/'coverage.csv', index=False)
    figures(analyses)
    for name, expected in INPUTS.items():
        assert sha256(REPO/name) == expected, 'Read-only analysis changed '+name
    save(OUT/'input_manifest.json', dict(source_bank_commit=BANK_COMMIT, queries=list(QUERIES), primary_queries=100,
        scopes=list(SCOPES), beta_bo=.5, heldout_noise_seeds=manifests['ab']['validation_seeds'],
        aggregation='Policy means over the same context set; pooled paired policy ratio; cluster bootstrap of all ten programme groups.',
        bootstrap_repeats=BOOTSTRAP_REPEATS, bootstrap_seed=BOOTSTRAP_SEED, inputs=INPUTS))
    save(OUT/'verification.json', dict(source_bank_commit=BANK_COMMIT, source_files=len(INPUTS),
        source_banks=bank_counts, unique_heldout_rows=len(bank), **reconstructed,
        saved_context_rows_reconstructed=context_rows, saved_policy_rows_reconstructed=policy_rows,
        prior_cost_and_success_tables_reproduced=True, raw_cost_decompositions_checked=True,
        source_files_unchanged=True, new_rollouts=0, new_BO_queries=0,
        analysis_script_sha256=sha256(Path(__file__))))
    primary = analyses['paired_policy_comparisons']
    primary = primary[(primary.scope == 'fixed_24_contexts') & (primary.queries == 100)]
    print('Saved constant-gain evaluation verified; no simulator or optimizer was run.')
    print(primary[['baseline', 'common_eligible_units', 'J_change_percent', 'J_ci_low', 'J_ci_high',
                   'rmse_y_change_percent', 'rmse_y_ci_low', 'rmse_y_ci_high',
                   'rms_rate_deg_s_change_percent', 'rms_rate_deg_s_ci_low', 'rms_rate_deg_s_ci_high']].to_string(index=False))
    print('Outputs: '+str(OUT))


if __name__ == '__main__':
    main()

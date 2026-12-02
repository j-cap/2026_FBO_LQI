"""Audit and analyze frozen continuous-driving results without changing the study.

Default: read-only reconstruction of every saved outcome and paired table,
plus checks of the two archived representative trajectories. --replay-checks
also reproduces two failure cases and five cases with platform-dependent noise
byte hashes. These are exact saved-case diagnostics, not new learning trials.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import platform
import sys

for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'
ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

import tracking_continuous_driving as original
from src.tracking_continuous_reference import MODES, gain_schedule, make_reference
from src.tracking_task import control, errors, measurement_noise, rhs

SOURCE = ROOT/'results/tracking_continuous_driving_v1'
OUT = REPO/'docs/analysis/continuous_driving'
PAIRS = [('D_scheduled', 'E_scheduled'), ('D_scheduled', 'A_scheduled'),
         ('D_scheduled', 'B_scheduled'), ('D_scheduled', 'factory'),
         ('D_scheduled', 'D_fixed'), ('B_scheduled', 'B_fixed')]
RESULT_COMMIT = 'f8b63ba1bb206650a9126884c7d8b5ccf1b29a2b'


def close(a, b, label, rtol=2e-10, atol=3e-11):
    np.testing.assert_allclose(a, b, rtol=rtol, atol=atol, equal_nan=True, err_msg=label)


def check_csv(actual, name, keys):
    expected = pd.read_csv(SOURCE/(name+'.csv'))
    a = actual.set_index(keys).sort_index()
    b = expected.set_index(keys).sort_index()
    assert a.index.equals(b.index), name+' row identities'
    assert set(a.columns) == set(b.columns), name+' columns'
    for column in a:
        if pd.api.types.is_numeric_dtype(a[column]) or a[column].isna().all():
            close(a[column].astype(float), pd.to_numeric(b[column]), name+' '+column)
        else:
            assert a[column].fillna('').astype(str).equals(b[column].fillna('').astype(str)), name+' '+column


def reference_inputs(manifest):
    with np.load(SOURCE/'references.npz', allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in archive.files}
    assert original.arrays_hash(arrays) == manifest['reference_arrays_sha256']
    refs, contexts = {}, {}
    for name in manifest['configuration']['routes']:
        ref = make_reference(name, manifest['physics'], manifest['configuration'])
        for field in ('t', 'v', 'kappa', 'r', 'pose', 'ay_ref'):
            close(ref[field], arrays[name+'_'+field], 'portable reference '+name+' '+field)
            ref[field] = arrays[name+'_'+field]
        refs[name] = ref
        contexts[name] = {field: arrays[name+'_'+field] for field in ('weights', 'context', 'transition')}
        weights = contexts[name]['weights']
        assert np.all(weights >= 0) and np.allclose(weights.sum(axis=1), 1.)
        context = contexts[name]['context']
        # Independently reconstruct speed/log-frequency corner coefficients.
        metadata = manifest['context_metadata']
        for k in range(0, ref['drive_steps'], 10):
            speed, frequency = context[k, :2]
            grid = [(sorted({r['speed'] for r in metadata}), speed),
                    (np.log(sorted({r['frequency'] for r in metadata})), np.log(frequency))]
            parts = []
            for axis, value in grid:
                high = min(max(int(np.searchsorted(axis, value, side='right')), 1), len(axis)-1)
                low = high-1
                z = (np.clip(value, axis[0], axis[-1])-axis[low])/(axis[high]-axis[low])
                parts.append({float(axis[low]): 1-z, float(axis[high]): z})
            expected = [parts[0].get(float(r['speed']), 0.)*parts[1].get(float(np.log(r['frequency'])), 0.) for r in metadata]
            close(weights[k:k+10], np.tile(expected, (10, 1)), 'corner weights')
    return refs, contexts


def audit():
    manifest = original.read(SOURCE/'run_manifest.json')
    completion = original.read(SOURCE/'completion.json')
    signature = manifest['signature']
    assert manifest['mode'] == 'main' and manifest['git_head'] == 'a33eef3ca41f477eb2c92d8f67f3dae410b75fcd'
    assert signature == completion['signature']
    excluded = {'signature', 'catalogue_file_sha256', 'reference_file_sha256', 'git_head', 'runtime'}
    assert original.body_hash({k: v for k, v in manifest.items() if k not in excluded}) == signature
    verification = original.read(SOURCE/'verification.json')
    assert verification['signature'] == signature
    for name, expected in verification['files'].items():
        assert original.digest(SOURCE/name) == expected, name
    for group in ('source_inputs', 'source_hashes'):
        for name, expected in manifest[group].items():
            assert original.digest(REPO/name) == expected, name
    catalogues = original.read(SOURCE/'catalogues.json')
    common, reconstructed, inputs, archived_noise = original.archive_catalogues(manifest['configuration'])
    assert reconstructed == catalogues and inputs == manifest['source_inputs']
    assert original.body_hash(catalogues) == manifest['catalogue_sha256']
    assert original.digest(SOURCE/'catalogues.json') == manifest['catalogue_file_sha256']
    assert original.digest(SOURCE/'references.npz') == manifest['reference_file_sha256']
    assert common['physics'] == manifest['physics'] and common['clients'] == manifest['clients']
    refs, contexts = reference_inputs(manifest)
    rows, windows, results, noise_mismatches = [], [], [], []
    physics = manifest['physics']
    seen = set()
    for job in manifest['jobs']:
        assert job['noise_seed'] == original.seed_for(manifest['configuration']['noise_namespace'],
            job['seed'], job['client'], job['route'], job['repeat'])
        assert job['noise_seed'] not in seen | archived_noise
        seen.add(job['noise_seed'])
        result = original.read(SOURCE/'runs'/(original.job_key(job)+'.json'))
        assert result['signature'] == signature and result['job'] == job
        assert original.body_hash({k: v for k, v in result.items() if k != 'result_sha256'}) == result['result_sha256']
        assert [x['candidate'] for x in result['outcomes']] == MODES
        noise = measurement_noise(physics, refs[job['route']]['id'], job['noise_seed'], 3600)
        actual = hashlib.sha256(np.ascontiguousarray(noise, dtype='<f8').tobytes()).hexdigest()
        if actual != result['noise_sha256']:
            noise_mismatches.append(job)
        case = f'{job["seed"]}/{job["client"]}/{job["route"]}/{job["repeat"]}'
        for row in result['outcomes']:
            assert row['noise_seed'] == job['noise_seed']
            assert row['substeps'] in (2, 4, 8)
            eligible = bool(row['complete'] and row['feasible'] and row['integration_resolved'])
            assert row['eligible'] == eligible
            feasible = row['complete'] and all(row[name] <= physics['feasibility'][limit] for name, limit in
                [('peak_y', 'peak_lateral_error_m'), ('peak_beta_deg', 'peak_beta_deg'), ('peak_speed_error', 'peak_speed_error_m_s')])
            assert row['feasible'] == feasible
            if row['complete']:
                close(row['J'], row['rmse_y']/physics['score']['lateral_scale_m']+
                      row['rms_rate_deg_s']/physics['score']['steer_rate_scale_deg_s'], 'physical J')
            else:
                assert row['J'] is None
            rows.append(dict(case=case, **job, mode=row['candidate']) | {k: v for k, v in row.items() if k not in ('candidate', 'noise_seed')})
        for window in result['windows']:
            windows.append(dict(case=case, **job, **window))
        if original.representative(job):
            assert original.digest(SOURCE/result['trace_file']) == result['trace_sha256']
        results.append(result)
    assert len(results) == completion['complete_cases'] == 360
    assert len(rows) == completion['logical_drives'] == 2520
    assert len(windows) == 37800
    frame, window_frame = pd.DataFrame(rows), pd.DataFrame(windows)
    check_csv(frame, 'outcomes', ['case', 'mode'])
    check_csv(window_frame, 'transition_windows', ['case', 'mode', 'maneuver', 'boundary'])
    checks = dict(signature=signature, result_commit=RESULT_COMMIT, source_files=len(manifest['source_inputs']),
        implementation_files=len(manifest['source_hashes']), output_files=len(verification['files']),
        paid_catalogue_corners=6480, paid_queries_reconstructed=36000, cases=360, outcomes=2520,
        boundary_windows=37800, source_runtime=manifest['runtime'],
        audit_runtime=dict(python=platform.python_version(), numpy=np.__version__,
                           scipy=original.scipy.__version__, platform=platform.platform()),
        exact_regenerated_noise_hashes=360-len(noise_mismatches),
        platform_noise_hash_mismatches=[original.job_key(j) for j in noise_mismatches],
        all_complete=bool(frame.complete.all()), all_integration_resolved=bool(frame.integration_resolved.all()),
        maximum_integration_error_ratio=float(frame.integration_error_ratio.max()),
        steering_clip_count=int(((frame.rate_clip_fraction > 0) | (frame.total_clip_fraction > 0)).sum()))
    return manifest, catalogues, refs, contexts, results, frame, window_frame, checks, noise_mismatches


def summary(frame):
    rows, units = [], []
    for mode in MODES:
        data = frame[frame['mode'] == mode]
        good, complete = data[data.eligible], data[data.complete]
        rows.append(dict(mode=mode, cases=len(data), complete=int(data.complete.sum()), feasible=int(data.feasible.sum()),
            eligible=int(data.eligible.sum()), failed=int((~data.eligible).sum()), numerical_terminations=int((~data.complete).sum()),
            unresolved=int((~data.integration_resolved).sum()), eligible_J=good.J.mean(), eligible_rmse_y=good.rmse_y.mean(),
            eligible_rms_rate_deg_s=good.rms_rate_deg_s.mean(), completed_rms_raw_rate_deg_s=complete.rms_raw_rate_deg_s.mean(),
            completed_rate_clip_fraction=complete.rate_clip_fraction.mean(), completed_total_clip_fraction=complete.total_clip_fraction.mean(),
            fallback_target_weight=data.fallback_target_weight.mean()))
        for seed, g in data.groupby('seed'):
            units.append(dict(seed=seed, mode=mode, cases=len(g), eligibility=g.eligible.mean(), completion=g.complete.mean(),
                              eligible_cases=int(g.eligible.sum()), conditional_J=g.loc[g.eligible, 'J'].mean()))
    return pd.DataFrame(rows), pd.DataFrame(units)


def bootstrap(values, rng, count):
    values = np.asarray(values, float)
    if len(values) < 2:
        return [np.nan, np.nan]
    return np.quantile(values[rng.integers(0, len(values), (count, len(values)))].mean(axis=1), [.025, .975])


def comparisons(frame, manifest, seed_offset=0):
    rng = np.random.default_rng(manifest['configuration']['bootstrap_seed']+seed_offset)
    rows, units = [], []
    for candidate, reference in PAIRS:
        keys = ['case', 'seed', 'client', 'route', 'repeat']
        a = frame[frame['mode'] == candidate]
        b = frame[frame['mode'] == reference]
        joined = a.merge(b, on=keys, suffixes=('_a', '_b'), validate='one_to_one')
        paired = []
        for seed, group in joined.groupby('seed'):
            good = group[group.eligible_a & group.eligible_b]
            unit = dict(candidate=candidate, reference=reference, seed=int(seed), cases=len(group),
                common_eligible_cases=len(good), relative_J_percent=100.*(good.J_a.mean()/good.J_b.mean()-1.) if len(good) else np.nan,
                eligibility_change_pp=100.*(group.eligible_a.astype(float)-group.eligible_b.astype(float)).mean())
            paired.append(unit); units.append(unit)
        cost = [r['relative_J_percent'] for r in paired if np.isfinite(r['relative_J_percent'])]
        coverage = [r['eligibility_change_pp'] for r in paired]
        low, high = bootstrap(cost, rng, manifest['configuration']['bootstrap_repeats'])
        flo, fhi = bootstrap(coverage, rng, manifest['configuration']['bootstrap_repeats'])
        rows.append(dict(candidate=candidate, reference=reference, expected_cases=len(joined),
            common_eligible_cases=sum(r['common_eligible_cases'] for r in paired), programmes=len(paired),
            programmes_with_common_eligible_cost=len(cost), relative_J_percent=np.mean(cost) if cost else np.nan,
            J_ci_low=low, J_ci_high=high, eligibility_change_pp=np.mean(coverage), eligibility_ci_low=flo, eligibility_ci_high=fhi))
    return pd.DataFrame(rows), pd.DataFrame(units)


def components(frame):
    rows = []
    for route, data in frame.groupby('route'):
        for a, b in PAIRS:
            x = data[data['mode'] == a].set_index('case')
            y = data[data['mode'] == b].set_index('case')
            common = x.eligible & y.eligible
            x, y = x.loc[common], y.loc[common]
            tracking = (x.rmse_y.mean()-y.rmse_y.mean())/.25
            steering = (x.rms_rate_deg_s.mean()-y.rms_rate_deg_s.mean())/10.
            close(tracking+steering, x.J.mean()-y.J.mean(), 'cost decomposition')
            rows.append(dict(route=route, candidate=a, reference=b, common_eligible_cases=len(x),
                candidate_rmse_y=x.rmse_y.mean(), reference_rmse_y=y.rmse_y.mean(),
                candidate_rms_rate=x.rms_rate_deg_s.mean(), reference_rms_rate=y.rms_rate_deg_s.mean(),
                tracking_J_change=tracking, steering_J_change=steering, total_J_change=tracking+steering))
    return pd.DataFrame(rows)


def failure_exclusion_sensitivity(frame, manifest):
    """Post-hoc sensitivity with identical case removal for all seven modes."""
    failed = frame[(frame['mode'] == 'D_scheduled') & ~frame.eligible]
    assert len(failed) == 2 and len(failed[['seed', 'client']].drop_duplicates()) == 1
    cases = set(failed['case'])
    seed, client = failed[['seed', 'client']].iloc[0]
    scenarios = {
        'original': frame,
        'exclude_two_failed_drives': frame[~frame['case'].isin(cases)],
        'exclude_entire_catalogue': frame[~((frame.seed == seed) & (frame.client == client))],
    }
    effects, tracking = [], []
    for name, data in scenarios.items():
        pairs, _ = comparisons(data, manifest)
        pairs = pairs[(pairs.candidate == 'D_scheduled') & pairs.reference.isin(['A_scheduled', 'B_scheduled', 'E_scheduled'])]
        effects.append(pairs.assign(scenario=name, retained_paired_cases=data['case'].nunique()))
        d = data[data['mode'] == 'D_scheduled'].set_index('case')
        for baseline in ['A_scheduled', 'B_scheduled', 'E_scheduled']:
            b = data[data['mode'] == baseline].set_index('case')
            common = d.eligible & b.eligible
            x, y = d.loc[common], b.loc[common]
            tracking.append(dict(scenario=name, baseline=baseline, common_eligible_cases=len(x),
                D_rmse_y=x.rmse_y.mean(), baseline_rmse_y=y.rmse_y.mean(),
                D_rms_rate_deg_s=x.rms_rate_deg_s.mean(), baseline_rms_rate_deg_s=y.rms_rate_deg_s.mean(),
                D_J=x.J.mean(), baseline_J=y.J.mean(), D_all_completed_J=d.J.mean()))
    effects = pd.concat(effects, ignore_index=True)
    original_rows = effects[effects.scenario == 'original'].set_index('reference').sort_index()
    without_failures = effects[effects.scenario == 'exclude_two_failed_drives'].set_index('reference').sort_index()
    for column in ('common_eligible_cases', 'relative_J_percent', 'J_ci_low', 'J_ci_high'):
        close(original_rows[column], without_failures[column], 'failure exclusion already built into paired cost')
    return effects, pd.DataFrame(tracking)


def trace_audit(manifest, catalogues, refs, contexts, results):
    rows = []
    for result in results:
        if 'trace_file' not in result:
            continue
        job = result['job']; ref = refs[job['route']]; physics = manifest['physics']; dt = physics['dt']
        with np.load(SOURCE/result['trace_file'], allow_pickle=False) as archive:
            trace = {k: archive[k] for k in archive.files}
        schedule = gain_schedule(catalogues[f'{job["seed"]}/{job["client"]}'], contexts[job['route']],
                                 physics, manifest['configuration'], manifest['context_metadata'])
        for field in ('gains', 'targets', 'fallback', 'filtered_fallback'):
            close(trace[field], schedule[field], 'archived '+field)
        p = manifest['clients'][job['client']]['params']
        noise = measurement_noise(physics, ref['id'], job['noise_seed'], 3600)
        max_control_error = 0.
        for k in range(3600):
            previous = np.zeros(7) if k == 0 else trace['control'][k-1, :, 0]
            expected, flags = control(trace['state'][k]+noise[k], ref, k, trace['gains'][k], previous, p, physics)
            close(expected, trace['control'][k], 'held control')
            max_control_error = max(max_control_error, float(np.max(abs(expected-trace['control'][k]))))
        for i, row in enumerate(result['outcomes']):
            x = trace['state'][:, i]; u = trace['control'][:, i]
            assert np.isfinite(x).all() and np.isfinite(u).all()
            ey = np.array([errors(x[k:k+1], ref['pose'][k])[1][0] for k in range(3601)])
            close(ey, trace['ey'][:, i], 'lateral error')
            rate = np.diff(np.r_[0., u[:, 0]])/dt
            rmse = np.sqrt(np.mean(ey**2)); rms_rate = np.rad2deg(np.sqrt(np.mean(rate**2)))
            close([rmse, rms_rate, rmse/.25+rms_rate/10.], [row['rmse_y'], row['rms_rate_deg_s'], row['J']], 'trajectory metrics')
            # Independent per-interval residuals, vectorized over time. Controls
            # remain fixed while the recorded state advances through RK4 stages.
            z = x[:-1].copy(); h = dt/row['substeps']
            for _ in range(row['substeps']):
                a = rhs(z, u, p); b = rhs(z+h*a/2, u, p); c = rhs(z+h*b/2, u, p); d = rhs(z+h*c, u, p)
                z += h*(a+2*b+2*c+d)/6
            residual = float(np.max(abs(z-x[1:])))
            close(z, x[1:], 'reset-free RK4 state residual', rtol=1e-11, atol=2e-9)
            rows.append(dict(route=job['route'], mode=row['candidate'], control_error=max_control_error,
                             maximum_state_residual=residual, J_from_trace=rmse/.25+rms_rate/10.))
    assert len(rows) == 14
    return pd.DataFrame(rows)


def replay_worker(task):
    """Only exact saved inputs; never write into the original result directory."""
    from src.tracking_continuous_simulation import rollout
    job, selected, reason = task
    manifest = original.read(SOURCE/'run_manifest.json')
    catalogues = original.read(SOURCE/'catalogues.json')
    refs, contexts = reference_inputs(manifest)
    ref = refs[job['route']]
    result = original.read(SOURCE/'runs'/(original.job_key(job)+'.json'))
    schedule = gain_schedule(catalogues[f'{job["seed"]}/{job["client"]}'], contexts[job['route']],
                             manifest['physics'], manifest['configuration'], manifest['context_metadata'])
    indices = list(range(7)) if selected is None else [MODES.index(selected)]
    rows = []
    for level in sorted({result['outcomes'][i]['substeps'] for i in indices}):
        subset = [i for i in indices if result['outcomes'][i]['substeps'] == level]
        replay, trace = rollout(manifest['clients'][job['client']]['params'], ref, schedule,
                                manifest['physics'], job['noise_seed'], level, subset)
        for j, i in enumerate(subset):
            old, new = result['outcomes'][i], replay[j]
            keys = ['J', 'rmse_y', 'rms_rate_deg_s', 'peak_y', 'peak_beta_deg', 'peak_speed_error', 'peak_ay']
            close([old[k] for k in keys], [new[k] for k in keys], 'saved-case replay', rtol=2e-9, atol=2e-9)
            assert (old['complete'], old['feasible'], old['failure']) == (new['complete'], new['feasible'], new['failure'])
            peak = int(np.nanargmax(abs(trace['ey'][:, j])))
            item = dict(case=original.job_key(job), mode=MODES[i], reason=reason,
                original_result_sha256=result['result_sha256'],
                maximum_metric_error=max(abs(old[k]-new[k]) for k in keys),
                noise_hash_matches=trace['noise_sha256'] == result['noise_sha256'],
                peak_time_s=float(ref['t'][peak]), peak_y=new['peak_y'])
            rows.append(item)
            if selected is not None:
                path = OUT/'diagnostics'/(original.job_key(job)+'_'+selected+'.npz')
                original.atomic_npz(path, dict(t=ref['t'][:3601], ey=trace['ey'][:, j],
                    gains=schedule['gains'][:, i], targets=schedule['targets'][:, i], context=contexts[job['route']]['context'],
                    q=ref['ay_ref'][:3601], control=trace['control'][:, j]))
                item['trace_file'] = path.relative_to(OUT).as_posix()
                item['trace_sha256'] = original.digest(path)
    return rows


def plots(frame, replays):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'svg.fonttype': 'none', 'svg.hashsalt': 'fedbo-deployment-analysis',
                         'axes.spines.top': False, 'axes.spines.right': False})
    colors = ['#65717c', '#d08012', '#12897a', '#245fb8', '#9d60a4', '#91b9b1', '#9bb5db']
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for ax, route, title in zip(axes, ['road_bends', 'road_lane_changes'], ['Bends and S-bends', 'Lane changes and returns']):
        data = frame[frame.route == route]
        means = data.groupby('mode').J.mean().reindex(MODES)
        bars = ax.bar(range(7), means, color=colors)
        for i, mode in enumerate(MODES):
            g = data[data['mode'] == mode]
            failures = int((~g.eligible).sum())
            ax.text(i, means.iloc[i]+.015*means.max(), f'{failures}/180', ha='center', va='bottom', fontsize=9,
                    color='#a32b30' if failures else '#333333')
        ax.set(xticks=range(7), xticklabels=['Factory', 'A sched.', 'B sched.', 'D sched.', 'E sched.', 'B fixed', 'D fixed'],
               ylabel='Whole-route J (all completed cases)', title=title, ylim=(0, means.max()*1.20))
        ax.tick_params(axis='x', labelrotation=35)
        ax.grid(axis='y', alpha=.15)
    fig.suptitle('Labels show constraint failures / 180 cases; every drive completed')
    fig.savefig(OUT/'route_tradeoff.svg', bbox_inches='tight', metadata={'Date': None})
    fig.savefig(OUT/'route_tradeoff.png', bbox_inches='tight', dpi=160)
    plt.close(fig)
    failures = [r for r in replays if r['reason'] == 'scheduled_failure']
    if failures:
        fig, axes = plt.subplots(len(failures), 3, figsize=(13, 6), constrained_layout=True)
        for i, row in enumerate(failures):
            with np.load(OUT/row['trace_file'], allow_pickle=False) as trace:
                t = trace['t']; u = t[:-1]; peak = row['peak_time_s']
                axes[i, 0].plot(t, trace['ey'], color='#a32b30'); axes[i, 0].axhline(2., color='#777777', ls='--')
                axes[i, 0].axhline(-2., color='#777777', ls='--'); axes[i, 0].set(ylabel='Lateral error (m)', title=row['mode']+' / '+row['case'])
                axes[i, 1].plot(u, trace['gains'][:, 0], label='Applied K_y', color='#245fb8')
                axes[i, 1].plot(u, trace['targets'][:, 0], label='Target K_y', color='#9bb5db', ls='--')
                axes[i, 1].set(ylabel='K_y (rad/m)'); axes[i, 1].legend(fontsize=8)
                axes[i, 2].plot(u, trace['context'][:, 1], label='Equivalent frequency', color='#12897a')
                axes[i, 2].set(ylabel='Equivalent f (Hz)')
                for ax in axes[i]:
                    ax.set(xlim=(peak-15, peak+8), xlabel='Time (s)'); ax.axvline(peak, color='#888888', ls=':', lw=1)
                    ax.grid(alpha=.15)
        fig.savefig(OUT/'failure_diagnostics.svg', bbox_inches='tight', metadata={'Date': None})
        fig.savefig(OUT/'failure_diagnostics.png', bbox_inches='tight', dpi=160)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay-checks', action='store_true')
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    manifest, catalogues, refs, contexts, results, frame, windows, checks, mismatches = audit()
    print('Fingerprints, paid catalogue selection and all 2,520 outcomes verified.', flush=True)
    verified_summary, units = summary(frame)
    pairs, paired_units = comparisons(frame, manifest)
    check_csv(verified_summary, 'summary', ['mode'])
    check_csv(units, 'programme_units', ['seed', 'mode'])
    check_csv(pairs, 'paired_comparisons', ['candidate', 'reference'])
    check_csv(paired_units, 'paired_programme_units', ['candidate', 'reference', 'seed'])
    route_summary = frame.groupby(['route', 'mode']).agg(cases=('eligible', 'size'), complete=('complete', 'sum'),
        eligible=('eligible', 'sum'), failed=('eligible', lambda x: int((~x).sum()))).reset_index()
    check_csv(route_summary, 'route_summary', ['route', 'mode'])
    context_rows = []
    for route, c in contexts.items():
        c = c['context']
        context_rows.append(dict(route=route, low_demand_hold_fraction=c[:, 4].mean(),
            frequency_projection_fraction=c[:, 5].mean(), speed_projection_fraction=c[:, 6].mean(),
            frequency_min_hz=c[:, 1].min(), frequency_max_hz=c[:, 1].max()))
    check_csv(pd.DataFrame(context_rows), 'context_summary', ['route'])
    traces = trace_audit(manifest, catalogues, refs, contexts, results)
    route_pairs, route_units = [], []
    for i, (route, data) in enumerate(frame.groupby('route')):
        a, b = comparisons(data, manifest, 1000+i)
        route_pairs.append(a.assign(route=route)); route_units.append(b.assign(route=route))
    failures = frame[(~frame.eligible) & frame['mode'].str.endswith('_scheduled')]
    sensitivity, sensitivity_tracking = failure_exclusion_sensitivity(frame, manifest)
    for name, data in [('verified_summary', verified_summary), ('verified_pairs', pairs), ('verified_programme_units', paired_units),
                       ('route_pairs', pd.concat(route_pairs)), ('route_programme_units', pd.concat(route_units)),
                       ('scheduled_failures', failures), ('representative_trace_checks', traces),
                       ('cost_components', components(frame)), ('failure_exclusion_sensitivity', sensitivity),
                       ('failure_exclusion_tracking', sensitivity_tracking)]:
        data.to_csv(OUT/(name+'.csv'), index=False)
    cached = OUT/'replay_checks.json'
    if args.replay_checks:
        tasks = [(j, None, 'platform_noise_hash') for j in mismatches]
        for seed, route, mode in [(10105, 'road_bends', 'D_scheduled'), (10104, 'road_lane_changes', 'B_scheduled')]:
            job = next(j for j in manifest['jobs'] if j['seed'] == seed and j['client'] == 0 and j['route'] == route and j['repeat'] == 0)
            tasks.append((job, mode, 'scheduled_failure'))
        if args.workers < 1:
            parser.error('workers must be positive')
        if args.workers == 1:
            replays = [row for task in tasks for row in replay_worker(task)]
        else:
            with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
                replays = []
                for i, rows in enumerate(pool.map(replay_worker, tasks), 1):
                    replays.extend(rows)
                    print(f'Saved-case diagnostic {i}/{len(tasks)} matched.', flush=True)
        original.save(cached, dict(signature=manifest['signature'], checks=replays))
    elif cached.exists():
        data = original.read(cached)
        assert data['signature'] == manifest['signature']
        replays = data['checks']
    else:
        replays = []
    for row in replays:
        if 'trace_file' in row:
            assert original.digest(OUT/row['trace_file']) == row['trace_sha256']
    checks.update(representative_trajectories_checked=len(traces), exact_saved_case_diagnostics=len(replays),
        maximum_replay_metric_error=max((r['maximum_metric_error'] for r in replays), default=None),
        maximum_recorded_state_residual=float(traces.maximum_state_residual.max()),
        experiment_results_modified=False,
        saved_tables_reconstructed=8, analysis_script_sha256=original.digest(Path(__file__)),
        posthoc_failure_exclusion_scenarios=3,
        noise_hash_note=f'{checks["exact_regenerated_noise_hashes"]}/360 noise hashes reproduce byte for byte in the audit runtime. '
            'The optional saved-case checks reproduce all seven physical outcomes for each nonidentical hash; the original Windows data and hashes remain unchanged.')
    for name, expected in original.read(SOURCE/'verification.json')['files'].items():
        assert original.digest(SOURCE/name) == expected, 'Analysis modified '+name
    plots(frame, replays)
    original.save(OUT/'verification.json', checks)
    print('Paired tables, 37,800 boundary windows and 14 saved trajectories verified.', flush=True)
    print(pairs[['candidate', 'reference', 'common_eligible_cases', 'relative_J_percent', 'J_ci_low', 'J_ci_high']].to_string(index=False))


if __name__ == '__main__':
    multiprocessing.freeze_support()
    main()

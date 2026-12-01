"""Reset-free deployment of exogenous, frozen gain schedules on the old plant.

Each controller is evaluated once per 50 ms interval. RK4 refinement changes
plant integration only; controls are held across all stages and substeps.
"""
import hashlib

import numpy as np

from .tracking_task import _agreement, control, errors, measurement_noise, rhs
from .tracking_continuous_reference import MODES


def rollout(p, ref, schedules, physics, noise_seed, substeps, indices=None):
    indices = list(range(len(MODES))) if indices is None else list(indices)
    gains = schedules['gains'][:, indices]
    count, n, dt = len(indices), ref['drive_steps'], physics['dt']
    x = np.tile([*ref['pose'][0], ref['v'][0], 0., ref['r'][0]], (count, 1))
    previous, previous_raw = np.zeros(count), np.zeros(count)
    noise = measurement_noise(physics, ref['id'], noise_seed, n)
    stopped = np.zeros(count, bool)
    stop_time = np.full(count, np.nan)
    sums = np.zeros((count, 7))  # ey, ex, ep, ev, applied rate, delta, raw rate
    peaks = np.zeros((count, 5))  # ey, beta, ev, ay, utilization
    clips = np.zeros((count, 4))
    violation_samples = np.zeros((count, 3), int)
    violations_seen = np.zeros((count, 3), bool)
    trace = dict(state=np.full((n+1, count, 6), np.nan),
                 control=np.full((n, count, 2), np.nan),
                 raw_command=np.full((n, count), np.nan),
                 ey=np.full((n+1, count), np.nan), ay=np.full((n, count), np.nan))
    trace['state'][0] = x
    f = physics['feasibility']
    bounds = np.array([f['peak_lateral_error_m'], f['peak_beta_deg'], f['peak_speed_error_m_s']])

    def monitor(pose, speed, u, time):
        _, ey, _ = errors(x, pose)
        deriv, aux = rhs(x, u, p, auxiliary=True)
        beta = np.rad2deg(abs(aux['beta']))
        numeric = (~np.isfinite(x).all(axis=1) | ~np.isfinite(deriv).all(axis=1)
                   | (beta > 40.) | (x[:, 3] < -2.) | (abs(x[:, 5]) > 5.))
        newly_stopped = numeric & ~stopped
        stop_time[newly_stopped] = time
        values = np.column_stack((abs(ey), beta, abs(x[:, 3]-speed), abs(aux['ay']), aux['util']))
        active = ~stopped
        peaks[active] = np.maximum(peaks[active], np.nan_to_num(values[active], nan=1e30, posinf=1e30, neginf=1e30))
        violations_seen[active] |= values[active, :3] > bounds
        stopped[:] |= numeric
        return ey, aux['ay'], values[:, :3]

    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        for k in range(n):
            ex, ey, ep = errors(x, ref['pose'][k])
            ev = ref['v'][k]-x[:, 3]
            measured = x+noise[k]
            _, my, mp = errors(measured, ref['pose'][k])
            raw_fb = gains[k, :, 0]*my+gains[k, :, 1]*mp+gains[k, :, 2]*(ref['r'][k]-measured[:, 5])
            # Completely unclipped feedback + feedforward: the actuator limiter
            # must not conceal command jumps caused by changing gains.
            raw = raw_fb+np.arctan((p['l_f']+p['l_r'])*ref['kappa'][k])
            u, flags = control(measured, ref, k, gains[k], previous, p, physics)
            ey, ay, values = monitor(ref['pose'][k], ref['v'][k], u, k*dt)
            active = ~stopped
            applied_rate = (u[:, 0]-previous)/dt
            raw_rate = (raw-previous_raw)/dt
            sums[active] += np.column_stack((ey*ey, ex*ex, ep*ep, ev*ev,
                                             applied_rate**2, u[:, 0]**2, raw_rate**2))[active]
            clips[active] += flags[active]
            violation_samples[active] += values[active] > bounds
            trace['ey'][k, active] = ey[active]
            trace['ay'][k, active] = ay[active]
            trace['control'][k, active] = u[active]
            trace['raw_command'][k, active] = raw[active]
            h = dt/substeps
            for j in range(substeps):
                # Only active modes are integrated. A terminated mode is never
                # reset or resumed and has no subsequent state/control samples.
                active = ~stopped
                if not active.any():
                    break
                z, uu = x[active], u[active]
                k1 = rhs(z, uu, p)
                k2 = rhs(z+h*k1/2, uu, p)
                k3 = rhs(z+h*k2/2, uu, p)
                k4 = rhs(z+h*k3, uu, p)
                x[active] = z+h*(k1+2*k2+2*k3+k4)/6
                a = (j+1)/substeps
                pose = (1-a)*ref['pose'][k]+a*ref['pose'][k+1]
                speed = (1-a)*ref['v'][k]+a*ref['v'][k+1]
                monitor(pose, speed, u, (k+a)*dt)
                # Keep internal inactive rows finite for vectorized monitoring;
                # their public traces remain NaN and their scores remain null.
                x[stopped] = [*ref['pose'][k], ref['v'][k], 0., ref['r'][k]]
                u[stopped] = 0.
            active = ~stopped
            previous[active] = u[active, 0]
            previous_raw[active] = raw[active]
            trace['state'][k+1, active] = x[active]
        ex, ey, ep = errors(x, ref['pose'][n])
        active = ~stopped
        sums[active, :4] += np.column_stack((ey*ey, ex*ex, ep*ep, (ref['v'][n]-x[:, 3])**2))[active]
        trace['ey'][n, active] = ey[active]
        violation_samples[active] += np.column_stack((abs(ey),
            np.rad2deg(abs(np.arctan2(x[:, 4], np.maximum(abs(x[:, 3]), 1e-6)))),
            abs(ref['v'][n]-x[:, 3])))[active] > bounds
    rms = np.sqrt(sums/np.array([n+1]*4+[n]*3))
    objective = rms[:, 0]/physics['score']['lateral_scale_m']+np.rad2deg(rms[:, 4])/physics['score']['steer_rate_scale_deg_s']
    result = []
    for i, index in enumerate(indices):
        complete = not bool(stopped[i])
        violations = [label for label, bad in zip(('lateral_error', 'sideslip', 'speed_error'), violations_seen[i]) if bad]
        row = dict(candidate=MODES[index], complete=complete,
                   feasible=bool(complete and not violations), substeps=substeps,
                   failure='numeric_or_state_guard' if stopped[i] else ','.join(violations),
                   termination_time_s=float(stop_time[i]) if stopped[i] else None,
                   J=float(objective[i]) if complete else None,
                   peak_y=float(peaks[i, 0]), peak_beta_deg=float(peaks[i, 1]),
                   peak_speed_error=float(peaks[i, 2]), peak_ay=float(peaks[i, 3]),
                   peak_utilization=float(peaks[i, 4]),
                   violation_control_samples=violation_samples[i].tolist(),
                   noise_seed=int(noise_seed),
                   fallback_target_weight=float(schedules['fallback'][:, index].mean()),
                   fallback_filtered_weight=float(schedules['filtered_fallback'][:, index].mean()))
        for j, key in enumerate(('rmse_y', 'rmse_x', 'rmse_heading_deg', 'rmse_speed',
                                 'rms_rate_deg_s', 'rms_steer_deg', 'rms_raw_rate_deg_s')):
            value = np.rad2deg(rms[i, j]) if j in (2, 4, 5, 6) else rms[i, j]
            row[key] = float(value) if complete else None
        for j, key in enumerate(('fb_clip_fraction', 'total_clip_fraction', 'rate_clip_fraction', 'accel_clip_fraction')):
            row[key] = float(clips[i, j]/n) if complete else None
        raw_rate = np.diff(np.r_[0., trace['raw_command'][:, i]])/dt
        row['peak_raw_rate_deg_s'] = float(np.rad2deg(np.nanmax(abs(raw_rate)))) if np.isfinite(raw_rate).any() else None
        row['peak_gain_step_relative'] = float(np.max(abs(np.diff(gains[:, i], axis=0))/np.asarray(physics['gains']['nominal'])))
        result.append(row)
    trace['indices'] = np.asarray(indices)
    trace['noise_sha256'] = hashlib.sha256(np.ascontiguousarray(noise, dtype='<f8').tobytes()).hexdigest()
    return result, trace


def resolved_rollout(p, ref, schedules, physics, noise_seed):
    """Refine unresolved modes only; gain/noise/controller clocks stay identical."""
    levels = physics['integration']['substeps']
    previous, _ = rollout(p, ref, schedules, physics, noise_seed, levels[0])
    pending = list(range(len(MODES)))
    output = [None]*len(MODES)
    n = ref['drive_steps']
    traces = dict(state=np.full((n+1, len(MODES), 6), np.nan),
                  control=np.full((n, len(MODES), 2), np.nan),
                  raw_command=np.full((n, len(MODES)), np.nan),
                  ey=np.full((n+1, len(MODES)), np.nan), ay=np.full((n, len(MODES)), np.nan))
    for level in levels[1:]:
        current, tr = rollout(p, ref, schedules, physics, noise_seed, level, pending)
        again, next_previous = [], []
        for j, index in enumerate(pending):
            row = current[j]
            ok, ratio = _agreement(previous[j], row, physics)
            row.update(integration_resolved=ok, integration_error_ratio=ratio,
                       eligible=bool(row['complete'] and row['feasible'] and ok))
            output[index] = row
            for key in traces:
                traces[key][:, index] = tr[key][:, j]
            if not ok:
                again.append(index); next_previous.append(row)
        pending, previous = again, next_previous
        if not pending:
            break
    traces['noise_sha256'] = tr['noise_sha256']
    return output, traces


def window_metrics(ref, traces, physics, cfg):
    """Predeclared boundary windows; missing/terminated windows have null RMSE."""
    dt, n = physics['dt'], ref['drive_steps']
    rows = []
    for event in ref['events']:
        for edge in ('start_s', 'end_s'):
            center = event[edge]
            lo = max(0, round((center-cfg['transition_half_window_s'])/dt))
            hi = min(n, round((center+cfg['transition_half_window_s'])/dt))
            for j, mode in enumerate(MODES):
                error = traces['ey'][lo:hi+1, j]
                controls = traces['control'][max(lo-1, 0):hi, j, 0]
                complete = bool(np.isfinite(error).all() and np.isfinite(controls).all())
                rows.append(dict(mode=mode, maneuver=event['name'], boundary=edge,
                    window_start_s=lo*dt, window_end_s=hi*dt, window_complete=complete,
                    rmse_y=float(np.sqrt(np.mean(error**2))) if complete else None,
                    peak_y=float(np.max(abs(error))) if complete else None,
                    rms_rate_deg_s=float(np.rad2deg(np.sqrt(np.mean((np.diff(controls)/dt)**2)))) if complete else None))
    return rows

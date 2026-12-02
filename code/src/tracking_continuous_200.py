"""Four new scheduled controllers using the unchanged continuous simulator."""
import numpy as np

from . import tracking_continuous_simulation as frozen

NEW_MODES = ['A_200', 'B_200', 'D_200', 'E_200']
OLD_MODES = ['factory', 'A_100', 'B_100', 'D_100', 'E_100']
MODES = OLD_MODES + NEW_MODES
SCHEDULED_INDICES = [1, 2, 3, 4]
TRACE_FIELDS = ['state', 'control', 'raw_command', 'ey', 'ay']
GAIN_FIELDS = ['gains', 'targets', 'fallback', 'filtered_fallback']


def resolved_rollout(plant, ref, schedules, physics, noise_seed):
    """Use the original rollout/acceptance math; integrate only indices 1–4."""
    levels, n = physics['integration']['substeps'], ref['drive_steps']
    previous, _ = frozen.rollout(plant, ref, schedules, physics, noise_seed, levels[0], SCHEDULED_INDICES)
    pending = list(range(4))
    output = [None] * 4
    traces = dict(state=np.full((n + 1, 4, 6), np.nan), control=np.full((n, 4, 2), np.nan),
                  raw_command=np.full((n, 4), np.nan), ey=np.full((n + 1, 4), np.nan),
                  ay=np.full((n, 4), np.nan))
    for level in levels[1:]:
        current, tr = frozen.rollout(plant, ref, schedules, physics, noise_seed, level,
                                    [SCHEDULED_INDICES[i] for i in pending])
        again, next_previous = [], []
        for j, index in enumerate(pending):
            row = current[j]
            ok, ratio = frozen._agreement(previous[j], row, physics)
            row.update(candidate=NEW_MODES[index], integration_resolved=ok,
                       integration_error_ratio=ratio,
                       eligible=bool(row['complete'] and row['feasible'] and ok))
            output[index] = row
            for key in TRACE_FIELDS:
                traces[key][:, index] = tr[key][:, j]
            if not ok:
                again.append(index)
                next_previous.append(row)
        pending, previous = again, next_previous
        if not pending:
            break
    traces['noise_sha256'] = tr['noise_sha256']
    return output, traces


def window_metrics(ref, traces, physics, cfg):
    """The original reference-boundary windows, restricted to the four new modes."""
    dt, n = physics['dt'], ref['drive_steps']
    rows = []
    for event in ref['events']:
        for edge in ('start_s', 'end_s'):
            center = event[edge]
            lo = max(0, round((center - cfg['transition_half_window_s']) / dt))
            hi = min(n, round((center + cfg['transition_half_window_s']) / dt))
            for j, mode in enumerate(NEW_MODES):
                error = traces['ey'][lo:hi + 1, j]
                controls = traces['control'][max(lo - 1, 0):hi, j, 0]
                complete = bool(np.isfinite(error).all() and np.isfinite(controls).all())
                rows.append(dict(mode=mode, maneuver=event['name'], boundary=edge,
                    window_start_s=lo * dt, window_end_s=hi * dt, window_complete=complete,
                    rmse_y=float(np.sqrt(np.mean(error ** 2))) if complete else None,
                    peak_y=float(np.max(abs(error))) if complete else None,
                    rms_rate_deg_s=float(np.rad2deg(np.sqrt(np.mean((np.diff(controls) / dt) ** 2)))) if complete else None))
    return rows

"""Outcome-independent road geometry, preview context and catalogue scheduling.

No costs, vehicle measurements, fitted models or evaluation banks enter here.
The frequency coordinate is an equivalent reference-demand descriptor on roads.
"""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import lfilter

from .tracking_task import _reference, references

MODES = ['factory', 'A_scheduled', 'B_scheduled', 'D_scheduled', 'E_scheduled',
         'B_fixed', 'D_fixed']
METHODS = {'A': 'peer_gp_bo', 'B': 'peer_local_cost_bo',
           'D': 'peer_exact_shared_bo', 'E': 'peer_exact_local_bo'}


def smooth(z):
    """Septic C3 step; its first three derivatives vanish at both ends."""
    z = np.clip(z, 0., 1.)
    return z**4 * (35 + z * (-84 + z * (70 - 20*z)))


def step_derivatives(t, start, end):
    z = np.clip((t-start)/(end-start), 0., 1.)
    first = 140*z**3*(1-z)**3/(end-start)
    second = 420*z**2*(1-z)**2*(1-2*z)/(end-start)**2
    return smooth(z), first, second


def make_reference(name, physics, cfg):
    """180-second continuous drive, followed by five seconds of straight preview.

    Bends are prescribed smooth lateral demands. Lane changes are exact 3.5 m
    lateral-position steps: curvature follows their derivatives, without clipping.
    Speed is total path speed, including the small lateral component.
    """
    dt, duration, preview = physics['dt'], cfg['duration_s'], cfg['preview_s']
    t = np.arange(round((duration+preview)/dt)+1)*dt
    period = {'development': 90., 'road_bends': 120., 'road_lane_changes': 150.}[name]
    v = 25.-5.*np.cos(2*np.pi*t/period)
    vd = 10*np.pi/period*np.sin(2*np.pi*t/period)
    events = []
    if name == 'development':
        frequencies = [.1, .3, .6, .3, .1, .6]
        freq = np.full_like(t, frequencies[0])
        for i in range(1, len(frequencies)):
            boundary = 30.*i
            freq += (frequencies[i]-frequencies[i-1])*smooth((t-boundary)/5.)
            events.append(dict(name=f'frequency_{i}', start_s=boundary, end_s=boundary+5.))
        phase = 2*np.pi*CubicSpline(t, freq).antiderivative()(t)
        envelope = smooth(t/5.)*smooth((duration-t)/5.)
        q = 2.2*envelope*np.sin(phase)
        kappa = q/v**2
    elif name == 'road_bends':
        q = np.zeros_like(t)
        # Fixed geometry, defined before examining any deployed-controller scores.
        bends = [('left_bend', 10., 33., 1.8, 'bend'),
                 ('right_bend', 43., 66., -2.0, 'bend'),
                 ('s_bend_1', 76., 98., 2.2, 's'),
                 ('long_left_bend', 110., 137., 1.2, 'bend'),
                 ('s_bend_2', 146., 169., -2.0, 's')]
        for label, start, end, amplitude, kind in bends:
            window = smooth((t-start)/4.)*smooth((end-t)/4.)
            shape = np.ones_like(t) if kind == 'bend' else np.sin(2*np.pi*(t-start)/(end-start))
            q += amplitude*window*shape
            events.append(dict(name=label, start_s=start, end_s=end))
        kappa = q/v**2
    elif name == 'road_lane_changes':
        y, yd, ydd = (np.zeros_like(t) for _ in range(3))
        legs = [(12., 17., 3.5), (28., 33., -3.5),
                (48., 52., 3.5), (53., 57., -3.5),
                (80., 84.5, -3.5), (98., 102.5, 3.5),
                (125., 128.5, 3.5), (129.5, 133., -3.5),
                (153., 157., 3.5), (164., 168., -3.5)]
        for i, (start, end, displacement) in enumerate(legs):
            step, first, second = step_derivatives(t, start, end)
            y += displacement*step; yd += displacement*first; ydd += displacement*second
            events.append(dict(name=f'lane_change_{i+1}', start_s=start, end_s=end,
                               displacement_m=displacement))
        # psi=asin(yd/v), r=d(psi)/dt, kappa=r/v.  v > |yd| everywhere.
        kappa = (ydd*v-yd*vd)/(v**2*np.sqrt(v*v-yd*yd))
    else:
        raise ValueError('Unknown frozen route: '+name)
    ref = _reference('continuous_'+name, t, v, kappa, route=name, events=events,
                     drive_steps=round(duration/dt), preview_s=preview)
    if name == 'road_lane_changes':
        ref['designed_y'] = y
    return ref


def descriptor(q, dt):
    """Derivative uses this preview window only, including one-sided endpoints."""
    q = np.asarray(q, float)
    def rms(value):
        # Trapezoidal time average avoids double-counting the two endpoints.
        return np.sqrt((np.sum(value*value)-.5*(value[0]**2+value[-1]**2))/(len(value)-1))
    amplitude = float(rms(q))
    derivative = np.gradient(q, dt, edge_order=2)
    return float(rms(derivative)/(2*np.pi*max(amplitude, 1e-30))), amplitude


def calibrate(physics, cfg):
    """Map descriptor anchors to training labels using only flat reference windows."""
    window = round(cfg['preview_s']/physics['dt'])
    anchors = {}
    for ref in references(physics):
        # Training envelope is fully active from 4 to 20 seconds.
        values = [descriptor(ref['ay_ref'][k:k+window+1], physics['dt'])[0]
                  for k in range(round(4./physics['dt']), round(15./physics['dt'])+1,
                                 round(cfg['context_update_s']/physics['dt']))]
        anchors.setdefault(ref['frequency'], []).extend(values)
    labels = sorted(anchors)
    raw = [float(np.median(anchors[f])) for f in labels]
    if not np.all(np.diff(raw) > 0):
        raise RuntimeError('Preview descriptor calibration is not ordered.')
    return dict(raw_anchors_hz=raw, training_labels_hz=labels,
                reference_only=True, flat_window_start_s=[4., 15.],
                raw_anchor_ranges_hz=[[float(min(anchors[f])), float(max(anchors[f]))] for f in labels])


def calibrated_frequency(value, calibration):
    x, y = calibration['raw_anchors_hz'], calibration['training_labels_hz']
    if value < x[0]:
        return y[0]+(value-x[0])*(y[1]-y[0])/(x[1]-x[0])
    if value > x[-1]:
        return y[-1]+(value-x[-1])*(y[-1]-y[-2])/(x[-1]-x[-2])
    return float(np.interp(value, x, y))


def interpolation_weights(speed, frequency, metadata):
    """Bilinear weights in speed/log-frequency, in the original context order."""
    speeds = np.array(sorted({r['speed'] for r in metadata}))
    frequencies = np.log(sorted({r['frequency'] for r in metadata}))

    def bracket(grid, value):
        value = np.clip(value, grid[0], grid[-1])
        hi = int(np.clip(np.searchsorted(grid, value, side='right'), 1, len(grid)-1))
        lo = hi-1
        a = float((value-grid[lo])/(grid[hi]-grid[lo]))
        return {lo: 1-a, hi: a}

    sw, fw = bracket(speeds, speed), bracket(frequencies, np.log(frequency))
    weights = np.zeros(len(metadata))
    for i, r in enumerate(metadata):
        s = int(np.searchsorted(speeds, r['speed']))
        f = int(np.searchsorted(frequencies, np.log(r['frequency'])))
        weights[i] = sw.get(s, 0.)*fw.get(f, 0.)
    return weights


def context_schedule(ref, physics, cfg, metadata, calibration):
    n, dt = ref['drive_steps'], physics['dt']
    window = round(cfg['preview_s']/dt)
    update = round(cfg['context_update_s']/dt)
    weights = np.empty((n, len(metadata)))
    # Columns: planned speed, projected frequency, raw descriptor, RMS demand,
    #          low-demand hold, frequency projection, speed projection.
    context = np.empty((n, 7))
    f = cfg['initial_frequency_hz']
    bounds = calibration['training_labels_hz']
    speeds = [r['speed'] for r in metadata]
    for k in range(0, n, update):
        raw, amplitude = descriptor(ref['ay_ref'][k:k+window+1], dt)
        hold = amplitude < cfg['low_demand_rms_m_s2']
        projected = False
        if not hold:
            mapped = calibrated_frequency(raw, calibration)
            projected = bool(mapped < bounds[0] or mapped > bounds[-1])
            f = float(np.clip(mapped, bounds[0], bounds[-1]))
        speed = float(ref['v'][k])
        speed_projected = bool(speed < min(speeds) or speed > max(speeds))
        context[k:k+update] = [speed, f, raw, amplitude, hold, projected, speed_projected]
        weights[k:k+update] = interpolation_weights(speed, f, metadata)
    mask = np.zeros(n, bool)
    for event in ref['events']:
        for boundary in (event['start_s'], event['end_s']):
            mask |= abs(ref['t'][:n]-boundary) <= cfg['transition_half_window_s']
    return dict(weights=weights, context=context, transition=mask)


def gain_schedule(catalogue, scheduled, physics, cfg, metadata):
    """Filter physical gains every controller tick; fixed modes are fixed at t=0."""
    factory = np.asarray(physics['gains']['nominal'], float)
    weights, n = scheduled['weights'], len(scheduled['weights'])
    gains = np.tile(factory, (n, len(MODES), 1))
    targets = gains.copy()
    fallback = np.ones((n, len(MODES)))
    filtered_fallback = fallback.copy()
    nominal = [r['id'] for r in metadata].index(cfg['fixed_context'])
    alpha = -np.expm1(-physics['dt']/cfg['gain_tau_s'])
    for j, mode in enumerate(MODES[1:], 1):
        letter, kind = mode.split('_')
        rows = catalogue[letter]
        hole = np.array([r['candidate'] is None for r in rows])
        corner_gains = np.asarray([factory if missing else row['gains'] for row, missing in zip(rows, hole)])
        if kind == 'fixed':
            gains[:, j] = targets[:, j] = corner_gains[nominal]
            fallback[:, j] = filtered_fallback[:, j] = float(hole[nominal])
        else:
            targets[:, j] = weights @ corner_gains
            fallback[:, j] = weights @ hole.astype(float)
            gains[1:, j], _ = lfilter([alpha], [1., -(1-alpha)], targets[:-1, j], axis=0,
                                      zi=((1-alpha)*factory)[None, :])
            filtered_fallback[1:, j], _ = lfilter([alpha], [1., -(1-alpha)], fallback[:-1, j],
                                                 zi=[1-alpha])
    return dict(gains=gains, targets=targets, fallback=fallback,
                filtered_fallback=filtered_fallback)


def geometry_audit(ref, physics, cfg):
    n, dt = ref['drive_steps'], physics['dt']
    limits = cfg['planned_limits']
    speed = ref['v'][:n+1]
    result = dict(route=ref['route'], duration_s=n*dt,
                  speed_min=float(speed.min()), speed_max=float(speed.max()),
                  peak_acceleration=float(np.max(abs(np.gradient(speed, dt, edge_order=2)))),
                  peak_lateral_acceleration=float(np.max(abs(ref['ay_ref'][:n+1]))),
                  straight_preview_end=bool(np.all(ref['kappa'][n:] == 0.)))
    if not (result['speed_min'] >= limits['minimum_speed_m_s']-1e-10
            and result['speed_max'] <= limits['maximum_speed_m_s']+1e-10
            and result['peak_acceleration'] <= limits['maximum_acceleration_m_s2']
            and result['peak_lateral_acceleration'] <= limits['maximum_lateral_acceleration_m_s2']
            and result['straight_preview_end']):
        raise RuntimeError('Planned route exceeds frozen limits: '+str(result))
    if 'designed_y' in ref:
        result['lane_geometry_error_m'] = float(np.max(abs(ref['pose'][:, 1]-ref['designed_y'])))
        if result['lane_geometry_error_m'] > 1e-4:
            raise RuntimeError('Lane-change geometry no longer realizes the prescribed displacement.')
    return result

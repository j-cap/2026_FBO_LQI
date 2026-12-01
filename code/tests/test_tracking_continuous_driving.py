"""Deployment semantics, preview isolation, paid provenance and paired failures."""
from copy import deepcopy
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
import tracking_continuous_driving as runner
from src import tracking_continuous_reference as reference
from src import tracking_continuous_simulation as sim
from src.tracking_continuous_report import statistics
from src.tracking_task import rollout as old_rollout, references, measurement_noise


class ContinuousDrivingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.real = runner.setup(smoke=True)

    def short(self, seconds=1.):
        s = self.real
        physics = deepcopy(s['physics'])
        ref = references(physics)[0]
        length = round(seconds/physics['dt'])+1
        for key in ('t', 'v', 'kappa', 'r', 'pose', 'ay_ref'):
            ref[key] = ref[key][:length].copy()
        physics['duration_s'] = seconds
        ref['drive_steps'] = len(ref['t'])-1
        return physics, ref

    def schedules(self, n):
        factory = self.real['physics']['gains']['nominal']
        return dict(gains=np.tile(factory, (n, 7, 1)), fallback=np.zeros((n, 7)),
                    filtered_fallback=np.zeros((n, 7)))

    def test_catalogues_paid_beta_and_worker_isolation(self):
        s = self.real
        self.assertEqual(len(s['catalogues']), 90)
        for letter in reference.METHODS:
            rows = [r for c in s['catalogues'].values() for r in c[letter]]
            self.assertEqual(sum(r['candidate'] is None for r in rows), 3)
            self.assertTrue(all(r['beta_bo'] == .5 for r in rows))
            self.assertTrue(all(r['paid_query'] is None or 1 <= r['paid_query'] <= 100 for r in rows))
            self.assertFalse(any('J' in row for row in rows))
        self.assertEqual(set(runner.worker_payload(s)), {'signature', 'cfg', 'physics', 'clients',
            'metadata', 'catalogues', 'refs', 'contexts', 'out'})
        main_jobs = [(seed, client, route, repeat) for seed in range(10100, 10110)
            for client in range(9) for route in s['cfg']['routes'] for repeat in range(2)]
        self.assertEqual(len(main_jobs)*7, 2520)
        seeds = {runner.seed_for(s['cfg']['noise_namespace'], *j) for j in main_jobs}
        self.assertEqual(len(seeds), 360)
        self.assertNotIn(s['jobs'][0]['noise_seed'], seeds)

    def test_geometry_and_exact_lane_displacement(self):
        s = self.real
        for name in ['development', *s['cfg']['routes']]:
            ref = reference.make_reference(name, s['physics'], s['cfg'])
            audit = reference.geometry_audit(ref, s['physics'], s['cfg'])
            self.assertLessEqual(audit['peak_lateral_acceleration'], 2.5)
            self.assertLessEqual(audit['peak_acceleration'], .5)
            self.assertEqual(ref['drive_steps'], 3600)
            if name == 'road_lane_changes':
                self.assertLess(audit['lane_geometry_error_m'], 1e-4)
                for event in ref['events']:
                    lo, hi = [round(event[k]/s['physics']['dt']) for k in ('start_s', 'end_s')]
                    self.assertAlmostEqual(ref['pose'][hi, 1]-ref['pose'][lo, 1], event['displacement_m'], places=4)

    def test_reference_only_frequency_calibration_and_preview_boundary(self):
        s = self.real
        calibration = s['spec']['calibration']
        self.assertTrue(calibration['reference_only'])
        t = np.arange(101)*s['physics']['dt']
        for frequency in [.1, .3, .6]:
            for phase in np.linspace(0, 2*np.pi, 16, endpoint=False):
                raw, _ = reference.descriptor(np.sin(2*np.pi*frequency*t+phase), s['physics']['dt'])
                mapped = reference.calibrated_frequency(raw, calibration)
                self.assertAlmostEqual(mapped, frequency, delta=3e-4)
        ref = deepcopy(s['refs']['development'])
        before = reference.context_schedule(ref, s['physics'], s['cfg'], s['metadata'], calibration)
        ref['ay_ref'][101:] += 200.
        after = reference.context_schedule(ref, s['physics'], s['cfg'], s['metadata'], calibration)
        # The first update's exact five-second preview ends at sample 100.
        np.testing.assert_array_equal(before['context'][:10], after['context'][:10])
        self.assertFalse(np.array_equal(before['context'][10:], after['context'][10:]))
        ref['ay_ref'][:] = 0.
        held = reference.context_schedule(ref, s['physics'], s['cfg'], s['metadata'], calibration)
        np.testing.assert_array_equal(held['context'][:, 1], .1)
        np.testing.assert_array_equal(held['context'][:, 4], 1.)

    def test_log_frequency_convex_interpolation_and_hole_filter(self):
        s = self.real
        meta = s['metadata']
        corner = reference.interpolation_weights(24., .3, meta)
        self.assertEqual(np.count_nonzero(corner), 1)
        self.assertEqual(corner[[r['id'] for r in meta].index('s24_f0.3')], 1.)
        middle = reference.interpolation_weights(25., np.sqrt(.1*.3), meta)
        self.assertEqual(np.count_nonzero(middle), 4)
        np.testing.assert_allclose(middle[middle > 0], .25)
        catalogue = deepcopy(s['catalogues']['10100/0'])
        ci = [r['id'] for r in meta].index('s24_f0.3')
        catalogue['D'][ci].update(candidate=None, gains=None, paid_query=None)
        context = dict(weights=np.tile(corner, (30, 1)))
        result = reference.gain_schedule(catalogue, context, s['physics'], s['cfg'], meta)
        d = reference.MODES.index('D_scheduled')
        np.testing.assert_allclose(result['fallback'][:, d], 1.)
        np.testing.assert_allclose(result['gains'][:, d], np.tile(s['physics']['gains']['nominal'], (30, 1)))
        a = reference.MODES.index('A_scheduled')
        alpha = -np.expm1(-.05/.5)
        expected = np.asarray(s['physics']['gains']['nominal'], float)
        for k in range(30):
            np.testing.assert_allclose(result['gains'][k, a], expected, atol=1e-14)
            expected += alpha*(result['targets'][k, a]-expected)
        bfixed = reference.MODES.index('B_fixed')
        np.testing.assert_allclose(result['gains'][:, bfixed], np.tile(catalogue['B'][ci]['gains'], (30, 1)))

    def test_constant_controller_matches_frozen_simulator(self):
        s = self.real
        physics, ref = self.short(6.)
        n = ref['drive_steps']
        schedules = self.schedules(n)
        pool = [dict(id=mode, gains=physics['gains']['nominal']) for mode in reference.MODES]
        old, traces = old_rollout(s['clients'][0]['params'], ref, pool, physics, 1234567, 2, reference.MODES)
        new, tr = sim.rollout(s['clients'][0]['params'], ref, schedules, physics, 1234567, 2)
        for i, (a, b) in enumerate(zip(old, new)):
            for key in ('J', 'rmse_y', 'rms_rate_deg_s', 'peak_y', 'peak_beta_deg', 'peak_speed_error'):
                self.assertAlmostEqual(a[key], b[key], places=12)
            self.assertEqual(a['feasible'], b['feasible'])
            np.testing.assert_allclose(tr['state'][:, i], traces[a['candidate']]['state'], atol=1e-12)
        expected_noise = measurement_noise(physics, ref['id'], 1234567, n)
        self.assertEqual(tr['noise_sha256'], hashlib.sha256(np.ascontiguousarray(expected_noise, dtype='<f8').tobytes()).hexdigest())
        self.assertTrue(np.allclose(tr['state'][:, 0], tr['state'][:, 6]))

    @staticmethod
    def simple_rhs(x, u, p, auxiliary=False):
        derivative = np.zeros_like(x)
        derivative[:, 0] = x[:, 3]
        derivative[:, 1] = u[:, 0]
        aux = dict(beta=np.zeros(len(x)), ay=np.zeros(len(x)), util=np.zeros(len(x)))
        return (derivative, aux) if auxiliary else derivative

    def test_zoh_previous_steering_and_single_initialization(self):
        s = self.real
        physics, ref = self.short(1.)
        n, calls = ref['drive_steps'], []
        def custom_control(x, r, k, gains, previous, p, cfg):
            calls.append((k, x.copy(), previous.copy()))
            return np.column_stack((np.full(len(x), .01*(k+1)), np.zeros(len(x)))), np.zeros((len(x), 4), bool)
        with patch.object(sim, 'rhs', self.simple_rhs), patch.object(sim, 'control', custom_control):
            _, trace = sim.rollout(s['clients'][0]['params'], ref, self.schedules(n), physics, 123, 8)
        self.assertEqual(len(calls), n)
        for k, _, previous in calls:
            np.testing.assert_allclose(previous, .01*k)
        # A reset at any boundary or a controller call at an RK4 stage breaks this.
        np.testing.assert_allclose(trace['state'][:, 0, 1], np.r_[0., np.cumsum(.01*np.arange(1, n+1)*physics['dt'])])
        np.testing.assert_allclose(trace['state'][:, 0, 0], np.arange(n+1)*physics['dt']*20.)

    def test_recovered_violation_still_fails_and_termination_has_no_partial_J(self):
        s = self.real
        physics, ref = self.short(.4)
        physics['feasibility']['peak_lateral_error_m'] = .001
        n = ref['drive_steps']
        def reversing(x, r, k, gains, previous, p, cfg):
            return np.column_stack((np.full(len(x), .1 if k < n//2 else -.1), np.zeros(len(x)))), np.zeros((len(x), 4), bool)
        with patch.object(sim, 'rhs', self.simple_rhs), patch.object(sim, 'control', reversing):
            rows, trace = sim.rollout(s['clients'][0]['params'], ref, self.schedules(n), physics, 123, 2)
        self.assertTrue(rows[0]['complete'])
        self.assertFalse(rows[0]['feasible'])
        self.assertAlmostEqual(trace['state'][-1, 0, 1], 0.)
        self.assertGreater(rows[0]['peak_y'], .001)
        def broken_rhs(x, u, p, auxiliary=False):
            derivative, aux = self.simple_rhs(x, u, p, True)
            derivative[x[:, 0] > .2] = np.nan
            return (derivative, aux) if auxiliary else derivative
        with patch.object(sim, 'rhs', broken_rhs):
            rows, trace = sim.rollout(s['clients'][0]['params'], ref, self.schedules(n), physics, 123, 2)
        self.assertFalse(rows[0]['complete'])
        self.assertIsNone(rows[0]['J'])
        self.assertIsNone(rows[0]['rmse_y'])
        self.assertTrue(np.isnan(trace['state'][-1]).all())

    def test_resolution_changes_only_integration(self):
        s = self.real
        physics, ref = self.short(.5)
        schedules = self.schedules(ref['drive_steps'])
        outcomes, trace = sim.resolved_rollout(s['clients'][0]['params'], ref, schedules, physics, 12345)
        self.assertEqual(len(outcomes), 7)
        self.assertTrue(all(r['integration_resolved'] for r in outcomes))
        self.assertTrue(all(r['eligible'] for r in outcomes))
        self.assertTrue(all(r['substeps'] >= 2 for r in outcomes))
        self.assertEqual(trace['control'].shape, (10, 7, 2))

    def test_paired_cost_excludes_ineligible_cases_and_counts_all_failures(self):
        rows = []
        jobs = []
        for seed in (1, 2):
            for client in (0, 1):
                case = f'{seed}/{client}'
                jobs.append(dict(seed=seed, client=client))
                for mode in reference.MODES:
                    eligible = not (mode == 'B_scheduled' and client == 1)
                    J = 4. if mode == 'B_scheduled' and eligible else (0.001 if not eligible else 2.)
                    rows.append(dict(case=case, seed=seed, client=client, route='x', repeat=0, mode=mode,
                        eligible=eligible, complete=True, feasible=eligible, integration_resolved=True,
                        J=J, rmse_y=1., rms_rate_deg_s=2., fallback_target_weight=0.,
                        rms_raw_rate_deg_s=3., rate_clip_fraction=0., total_clip_fraction=0.))
        manifest = dict(jobs=jobs, configuration=dict(bootstrap_seed=123, bootstrap_repeats=100))
        summary, _, pairs, units = statistics(pd.DataFrame(rows), manifest)
        pair = pairs[(pairs.candidate == 'D_scheduled') & (pairs.reference == 'B_scheduled')].iloc[0]
        self.assertEqual(pair.common_eligible_cases, 2)
        self.assertEqual(pair.expected_cases, 4)
        self.assertEqual(pair.programmes_with_common_eligible_cost, 2)
        self.assertEqual(pair.relative_J_percent, -50.)
        self.assertEqual(pair.eligibility_change_pp, 50.)
        self.assertEqual(int(summary[summary['mode'] == 'B_scheduled'].iloc[0].failed), 2)
        self.assertEqual(len(units[(units.candidate == 'D_scheduled') & (units.reference == 'B_scheduled')]), 2)
        with self.assertRaises(RuntimeError):
            statistics(pd.DataFrame(rows[:-1]), manifest)

    def test_resume_skips_complete_cases_and_rejects_modified_checkpoints(self):
        with tempfile.TemporaryDirectory() as directory:
            state = deepcopy(self.real)
            state['out'] = Path(directory)
            state['jobs'] = [dict(seed=123, client=0, route='development', repeat=0, noise_seed=123)]
            runner.initialize(state)
            runner.save(state['out']/'preflight.json', dict(signature=state['signature']))
            job = state['jobs'][0]
            def fake_worker(j):
                outcomes = [dict(candidate=m, noise_seed=123, substeps=2, eligible=True,
                    complete=True, feasible=True, integration_resolved=True, J=1.) for m in reference.MODES]
                ref = state['refs'][j['route']]
                noise = measurement_noise(state['physics'], ref['id'], j['noise_seed'], ref['drive_steps'])
                result = dict(signature=state['signature'], job=j, outcomes=outcomes,
                    noise_sha256=hashlib.sha256(np.ascontiguousarray(noise, dtype='<f8').tobytes()).hexdigest())
                result['result_sha256'] = runner.body_hash(result)
                runner.save(runner.run_path(state, j), result)
                return 'fake', 0.
            with patch.object(runner, 'live_worker', side_effect=fake_worker) as worker, patch.object(runner, 'analyze'):
                runner.run(state, 1)
                runner.run(state, 1)
                self.assertEqual(worker.call_count, 1)
            saved = runner.read(runner.run_path(state, job))
            saved['outcomes'][0]['J'] = .5
            with self.assertRaisesRegex(RuntimeError, 'contents changed'):
                runner.validate_result(state, job, saved)


if __name__ == '__main__':
    unittest.main()

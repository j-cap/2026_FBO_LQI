"""Paid-source selection, unchanged physics, paired estimators and resumable reuse."""
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import tracking_continuous_200 as runner
import numpy as np
import pandas as pd
from src.tracking_continuous_200_report import statistics


class Continuous200Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.study = runner.setup(smoke=True)

    def test_paid_200_incumbents_reference_arrays_and_worker_payload(self):
        s = self.study
        self.assertEqual(len(s['catalogues']), 90)
        self.assertEqual(len(s['jobs']), 2)
        self.assertEqual(s['spec']['reference_arrays_sha256'], runner.base.arrays_hash(s['assets']))
        late = 0
        for catalogue in s['catalogues'].values():
            for rows in catalogue.values():
                for row in rows:
                    self.assertNotIn('J', row)
                    self.assertEqual(row['beta_bo'], .5)
                    if row['paid_query'] is not None:
                        self.assertTrue(1 <= row['paid_query'] <= 200)
                        late += row['paid_query'] > 100
        self.assertGreater(late, 0)
        self.assertFalse(set(runner.worker_payload(s)) & {'bo', 'histories', 'validation', 'evaluation', 'spec'})
        old = runner.read(s['archive_dir'] / 'run_manifest.json')
        for job in s['jobs']:
            self.assertIn(job, old['jobs'])
        full = runner.setup()
        self.assertEqual(len(full['jobs']) * 4, 1440)
        self.assertEqual(len(full['jobs']) * 5, 1800)
        self.assertEqual(full['contexts'].keys(), s['contexts'].keys())
        for route in s['refs']:
            for field in ('t', 'v', 'kappa', 'r', 'pose', 'ay_ref'):
                np.testing.assert_array_equal(s['refs'][route][field], s['assets'][route + '_' + field])

    def test_four_mode_refinement_matches_original_seven_mode_simulator(self):
        s = self.study
        route = 'road_bends'
        ref = deepcopy(s['refs'][route])
        n = 20
        for name in ('t', 'v', 'kappa', 'r', 'pose', 'ay_ref'):
            ref[name] = ref[name][:n + 1].copy()
        ref['drive_steps'] = n
        context = {k: v[:n].copy() for k, v in s['contexts'][route].items()}
        schedule = runner.gain_schedule(s['catalogues']['10100/0'], context, s['physics'], s['driving'], s['metadata'])
        plant = s['clients'][0]['params']
        old, old_trace = runner.simulation.frozen.resolved_rollout(plant, ref, schedule, s['physics'], 12345)
        new, trace = runner.simulation.resolved_rollout(plant, ref, schedule, s['physics'], 12345)
        self.assertEqual(len(new), 4)
        for i, index in enumerate(runner.simulation.SCHEDULED_INDICES):
            self.assertEqual(new[i]['candidate'], runner.NEW_MODES[i])
            for field in ('J', 'rmse_y', 'rms_rate_deg_s', 'peak_y', 'peak_beta_deg', 'peak_speed_error'):
                self.assertAlmostEqual(new[i][field], old[index][field], places=12)
            for field in ('complete', 'feasible', 'eligible', 'integration_resolved', 'substeps'):
                self.assertEqual(new[i][field], old[index][field])
            for field in runner.TRACE_FIELDS:
                np.testing.assert_allclose(trace[field][:, i], old_trace[field][:, index], atol=1e-12)

    def test_resume_reuses_factory_and_100_results_after_new_simulation(self):
        state = dict(self.study)
        fixtures = {j['route']: runner.archived_case(state, j) for j in state['jobs']}
        traces = {}
        for route, record in fixtures.items():
            with np.load(state['archive_dir'] / record['trace_file'], allow_pickle=False) as archive:
                traces[route] = {k: archive[k].copy() for k in archive.files}
        simulated = set()

        def fake(plant, ref, schedule, physics, noise_seed):
            route = ref['route']
            self.assertEqual(schedule['gains'].shape[1], 7)
            record = fixtures[route]
            new = [dict(record['outcomes'][index], candidate=mode)
                   for index, mode in zip(runner.simulation.SCHEDULED_INDICES, runner.NEW_MODES)]
            trace = {k: traces[route][k][:, 1:5].copy() for k in runner.TRACE_FIELDS}
            trace['noise_sha256'] = record['noise_sha256']
            simulated.add(route)
            return new, trace

        original_archive = runner.archived_case
        def after_simulation(s, job):
            self.assertIn(job['route'], simulated)
            return original_archive(s, job)

        with tempfile.TemporaryDirectory() as directory:
            state['out'] = Path(directory)
            runner.initialize(state)
            runner.save(state['out'] / 'preflight.json', dict(signature=state['signature']))
            with patch.object(runner.simulation, 'resolved_rollout', side_effect=fake) as called, \
                    patch.object(runner, 'archived_case', side_effect=after_simulation), patch.object(runner, 'analyze'):
                runner.run(state, 1)
                runner.run(state, 1)
                self.assertEqual(called.call_count, 2)
            job = state['jobs'][0]
            saved = runner.read(runner.run_path(state, job))
            self.assertEqual(len(saved['outcomes']), 9)
            self.assertEqual(saved['new_logical_drives'], 4)
            for i, name in enumerate(runner.SOURCE_NAMES):
                expected = dict(fixtures[job['route']]['outcomes'][i], candidate=runner.SOURCE_TO_MODE[name], origin='archived_100')
                self.assertEqual(saved['outcomes'][i], expected)
            with np.load(state['out'] / saved['trace_file'], allow_pickle=False) as archive:
                self.assertEqual(archive['state'].shape[1], 9)
                np.testing.assert_array_equal(archive['state'][:, :5], traces[job['route']]['state'][:, :5])
            changed = deepcopy(saved)
            changed['outcomes'][0]['J'] += 1.
            changed['result_sha256'] = runner.body_hash({k: v for k, v in changed.items() if k != 'result_sha256'})
            with self.assertRaisesRegex(RuntimeError, 'archived factory/100-test'):
                runner.validate_result(state, job, changed)
            with self.assertRaisesRegex(RuntimeError, 'Smoke'):
                runner.collect(state)

    def test_resume_rejects_modified_manifest_even_with_original_signature(self):
        state = dict(self.study)
        with tempfile.TemporaryDirectory() as directory:
            state['out'] = Path(directory)
            runner.initialize(state)
            path = state['out'] / 'run_manifest.json'
            manifest = runner.read(path)
            manifest['configuration']['bootstrap_repeats'] += 1
            runner.save(path, manifest)
            with self.assertRaisesRegex(RuntimeError, 'Code or inputs changed'):
                runner.initialize(state)

    @staticmethod
    def fake_frame():
        rows, jobs = [], []
        for seed in (1, 2):
            for client in (0, 1):
                job = dict(seed=seed, client=client, route='x', repeat=0, noise_seed=10 * seed + client)
                jobs.append(job)
                for mode in runner.MODES:
                    complete = not (mode == 'D_200' and seed == 1 and client == 0)
                    eligible = complete and not (mode == 'D_200' and seed == 2 and client == 1)
                    value = 2. if mode == 'D_200' else 4.
                    rows.append(dict(case=f'{seed}/{client}', **job, mode=mode, complete=complete,
                        feasible=eligible, eligible=eligible, integration_resolved=True,
                        J=value if complete else None, rmse_y=value / 8 if complete else None,
                        rms_rate_deg_s=value * 5 if complete else None, peak_y=value / 4))
        manifest = dict(jobs=jobs, configuration=dict(bootstrap_seed=123, bootstrap_repeats=100))
        return pd.DataFrame(rows), manifest

    def test_failures_stay_counted_and_cohorts_are_distinct(self):
        frame, manifest = self.fake_frame()
        summary, pairs, _ = statistics(frame, manifest)
        p = pairs[(pairs.candidate == 'D_200') & (pairs.reference == 'E_200')]
        completed = p[p.cohort == 'common_completed'].iloc[0]
        eligible = p[p.cohort == 'common_eligible'].iloc[0]
        self.assertEqual(completed.paired_cases, 3)
        self.assertEqual(eligible.paired_cases, 2)
        self.assertEqual(eligible.failed_candidate, 2)
        self.assertEqual(eligible.J_pooled_percent, -50.)
        self.assertEqual(int(summary[summary['mode'] == 'D_200'].iloc[0].failed), 2)
        with self.assertRaises(RuntimeError):
            statistics(frame.iloc[:-1], manifest)

    def test_both_normalizations_are_explicit_and_different(self):
        frame, manifest = self.fake_frame()
        frame['complete'] = frame['feasible'] = frame['eligible'] = True
        for seed, a, b in [(1, 1., 2.), (2, 10., 10.)]:
            frame.loc[(frame['mode'] == 'D_200') & (frame.seed == seed), 'J'] = a
            frame.loc[(frame['mode'] == 'E_200') & (frame.seed == seed), 'J'] = b
        _, pairs, _ = statistics(frame, manifest)
        row = pairs[(pairs.candidate == 'D_200') & (pairs.reference == 'E_200') & (pairs.cohort == 'common_eligible')].iloc[0]
        self.assertAlmostEqual(row.J_pooled_percent, 100 * (11 / 12 - 1))
        self.assertEqual(row.J_mean_programme_percent, -25.)


if __name__ == '__main__':
    unittest.main()

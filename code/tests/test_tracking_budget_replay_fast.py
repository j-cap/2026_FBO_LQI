"""Exact scheduled-row algebra, archived decisions and content-bound replay reuse."""
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import finish_tracking_budget_200 as finish
import numpy as np
from src import tracking_budget_replay_fast as fast
from src import tracking_budget as gp
from src import tracking_six_speed as local
from src.tracking_online import features
from src.tracking_online_lcb import acquisition_values


class FastReplayTests(unittest.TestCase):
    def test_scheduled_rows_match_full_gp_with_200_observations(self):
        rng = np.random.default_rng(20439)
        domain = SimpleNamespace(X=rng.normal(size=(600, 5)),
            actions=[(str(i // 200), str(i)) for i in range(600)])
        settings = dict(length_scales=[.3, .3, .3, 1., .5], amplitude=1., constant_variance=.25,
                        noise_std_log_J=.05, feasibility_prior_strength=2., feasibility_prior_clip=[.05, .95])
        history = [dict(action=int(a), eligible=i % 5 != 0, J=float(np.exp(rng.normal(scale=.2))))
                   for i, a in enumerate(rng.choice(600, 200, replace=False))]
        prior = rng.normal(scale=.1, size=600)
        params = np.log([*settings['length_scales'], 1.])
        expected = gp.Posterior(domain, history, prior, settings, params, optimize=False)
        mean, variance = expected.predict()
        probability = gp.feasibility_probability(history, domain, np.full(600, .5), settings)
        acquisition = dict(confidence_multiplier=.5, feasibility_penalty=1., probability_floor=1e-6)
        values = acquisition_values(mean, variance, probability, acquisition)
        rows = np.arange(200, 400)
        tried = {o['action'] for o in history}
        allowed = [int(a) for a in rows if a not in tried]
        action = allowed[int(np.argmin(values[allowed]))]
        recorded = dict(action=action, predicted_log_J=float(mean[action]), predicted_variance=float(variance[action]),
                        eligibility_probability=float(probability[action]), acquisition_score=float(values[action]))

        def probe(history, domain, context, prior, cfg, parameters, last_fit, rng, recorded):
            m, v = gp.Posterior(domain, history, prior, settings, params, optimize=False).predict()
            p = local.feasibility_probability(history, domain, np.full(600, .5), settings)
            np.testing.assert_allclose(m[rows], mean[rows], rtol=2e-10, atol=2e-10)
            np.testing.assert_allclose(v[rows], variance[rows], rtol=2e-10, atol=2e-10)
            np.testing.assert_allclose(p[rows], probability[rows], rtol=2e-10, atol=2e-10)
            m2, v2 = gp.Posterior(domain, history, prior, settings, params, optimize=False).predict()
            np.testing.assert_array_equal(m2[rows], m[rows])
            np.testing.assert_array_equal(v2[rows], v[rows])
            local.feasibility_probability(history, domain, np.full(600, .5), settings)
            scores = acquisition_values(m, v, p, acquisition)
            return action, params.tolist(), 160, dict(predicted_log_J=float(m[action]),
                predicted_variance=float(v[action]), eligibility_probability=float(p[action]),
                acquisition_score=float(scores[action]))

        with patch.object(local, '_gp_proposal', probe), fast.scheduled_predictions() as stats:
            result = local._gp_proposal(history, domain, '1', prior, {}, params, 160, rng, recorded)
        self.assertEqual(result[0], action)
        self.assertEqual(stats['full_grid_fallbacks'], 0)
        self.assertGreaterEqual(stats['posterior_cache_hits'], 1)
        self.assertGreaterEqual(stats['feasibility_cache_hits'], 1)

    def test_archived_round_101_choices_and_diagnostics_are_unchanged(self):
        runner = finish.runner
        state = runner.setup(smoke=True)
        job = state['jobs'][0]
        prefix = runner.source_prefix(state, job)
        recorded = runner.base.read(state['sources']['de']['out'] / 'runs/k1/10100.json')
        # The 200-test archive supplies the exact matched A/B0.5 and D/E traces.
        current = ROOT / 'results/tracking_budget_200_v1/runs/10100.json'
        if not current.exists():
            self.skipTest('The saved 200-test result is needed for this replay check.')
        recorded = runner.base.read(current)
        phi = features(state['domain'], state['cfg']['model'])
        with fast.scheduled_predictions() as stats:
            plans = runner.policy.plan_round(prefix, state['domain'], state['cfg'], state['clients'],
                                              job['seed'], phi, recorded=recorded['state'])
        for plan in plans:
            event = recorded['state']['methods'][plan['method']]['events'][100 * 9 + plan['client']]
            runner.policy.frozen.old.assert_equivalent(plan, {k: event[k] for k in plan})
        self.assertEqual(len(plans), 36)
        self.assertGreater(stats['posterior_predictions'], 0)
        self.assertGreater(stats['feasibility_cache_hits'], 0)

    def test_replay_cache_requires_unchanged_run_and_helper_hashes(self):
        runner = finish.runner
        job = dict(seed=10100)
        with tempfile.TemporaryDirectory() as directory:
            state = dict(out=Path(directory), signature='test', clients=[{} for _ in range(9)])
            path = runner.run_path(state, job)
            runner.base.save(path, dict(round=200))
            runner.base.init_worker(state)
            with patch.object(finish, 'ORIGINAL_REPLAYER') as replay:
                finish.replay_with_progress(job)
                replay.assert_called_once_with(job)
            with patch.object(finish, 'ORIGINAL_REPLAYER', side_effect=AssertionError('A verified replay was repeated')):
                finish.replay_with_progress(job)
            runner.base.save(path, dict(round=200, changed=True))
            with patch.object(finish, 'ORIGINAL_REPLAYER') as replay:
                finish.replay_with_progress(job)
                replay.assert_called_once_with(job)

    def test_unfinished_tuning_is_rejected_before_analysis(self):
        runner = finish.runner
        with tempfile.TemporaryDirectory() as directory:
            state = dict(out=Path(directory), signature='test', jobs=[dict(seed=10100)])
            runner.base.save(state['out'] / 'run_manifest.json', dict(signature='test'))
            runner.base.save(runner.run_path(state, state['jobs'][0]), dict(signature='test', state=dict(round=199)))
            with patch.object(runner, 'analyze', side_effect=AssertionError('Incomplete study must not be analysed')):
                with self.assertRaisesRegex(RuntimeError, '200 saved tests'):
                    finish.finish(state, 1)


if __name__ == '__main__':
    unittest.main()

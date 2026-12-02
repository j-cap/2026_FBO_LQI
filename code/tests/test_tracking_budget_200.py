"""Continuation fidelity, causal state import, resume and held-out reuse."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import tracking_budget_200 as runner
import numpy as np
from src import tracking_budget_200 as policy
from src.tracking_dense_gain import A, B, D, E, METHODS, ExactCostSnapshot
from src.tracking_budget import matern
from src.tracking_kernel_features import query_posterior
from src.tracking_budget_200_report import add_components, evaluate, verify_archived_scores


class Budget200Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.study = runner.setup(smoke=True)
        cls.job = cls.study['jobs'][0]
        cls.prefix = runner.source_prefix(cls.study, cls.job)
        cls.bank = runner.frozen_bank(cls.study)

    def test_schedule_and_beta_stay_fixed_when_horizon_is_extended(self):
        state = self.study
        old = state['sources']['de']['manifest']['configuration']['programmes']
        p200 = policy.extend_programmes(old, state['cfg']['context_metadata'], 200)
        p300 = policy.extend_programmes(old, state['cfg']['context_metadata'], 300)
        for seed, clients in old.items():
            for client, contexts in clients.items():
                self.assertEqual(p200[seed][client][:100], contexts)
                self.assertEqual(p300[seed][client][:200], p200[seed][client])
        wrong = deepcopy(old)
        wrong[str(self.job['seed'])][state['clients'][0]['id']][99] = 'not_a_context'
        with self.assertRaisesRegex(RuntimeError, 'archived context'):
            policy.extend_programmes(wrong, state['cfg']['context_metadata'])
        wrong = deepcopy(state['cfg'])
        wrong['bonus_by_method'][A] = 2.
        with self.assertRaisesRegex(ValueError, 'beta=0.5'):
            policy.check_configuration(wrong)
        wrong = deepcopy(state['cfg'])
        wrong['acquisition']['confidence_multiplier'] = 2.
        with self.assertRaisesRegex(ValueError, 'route beta=0.5'):
            policy.check_configuration(wrong)

    def test_exact_arm_sources_and_evaluator_separation(self):
        state, job = self.study, self.job
        for role, methods in (('ab', (A, B)), ('de', (D, E))):
            source = runner.base.read(state['prefix_paths'][str(job['seed'])][role])
            for method in methods:
                self.assertEqual(self.prefix['methods'][method], source['state']['methods'][method])
        selected = {runner.base.cache_key(e) for data in self.prefix['methods'].values() for e in data['events']}
        self.assertEqual(set(self.prefix['oracle_cache']), selected)
        self.assertFalse(set(runner.payload(state)) & {'sources', 'prefix_paths', 'bank_files',
            'validation_reuse', 'specification', 'empirical_references'})
        self.assertEqual(state['specification']['checkpoints'], [24, 50, 100, 102])
        full = runner.setup()
        self.assertEqual(len(full['jobs']) * len(full['clients']) * 100 * len(METHODS), 36000)
        self.assertEqual(full['specification']['checkpoints'], [24, 50, 100, 125, 150, 200])
        with self.assertRaisesRegex(RuntimeError, 'Smoke'):
            runner.collect(state, 1)

    @staticmethod
    def fake_observe(plans, cache):
        observations = []
        for plan in plans:
            if plan['local_evaluation'] <= 100:
                raise AssertionError('The continuation repeated a saved paid test.')
            raw = dict(candidate=plan['candidate'], J=1 + (plan['action'] % 17) / 20,
                complete=True, feasible=True, integration_resolved=True, substeps=4)
            cache[runner.base.cache_key(plan)] = dict(client=plan['client'], local_evaluation=plan['local_evaluation'],
                context=plan['context'], noise_seed=plan['noise_seed'], result=raw)
            observations.append(dict(eligible=True, **{k: raw[k] for k in ('J', 'complete', 'feasible', 'integration_resolved', 'substeps')}))
        return observations

    def test_pause_resume_replays_without_spending_prefix_or_changing_packets(self):
        state, job = dict(self.study), self.job
        args = state['domain'], state['cfg'], state['clients'], job['seed']
        first = policy.run_fleet(*args, self.fake_observe, state=self.prefix, stop_round=101)
        complete = policy.run_fleet(*args, self.fake_observe, state=json.loads(json.dumps(first)))
        direct = policy.run_fleet(*args, self.fake_observe, state=self.prefix)
        self.assertEqual(complete['methods'], direct['methods'])
        expected = runner.body_hash(policy.prefix_view(self.prefix, state['clients']))
        self.assertEqual(runner.body_hash(policy.prefix_view(complete, state['clients'])), expected)
        record = dict(**job, signature=state['signature'], clients=state['clients'], state=complete,
                      prefix_view_sha256=expected)
        runner.validate_job(state, job, record, complete=True)
        with patch.object(runner.base, 'resolved_rollout', runner.prohibited), patch('src.tracking_budget.minimize', runner.prohibited), patch('src.tracking_six_speed.minimize', runner.prohibited):
            policy.replay(complete, *args, initial=self.prefix)
        changed = deepcopy(record)
        changed['state']['methods'][D]['events'][0]['J'] = 999.
        with self.assertRaisesRegex(RuntimeError, 'immutable 100-test prefix'):
            runner.validate_job(state, job, changed)
        self.assertEqual(complete['methods'][D]['snapshots']['918']['queries_per_client'], [102] * 9)
        self.assertEqual(complete['methods'][D]['network']['last_contact_round'], 102)

    def test_saved_scores_and_physical_cost_components_are_reproduced(self):
        state = dict(self.study, specification=dict(self.study['specification'], checkpoints=[24, 50, 100]))
        validation = runner.previous.aggregate_bank(self.bank, state['specification']['validation_seeds'])
        chosen = runner.reference_choices(state)
        refs = {c: dict(candidate=k, **validation[c][k]) if k is not None else dict(candidate=None, eligible=False, J=None) for c, k in chosen.items()}
        results = [dict(seed=self.job['seed'], state=self.prefix)]
        parity = verify_archived_scores(state, results, validation, refs)
        self.assertTrue(parity['archived_scores_reproduced'])
        cells, trials, _ = evaluate(state, results, validation, refs)
        cells, trials = add_components(cells, trials, self.bank, 4)
        valid = trials[trials.complete_eligible]
        np.testing.assert_allclose(valid.J, valid.rmse_y / .25 + valid.rms_rate_deg_s / 10, rtol=1e-11, atol=1e-12)
        self.assertEqual(set(cells[cells.scope == 'full_18_contexts'].context), set(state['domain'].contexts))

    def test_evaluator_reuses_rows_and_resumes_a_saved_batch(self):
        state = dict(self.study)
        context, repeat, first = next(iter(self.bank))
        missing = next(c for c in state['domain'].candidates if (context, repeat, c) not in self.bank)
        task = dict(role='validation', context=context, repeat=repeat,
            noise_seed=state['specification']['validation_seeds'][repeat], chunk=0, candidates=[first, missing])
        def simulate(plant, reference, candidates, physics, noise):
            self.assertEqual([c['id'] for c in candidates], [missing])
            self.assertEqual(noise, task['noise_seed'])
            return [dict(self.bank[context, repeat, first], candidate=missing)], None
        with tempfile.TemporaryDirectory() as directory:
            state['out'] = Path(directory)
            runner.base.init_worker(runner.payload(state) | dict(validation_reuse=self.bank))
            with patch.object(runner.base, 'resolved_rollout', side_effect=simulate) as called:
                runner.evaluation_worker(task)
                self.assertEqual(called.call_count, 1)
            saved = runner.base.read(runner.evaluation_path(state, task))
            self.assertEqual((saved['new_rollouts'], saved['reused_rollouts']), (1, 1))
            self.assertEqual(saved['rows'][0], self.bank[context, repeat, first])
            with patch.object(runner.base, 'resolved_rollout', runner.prohibited):
                runner.evaluation_worker(task)

    def test_exact_gp_with_200_observations_per_client_matches_observation_space(self):
        state = self.study
        rng = np.random.default_rng(20433)
        histories = [[dict(action=int(a), eligible=True,
            J=float(np.exp(.2 * state['domain'].X[a, 0] + .03 * i)))
            for a in rng.choice(250, 200, replace=False)] for i in range(3)]
        model = ExactCostSnapshot(histories, state['domain'], state['cfg']['gp'], state['cfg']['hierarchical'], True)
        queries = [251, 333, 887]
        inputs = sorted({o['action'] for h in histories for o in h} | set(queries))
        positions = {a: i for i, a in enumerate(inputs)}
        gp = state['cfg']['gp']
        kernel = matern(state['domain'].X[inputs], state['domain'].X[inputs], gp['length_scales'],
            gp['amplitude'], gp['constant_variance'])
        local = [[dict(o, action=positions[o['action']]) for o in h] for h in histories]
        direct = query_posterior(local, kernel, state['cfg']['hierarchical'], gp, [0] * len(queries),
                                 [positions[a] for a in queries])
        mean, variance = model.predict(0, queries)
        np.testing.assert_allclose(mean, direct['mean'], rtol=2e-8, atol=2e-8)
        np.testing.assert_allclose(variance, direct['variance'], rtol=2e-8, atol=2e-8)


if __name__ == '__main__':
    unittest.main()

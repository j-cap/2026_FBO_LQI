"""Bonus routing, fresh/resumable histories, evaluator isolation and paired scoring."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import tracking_ab_small_bonus as runner
from src import tracking_ab_small_bonus as policy
from src.tracking_budget import Domain
from src.tracking_dense_gain import A, B
from src.tracking_online import features
from src.tracking_ab_small_bonus_report import comparisons, verify_archived_scores


class SmallBonusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.real = runner.setup(smoke=True)

    def synthetic(self, clients=2, cap=12, gains=16):
        real = self.real
        cfg = deepcopy(real['cfg'])
        vehicles = deepcopy(real['clients'][:clients])
        contexts = ['c0', 'c1', 'c2']
        actions = [(c, f'g{g}') for c in contexts for g in range(gains)]
        coordinates = np.random.default_rng(124).uniform(.05, .95, (len(actions), 5))
        domain = Domain(coordinates, actions, contexts, [f'g{g}' for g in range(gains)], [.1, .3, .6], {'common': 'compact'}, 0)
        cfg.update(queries_per_client=cap, fleet_budgets=[clients * 6, clients * 12],
            context_metadata=[dict(id=c, speed=20 + 4 * j, frequency=f) for j, (c, f) in enumerate(zip(contexts, [.1, .3, .6]))],
            programmes={'10100': {v['id']: [contexts[(r + i) % 3] for r in range(100)] for i, v in enumerate(vehicles)}})
        return domain, cfg, vehicles

    @staticmethod
    def observe(plans, cache):
        observations = []
        for p in plans:
            eligible = p['candidate'] != 'g15'
            cost = float(np.exp(.1 + .03 * (p['action'] % 11) + .001 * p['local_evaluation']))
            row = dict(candidate=p['candidate'], complete=True, feasible=eligible,
                       integration_resolved=True, substeps=4, J=cost)
            cache[runner.base.cache_key(p)] = dict(client=p['client'], local_evaluation=p['local_evaluation'],
                context=p['context'], noise_seed=p['noise_seed'], result=row)
            observations.append(dict(eligible=eligible, J=cost if eligible else None,
                complete=True, feasible=eligible, integration_resolved=True, substeps=4))
        return observations

    def test_cohort_budget_empty_histories_and_worker_allowlist(self):
        s = self.real
        main = runner.setup()
        self.assertEqual(len(main['jobs']) * len(main['clients']) * 100 * len(policy.METHODS), 18000)
        self.assertEqual(main['specification']['checkpoints'], [24, 50, 100])
        self.assertEqual(main['cfg']['programmes'], main['source_manifest']['configuration']['programmes'])
        self.assertEqual(main['specification']['reused_paid_prefix_queries'], 0)
        self.assertFalse(set(runner.payload(s)) & {'source_out', 'source_manifest', 'validation_reuse', 'specification', 'prefix_paths'})
        fresh = policy.fresh_state(s['cfg'], s['clients'])
        self.assertEqual(set(fresh['methods']), {A, B})
        self.assertEqual(fresh['round'], 0)
        self.assertEqual(fresh['oracle_cache'], {})
        for data in fresh['methods'].values():
            self.assertFalse(any(data['histories']))
            self.assertEqual(data['network']['catalogue'], [])
            self.assertEqual(data['network']['summaries'], {})
        with self.assertRaisesRegex(RuntimeError, 'Smoke'):
            runner.collect(s)

    def test_bonus_changes_actual_bo_choice_even_if_base_acquisition_still_says_two(self):
        domain, cfg, clients = self.synthetic(clients=1, cap=2, gains=3)
        context = domain.contexts[0]
        cfg['programmes']['10100'][clients[0]['id']] = [context] * 100
        cfg['acquisition']['confidence_multiplier'] = 2.
        state = policy.fresh_state(cfg, clients)
        plans = policy.plan_round(state, domain, cfg, clients, 10100, features(domain, cfg['model']))
        policy.frozen.commit_round(state, plans, self.observe(plans, state['oracle_cache']), domain, cfg, clients, 1)
        recorded = deepcopy(state)
        for method in policy.METHODS:
            recorded['methods'][method]['events'].append(dict(gp_fit_parameters=cfg['initial_gp_parameters'], gp_fit_count=0))
        mean, variance = np.full(len(domain.actions), 100.), np.full(len(domain.actions), .01)
        mean[1], mean[2], variance[2] = 0., 1., 1.
        with patch.object(policy.local, 'Posterior') as model, patch.object(policy.local, 'feasibility_probability', return_value=np.ones(len(domain.actions))):
            model.return_value.predict.return_value = mean, variance
            smaller = policy.plan_round(deepcopy(state), domain, cfg, clients, 10100,
                                        features(domain, cfg['model']), recorded)
            larger_cfg = deepcopy(cfg)
            larger_cfg['bonus_by_method'] = {m: 2. for m in policy.METHODS}
            larger = policy.plan_round(deepcopy(state), domain, larger_cfg, clients, 10100,
                                       features(domain, cfg['model']), recorded)
        self.assertEqual([p['action'] for p in smaller], [1, 1])
        self.assertEqual([p['action'] for p in larger], [2, 2])
        for p in smaller:
            self.assertAlmostEqual(p['acquisition_score'], -.05)

    def test_atomic_resume_replay_and_every_bo_score_uses_half(self):
        domain, cfg, clients = self.synthetic()
        first = policy.run_fleet(domain, cfg, clients, 10100, self.observe, stop_round=6)
        resumed = policy.run_fleet(domain, cfg, clients, 10100, self.observe,
                                  state=json.loads(json.dumps(first)))
        full = policy.run_fleet(domain, cfg, clients, 10100, self.observe)
        policy.local.assert_equivalent(resumed, full)
        with patch('src.tracking_budget.minimize', runner.prohibited), patch('src.tracking_six_speed.minimize', runner.prohibited):
            policy.validate_state(resumed, domain, cfg, clients, 10100, complete=True, replay=True)
        seen = 0
        for data in full['methods'].values():
            self.assertEqual(data['snapshots']['24']['queries_per_client'], [12, 12])
            self.assertEqual(data['network']['summaries'], {})
            for event in data['events']:
                if event['mode'] != 'feasibility_penalized_LCB':
                    continue
                seen += 1
                expected = event['predicted_log_J'] - .5 * np.sqrt(event['predicted_variance'])
                expected -= cfg['acquisition']['feasibility_penalty'] * np.log(max(
                    event['eligibility_probability'], cfg['acquisition']['probability_floor']))
                self.assertAlmostEqual(event['acquisition_score'], expected)
        self.assertGreater(seen, 0)
        changed = deepcopy(resumed)
        changed['methods'][A]['events'][0]['remote_information_round'] = 1
        with self.assertRaisesRegex(RuntimeError, 'Causal'):
            policy.validate_state(changed, domain, cfg, clients, 10100)

    def test_evaluator_reuses_exact_rows_simulates_only_missing_and_rejects_partial_repeats(self):
        s = dict(self.real)
        bank = runner.frozen_bank(s)
        context, repeat, old = next(iter(bank))
        new = next(c for c in s['domain'].candidates if (context, repeat, c) not in bank)
        row = bank[context, repeat, old]
        task = dict(role='validation', context=context, repeat=repeat,
            noise_seed=s['specification']['validation_seeds'][repeat], chunk=0, candidates=[old, new])
        def simulate(plant, ref, candidates, physics, noise):
            self.assertEqual([c['id'] for c in candidates], [new])
            self.assertEqual(noise, task['noise_seed'])
            return [dict(row, candidate=new)], None
        with tempfile.TemporaryDirectory() as directory:
            s['out'] = Path(directory)
            runner.base.init_worker(runner.payload(s) | dict(validation_reuse=bank))
            with patch.object(runner.base, 'resolved_rollout', side_effect=simulate) as mock:
                runner.evaluation_worker(task)
                self.assertEqual(mock.call_count, 1)
            saved = runner.base.read(runner.evaluation_path(s, task))
            self.assertEqual((saved['new_rollouts'], saved['reused_rollouts']), (1, 1))
            self.assertEqual(saved['rows'][0], row)
            with patch.object(runner.base, 'resolved_rollout', runner.prohibited):
                runner.evaluation_worker(task)
        with self.assertRaisesRegex(RuntimeError, 'repeat'):
            runner.aggregate_bank({(context, repeat, old): row}, s['specification']['validation_seeds'])

    def test_archived_control_scores_reproduce_without_new_evaluation(self):
        s = self.real
        control = runner.source_run(s, s['jobs'][0])
        bank = runner.frozen_bank(s)
        validation = runner.aggregate_bank(bank, s['specification']['validation_seeds'])
        chosen = runner.reference_choices(s)
        refs = {c: dict(candidate=k, **validation[c][k]) for c, k in chosen.items()}
        self.assertTrue(verify_archived_scores(s, [control], validation, refs)['archived_scores_reproduced'])

    def test_paired_costs_keep_common_eligible_denominator(self):
        from src.tracking_ab_small_bonus_report import ARMS
        rows = []
        for arm in ARMS:
            for seed in (1, 2):
                for client in ('x', 'y'):
                    valid = not (arm == 'A0.5' and client == 'y')
                    rows.append(dict(scope='fixed_24_contexts', arm=arm, queries=24, seed=seed, client=client,
                        contexts=14, context_success=.5 if arm == 'A0.5' else .25, eligible_coverage=1. if valid else .5,
                        complete_eligible=valid, failed_requests=2 if arm == 'A0.5' else 1,
                        J=(1. if arm == 'A0.5' else 2.) if valid else None))
        pairs, effects = comparisons(pd.DataFrame(rows))
        row = pairs[(pairs.arm == 'A0.5') & (pairs.baseline == 'A2')].iloc[0]
        self.assertEqual(row.common_complete_eligible_policies, 2)
        self.assertEqual(row.success_delta_pp, 25.)
        self.assertEqual(row.paired_mean_J_change_percent, -50.)
        self.assertEqual(row.failed_paid_requests_delta, 4)
        self.assertFalse(effects.duplicated(['queries', 'arm', 'baseline', 'seed']).any())


if __name__ == '__main__':
    unittest.main()

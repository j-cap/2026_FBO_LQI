"""Exact scheduled-context predictions for read-only logged-fit replay.

No observation, fitted parameter, candidate in the current context, posterior
factorization, tie rule, or uncertainty term is changed. Predictions at other
contexts are unused by the frozen acquisition. Those rows need not be solved.
"""
from contextlib import contextmanager, ExitStack
from copy import deepcopy
from unittest.mock import patch

import numpy as np
from scipy.linalg import cho_solve

from . import tracking_budget as gp
from . import tracking_budget_200 as policy
from . import tracking_six_speed as local


@contextmanager
def scheduled_predictions():
    original_predict = gp.Posterior.predict
    original_probability = gp.feasibility_probability
    original_proposal = local._gp_proposal
    original_plan = policy.plan_round
    rows_by_context, rows_by_history = {}, {}
    prediction_cache, probability_cache = {}, {}
    active = dict(rows=None, disabled=False)
    stats = dict(posterior_predictions=0, posterior_cache_hits=0,
                 feasibility_predictions=0, feasibility_cache_hits=0, full_grid_fallbacks=0)

    def context_rows(domain, context):
        key = id(domain), context
        if key not in rows_by_context:
            rows_by_context[key] = np.asarray([a for a, (c, _) in enumerate(domain.actions) if c == context], int)
        return rows_by_context[key]

    def predict(posterior):
        rows = active['rows']
        if rows is None or active['disabled']:
            return original_predict(posterior)
        key = (id(posterior.domain), id(posterior.prior_mean), posterior.params.tobytes(),
               posterior.indices.tobytes(), posterior.residual.tobytes())
        if key in prediction_cache:
            stats['posterior_cache_hits'] += 1
            return prediction_cache[key]
        mean = posterior.prior_mean.copy()
        variance = np.full(len(mean), np.exp(posterior.params[-1]) ** 2 + posterior.cfg['constant_variance'])
        if posterior.factor is not None:
            cross = posterior._kernel(posterior.domain.X[rows],
                                      posterior.domain.X[posterior.indices], posterior.params)
            mean[rows] += cross @ posterior.alpha
            variance[rows] -= np.einsum('ij,ji->i', cross,
                cho_solve(posterior.factor, cross.T, check_finite=False))
        result = mean, np.maximum(variance, 1e-12)
        prediction_cache[key] = result
        stats['posterior_predictions'] += 1
        return result

    def probability(observed, domain, prior, cfg):
        rows = rows_by_history.get(id(observed))
        if rows is None or active['disabled']:
            return original_probability(observed, domain, prior, cfg)
        p0 = np.clip(prior, *cfg['feasibility_prior_clip'])
        key = (id(observed), len(observed), rows.tobytes(), p0[rows].tobytes(),
               tuple(cfg['length_scales']), cfg['feasibility_prior_strength'])
        if key in probability_cache:
            stats['feasibility_cache_hits'] += 1
            return probability_cache[key]
        if observed:
            weights = gp.matern(domain.X[rows], domain.X[[o['action'] for o in observed]],
                                cfg['length_scales'], 1., 0.)
            labels = np.asarray([o['eligible'] for o in observed], float)
            strength = cfg['feasibility_prior_strength']
            p0[rows] = (strength * p0[rows] + weights @ labels) / (strength + weights.sum(axis=1))
        probability_cache[key] = p0
        stats['feasibility_predictions'] += 1
        return p0

    def proposal(history, domain, context, prior, cfg, parameters, last_fit, rng, recorded=None):
        if recorded is None:
            raise RuntimeError('Scheduled prediction reuse is restricted to logged-fit replay.')
        saved_rows = active['rows']
        active['rows'] = rows_by_history[id(history)] = context_rows(domain, context)
        prediction_cache.clear()
        random_state = deepcopy(rng.bit_generator.state)
        try:
            result = original_proposal(history, domain, context, prior, cfg, parameters, last_fit, rng, recorded)
            diagnostics = result[3]
            same = result[0] == recorded['action'] and all(np.isclose(diagnostics[k], recorded[k],
                rtol=1e-9, atol=1e-10) for k in ('predicted_log_J', 'predicted_variance',
                    'eligibility_probability', 'acquisition_score'))
            if not same:
                # Preserve the frozen implementation even for numerical ties:
                # retry the full-grid calculation using the original RNG state.
                stats['full_grid_fallbacks'] += 1
                rng.bit_generator.state = random_state
                active['disabled'] = True
                try:
                    result = original_proposal(history, domain, context, prior, cfg,
                                               parameters, last_fit, rng, recorded)
                finally:
                    active['disabled'] = False
            return result
        finally:
            active['rows'] = saved_rows
            prediction_cache.clear()

    def plan(state, domain, cfg, clients, seed, *args, **kwargs):
        rows_by_history.clear()
        probability_cache.clear()
        for data in state['methods'].values():
            for i, client in enumerate(clients):
                context = cfg['programmes'][str(seed)][client['id']][state['round']]
                rows_by_history[id(data['histories'][i])] = context_rows(domain, context)
        return original_plan(state, domain, cfg, clients, seed, *args, **kwargs)

    with ExitStack() as stack:
        stack.enter_context(patch.object(gp.Posterior, 'predict', predict))
        stack.enter_context(patch.object(local, 'feasibility_probability', probability))
        stack.enter_context(patch.object(policy, 'feasibility_probability', probability))
        stack.enter_context(patch.object(local, '_gp_proposal', proposal))
        stack.enter_context(patch.object(policy, 'plan_round', plan))
        yield stats

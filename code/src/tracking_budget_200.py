"""Matched beta=0.5 continuation of the saved 100-test controller tuners.

Keep the frozen policies intact. A/B planning delegates to the common-bonus
implementation; D/E retain the exact cost posterior and causal lossless caches.
"""
from copy import deepcopy
import time

import numpy as np

from . import tracking_ab_small_bonus as ab
from . import tracking_budget_extension as frozen
from . import tracking_peer_cost as peer
from .tracking_budget import feasibility_probability
from .tracking_dense_gain import A, B, D, E, METHODS, ExactCostSnapshot
from .tracking_online import features, seed_for
from .tracking_online_lcb import acquisition_values

BONUSES = {method: .5 for method in METHODS}


def check_configuration(cfg):
    if cfg['methods'] != METHODS or cfg['bonus_by_method'] != BONUSES:
        raise ValueError('The continuation requires all four methods at beta=0.5.')
    if cfg['acquisition']['confidence_multiplier'] != .5:
        raise ValueError('The acquisition configuration must also route beta=0.5.')
    if any(len(p) < cfg['queries_per_client'] for fleet in cfg['programmes'].values() for p in fleet.values()):
        raise ValueError('The programme is shorter than the requested horizon.')


def extend_programmes(programmes, metadata, maximum=200):
    """Regenerate the original horizon-independent suffix, verifying all 100 draws."""
    if maximum < 100:
        raise ValueError('A continuation cannot shorten the frozen 100-test prefix.')
    if any(len(p) != 100 for fleet in programmes.values() for p in fleet.values()):
        raise ValueError('Exactly 100 archived context assignments are required.')
    first24 = {s: {c: p[:24] for c, p in fleet.items()} for s, fleet in programmes.items()}
    extended = frozen.make_programmes(first24, metadata, maximum=maximum)
    if any(extended[s][c][:100] != p for s, fleet in programmes.items() for c, p in fleet.items()):
        raise RuntimeError('Extending the horizon changed the archived context schedule.')
    return extended


def prefix_view(state, clients):
    return frozen.prefix_view(state, clients, prefix_queries=100)


def plan_round(state, domain, cfg, clients, seed, phi, recorded=None, timing_hook=None):
    started = time.perf_counter()
    plans = ab.plan_round(state, domain, cfg, clients, seed, phi, recorded)
    if timing_hook:
        timing_hook(dict(phase='proposal_AB', round=state['round'] + 1,
                         seconds=time.perf_counter() - started))
    previous_round = state['round']
    metadata = {r['id']: r for r in cfg['context_metadata']}
    acquisition = dict(cfg['acquisition'], confidence_multiplier=.5)
    shared_model = None
    for method in (D, E):
        data = state['methods'][method]
        for i, vehicle in enumerate(clients):
            started = time.perf_counter()
            history = data['histories'][i]
            if len(history) != previous_round or data['network']['last_contact_round'] != previous_round:
                raise RuntimeError('A decision requires a complete, published previous round.')
            context = frozen.program(domain, cfg, seed, vehicle['id'])[previous_round]
            rng = np.random.default_rng(seed_for('acquisition', seed, vehicle['id'], previous_round))
            donor = dict.fromkeys(peer.PEER_FIELDS)
            diagnostics = dict.fromkeys(('gp_fit_parameters', 'gp_fit_count', 'predicted_log_J',
                'predicted_variance', 'eligibility_probability', 'acquisition_score'))
            if previous_round == 0:
                action, mode = domain.action(context, domain.candidates[0]), 'factory_initialization'
            else:
                action, donor = frozen.cached_peer(data, domain, i, context)
                mode = 'peer_gain_verification'
                if action is None:
                    mode = 'feasibility_penalized_LCB'
                    if method == D:
                        if shared_model is None:
                            view = frozen.visible_histories(data, i, len(clients))
                            shared_model = ExactCostSnapshot(view, domain, cfg['gp'], cfg['hierarchical'], True)
                        model = shared_model
                    else:
                        view = [history if j == i else [] for j in range(len(clients))]
                        model = ExactCostSnapshot(view, domain, cfg['gp'], cfg['hierarchical'], False)
                    tried = {o['action'] for o in history}
                    allowed = [a for a, (c, _) in enumerate(domain.actions) if c == context and a not in tried]
                    mean, variance = model.predict(i, allowed)
                    probability = feasibility_probability(history, domain,
                        np.full(len(domain.actions), .5), cfg['gp'])[allowed]
                    scores = acquisition_values(mean, variance, probability, acquisition)
                    action = frozen.old._minimum(scores, allowed, rng)
                    index = allowed.index(action)
                    diagnostics.update(predicted_log_J=float(mean[index]), predicted_variance=float(variance[index]),
                        eligibility_probability=float(probability[index]), acquisition_score=float(scores[index]))
            plans.append(dict(method=method, client=i, local_evaluation=previous_round + 1,
                round=previous_round + 1, information_round=previous_round,
                remote_information_round=previous_round, remote_age_rounds=0,
                action=action, context=context, candidate=domain.actions[action][1], mode=mode,
                noise_seed=seed_for('six_speed_episode', seed, vehicle['id'], previous_round),
                speed=metadata[context]['speed'], frequency=metadata[context]['frequency'],
                context_visit=1 + sum(domain.actions[o['action']][0] == context for o in history),
                speed_visit=1 + sum(metadata[domain.actions[o['action']][0]]['speed'] == metadata[context]['speed'] for o in history),
                **donor, **diagnostics))
            if timing_hook:
                timing_hook(dict(phase='proposal', method=method, round=previous_round + 1, client=i,
                                 seconds=time.perf_counter() - started))
    return plans


def run_fleet(domain, cfg, clients, seed, observe, checkpoint=None, state=None,
              stop_round=None, recorded=None, timing_hook=None):
    check_configuration(cfg)
    state = deepcopy(state) if state is not None else frozen.fresh_state(cfg, clients)
    limit = cfg['queries_per_client'] if stop_round is None else stop_round
    if not 0 <= state['round'] <= limit <= cfg['queries_per_client']:
        raise ValueError('Invalid stopping round.')
    phi = features(domain, cfg['model'])
    while state['round'] < limit:
        plans = plan_round(state, domain, cfg, clients, seed, phi, recorded, timing_hook)
        observations = observe(plans, state['oracle_cache'])
        if len(observations) != len(plans):
            raise RuntimeError('The paid observation count differs from the submitted requests.')
        frozen.commit_round(state, plans, observations, domain, cfg, clients, 1, timing_hook)
        if checkpoint:
            checkpoint(state)
    return state


def validate_state(state, domain, cfg, clients, seed, complete=False):
    check_configuration(cfg)
    frozen.validate_state(state, domain, cfg, clients, seed, 1, complete=complete)
    for data in state['methods'].values():
        for event in data['events']:
            if event['eligible'] != bool(event['complete'] and event['feasible'] and event['integration_resolved']):
                raise RuntimeError('Invalid paid eligibility.')
            if (event['J'] is None) == event['eligible'] or (event['eligible'] and
                    (not np.isfinite(event['J']) or event['J'] <= 0)):
                raise RuntimeError('Invalid paid cost.')
            if event['mode'] == 'feasibility_penalized_LCB':
                score = acquisition_values(np.array([event['predicted_log_J']]),
                    np.array([event['predicted_variance']]), np.array([event['eligibility_probability']]), cfg['acquisition'])[0]
                if not np.isclose(score, event['acquisition_score'], rtol=1e-11, atol=1e-12):
                    raise RuntimeError('A logged acquisition does not use beta=0.5.')


def replay(state, domain, cfg, clients, seed, initial=None):
    """Recompute decisions and packets using logged fits and paid observations."""
    def observe(plans, cache):
        rows = []
        for plan in plans:
            event = state['methods'][plan['method']]['events'][(plan['round'] - 1) * len(clients) + plan['client']]
            frozen.old.assert_equivalent(plan, {k: event[k] for k in plan})
            rows.append({k: event[k] for k in peer.OBSERVATION_FIELDS if k != 'action'})
        return rows
    rebuilt = run_fleet(domain, cfg, clients, seed, observe, state=initial,
                        stop_round=state['round'], recorded=state)
    frozen.old.assert_equivalent(rebuilt['methods'], state['methods'])

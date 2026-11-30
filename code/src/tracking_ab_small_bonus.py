"""Fresh A/B histories with a configurable, explicitly routed BO cost bonus.

The acquisition, local models, paid peer rule and lossless catalogue exchange
delegate to the frozen implementation. Beta=2 is reserved for the archived
compatibility replay; the new experiment fixes both arms to beta=0.5.
"""
from copy import deepcopy

import numpy as np

from . import tracking_budget_extension as frozen
from . import tracking_peer_cost as peer
from . import tracking_six_speed as local
from .tracking_budget import incumbents
from .tracking_dense_gain import A, B
from .tracking_online import LocalCostModel, features, seed_for
from .tracking_delta_cache import empty_cache

METHODS = [A, B]


def check_configuration(cfg):
    if cfg['methods'] != METHODS or set(cfg['bonus_by_method']) != set(METHODS):
        raise ValueError('This experiment runs only the two independent A/B arms.')
    bonuses = list(cfg['bonus_by_method'].values())
    if bonuses[0] != bonuses[1] or bonuses[0] not in (.5, 2.):
        raise ValueError('Use matched beta=0.5, or beta=2 for compatibility replay.')
    if any(len(p) < cfg['queries_per_client'] for p in cfg['programmes'].values()
           for p in p.values()):
        raise ValueError('The frozen programme is shorter than the requested run.')


def fresh_state(cfg, clients):
    check_configuration(cfg)
    state = frozen.fresh_state(cfg, clients)
    state['methods'] = {m: state['methods'][m] for m in METHODS}
    return state


def plan_round(state, domain, cfg, clients, seed, phi, recorded=None):
    plans = []
    previous_round = state['round']
    metadata = {r['id']: r for r in cfg['context_metadata']}
    for method in METHODS:
        data = state['methods'][method]
        # _gp_proposal reads cfg['acquisition'] directly. Routing the new value
        # here is essential; changing only a separate bonus map has no effect.
        arm_cfg = dict(cfg, acquisition=dict(cfg['acquisition'],
            confidence_multiplier=cfg['bonus_by_method'][method]))
        for client, vehicle in enumerate(clients):
            history = data['histories'][client]
            if len(history) != previous_round or data['network']['last_contact_round'] != previous_round:
                raise RuntimeError('A decision requires an atomic completed prior round.')
            context = frozen.program(domain, cfg, seed, vehicle['id'])[previous_round]
            rng = np.random.default_rng(seed_for('acquisition', seed, vehicle['id'], previous_round))
            donor = dict.fromkeys(peer.PEER_FIELDS)
            diagnostics = dict.fromkeys(('gp_fit_parameters', 'gp_fit_count', 'predicted_log_J',
                'predicted_variance', 'eligibility_probability', 'acquisition_score'))
            if previous_round == 0:
                action, mode = domain.action(context, domain.candidates[0]), 'factory_initialization'
            else:
                action, donor = frozen.cached_peer(data, domain, client, context)
                mode = 'peer_gain_verification'
                if action is None:
                    mode = 'feasibility_penalized_LCB'
                    prior = np.zeros(len(domain.actions)) if method == A else (
                        phi @ LocalCostModel(history, phi, cfg['model']['ridge']).fit())
                    trace = None if recorded is None else recorded['methods'][method]['events'][
                        previous_round * len(clients) + client]
                    action, parameters, fitted, diagnostics = local._gp_proposal(
                        history, domain, context, prior, arm_cfg, data['gp_parameters'][client],
                        data['last_gp_fit'][client], rng, trace)
                    data['gp_parameters'][client], data['last_gp_fit'][client] = parameters, fitted
            plans.append(dict(method=method, client=client, local_evaluation=previous_round + 1,
                round=previous_round + 1, information_round=previous_round,
                remote_information_round=previous_round, remote_age_rounds=0,
                action=action, context=context, candidate=domain.actions[action][1], mode=mode,
                noise_seed=seed_for('six_speed_episode', seed, vehicle['id'], previous_round),
                speed=metadata[context]['speed'], frequency=metadata[context]['frequency'],
                context_visit=1 + sum(domain.actions[o['action']][0] == context for o in history),
                speed_visit=1 + sum(metadata[domain.actions[o['action']][0]]['speed'] == metadata[context]['speed'] for o in history),
                **donor, **diagnostics))
    return plans


def run_fleet(domain, cfg, clients, seed, observe, checkpoint=None, state=None,
              stop_round=None, recorded=None):
    check_configuration(cfg)
    state = deepcopy(state) if state is not None else fresh_state(cfg, clients)
    limit = cfg['queries_per_client'] if stop_round is None else stop_round
    if not 0 <= state['round'] <= limit <= cfg['queries_per_client']:
        raise ValueError('Invalid stopping round.')
    phi = features(domain, cfg['model'])
    while state['round'] < limit:
        plans = plan_round(state, domain, cfg, clients, seed, phi, recorded)
        observations = observe(plans, state['oracle_cache'])
        if len(observations) != len(plans):
            raise RuntimeError('Paid observation count differs from the submitted requests.')
        frozen.commit_round(state, plans, observations, domain, cfg, clients, 1)
        if checkpoint is not None:
            checkpoint(state)
    return state


def validate_state(state, domain, cfg, clients, seed, complete=False, replay=False):
    check_configuration(cfg)
    n, rounds = len(clients), state['round']
    if set(state['methods']) != set(METHODS) or not 0 <= rounds <= cfg['queries_per_client']:
        raise RuntimeError('Invalid method set or round count.')
    if complete and rounds != cfg['queries_per_client']:
        raise RuntimeError('The fresh A/B run is incomplete.')
    first = None
    for method, data in state['methods'].items():
        if len(data['events']) != n * rounds or len(data['learning']) != rounds or any(len(h) != rounds for h in data['histories']):
            raise RuntimeError('Incomplete atomic round.')
        rebuilt = dict(histories=[[] for _ in clients], events=[], network=dict(last_contact_round=0,
            summaries={}, catalogue=[], contacts=[], peer_body_bytes=0, model_body_bytes=0,
            packet_deliveries=0, coordinator_broadcasts=0), peer_payload_bytes=0, model_payload_bytes=0, payload_bytes=0)
        rebuilt['network'].update(empty_cache(n))
        for r in range(rounds):
            prior = dict(histories=[list(h) for h in rebuilt['histories']],
                         network=dict(catalogue=rebuilt['network']['catalogue']))
            for i in range(n):
                event = data['events'][r * n + i]
                context = frozen.program(domain, cfg, seed, clients[i]['id'])[r]
                action, donor = ((domain.action(context, domain.candidates[0]), dict.fromkeys(peer.PEER_FIELDS))
                    if r == 0 else frozen.cached_peer(prior, domain, i, context))
                mode = 'factory_initialization' if r == 0 else ('peer_gain_verification' if action is not None else 'feasibility_penalized_LCB')
                if (event['method'], event['client'], event['round'], event['local_evaluation'], event['fleet_evaluation'],
                        event['context'], event['information_round'], event['remote_information_round'], event['remote_age_rounds'], event['noise_seed']) != (
                        method, i, r + 1, r + 1, r * n + i + 1, context, r, r, 0,
                        seed_for('six_speed_episode', seed, clients[i]['id'], r)):
                    raise RuntimeError('Causal schedule or noise pairing differs.')
                if event['mode'] != mode or (action is not None and event['action'] != action) or any(event[k] != v for k, v in donor.items()):
                    raise RuntimeError('Paid peer priority or donor provenance differs.')
                if domain.actions[event['action']] != (context, event['candidate']) or any(o['action'] == event['action'] for o in rebuilt['histories'][i]):
                    raise RuntimeError('Invalid or repeated local action.')
                if event['eligible'] != bool(event['complete'] and event['feasible'] and event['integration_resolved']):
                    raise RuntimeError('Invalid eligibility label.')
                if (event['J'] is None) == event['eligible'] or (event['eligible'] and (not np.isfinite(event['J']) or event['J'] <= 0)):
                    raise RuntimeError('Invalid objective observation.')
                rebuilt['histories'][i].append({k: event[k] for k in peer.OBSERVATION_FIELDS})
                rebuilt['events'].append(event)
                if event['recommendations'] != incumbents(rebuilt['histories'][i], domain):
                    raise RuntimeError('Untested or ineligible recommendation.')
                budget = r * n + i + 1
                if budget in cfg['fleet_budgets']:
                    expected = dict(round=r + 1, recommendations=[incumbents(h, domain) for h in rebuilt['histories']],
                        queries_per_client=[len(h) for h in rebuilt['histories']],
                        **{k: rebuilt[k] for k in ('payload_bytes', 'peer_payload_bytes', 'model_payload_bytes')},
                        packet_deliveries=rebuilt['network']['packet_deliveries'], coordinator_broadcasts=rebuilt['network']['coordinator_broadcasts'])
                    if data['snapshots'].get(str(budget)) != expected:
                        raise RuntimeError('A checkpoint includes future information or has the wrong denominator.')
            frozen.publish(rebuilt, method, domain, n, r + 1)
        if rebuilt['histories'] != data['histories'] or rebuilt['network'] != data['network'] or any(rebuilt[k] != data[k] for k in ('payload_bytes', 'peer_payload_bytes', 'model_payload_bytes')):
            raise RuntimeError('Histories, catalogue packets, caches or traffic differ.')
        initial = [{k: e[k] for k in peer.OBSERVATION_FIELDS} for e in data['events'][:n]]
        if first is not None and initial != first:
            raise RuntimeError('Factory observations differ across the new arms.')
        first = initial
    if replay:
        def recorded_observe(plans, cache):
            rows = []
            for plan in plans:
                event = state['methods'][plan['method']]['events'][(plan['round'] - 1) * n + plan['client']]
                local.assert_equivalent(plan, {k: event[k] for k in plan})
                rows.append({k: event[k] for k in peer.OBSERVATION_FIELDS if k != 'action'})
            return rows
        rebuilt = run_fleet(domain, cfg, clients, seed, recorded_observe, stop_round=rounds, recorded=state)
        local.assert_equivalent(rebuilt['methods'], state['methods'])

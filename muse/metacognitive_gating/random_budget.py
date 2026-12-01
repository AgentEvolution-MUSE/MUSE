"""Seeded, outcome-independent routing with exact row and module budgets."""
from __future__ import annotations

import hashlib
import json
import random
from copy import deepcopy
from functools import lru_cache
from itertools import combinations


SYMBOLIC = ('evolve_experience', 'evolve_principle', 'evolve_toolset')
ROUTES = (*SYMBOLIC, 'evolve_model')


def _integer(value, name, *, minimum=0):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return value


class RandomBudgetSchedule:
    """Sample uniformly from feasible complete plans, using a private RNG.

    Completion counts weight each prefix so that greedy local choices cannot
    exhaust a later quota. Only initial bank emptiness affects feasibility;
    later task results and asset eligibility never change the sampled plan.
    """

    def __init__(self, config, configured_routes, *, initial_experience_count):
        from muse.configuration import get_metacognitive_gating_config
        meta = get_metacognitive_gating_config(config)
        engine = config.get('engine', {})
        if not meta.get('enabled', True) or meta.get('force_enabled_routes', False):
            raise ValueError('random_budget requires enabled=true and force_enabled_routes=false')
        if engine.get('run_mode', 'evolution_once') != 'evolution_once':
            raise ValueError('random_budget currently supports one evolution_once session only')
        budget = meta.get('random_budget', {})
        self.horizon = _integer(budget.get('horizon'), 'random_budget.horizon', minimum=1)
        # This baseline keeps the costly trainer schedule fixed and randomizes
        # symbolic opportunities only. Reject ambiguous generalizations.
        if budget.get('always_on') != ['evolve_model']:
            raise ValueError('random_budget.always_on must be [evolve_model]')
        if not configured_routes['evolve_model']:
            raise ValueError('random_budget requires configured evolve_model=true')
        max_attempts = engine.get('max_evolution_attempts')
        if max_attempts is not None:
            _integer(max_attempts, 'engine.max_evolution_attempts', minimum=1)
            if max_attempts > self.horizon:
                raise ValueError('max_evolution_attempts cannot exceed the random budget horizon')
        slots = budget.get('symbolic_slots_per_round')
        if not isinstance(slots, list) or len(slots) != self.horizon:
            raise ValueError('symbolic_slots_per_round must have horizon entries')
        for slot in slots:
            if _integer(slot, 'symbolic slot') > len(SYMBOLIC):
                raise ValueError('symbolic slots cannot exceed three')
        counts = budget.get('activation_counts', {})
        if not isinstance(counts, dict) or set(counts) != set(SYMBOLIC):
            raise ValueError('activation_counts must specify exactly the three symbolic routes')
        for key, count in counts.items():
            if _integer(count, key) > self.horizon:
                raise ValueError(f'{key} count exceeds horizon')
            if count and not configured_routes[key]:
                raise ValueError(f'{key} has a positive budget but is disabled in engine config')
        if sum(counts.values()) != sum(slots):
            raise ValueError('module activation counts must sum to symbolic_slots_per_round')
        seed = _integer(meta.get('routing_seed', 42), 'routing_seed')
        exclude = budget.get('exclude_principle_at_initial_empty_bank', True)
        if not isinstance(exclude, bool):
            raise ValueError('exclude_principle_at_initial_empty_bank must be boolean')
        initial_principle_excluded = exclude and initial_experience_count == 0
        options = []
        for index, slot in enumerate(slots):
            allowed = [i for i, key in enumerate(SYMBOLIC) if configured_routes[key]
                       and not (index == 0 and i == 1 and initial_principle_excluded)]
            options.append(list(combinations(allowed, slot)))

        @lru_cache(None)
        def completions(index, remaining):
            if index == self.horizon:
                return int(not any(remaining))
            if any(n < 0 or n > self.horizon - index for n in remaining):
                return 0
            return sum(completions(index + 1, subtract(remaining, selected))
                       for selected in options[index])

        def subtract(remaining, selected):
            return tuple(n - int(i in selected) for i, n in enumerate(remaining))

        remaining = tuple(counts[key] for key in SYMBOLIC)
        feasible_count = completions(0, remaining)
        if not feasible_count:
            raise ValueError('No feasible random schedule satisfies the budgets and initial bank constraint')
        rng = random.Random(seed)
        self._rows = []
        for index in range(self.horizon):
            ticket = rng.randrange(completions(index, remaining))
            for selected in options[index]:
                next_remaining = subtract(remaining, selected)
                weight = completions(index + 1, next_remaining)
                if ticket < weight:
                    row = {key: i in selected for i, key in enumerate(SYMBOLIC)}
                    row['evolve_model'] = True
                    self._rows.append(row)
                    remaining = next_remaining
                    break
                ticket -= weight
        identity = {'algorithm': 'uniform_feasible_symbolic', 'seed': seed,
                    'rows': self._rows}
        self.plan_id = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        self._record = {
            **identity, 'schema_version': 1, 'plan_id': self.plan_id,
            'routing_policy': 'random_budget', 'horizon': self.horizon,
            'module_order': list(ROUTES), 'always_on': ['evolve_model'],
            'symbolic_slots_per_round': list(slots), 'activation_counts': dict(counts),
            'initial_experience_count': initial_experience_count,
            'initial_principle_excluded': initial_principle_excluded,
            'feasible_plan_count': feasible_count,
            'budget_semantics': 'Planned activation opportunities, not GPU time or accepted assets; early stopping consumes only a prefix.',
        }

    def record(self):
        return deepcopy(self._record)

    def route(self, index):
        if index >= self.horizon:
            return {key: False for key in ROUTES}
        return dict(self._rows[index])

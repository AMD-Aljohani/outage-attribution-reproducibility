"""Sharp onset-matching bounds and edge roles for sparse interval catalogues.

All inputs are integer ticks. Constraints are solved exactly with a lexicographic
(strictness-aware) difference-constraint feasibility test.
"""
from itertools import product

import numpy as np
from scipy.optimize import linear_sum_assignment


def matching(graph):
    rows, cols = linear_sum_assignment(~graph)
    return int(graph[rows, cols].sum())


def feasible(size, inequalities):
    """Test constraints t[v] - t[u] <= bound, or < bound for strict rows."""
    distance = [(0, 0)] * size
    for _ in range(size):
        changed = False
        for u, v, bound, strict in inequalities:
            value, openness = distance[u]
            candidate = (value + bound, openness - int(strict))
            if candidate < distance[v]:
                distance[v] = candidate
                changed = True
        if not changed:
            return True
    return False


def components(graph):
    remaining = set(zip(*np.nonzero(graph)))
    while remaining:
        first = min(remaining)
        left, right = {first[0]}, {first[1]}
        while True:
            incident = {(i, j) for i, j in remaining if i in left or j in right}
            new_left = {i for i, _ in incident}
            new_right = {j for _, j in incident}
            if (new_left, new_right) == (left, right):
                break
            left, right = new_left, new_right
        remaining -= incident
        yield sorted(left), sorted(right)


def audit(x, y, a, b, state_budget=100_000):
    """Return cardinality bounds, completeness flag and universal edge roles.

    Required means present in every maximum matching of every feasible graph.
    Optional means present in some but not all such matchings. An incomplete
    component returns conservative graph bounds and leaves its roles unresolved.
    """
    if a > b or any(lo > hi for lo, hi in [*x, *y]):
        raise ValueError("Invalid interval or lag band")
    x = np.asarray(x, dtype=np.int64).reshape(-1, 2)
    y = np.asarray(y, dtype=np.int64).reshape(-1, 2)
    lag_low = x[:, 0, None] - y[None, :, 1]
    lag_high = x[:, 1, None] - y[None, :, 0]
    necessary = (lag_low >= a) & (lag_high <= b)
    possible = (lag_high >= a) & (lag_low <= b)
    coarse = matching(necessary)
    lower, upper, total_states, complete = 0, matching(possible), 0, True
    roles = {}
    for left, right in components(possible):
        local_low = necessary[np.ix_(left, right)]
        local_high = possible[np.ix_(left, right)]
        candidates = list(zip(*np.nonzero(local_high)))
        nx, ny = local_high.shape
        anchor = nx + ny
        bounds = []
        for v, (lo, hi) in enumerate([*x[left], *y[right]]):
            bounds.extend([(anchor, v, int(hi), False), (v, anchor, -int(lo), False)])
        fixed, uncertain = [], []
        states = 1
        for i, j in candidates:
            k = nx + j
            present = [(k, i, b, False), (i, k, -a, False)]
            if local_low[i, j]:
                fixed.extend(present)
                continue
            choices = [(True, present)]
            if lag_low[left[i], right[j]] < a:
                choices.append((False, [(k, i, a, True)]))
            if lag_high[left[i], right[j]] > b:
                choices.append((False, [(i, k, -b, True)]))
            uncertain.append((i, j, choices))
            states *= len(choices)
        if total_states + states > state_budget:
            lower += matching(local_low)
            roles.update({(left[i], right[j]): "unresolved" for i, j in candidates})
            complete = False
            continue
        total_states += states
        component_min = matching(local_high)
        always, ever = set(candidates), set()
        for configuration in product(*(choices for _, _, choices in uncertain)):
            constraints = bounds + fixed
            graph = local_low.copy()
            for (i, j, _), (present, restrictions) in zip(uncertain, configuration):
                graph[i, j] = present
                constraints.extend(restrictions)
            if not feasible(anchor + 1, constraints):
                continue
            size = matching(graph)
            component_min = min(component_min, size)
            required = set()
            for i, j in zip(*np.nonzero(graph)):
                without = graph.copy()
                without[i, j] = False
                if matching(without) < size:
                    required.add((i, j))
                    ever.add((i, j))
                elif 1 + matching(np.delete(np.delete(graph, i, axis=0), j, axis=1)) == size:
                    ever.add((i, j))
            always &= required
        lower += component_min
        for i, j in candidates:
            pair = (i, j)
            roles[left[i], right[j]] = (
                "required" if pair in always else "optional" if pair in ever else "never_optimal"
            )
    return coarse, lower, upper, complete, total_states, roles

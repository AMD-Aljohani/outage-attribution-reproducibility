"""Sharp minimum alignment through a minimum realizable vertex cover."""
from time import perf_counter

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from exact_alignment import components, feasible, matching


def solve_component(x, y, a, b, limit):
    n, m = len(x), len(y)
    K = n + m
    scale = K + 2  # greater than the number of difference-constraint vertices
    t = np.asarray([*x, *y], dtype=np.int64)
    t = (t - t.min()) * scale
    a, b = a * scale, b * scale
    low = t[:n, 0, None] - t[None, n:, 1]
    high = t[:n, 1, None] - t[None, n:, 0]
    necessary = (low >= a) & (high <= b)
    possible = (low <= b) & (high >= a)
    lo, hi = matching(necessary), matching(possible)
    if lo == hi:
        return lo, hi, True, 0
    row_ix, col_ix, data, rhs = [], [], [], []
    choices = {}

    def add(terms, value):
        for k, weight in terms.items():
            row_ix.append(len(rhs))
            col_ix.append(k)
            data.append(weight)
        rhs.append(value)

    for i, j in zip(*np.nonzero(possible)):
        v = n + j
        cover = {K+i: -1, K+v: -1}
        if necessary[i, j]:
            add(cover, -1)
            continue
        early, late = low[i, j] < a, high[i, j] > b
        branch = None
        if early and late:
            branch = 2*K + len(choices)
            choices[i, j] = branch
        if early:
            M = int(high[i, j]) - (a - 1)
            relax = {k: w*M for k, w in cover.items()}
            if branch is not None:
                relax[branch] = -M
            add({i: 1, v: -1, **relax}, a - 1)
        if late:
            M = b + 1 - int(low[i, j])
            relax = {k: w*M for k, w in cover.items()}
            if branch is not None:
                relax[branch] = M
            add({i: -1, v: 1, **relax}, -(b + 1) + (M if branch is not None else 0))
    size = 2*K + len(choices)
    cost = np.r_[np.zeros(K), np.ones(K), np.zeros(len(choices))]
    A = coo_matrix((data, (row_ix, col_ix)), shape=(len(rhs), size)).tocsc()
    result = milp(cost, integrality=np.r_[np.zeros(K), np.ones(size-K)],
                  bounds=Bounds(np.r_[t[:, 0], np.zeros(size-K)], np.r_[t[:, 1], np.ones(size-K)]),
                  constraints=LinearConstraint(A, -np.inf, np.asarray(rhs)),
                  options={"time_limit": limit, "mip_rel_gap": 0.0})
    if result.x is not None:
        cover = np.rint(result.x[K:2*K]).astype(bool)
        # Confirm the selected integer decisions over the original real intervals.
        original = [*x, *y]
        restrictions = [(u, v, c, False) for q, (l, h) in enumerate(original)
                        for u, v, c in [(K, q, h), (q, K, -l)]]
        for i, j in zip(*np.nonzero(possible)):
            v = n + j
            if cover[i] or cover[v]:
                continue
            if necessary[i, j]:
                raise RuntimeError("Returned cover leaves a mandatory edge uncovered")
            early = not round(result.x[choices[i, j]]) if (i, j) in choices else low[i, j] < a
            restrictions.append((v, i, a//scale, True) if early else (i, v, -b//scale, True))
        if not feasible(K + 1, restrictions):
            raise RuntimeError("Returned cover has no admissible timestamp realization")
        hi = min(hi, int(cover.sum()))
    if result.status == 0 and result.x is not None:
        return hi, hi, True, getattr(result, "mip_node_count", 0) or 0
    return lo, hi, lo == hi, getattr(result, "mip_node_count", 0) or 0


def solve(x, y, a, b, time_limit=10):
    """Return certified interval, completion status, visited solver nodes and time."""
    start = perf_counter()
    x = np.asarray(x, dtype=np.int64).reshape(-1, 2)
    y = np.asarray(y, dtype=np.int64).reshape(-1, 2)
    if np.any(x[:, 0] > x[:, 1]) or np.any(y[:, 0] > y[:, 1]) or a > b:
        raise ValueError("Invalid interval or lag band")
    possible = ((x[:, 0, None] - y[None, :, 1] <= b)
                & (x[:, 1, None] - y[None, :, 0] >= a))
    lower, upper, nodes = 0, 0, 0
    for left, right in components(possible):
        xx = [tuple(map(int, r)) for r in x[left]]
        yy = [tuple(map(int, r)) for r in y[right]]
        left_bound, right_bound, _, visited = solve_component(xx, yy, a, b, max(.001, time_limit-(perf_counter()-start)))
        lower += left_bound
        upper += right_bound
        nodes += visited
    return lower, upper, lower == upper, nodes, perf_counter()-start

"""Reproduce the small-instance and scaling comparisons."""
import csv
from itertools import combinations
from pathlib import Path

import numpy as np

from cover import solve
from exact_alignment import audit, matching
from run_audit import exhaustive_grid

OUT = Path(__file__).resolve().parents[1] / "output"


def necessary(x, y, a, b):
    x, y = np.asarray(x), np.asarray(y)
    return matching((x[:, 0, None] - y[None, :, 1] >= a)
                    & (x[:, 1, None] - y[None, :, 0] <= b))


def sampled_min(x, y, a, b, rng):
    x, y = np.asarray(x), np.asarray(y)
    xx = rng.uniform(x[None, :, 0], x[None, :, 1], size=(250, len(x)))
    yy = rng.uniform(y[None, :, 0], y[None, :, 1], size=(250, len(y)))
    differences = xx[:, :, None] - yy[:, None, :]
    return min(matching(g) for g in (differences >= a) & (differences <= b))


def main():
    rng = np.random.default_rng(921585)
    for k in range(256):
        points = rng.integers(-3, 4, 4)
        bounds = [(int(t), int(t+d)) for t, d in zip(points, rng.integers(0, 3, 4))]
        x, y = bounds[:2], bounds[2:]
        a, b = sorted(map(int, rng.integers(-4, 5, 2)))
        expected, _, _ = exhaustive_grid(x, y, a, b)
        assert solve(x, y, a, b)[:3] == (expected, expected, True)
    print("256 independent exhaustive-grid comparisons passed.", flush=True)
    rows = []
    for regime in ("sparse", "clustered", "single_cluster"):
        for n in ((6, 12, 24, 48) if regime != "single_cluster" else (8, 12, 16, 24)):
            for repeat in range(20):
                if regime == "sparse":
                    starts = np.arange(n) * 300
                elif regime == "clustered":
                    starts = np.repeat(np.arange(n//6)*480, 6)
                else:
                    starts = np.zeros(n, dtype=int)
                xx = starts + rng.integers(-85, 86, n)
                yy = starts + rng.integers(-85, 86, n)
                x = [(int(t-d), int(t+d)) for t,d in zip(xx,rng.choice([10,30,60,90],n))]
                y = [(int(t-d), int(t+d)) for t,d in zip(yy,rng.choice([10,30,60,90],n))]
                a, b = -60, 120
                coarse = necessary(x, y, a, b)
                simple = audit(x, y, a, b, state_budget=1_000)
                lower, upper, done, nodes, duration = solve(x, y, a, b, time_limit=1.0)
                sampled = sampled_min(x,y,a,b,rng)
                assert coarse <= lower <= upper and simple[1] <= upper and sampled >= lower
                if simple[3]:
                    assert lower <= simple[1] <= min(upper,sampled)
                if simple[3] and done:
                    assert lower == simple[1]
                rows.append(dict(regime=regime,n=n,replicate=repeat,necessary=coarse,
                                 enumerator_lower=simple[1],enumerator_complete=int(simple[3]),
                                 lower=lower,upper=upper,complete=int(done),nodes=nodes,
                                 sample_upper=sampled,seconds=duration))
            print(regime, n, sum(r["complete"] for r in rows[-20:]), flush=True)
    with (OUT / "scaling.csv").open("w", newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()

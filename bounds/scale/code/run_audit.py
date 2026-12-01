"""Build alignment tables from regenerated episode onsets; validate against a rational grid."""
import argparse
import csv
from datetime import datetime, timedelta
from itertools import combinations, permutations, product
from pathlib import Path

import numpy as np

from exact_alignment import audit

ROOT = Path(__file__).resolve().parents[1]
ORIGIN = datetime(2025, 7, 31)


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, records):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def minute(stamp):
    return (datetime.fromisoformat(stamp) - ORIGIN) // timedelta(minutes=1)


def exhaustive_grid(x, y, a, b):
    """Independent oracle for small integer-endpoint instances.

    Grid denominator n+1 suffices: preserve the ordering/equality of the at
    most n distinct nonzero fractional parts when replacing them by grid ranks.
    All integral difference comparisons and box membership are preserved.
    """
    n = len(x) + len(y)
    q = n + 1
    possible_matchings = [
        frozenset(zip(left, right))
        for size in range(min(len(x), len(y)) + 1)
        for left in combinations(range(len(x)), size)
        for right in permutations(range(len(y)), size)
    ]
    graphs = set()
    for time in product(*(range(q * lo, q * hi + 1) for lo, hi in [*x, *y])):
        graph = frozenset((i, j) for i in range(len(x)) for j in range(len(y))
                          if q * a <= time[i] - time[len(x) + j] <= q * b)
        graphs.add(graph)
    sizes, roles = [], []
    seen = set.union(set(), *map(set, graphs))
    for graph in graphs:
        feasible = [m for m in possible_matchings if m <= graph]
        size = max(map(len, feasible))
        sizes.append(size)
        roles.extend(m for m in feasible if len(m) == size)
    return min(sizes), max(sizes), {
        edge: "required" if all(edge in m for m in roles) else
        "optional" if any(edge in m for m in roles) else "never_optimal"
        for edge in seen
    }


def validate():
    rng = np.random.default_rng(40118)
    cases = [
        ([(0, 2)], [(0, 0), (2, 2)], -1, 1),
        ([(0, 1)], [(0, 1)], 1, 1),
        ([], [(1, 1)], -1, 1),
        ([(0, 0)], [(0, 0)], 1, 1),
    ]
    for _ in range(320):
        locations = rng.integers(-2, 3, 4)
        intervals = [(int(p), int(p + d)) for p, d in zip(locations, rng.integers(0, 3, 4))]
        cases.append((intervals[:2], intervals[2:], *sorted(map(int, rng.integers(-3, 4, 2)))))
    for x, y, a, b in cases:
        cheap, lower, upper, complete, _, roles = audit(x, y, a, b)
        assert complete and cheap <= lower
        assert (lower, upper, roles) == exhaustive_grid(x, y, a, b), (x, y, a, b)
    assert audit(*cases[0], state_budget=0)[1:4] == (0, 1, False)
    return len(cases)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("episode_csv", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    count = validate()
    source = ROOT / "jnsm" / "output"
    ep = rows(args.episode_csv)
    assert len(ep) == 12
    x = [minute(r["start"]) for r in ep]
    original = [(r["catalogue_id"], minute(r["onset_utc"]), minute(r["onset_utc"]))
                for r in rows(source / "upstream_catalogue.csv")]
    provider = rows(source / "provider_first_catalogue.csv")
    known = [(r["id"], minute(r["onset_low_utc"]), minute(r["onset_high_utc"])) for r in provider]
    replacements = {r["legacy_id"]: (r["legacy_id"], lo, hi)
                    for r, (_, lo, hi) in zip(provider, known) if r["legacy_id"]}
    added = [v for r, v in zip(provider, known) if not r["legacy_id"]]
    expanded = [replacements.get(v[0], v) for v in original] + added
    # Preserve the documented distinction between initial impact and full rollout.
    expanded = [(key, lo - 4 if key == "C03" else lo, hi) for key, lo, hi in expanded]
    table, pairs, deletion = [], [], []
    for name, catalogue in [("legacy", original), ("provider_index", known), ("expanded", expanded)]:
        for label, a, b in [("primary", -60, 120), ("wide", -120, 240), ("forward", 0, 120)]:
            for radius in (0, 15, 30, 60, 120):
                xx = [(t - radius, t + radius) for t in x]
                yy = [(lo - radius, hi + radius) for _, lo, hi in catalogue]
                cheap, lower, upper, complete, states, roles = audit(xx, yy, a, b)
                assert complete
                cond = dict(cohort=name, band=label, radius_min=radius)
                table.append(dict(**cond, coarse_min=cheap, exact_min=lower, exact_max=upper,
                                  states=states, required=sum(v == "required" for v in roles.values()),
                                  optional=sum(v == "optional" for v in roles.values())))
                for i, ex in enumerate(ep):
                    for j, (key, _, _) in enumerate(catalogue):
                        pairs.append(dict(**cond, episode=ex["ep"], upstream=key,
                                          role=roles.get((i, j), "excluded")))
                if name == "expanded" and label == "primary":
                    for j, (key, _, _) in enumerate(catalogue):
                        result = audit(xx, yy[:j] + yy[j + 1:], a, b)
                        deletion.append(dict(**cond, omitted_upstream=key,
                                             exact_min=result[1], exact_max=result[2]))
    # Planted nearby competing upstream events. Endpoint uncertainty and source
    # separation vary independently; this probes when the cheap bound is loose.
    stress = []
    for gap in (30, 75, 120, 150, 180, 210):
        for radius in (15, 30, 60, 90):
            for offset in range(-120, 241, 5):
                cheap, lower, upper, complete, _, roles = audit(
                    [(offset-radius, offset+radius)], [(0, 0), (gap, gap)], -60, 120)
                assert complete
                stress.append(dict(source_distance_min=gap, episode_radius_min=radius,
                                   episode_center_min=offset, coarse_min=cheap, exact_min=lower,
                                   exact_max=upper, required=sum(v == "required" for v in roles.values())))
    write(args.out / "edge_roles.csv", pairs)
    write(args.out / "sharp_bounds.csv", table)
    write(args.out / "leave_one_source_out.csv", deletion)
    write(args.out / "competing_source_grid.csv", stress)
    print(f"{count} exhaustive-grid cases and fallback passed")
    print(f"{len(table)} catalogue configurations, {len(pairs)} pair classifications")
    print(f"{len(stress)} competing-source grid configurations; "
          f"{sum(r['exact_min'] > r['coarse_min'] for r in stress)} strict improvements")


if __name__ == "__main__":
    main()

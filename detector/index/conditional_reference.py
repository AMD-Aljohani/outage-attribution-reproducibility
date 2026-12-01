"""Test a week-conditioned chance benchmark against common activity peaks."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from exact_alignment import matching

WEEK = 7 * 1440
LOW, HIGH = -60, 120
SIMULATIONS, SURROGATES = 600, 199
RADIUS = 30
OUT = Path(__file__).resolve().parent / "output"


def draw(rng, shape, daily_peak=False):
    weights = [.19, .19, .19, .19, .16, .04, .04]
    day = np.full(shape, 2) if daily_peak else rng.choice(7, size=shape, p=weights)
    hour = np.clip(rng.normal(14, .4 if daily_peak else 2, size=shape), 0, 23.99)
    return day * 1440 + hour * 60


def scores(graphs):
    active = np.minimum((graphs.sum(1) > 0).sum(1), (graphs.sum(2) > 0).sum(1))
    complex_graphs = (graphs.sum(1).max(1) > 1) & (graphs.sum(2).max(1) > 1)
    for k in np.flatnonzero(complex_graphs):
        active[k] = matching(graphs[k])
    return active


def rank(x, y, latent_x, latent_y, surrogate_y):
    lag = x[None, :, None] - np.vstack([y, surrogate_y])[:, None, :]
    lower = scores((lag[0:1] - 2 * RADIUS >= LOW) & (lag[0:1] + 2 * RADIUS <= HIGH))[0]
    point = scores((lag >= LOW) & (lag <= HIGH))
    upper = scores((lag[1:] + RADIUS >= LOW) & (lag[1:] - RADIUS <= HIGH))
    oracle_lag = latent_x[None, :, None] - np.vstack([latent_y, surrogate_y])[:, None, :]
    latent = scores((oracle_lag >= LOW) & (oracle_lag <= HIGH))
    p_oracle = (latent >= latent[0]).mean()
    safe = np.all((y % WEEK > RADIUS) & (y % WEEK < WEEK - RADIUS))
    p_bound = (1 + (upper >= lower).sum()) / (SURROGATES + 1) if safe else 1.
    assert p_bound >= p_oracle
    return p_oracle, (point >= point[0]).mean(), p_bound


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path, nargs="?", default=OUT)
    out = parser.parse_args().output
    rng = np.random.default_rng(821772)
    data = []
    for name, pairs, change, loss in [
        ("common_peak_week_null", 0, False, False),
        ("common_peak_day_null_wrong_profile", 0, True, False),
        ("four_pairs", 4, False, False),
        ("four_pairs_lag_dependent_reporting", 4, False, True),
    ]:
        counts = np.zeros(3, dtype=int)
        retained = 0
        for _ in range(SIMULATIONS):
            y = 2 * WEEK + draw(rng, 17, change)
            bg = 2 * WEEK + draw(rng, 12 - pairs, change)
            lag = rng.uniform(-20, 80, pairs)
            keep = rng.random(pairs) < np.where(lag <= 30, .8, .2) if loss else np.ones(pairs, bool)
            x = np.r_[bg, y[:pairs][keep] + lag[keep]]
            retained += keep.sum()
            xx = x + rng.uniform(-RADIUS, RADIUS, len(x))
            yy = y + rng.uniform(-RADIUS, RADIUS, len(y))
            # From the known conditional null, given each upstream record's week.
            # Bounded analysis abstains if an uncertainty interval crosses a week.
            surrogates = (yy // WEEK) * WEEK + draw(rng, (SURROGATES, len(y)))
            latent_surrogates = (y // WEEK) * WEEK + (surrogates % WEEK)
            # If a row crosses a boundary the bound abstains. Ensure the oracle
            # still conditions on the actual latent week rather than the proxy.
            if not np.array_equal(latent_surrogates // WEEK, surrogates // WEEK):
                counts[0] += rank(x, y, x, y, latent_surrogates)[0] <= .05
                counts[1] += rank(xx, yy, x, y, surrogates)[1] <= .05
            else:
                counts += np.asarray(rank(xx, yy, x, y, surrogates)) <= .05
        for method, n in zip(("latent_oracle", "point", "bounded"), counts):
            ci = binomtest(int(n), SIMULATIONS).proportion_ci()
            data.append(dict(scenario=name, method=method, trials=SIMULATIONS, rejections=n,
                             rate=n / SIMULATIONS, ci_low=ci.low, ci_high=ci.high,
                             mean_retained=retained / SIMULATIONS))
    out.mkdir(exist_ok=True, parents=True)
    with (out / "conditional_reference.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    for row in data:
        print(row["scenario"], row["method"], row["rejections"])


if __name__ == "__main__":
    main()

"""Stress tests at the 60-minute horizon: missing records, reporting delay, catalogue density, misleading text.

Usage: external_stress.py FEEDS_DIR PROTOCOL_JSON OUT_DIR
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import external_eval as E  # noqa: E402
import external_scoring as S  # noqa: E402

OUT = Path(sys.argv[3])
METHODS = ["point", "certified", "naming", "combined", "bayes_time", "bayes_text_time"]


def summ(D, label):
    rows = []
    for m in METHODS:
        O = S.outcome(D, m, D.attrs["rec_prov"], 0.5 if m.startswith("bayes") else None)
        rows.append(dict(test=label, method=m, **S.summarize(O)))
    return rows


def main():
    down, U, up, cover = E.load()
    ref = pd.read_csv(OUT / "reference.csv")
    rows = []
    rng = np.random.default_rng(20261201)
    rows += summ(E.run(down, U, up, ref, horizons=[60]), "baseline (60 min)")
    ver = set(";".join(ref[ref.label == "verified"].verified_records).split(";"))
    rows += summ(E.run(down, U, up, ref, horizons=[60], drop=ver), "verified upstream records removed")
    for s in [30, 60, 120]:
        rows += summ(E.run(down, U, up, ref, horizons=[60], shift=s), f"downstream timestamp shifted +{s} min")
    span = (up.lo.max() - up.lo.min()).total_seconds() / 86400
    mix = up.provider.values
    for per_day in [1, 4, 16]:
        n = int(per_day * span)
        t = up.lo.min() + pd.to_timedelta(rng.uniform(0, span * 86400, n), unit="s")
        dec = pd.DataFrame(dict(incident=[f"decoy{k}" for k in range(n)], provider=rng.choice(mix, n), lo=t, hi=t,
                                end=t + pd.Timedelta(hours=1), seen=t))
        rows += summ(E.run(down, U, up, ref, horizons=[60], decoys=dec), f"+{per_day} decoy records per day")
    neg = ref[ref.label == "negative"].incident.values
    pick = rng.choice(neg, int(0.05 * len(neg)), replace=False)
    flip = {k: rng.choice(["AWS", "Google", "Cloudflare"]) for k in pick}
    rows += summ(E.run(down, U, up, ref, horizons=[60], flip=flip), "misleading name injected in 5% of negatives")
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "stress.csv", index=False)
    print(R.to_string())


if __name__ == "__main__":
    main()

"""Metrics, risk-coverage curves and event-level bootstrap for the external evaluation.

Usage: external_metrics.py OUT_DIR [DECISIONS_PKL TAG]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import external_scoring as S  # noqa: E402
OUT = Path(sys.argv[1])
DEC = Path(sys.argv[2]) if len(sys.argv) > 2 else OUT / "decisions.pkl"
TAG = sys.argv[3] if len(sys.argv) > 3 else "main"
METHODS = ["point", "certified", "naming", "combined", "bayes_time", "bayes_text_time"]
up = pd.read_csv(OUT / "catalogue_external.csv")
ref = pd.read_csv(OUT / "reference.csv")


RP = S.rec_prov_from(OUT / "catalogue_external.csv")


def outcome(D, m, tau=None):
    return S.outcome(D, m, RP, tau)


def cluster_key(L):
    t0 = L.incident.map(ref.set_index("incident").t0)
    return np.where(L.label == "verified", L.verified.astype(str).str.split(";").str[0],
                    "day:" + pd.to_datetime(t0, utc=True, format="mixed").dt.strftime("%Y-%m-%d"))


summarize = S.summarize


def bootstrap(Ls, n=2000, seed=20261201):
    """Ls: dict method -> outcome frame (same rows). Resample event clusters jointly (paired)."""
    rng = np.random.default_rng(seed)
    Ls = {m: L[L.label != "uncertain"] for m, L in Ls.items()}
    first = next(iter(Ls.values()))
    keys = cluster_key(first)
    uniq, inv = np.unique(keys, return_inverse=True)
    stats = {m: [] for m in Ls}
    for _ in range(n):
        w = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))[inv]
        for m, L in Ls.items():
            pos = (w * (L.label == "verified").values).sum()
            stats[m].append(((w * L.p_ok.values).sum() / max(pos, 1), (w * L.p_wrong.values).sum() / w.sum() * 1000,
                             (w * L.r_ok.values).sum() / max(pos, 1)))
    return {m: np.array(v) for m, v in stats.items()}, len(uniq), len(np.unique(keys[first.label.values == "verified"]))


def main():
    D = pd.read_pickle(DEC)
    rows, curves = [], []
    for h in ["0", "30", "60", "120", "final"]:
        Dh = D[D.horizon == h]
        Ls = {}
        for m in METHODS:
            tau = 0.5 if m.startswith("bayes") else None
            L = outcome(Dh, m, tau)
            Ls[m] = L
            rows.append(dict(horizon=h, method=m, **summarize(L)))
        # risk-coverage for Bayesian scores and the combined rule's operating point
        for m in ["bayes_time", "bayes_text_time"]:
            for tau in [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
                s = summarize(outcome(Dh, m, tau))
                curves.append(dict(horizon=h, method=m, tau=tau, **s))
        if h in ("60", "final"):
            bs, ncl, npos = bootstrap(Ls)
            for m, a in bs.items():
                rows.append(dict(horizon=h, method=m + " [95% CI]", provider_recall=f"{np.quantile(a[:,0],.025):.2f}-{np.quantile(a[:,0],.975):.2f}",
                                 wrong_per_1000=f"{np.quantile(a[:,1],.025):.2f}-{np.quantile(a[:,1],.975):.2f}",
                                 record_recall=f"{np.quantile(a[:,2],.025):.2f}-{np.quantile(a[:,2],.975):.2f}"))
            d = bs["combined"] - bs["bayes_text_time"]
            rows.append(dict(horizon=h, method=f"combined - bayes_text_time (clusters {ncl}, positive events {npos})",
                             provider_recall=f"{np.quantile(d[:,0],.025):.2f} to {np.quantile(d[:,0],.975):.2f}",
                             wrong_per_1000=f"{np.quantile(d[:,1],.025):.2f} to {np.quantile(d[:,1],.975):.2f}"))
            d = bs["combined"] - bs["naming"]
            rows.append(dict(horizon=h, method="combined - naming", provider_recall=f"{np.quantile(d[:,0],.025):.2f} to {np.quantile(d[:,0],.975):.2f}",
                             wrong_per_1000=f"{np.quantile(d[:,1],.025):.2f} to {np.quantile(d[:,1],.975):.2f}"))
    pd.DataFrame(rows).to_csv(OUT / f"metrics_{TAG}.csv", index=False)
    pd.DataFrame(curves).to_csv(OUT / f"risk_coverage_{TAG}.csv", index=False)
    print(pd.DataFrame(rows).to_string())


if __name__ == "__main__":
    main()

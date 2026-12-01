"""Effect of the implementation corrections, scored with the same two-level scoring.
A: decisions before correction.  B: earlier horizon origin (vendor-stated creation time; first update for h=0)
without the future-update fallback.  C: corrected code (origin = first observation; no fallback; uncatalogued
check).  D: C without self-exclusion in the uncatalogued check.
Usage: external_corrections.py FEEDS_DIR PROTOCOL_JSON OUT_DIR BEFORE_DIR"""
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import external_eval as E  # noqa: E402
import external_scoring as S  # noqa: E402
OUT, BEFORE = Path(sys.argv[3]), Path(sys.argv[4])  # directory with the pre-correction decisions
M = ["point", "certified", "naming", "combined"]


def table(D, rp, tag):
    rows = []
    for h in [h for h in ["0", "30", "60", "120", "final"] if (D.horizon == h).any()]:
        for m in M:
            z = S.summarize(S.outcome(D[D.horizon == h], m, rp))
            rows.append(dict(variant=tag, horizon=h, method=m, provider_correct=z["provider_correct"],
                             provider_wrong=z["provider_wrong"], record_correct=z["record_correct"],
                             provider_only=z["provider_only_decisions"]))
    return rows


down, U, up, cover = E.load()
ref = pd.read_csv(OUT / "reference.csv")
rows = table(pd.read_csv(BEFORE / "decisions.csv", dtype={"horizon": str}), S.rec_prov_from(BEFORE / "catalogue_external.csv"), "A: before correction")
orig = E.text_at


def text_at_r10_origin(d, U_, h):
    if h == "final":
        return orig(d, U_, h)
    u = E.UG.get(d.incident, U_.iloc[:0])
    cut = (u.seen.min() if len(u) else d.created_at) if h == 0 else d.created_at + pd.Timedelta(minutes=h)
    v = u[u.seen <= cut]
    return (d["name"] or "") + "\n" + "\n".join(v.body_first), cut


E.text_at(down.iloc[0], U, 0)  # build update index
E.text_at = text_at_r10_origin
rp = S.rec_prov_from(OUT / "catalogue_external.csv")
rows += table(E.run(down, U, up, ref), rp, "B: earlier origin, no fallback")
E.text_at = orig
rows += table(pd.read_pickle(OUT / "decisions.pkl"), rp, "C: corrected (reported)")
rows += table(E.run(down, U, up, ref, horizons=[60, "final"], self_exclude=False), rp, "D: C without self-exclusion")
R = pd.DataFrame(rows)
R.to_csv(OUT / "corrections_effect.csv", index=False)
print(R[R.method.isin(["naming", "combined", "point"])].pivot_table(index=["horizon", "method"], columns="variant",
      values=["provider_correct", "provider_wrong"]).to_string())

"""Why record-level specificity changes with the horizon: for each verified incident, the timing-compatible
records of the reference provider that are observable at each horizon, split into verified records (same
upstream event) and other records. Usage: external_specificity.py FEEDS_DIR PROTOCOL_JSON OUT_DIR"""
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import external_eval as E  # noqa: E402

OUT = Path(sys.argv[3])
down, U, up, cover = E.load()
ref = pd.read_csv(OUT / "reference.csv").set_index("incident")
D = pd.read_pickle(OUT / "decisions.pkl").set_index(["incident", "horizon"])
rows = []
for _, d in down[down.incident.isin(ref[ref.label == "verified"].index)].iterrows():
    r = ref.loc[d.incident]; ver = set(r.verified_records.split(";"))
    t0 = d.created_at
    for h in E.HORIZONS:
        cut = E.cutoff(d, h)
        u = up[(up.seen <= cut) & (up.provider == r.provider)]
        lo_lag = (t0 - pd.Timedelta(minutes=E.R) - (u.hi + pd.Timedelta(minutes=E.R))).dt.total_seconds() / 60
        hi_lag = (t0 + pd.Timedelta(minutes=E.R) - (u.lo - pd.Timedelta(minutes=E.R))).dt.total_seconds() / 60
        poss = u[(hi_lag >= E.BAND[0]) & (lo_lag <= E.BAND[1])]
        rows.append(dict(incident=d.incident, source=d.source, provider=r.provider, horizon=str(h),
                         compatible_verified=int(poss.incident.isin(ver).sum()),
                         compatible_other=int((~poss.incident.isin(ver)).sum()),
                         combined=D.loc[(d.incident, str(h)), "combined"]))
S = pd.DataFrame(rows)
S.to_csv(OUT / "specificity.csv", index=False)
g = S.assign(kind=S.combined.map(lambda x: "abstain" if not isinstance(x, str) or x == "None" else
                                 ("provider-only" if x.startswith("provider:") else "record")))
print(g.groupby(["horizon", "kind"]).size().unstack(fill_value=0))
print(g.groupby("horizon")[["compatible_verified", "compatible_other"]].sum())
print(g[g.horizon.isin(["60", "final"])].pivot_table(index=["incident", "provider"], columns="horizon",
      values=["compatible_verified", "compatible_other"]).to_string())

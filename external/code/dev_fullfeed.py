"""Development archive with an independently sourced, unselected catalogue: every non-maintenance
Cloudflare and Google Cloud feed incident in the archive span (development methods unchanged).

Usage: dev_fullfeed.py DEV_CODE DEV_OUT EXTERNAL_OUT OUT_DIR
"""
import sys
from pathlib import Path

import pandas as pd

R9, R9OUT, EXT, OUT = map(Path, sys.argv[1:5])
sys.path.insert(0, str(R9))
import association_study as A  # noqa: E402

OUT.mkdir(parents=True, exist_ok=True)
CL = pd.read_csv(R9OUT / "clusters.csv")
for c in ["t0", "t1", "first_post"]:
    CL[c] = pd.to_datetime(CL[c], utc=True, format="mixed")
up = pd.read_csv(EXT / "catalogue_external.csv")
for c in ["lo", "hi"]:
    up[c] = pd.to_datetime(up[c], utc=True, format="mixed")
span0, span1 = CL.t0.min() - pd.Timedelta(days=2), CL.t1.max() + pd.Timedelta(days=2)
feed = up[(up.provider.isin(["Cloudflare", "Google"])) & (up.lo >= span0) & (up.lo <= span1)].copy()
cat = pd.DataFrame(dict(id=feed.incident, providers=feed.provider, lo=feed.lo.map(A.minutes), hi=feed.hi.map(A.minutes)))
cat = cat.reset_index(drop=True)
print(len(cat), "feed records;", (cat.providers == "Cloudflare").sum(), "Cloudflare,", (cat.providers == "Google").sum(), "Google")
rows = []
for r in [0, 15, 30, 60]:
    roles, point, bd = A.timing(CL, cat, r, (-60, 120), "window")
    D = A.decide(CL, cat, roles, point)
    prov = dict(zip(cat.id, cat.providers))
    for _, d in D.iterrows():
        lab = d.text
        def judge(x):
            if x in ("abstain", "none"):
                return "abstain"
            p = x.split(":", 1)[1] if x.startswith("provider:") else prov[x]
            return "agrees with naming" if p == lab else ("no naming support" if lab == "abstain" else "contradicts naming")
        rows.append(dict(radius=r, cluster=d.cluster, text=lab, n_possible=len(str(d.possible).split(";")) if isinstance(d.possible, str) else 0,
                         point=judge(d.temporal_point), certified=judge(d.temporal_certified), combined=judge(d.combined)))
R = pd.DataFrame(rows)
R.to_csv(OUT / "dev_fullfeed.csv", index=False)
S = R.melt(id_vars=["radius", "cluster", "text", "n_possible"], value_vars=["point", "certified", "combined"],
           var_name="method", value_name="outcome").groupby(["radius", "method", "outcome"]).size().unstack(fill_value=0)
S.to_csv(OUT / "dev_fullfeed_summary.csv")
print(S.to_string())
print("mean candidates per cluster at r=30:", R[R.radius == 30].n_possible.mean())

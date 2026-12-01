"""Checks sharp bounds under alternative data-derived episode definitions."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cover import solve
from exact_alignment import audit, matching

OUT = Path(__file__).resolve().parents[1] / "output"
ORIGIN = pd.Timestamp("2025-07-31", tz="UTC")


def minute(t):
    return int((pd.Timestamp(t, tz="UTC") - ORIGIN) // pd.Timedelta(minutes=1)) if isinstance(t, str) else int((t-ORIGIN) // pd.Timedelta(minutes=1))


def extract(d, configuration, rounds):
    z = np.load(d / "ss2_obs_all.npz")["D1_hetero"]
    visits = pd.read_pickle(d / "ss2_families_all.pkl")
    origin = visits.begin.min().floor("D")
    idx = np.flatnonzero(z > configuration)
    result = []
    for k in idx:
        begin = origin + pd.Timedelta(minutes=int(k)*10)
        end = begin + pd.Timedelta(minutes=rounds+10)
        if result and begin - result[-1][1] < pd.Timedelta(minutes=60):
            result[-1] = (result[-1][0], end)
        else:
            result.append((begin,end))
    return [minute(a) for a,_ in result]


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("replay", type=Path)
    cli.add_argument("catalogue", type=Path)
    args = cli.parse_args()
    df = pd.read_csv(args.catalogue / "upstream_catalogue.csv")
    pf = pd.read_csv(args.catalogue / "provider_first_catalogue.csv").fillna("")
    legacy = [(r.catalogue_id, minute(r.onset_utc), minute(r.onset_utc)) for r in df.itertuples()]
    override = {r.legacy_id: (r.legacy_id, minute(r.onset_low_utc), minute(r.onset_high_utc))
                for r in pf.itertuples() if r.legacy_id}
    expanded = [override.get(key, (key, lo-4 if key=="C03" else lo, hi)) for key,lo,hi in legacy]
    expanded.extend((r.id, minute(r.onset_low_utc), minute(r.onset_high_utc))
                    for r in pf.itertuples() if not r.legacy_id)
    feed = pd.read_csv(OUT / "google_incident_census.csv")
    indices = pd.read_csv(OUT / "google_index_protocol.csv").fillna("")
    assert {iid for s in indices.retained_ids for iid in s.split(";") if iid} == set(feed.id)
    google = [(r.id, minute(r.impact_low_utc), minute(r.impact_high_utc)) for r in feed.itertuples()]
    dashboard = [(r.id, minute(r.dashboard_start_utc), minute(r.dashboard_start_utc)) for r in feed.itertuples()]
    rep = args.replay
    stored = pd.read_csv(rep / "out/v2_episodes_all.csv")
    base = [minute(t) for t in stored.start]
    modes = {}
    for width in (30,60,120):
        d = rep / ("out" if width==60 else f"out_w{width}")
        th = json.loads((d / "ss2_threshold_all.json").read_text())["threshold"]["D1_hetero"]
        modes[f"main_{width}"] = extract(d, th, width)
    assert modes["main_60"] == base
    stressed = pd.concat([pd.read_csv(rep / f"out/ss2_validmax_{label}_all.csv") for label in ("V3","V3indep")])
    cutoff = sorted(stressed.D1_hetero)[int(np.ceil(.95*(len(stressed)+1)))-1]
    modes["stress_60"] = extract(rep / "out", cutoff, 60)
    rows, provenance = [], []
    for mode, onsets in modes.items():
        for e,t in enumerate(onsets):
            provenance.append(dict(configuration=mode,index=e,start_utc=(ORIGIN+pd.Timedelta(minutes=t)).isoformat()))
        for category, catalogue in [("expanded",expanded),("google_impact",google),("google_dashboard",dashboard)]:
            for radius in (0,15,30,60):
                xx = [(t-radius,t+radius) for t in onsets]
                yy = [(lo-radius,hi+radius) for _,lo,hi in catalogue]
                coarse, lower, upper, done, _, roles = audit(xx,yy,-60,120)
                verified = solve(xx,yy,-60,120)
                assert done and verified[:3]==(lower,lower,True)
                pts = np.array(onsets)[:,None]-np.array([(lo+hi)/2 for _,lo,hi in catalogue])[None,:]
                rows.append(dict(configuration=mode,catalogue=category,episodes=len(onsets),
                                 sources=len(catalogue),radius=radius,necessary=coarse,
                                 midpoint=matching((pts>=-60)&(pts<=120)),
                                 lower=lower,upper=upper,universal=sum(r=="required" for r in roles.values())))
    pd.DataFrame(rows).to_csv(OUT / "empirical.csv",index=False)
    pd.DataFrame(provenance).to_csv(OUT / "scan_onsets.csv",index=False)
    print(pd.DataFrame(rows).query("radius==30").to_string(index=False))


if __name__ == "__main__":
    main()

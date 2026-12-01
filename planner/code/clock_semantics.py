"""Exploratory November rescan with one source-verified impact timestamp."""
import argparse
import csv
import json
from pathlib import Path

import pandas as pd

from replicate import END,ORIGIN,UPSTREAM,compare,prepare,scan


def main():
    p=argparse.ArgumentParser()
    p.add_argument("inputs",type=Path)
    p.add_argument("out",type=Path)
    o=p.parse_args()
    feeds,analysis=prepare(o.inputs)
    up=analysis.loc[analysis.role.eq("upstream")].sort_values(["minute","source","key"])
    down=analysis.loc[analysis.role.eq("downstream")].copy()
    roster=[k for k in sorted(feeds.index) if k not in UPSTREAM]
    change=down.source.eq("supabase") & down.ext_id.eq("01M7XA6SG5X8V4AH2PW2SKZ9VB")
    assert int(change.sum())==1
    ledger_minute=int(down.loc[change,"minute"].iloc[0])
    narrative=pd.Timestamp("2026-11-20T18:00:00Z")
    assert ORIGIN<=narrative<END
    replace=int((narrative-ORIGIN)//pd.Timedelta(minutes=1))
    output=[]
    for scenario in ("ledger","single_impact_start"):
        sample=down.copy()
        if scenario!="ledger":
            sample.loc[change,"minute"]=replace
        z,pvals,ep,det=scan(sample,roster,347213)
        for e in ep:
            if e["start_minute"]<6*1440 and e["end_minute"]>=5*1440:
                e["start_utc"]=(ORIGIN+pd.Timedelta(minutes=e["start_minute"])).isoformat()
                e["end_utc"]=(ORIGIN+pd.Timedelta(minutes=e["end_minute"])).isoformat()
        result,_=compare(ep,up,30)
        output.append(dict(scenario=scenario,archived_minute=ledger_minute,substituted_minute=replace,
                           peak=int(z.max()),rank=float(pvals.min()),n_detected=len(det),**result,
                           nov20=[e for e in ep if "start_utc" in e]))
    (o.out/"clock_semantics.json").write_text(json.dumps(output,indent=2)+"\n")
    print(json.dumps(output,indent=2))


if __name__=="__main__":
    main()

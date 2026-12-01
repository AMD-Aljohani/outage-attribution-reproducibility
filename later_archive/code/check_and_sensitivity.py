"""Check the independent-period scan and report an exploratory severity subset."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from replicate import BINS, WEEK, compare, prepare, score


def main():
    p = argparse.ArgumentParser()
    p.add_argument("inputs", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    feeds, ledger = prepare(args.inputs)
    downstream = ledger.loc[ledger.role.eq("downstream")]
    streams = [v.minute.to_numpy()//10 for _, v in downstream.groupby("source")]
    series = [set(v.tolist()) for v in streams]
    brute = [sum(any(c in s for c in range(t, t+BINS)) for s in series)
             for t in range(2*WEEK-BINS+1)]
    assert np.array_equal(score(streams), brute)
    records = pd.read_csv(args.output/"external_records.csv")
    assert len(records) == len(ledger) and not records.duplicated(["source","key"]).any()
    observed = pd.read_csv(args.output/"external_episodes.csv")
    ep = observed.query("variant=='all_feeds' and mode=='permissive'").to_dict("records")
    source = ledger.loc[ledger.source.eq("cloudflare") & ledger.impact.isin(["major","critical"])]
    assert len(source)==4
    result = [compare(ep, source, radius)[0] for radius in (0,15,30,60,120)]
    pd.DataFrame(result).to_csv(args.output/"external_exploratory_severity.csv",index=False)
    print(f"{len(brute)} windows matched the independent brute-force count")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

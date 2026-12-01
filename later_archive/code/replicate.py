"""External-period transfer of the episode/candidate alignment."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cover import solve
from exact_alignment import audit, matching

ORIGIN = pd.Timestamp("2026-11-15T00:00:00Z")
WEEK = 7 * 144
END = ORIGIN + pd.Timedelta(days=14)
UPSTREAM = {"aws", "gcp", "azure", "cloudflare", "fastly"}
BINS = 7
SAMPLES = 4999


def prepare(root):
    feeds = pd.read_csv(root / "sources.csv", dtype=str).set_index("source")
    a = pd.read_csv(root / "events.csv", dtype=str)
    if not set(a.source) <= set(feeds.index):
        raise ValueError("Missing provider metadata")
    a["feed_kind"] = a.source.map(feeds.kind)
    a["start_utc"] = pd.to_datetime(a.started_at, utc=True, format="mixed", errors="coerce")
    maintain = a.impact.str.casefold().eq("maintenance") | a.status.str.casefold().isin(
        ["maintenance", "scheduled", "in_progress", "verifying"])
    a = a.loc[~maintain & a.start_utc.notna()].copy()
    a["key"] = a.ext_id
    rss = a.feed_kind.eq("rss") & a.thread_key.notna()
    a.loc[rss, "key"] = a.loc[rss, "thread_key"]
    a = a.sort_values(["start_utc", "source", "ext_id"]).drop_duplicates(["source", "key"])
    analysis = a[(a.start_utc >= ORIGIN) & (a.start_utc < END)].copy()
    analysis["minute"] = ((analysis.start_utc-ORIGIN) // pd.Timedelta(minutes=1)).astype(int)
    analysis["role"] = np.where(analysis.source.isin(UPSTREAM), "upstream", "downstream")
    return feeds, analysis


def score(streams):
    signal = np.zeros((len(streams), 2*WEEK), dtype=np.int16)
    for j, times in enumerate(streams):
        signal[j, np.asarray(times, dtype=int)] = 1
    cs = np.pad(signal.cumsum(1), ((0, 0), (1, 0)))
    return (cs[:, BINS:] - cs[:, :-BINS] > 0).sum(0)


def episodes(z, accepted):
    result = []
    for cell in np.flatnonzero(accepted):
        start, end = int(cell*10), int((cell+BINS)*10)
        peak = int(z[cell])
        if result and start - result[-1]["end_minute"] < 60:
            earlier = result[-1]
            earlier["end_minute"] = end
            earlier["peak"] = max(peak, earlier["peak"])
        else:
            result.append(dict(start_minute=start, end_minute=end, peak=peak))
    return result


def scan(down, roster, seed):
    streams = [down.loc[down.source.eq(f), "minute"].to_numpy() // 10 for f in roster]
    z = score(streams)
    rng = np.random.default_rng(seed)
    offsets = rng.integers(0, 2, size=(SAMPLES, len(streams))) * WEEK
    maxima = np.asarray([score([(v+o) % (2*WEEK) for v,o in zip(streams, s)]).max() for s in offsets])
    # Compute tail frequencies from the sorted max statistic, retaining ties.
    ranks = (1 + SAMPLES - np.searchsorted(np.sort(maxima), z, side="left")) / (SAMPLES+1)
    return z, ranks, episodes(z, z>=3), episodes(z, ranks<=.05)


def compare(ep, up, radius):
    x = np.asarray([r["start_minute"] for r in ep], dtype=int)
    y = up.minute.to_numpy()
    lo, exact, hi, complete, _, roles = audit(
        [(int(t-radius), int(t+radius)) for t in x],
        [(int(t-radius), int(t+radius)) for t in y], -60, 120,
    )
    optimum = solve([(int(t-radius), int(t+radius)) for t in x],
                    [(int(t-radius), int(t+radius)) for t in y], -60, 120)
    assert complete and optimum[:3] == (exact, exact, True)
    lag = x[:, None] - y[None, :]
    middle = matching((lag >= -60) & (lag <= 120))
    return (dict(radius_min=radius, episodes=len(x), upstream=len(y), necessary=lo,
                 midpoint=middle, sharp_lower=exact, sharp_upper=hi,
                 universal_pairs=sum(v == "required" for v in roles.values())), roles)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("inputs", type=Path)
    p.add_argument("output", type=Path)
    opt = p.parse_args()
    opt.output.mkdir(parents=True, exist_ok=True)
    feeds, analysis = prepare(opt.inputs)
    numerics, records, edge_rows, scans = [], [], [], []
    for variant in ("all_feeds", "without_rss"):
        rows = analysis if variant == "all_feeds" else analysis[analysis.feed_kind.ne("rss")]
        roster = feeds.index if variant == "all_feeds" else feeds.index[feeds.kind.ne("rss")]
        roster = [v for v in sorted(roster) if v not in UPSTREAM]
        down = rows.loc[rows.role.eq("downstream")]
        up = rows.loc[rows.role.eq("upstream")].sort_values(["minute", "source", "key"])
        z, rank, permissive, detected = scan(down, roster, 347213)
        scans.append(dict(variant=variant, roster=len(roster), downstream_records=len(down),
                          downstream_reporting_feeds=down.source.nunique(), upstream_records=len(up),
                          upstream_reporting_feeds=up.source.nunique(), observed_max=int(z.max()),
                          rank=float(rank.min()), permissive=len(permissive), detected=len(detected)))
        for mode, ep in [("detected", detected), ("permissive", permissive)]:
            records.extend(dict(variant=variant, mode=mode, episode=i, **row) for i,row in enumerate(ep))
            for radius in (0, 15, 30, 60, 120):
                result, roles = compare(ep, up, radius)
                numerics.append(dict(variant=variant, mode=mode, **result))
                for (i,j), role in roles.items():
                    row = up.iloc[j]
                    edge_rows.append(dict(variant=variant, mode=mode, radius_min=radius,
                                          episode=i, source=row.source, source_key=row.key, role=role))
    cols = ["source", "ext_id", "key", "feed_kind", "start_utc", "role", "url"]
    analysis.loc[:,cols].to_csv(opt.output / "external_records.csv",index=False)
    pd.DataFrame(records,columns=["variant","mode","episode","start_minute","end_minute","peak"]).to_csv(
        opt.output / "external_episodes.csv",index=False)
    pd.DataFrame(numerics).to_csv(opt.output / "external_alignment.csv",index=False)
    pd.DataFrame(edge_rows,columns=["variant","mode","radius_min","episode","source","source_key","role"]).to_csv(
        opt.output / "external_roles.csv",index=False)
    (opt.output / "external_scan.json").write_text(json.dumps(scans,indent=2)+"\n")
    print(json.dumps(scans,indent=2))
    print(pd.DataFrame(numerics).to_string(index=False))


if __name__ == "__main__":
    main()

"""Count source mentions for the January 22 competing-candidate episode."""
import argparse
import json
import re
from pathlib import Path

import pandas as pd

CUES = {
    "microsoft": re.compile(r"\b(?:azure|microsoft|m365|office 365|outlook|front door|afd)\b", re.I),
    "microsoft_ticket": re.compile(r"\bMO1221364\b", re.I),
    "cloudflare": re.compile(r"\bcloudflare\b", re.I),
    "miami": re.compile(r"\bmiami\b", re.I),
    "route_leak": re.compile(r"\broute leak\b", re.I),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("replay", type=Path)
    args = parser.parse_args()
    incidents = pd.read_pickle(args.replay / "out/ss2_inc_all.pkl")
    episodes = pd.read_pickle(args.replay / "out/ss2_episodes_all.pkl")
    start = pd.Timestamp("2026-01-22 20:10", tz="UTC")
    bounds = episodes.loc[episodes.t0 == start, ["t0", "t1"]]
    assert len(bounds) == 1
    end = bounds.t1.iloc[0]
    selected = incidents[(incidents.start >= start) & (incidents.start < end)]
    histories = {}
    results = {key: set() for key in CUES}
    for row in selected.itertuples():
        if row.slug not in histories:
            path = args.archive / "history" / f"{row.slug}.json"
            histories[row.slug] = json.loads(path.read_bytes())["incidents"]
        post = histories[row.slug][row.id]
        text = " ".join(post.get(k) or "" for k in ("title", "body"))
        for key, cue in CUES.items():
            if cue.search(text):
                results[key].add(row.family)
    print(json.dumps({"begin": start.isoformat(), "end": end.isoformat(),
                      "incident_records": len(selected), "families": selected.family.nunique(),
                      **{key: len(families) for key, families in results.items()},
                      "both_provider_names": len(results["microsoft"] & results["cloudflare"])}, indent=2))


if __name__ == "__main__":
    main()

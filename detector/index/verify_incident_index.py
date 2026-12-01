"""Compare the independently exported metadata index to the replay's raw input."""
import argparse
from pathlib import Path

import pandas as pd


def timestamps(column):
    return pd.to_datetime(column, format="mixed", utc=True).fillna(pd.Timestamp(0, tz="UTC")).array


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("index", type=Path)
    parser.add_argument("replay_pickle", type=Path)
    args = parser.parse_args()
    a = pd.read_csv(args.index, dtype={"source_id": str})
    b = pd.read_pickle(args.replay_pickle)
    assert len(a) == len(b)
    assert set(zip(a.slug, a.source_id, a.family)) == set(zip(b.slug, b.id, b.family))
    a = a.set_index(["slug", "source_id"]).sort_index()
    b = b.set_index(["slug", "id"]).sort_index()
    assert (timestamps(a.reported_start_utc) == timestamps(b.start)).all()
    assert (timestamps(a.resolved_utc) == timestamps(b.resolved)).all()
    assert (a.resolved_inferred.astype(bool).values == b.res_inferred.values).all()
    assert (a.impact.fillna("").values == b.impact.fillna("").values).all()
    print(f"Incident keys, family, timestamps, impact and resolution provenance match for all {len(a):,} records.")


if __name__ == "__main__":
    main()

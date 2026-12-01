"""Replay a deterministic spread of original seeds from every published scan simulation."""
import argparse
import importlib
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("replay_out", type=Path)
    p.add_argument("result", type=Path)
    args = p.parse_args()
    sys.path.insert(0, str(ROOT / "code"))
    report = {}
    for subset, window, grid in [
        ("all", 60, [
            ("ss2_calib_all", "V1", 100000),
            ("ss2_calib2_all", "V1", 400000),
            ("ss2_validmax_V1_all", "V1", 210000),
            ("ss2_validmax_V2_all", "V2", 220000),
            ("ss2_validmax_V3_all", "V3", 230000),
            ("ss2_validmax_V3indep_all", "V3", 730000),
            ("ss2_powerstats_all", "V1", 300000),
            ("ss2_powerstats_V3_all", "V3", 600000),
        ]),
        ("hc", 60, [("ss2_calib_hc", "V1", 100000)]),
        ("all", 30, [("ss2_calib_all", "V1", 100000)]),
        ("all", 120, [("ss2_calib_all", "V1", 100000)]),
    ]:
        os.environ["OUT"] = str(args.replay_out.resolve())
        os.environ["W_MIN"] = str(window)
        sys.argv = [__file__, "calib", "0", subset]
        if "shockscan2" in sys.modules:
            scan = importlib.reload(sys.modules["shockscan2"])
        else:
            scan = importlib.import_module("shockscan2")
        scan.FIT_OBS = scan.fit(scan.OBS)
        with Pool(3) as pool:
            for case, scenario, seed in grid:
                stored_dir = ROOT / "results"
                if window != 60:
                    stored_dir /= f"out_w{window}"
                data = pd.read_csv(stored_dir / f"{case}.csv")
                if "powerstats" in case:
                    indices, inputs = [], []
                    for cell, ((k, d), group) in enumerate(data.groupby(["k", "d"], sort=False)):
                        for i in (0, len(group) - 1):
                            indices.append(group.index[i])
                            inputs.append((seed + 1000 * cell + i, k, d, scenario))
                    actual = pool.map(scan._power, inputs)
                else:
                    indices = [0, len(data) // 3, (2 * len(data)) // 3, len(data) - 1]
                    actual = pool.map(scan._null_max, [(seed + i, scenario) for i in indices])
                fields = [d for d in scan.DET if d in data.columns]
                observed = pd.DataFrame(actual)[fields].to_numpy()
                expected = data.loc[indices, fields].to_numpy()
                diff = float(np.max(np.abs(observed - expected)))
                report[f"{case}_{window}"] = dict(rows=len(indices), fields=len(fields), max_abs_diff=diff)
                print(case, window, len(indices), diff, flush=True)
    args.result.write_text(json.dumps(report, indent=2) + "\n")
    assert all(r["max_abs_diff"] < 1e-9 for r in report.values())


if __name__ == "__main__":
    main()

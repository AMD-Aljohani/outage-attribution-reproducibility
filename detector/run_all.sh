#!/usr/bin/env bash
# Full reproduction (CPU, ~4 h on 2 cores): fetch data -> windows -> calibration -> validation -> power -> episodes -> analyses -> numbers/figures -> checks
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"; W="$ROOT/work"; mkdir -p "$W/out" "$W/paper/figs"; cd "$W"
[ -d data/vendor-status-watch/history ] || "$ROOT/data/fetch_data.sh" "$W/data/vendor-status-watch"
 python3 "$ROOT/data/verify_snapshot.py" "$W/data/vendor-status-watch"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 MPLBACKEND=Agg PYTHONHASHSEED=0
export HIST="$W/data/vendor-status-watch/history" OUT="$W/out" PAPER="$W/paper" FIGS="$W/paper/figs"
python3 "$ROOT/code/load.py"
cp "$ROOT/results/attribution_validation.csv" out/
S="$ROOT/code/shockscan2.py"
python3 $S calib 1000 all; python3 $S calib2 1000 all
python3 $S validate 1000 all 50 V1; python3 $S validate 1000 all 50 V2; python3 $S validate 1000 all 50 V3; SEEDOFF=500000 VTAG=V3indep python3 $S validate 1000 all 50 V3
python3 $S power 100 all; python3 $S powerV3 100 all; python3 $S observe 0 all
MERGE_GAP=60 python3 "$ROOT/code/analysis2.py" all
python3 "$ROOT/code/recur3.py"; python3 "$ROOT/code/predict3.py"; TRIG_Q=0.999 PTAG=_q999 python3 "$ROOT/code/predict3.py"
python3 $S calib 500 hc; python3 $S observe 0 hc
for w in 30 120; do mkdir -p "$W/out_w$w"; ln -sf "$W/out/incidents.pkl" "$W/out_w$w/"; ln -sf "$W/out/vendors.pkl" "$W/out_w$w/"
  OUT="$W/out_w$w" W_MIN=$w python3 $S calib 500 all; OUT="$W/out_w$w" W_MIN=$w python3 $S observe 0 all; done
[ -d "$W/data/vendor-status-watch-first/history" ] || "$ROOT/data/fetch_first_snapshot.sh" "$W/data/vendor-status-watch-first"
python3 "$ROOT/code/archive_audit.py" "$W/data/vendor-status-watch-first" "$W/data/vendor-status-watch" "$ROOT/data/pinned_commit_dates.txt"
python3 "$ROOT/code/mechanisms.py" > /dev/null; python3 "$ROOT/code/make_numbers.py"; python3 "$ROOT/code/figs2.py"; python3 "$ROOT/code/graphical_abstract.py"
python3 "$ROOT/code/check_numbers.py" "$ROOT/reference" "$W/paper"

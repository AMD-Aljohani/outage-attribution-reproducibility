#!/usr/bin/env bash
# Fast verification (~20 min): re-derives windows, episodes, all analyses, numbers and figures from the fetched data,
# re-using the seeded calibration/validation/power statistics shipped in results/ (regenerate those with run_all.sh).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"; W="${1:-$ROOT/verify}"; mkdir -p "$W/out" "$W/paper/figs"; cd "$W"
[ -d data/vendor-status-watch/history ] || "$ROOT/data/fetch_data.sh" "$W/data/vendor-status-watch"
 python3 "$ROOT/data/verify_snapshot.py" "$W/data/vendor-status-watch"
export HIST="$W/data/vendor-status-watch/history" OUT="$W/out" PAPER="$W/paper" FIGS="$W/paper/figs"
python3 "$ROOT/code/load.py"
cp "$ROOT/results/attribution_validation.csv" out/
cp "$ROOT"/results/ss2_*.csv "$ROOT"/results/ss2_calib_all.json out/
S="$ROOT/code/shockscan2.py"
python3 $S observe 0 all > /dev/null; python3 $S observe 0 hc > /dev/null
for w in 30 120; do mkdir -p out_w$w; ln -sf "$W/out/incidents.pkl" out_w$w/; ln -sf "$W/out/vendors.pkl" out_w$w/
  cp "$ROOT/results/out_w$w/ss2_calib_all.csv" out_w$w/; OUT="$W/out_w$w" W_MIN=$w python3 $S observe 0 all > /dev/null; done
cp "$ROOT/results/attribution_validation.csv" "$ROOT/results/v3_archive_audit.json" out/
MERGE_GAP=60 python3 "$ROOT/code/analysis2.py" all > out/analysis_log.txt 2>&1
python3 "$ROOT/code/recur3.py" > /dev/null 2>&1; python3 "$ROOT/code/predict3.py" > /dev/null 2>&1; TRIG_Q=0.999 PTAG=_q999 python3 "$ROOT/code/predict3.py" > /dev/null 2>&1
python3 "$ROOT/code/mechanisms.py" > /dev/null; python3 "$ROOT/code/make_numbers.py" > /dev/null; python3 "$ROOT/code/figs2.py"; python3 "$ROOT/code/graphical_abstract.py" > /dev/null
python3 "$ROOT/code/check_numbers.py" "$ROOT/reference" "$W/paper"

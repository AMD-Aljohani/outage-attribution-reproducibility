#!/usr/bin/env bash
# Run from any directory. Optional arguments are extracted frozen and initial archives.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 MPLBACKEND=Agg PYTHONHASHSEED=0
if [ "$#" -gt 2 ]; then echo 'Usage: bash replay_R4.sh [frozen-archive] [first-archive]'; exit 2; fi
bash "$ROOT/replay_local.sh" "${@:1:1}"
W="${JNSM_REPLAY_DIR:-$ROOT/local_replay}"
FIRST="$W/data/vendor-status-watch-first"
if [ "$#" -eq 2 ]; then
    FIRST="$(realpath "$2")"
elif [ ! -d "$FIRST/history" ]; then
    bash "$ROOT/data/fetch_first_snapshot.sh" "$FIRST"
fi
python3 "$ROOT/data/verify_snapshot.py" "$FIRST" --manifest "$ROOT/data/MANIFEST_first_history.sha256"
OUT="$W/out" python3 "$ROOT/code/archive_audit.py" "$FIRST" "$W/data/vendor-status-watch" "$ROOT/data/pinned_commit_dates.txt"
cmp "$W/out/v3_archive_audit.json" "$ROOT/results/v3_archive_audit.json"
mkdir -p "$W/index"
python3 "$ROOT/index/build_incident_index.py" "$W/data/vendor-status-watch" "$W/index"
python3 "$ROOT/index/verify_incident_index.py" "$W/index/incidents.csv.gz" "$W/out/ss2_inc_all.pkl"
python3 "$ROOT/index/run_audit.py" "$W/out/v2_episodes_all.csv" "$W/index"
python3 "$ROOT/index/conditional_reference.py" "$W/index"
for file in family_windows.csv incidents.csv.gz lineage.json sharp_bounds.csv edge_roles.csv leave_one_source_out.csv competing_source_grid.csv conditional_reference.csv; do
    cmp "$W/index/$file" "$ROOT/index/output/$file"
done
printf '%s\n' 'Incident-index replay and artefact byte checks passed.'

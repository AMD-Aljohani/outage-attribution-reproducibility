#!/usr/bin/env bash
# Full CPU replay of the association study and its verification suites.
# Usage: bash replay.sh ARCHIVE_ROOT [WORK_DIR]
#   ARCHIVE_ROOT: Vendor Status Watch checked out at d43c5dfbfd8ba9f7d76ed58a20180eb411bc3f41
#   (git clone https://github.com/APVentureEngine/vendor-status-watch && git checkout d43c5df...).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
if [ "$#" -lt 1 ]; then echo "Usage: bash replay.sh ARCHIVE_ROOT [WORK_DIR]"; exit 2; fi
ARCH="$(cd "$1" && pwd)"
W="$(realpath -m "${2:-$ROOT/replay_work}")"
mkdir -p "$W"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONHASHSEED=0 MPLBACKEND=Agg
A="$ROOT/association/code"

echo "== 1. Archive digests and detector replay (stored calibration samples reused)"
JNSM_REPLAY_DIR="$W/detector" bash "$ROOT/detector/replay_local.sh" "$ARCH"

echo "== 2. Evidence features and association study"
python3 -I "$A/evidence_extract.py" "$ARCH/history" "$W/detector/out" "$W/association"
python3 -I "$A/catalogue.py" "$W/association/catalogue.csv"
python3 -I "$A/association_study.py" "$W/association" "$W/detector/out" "$W/association" "$ARCH/history" "$ROOT/association/inputs/triggers_q999.csv"
for f in catalogue.csv clusters.csv episodes_merged.csv episode_members.csv events_text.csv delays.csv methods.csv \
         agreement.csv benchmark_pairs.csv sensitivity.csv omission.csv density.csv; do
  cmp "$W/association/$f" "$ROOT/association/output/$f"
done
echo "association outputs identical to the shipped artefact"

echo "== 3. Numbers, tables and figures"
python3 -I "$A/figures.py" "$W/association" "$W/figs" "$ARCH/history" >/dev/null
python3 -I "$A/make_numbers.py" "$W/association" "$W/numbers_study.tex" >/dev/null
cmp "$W/numbers_study.tex" "$ROOT/reference_outputs/numbers_study.tex"
python3 -I "$A/make_tables.py" "$W/association" "$W/tables" >/dev/null
for t in tab_clusters.tex tab_events.tex tab_sensitivity.tex tab_pairs.tex supp_catalogue.tex; do cmp "$W/tables/$t" "$ROOT/reference_outputs/tables/$t"; done
echo "every manuscript number and generated table regenerated exactly"

echo "== 4. Independent checks"
python3 -I "$A/verify_study.py" "$W/association" "$W/detector/out" "$ROOT/reference_outputs" "$ARCH/history" "$ROOT/association/inputs/triggers_q999.csv"

echo "== 5. Timing-certificate verification suite"
bash "$ROOT/certificates/replay.sh" "$W/certificates"

echo "== 6. Conditional evidence-planner suite (oracle and certificate checks; the ledger step needs network access)"
mkdir -p "$W/planner"
python3 "$ROOT/planner/code/verify.py"
python3 "$ROOT/planner/code/field_cases.py" "$ROOT/planner/inputs/certified_witnesses.json" "$W/planner" >/dev/null
python3 "$ROOT/planner/code/check_field_certificates.py" "$W/planner/evidence_certificates.json"
python3 "$ROOT/planner/code/verify_field_independent.py" "$W/planner/evidence_certificates.json"

echo "ALL REPLAY STEPS PASSED"

#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
if [ "$#" -eq 0 ]; then set -- "$here/r7_replay"; fi
work="$(realpath -m "$1")"
mkdir -p "$work"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 "$here/code/verify.py"
python3 "$here/code/verify_evidence.py"
python3 "$here/code/archives.py" "$here/inputs/original" "$here/inputs/later" "$work"
python3 "$here/code/check_witnesses.py" "$work/certified_witnesses.json"
for f in archive_roles.csv candidate_groups.csv; do
    cmp "$work/$f" "$here/output/$f"
done

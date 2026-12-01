#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
if [ "$#" -eq 0 ]; then set -- "$here/r8_replay"; fi
work="$(realpath -m "$1")"
mkdir -p "$work/output" "$work/ledger"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 "$here/code/verify.py"
python3 "$here/code/field_cases.py" "$here/inputs/certified_witnesses.json" "$work/output"
python3 "$here/code/check_field_certificates.py" "$work/output/evidence_certificates.json"
python3 "$here/code/verify_field_independent.py" "$work/output/evidence_certificates.json"
base='https://huggingface.co/datasets/Lilambd/world-outages-ledger/resolve/16602d340bd487efb175ab5e5f1a99d68d283fd8/data'
for name in events sources; do
  if [ ! -f "$work/ledger/$name.csv" ]; then
    tmp="$(mktemp "$work/ledger/.download.XXXXXX")"
    curl -fsSL --retry 2 "$base/$name.csv" -o "$tmp"
    mv "$tmp" "$work/ledger/$name.csv"
  fi
done
(cd "$work/ledger" && sha256sum -c "$here/inputs/ledger_sha256.txt")
python3 "$here/code/clock_semantics.py" "$work/ledger" "$work/output"
python3 "$here/code/compare_replay.py" "$here/output" "$work/output"

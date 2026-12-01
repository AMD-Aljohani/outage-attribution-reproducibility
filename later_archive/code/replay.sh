#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
if [ "$#" -eq 0 ]; then set -- later_replay; fi
work="$(realpath -m "$1")"
base='https://huggingface.co/datasets/Lilambd/world-outages-ledger/resolve/16602d340bd487efb175ab5e5f1a99d68d283fd8/data'
mkdir -p "$work/input" "$work/output"
for name in events sources; do
    if [ ! -f "$work/input/$name.csv" ]; then
        tmp="$(mktemp "$work/input/.download.XXXXXX")"
        curl -fsSL --retry 2 "$base/$name.csv" -o "$tmp"
        mv "$tmp" "$work/input/$name.csv"
    fi
done
(cd "$work/input" && sha256sum -c "$here/source_checksums.txt")
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 "$here/replicate.py" "$work/input" "$work/output"
python3 "$here/check_and_sensitivity.py" "$work/input" "$work/output"
for file in external_records.csv external_episodes.csv external_alignment.csv external_roles.csv external_scan.json external_exploratory_severity.csv; do
    cmp "$work/output/$file" "$here/../output/$file"
done
echo 'Replication outputs matched byte for byte.'

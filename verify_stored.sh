#!/usr/bin/env bash
# Verify stored external results without a network download or manuscript.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
W="$(mktemp -d)"
trap 'rm -rf "$W"' EXIT
export PYTHONDONTWRITEBYTECODE=1
ln -s "$ROOT/external/output" "$W/external"
cp "$ROOT/external/protocol/"PROTOCOL_frozen.json "$ROOT/external/protocol/"PROTOCOL_addendum.txt "$ROOT/external/protocol/"PROTOCOL_frozen.sha256 "$W/"
python3 "$ROOT/external/code/tests/test_external_leakage.py" "$W/PROTOCOL_frozen.json"
python3 -I "$ROOT/external/code/verify_external.py" "$W" "$ROOT/reference_outputs"

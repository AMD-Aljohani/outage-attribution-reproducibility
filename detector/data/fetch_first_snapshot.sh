#!/usr/bin/env bash
# Acquire the frozen initial backfill and verify history and licence bytes.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
DEST="$(realpath -m "${1:-vendor-status-watch-first}")"
FIRST=b768f925a161f4de230f0eb611e8dd6230d9a091
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
curl -fL --retry 2 "https://codeload.github.com/APVentureEngine/vendor-status-watch/zip/$FIRST" -o "$WORK/first.zip"
unzip -q "$WORK/first.zip" -d "$WORK"
SRC="$WORK/vendor-status-watch-$FIRST"
python3 "$ROOT/verify_snapshot.py" "$SRC" --manifest "$ROOT/MANIFEST_first_history.sha256"
mkdir -p "$(dirname "$DEST")"
test ! -e "$DEST"
mv "$SRC" "$DEST"
cp "$ROOT/pinned_commit_dates.txt" "$(dirname "$DEST")/commit_dates.txt"

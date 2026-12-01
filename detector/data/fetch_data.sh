#!/usr/bin/env bash
# Fetch the frozen archive and verify its history set and licence before use.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
DEST="$(realpath -m "${1:-vendor-status-watch}")"
SHA=d43c5dfbfd8ba9f7d76ed58a20180eb411bc3f41
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
curl -fL --retry 2 "https://codeload.github.com/APVentureEngine/vendor-status-watch/zip/$SHA" -o "$TMP/frozen.zip"
unzip -q "$TMP/frozen.zip" -d "$TMP"
SOURCE="$TMP/vendor-status-watch-$SHA"
python3 "$ROOT/verify_snapshot.py" "$SOURCE"
mkdir -p "$(dirname "$DEST")"
test ! -e "$DEST"
mv "$SOURCE" "$DEST"

#!/usr/bin/env bash
# CPU-only, fail closed. Run in Python environment with requirements.txt installed.
# Usage: bash replay_local.sh [absolute path to already downloaded archive root]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
WORK="${JNSM_REPLAY_DIR:-$ROOT/local_replay}"
mkdir -p "$WORK/data"; WORK="$(cd "$WORK" && pwd)"
exec > >(tee "$WORK/replay.log") 2>&1
printf 'Started (UTC): '; date -u
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 PYTHONHASHSEED=0 MPLBACKEND=Agg
python3 - <<'PY'
import importlib.metadata as m,sys
print('Python:',sys.version)
for p in ['numpy','pandas','scipy','scikit-learn','matplotlib']: print(p,m.version(p))
PY
DEST="$WORK/data/vendor-status-watch"
if [ "$#" -gt 1 ]; then echo 'Usage: bash replay_local.sh [archive-root]'; exit 2; fi
if [ "$#" -eq 1 ]; then
  SRC="$(cd "$1" && pwd)"
  python3 "$ROOT/data/verify_snapshot.py" "$SRC" --output "$WORK/source_integrity.json"
  if [ "$SRC" != "$DEST" ]; then
    if [ -L "$DEST" ] && [ "$(realpath "$DEST")" = "$SRC" ]; then
      :
    elif [ -e "$DEST" ] || [ -L "$DEST" ]; then
      echo "Existing replay snapshot at $DEST; refusing to overwrite. Remove or rename it manually first."; exit 2
    else
      ln -s "$SRC" "$DEST"
    fi
  fi
elif [ ! -d "$DEST/history" ]; then
  bash "$ROOT/data/fetch_data.sh" "$DEST"
fi
python3 "$ROOT/data/verify_snapshot.py" "$DEST" --output "$WORK/source_integrity.json"
bash "$ROOT/verify_deterministic.sh" "$WORK"
printf 'RAW REPLAY PASSED (stored calibration and archive-audit outputs reused) UTC: '; date -u

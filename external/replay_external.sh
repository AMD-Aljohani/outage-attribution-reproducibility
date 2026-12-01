#!/usr/bin/env bash
# Re-collect the external feeds at the pinned commits and regenerate every external number, table and figure.
# Usage: bash replay_external.sh WORKDIR   (needs git, python3 with pandas, numpy, scipy, matplotlib)
# Set FEEDS_DIR to reuse an existing collection (incidents.pkl, updates.pkl, aws.pkl) and skip cloning.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); W=${1:?workdir}; mkdir -p "$W/out/external" "$W/out/dev_fullfeed" "$W/paper/tables" "$W/paper/figs"
cp "$HERE/protocol/PROTOCOL_frozen.json" "$HERE/protocol/PROTOCOL_addendum.txt" "$HERE/protocol/PROTOCOL_frozen.sha256" "$W/out/"
C="$HERE/code"; P="$W/out/PROTOCOL_frozen.json"
python3 "$C/tests/test_external_leakage.py" "$P"
if [ -z "${FEEDS_DIR:-}" ]; then
  mkdir -p "$W/ext" "$W/out/feeds"
  while read -r name commit _; do
    repo=${name%/}; repo=${repo%.git}
    case "$repo" in slack|vultr) continue;; esac
    [ -d "$W/ext/$repo.git" ] || git clone -q --bare "https://github.com/outages/$repo-outages" "$W/ext/$repo.git"
    git -C "$W/ext/$repo.git" branch -f pin "$commit"; git -C "$W/ext/$repo.git" symbolic-ref HEAD refs/heads/pin
  done < "$HERE/protocol/repo_commits.txt"
  python3 -I "$C/collect_feeds.py" "$W/ext" "$W/out/feeds"
  python3 -I "$C/collect_feeds.py" "$W/ext" "$W/out/feeds" aws
  FEEDS_DIR="$W/out/feeds"
fi
cd "$W"
python3 -I "$C/external_eval.py" "$FEEDS_DIR" "$P" out/external
python3 -c "import pandas as pd; pd.read_pickle('out/external/decisions.pkl').to_csv('out/external/decisions.csv', index=False)"
python3 -I "$C/external_metrics.py" out/external
python3 -I "$C/external_extra.py" out/external
python3 -I "$C/external_specificity.py" "$FEEDS_DIR" "$P" out/external
python3 -I "$C/external_stress.py" "$FEEDS_DIR" "$P" out/external > out/external/stress.log
python3 "$C/external_tiers.py" "$FEEDS_DIR" > out/external/tiers.log
python3 -I "$C/external_corrections.py" "$FEEDS_DIR" "$P" out/external "$HERE/output/before_correction" > out/external/corrections.log
python3 -I "$C/dev_fullfeed.py" "$HERE/../association/code" "$HERE/../association/output" out/external out/dev_fullfeed
python3 -I "$C/fig_external.py" out/external paper/figs/fig_external_rc.pdf
python3 -I "$C/make_numbers_external.py" out paper
python3 -I "$C/verify_external.py" out paper

"""Stability audit of the vendor-status-watch archive.

Compares the archive's first snapshot (commit b768f925, 4 Sep 2026, i.e. the backfill at first contact) with the
frozen snapshot used in the paper (commit d43c5df, 24 Sep 2026), page by page:
  * vanished: incidents in the first snapshot, still inside the 400-day horizon, missing from the frozen snapshot;
  * edited: incidents whose impact or creation time changed between the snapshots;
  * late: incidents first seen after the first snapshot whose creation time is more than 1 day before they were
    first seen (retroactively created or back-dated entries).
Polling continuity is taken from the commit log. Usage: archive_audit.py FIRST_DIR FROZEN_DIR [COMMIT_DATES_FILE]
Writes $OUT/v3_archive_audit.json. Deterministic."""
import os, sys, json, glob
import pandas as pd

OUT = os.environ.get('OUT', 'out')
first, frozen = sys.argv[1], sys.argv[2]
ts = lambda x: pd.to_datetime(x, utc=True, errors='coerce')
def load(d):
    return {os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob(f'{d}/history/*.json')}
A, B = load(first), load(frozen)
common = sorted(set(A) & set(B))
first_t = max(ts(h.get('last_checked')) for h in A.values() if h.get('last_checked'))
last_t = max(ts(h.get('last_checked')) for h in B.values() if h.get('last_checked'))
horizon = last_t - pd.Timedelta(days=400)
n_first = vanished = edited_imp = edited_t = late = n_new = 0
for s in common:
    ia, ib = A[s].get('incidents', {}), B[s].get('incidents', {})
    for k, r in ia.items():
        st = ts(r.get('started_at'))
        if st is pd.NaT or st < horizon or r.get('impact') == 'maintenance':
            continue
        n_first += 1
        if k not in ib:
            vanished += 1; continue
        if (ib[k].get('impact') or '') != (r.get('impact') or ''): edited_imp += 1
        if ts(ib[k].get('started_at')) != st: edited_t += 1
    for k, r in ib.items():
        if k in ia: continue
        fs, st = ts(r.get('first_seen')), ts(r.get('started_at'))
        if fs is pd.NaT or st is pd.NaT or r.get('impact') == 'maintenance': continue
        n_new += 1
        if fs - st > pd.Timedelta(days=1): late += 1
res = dict(pages_first=len(A), pages_frozen=len(B), pages_common=len(common),
           first_snapshot=str(first_t), frozen_snapshot=str(last_t),
           incidents_first=n_first, vanished=vanished, impact_edited=edited_imp, start_edited=edited_t,
           new_after_first=n_new, new_late_over_1d=late)
if len(sys.argv) > 3:
    d = pd.to_datetime(pd.Series(open(sys.argv[3]).read().split()), utc=True).dt.floor('D')
    days = pd.date_range(d.min(), d.max(), freq='D', tz='UTC')
    res.update(poll_days=int(d.nunique()), span_days=len(days), max_gap_days=int((d.drop_duplicates().sort_values().diff().dt.days.max())))
json.dump(res, open(f'{OUT}/v3_archive_audit.json', 'w'), indent=1); print(json.dumps(res, indent=1))

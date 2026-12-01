"""Load vendor-status-watch histories into a clean incident table (frozen commit d43c5df)."""
import json, glob, re, sys, os
from datetime import datetime, timezone, timedelta
import pandas as pd

SRC = sys.argv[1] if len(sys.argv) > 1 else os.environ.get('HIST', '/home/claude/research/ext/vendor-status-watch/history')
UP = {'aws': r'\b(aws|amazon web services|us-east-1|amazon)\b', 'azure': r'\b(azure|microsoft cloud)\b',
      'gcp': r'\b(gcp|google cloud)\b', 'cloudflare': r'\bcloudflare\b',
      'generic': r'(upstream|third[- ]party|provider|vendor|hosting partner|cloud partner)'}

def ts(s):
    if not s or not s[:4].isdigit(): return None
    return datetime.fromisoformat(s.replace('Z', '+00:00')).astimezone(timezone.utc)

def family(url, slug):
    h = re.sub(r'^https?://', '', url or '').split('/')[0].lower()
    parts = h.split('.')
    if len(parts) >= 3 and parts[-2] in ('co', 'com', 'net', 'org') and len(parts[-1]) == 2:
        base = '.'.join(parts[-3:])
    else:
        base = '.'.join(parts[-2:])
    generic = {'statuspage.io', 'instatus.com', 'status.io', 'betteruptime.com', 'betterstack.com', 'incident.io', 'atlassian.net'}
    return slug if base in generic or not base else base

rows, vend = [], []
for f in sorted(glob.glob(SRC + '/*.json')):
    d = json.load(open(f))
    inc = d.get('incidents') or {}
    fw, lc = ts(d.get('first_watched')), ts(d.get('last_checked'))
    fam = family(d.get('status_url'), d['slug'])
    back = [v for v in inc.values() if ts(v.get('first_seen')) and fw and ts(v['first_seen']) <= fw + timedelta(hours=12)]
    vend.append(dict(slug=d['slug'], vendor=d['vendor'], platform=d['platform'], family=fam, first_watched=fw,
                     last_checked=lc, n_inc=len(inc), n_backfill=len(back)))
    for k, v in inc.items():
        st = ts(v.get('started_at'))
        if st is None: continue
        maint = (v.get('impact') == 'maintenance') or (v.get('state') in ('maintenance', 'scheduled', 'in_progress'))
        txt = ((v.get('title') or '') + ' ' + (v.get('body') or '')).lower()
        r = dict(slug=d['slug'], family=fam, id=k, start=st, resolved=ts(v.get('resolved_at')),
                 res_inferred=bool(v.get('resolved_inferred')), impact=v.get('impact'), state=v.get('state'),
                 maint=maint, title=v.get('title') or '')
        for u, p in UP.items(): r['m_' + u] = bool(re.search(p, txt))
        rows.append(r)
I = pd.DataFrame(rows); V = pd.DataFrame(vend)
I.to_pickle(os.environ.get('OUT', 'out') + '/incidents.pkl'); V.to_pickle(os.environ.get('OUT', 'out') + '/vendors.pkl')
print(len(I), I.maint.sum(), len(V), V.family.nunique(), V.platform.value_counts().to_dict())
print('backfill-capped (>=48):', (V.n_backfill >= 48).sum())

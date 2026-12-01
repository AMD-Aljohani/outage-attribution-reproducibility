"""Recurrence analysis: confirmed-only confirmatory family (Holm), uncorrected Mantel-Haenszel odds ratios (no clipping),
stratification sensitivity (quintiles/deciles/20-tiles/rate x disclosure-severity), vendor bootstrap, leave-one-episode-out;
attribution evidence tiers."""
import pandas as pd, numpy as np, json, os, warnings
from episode_match import match_episode
warnings.filterwarnings('ignore')
OUT = os.environ.get('OUT', 'out'); rng = np.random.default_rng(7)
E0 = pd.read_pickle(f'{OUT}/ss2_episodes_all.pkl').sort_values('t0').reset_index(drop=True); rows = []
for _, r in E0.iterrows():
    if rows and r.t0 - rows[-1]['t1'] < pd.Timedelta(minutes=60): rows[-1]['t1'] = max(rows[-1]['t1'], r.t1)
    else: rows.append(r.to_dict())
E = pd.DataFrame(rows); F = pd.read_pickle(f'{OUT}/ss2_families_all.pkl'); I = pd.read_pickle(f'{OUT}/ss2_inc_all.pkl')
fams = list(F.index); nF = len(fams)
obs = np.array([[(F.begin[f] <= a) and (F.end[f] >= b) for f in fams] for a, b in zip(E.t0, E.t1)])
M = np.array([[f in set(I.family[(I.start >= a) & (I.start < b)]) for f in fams] for a, b in zip(E.t0, E.t1)])
rate = np.log(F.n.values / ((F.end - F.begin).dt.total_seconds() / 3600).values + 1e-6)
sev = I.assign(s=I.impact.isin(['major', 'critical'])).groupby('family').s.mean().reindex(fams).fillna(0).values
# ---- documented scope and evidence tiers (independent documentation, see attribution_validation.csv)
TIER = {0: ('Cloudflare/AWS', 'interconnect', 'provider report', '16:27'), 1: ('AWS', 'us-east-1', 'provider report', '06:48'),
        2: ('Microsoft', 'Front Door', 'provider report', '15:45'), 3: ('Cloudflare', 'global edge', 'provider report', '11:20'),
        4: ('Cloudflare', 'global edge', 'provider report', '08:47'), 5: (None, None, 'none', None),
        6: ('Microsoft', 'Microsoft 365', 'provider status via press', '18:55'), 7: ('AWS', 'me-central-1', 'provider status via press', '12:30'),
        8: ('AWS', 'us-east-1', 'provider status via press', '23:20'), 9: ('AWS', 'CloudFront', 'provider status via press', '07:45'),
        10: ('AWS', 'us-west-2', 'provider status via press', '10:55'), 11: (None, None, 'none (text only: AWS us-west-2)', None)}
A = pd.read_csv(f'{OUT}/v2_episodes_all.csv')
# Validate manual provider/scope coding against independently calculated temporal matches.
C = pd.read_csv(f'{OUT}/attribution_validation.csv').dropna(subset=['documented_start_utc'])
for r in C.itertuples():
    m = match_episode(E,pd.Timestamp(f'{r.date_utc} {r.documented_start_utc}',tz='UTC'))
    assert m == (None if pd.isna(r.detected_episode) else int(r.detected_episode)), 'Catalogue mapping changed; re-audit evidence tiers.'
tiers = []
for e in range(len(E)):
    p, s, t, ts = TIER[e]
    tiers.append(dict(ep=e, start=A.start[e], provider=p or '--', scope=s or '--', documentation=t, doc_start_utc=ts or '--',
                      members=int(A.families[e]), members_naming=int(A.mentions[e]) if A.text_label[e] != 'unattributed' else 0,
                      text_names=A.text_label[e]))
T = pd.DataFrame(tiers); T.to_csv(f'{OUT}/v3_attribution_tiers.csv', index=False)
# ---- odds ratios
def mh(x, y, q):  # Mantel-Haenszel OR, uncorrected and unclipped; 0 and +inf are kept (all summaries are rank-based)
    num = den = 0.0
    for s in np.unique(q):
        m = q == s; n = m.sum(); num += (x & y & m).sum() * (~x & ~y & m).sum() / n; den += (x & ~y & m).sum() * (~x & y & m).sum() / n
    return num / den if den > 0 else (np.inf if num > 0 else 1.0)
def strata(idx, kind):
    r = rate[idx]
    if kind == 'q5': return pd.qcut(r, 5, labels=False, duplicates='drop')
    if kind == 'q10': return pd.qcut(r, 10, labels=False, duplicates='drop')
    if kind == 'q20': return pd.qcut(r, 20, labels=False, duplicates='drop')
    if kind == 'q5xsev': return pd.qcut(r, 5, labels=False, duplicates='drop') * 3 + pd.qcut(sev[idx] + 1e-9 * np.arange(len(idx)), 3, labels=False, duplicates='drop')
def test(a, b, kind='q5', nperm=5000, idx=None):
    o = np.where(obs[a] & obs[b])[0] if idx is None else idx[(obs[a] & obs[b])[idx]]
    x, y = M[a, o], M[b, o]; q = np.asarray(strata(o, kind)); orr = mh(x, y, q)
    if idx is not None: return orr
    st = (x & y).sum(); gs = [np.where(q == s)[0] for s in np.unique(q)]; perm = np.empty(nperm)
    for t in range(nperm):
        xp = x.copy()
        for g in gs: xp[g] = rng.permutation(x[g])
        perm[t] = (xp & y).sum()
    return dict(n=len(o), both=int(st), exp_both=float(perm.mean()), OR=float(orr), p=float((1 + (perm >= st).sum()) / (nperm + 1)))
def cls(a, b):
    pa, sa = TIER[a][0], TIER[a][1]; pb, sb = TIER[b][0], TIER[b][1]
    if pa is None or pb is None or '/' in pa or '/' in pb: return 'unconfirmed/mixed'
    if pa != pb: return 'different provider'
    return 'same provider, same scope' if sa == sb else 'same provider, different scope'
R = {}; P = []
for a in range(len(E)):
    for b in range(a + 1, len(E)):
        r = test(a, b); r.update(A=a, B=b, cls=cls(a, b)); P.append(r)
P = pd.DataFrame(P)
conf = P.index[P.cls == 'same provider, same scope']
pv = P.loc[conf, 'p'].values; o_ = np.argsort(pv); hb = np.empty(len(pv)); run = 0
for i, k in enumerate(o_): run = max(run, min(1, (len(pv) - i) * pv[k])); hb[k] = run
P.loc[conf, 'p_holm'] = hb
for i in conf:     # vendor-cluster bootstrap (unclipped, uncorrected)
    bs = np.array([test(P.A[i], P.B[i], idx=rng.integers(0, nF, nF)) for _ in range(1000)])
    P.loc[i, 'OR_lo'], P.loc[i, 'OR_hi'] = np.quantile(bs, [.025, .975])
    for kind in ['q10', 'q20', 'q5xsev']:
        r = test(P.A[i], P.B[i], kind, 2000); P.loc[i, f'OR_{kind}'] = r['OR']; P.loc[i, f'p_{kind}'] = r['p']
uw = P.index[(P.A == 10) & (P.B == 11)]
R['confirmatory'] = P.loc[conf].to_dict('records'); R['uswest2_separate'] = P.loc[uw].to_dict('records')
R['by_class'] = P.groupby('cls').agg(pairs=('OR', 'size'), median_OR=('OR', 'median'), p05=('p', lambda x: int((x < .05).sum()))).reset_index().to_dict('records')
dp = P.index[P.cls == 'different provider']; con = []
for t in range(300):
    idx = rng.integers(0, nF, nF)
    con.append(np.median([np.log(test(P.A[i], P.B[i], idx=idx)) for i in conf]) - np.median([np.log(test(P.A[i], P.B[i], idx=idx)) for i in dp]))
est = np.median(np.log(P.loc[conf, 'OR'])) - np.median(np.log(P.loc[dp, 'OR']))
R['contrast'] = dict(ratio=float(np.exp(est)), ci95=[float(np.exp(np.quantile(con, .025))), float(np.exp(np.quantile(con, .975)))])
loo = []
for drop in range(len(E)):
    s = P.loc[[i for i in conf if drop not in (P.A[i], P.B[i])]]
    if len(s) == 0: loo.append(dict(drop=int(drop), remaining=0)); continue
    pp = np.sort(s.p.values); h = np.maximum.accumulate(np.minimum(1, pp * (len(pp) - np.arange(len(pp)))))
    loo.append(dict(drop=int(drop), remaining=len(s), any_holm05=bool((h < .05).any())))
R['loo'] = loo
P.to_csv(f'{OUT}/v3_recurrence.csv', index=False); json.dump(R, open(f'{OUT}/v3_recurrence.json', 'w'), indent=1, default=float)
print(T.to_string()); print(json.dumps({k: R[k] for k in ['confirmatory', 'uswest2_separate', 'by_class', 'contrast']}, indent=1, default=float)[:3500])

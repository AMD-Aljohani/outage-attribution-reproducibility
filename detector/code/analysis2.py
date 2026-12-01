"""Downstream analyses on ShockScan-v2 episodes: attribution join, recurrence (Holm + vendor bootstrap + LOO),
leakage-free prediction with equivalence margin, exogenous-window co-disclosure with seasonal pair-weighted baseline."""
import pandas as pd, numpy as np, json, re, glob, os, sys
from sklearn.metrics import roc_auc_score
from scipy import sparse
from episode_match import match_episode
OUT = os.environ.get('OUT', 'out'); SUB = sys.argv[1] if len(sys.argv) > 1 else 'all'
HIST = os.environ.get('HIST', '/home/claude/research/ext/vendor-status-watch/history')
rng = np.random.default_rng(7); R = {}
E0 = pd.read_pickle(f'{OUT}/ss2_episodes_{SUB}.pkl').sort_values('t0').reset_index(drop=True)
GAP = pd.Timedelta(minutes=int(os.environ.get('MERGE_GAP', 60)))     # episodes separated by < GAP are one shock
rows_ = []
for _, r in E0.iterrows():
    if rows_ and r.t0 - rows_[-1]['t1'] < GAP:
        q = rows_[-1]; q['t1'] = max(q['t1'], r.t1); q['smax'] = max(q['smax'], r.smax)
        for c in [c for c in ['also_D2_pooled', 'also_D3_rawcount', 'also_D4_incident', 'also_D5_cusum2', 'also_D6_cusum5'] if c in q]: q[c] = q[c] or r[c]
    else: rows_.append(r.to_dict())
E = pd.DataFrame(rows_)
F = pd.read_pickle(f'{OUT}/ss2_families_{SUB}.pkl'); I = pd.read_pickle(f'{OUT}/ss2_inc_{SUB}.pkl')
E['observed'] = [int(((F.begin <= a) & (F.end >= b)).sum()) for a, b in zip(E.t0, E.t1)]
fams = list(F.index); fid = {f: k for k, f in enumerate(fams)}; nF = len(fams)
# ---- documented scope (independent validation, out/attribution_validation.csv); key = UTC date of documented start
DOC = {'2025-08-21': ('Cloudflare/AWS', 'CF-AWS use1 interconnect'), '2025-10-20': ('AWS', 'us-east-1 region'),
       '2025-10-29': ('Microsoft', 'Front Door edge'), '2025-11-18': ('Cloudflare', 'global edge config'),
       '2025-12-05': ('Cloudflare', 'global edge config'), '2026-01-22': ('Microsoft', 'Microsoft 365'),
       '2026-03-01': ('AWS', 'me-central-1'), '2026-05-07': ('AWS', 'us-east-1 region'), '2026-05-08': ('AWS', 'us-east-1 region'),
       '2026-06-22': ('Cloudflare', 'ENA fiber cut'), '2026-07-16': ('AWS', 'CloudFront edge'), '2026-07-24': ('AWS', 'us-west-2 region'),
       '2026-09-01': ('Google', 'us-central1'), '2026-09-03': ('AWS', 'us-west-2 region (unconfirmed)'), '2026-09-16': ('Salesforce', 'global')}
PAT = {'AWS': r'\b(?:aws|amazon web services)\b', 'Microsoft': r'\b(?:azure|microsoft|m365|office 365|outlook|front door|afd)\b',
       'Google': r'\b(?:gcp|google cloud)\b', 'Cloudflare': r'\bcloudflare\b', 'Salesforce': r'\bsalesforce\b'}
BODY = {}
for f in glob.glob(HIST + '/*.json'):
    d = json.load(open(f))
    for k, v in (d.get('incidents') or {}).items(): BODY[(d['slug'], k)] = ((v.get('title') or '') + ' ' + (v.get('body') or '')).lower()
mem, order, rows = [], [], []
for e, b in E.iterrows():
    sub = I[(I.start >= b.t0) & (I.start < b.t1) & I.family.isin(fams)].sort_values('start')
    o = list(dict.fromkeys(sub.family)); order.append(o); mem.append(set(o))
    txt = sub.apply(lambda r: BODY.get((r.slug, r.id), ''), axis=1)
    cnt = {u: int(sub.family[txt.str.contains(p, regex=True)].nunique()) for u, p in PAT.items()}
    top = max(cnt, key=cnt.get); tl = top if cnt[top] >= 3 else 'unattributed'
    doc = DOC.get(b.t0.strftime('%Y-%m-%d')) or DOC.get((b.t0 + pd.Timedelta(hours=6)).strftime('%Y-%m-%d')) or ('undocumented', '')
    rows.append(dict(ep=e, start=b.t0.strftime('%Y-%m-%d %H:%M'), span_h=round((b.t1 - b.t0).total_seconds() / 3600, 1),
                     families=len(o), observed=b.observed, share=round(len(o) / b.observed, 3), smax=round(b.smax, 1),
                     text_label=tl, mentions=cnt.get(top, 0), doc_provider=doc[0], doc_scope=doc[1],
                     text_agrees=(tl == doc[0]) or (tl in doc[0].split('/')) if doc[0] != 'undocumented' else None,
                     also_D2=b.also_D2_pooled, also_D3=b.also_D3_rawcount, also_D4=b.also_D4_incident,
                     also_D5=b.get('also_D5_cusum2'), also_D6=b.get('also_D6_cusum5')))
A = pd.DataFrame(rows); A.to_csv(f'{OUT}/v2_episodes_{SUB}.csv', index=False); print(A.to_string())
obs = np.array([[(F.begin[f] <= b.t0) and (F.end[f] >= b.t1) for f in fams] for _, b in E.iterrows()])
M = np.array([[f in m for f in fams] for m in mem])
rate = F.n.values / ((F.end - F.begin).dt.total_seconds() / 3600).values; L = np.log(rate + 1e-6)
# ---------------- recurrence ----------------
def mh_or(x, y, q):
    num = den = 0.0
    for s in np.unique(q):
        m = q == s; n = m.sum(); num += (x & y & m).sum() * (~x & ~y & m).sum() / n; den += (x & ~y & m).sum() * (~x & y & m).sum() / n
    return num / den if den > 0 else np.inf
def pair_test(a, b, idx=None, nperm=5000):
    o = np.where(obs[a] & obs[b])[0] if idx is None else idx[(obs[a] & obs[b])[idx]]
    x, y = M[a, o], M[b, o]; q = pd.qcut(L[o], 5, labels=False, duplicates='drop'); stat = (x & y).sum()
    if idx is not None: return mh_or(x, y, q)
    groups = [np.where(q == s)[0] for s in np.unique(q)]; perm = np.empty(nperm)
    for t in range(nperm):
        xp = x.copy()
        for g in groups: xp[g] = rng.permutation(x[g])
        perm[t] = (xp & y).sum()
    return dict(n=len(o), joinA=int(x.sum()), joinB=int(y.sum()), both=int(stat), exp_both=float(perm.mean()), OR=mh_or(x, y, q),
                p=float((1 + (perm >= stat).sum()) / (nperm + 1)))
def cls(a, b):
    pa, sa = A.doc_provider[a], A.doc_scope[a]; pb, sb = A.doc_provider[b], A.doc_scope[b]
    if 'undocumented' in (pa, pb) or '/' in pa or '/' in pb: return 'mixed/undocumented'
    if pa != pb: return 'different provider'
    return 'same provider, same region/service' if sa.split(' (')[0] == sb.split(' (')[0] else 'same provider, different region/service'
P = []
for a in range(len(E)):
    for b in range(a + 1, len(E)):
        r = pair_test(a, b); r.update(A=a, B=b, da=A.start[a][:10], db=A.start[b][:10], cls=cls(a, b)); P.append(r)
P = pd.DataFrame(P)
conf = P.cls == 'same provider, same region/service'
pc = P.loc[conf, 'p'].values; order_p = np.argsort(pc); holm = np.empty_like(pc); m = len(pc); run = 0
for i, k in enumerate(order_p): run = max(run, min(1, (m - i) * pc[k])); holm[k] = run
P.loc[conf, 'p_holm'] = holm
# vendor-cluster bootstrap CIs for confirmatory ORs and for the contrast of median log-OR
B = 1000; boot_or = {i: [] for i in P.index[conf]}; contrast = []
dp = P.index[P.cls == 'different provider']
for t in range(B):
    idx = rng.integers(0, nF, nF)
    for i in boot_or: boot_or[i].append(pair_test(P.A[i], P.B[i], idx))
    if t < 300:
        lo = [np.log(np.clip(pair_test(P.A[i], P.B[i], idx), 1/64, 64)) for i in P.index[conf]]
        ld = [np.log(np.clip(pair_test(P.A[i], P.B[i], idx), 1/64, 64)) for i in dp]
        contrast.append(np.median(lo) - np.median(ld))
for i, v in boot_or.items():
    v = np.clip(np.array(v, float), 1/64, 64); P.loc[i, 'OR_lo'] = np.quantile(v, 0.025); P.loc[i, 'OR_hi'] = np.quantile(v, 0.975)
P.to_csv(f'{OUT}/v2_recurrence_{SUB}.csv', index=False)
R['recurrence_by_class'] = P.groupby('cls').agg(pairs=('OR', 'size'), median_OR=('OR', 'median'), p05=('p', lambda x: int((x < .05).sum()))).reset_index().to_dict('records')
R['recurrence_confirmatory'] = P.loc[conf, ['da', 'db', 'n', 'both', 'exp_both', 'OR', 'OR_lo', 'OR_hi', 'p', 'p_holm']].to_dict('records')
c = np.array(contrast); R['contrast_median_logOR_same_minus_diff'] = dict(est=float(np.log(np.clip(P.loc[conf, 'OR'], 1/64, 64)).median() - np.log(np.clip(P.loc[P.cls == 'different provider', 'OR'], 1/64, 64)).median()),
                                                                        ci95=[float(np.quantile(c, .025)), float(np.quantile(c, .975))], B=len(c))
# leave-one-episode-out on the confirmatory conclusion
loo = []
for drop in range(len(E)):
    sub = P[conf & (P.A != drop) & (P.B != drop)]
    if len(sub) == 0: loo.append(dict(drop=A.start[drop][:10], remaining=0, any_holm05=False)); continue
    pp = sub.p.values; mm = len(pp); hb = np.minimum(1, np.sort(pp) * (mm - np.arange(mm)))
    loo.append(dict(drop=A.start[drop][:10], remaining=mm, any_holm05=bool((np.maximum.accumulate(hb) < 0.05).any()), median_OR=float(sub.OR.median())))
R['recurrence_LOO'] = loo
print(P.loc[conf | (P.p < 0.05)].round(4).to_string())
# ---------------- leakage-free prediction ----------------
I_ = I[I.family.isin(fams)].sort_values('start')
pred = []
for b in range(len(E)):
    o = order[b]
    if len(o) < 8: continue
    tb = E.t0[b]; t1 = E.t1[b]; sub = I_[(I_.start >= tb) & (I_.start < t1)].drop_duplicates('family')
    tau = sub.start.iloc[4]                                   # trigger: 5th distinct posting family
    past = [c for c in range(len(E)) if E.t1[c] < tau]
    if len(past) < 2: continue
    seen = set(sub.family[sub.start <= tau])
    elig = [k for k, f in enumerate(fams) if F.begin[f] <= tau and F.end[f] >= t1 and f not in seen]
    y = np.array([fams[k] in set(sub.family[sub.start > tau]) for k in elig])
    if y.sum() < 3: continue
    hist = I_[I_.start < tau]; n_b = hist.groupby('family').size().reindex(fams).fillna(0).values
    expo = np.array([max(1.0, (tau - F.begin[f]).total_seconds() / 3600) for f in fams]); r = (n_b + 0.5) / expo
    how = tau.dayofweek * 24 + tau.hour; hh = hist.assign(h=hist.start.dt.dayofweek * 24 + hist.start.dt.hour)
    hb_ = hh[hh.h == how].groupby('family').size().reindex(fams).fillna(0).values
    seas = r * (hb_ + 50 / 168) / (n_b + 50) * 168                     # vendor seasonal rate at trigger hour (shrunk)
    pm = np.array([obs[c] & M[c] for c in past]).sum(0); po = np.array([obs[c] for c in past]).sum(0)
    prop = (pm + 0.5) / (po + 1)
    # logistic-type combination learned only from past episodes: log-odds boost per past membership (pooled MH estimate)
    from sklearn.linear_model import LogisticRegression
    Xs, ys = [], []
    for c in past:
        if c == 0: continue
        prev = np.array([obs[d] & M[d] for d in past if E.t1[d] < E.t0[c]]).sum(0) if any(E.t1[d] < E.t0[c] for d in past) else np.zeros(nF)
        ok = obs[c]; Xs.append(np.c_[np.log(rate[ok] + 1e-6), prev[ok] > 0]); ys.append(M[c, ok])
    if Xs and np.concatenate(ys).sum() > 5:
        lr = LogisticRegression(C=1.0).fit(np.vstack(Xs), np.concatenate(ys)); beta_mem = lr.coef_[0][1]
    else: beta_mem = 0.0
    hist_model = np.log(seas + 1e-9) + beta_mem * (pm > 0)
    prov = A.doc_provider[b]; same = [c for c in past if A.doc_provider[c] == prov and prov not in ('undocumented',)]
    up = np.log(seas + 1e-9) + np.log(4) * (np.array([obs[c] & M[c] for c in same]).sum(0) > 0 if same else 0)
    sc = dict(rate=r, seasonal=seas, propensity=prop, history_model=hist_model, upstream_known=up)
    rec = dict(ep=b, date=A.start[b][:10], pos=int(y.sum()), cand=len(elig), beta_mem=float(beta_mem), has_same=len(same) > 0)
    for k, s in sc.items(): rec[k] = roc_auc_score(y, s[elig])
    pred.append(rec)
PR = pd.DataFrame(pred); PR.to_csv(f'{OUT}/v2_prediction_{SUB}.csv', index=False); print(PR.round(3).to_string())
def boot_diff(a, b, n=10000):
    d = (PR[a] - PR[b]).values; bs = np.array([rng.choice(d, len(d)).mean() for _ in range(n)])
    return dict(mean=float(d.mean()), ci90=[float(np.quantile(bs, .05)), float(np.quantile(bs, .95))], ci95=[float(np.quantile(bs, .025)), float(np.quantile(bs, .975))],
                no_meaningful_gain=bool(np.quantile(bs, .95) < 0.03), meaningful_gain=bool(np.quantile(bs, .05) > 0.03))
R['prediction'] = dict(n_episodes=len(PR), mean_auc={k: float(PR[k].mean()) for k in ['rate', 'seasonal', 'propensity', 'history_model', 'upstream_known']},
                       history_vs_seasonal=boot_diff('history_model', 'seasonal'), upstream_vs_seasonal=boot_diff('upstream_known', 'seasonal'),
                       seasonal_vs_rate=boot_diff('seasonal', 'rate'), propensity_vs_seasonal=boot_diff('propensity', 'seasonal'),
                       upstream_vs_seasonal_when_same_exists=boot_diff('upstream_known', 'seasonal') if PR.has_same.sum() < 2 else None)
sub_ = PR[PR.has_same]
if len(sub_) >= 3:
    d = (sub_.upstream_known - sub_.seasonal).values; bs = np.array([rng.choice(d, len(d)).mean() for _ in range(10000)])
    R['prediction']['upstream_vs_seasonal_when_same_exists'] = dict(n=len(d), mean=float(d.mean()), ci90=[float(np.quantile(bs, .05)), float(np.quantile(bs, .95))])
# ---------------- co-disclosure on exogenous (provider-documented) windows ----------------
# Every documented upstream outage in the archive span whose provider (or a report quoting the provider's status page)
# published both an impact start and an end time. AWS me-central-1 (1 Mar 2026) is excluded: no end time was published
# (recovery lasted months). Flag = detected by D1. WIN8 is the earlier, narrower selection, kept as a sensitivity analysis.
WIN = [('2025-08-21 16:27', '2025-08-21 20:18', 'Cloudflare-AWS interconnect', True),
       ('2025-09-12 17:57', '2025-09-12 19:12', 'Cloudflare dashboard/API', False),
       ('2025-10-20 06:48', '2025-10-20 21:20', 'AWS us-east-1', True), ('2025-10-29 15:45', '2025-10-30 00:05', 'Azure Front Door', True),
       ('2025-11-18 11:20', '2025-11-18 17:06', 'Cloudflare', True), ('2025-12-05 08:47', '2025-12-05 09:12', 'Cloudflare', True),
       ('2026-01-22 18:55', '2026-01-23 04:45', 'Microsoft 365', True),
       ('2026-02-20 17:56', '2026-02-20 23:03', 'Cloudflare BYOIP', False),
       ('2026-05-07 23:20', '2026-05-09 03:04', 'AWS use1-az4', True),
       ('2026-06-22 13:35', '2026-06-22 21:22', 'Cloudflare fibre cut', False),
       ('2026-07-16 07:45', '2026-07-16 11:18', 'AWS CloudFront', True),
       ('2026-07-23 14:44', '2026-07-23 19:41', 'Azure West US', False),
       ('2026-07-24 10:55', '2026-07-24 12:12', 'AWS us-west-2', True),
       ('2026-08-20 15:00', '2026-08-20 17:22', 'Google us-west1', False),
       ('2026-09-01 14:41', '2026-09-01 18:52', 'Google us-central1-b', False), ('2026-09-16 07:50', '2026-09-16 15:26', 'Salesforce', False)]
# Derive positive/negative matching groups from episode timing, not hand-coded flags.
assert all((match_episode(E, pd.Timestamp(w[0], tz='UTC')) is not None) == w[3] for w in WIN), 'Catalogue timing differs from archived groups; re-audit attribution before reporting.'
WIN = [(a,b,c,match_episode(E,pd.Timestamp(a,tz='UTC')) is not None) for a,b,c,_ in WIN]
WIN8 = [w for w in WIN if w[2] in ('AWS us-east-1', 'Azure Front Door', 'Cloudflare', 'AWS use1-az4', 'AWS us-west-2', 'Google us-central1-b', 'Salesforce')]
assert len(WIN8) == 8
INC = pd.read_pickle(f'{OUT}/incidents.pkl').set_index(['slug', 'id'])
X = I_[I_.resolved.notna()].copy(); X['inf'] = [bool(INC.loc[(s, i), 'res_inferred']) for s, i in zip(X.slug, X.id)]
X = X[~X.inf & (X.resolved > X.start) & ((X.resolved - X.start) <= pd.Timedelta(days=7))]
T0 = F.begin.min().floor('D'); dc = 10; ncell = int((F.end.max().ceil('D') - T0) / pd.Timedelta(minutes=dc))
cell_how = ((T0 + pd.to_timedelta(np.arange(ncell) * dc, unit='m')).dayofweek * 24 + (T0 + pd.to_timedelta(np.arange(ncell) * dc, unit='m')).hour).values
S = np.zeros(ncell, bool)
def set_S(wins):
    S[:] = False
    for w in wins:
        S[int((pd.Timestamp(w[0], tz='UTC') - T0) / pd.Timedelta(minutes=dc)):int((pd.Timestamp(w[1], tz='UTC') - T0) / pd.Timedelta(minutes=dc)) + 1] = True
set_S(WIN)
bc = np.clip(((F.begin - T0) / pd.Timedelta(minutes=dc)).values.astype(int), 0, ncell); ec = np.clip(((F.end - T0) / pd.Timedelta(minutes=dc)).values.astype(int), 0, ncell)
OBSM = np.zeros((nF, ncell), bool)
for k in range(nF): OBSM[k, bc[k]:ec[k]] = True
def run(sel, nb=400):
    r_, c_ = [], []
    for f, s, e in zip(sel.family, sel.start, sel.resolved):
        a = int((s - T0) / pd.Timedelta(minutes=dc)); z = min(ncell, int(np.ceil((e - T0) / pd.Timedelta(minutes=dc)))); r_ += [fid[f]] * (z - a); c_ += list(range(a, z))
    D = sparse.csr_matrix((np.ones(len(r_), np.float32), (r_, c_)), shape=(nF, ncell)); D.sum_duplicates(); D.data = np.minimum(D.data, 1)
    Dd = D.toarray().astype(bool) & OBSM
    # seasonal open probability per family and hour-of-week, estimated OUTSIDE S (no use of the windows being tested)
    U = np.zeros((nF, 168))
    for h in range(168):
        m = (cell_how == h) & ~S; num = (Dd[:, m]).sum(1); den = OBSM[:, m].sum(1); U[:, h] = np.where(den > 0, num / np.maximum(den, 1), 0)
    # Squared weighted totals minus their diagonals are quadratic forms
    # in the fixed family-by-family co-occurrence matrices. Precomputing
    # them avoids materializing a family-by-time array for every bootstrap.
    ends = np.minimum.outer(ec, ec)
    starts = np.maximum.outer(bc, bc)
    exposed = ends > starts

    def pair_matrix(mask):
        active = sparse.csr_matrix(Dd[:, mask], dtype=np.float64)
        joint = (active @ active.T).toarray()
        baseline = np.zeros_like(joint)
        for hour in np.unique(cell_how[mask]):
            prefix = np.r_[0, np.cumsum(mask & (cell_how == hour))]
            count = np.where(exposed, prefix[ends] - prefix[starts], 0)
            baseline += count * np.outer(U[:, hour], U[:, hour])
        np.fill_diagonal(joint, 0)
        np.fill_diagonal(baseline, 0)
        return joint / 2, baseline / 2

    joint_in, baseline_in = pair_matrix(S)
    joint_out, baseline_out = pair_matrix(~S)
    w = np.vstack([np.ones(nF), *[np.bincount(rng.integers(0, nF, nF), minlength=nF)
                                   for _ in range(nb)]])

    def weighted(matrix):
        return ((w @ matrix) * w).sum(axis=1)

    actual_in, actual_out = weighted(joint_in), weighted(joint_out)
    estimates = np.column_stack([actual_in / weighted(baseline_in),
                                 actual_out / weighted(baseline_out),
                                 actual_in / (actual_in + actual_out),
                                 np.full(nb + 1, S.mean())])
    est, bs = estimates[0], estimates[1:]
    return dict(incidents=int(len(sel)), kappa_S=float(est[0]), kappa_S_ci95=[float(np.quantile(bs[:, 0], .025)), float(np.quantile(bs[:, 0], .975))],
                kappa_outside=float(est[1]), kappa_outside_ci95=[float(np.quantile(bs[:, 1], .025)), float(np.quantile(bs[:, 1], .975))],
                share_joint_in_S=float(est[2]), share_ci95=[float(np.quantile(bs[:, 2], .025)), float(np.quantile(bs[:, 2], .975))], time_frac_S=float(est[3]))
R['codisclosure'] = {'all': run(X), 'major_critical': run(X[X.impact.isin(['major', 'critical'])])}
# leave-one-window-out for the major/critical concentration
lo = []
for i in range(len(WIN)):
    set_S([w for j, w in enumerate(WIN) if j != i])
    rr = run(X[X.impact.isin(['major', 'critical'])], nb=60); lo.append(dict(drop=WIN[i][2] + ' ' + WIN[i][0][:10], kappa_S=rr['kappa_S'], lo=rr['kappa_S_ci95'][0]))
R['codisclosure_LOO_major'] = lo
# sensitivity: (a) the earlier eight windows; (b) only windows of outages D1 did NOT detect (selected independently of the detector)
MC = X[X.impact.isin(['major', 'critical'])]
set_S(WIN8); R['codisclosure_win8'] = {'all': run(X), 'major_critical': run(MC)}
set_S([w for w in WIN if not w[3]]); R['codisclosure_undetected'] = {'major_critical': run(MC), 'n_windows': sum(not w[3] for w in WIN)}
set_S([w for w in WIN if w[3]]); R['codisclosure_detected'] = {'major_critical': run(MC), 'n_windows': sum(w[3] for w in WIN)}
set_S(WIN); R['n_windows'] = len(WIN)
json.dump(R, open(f'{OUT}/v2_analysis_{SUB}.json', 'w'), indent=1, default=str); print(json.dumps({k: R[k] for k in R if k != 'recurrence_LOO'}, indent=1, default=str)[:4000])

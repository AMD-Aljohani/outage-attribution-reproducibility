"""Time-ordered, leakage-free prediction study.
Trigger: prospective rule on the trailing 70-min count of distinct posting families, threshold learned only from the
preceding 8 weeks; fixed horizons H. Every feature and every fitted coefficient uses data strictly before the trigger
(training features for an earlier trigger are computed at that earlier trigger)."""
import pandas as pd, numpy as np, json, os, sys
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
OUT = os.environ.get('OUT', 'out'); Q = float(os.environ.get('TRIG_Q', 0.9995)); TAG = os.environ.get('PTAG', ''); rng = np.random.default_rng(11)
I = pd.read_pickle(f'{OUT}/ss2_inc_all.pkl').sort_values('start'); F = pd.read_pickle(f'{OUT}/ss2_families_all.pkl')
fams = list(F.index); fid = {f: k for k, f in enumerate(fams)}; nF = len(fams)
I = I[I.family.isin(fams)]; T0 = F.begin.min().floor('D'); dc = pd.Timedelta(minutes=10)
ncell = int((F.end.max().ceil('D') - T0) / dc)
cell = ((I.start - T0) / dc).astype(int).values; fam = I.family.map(fid).values; how_post = (I.start.dt.dayofweek * 24 + I.start.dt.hour).values
# trailing distinct-family count per cell (window = 7 cells = 70 min)
K = np.zeros(ncell, int)
from collections import defaultdict
fam_cells = defaultdict(list)
for c_, f_ in zip(cell, fam): fam_cells[f_].append(c_)
for f_, cs in fam_cells.items():
    mk = np.zeros(ncell + 7, bool)
    for c_ in set(cs): mk[c_:c_ + 7] = True          # cell t sees posts in (t-7, t]
    K += mk[:ncell]
# causal threshold: 99.95% quantile of K over the previous 8 weeks (needs >= 4 weeks), floor 6, refractory 12 h
W8, W4 = 8 * 7 * 144, 4 * 7 * 144; trig = []; last = -10 ** 9
for t in range(W4, ncell):
    if K[t] < 6 or t - last < 72: continue
    thr = max(6, np.quantile(K[max(0, t - W8):t], Q))
    if K[t] >= thr: trig.append((t, int(K[t]), float(thr))); last = t
TR = pd.DataFrame(trig, columns=['cell', 'K', 'thr']); TR['tau'] = T0 + (TR.cell + 1) * dc
# documented events (independent documentation; out/attribution_validation.csv) -> provider, scope (oracle labels only)
DOC = [('2025-08-21 16:27', 'Cloudflare/AWS', 'interconnect'), ('2025-10-20 06:48', 'AWS', 'us-east-1'), ('2025-10-29 15:45', 'Microsoft', 'Front Door'),
       ('2025-11-18 11:20', 'Cloudflare', 'global edge'), ('2025-12-05 08:47', 'Cloudflare', 'global edge'), ('2026-01-22 19:30', 'Microsoft', 'M365'),
       ('2026-03-01 12:30', 'AWS', 'me-central-1'), ('2026-05-07 23:20', 'AWS', 'us-east-1'), ('2026-06-22 12:00', 'Cloudflare', 'ENA fiber'),
       ('2026-07-16 06:00', 'AWS', 'CloudFront'), ('2026-07-23 12:00', 'Microsoft', 'Azure West US'), ('2026-07-24 10:55', 'AWS', 'us-west-2'), ('2026-09-01 14:41', 'Google', 'us-central1'),
       ('2026-09-16 07:50', 'Salesforce', 'global')]
def label(tau):
    for ts, p, s in DOC:
        t = pd.Timestamp(ts, tz='UTC'); tol = pd.Timedelta(hours=12 if ts.endswith(('12:00', '06:00')) else 6)
        if t - pd.Timedelta(hours=1) <= tau <= t + tol: return p, s
    return None, None
TR[['prov', 'scope']] = [label(t) for t in TR.tau]
post_t = I.start.values
def feats(tau):
    past = I[I.start < tau]; n = past.groupby('family').size().reindex(fams).fillna(0).values
    expo = np.array([max(1.0, (tau - F.begin[f]).total_seconds() / 3600) for f in fams]); rate = (n + 0.5) / expo
    h = tau.dayofweek * 24 + tau.hour; nh = past[(past.start.dt.dayofweek * 24 + past.start.dt.hour) == h].groupby('family').size().reindex(fams).fillna(0).values
    seas = rate * 168 * (nh + 50 / 168) / (n + 50)
    return np.log(rate), np.log(seas)
def outcome(tau, H):
    elig = np.array([(F.begin[f] <= tau) and (F.end[f] >= tau + pd.Timedelta(minutes=H)) for f in fams])
    before = set(I.family[(I.start > tau - pd.Timedelta(minutes=70)) & (I.start <= tau)])
    elig &= np.array([f not in before for f in fams])
    y = np.zeros(nF, bool); y[[fid[f] for f in set(I.family[(I.start > tau) & (I.start <= tau + pd.Timedelta(minutes=H))])]] = True
    return elig, y
RES = {}
for H in (60, 120):
    Hd = pd.Timedelta(minutes=H); cache = []
    for i, r in TR.iterrows():
        lr, ls = feats(r.tau); el, y = outcome(r.tau, H); cache.append(dict(tau=r.tau, lr=lr, ls=ls, el=el, y=y, prov=r.prov, scope=r.scope))
    rows = []
    for b, cur in enumerate(cache):
        past = [c for c in cache[:b] if c['tau'] + Hd <= cur['tau']]          # outcomes of earlier triggers are known
        if len(past) < 2: continue
        el, y = cur['el'], cur['y']
        if y[el].sum() < 3 or (~y[el]).sum() < 3: continue
        # membership histories (each computed only from triggers before the one it describes)
        def mem_before(t, cond=lambda c: True):
            m = np.zeros(nF, bool)
            for c in cache:
                if c['tau'] + Hd <= t and cond(c): m |= (c['y'] & c['el'])
            return m
        anym = mem_before(cur['tau'])
        same = (lambda c: c['prov'] == cur['prov'] and c['scope'] == cur['scope']) if cur['prov'] else (lambda c: False)
        prov = (lambda c: c['prov'] == cur['prov']) if cur['prov'] else (lambda c: False)
        sm, pm = mem_before(cur['tau'], same), mem_before(cur['tau'], prov)
        # training rows: earlier triggers, features computed at THEIR trigger time
        Xh, Xs, Xp, Y = [], [], [], []
        for c in past:
            e = c['el']; am = mem_before(c['tau'])
            ss = mem_before(c['tau'], lambda d: c['prov'] is not None and d['prov'] == c['prov'] and d['scope'] == c['scope'])
            pp = mem_before(c['tau'], lambda d: c['prov'] is not None and d['prov'] == c['prov'])
            Xh.append(np.c_[c['ls'][e], am[e]]); Xs.append(np.c_[c['ls'][e], am[e], ss[e]]); Xp.append(np.c_[c['ls'][e], am[e], pp[e]]); Y.append(c['y'][e])
        Y = np.concatenate(Y)
        def fit_score(Xtr, Xte):
            Xtr = np.vstack(Xtr)
            if Y.sum() < 5: return Xte[:, 0]
            keep = [0] + [j for j in range(1, Xtr.shape[1]) if Xtr[:, j].any() and Xtr[:, j].std() > 0]
            m = LogisticRegression(C=1.0).fit(Xtr[:, keep], Y); return m.decision_function(Xte[:, keep])
        ls_, lr_ = cur['ls'][el], cur['lr'][el]
        prop = np.zeros(nF); den = np.zeros(nF)
        for c in past: prop += c['y'] & c['el']; den += c['el']
        sc = {'rate': lr_, 'seasonal': ls_, 'propensity': ((prop + 0.5) / (den + 1))[el],
              'history': fit_score(Xh, np.c_[ls_, anym[el]]),
              'provider_known': fit_score(Xp, np.c_[ls_, anym[el], pm[el]]),
              'scope_known': fit_score(Xs, np.c_[ls_, anym[el], sm[el]]),
              'scope_fixed': ls_ + np.log(4.0) * sm[el]}
        rec = dict(tau=str(cur['tau'])[:16], prov=cur['prov'], scope=cur['scope'], pos=int(y[el].sum()), cand=int(el.sum()),
                   has_scope_hist=bool(sm[el].any()))
        for k, s in sc.items(): rec[k] = roc_auc_score(y[el], s)
        rows.append(rec)
    P = pd.DataFrame(rows); P.to_csv(f'{OUT}/v3_prediction{TAG}_H{H}.csv', index=False)
    def bd(a, b, sub=None):
        Q = P if sub is None else P[sub]; d = (Q[a] - Q[b]).values
        if len(d) < 3: return dict(n=len(d))
        bs = np.array([rng.choice(d, len(d)).mean() for _ in range(10000)])
        return dict(n=len(d), mean=float(d.mean()), ci90=[float(np.quantile(bs, .05)), float(np.quantile(bs, .95))],
                    verdict='no meaningful gain' if np.quantile(bs, .95) < 0.03 else ('meaningful gain' if np.quantile(bs, .05) > 0.03 else 'inconclusive'))
    RES[f'H{H}'] = dict(n_triggers=len(TR), n_eval=len(P), mean_auc={k: float(P[k].mean()) for k in ['rate', 'seasonal', 'propensity', 'history', 'provider_known', 'scope_known', 'scope_fixed']},
                        history=bd('history', 'seasonal'), provider_known=bd('provider_known', 'seasonal'), scope_known=bd('scope_known', 'seasonal'),
                        scope_known_with_history=bd('scope_known', 'seasonal', P.has_scope_hist), scope_fixed=bd('scope_fixed', 'seasonal'),
                        scope_hist_rows=P[P.has_scope_hist][['tau', 'seasonal', 'scope_known', 'scope_fixed']].round(3).to_dict('records'), propensity=bd('propensity', 'seasonal'), seasonal_vs_rate=bd('seasonal', 'rate'),
                        n_documented=int(P.prov.notna().sum()), n_scope_hist=int(P.has_scope_hist.sum()))
TR.to_csv(f'{OUT}/v3_triggers{TAG}.csv', index=False)
json.dump(RES, open(f'{OUT}/v3_prediction{TAG}.json', 'w'), indent=1); print(json.dumps(RES, indent=1)); print(TR.to_string())

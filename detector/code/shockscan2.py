"""ShockScan v2: heterogeneous fitted null, parametric-bootstrap calibration of the WHOLE pipeline (refit per replicate),
four competing detectors, validation under misspecified nulls, controlled power study.
Usage: python3 shockscan2.py {observe|calib|validate V1|V2|V3|power} [reps] [subset: all|hc] [tau]"""
import numpy as np, pandas as pd, json, sys, os, time
from scipy.stats import poisson
from multiprocessing import Pool

MODE = sys.argv[1]; REPS = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
SUB = sys.argv[3] if len(sys.argv) > 3 else 'all'; TAU = float(sys.argv[4]) if len(sys.argv) > 4 else 50.0
W_MIN = int(os.environ.get('W_MIN', 60)); DELTA = 10; PER = W_MIN // DELTA + 1; ALPHA = 0.05
OUT = os.environ.get('OUT', 'out')
DET = ['D1_hetero', 'D2_pooled', 'D3_rawcount', 'D4_incident', 'D5_cusum2', 'D6_cusum5']
CUSUM_R = {'D5_cusum2': 2.0, 'D6_cusum5': 5.0}   # Poisson CUSUM designed for a 2x / 5x rise in distinct-family posting

# ---------------- data and observation windows ----------------
I = pd.read_pickle(f'{OUT}/incidents.pkl'); V = pd.read_pickle(f'{OUT}/vendors.pkl')
I = I[~I.maint]
first = I.groupby('slug').start.min()
cap = V.n_backfill >= 48
V['begin'] = V.last_checked - pd.Timedelta(days=400)
V.loc[cap, 'begin'] = V.loc[cap, 'slug'].map(first) + pd.Timedelta(seconds=1)       # left-truncated at an event: drop it
V.loc[V.platform != 'statuspage', 'begin'] = V.loc[V.platform != 'statuspage', 'first_watched']
V['cap'] = cap
Fm = V.groupby('family').agg(begin=('begin', 'max'), end=('last_checked', 'min'), statuspage=('platform', lambda s: (s == 'statuspage').all()),
                             cap=('cap', 'any'), pages=('slug', 'size'))      # intersection of member pages' windows
I = I[(I.start >= I.family.map(Fm.begin)) & (I.start <= I.family.map(Fm.end))]
if SUB == 'hc':
    fp = I.groupby('family').start.min().reindex(Fm.index)
    ok = Fm.statuspage & (Fm.cap | (fp <= Fm.begin + pd.Timedelta(days=120)).fillna(False))
    Fm = Fm[ok]; I = I[I.family.isin(Fm.index)]
Fm = Fm[Fm.index.isin(I.family.unique())]           # families with >=1 post in window
fams = list(Fm.index); nF = len(fams); fid = {f: k for k, f in enumerate(fams)}
T0 = Fm.begin.min().floor('D'); T1 = Fm.end.max().ceil('D')
ncell = int((T1 - T0) / pd.Timedelta(minutes=DELTA)); J = ncell - PER + 1
cell_t = T0 + pd.to_timedelta(np.arange(ncell) * DELTA, unit='m')
HOW = (cell_t.dayofweek * 24 + cell_t.hour).values; DAY = ((cell_t - T0) / pd.Timedelta(days=1)).astype(int).values
WEEK = DAY // 7; nweek = WEEK.max() + 1; MON = DAY // 28; nmon = MON.max() + 1; KAPPA = float(os.environ.get('KAPPA', 5))
bc = np.clip(((Fm.begin - T0) / pd.Timedelta(minutes=DELTA)).values, 0, ncell).astype(int)
ec = np.clip(((Fm.end - T0) / pd.Timedelta(minutes=DELTA)).values, 0, ncell).astype(int)
def to_cells(df):
    c = ((df.start - T0) / pd.Timedelta(minutes=DELTA)).astype(int).values
    return [np.sort(np.clip(c[df.family.values == f], bc[k], max(bc[k], ec[k] - 1))) for k, f in enumerate(fams)]
OBS = to_cells(I)
NF = np.array([len(c) for c in OBS])

# ---------------- null model fitting ----------------
def fit(cells, tau=TAU):
    allc = np.concatenate(cells)
    pooled = np.bincount(HOW[allc], minlength=168) + 1.0; pooled /= pooled.sum()
    prof = np.empty((nF, 168))
    for k in range(nF):
        h = np.bincount(HOW[cells[k]], minlength=168); prof[k] = (h + tau * pooled) / (len(cells[k]) + tau)
    # common trend: daily observed / expected (profile + windows), weekly median, 3-week moving median
    ndays = DAY.max() + 1; obs_d = np.bincount(DAY[allc], minlength=ndays).astype(float); exp_d = np.zeros(ndays)
    for k in range(nF):
        if ec[k] <= bc[k]: continue
        v = prof[k][HOW[bc[k]:ec[k]]]; exp_d += np.bincount(DAY[bc[k]:ec[k]], weights=v, minlength=ndays) * (len(cells[k]) / v.sum())
    r = np.where(exp_d > 0, obs_d / np.maximum(exp_d, 1e-9), np.nan)
    wk = np.array([np.nanmedian(r[w * 7:(w + 1) * 7]) if np.isfinite(r[w * 7:(w + 1) * 7]).any() else 1.0 for w in range(nweek)])
    wk = np.nan_to_num(wk, nan=1.0); wk = np.maximum(wk, 0.05)
    wk = np.array([np.median(wk[max(0, w - 1):w + 2]) for w in range(nweek)])
    # clustering: share of posts within 60 min after a previous post of the same family
    fol = sum(int((np.diff(c) <= 6).sum()) for c in cells if len(c) > 1); rho = fol / max(1, len(allc))
    # vendor-specific slow drift: 4-week block multipliers, shrunk with KAPPA pseudo-posts, total preserved
    mf = np.ones((nF, nmon))
    for k in range(nF):
        b, e = bc[k], ec[k]
        if e <= b or len(cells[k]) == 0: continue
        v = prof[k][HOW[b:e]] * wk[WEEK[b:e]]; ex = np.bincount(MON[b:e], weights=v, minlength=nmon); ex *= len(cells[k]) / ex.sum()
        ob = np.bincount(MON[cells[k]], minlength=nmon); mm = (ob + KAPPA) / (ex + KAPPA)
        tot = (ex * mm).sum(); mf[k] = mm * len(cells[k]) / tot if tot > 0 else 1.0
    return dict(prof=prof, pooled=pooled, wk=wk, rho=rho, mf=mf)

def expectations(M, cells, pooled_only=False):
    """mu_j = sum_f P(f posts in A_j) and nu_j = sum_f n_f G_f(A_j) under the fitted null."""
    mu = np.zeros(J); nu = np.zeros(J)
    for k in range(nF):
        n = len(cells[k]); b, e = bc[k], ec[k]
        if n == 0 or e <= b: continue
        v = (M['pooled'][HOW[b:e]] if pooled_only else M['prof'][k][HOW[b:e]] * M['wk'][WEEK[b:e]] * M['mf'][k][MON[b:e]])
        cum = np.r_[0.0, np.cumsum(v)]; tot = cum[-1]
        j0 = max(0, b - PER + 1); j1 = min(J, e); js = np.arange(j0, j1)
        lo = np.maximum(js, b) - b; hi = np.minimum(js + PER, e) - b
        G = (cum[hi] - cum[lo]) / tot
        mu[j0:j1] += 1 - (1 - G) ** n; nu[j0:j1] += n * G
    return mu, nu

def window_counts(cells):
    K = np.zeros(J, np.int32); N = np.zeros(J, np.int32)
    for c in cells:
        if len(c) == 0: continue
        cnt = np.bincount(c, minlength=ncell); cs = np.r_[0, np.cumsum(cnt)]
        Nf = cs[PER:PER + J] - cs[:J]; N += Nf; K += (Nf > 0)
    return K, N

def cell_expect(M, cells):
    """m_c = sum_f P(f posts in 10-min cell c) under the fitted heterogeneous null."""
    m = np.zeros(ncell)
    for k in range(nF):
        n = len(cells[k]); b, e = bc[k], ec[k]
        if n == 0 or e <= b: continue
        v = M['prof'][k][HOW[b:e]] * M['wk'][WEEK[b:e]] * M['mf'][k][MON[b:e]]
        m[b:e] += 1 - (1 - v / v.sum()) ** n
    return m

def cusum(cells, M):
    """Poisson CUSUM on per-cell distinct-family counts; window statistic = max CUSUM over the window's cells."""
    m = cell_expect(M, cells); Kc = np.zeros(ncell)
    for c in cells:
        if len(c): Kc[np.unique(c)] += 1
    out = {}
    for name, r in CUSUM_R.items():
        inc = Kc * np.log(r) - m * (r - 1); S = np.empty(ncell); x = 0.0
        for i in range(ncell):
            x = x + inc[i]; x = x if x > 0 else 0.0; S[i] = x
        out[name] = np.lib.stride_tricks.sliding_window_view(S, PER).max(1)
    return out

def stats(cells):
    M = fit(cells); mu, nu = expectations(M, cells); mup, _ = expectations(M, cells, pooled_only=True)
    K, N = window_counts(cells)
    s1 = -np.log10(np.maximum(poisson.sf(K - 1, mu), 1e-300)); s2 = -np.log10(np.maximum(poisson.sf(K - 1, mup), 1e-300))
    s4 = -np.log10(np.maximum(poisson.sf(N - 1, nu), 1e-300))
    return dict(D1_hetero=s1, D2_pooled=s2, D3_rawcount=K.astype(float), D4_incident=s4, **cusum(cells, M)), M

# ---------------- null generators ----------------
def gen(M, rng, scen='V1', shock=None):
    prof = M['prof']; wk = M['wk']; rho = M['rho']
    if scen in ('V2', 'V3'):
        prof = np.array([(np.bincount(HOW[c], minlength=168) + 2 * M['pooled']) / (len(c) + 2) for c in OBS]); rho = min(0.9, 1.5 * rho)
    if scen == 'V3':
        mon = np.exp(rng.normal(0, 0.3, nweek // 4 + 2))
    cells = []
    for k in range(nF):
        n = NF[k]; b, e = bc[k], ec[k]
        v = prof[k][HOW[b:e]] * wk[WEEK[b:e]] * M['mf'][k][MON[b:e]]
        if scen == 'V3':
            vm = np.exp(rng.normal(0, 0.5, nweek // 4 + 2)); v = v * mon[WEEK[b:e] // 4] * vm[WEEK[b:e] // 4]
        cum = np.cumsum(v); cum /= cum[-1]
        npar = n - rng.binomial(n, rho) if n > 1 else n; npar = max(1, npar)
        c = b + np.searchsorted(cum, rng.random(npar))
        if n > npar: c = np.r_[c, rng.choice(c, n - npar) + rng.integers(0, 7, n - npar)]
        if scen == 'V3': c = c + np.round(np.exp(rng.normal(np.log(2), 1.0, len(c)))).astype(int)   # reporting jitter, median 20 min
        cells.append(np.sort(np.clip(c, b, e - 1)))
    if shock is not None:
        ts, kfam, dmed = shock
        cand = [k for k in range(nF) if bc[k] <= ts and ec[k] > ts + 36]
        for k in rng.choice(cand, min(kfam, len(cand)), replace=False):
            d = int(np.exp(rng.normal(np.log(dmed / DELTA), 0.8))); cells[k] = np.sort(np.r_[cells[k], min(ec[k] - 1, ts + d)])
    return cells

def final_threshold():
    fs = [f'{OUT}/ss2_calib_{SUB}.csv'] + ([f'{OUT}/ss2_calib2_{SUB}.csv'] if os.path.exists(f'{OUT}/ss2_calib2_{SUB}.csv') else [])
    D = pd.concat([pd.read_csv(f) for f in fs]); B = len(D); k = int(np.ceil((1 - ALPHA) * (B + 1)))
    thr = {d: float(np.sort(D[d].values)[k - 1]) for d in DET if d in D.columns}
    json.dump(dict(B=B, k=k, threshold=thr), open(f'{OUT}/ss2_threshold_{SUB}.json', 'w'), indent=1); return thr
# ---------------- workers ----------------
FIT_OBS = None
def _null_max(args):
    seed, scen = args; rng = np.random.default_rng(seed)
    S, _ = stats(gen(FIT_OBS, rng, scen)); return {d: float(S[d].max()) for d in DET}
def _power(args):
    seed, k, d = args[:3]; scen = args[3] if len(args) > 3 else 'V1'; rng = np.random.default_rng(seed)
    lo = int(np.quantile(bc, 0.5)); ts = int(rng.integers(lo, ncell - 60))
    S, _ = stats(gen(FIT_OBS, rng, scen, shock=(ts, k, d)))
    a, z = max(0, ts - PER), min(J, ts + 60)
    return dict(k=k, d=d, **{dd: float(S[dd][a:z].max()) for dd in DET})

if __name__ == '__main__':
    t0 = time.time(); FIT_OBS = fit(OBS)
    info = dict(families=nF, posts=int(NF.sum()), J=int(J), rho=FIT_OBS['rho'], tau=TAU, subset=SUB, w=W_MIN)
    if MODE == 'observe':
        S, M = stats(OBS); thr = final_threshold()
        np.savez_compressed(f'{OUT}/ss2_obs_{SUB}.npz', **S)
        K, N = window_counts(OBS); res = dict(info, threshold=thr, n_declared={d: int((S[d] > thr[d]).sum()) for d in thr})
        decl = S['D1_hetero'] > thr['D1_hetero']; eps = []; j = 0
        while j < J:
            if decl[j]:
                j0 = j
                while j < J and decl[j]: j += 1
                t_a, t_b = cell_t[j0], cell_t[j - 1] + pd.Timedelta(minutes=DELTA * PER)
                if eps and t_a <= eps[-1]['t1']: eps[-1]['t1'] = max(eps[-1]['t1'], t_b); eps[-1]['smax'] = max(eps[-1]['smax'], float(S['D1_hetero'][j0:j].max()))
                else: eps.append(dict(t0=t_a, t1=t_b, smax=float(S['D1_hetero'][j0:j].max())))
            else: j += 1
        for e in eps:
            sub = I[(I.start >= e['t0']) & (I.start < e['t1'])]; e['fams'] = sorted(set(sub.family) & set(fams)); e['nfam'] = len(e['fams'])
            e['observed'] = int(((Fm.begin <= e['t0']) & (Fm.end >= e['t1'])).sum())
            for d in [x for x in DET[1:] if x in thr]:
                a = int((e['t0'] - T0) / pd.Timedelta(minutes=DELTA)); b2 = int((e['t1'] - T0) / pd.Timedelta(minutes=DELTA))
                e['also_' + d] = bool((S[d][max(0, a - PER):min(J, b2)] > thr[d]).any())
        pd.DataFrame(eps).to_pickle(f'{OUT}/ss2_episodes_{SUB}.pkl'); res['episodes'] = len(eps)
        Fm.assign(n=NF).to_pickle(f'{OUT}/ss2_families_{SUB}.pkl'); I.to_pickle(f'{OUT}/ss2_inc_{SUB}.pkl')
        np.save(f'{OUT}/ss2_obs_mu_{SUB}.npy', expectations(FIT_OBS, OBS)[0])
        json.dump(res, open(f'{OUT}/ss2_observe_{SUB}.json', 'w'), indent=1, default=str)
        print(json.dumps(res, default=str)); print(pd.DataFrame(eps).drop(columns='fams').to_string())
    elif MODE == 'calib':
        with Pool(2) as p: mx = p.map(_null_max, [(100000 + i, 'V1') for i in range(REPS)])
        D = pd.DataFrame(mx); thr = {d: float(np.quantile(D[d], 1 - ALPHA, method='higher')) for d in DET}
        D.to_csv(f'{OUT}/ss2_calib_{SUB}.csv', index=False)
        json.dump(dict(info, threshold=thr, reps=REPS, secs=time.time() - t0), open(f'{OUT}/ss2_calib_{SUB}.json', 'w'), indent=1)
        print(thr, time.time() - t0)
    elif MODE == 'calib2':
        with Pool(2) as p: mx = p.map(_null_max, [(400000 + i, 'V1') for i in range(REPS)])
        pd.DataFrame(mx).to_csv(f'{OUT}/ss2_calib2_{SUB}.csv', index=False); print(final_threshold())
    elif MODE == 'validate':
        scen = sys.argv[5] if len(sys.argv) > 5 else 'V1'
        thr = json.load(open(f'{OUT}/ss2_calib_{SUB}.json'))['threshold']
        SEEDOFF = int(os.environ.get('SEEDOFF', 0)); TAGV = os.environ.get('VTAG', scen)
        with Pool(2) as p: mx = p.map(_null_max, [(200000 + 10000 * int(scen[1]) + SEEDOFF + i, scen) for i in range(REPS)])
        D = pd.DataFrame(mx); D.to_csv(f'{OUT}/ss2_validmax_{TAGV}_{SUB}.csv', index=False); from scipy.stats import beta
        r = {d: dict(fwer=float((D[d] > thr[d]).mean()), ucb95=float(beta.ppf(0.95, (D[d] > thr[d]).sum() + 1, REPS - (D[d] > thr[d]).sum()))) for d in DET}
        json.dump(dict(info, scenario=scen, reps=REPS, result=r), open(f'{OUT}/ss2_valid_{TAGV}_{SUB}.json', 'w'), indent=1); print(scen, r)
    elif MODE == 'power':
        grid = [(300000 + 1000 * a + i, k, d) for a, (k, d) in enumerate([(k, d) for k in (6, 10, 15, 20, 30) for d in (15, 45, 120)]) for i in range(REPS)]
        with Pool(2) as p: res = p.map(_power, grid)
        D = pd.DataFrame(res); D.to_csv(f'{OUT}/ss2_powerstats_{SUB}.csv', index=False); thr = final_threshold()
        T = pd.DataFrame({dd: D.assign(h=D[dd] > thr[dd]).groupby(['k', 'd']).h.mean() for dd in DET}); T.to_csv(f'{OUT}/ss2_power_{SUB}.csv'); print(T.round(2).to_string())
    elif MODE == 'powerV3':   # power under the V3 stress null (drift + jitter), main thresholds
        grid = [(600000 + 1000 * a + i, k, d, 'V3') for a, (k, d) in enumerate([(k, d) for k in (6, 10, 15, 20, 30) for d in (15, 45, 120)]) for i in range(REPS)]
        with Pool(2) as p: res = p.map(_power, grid)
        pd.DataFrame(res).to_csv(f'{OUT}/ss2_powerstats_V3_{SUB}.csv', index=False)

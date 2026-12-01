"""Generate paper/numbers.tex (macros) and paper/tab_*.tex from result files, so every number in the paper is machine-produced."""
import json, os, pandas as pd, numpy as np
from scipy.stats import poisson
OUT = os.environ.get('OUT', 'out'); P = os.environ.get('PAPER', 'paper')
mac = {}
def m(k, v, fmt=None):
    mac[k] = (fmt.format(v) if fmt else str(v))
# ---- data accounting
I0 = pd.read_pickle(f'{OUT}/incidents.pkl'); V = pd.read_pickle(f'{OUT}/vendors.pkl'); F = pd.read_pickle(f'{OUT}/ss2_families_all.pkl')
Iw = pd.read_pickle(f'{OUT}/ss2_inc_all.pkl')
m('nPages', len(V)); m('nFamAll', V.family.nunique()); m('nFam', len(F)); m('nRaw', f'{len(I0):,}'); m('nMaint', int(I0.maint.sum()))
m('nOutWin', f'{len(I0) - int(I0.maint.sum()) - len(Iw):,}'); m('nPosts', f'{len(Iw):,}'); m('nCapped', int((V.n_backfill >= 48).sum()))
m('nNonSP', int((V.platform != 'statuspage').sum())); m('nMulti', int((F.pages > 1).sum()))
m('nFamNoInc', V.family.nunique() - len(F))
imp = Iw.impact.value_counts(); m('nMajCrit', f"{int(imp.get('major', 0) + imp.get('critical', 0)):,}")
m('spanStart', F.begin.min().strftime('%Y-%m-%d')); m('spanEnd', F.end.max().strftime('%Y-%m-%d'))
# ---- calibration / validation / power
C = json.load(open(f'{OUT}/ss2_calib_all.json'))
m('rhoHat', C['rho'], '{:.3f}')
TH = json.load(open(f'{OUT}/ss2_threshold_all.json')); th = TH['threshold']; m('Bcal', TH['B']); m('kcal', TH['k'])
m('thrA', th['D1_hetero'], '{:.2f}'); m('thrB', th['D2_pooled'], '{:.2f}'); m('thrC', int(th['D3_rawcount'])); m('thrD', th['D4_incident'], '{:.2f}')
from scipy.stats import beta
ALLD = ['D1_hetero', 'D2_pooled', 'D3_rawcount', 'D4_incident', 'D5_cusum2', 'D6_cusum5']; LET = dict(zip(ALLD, 'ABCDEF'))
_v1cols = pd.read_csv(f'{OUT}/ss2_validmax_V1_all.csv', nrows=1).columns
DETS = [d for d in ALLD if d in th and d in _v1cols]; rows = []
for d in DETS[4:]: m('thr' + LET[d], th[d], '{:.2f}')
m('nDet', len(DETS))
for sc in ['V1', 'V2', 'V3']:
    X = pd.read_csv(f'{OUT}/ss2_validmax_{sc}_all.csv'); n = len(X); r = [sc]
    nm = {'V1': 'One', 'V2': 'Two', 'V3': 'Three'}[sc]
    for d in DETS:
        k = LET[d]; e = int((X[d] > th[d]).sum()); fw = e / n; ub = beta.ppf(0.95, e + 1, n - e); r.append(f'{fw:.3f} ({ub:.3f})')
        m(f'fw{nm}{k}', fw, '{:.3f}'); m(f'ub{nm}{k}', ub, '{:.3f}')
    rows.append(r)
X3 = pd.read_csv(f'{OUT}/ss2_validmax_V3_all.csv'); X3i = pd.read_csv(f'{OUT}/ss2_validmax_V3indep_all.csv')
k1 = int(np.ceil(0.95 * (len(X3) + 1))); ta = np.sort(X3.D1_hetero.values)[k1 - 1]; tb = np.sort(X3i.D1_hetero.values)[k1 - 1]
cfa, cfb = (X3i.D1_hetero > ta).mean(), (X3.D1_hetero > tb).mean(); m('cfA', cfa, '{:.3f}'); m('cfB', cfb, '{:.3f}'); m('cfMean', (cfa + cfb) / 2, '{:.3f}')
XP = pd.concat([X3, X3i]); kk = int(np.ceil(0.95 * (len(XP) + 1))); m('nRobB', len(XP)); m('levRob', (len(XP) + 1 - kk) / (len(XP) + 1), '{:.4f}')
thR = {'D1_hetero': float(np.sort(XP['D1_hetero'].values)[kk - 1])}; m('thrRob', thR['D1_hetero'], '{:.2f}')
for sc, nm in [('V1', 'One'), ('V2', 'Two')]:
    X = pd.read_csv(f'{OUT}/ss2_validmax_{sc}_all.csv'); m(f'fwRob{nm}', (X['D1_hetero'] > thR['D1_hetero']).mean(), '{:.3f}')
desc = {'V1': 'fitted null (refit per replicate)', 'V2': 'strong vendor heterogeneity, $1.5\\times$ clustering', 'V3': 'V2 + common and vendor drift + reporting jitter'}
with open(f'{P}/tab_valid.tex', 'w') as f:
    for r in rows: f.write(f"{r[0]}: {desc[r[0]]} & " + ' & '.join(r[1:]) + '\\\\\n')
PS = pd.read_csv(f'{OUT}/ss2_powerstats_all.csv')
PW = pd.DataFrame({d: PS.assign(h=PS[d] > th[d]).groupby(['k', 'd']).h.mean() for d in DETS}).reset_index()
m('nPowRep', int(PS.groupby(['k', 'd']).size().min()))
_v3p = f'{OUT}/ss2_powerstats_V3_all.csv'
if os.path.exists(_v3p):   # power under the V3 stress null, same main thresholds
    P3 = pd.read_csv(_v3p); PW3 = P3.assign(h=P3['D1_hetero'] > th['D1_hetero']).groupby(['k', 'd']).h.mean().rename('D1V3').reset_index()
    PW = PW.merge(PW3, on=['k', 'd']); g3 = PW.set_index(['k', 'd'])
    m('pwThreeA', g3.loc[(15, 45), 'D1V3'], '{:.2f}'); m('pwThreeAFifteenLate', g3.loc[(15, 120), 'D1V3'], '{:.2f}'); m('pwAvgThreeA', PW.D1V3.mean(), '{:.2f}')
    for d in DETS[1:]:
        m('pwThree' + LET[d], P3.assign(h=P3[d] > th[d]).groupby(['k', 'd']).h.mean().loc[(15, 45)], '{:.2f}')
COLS = DETS + (['D1V3'] if 'D1V3' in PW.columns else [])
with open(f'{P}/tab_power.tex', 'w') as f:
    for _, r in PW.iterrows():
        f.write(f"{int(r.k)} & {int(r.d)} & " + ' & '.join(f'{r[d]:.2f}' for d in COLS) + '\\\\\n')
mid = PW[(PW.k == 15) & (PW.d == 45)].iloc[0]
for d in DETS: m(f'pw{LET[d]}', mid[d], '{:.2f}')
for d in DETS: m(f'pwAvg{LET[d]}', PW[d].mean(), '{:.2f}')
Xi = pd.read_csv(f'{OUT}/ss2_validmax_V3indep_all.csv'); ni = len(Xi)
for nm_, thr_ in [('Main', th['D1_hetero'])]:
    e_ = int((Xi['D1_hetero'] > thr_).sum()); m(f'fwIndep{nm_}', e_ / ni, '{:.3f}'); m(f'ubIndep{nm_}', beta.ppf(0.95, e_ + 1, ni - e_), '{:.3f}')
m('nIndep', ni)
m('pwAvgRobA', np.mean([(g['D1_hetero'] > thR['D1_hetero']).mean() for _, g in PS.groupby(['k', 'd'])]), '{:.2f}')
m('pwRobA', (PS[(PS.k == 15) & (PS.d == 45)]['D1_hetero'] > thR['D1_hetero']).mean(), '{:.2f}')
# ---- episodes
A = pd.read_csv(f'{OUT}/v2_episodes_all.csv'); A['doc_scope'] = A.doc_scope.fillna('--'); m('nEp', len(A)); docok = (A.doc_provider != 'undocumented') & ~A.doc_scope.fillna('').str.contains('unconfirmed'); m('nEpDoc', int(docok.sum()))
m('maxShare', A.share.max() * 100, '{:.1f}'); m('maxFam', int(A.families.max()))
m('nEpRob', int((A.smax > thR['D1_hetero']).sum())); m('nTextAgree', int((A.text_agrees.fillna(False).astype(bool) & docok).sum()))
m('nAlsoB', int(A.also_D2.sum())); m('nAlsoC', int(A.also_D3.sum())); m('nAlsoD', int(A.also_D4.sum()))
for _c, _k in [('also_D5', 'E'), ('also_D6', 'F')]:
    if _c in A.columns and A[_c].notna().all(): m('nAlso' + _k, int(A[_c].astype(bool).sum()))
TT = pd.read_csv(f'{OUT}/v3_attribution_tiers.csv').set_index('ep')
m('nProvReport', int((TT.documentation == 'provider report').sum())); m('nProvStatus', int((TT.documentation == 'provider status via press').sum()))
m('nSecondary', int((TT.documentation == 'secondary report only').sum())); m('nNoDoc', int(TT.documentation.str.startswith('none').sum()))
with open(f'{P}/tab_episodes.tex', 'w') as f:
    for _, r in A.iterrows():
        t = TT.loc[r.ep]
        f.write(f"{r.ep} & {r.start} & {r.span_h} & {r.families} & {100*r.share:.1f}\\% & {r.smax:.1f} & {t.provider}: {t.scope} & {t.documentation} & {t.members_naming} \\\\\n".replace('_', '\\_'))
HC = json.load(open(f'{OUT}/ss2_observe_hc.json')); m('nFamHC', HC['families']); m('nEpHC', HC['episodes'])
Ehc = pd.read_pickle(f'{OUT}/ss2_episodes_hc.pkl'); Em = pd.read_pickle(f'{OUT}/ss2_episodes_all.pkl')
rec = sum(any((a.t0 < b.t1) and (b.t0 < a.t1) for _, a in Ehc.iterrows()) for _, b in Em.iterrows()); m('nRecHC', rec); m('nRawEp', len(Em))
for w in (30, 120):
    Ew = pd.read_pickle(f'out_w{w}/ss2_episodes_all.pkl') if os.path.exists(f'out_w{w}/ss2_episodes_all.pkl') else None
    nm = {30: 'Thirty', 120: 'OneTwenty'}[w]
    if Ew is not None:
        m('nEp' + nm, len(Ew)); m('rec' + nm, sum(any((a.t0 < b.t1) and (b.t0 < a.t1) for _, a in Ew.iterrows()) for _, b in Em.iterrows()))
# ---- recurrence, prediction, co-disclosure
R = json.load(open(f'{OUT}/v2_analysis_all.json'))
RR = json.load(open(f'{OUT}/v3_recurrence.json'))
for key, r in [('Use', RR['confirmatory'][0]), ('Cf', RR['confirmatory'][1]), ('Usw', RR['uswest2_separate'][0])]:
    m('or' + key, r['OR'], '{:.1f}'); m('p' + key, r['p'], '{:.4f}'); m('both' + key, r['both']); m('exp' + key, r['exp_both'], '{:.1f}')
    if key != 'Usw':
        m('orLo' + key, r['OR_lo'], '{:.1f}'); m('orHi' + key, r['OR_hi'], '{:.1f}'); m('ph' + key, r['p_holm'], '{:.4f}')
        for kd, nm_ in [('q10', 'Dec'), ('q20', 'Twenty'), ('q5xsev', 'Sev')]: m('or' + nm_ + key, r[f'OR_{kd}'], '{:.1f}'); m('p' + nm_ + key, r[f'p_{kd}'], '{:.4f}')
m('pSensMax', max(r[f'p_{kd}'] for r in RR['confirmatory'] for kd in ('q10', 'q20', 'q5xsev')), '{:.4f}')
cls = {r['cls']: r for r in RR['by_class']}
for k, c in {'SameDiff': 'same provider, different scope', 'Diff': 'different provider', 'Mixed': 'unconfirmed/mixed'}.items():
    m('np' + k, cls[c]['pairs']); m('mor' + k, cls[c]['median_OR'], '{:.2f}'); m('sig' + k, cls[c]['p05'])
m('ctr', RR['contrast']['ratio'], '{:.1f}'); m('ctrLo', RR['contrast']['ci95'][0], '{:.1f}'); m('ctrHi', RR['contrast']['ci95'][1], '{:.1f}')
m('looAll', 'every' if all(x.get('any_holm05', True) for x in RR['loo']) else 'not every')
PR = json.load(open(f'{OUT}/v3_prediction.json')); PQ = json.load(open(f'{OUT}/v3_prediction_q999.json'))
for H, tag in [('H60', 'Sixty'), ('H120', 'OneTwenty')]:
    v = PR[H]; m('nTrig', v['n_triggers']); m('nEval' + tag, v['n_eval']); m('nEvalQ' + tag, PQ[H]['n_eval']); m('nTrigQ', PQ[H]['n_triggers'])
    for k, x in v['mean_auc'].items(): m('auc' + k.replace('_', '').capitalize() + tag, x, '{:.3f}')
    for k, key in [('history', 'Hist'), ('provider_known', 'Prov'), ('scope_known', 'Scope'), ('scope_fixed', 'Fix'), ('propensity', 'Prop')]:
        d = v[k]; m('d' + key + tag, d['mean'], '{:+.3f}'); m('d' + key + 'Hi' + tag, d['ci90'][1], '{:+.3f}'); m('d' + key + 'Lo' + tag, d['ci90'][0], '{:+.3f}')
        q = PQ[H][k]; m('dq' + key + tag, q['mean'], '{:+.3f}'); m('dq' + key + 'Hi' + tag, q['ci90'][1], '{:+.3f}')
    sh = v['scope_hist_rows'][0]; m('mayS' + tag, sh['seasonal'], '{:.3f}'); m('mayK' + tag, sh['scope_known'], '{:.3f}'); m('mayF' + tag, sh['scope_fixed'], '{:.3f}')
    m('verdicts' + tag, 'all' if all(v[k]['verdict'] == 'no meaningful gain' for k in ['history', 'provider_known', 'scope_known']) else 'not all')
for g, key in [('all', 'All'), ('major_critical', 'Maj')]:
    c = R['codisclosure'][g]; m('kap' + key, c['kappa_S'], '{:.1f}'); m('kapLo' + key, c['kappa_S_ci95'][0], '{:.1f}'); m('kapHi' + key, c['kappa_S_ci95'][1], '{:.1f}')
    m('kapOut' + key, c['kappa_outside'], '{:.2f}'); m('kapOutLo' + key, c['kappa_outside_ci95'][0], '{:.2f}'); m('kapOutHi' + key, c['kappa_outside_ci95'][1], '{:.2f}')
    m('share' + key, 100 * c['share_joint_in_S'], '{:.1f}'); m('shareLo' + key, 100 * c['share_ci95'][0], '{:.1f}'); m('shareHi' + key, 100 * c['share_ci95'][1], '{:.1f}')
    m('timeS', 100 * c['time_frac_S'], '{:.2f}'); m('nInc' + key, f"{c['incidents']:,}")
lo = R['codisclosure_LOO_major']; m('kapLooMin', min(x['kappa_S'] for x in lo), '{:.1f}'); m('kapLooLoMin', min(x['lo'] for x in lo), '{:.1f}')
# --- additions: paired power differences, t-based prediction bounds, empirical delays
import numpy as _np, pandas as _pd
from scipy import stats as _st
_PS = _pd.read_csv(f'{OUT}/ss2_powerstats_all.csv'); _c = _PS[(_PS.k == 15) & (_PS.d == 45)].reset_index(drop=True)
_det = {d: (_c[d] > th[d]).astype(int).values for d in th}; _rng = _np.random.default_rng(20261128)
for b, key in [('D2_pooled', 'B'), ('D4_incident', 'D')]:
    _x = _det['D1_hetero'] - _det[b]; _bs = [_x[_rng.integers(0, len(_x), len(_x))].mean() for _ in range(10000)]
    m('pd' + key, _x.mean(), '{:+.2f}'); m('pdLo' + key, _np.percentile(_bs, 2.5), '{:+.2f}'); m('pdHi' + key, _np.percentile(_bs, 97.5), '{:+.2f}')
for (kk_, dd_), tag_ in [((15, 45), ''), ((15, 120), 'Late')]:
    _c2 = _PS[(_PS.k == kk_) & (_PS.d == dd_)].reset_index(drop=True)
    for b, key in [('D5_cusum2', 'E'), ('D6_cusum5', 'F')]:
        if b not in _c2.columns or b not in th: continue
        _x = (_c2['D1_hetero'] > th['D1_hetero']).astype(int).values - (_c2[b] > th[b]).astype(int).values
        _bs = [_x[_rng.integers(0, len(_x), len(_x))].mean() for _ in range(10000)]
        m('pd' + key + tag_, _x.mean(), '{:+.2f}'); m('pdLo' + key + tag_, _np.percentile(_bs, 2.5), '{:+.2f}'); m('pdHi' + key + tag_, _np.percentile(_bs, 97.5), '{:+.2f}')
_PW = _pd.DataFrame({dd: _PS.assign(h=_PS[dd] > th[dd]).groupby(['k', 'd']).h.mean() for dd in th})  # same rule as shockscan2 power mode
m('pwAFifteenLate', _PW.loc[(15, 120), 'D1_hetero'], '{:.2f}'); m('pwAThirtyLate', _PW.loc[(30, 120), 'D1_hetero'], '{:.2f}')
m('pwDFifteenLate', _PW.loc[(15, 120), 'D4_incident'], '{:.2f}');
if 'D6_cusum5' in _PW.columns: m('pwFFifteenLate', _PW.loc[(15, 120), 'D6_cusum5'], '{:.2f}'); m('pwFTwentyLate', _PW.loc[(20, 120), 'D6_cusum5'], '{:.2f}')
m('pwATwentyLate', _PW.loc[(20, 120), 'D1_hetero'], '{:.2f}')
for H, tag in [('60', 'Sixty'), ('120', 'OneTwenty')]:
    _d = _pd.read_csv(f'{OUT}/v3_prediction_H{H}.csv'); m('posMin' + tag, int(_d.pos.min())); m('posMax' + tag, int(_d.pos.max()))
    for r, key in [('history', 'Hist'), ('provider_known', 'Prov'), ('scope_known', 'Scope')]:
        _x = (_d[r] - _d.seasonal).values; _n = len(_x)
        m('dt' + key + 'Hi' + tag, _x.mean() + _st.t.ppf(.95, _n - 1) * _x.std(ddof=1) / _np.sqrt(_n), '{:+.3f}')
# --- additions: counts previously hard-coded, triggers, mechanisms, archive audit, co-disclosure variants
_TT = _pd.read_csv(f'{OUT}/v3_attribution_tiers.csv').set_index('ep')
m('useMembers', int(_TT.loc[1, 'members'])); m('useNaming', int(_TT.loc[1, 'members_naming'])); m('icNaming', int(_TT.loc[0, 'members_naming']))
m('minMembers', int(_TT.members.min()))
_TR = _pd.read_csv(f'{OUT}/v3_triggers.csv'); m('nTrigDoc', int(_TR.prov.notna().sum())); m('nTrigUndoc', int(_TR.prov.isna().sum()))
_MC = _pd.read_csv(f'{OUT}/v3_mechanisms.csv')
m('nMechEv', len(_MC)); m('nMechDet', int(_MC.detected.sum())); m('nMechMiss', int((~_MC.detected).sum()))
m('nTrigMissed', int((_MC.trigger & ~_MC.detected).sum()))
_oth = _MC.get('other_detected', _pd.Series([''] * len(_MC))).fillna('')
m('nMissOther', int(((_oth != '') & ~_MC.detected).sum()))
_rc = [c for c in _MC.columns if c.startswith('ratio_D')]
if _rc: m('missOtherMax', float(_MC.loc[~_MC.detected, _rc].max().max()), '{:.2f}')
_miss = _MC[~_MC.detected]; _near = _miss[_miss.ratio >= 0.7]
m('nNear', len(_near)); m('nearLo', _near.ratio.min(), '{:.2f}'); m('nearHi', _near.ratio.max(), '{:.2f}'); m('missLo', _miss.ratio.min(), '{:.2f}')
_det = _MC[_MC.detected]; m('detLo', _det.ratio.min(), '{:.1f}'); m('detHi', _det.ratio.max(), '{:.1f}')
_path = _MC.mechanism.str.contains('DNS|Edge configuration|Inter-domain')
m('nPath', int(_path.sum())); m('nPathDet', int((_path & _MC.detected).sum()))
_net = _MC.mechanism.str.contains('Routing|border|fabric|fibre', case=False) & ~_path
m('nNet', int(_net.sum())); m('nNetDet', int((_net & _MC.detected).sum()))
_AU = json.load(open(f'{OUT}/v3_archive_audit.json'))
m('auInc', f"{_AU['incidents_first']:,}"); m('auVan', _AU['vanished']); m('auEdit', _AU['impact_edited'] + _AU['start_edited'])
m('auNew', f"{_AU['new_after_first']:,}"); m('auLate', _AU['new_late_over_1d']); m('auLatePct', 100 * _AU['new_late_over_1d'] / _AU['new_after_first'], '{:.1f}')
m('auPollDays', _AU['poll_days']); m('auSpanDays', _AU['span_days'])
m('auVanPct', 100 * _AU['vanished'] / _AU['incidents_first'], '{:.2f}')
m('nWin', R.get('n_windows', 8))
for key, nm in [('codisclosure_win8', 'Eight'), ('codisclosure_undetected', 'Undet'), ('codisclosure_detected', 'Det')]:
    if key in R:
        c = R[key]['major_critical']; m('kap' + nm, c['kappa_S'], '{:.1f}'); m('kapLo' + nm, c['kappa_S_ci95'][0], '{:.1f}'); m('kapHi' + nm, c['kappa_S_ci95'][1], '{:.1f}')
        m('share' + nm, 100 * c['share_joint_in_S'], '{:.1f}'); m('timeS' + nm, 100 * c['time_frac_S'], '{:.2f}')
        if 'n_windows' in R[key]: m('nWin' + nm, R[key]['n_windows'])
for tb in ['tab_valid', 'tab_power', 'tab_episodes']:
    with open(f'{P}/{tb}.tex', 'a') as f: f.write('\\bottomrule\n')
with open(f'{P}/numbers.tex', 'w') as f:
    for k, v in mac.items(): f.write(f'\\newcommand{{\\{k}}}{{{v}}}\n')
print(len(mac), 'macros'); print({k: mac[k] for k in list(mac)[:12]})

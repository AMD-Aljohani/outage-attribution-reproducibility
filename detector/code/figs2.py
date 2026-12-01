import pandas as pd, numpy as np, json, os, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
OUT = os.environ.get('OUT', 'out'); P = os.environ.get('FIGS', 'paper2/figs'); os.makedirs(P, exist_ok=True)
COL = {'D1_hetero': '#257de0', 'D2_pooled': '#f47230', 'D3_rawcount': '#00b894', 'D4_incident': '#6a4ce2', 'D5_cusum2': '#f2a600', 'D6_cusum5': '#ee7fac'}
LAB = {'D1_hetero': 'D1 heterogeneous', 'D2_pooled': 'D2 pooled', 'D3_rawcount': 'D3 raw count', 'D4_incident': 'D4 incidents', 'D5_cusum2': 'D5 CUSUM 2x', 'D6_cusum5': 'D6 CUSUM 5x'}
MK = {'D1_hetero': 'o', 'D2_pooled': 's', 'D3_rawcount': '^', 'D4_incident': 'D', 'D5_cusum2': 'v', 'D6_cusum5': 'P'}
INK, INK2, GRID = '#191919', '#666666', '#e7e7e7'
plt.rcParams.update({'font.size': 8, 'axes.edgecolor': '#c2c2c2', 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.5,
                     'legend.frameon': False, 'pdf.fonttype': 42})
thr = json.load(open(f'{OUT}/ss2_threshold_all.json'))['threshold']
# power
D = pd.read_csv(f'{OUT}/ss2_powerstats_all.csv'); fig, ax = plt.subplots(figsize=(3.6, 2.4))
for d in [x for x in COL if x in D.columns and x in thr]:
    s = D[D.d == 45].assign(h=lambda x: x[d] > thr[d]).groupby('k').h.mean()
    ax.plot(s.index, s.values, color=COL[d], marker=MK[d], ms=4, lw=1.5, label=LAB[d])
ax.set_xlabel('shock breadth $k$ (families)'); ax.set_ylabel('detection power'); ax.set_ylim(0, 1.02); ax.legend(fontsize=6, loc='lower right')
fig.tight_layout(); fig.savefig(f'{P}/fig_power.pdf', metadata={'CreationDate': None}); plt.close(fig)
# timeline
S = np.load(f'{OUT}/ss2_obs_all.npz')['D1_hetero']; F = pd.read_pickle(f'{OUT}/ss2_families_all.pkl'); T0 = F.begin.min().floor('D')
t = T0 + pd.to_timedelta(np.arange(len(S)) * 10, unit='m'); s = pd.Series(S / thr['D1_hetero'], index=t).resample('6h').max()
A = pd.read_csv(f'{OUT}/v2_episodes_all.csv')
short = {'AWS': 'AWS', 'Microsoft': 'MSFT', 'Cloudflare': 'CF', 'Google': 'GCP', 'Salesforce': 'SFDC', 'Cloudflare/AWS': 'CF-AWS', 'undocumented': '?'}
fig, ax = plt.subplots(figsize=(7.0, 2.3)); ax.plot(s.index, s.values, color=COL['D1_hetero'], lw=0.9)
ax.axhline(1, color=INK2, lw=0.8, ls='--')
for i, r in A.iterrows():
    tt = pd.Timestamp(r.start, tz='UTC'); y = s[tt - pd.Timedelta(hours=6):tt + pd.Timedelta(hours=18)].max()
    ax.annotate(short.get(r.doc_provider, r.doc_provider), (tt, y), xytext=(0, 3 + 8 * (i % 3)), textcoords='offset points', ha='center', fontsize=6, color=INK)
ax.set_yscale('log'); ax.set_ylim(0.05, 30); ax.set_ylabel('max $s_j$ / threshold (6 h)')
fig.tight_layout(); fig.savefig(f'{P}/fig_timeline.pdf', metadata={'CreationDate': None}); plt.close(fig)
# recurrence forest (confirmed same-scope pairs, unclipped MH odds ratios)
RR = json.load(open(f'{OUT}/v3_recurrence.json')); fig, ax = plt.subplots(figsize=(3.8, 2.2))
rows = [('AWS us-east-1: Oct 25 $\\to$ May 26', RR['confirmatory'][0]['OR'], RR['confirmatory'][0]['OR_lo'], RR['confirmatory'][0]['OR_hi']),
        ('Cloudflare edge: 18 Nov $\\to$ 5 Dec 25', RR['confirmatory'][1]['OR'], RR['confirmatory'][1]['OR_lo'], RR['confirmatory'][1]['OR_hi']),
        ('AWS us-west-2 (unconfirmed; separate)', RR['uswest2_separate'][0]['OR'], None, None)]
for c in RR['by_class']:
    if c['cls'] != 'same provider, same scope': rows.append((f"median: {c['cls']} (n={c['pairs']})", c['median_OR'], None, None))
for i, (n, o, lo, hi) in enumerate(rows[::-1]):
    if lo is not None: ax.plot([lo, hi], [i, i], color=COL['D1_hetero'], lw=1.5)
    ax.plot([o], [i], marker='o' if lo is not None else 'D', color=COL['D1_hetero'] if lo is not None else INK2, ms=4)
ax.axvline(1, color=INK2, lw=0.6, ls=':'); ax.set_xscale('log'); ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows[::-1]], fontsize=6)
ax.set_xlabel('Mantel-Haenszel odds ratio (rate-stratified)'); ax.grid(axis='y', visible=False); fig.tight_layout(); fig.savefig(f'{P}/fig_recur.pdf', metadata={'CreationDate': None}); plt.close(fig)
# prediction differences (causal design)
PR = json.load(open(f'{OUT}/v3_prediction.json')); fig, ax = plt.subplots(figsize=(3.8, 2.3))
items = [('history', 'history'), ('provider-known', 'provider_known'), ('scope-known', 'scope_known'), ('scope-fixed', 'scope_fixed'), ('propensity', 'propensity')]
for i, (n, k) in enumerate(items):
    for j, (H, col, mk) in enumerate([('H60', COL['D1_hetero'], 'o'), ('H120', COL['D2_pooled'], 's')]):
        d = PR[H][k]; y = i + (0.15 if j == 0 else -0.15)
        ax.plot(d['ci90'], [y, y], color=col, lw=1.5); ax.plot([d['mean']], [y], mk, color=col, ms=4, label=f"$H$={H[1:]} min" if i == 0 else None)
ax.axvline(0, color=INK2, lw=0.6, ls=':'); ax.axvline(0.03, color=INK2, lw=0.8, ls='--'); ax.set_yticks(range(len(items))); ax.set_yticklabels([n for n, _ in items], fontsize=6)
ax.set_xlabel('AUC difference vs seasonal ranker'); ax.grid(axis='y', visible=False); ax.legend(fontsize=6, loc='lower left'); fig.tight_layout(); fig.savefig(f'{P}/fig_pred.pdf', metadata={'CreationDate': None}); plt.close(fig)
print('figs ok')

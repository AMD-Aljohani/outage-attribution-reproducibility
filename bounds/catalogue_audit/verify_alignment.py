"""Independent checks of stored outputs and optimized matching (no source archive)."""
import csv, pathlib, numpy as np
from scipy.stats import binomtest
from audit_alignment import match,scores,brute,edges,analyze,T,O
rng=np.random.default_rng(92026); n=0
for _ in range(200):
    e=rng.random((5,4,5))<rng.uniform(0,1)
    assert list(scores(e))==[brute(a) for a in e]; n+=len(e)
# independent interval calculation on real catalogue; all possible edges disjoint
pairs=list(csv.DictReader((O/'pair_envelopes.csv').open())); assert len(pairs)==204;n+=1
rows=list(csv.DictReader((O/'catalogue_sensitivity.csv').open()))
for d in [0,15,30,60,120]:
    r=next(r for r in rows if r['subset']=='all' and r['lag_low']=='-60' and r['lag_high']=='120' and int(r['delta_per_onset'])==d)
    certain=[p for p in pairs if float(p['lag_minutes'])-2*d>=-60 and float(p['lag_minutes'])+2*d<=120]
    possible=[p for p in pairs if float(p['lag_minutes'])+2*d>=-60 and float(p['lag_minutes'])-2*d<=120]
    assert len({p['episode_id'] for p in possible})==len({p['catalogue_id'] for p in possible})==len(possible)
    assert (len(certain),len(possible))==(int(r['lower']),int(r['upper']));n+=2
sim=list(csv.DictReader((O/'simulation.csv').open()));assert len(sim)==70;n+=1
for r in sim:
    c,N=int(r['rejections']),int(r['n']);ci=binomtest(c,N).proportion_ci()
    assert abs(float(r['rate'])-c/N)<1e-12 and abs(ci.low-float(r['ci_low']))<1e-12 and abs(ci.high-float(r['ci_high']))<1e-12;n+=3
print(f'{n} independent stored-output, graph and numerical checks passed. No raw-data replay.')
(O/'independent_checks.txt').write_text(f'{n} independent stored-output, graph and numerical checks passed. No raw-data replay.\n')

"""Stress common within-stratum week concentration and lag-dependent missingness."""
import numpy as np
from scipy.stats import binomtest
from audit_alignment import sample,analyze,stratified,W,G,T,writecsv
rng=np.random.default_rng(20261201); out=[]
for scenario in ('within_stratum_common_week_null','lag_dependent_reporting'):
 hits={k:0 for k in ['global_point','global_bound','strat_point','strat_bound']}; kept=[]
 for i in range(500):
  if scenario.startswith('within'):
   # Independent processes conditional on a fixed common peak week; violates within-stratum uniformity.
   x=sample(rng,12,False)%W+2*W;y=sample(rng,17,False)%W+2*W;kept.append(0)
  else:
   y=sample(rng,17,False);x=sample(rng,8,False);lag=rng.uniform(-20,80,4)
   keep=rng.random(4)<np.where(lag<=30,.8,.2);x=np.r_[x,y[:4][keep]+lag[keep]]%T;kept.append(sum(keep))
  xm=(x+rng.uniform(-30,30,len(x)))%T;ym=(y+rng.uniform(-30,30,len(y)))%T
  a=analyze(xm,ym,30,30);s=stratified(xm,ym,30,30,rng)
  for k,p in zip(hits,[a['p_point'],a['p_upper'],s['p_point'],s['p_upper']]):hits[k]+=p<=.05
 for k,c in hits.items():
  ci=binomtest(c,500).proportion_ci();out.append(dict(scenario=scenario,method=k,n=500,rejections=c,rate=c/500,ci_low=ci.low,ci_high=ci.high,mean_retained_pairs=np.mean(kept)))
 print(scenario,hits,flush=True)
writecsv('stress_r2.csv',out)

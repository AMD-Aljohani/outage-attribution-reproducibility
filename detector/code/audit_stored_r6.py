"""Independent consistency audit of shipped derived results; does NOT replay raw data."""
from pathlib import Path
import json,re
import numpy as np,pandas as pd
from scipy.stats import t,beta
from episode_match import from_summary,match_episode,merge_runs
from delays import member_delays
ROOT=Path(__file__).resolve().parent.parent; R=ROOT/'results'; P=ROOT/'paper'
mac=dict(re.findall(r'\\newcommand\{\\(\w+)\}\{([^}]*)\}',(P/'numbers.tex').read_text()))
checks=0
def check(ok, label):
    global checks
    assert bool(ok), label
    checks+=1
def eq(k,v,fmt=None): check(mac[k]==(fmt.format(v) if fmt else str(v)),f'{k}: {mac[k]} vs {v}')
A=pd.read_csv(R/'v2_episodes_all.csv'); E=from_summary(A); C=pd.read_csv(R/'attribution_validation.csv'); M=pd.read_csv(R/'v3_mechanisms.csv'); T=pd.read_csv(R/'v3_attribution_tiers.csv'); O=json.load(open(R/'ss2_observe_all.json'))
TH=json.load(open(R/'ss2_threshold_all.json'))['threshold']; det=list(TH)
for r in C.dropna(subset=['documented_start_utc']).itertuples():
    e=match_episode(E,pd.Timestamp(f'{r.date_utc} {r.documented_start_utc}',tz='UTC')); legacy=None if pd.isna(r.detected_episode) else int(r.detected_episode)
    check(e==legacy,f'catalogue temporal match {r.date_utc}'); m=M[M.date==r.date_utc].iloc[0]
    check(bool(m.detected)==(e is not None),f'mechanism detection {r.date_utc}')
    if e is not None:
        check(int(m.episode)==e and int(m.members)==int(A.loc[A.ep==e,'families'].iloc[0]),f'episode membership {e}')
        check(m.ratio>=float(A.loc[A.ep==e,'smax'].iloc[0])/TH['D1_hetero']-1e-10,f'peak ratio {e}')
    check((m.ratio>1)==bool(m.detected),f'ratio threshold {r.date_utc}')
for a,b in zip(A.itertuples(),T.itertuples()): check(a.ep==b.ep and a.families==b.members and a.mentions==b.members_naming,f'attribution count {a.ep}')
eq('nFam',O['families']); eq('nPosts',f"{O['posts']:,}"); eq('nEp',len(A)); eq('nEpDoc',int(M.detected.sum())); eq('nMechEv',len(M)); eq('nMechDet',int(M.detected.sum())); eq('nMechMiss',int((~M.detected).sum()))
path=M.mechanism.str.contains('DNS|Edge configuration|Inter-domain'); net=M.mechanism.str.contains('Routing|border|fabric|fibre',case=False)&~path
for k,v in [('nPath',path.sum()),('nPathDet',(path&M.detected).sum()),('nNet',net.sum()),('nNetDet',(net&M.detected).sum())]:eq(k,int(v))
cal=pd.concat([pd.read_csv(R/'ss2_calib_all.csv'),pd.read_csv(R/'ss2_calib2_all.csv')]); k=int(np.ceil(.95*(len(cal)+1)))
for d in det: check(np.isclose(np.sort(cal[d])[k-1],TH[d]),f'calibration {d}')
for sc,tag in [('V1','One'),('V2','Two'),('V3','Three')]:
    x=pd.read_csv(R/f'ss2_validmax_{sc}_all.csv')
    for d,letter in zip(det,'ABCDEF'):
        n=len(x); e=int((x[d]>TH[d]).sum()); eq('fw'+tag+letter,e/n,'{:.3f}'); eq('ub'+tag+letter,beta.ppf(.95,e+1,n-e),'{:.3f}')
x=pd.read_csv(R/'ss2_validmax_V3_all.csv').D1_hetero; y=pd.read_csv(R/'ss2_validmax_V3indep_all.csv').D1_hetero
q=lambda z:np.sort(z)[int(np.ceil(.95*(len(z)+1)))-1]
eq('cfA',(y>q(x)).mean(),'{:.3f}');eq('cfB',(x>q(y)).mean(),'{:.3f}'); robust=q(pd.concat([x,y]));eq('thrRob',robust,'{:.2f}');eq('nEpRob',int((A.smax>robust).sum()))
PS=pd.read_csv(R/'ss2_powerstats_all.csv'); P3=pd.read_csv(R/'ss2_powerstats_V3_all.csv'); rows=[]
for (k,d),g in PS.groupby(['k','d']):
    g3=P3[(P3.k==k)&(P3.d==d)]
    row=f'{k} & {d} & '+' & '.join(f'{(g[n]>TH[n]).mean():.2f}' for n in det)+f" & {(g3.D1_hetero>TH['D1_hetero']).mean():.2f}"+r'\\'
    rows.append(row)
check(rows==[l for l in (P/'tab_power.tex').read_text().strip().splitlines() if '&' in l],'all 15 power rows')
PR=json.load(open(R/'v3_prediction.json'))
for H,tag in [(60,'Sixty'),(120,'OneTwenty')]:
    d=pd.read_csv(R/f'v3_prediction_H{H}.csv'); pr=PR[f'H{H}']; eq('nEval'+tag,len(d))
    for name,m in pr['mean_auc'].items():
        check(np.isclose(d[name].mean(),m),f'AUC {H} {name}'); eq('auc'+name.replace('_','').capitalize()+tag,m,'{:.3f}')
    for name,key in [('history','Hist'),('provider_known','Prov'),('scope_known','Scope'),('scope_fixed','Fix')]:
        z=d[name]-d.seasonal; check(np.isclose(z.mean(),pr[name]['mean']),f'AUC difference {H} {name}');eq('d'+key+tag,z.mean(),'{:+.3f}')
        if key!='Fix': eq('dt'+key+'Hi'+tag,z.mean()+t.ppf(.95,len(z)-1)*z.std(ddof=1)/np.sqrt(len(z)),'{:+.3f}')
J=json.load(open(R/'v2_analysis_all.json')); c=J['codisclosure']['major_critical'];eq('kapMaj',c['kappa_S'],'{:.1f}');eq('timeS',100*c['time_frac_S'],'{:.2f}');eq('shareMaj',100*c['share_joint_in_S'],'{:.1f}');eq('kapUndet',J['codisclosure_undetected']['major_critical']['kappa_S'],'{:.1f}')
# Synthetic fixture: excludes unrelated pre/post-episode family and avoids pre-onset-only member.
base=pd.Timestamp('2026-01-01T00:00Z'); x=pd.DataFrame({'family':['a','a','b','c','d','e'],'start':[base+pd.Timedelta(minutes=i) for i in [-10,20,5,65,90,30]]}); ep=pd.Series(dict(t0=base,t1=base+pd.Timedelta(minutes=70))); n,v=member_delays(x,ep,base+pd.Timedelta(minutes=10));check(n==4 and sorted(v.tolist())==[10,20,55],'exact episode delay fixture')
# Merge boundary test (strictly less than 60 minutes).
runs=pd.DataFrame({'t0':[base,base+pd.Timedelta(minutes=100),base+pd.Timedelta(minutes=230)],'t1':[base+pd.Timedelta(minutes=70),base+pd.Timedelta(minutes=170),base+pd.Timedelta(minutes=300)],'smax':[6,7,8]});z=merge_runs(runs);check(len(z)==2 and z.iloc[0].smax==7,'merge rule')
print(f'{checks} checks passed: stored calibration, power, prediction, catalogue, attribution, co-disclosure and two synthetic code fixtures. No raw archive replay.')

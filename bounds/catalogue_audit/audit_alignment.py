"""Uncertainty-bounded episode/catalogue alignment; CPU-only; no raw incident replay."""
import csv,itertools,pathlib
from datetime import datetime
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import binomtest
P=pathlib.Path(__file__).resolve().parent; R=P.parents[1]/'detector'/'results'; O=P/'output'; O.mkdir(exist_ok=True)
W=10080; G=60; T=W*G; A=-60; B=120
ORIGIN=datetime.fromisoformat('2025-07-31 00:00')
def mins(s): return (datetime.fromisoformat(s)-ORIGIN).total_seconds()/60
def edges(x,y,dx=0,dy=0,shifts=(0,),a=A,b=B):
    d=(x[None,:,None]-y[None,None,:]-np.asarray(shifts)[:,None,None]+T/2)%T-T/2
    r=np.broadcast_to(dx,(len(x),))[None,:,None]+np.broadcast_to(dy,(len(y),))[None,None,:]
    return (d-r>=a)&(d+r<=b),(d>=a)&(d<=b),(d+r>=a)&(d-r<=b)
def match(e):
    if not e.size or not e.any(): return 0
    i,j=linear_sum_assignment(~e); return int(e[i,j].sum())
def scores(es):
    rd=es.sum(axis=2); cd=es.sum(axis=1); out=np.minimum((rd>0).sum(axis=1),(cd>0).sum(axis=1));
    if es.shape[1] and es.shape[2]:
        for i in np.flatnonzero((rd.max(axis=1)>1)&(cd.max(axis=1)>1)): out[i]=match(es[i])
    return out
def rank(s): return np.mean(s>=s[0])
def analyze(x,y,dx,dy,a=A,b=B):
    lo,pt,hi=edges(x,y,dx,dy,np.arange(G)*W,a,b); l,p,u=map(scores,(lo,pt,hi))
    return dict(lower=int(l[0]),point=int(p[0]),upper=int(u[0]),p_lower=(1+np.sum(l[1:]>=u[0]))/G,p_point=rank(p),p_upper=(1+np.sum(u[1:]>=l[0]))/G,p_expanded=rank(u),p_eca=rank(pt.any(axis=2).sum(axis=1)))
def stratified(x,y,dx,dy,rng,a=A,b=B,offsets=None):
    # Independent per-event week rotation within its fixed 6-week stratum.
    # All 199 transformations independent and uniform; identity is appended first.
    if offsets is None: offsets=np.vstack([np.zeros(len(y),int),rng.integers(0,6,(199,len(y)))])
    base=(y//(6*W))*(6*W); yy=base+(y-base+offsets*W)%(6*W)
    d=(x[None,:,None]-yy[:,None,:]+T/2)%T-T/2; r=dx+dy
    lo=(d-r>=a)&(d+r<=b); pt=(d>=a)&(d<=b); hi=(d+r>=a)&(d-r<=b)
    l,p,u=map(scores,(lo,pt,hi)); pp=rank(p)
    # If a possible true time crosses a week boundary, its stratum or its rotated
    # interval may not be preserved: conservative abstention for the envelope.
    phase=y%W; safe=np.all((phase>dy)&(W-phase>dy))
    return dict(p_point=pp,p_upper=(1+np.sum(u[1:]>=l[0]))/len(p) if safe else 1.,p_lower=(1+np.sum(l[1:]>=u[0]))/len(p) if safe else 0.)
def writecsv(name,rows):
    with (O/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader();w.writerows(rows)
def catalogue():
    ep=list(csv.DictReader((R/'v2_episodes_all.csv').open())); cat=[r for r in csv.DictReader((R/'attribution_validation.csv').open()) if r['documented_start_utc']]
    assert len(ep)==12 and len(cat)==17
    x=np.array([mins(r['start']) for r in ep]); y=np.array([mins(r['date_utc']+' '+r['documented_start_utc']) for r in cat]); assert (x>=0).all() and (y>=0).all() and max(x.max(),y.max())<T
    assert len(set(x))==12 and len(set(y))==17
    writecsv('episodes.csv',[dict(episode_id=r['ep'],onset_utc=r['start'],span_hours=r['span_h'],families=r['families'],observed_families=r['observed'],score=r['smax'],vendor_text_mentions=r['mentions'],source='v2_episodes_all.csv') for r in ep])
    writecsv('upstream_catalogue.csv',[dict(catalogue_id=f'C{i:02}',date_utc=r['date_utc'],onset_utc=r['date_utc']+' '+r['documented_start_utc'],end_as_reported=r['documented_end_utc'],event=r['event'],scope=r['scope'],mechanism=r['mechanism'],documentation=r['documentation'],source=r['source'],url=r['url'],original_episode_id=r['detected_episode'],provenance='attribution_validation.csv; selected retrospectively') for i,r in enumerate(cat)])
    pairs=[]
    for i,e in enumerate(ep):
        for j,c in enumerate(cat):
            d=x[i]-y[j]; row=dict(episode_id=e['ep'],catalogue_id=f'C{j:02}',lag_minutes=d,original_match=int(c['detected_episode']==e['ep']))
            for r in (0,15,30,60,120): row[f'edge_delta_{r}']='certain' if d-2*r>=A and d+2*r<=B else 'possible' if d+2*r>=A and d-2*r<=B else 'excluded'
            pairs.append(row)
    writecsv('pair_envelopes.csv',pairs)
    rows=[]
    for subset,idx in [('all',np.arange(len(y))),('provider_report_or_status',np.array([i for i,c in enumerate(cat) if c['documentation'] in ('provider report','provider status page')]))]:
        for a,b in [(-60,120),(-120,240),(0,120)]:
            for d in (0,15,30,60,120): rows.append(dict(subset=subset,n_catalogue=len(idx),lag_low=a,lag_high=b,delta_per_onset=d,**analyze(x,y[idx],d,d,a,b)))
    writecsv('catalogue_sensitivity.csv',rows)
    print('CATALOGUE',[r for r in rows if r['subset']=='all' and r['lag_low']==-60],flush=True)
    # Disjoint possible graph means the lower bound is also sharp for this catalogue.
    for d in (0,15,30,60,120):
        e=edges(x,y,d,d)[2][0]; assert e.sum(axis=0).max()<=1 and e.sum(axis=1).max()<=1
    # Verified source reports both first impact and full edge replication; preserve the original
    # timestamp and rerun onset audit with earlier start (not raw co-disclosure).
    yc=y.copy(); yc[3]-=4
    sensitivity=[dict(delta_per_onset=d,**analyze(x,yc,d,d)) for d in (0,15,30,60,120)]
    writecsv('azure_onset_sensitivity.csv',sensitivity)
    writecsv('stratified_catalogue.csv',[dict(delta_per_onset=d,**stratified(x,y,d,d,np.random.default_rng(7))) for d in (0,15,30,60,120)])
def sample(rng,n,stress):
    week=rng.integers(0,6 if stress else G,n); day=rng.choice(7,n,p=[.19,.19,.19,.19,.16,.04,.04]); hour=np.clip(rng.normal(14,2,n),0,23.99)
    return week*W+day*1440+hour*60
def simulate(n=500):
    rng=np.random.default_rng(20261130); rows=[]
    settings=[('null_exact',0,1,0,False),('null_uncertain',0,1,30,False),('null_common_trend',0,1,30,True),('weak_shock',2,1,15,False),('four_shocks_exact',4,1,0,False),('four_shocks',4,1,30,False),('four_shocks_half_reporting',4,.5,30,False),('eight_shocks_half_reporting',8,.5,30,False),('four_shocks_large_uncertainty',4,1,60,False),('four_shocks_missing_catalogue',4,1,30,False)]
    for label,k,q,d,stress in settings:
        hit={m:0 for m in ('oracle','point','expanded','envelope','eca','strat_point','strat_envelope')}; bounds=[]; retained=[]
        for _ in range(n):
            y=sample(rng,17,stress); x=sample(rng,12-k,stress); linked=y[:k]+rng.uniform(-20,80,k); keep=rng.random(k)<q; x=np.r_[x,linked[keep]]%T; retained.append(sum(keep))
            if label=='four_shocks_missing_catalogue': y=y[np.r_[rng.random(k)<.5,np.ones(17-k,bool)]]
            xm=(x+rng.uniform(-d,d,len(x)))%T;ym=(y+rng.uniform(-d,d,len(y)))%T
            o=analyze(x,y,0,0); v=analyze(xm,ym,d,d)
            assert v['lower']<=o['point']<=v['upper']; assert v['p_lower']-1e-12<=o['p_point']<=v['p_upper']+1e-12
            bounds.append(v['upper']-v['lower'])
            offsets=np.vstack([np.zeros(len(y),int),rng.integers(0,6,(199,len(y)))])
            so=stratified(x,y,0,0,rng,offsets=offsets); sv=stratified(xm,ym,d,d,rng,offsets=offsets)
            assert sv['p_lower']-1e-12<=so['p_point']<=sv['p_upper']+1e-12
            for m,p in [('oracle',o['p_point']),('point',v['p_point']),('expanded',v['p_expanded']),('envelope',v['p_upper']),('eca',v['p_eca']),('strat_point',sv['p_point']),('strat_envelope',sv['p_upper'])]: hit[m]+=p<=.05
        for m,c in hit.items():
            ci=binomtest(c,n).proportion_ci();rows.append(dict(scenario=label,method=m,n=n,rejections=c,rate=c/n,ci_low=ci.low,ci_high=ci.high,mean_bound_width=np.mean(bounds),mean_retained_shocks=np.mean(retained),containment_checks=n))
        print(label,hit,flush=True)
    writecsv('simulation.csv',rows)
def brute(e):
    best=0
    for k in range(1,min(e.shape)+1):
        for ii in itertools.combinations(range(e.shape[0]),k):
            for jj in itertools.permutations(range(e.shape[1]),k):
                if all(e[i,j] for i,j in zip(ii,jj)):best=max(best,k)
    return best
def tests():
    rng=np.random.default_rng(19); checks=0
    for _ in range(250):
        e=rng.random((rng.integers(1,6),rng.integers(1,6)))<.4; assert match(e)==brute(e);checks+=1
    for _ in range(250):
        x=rng.uniform(0,300,4);y=rng.uniform(0,300,5);d=rng.integers(0,80);lo,pt,hi=edges(x,y,d,d); l,p,u=map(scores,(lo,pt,hi)); assert l[0]<=p[0]<=u[0]
        i,j=linear_sum_assignment(~hi[0]);xx=x.copy(); yy=y.copy()
        for a,b in zip(i,j):
            if hi[0,a,b]:
                lag=x[a]-y[b]; correction=np.clip(lag,A,B)-lag;xx[a]+=correction/2;yy[b]-=correction/2
        assert match(edges(xx,yy)[1][0])==u[0];checks+=1
    assert match(edges(np.array([5]),np.array([T-5]))[1][0])==1
    assert match(edges(np.array([120]),np.array([0]))[1][0])==1
    assert match(edges(np.array([1,2]),np.array([0]))[1][0])==1
    assert match(np.zeros((0,3),bool))==0
    print('Independent brute-force/constructive checks',checks+4,flush=True); (O/'tests.txt').write_text(f'{checks+4} independent matching/constructive/boundary checks passed. Simulation checks separately in simulation.csv.\n')
if __name__=='__main__': tests(); catalogue(); simulate()

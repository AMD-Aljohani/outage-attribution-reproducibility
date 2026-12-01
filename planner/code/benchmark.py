"""Seeded cost and resolution comparisons, including explicit optimization."""
import csv
from pathlib import Path
from time import perf_counter

import numpy as np

from evidence_plan import Conflicts,Observation,minimum_master,plan

OUT=Path(__file__).resolve().parents[1]/"output"
SECONDS=1.5


def star(rng,size,case):
    x,y=[(0,0)],[(0,0)]*size
    q=(size+2)//2
    labels=rng.random((q,size-1))<rng.uniform(.1,.5,size=(q,1))
    # Each alternative has at least two independently modeled separating options
    # in the separable regime. Missing-scope regime deliberately leaves one
    # alternative with wildcard evidence in all channels.
    for j in range(size-1):
        if labels[:,j].sum()<2:
            labels[rng.choice(q,2,replace=False),j]=True
    if case=="missing":
        labels[:,-1]=False
    obs=[Observation(f"surface{i}",int(rng.integers(1,15)),episode=0,
                     signatures=(("base",),*[(("other",) if v else None) for v in labels[i]]))
         for i in range(q)]
    obs.extend(Observation(f"clock{j}",1,clock=j) for j in range(size+1))
    cuts=[frozenset(i for i in range(q) if labels[i,j]) for j in range(size-1)]
    return x,y,0,0,obs,cuts


def clock_case(rng,size,case):
    # Disjoint eligible intervals for the target source and the other sources.
    # Their appearance/disappearance is determined by the one uncertain clock.
    x=[(0,3*size)]
    y=[(3*k,3*k) for k in range(size)]
    obs=[Observation(f"clock{k}",int(rng.integers(1,6)),clock=k) for k in range(size+1)]
    obs.append(Observation("second_usable_episode_clock",7,clock=0))
    obs.extend(Observation(f"public_report{k}",1) for k in range(size//2))
    return x,y,-1,1,obs,None


def dense_case(rng,size):
    x=[(int(t),int(t+120)) for t in rng.integers(-40,41,size)]
    y=[(int(t),int(t+120)) for t in rng.integers(-40,41,size)]
    obs=[Observation(f"clock{i}",int(rng.integers(1,7)),clock=i) for i in range(2*size)]
    for i in range(min(size,8)):
        obs.append(Observation(f"scope{i}",int(rng.integers(2,9)),episode=i,
                               signatures=tuple((int(v),) for v in rng.integers(0,3,size))))
    # This signature identifies a documented service surface, an injective
    # synthetic profile. It is wildcard for an unmatched episode.
    obs.append(Observation("trace_surface",12,episode=0,signatures=tuple((int(i),) for i in range(size))))
    return x,y,-60,120,obs,None


def report(rows,regime,size,rep,demand,method,nobs,result):
    rows.append(dict(regime=regime,size=size,rep=rep,demand=demand,method=method,
                     observations=nobs,status=result["status"],cost=result["cost"],
                     queries=result["queries"],seconds=result["seconds"]))


def main():
    rng=np.random.default_rng(87384)
    rows=[]
    for regime in ("structural","missing","timestamp","dense"):
        for size in ((8,16,32) if regime=="dense" else (8,24,48)):
            for rep in range(5):
                if regime=="dense":
                    x,y,a,b,obs,cuts=dense_case(rng,size)
                elif regime=="timestamp":
                    x,y,a,b,obs,cuts=clock_case(rng,size,regime)
                else:
                    x,y,a,b,obs,cuts=star(rng,size,regime)
                for d in (1,2):
                    outcome={}
                    for method in ("exact","greedy","random","clock"):
                        choices=obs if method!="clock" else [o for o in obs if o.clock is not None]
                        order=tuple(int(i) for i in rng.permutation(len(choices)))
                        start=perf_counter()
                        problem=Conflicts(x,y,a,b,(0,0),choices)
                        result=plan(problem,d,seconds=max(.001,SECONDS-(perf_counter()-start)),
                                    mode="exact" if method=="clock" else method,order=order)
                        result["seconds"]=perf_counter()-start
                        report(rows,regime,size,rep,d,method,len(choices),result)
                        outcome[method]=result
                    if cuts is not None:
                        start=perf_counter()
                        c=[o.cost for o in obs]
                        solution=minimum_master(cuts,d,c,start+SECONDS) if all(len(q)>=d for q in cuts) else None
                        state=("identified" if solution is not None else
                               "impossible" if any(len(q)<d for q in cuts) else "timeout")
                        cost=sum(c[k] for k in solution) if solution is not None else None
                        report(rows,regime,size,rep,d,"explicit",len(obs),
                               dict(status=state,cost=cost,queries=0,seconds=perf_counter()-start))
                        if state!="timeout" and outcome["exact"]["status"]!="timeout":
                            assert (state,cost)==(outcome["exact"]["status"],outcome["exact"]["cost"])
                    if outcome["exact"]["status"]=="identified":
                        assert all(outcome[k]["cost"]>=outcome["exact"]["cost"]
                                   for k in ("greedy","random","clock") if outcome[k]["status"]=="identified")
            print(regime,size,"finished",flush=True)
    with (OUT/"benchmark.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    main()

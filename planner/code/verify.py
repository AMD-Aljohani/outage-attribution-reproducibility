"""Independent finite-grid exhaustive oracle for evidence-set selection."""
from itertools import combinations, permutations, product
from time import perf_counter

import numpy as np

from evidence_plan import Conflicts,Observation,plan


def all_matchings(n,m):
    return [frozenset(zip(left,right)) for k in range(min(n,m)+1)
            for left in combinations(range(n),k) for right in permutations(range(m),k)]


def exhaustive(x,y,a,b,target,observations,demands=(1,2)):
    # Enumerate globally using the two-copy denominator, then project observations
    # to merge equally observable scenarios before constructing all conflicts.
    n,m=len(x),len(y)
    q=2*(n+m)+1
    graph_to_opts={}
    schedules=all_matchings(n,m)
    worlds=[set(),set()]
    for t in product(*(range(q*l,q*h+1) for l,h in [*x,*y])):
        graph=frozenset((i,j) for i in range(n) for j in range(m) if q*a<=t[i]-t[n+j]<=q*b)
        if graph not in graph_to_opts:
            legal=[k for k in schedules if k<=graph]
            size=max(map(len,legal))
            graph_to_opts[graph]=[k for k in legal if len(k)==size]
        for k in graph_to_opts[graph]:
            chosen=dict(k)
            signature=tuple((t[o.clock],) if o.clock is not None else
                            o.signatures[chosen[o.episode]] if o.episode in chosen else None
                            for o in observations)
            worlds[target in k].add(signature)
    masks=set()
    for l in worlds[0]:
        for r in worlds[1]:
            masks.add(frozenset(k for k,(u,v) in enumerate(zip(l,r))
                                if u is not None and v is not None and set(u).isdisjoint(v)))
    optima={}
    for d in demands:
        feasible=[]
        for size in range(len(observations)+1):
            for selected in combinations(range(len(observations)),size):
                if all(len(set(selected)&q)>=d for q in masks):
                    feasible.append(sum(observations[i].cost for i in selected))
        optima[d]=min(feasible,default=None)
    return optima,masks


def main():
    rng=np.random.default_rng(551)
    counts={1:{"identified":0,"impossible":0},2:{"identified":0,"impossible":0}}
    # Guaranteed structural and solvable anchors plus random small cases.
    catalogues=[([(0,2)],[(0,0),(2,2)],-1,1),
                ([(0,3)],[(0,0),(4,4)],0,0)]
    for _ in range(72):
        coords=[(int(k),int(k+d)) for k,d in zip(rng.integers(-1,3,3),rng.integers(0,2,3))]
        catalogues.append((coords[:1],coords[1:],*sorted(map(int,rng.integers(-2,3,2)))))
    for k,(x,y,a,b) in enumerate(catalogues):
        alternatives=(("A",),("B",)) if k%3 else (("A","B"),("B",))
        another=(("a",),("b",)) if k%5 else (None,("b",))
        obs=[Observation("clock",1,clock=0),Observation("upstream_clock",2,clock=2),
             Observation("report_type",4,episode=0,signatures=alternatives),
             Observation("scope",3,episode=0,signatures=another)]
        expected,_=exhaustive(x,y,a,b,(0,0),obs)
        for d in expected:
            p=Conflicts(x,y,a,b,(0,0),obs)
            verdict=plan(p,demand=d)
            assert verdict["status"] in {"identified","impossible"}
            assert verdict["cost"]==expected[d],(k,d,expected,verdict)
            counts[d][verdict["status"]]+=1
    for k in range(24):
        # Point-timestamp graphs with two downstream objects. Multiple maximum
        # matchings and support overlap are enumerated independently.
        x=[(int(v),int(v)) for v in rng.integers(-2,3,2)]
        y=[(int(v),int(v)) for v in rng.integers(-2,3,2)]
        obs=[Observation(f"surface{i}",i+1,episode=i%2,
                         signatures=(("a",),("b",)) if i%3 else (("a","b"),("b",)))
             for i in range(4)]
        expected,_=exhaustive(x,y,-2,2,(0,0),obs)
        for d,want in expected.items():
            verdict=plan(Conflicts(x,y,-2,2,(0,0),obs),demand=d)
            assert verdict["cost"]==want and verdict["status"]!="timeout"
            counts[d][verdict["status"]]+=1
    print(196,"exhaustive optimization checks passed",counts)
    sample=Conflicts([(0,0)],[(0,0),(0,0)],0,0,(0,0),
                     [Observation("wildcard",1,episode=0,signatures=(("A",),None))])
    assert plan(sample)["status"]=="impossible"
    status,w=sample.separate((),1,perf_counter()-1)
    assert status=="timeout" and w is None
    print("Wildcard non-resolution and timeout abstention checked.")


if __name__=="__main__":
    main()

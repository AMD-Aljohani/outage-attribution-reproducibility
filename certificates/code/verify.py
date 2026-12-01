"""Independent fixed-graph and rational-grid checks of the certificates."""
from itertools import combinations, permutations, product
from time import perf_counter

import numpy as np
import z3

from certificates import Component, analyze, static_roles
from exact_alignment import audit


def matchings(n, m):
    return [frozenset(zip(left,right))
            for k in range(min(n,m)+1)
            for left in combinations(range(n),k)
            for right in permutations(range(m),k)]


def maxima(graph, catalogue):
    valid=[M for M in catalogue if M<=graph]
    size=max(map(len,valid))
    return {M for M in valid if len(M)==size}


def independent_grid(x,y,a,b):
    q=len(x)+len(y)+1
    cat=matchings(len(x),len(y))
    states=set()
    for t in product(*(range(q*lo,q*hi+1) for lo,hi in [*x,*y])):
        states.add(frozenset((i,j) for i in range(len(x)) for j in range(len(y))
                             if q*a<=t[i]-t[len(x)+j]<=q*b))
    all_best=set.union(set(),*(maxima(g,cat) for g in states))
    allow=set.union(set(),*map(set,all_best))
    forced=set.intersection(*map(set,all_best))
    possible=set.union(set(),*map(set,states))
    classifications={e:("required" if e in forced else "optional" if e in allow else "never_optimal")
                     for e in possible}
    return all_best,classifications


def main():
    rng=np.random.default_rng(5049)
    small=matchings(3,3)
    for bits in product((False,True),repeat=9):
        grid=np.array(bits).reshape(3,3)
        edges=set(zip(*np.nonzero(grid)))
        best=maxima(edges,small)
        k,allowed,forced=static_roles(grid)
        assert {len(m) for m in best}=={k}
        assert allowed==set.union(set(),*map(set,best)) and forced==set.intersection(*map(set,best))
    print("512 exhaustive fixed graphs passed",flush=True)
    counts={"required":0,"optional":0,"never_optimal":0}
    calls=0
    for index in range(144):
        pair=[(int(v),int(v+d)) for v,d in zip(rng.integers(-2,3,4),rng.integers(0,3,4))]
        x,y=pair[:2],pair[2:]
        a,b=sorted(map(int,rng.integers(-3,4,2)))
        best,expected=independent_grid(x,y,a,b)
        case=Component(x,y,a,b)
        roles,_,screens,_=analyze(x,y,a,b,probes=0)
        assert roles==expected
        assert audit(x,y,a,b)[5]==expected
        for e,role in expected.items():
            inc,_=case.ask(case.mvar[e],perf_counter()+5)
            out,_=case.ask(z3.Not(case.mvar[e]),perf_counter()+5)
            assert (inc,out)==(role!="never_optimal",role!="required")
            counts[role]+=1
        for g in [set(case.edges),{e for e in case.edges if e[0]==0},
                  {e for e in case.edges if rng.random()<.5}]:
            val=[len(m&g) for m in best]
            assert case.group(g,perf_counter()+5)==(min(val),min(val),max(val),max(val))
        calls+=case.calls+screens
    print("144 rational-grid edge-role and 432 group-extrema cases passed",flush=True)
    print("All directly queried role counts:",counts,"SMT queries:",calls,flush=True)
    complete=0
    while complete<100:
        ends=[(int(t),int(t+d)) for t,d in zip(rng.integers(-3,4,8),rng.integers(0,3,8))]
        a,b=sorted(map(int,rng.integers(-3,4,2)))
        oracle=audit(ends[:4],ends[4:],a,b,state_budget=2500)
        if not oracle[3]:
            continue
        assert analyze(ends[:4],ends[4:],a,b,probes=0)[0]==oracle[5]
        complete+=1
    print("100 four-by-four exhaustive oracle cases passed",flush=True)


if __name__=="__main__":
    main()

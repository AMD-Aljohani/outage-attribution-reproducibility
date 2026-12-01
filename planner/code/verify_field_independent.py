"""Use independent graph enumeration for the real conditional-plan upper bounds."""
import json
import sys
from itertools import product
from pathlib import Path

from exact_alignment import feasible
from verify import all_matchings


def feasible_graphs(entry):
    x,y=entry["x"],entry["y"]
    n,m=len(x),len(y)
    anchor=n+m
    bound=[]
    for v,(lo,hi) in enumerate(x+y):
        bound += [(anchor,v,hi,False),(v,anchor,-lo,False)]
    pairs=[(i,j) for i in range(n) for j in range(m)]
    a,b=entry["a"],entry["b"]
    options=[]
    for i,j in pairs:
        options.append([([(n+j,i,a,True)],False),
                        ([(n+j,i,b,False),(i,n+j,-a,False)],True),
                        ([(i,n+j,-b,True)],False)])
    for branches in product(*options):
        conditions=bound+[u for v,_ in branches for u in v]
        if feasible(anchor+1,conditions):
            yield {p for p,(_,on) in zip(pairs,branches) if on}


def main():
    rows=json.loads(Path(sys.argv[1]).read_text())
    count=0
    for entry in rows:
        if entry["status"]!="identified":
            continue
        i,j=entry["target"]
        candidates=all_matchings(len(entry["x"]),len(entry["y"]))
        optima=set()
        for g in feasible_graphs(entry):
            feasible_sets=[s for s in candidates if s<=g]
            k=max(map(len,feasible_sets))
            optima.update(v for v in feasible_sets if len(v)==k)
        assert optima
        sel=[entry["menu"][k] for k in entry["selected"]]
        assert all(o["clock"] is None and o["episode"] is not None for o in sel)
        for yes in optima:
            if (i,j) not in yes:
                continue
            for no in optima:
                if (i,j) in no:
                    continue
                lm,rm=dict(yes),dict(no)
                separations=0
                for o in sel:
                    k=o["episode"]
                    if k in lm and k in rm:
                        yes_support=o["signatures"][lm[k]]
                        no_support=o["signatures"][rm[k]]
                        separations+= bool(yes_support and no_support and set(yes_support).isdisjoint(no_support))
                # This is even valid when pairing optima from different graphs,
                # since the selected observations use only these signatures.
                assert separations>=entry["demand"]
        count+=1
    print(count,"conditional real-case plans checked against exhaustive feasible graphs and matchings.")


if __name__=="__main__":
    main()

"""Arithmetic verification of saved real-case obstructions and cost lower bounds."""
import json
import sys
from itertools import combinations
from pathlib import Path


def matching(entry,witness,cert):
    t,scale,origin=witness["times"],cert["scale"],cert["origin"]
    n=len(entry["x"])
    assert all((lo-origin)*scale<=v<=(hi-origin)*scale
               for (lo,hi),v in zip(entry["x"]+entry["y"],t))
    edges={(i,j) for i in range(n) for j in range(len(entry["y"]))
           if entry["a"]*scale<=t[i]-t[n+j]<=entry["b"]*scale}
    chosen={tuple(r) for r in witness["matching"]}
    cover=set(witness["cover"])
    assert len(chosen)==len({i for i,j in chosen})==len({j for i,j in chosen})==len(cover)
    assert chosen<=edges and all(i in cover or n+j in cover for i,j in edges)
    return dict(chosen)


def main():
    rows=json.loads(Path(sys.argv[1]).read_text())
    blocked=proved=0
    for e in rows:
        if e["status"]=="impossible":
            proof=e["obstruction"]
            lp,rp=proof["positive"],proof["negative"]
            lm,rm=matching(e,lp,proof),matching(e,rp,proof)
            i,j=e["target"]
            assert lm.get(i)==j and rm.get(i)!=j
            separating=[]
            for k,o in enumerate(e["menu"]):
                if o["clock"] is not None:
                    s=lp["times"][o["clock"]]!=rp["times"][o["clock"]]
                elif o["episode"] in lm and o["episode"] in rm:
                    a,b=o["signatures"][lm[o["episode"]]],o["signatures"][rm[o["episode"]]]
                    s=a is not None and b is not None and set(a).isdisjoint(b)
                else:
                    s=False
                if s:
                    separating.append(k)
            assert separating==proof["differences"] and len(separating)<e["demand"]
            blocked+=1
        elif e["status"]=="identified":
            cuts=list(map(set,e["cuts"]))
            all_costs=[]
            for size in range(len(e["menu"])+1):
                for sel in combinations(range(len(e["menu"])),size):
                    if all(len(set(sel)&b)>=e["demand"] for b in cuts):
                        all_costs.append(sum(e["menu"][k]["cost"] for k in sel))
            assert min(all_costs)==e["cost"]==sum(e["menu"][k]["cost"] for k in e["selected"])
            assert all(len(set(e["selected"])&b)>=e["demand"] for b in cuts)
            proved+=1
    print(f"{blocked} public/unknown-source impossibility witnesses and {proved} conditional cost lower bounds verified")


if __name__=="__main__":
    main()

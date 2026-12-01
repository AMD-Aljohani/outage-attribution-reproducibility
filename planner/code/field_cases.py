"""Run evidence menus and model stress checks on the two archived cases (assigned readouts; conditional extension)."""
import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from certificates import Component
from evidence_plan import Conflicts,Observation,plan


def menus(x,y,episode,cases):
    clocks=[Observation(f"clock_{k}",1+k%2,clock=k) for k in range(len(x)+len(y))]
    public=clocks+[Observation("upstream_status_read",1),
                   Observation("unlinked_scope_notes",2,episode=episode,signatures=(None,)*len(y))]
    def sig(key):
        return tuple((value[key],) if value else None for value in cases)
    qualified=public+[Observation("linked_failed_operation",4,episode=episode,signatures=sig("operation")),
                      Observation("linked_independent_path_scope",7,episode=episode,signatures=sig("scope"))]
    return public,qualified


def capacity_check(x,y,i,axis):
    left=list(x)
    right=list(y)
    tied=[]
    focus=[i]
    if axis=="episode_capacity_2":
        focus.append(len(left))
        tied.append((i,len(left)))
        left.append(left[i])
    else:
        for j,interval in enumerate(y):
            tied.append((len(left)+j,len(left)+len(right)))
            right.append(interval)
    c=Component(left,right,-60,120)
    for u,v in tied:
        c.solver.add(c.t[u]==c.t[v])
    g={e for e in c.edges if e[0] in focus}
    mi,mi2,ma,ma2=c.group(g,perf_counter()+10)
    assert mi==mi2 and ma==ma2
    return mi,ma


def write(path,rows):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("r7",type=Path)
    p.add_argument("output",type=Path)
    o=p.parse_args()
    ledger=json.loads(o.r7.read_text())
    signatures={
        "original":[dict(operation="Microsoft 365 service operation",scope="Microsoft regional service infrastructure"),
                    dict(operation="edge-path transport",scope="Cloudflare Miami BGP/transit")],
        "later":[dict(operation="purge-by-URL operation",scope="Amsterdam cache purge path"),
                 dict(operation="independently verified non-purge control operation",scope="EU Dashboard/API control services")]}
    plans=[]
    stress=[]
    certificates=[]
    for c in ledger:
        if c["kind"]!="group_extremum" or "+" not in c["group"]:
            continue
        archive=c["archive"]
        model=c["model"]
        n=model["left_count"]
        x=[tuple(v) for v in model["box"][:n]]
        y=[tuple(v) for v in model["box"][n:]]
        i,j=tuple(c["edges"][0])
        for axis in ("episode_capacity_2","upstream_capacity_2"):
            lo,hi=capacity_check(x,y,i,axis)
            stress.append(dict(archive=archive,model=axis,group_min=lo,group_max=hi))
        for variant in ("public_record","qualified_diagnostic","qualified_plus_unreported_source"):
            yy=y if variant!="qualified_plus_unreported_source" else [*y,x[i]]
            scopes=signatures[archive]+([None] if len(yy)>len(y) else [])
            public,qualified=menus(x,yy,i,scopes)
            obs=public if variant=="public_record" else qualified
            for erasures in (0,1):
                p=Conflicts(x,yy,-60,120,(i,j),obs)
                r=plan(p,demand=erasures+1)
                entry=dict(archive=archive,variant=variant,demand=erasures+1,target=[i,j],
                           x=x,y=yy,a=-60,b=120,menu=[asdict(v) for v in obs],status=r["status"],
                           selected=r["selected"],cost=r["cost"],cuts=[sorted(t) for t in r["cuts"]])
                if r["witness"]:
                    diffs,pos,neg=r["witness"]
                    def serialize(w):
                        return dict(times=w.times,matching=sorted(w.matched),cover=sorted(w.cover))
                    entry["obstruction"]=dict(differences=sorted(diffs),origin=p.left.origin,
                                               scale=p.left.scale,positive=serialize(pos),negative=serialize(neg))
                certificates.append(entry)
                plans.append(dict(archive=archive,variant=variant,erasures=erasures,status=r["status"],
                                  cost=r["cost"],actions=";".join(obs[k].name for k in (r["selected"] or [])),
                                  certificate="" if not r["witness"] else ";".join(obs[k].name for k in sorted(r["witness"][0]))))
    write(o.output/"evidence_cases.csv",plans)
    write(o.output/"capacity_sensitivity.csv",stress)
    (o.output/"evidence_certificates.json").write_text(json.dumps(certificates,indent=2)+"\n")
    for row in plans+stress:
        print(row)


if __name__=="__main__":
    main()

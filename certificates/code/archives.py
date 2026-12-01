"""Recheck both archives and audit candidate groups and clock evidence."""
import argparse
import csv
import json
from datetime import datetime, timezone, timedelta
from fractions import Fraction
from pathlib import Path
from time import perf_counter

import z3

from certificates import Component, ambiguity, analyze
from exact_alignment import audit, components


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write(path, records):
    with path.open("w",newline="") as f:
        out=csv.DictWriter(f,fieldnames=list(records[0]))
        out.writeheader()
        out.writerows(records)


def utc(t):
    stamp=datetime.fromisoformat(t)
    return stamp if stamp.tzinfo else stamp.replace(tzinfo=timezone.utc)


def clock(t,origin):
    return (utc(t)-origin)//timedelta(minutes=1)


def load_catalogues(path,external):
    epoch=utc("2025-07-31 00:00")
    legacy=[(r["catalogue_id"],clock(r["onset_utc"],epoch),clock(r["onset_utc"],epoch))
            for r in read(path/"upstream_catalogue.csv")]
    rows=read(path/"provider_first_catalogue.csv")
    prov=[(r["id"],clock(r["onset_low_utc"],epoch),clock(r["onset_high_utc"],epoch)) for r in rows]
    replacement={r["legacy_id"]:(r["legacy_id"],lo,hi) for r,(_,lo,hi) in zip(rows,prov) if r["legacy_id"]}
    expanded=[replacement.get(key,(key,lo-4 if key=="C03" else lo,hi)) for key,lo,hi in legacy]
    expanded.extend(p for r,p in zip(rows,prov) if not r["legacy_id"])
    ep=[clock(r["onset_utc"],epoch) for r in read(path/"episodes.csv")]
    epoch2=utc("2026-11-15 00:00")
    ep2=[int(r["start_minute"]) for r in read(external/"external_episodes.csv")
         if (r["variant"],r["mode"])==("all_feeds","permissive")]
    assert len(ep2)==11
    later=[(r["key"],clock(r["start_utc"],epoch2),clock(r["start_utc"],epoch2))
           for r in read(external/"external_records.csv") if r["role"]=="upstream"]
    return (ep,epoch,{"legacy":legacy,"provider_index":prov,"expanded":expanded}),(ep2,epoch2,later)


def bounds(c,g):
    lo,hi,lower,upper=c.group(g,perf_counter()+15)
    if lo!=hi or lower!=upper:
        raise RuntimeError("Unresolved empirical group")
    return lo,upper


def summary(archive,label,ep,cat,a,b,radius):
    x=[(v-radius,v+radius) for v in ep]
    y=[(l-radius,h+radius) for _,l,h in cat]
    ref=audit(x,y,a,b)
    roles,_,calls,elapsed=analyze(x,y,a,b,seconds=15)
    assert ref[3] and roles==ref[5]
    record=dict(archive=archive,cohort=label,a=a,b=b,radius=radius,episodes=len(x),sources=len(y),
                exact_min=ref[1],exact_max=ref[2],queries=calls,
                required=sum(v=="required" for v in roles.values()),
                optional=sum(v=="optional" for v in roles.values()),
                never=sum(v=="never_optimal" for v in roles.values()))
    return record,roles,x,y


def clock_display(epoch, tick):
    seconds=Fraction(tick)*60
    return (epoch+timedelta(seconds=float(seconds))).isoformat()


def case_evidence(label,epoch,cat,i,wanted,x,y):
    keys=[key for key,_,_ in cat]
    indices=[keys.index(k) for k in wanted]
    c=Component(x,y,-60,120,load_solver=False)
    left,right=next((left,right) for left,right in components(c.possible) if i in left)
    assert set(indices)<=set(right)
    xi,yi=[x[v] for v in left],[y[v] for v in right]
    u=left.index(i)
    js=[right.index(v) for v in indices]
    c=Component(xi,yi,-60,120)
    full_group={(u,j) for j in js}
    groups,certificates=[],[]
    for names,edges in [("+".join(wanted),full_group),*[(key,{(u,j)}) for key,j in zip(wanted,js)]]:
        lo,hi=bounds(c,edges)
        groups.append(dict(archive=label,episode=i,group=names,min_count=lo,max_count=hi))
        for target in sorted({lo,hi}):
            decision,witness=c.ask(z3.PbEq([(c.mvar[e],1) for e in edges],target),perf_counter()+15)
            assert decision
            certificates.append(dict(kind="group_extremum",archive=label,group=names,group_count=target,
                                     edges=sorted(edges),model=certificate(c,witness)))
    # Isolate the effect of removing one candidate and reoptimizing. Other
    # candidates in the same possible component remain available.
    for key,gone in zip(wanted,js):
        kept=[k for k in range(len(yi)) if k!=gone]
        w=Component(xi,[yi[k] for k in kept],-60,120)
        new={(u,kept.index(j)) for j in js if j in kept}
        lo,hi=bounds(w,new)
        groups.append(dict(archive=label,episode=i,group=f"after excluding {key}",min_count=lo,max_count=hi))
    records=[]
    for key,j in zip(wanted,js):
        for label_obs,observations in [
            ("episode_clock",[u]),
            ("both_pair_clocks",[u,len(xi)+j]),
            ("all_component_clocks",list(range(len(xi)+len(yi))))]:
            state,positive,negative=ambiguity(xi,yi,-60,120,(u,j),observations)
            assert state is not None
            # Each witness contains all component coordinates in one fixed order.
            coords=tuple(left)+tuple(keys[v] for v in right)
            row=dict(archive=label,episode=i,upstream=key,evidence=label_obs,
                     unresolved_possible=int(state),coordinates=";".join(map(str,coords)),
                     positive="",negative="")
            if state:
                den=2*(len(xi)+len(yi))+1
                base=min(lo for lo,_ in [*xi,*yi])
                row["positive"]=";".join(clock_display(epoch,Fraction(v,den)+base) for v in positive.times)
                row["negative"]=";".join(clock_display(epoch,Fraction(v,den)+base) for v in negative.times)
                certificates.append(dict(kind="ambiguity",archive=label,edge=(u,j),shared=observations,
                                         positive=certificate(c,positive,den),
                                         negative=certificate(c,negative,den)))
            records.append(row)
    return groups,records,certificates


def certificate(c,witness,scale=None):
    return dict(box=c.box,left_count=c.n,a=c.a,b=c.b,origin=c.origin,
                scale=scale or c.scale,times=witness.times,
                matching=sorted(witness.matched),cover=sorted(witness.cover))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("r6_catalogue",type=Path)
    p.add_argument("r6_external",type=Path)
    p.add_argument("out",type=Path)
    o=p.parse_args()
    (x,epoch,cat),(xx,epoch2,cat2)=load_catalogues(o.r6_catalogue,o.r6_external)
    stats,pairs,groups,evidence,witnesses=[],[],[],[],[]
    configurations = [
        ("original",lab,x,c,[(a,b,r) for a,b in [(-60,120),(-120,240),(0,120)] for r in (0,15,30,60,120)])
        for lab,c in cat.items()
    ]+[("later","permissive",xx,cat2,[(-60,120,r) for r in (0,15,30,60,120)])]
    for archive,lab,ep,c1,cases in configurations:
        for a,b,r in cases:
            rec,roles,bi,bj=summary(archive,lab,ep,c1,a,b,r)
            stats.append(rec)
            for (i,j),role in roles.items():
                pairs.append(dict(archive=archive,cohort=lab,a=a,b=b,radius=r,
                                  episode=i,source=c1[j][0],role=role))
            if (a,b,r)==(-60,120,30) and lab in {"expanded","permissive"}:
                i,keys,orig=(6,["C06","P06"],epoch) if archive=="original" else (6,["xsgbfncq7of7","iysf3fasf7wn"],epoch2)
                g,e,w=case_evidence(archive,orig,c1,i,keys,bi,bj)
                groups+=g
                evidence+=e
                witnesses+=w
    for name,rows in [("archive_configurations",stats),("archive_roles",pairs),
                      ("candidate_groups",groups),("evidence_witnesses",evidence)]:
        write(o.out/f"{name}.csv",rows)
    (o.out/"certified_witnesses.json").write_text(json.dumps(witnesses,indent=2)+"\n")
    print(len(stats),"archive configurations and",len(pairs),"pair roles matched exhaustive enumeration")
    for g in groups: print(g)
    print("two-world tests:",len(evidence),"ambiguous:",sum(r["unresolved_possible"] for r in evidence))


if __name__=="__main__":
    main()

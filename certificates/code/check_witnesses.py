"""Standalone exact verification of emitted witnesses. No SMT dependency."""
import json
import sys
from pathlib import Path


def check(model):
    x=model["times"]
    n,scale,origin=model["left_count"],model["scale"],model["origin"]
    assert len(x)==len(model["box"])
    assert all((a-origin)*scale<=t<=(b-origin)*scale for t,(a,b) in zip(x,model["box"]))
    active={(i,j-n) for i in range(n) for j in range(n,len(x))
            if model["a"]*scale<=x[i]-x[j]<=model["b"]*scale}
    m={tuple(e) for e in model["matching"]}
    c=set(model["cover"])
    assert all(isinstance(v,int) and 0<=v<len(x) for v in c)
    assert len(c)==len(m)==len({i for i,_ in m})==len({j for _,j in m})
    assert m<=active and all(i in c or n+j in c for i,j in active)
    return m


def main(path):
    rows=json.loads(path.read_text())
    for row in rows:
        if row["kind"]=="group_extremum":
            assert len(check(row["model"]) & {tuple(e) for e in row["edges"]})==row["group_count"]
        else:
            a,b=row["positive"],row["negative"]
            assert all(a[k]==b[k] for k in ("box","left_count","a","b","origin","scale"))
            assert tuple(row["edge"]) in check(a) and tuple(row["edge"]) not in check(b)
            assert all(a["times"][v]==b["times"][v] for v in row["shared"])
    print(len(rows),"serialized certificates passed exact arithmetic verification")


if __name__=="__main__":
    main(Path(sys.argv[1]))

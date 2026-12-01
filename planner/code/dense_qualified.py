"""Dense positive controls with known maximum cardinality and rich readouts."""
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
import z3

from evidence_plan import Conflicts,Observation,plan

OUT=Path(__file__).resolve().parents[1]/"output"


def main():
    rng=np.random.default_rng(8714)
    rows=[]
    for n in (8,16,32):
        for rep in range(4):
            tx=rng.integers(0,8,n)
            ty=rng.integers(0,8,n)
            x=[(int(t),int(t+4)) for t in tx]
            y=[(int(t),int(t+4)) for t in ty]
            signatures=[("operation_A",)]+[("other_operation",)]*(n-1)
            overlap=[("common_scope","unique_trace")]+[
                ("common_scope",) if j%3 else ("unrelated_scope",) for j in range(n-1)]
            obs=[Observation(f"clock_{j}",1,clock=j) for j in range(2*n)]
            obs.extend([Observation("verified_operation",4,episode=0,signatures=tuple(signatures)),
                        Observation("incomplete_scope",2,episode=0,signatures=tuple(overlap)),
                        Observation("separate_verified_telemetry",7,episode=0,
                                    signatures=tuple([("scope_A",)]+[("other_scope",)]*(n-1)))])
            for demand in (1,2):
                started=perf_counter()
                world=Conflicts(x,y,-60,120,(0,0),obs)
                # Both graph sandwich endpoints are complete and admit size n.
                for c in [world.left,world.right]:
                    assert c.low_info[0]==c.high_info[0]==n
                    world.solver.add(z3.PbEq([(r,1) for r in c.mvar.values()],n))
                r=plan(world,demand=demand,seconds=max(.001,1.5-(perf_counter()-started)))
                if r["status"]!="timeout":
                    assert r["status"]=="identified" and r["cost"]==(4 if demand==1 else 11)
                rows.append(dict(size=n,rep=rep,demand=demand,status=r["status"],cost=r["cost"],
                                 seconds=perf_counter()-started,queries=r["queries"]))
        print(n,"complete",flush=True)
    with (OUT/"dense_qualified.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    main()

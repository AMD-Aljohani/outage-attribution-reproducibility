"""Equal-wall-budget comparisons with graph enumeration and witness screening."""
import csv
import signal
from pathlib import Path
from time import perf_counter

import numpy as np

from certificates import analyze
from exact_alignment import audit

OUT=Path(__file__).resolve().parents[1]/"output"
SECONDS=1.5


def expired(signum,frame):
    raise TimeoutError


def baseline(x,y):
    signal.signal(signal.SIGALRM,expired)
    start=perf_counter()
    signal.setitimer(signal.ITIMER_REAL,SECONDS)
    try:
        r=audit(x,y,-60,120,state_budget=1_000_000)
        return r[5],perf_counter()-start
    except TimeoutError:
        return {},perf_counter()-start
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)


def solved(roles):
    return sum(s!="unresolved" for s in roles.values())


def main():
    generator=np.random.default_rng(705361)
    rows=[]
    for regime in ("local","dense","boundary"):
        for n in (8,16,32,48):
            for rep in range(10):
                if regime=="local":
                    px=py=np.repeat(np.arange(n//4)*480,4)
                elif regime=="dense":
                    px=py=np.zeros(n,dtype=int)
                else:
                    px=np.r_[np.zeros(n//2,dtype=int),np.full(n//2,160)]
                    py=np.r_[np.full(n//2,-60),np.full(n//2,160)]
                if regime=="boundary":
                    xx=[(int(v),int(v+d)) for v,d in zip(px,generator.integers(0,60,n))]
                    yy=[(int(v-d),int(v)) for v,d in zip(py,generator.integers(0,60,n))]
                else:
                    xx=[]
                    yy=[]
                    for centre,out in [(px,xx),(py,yy)]:
                        for phase,radius in zip(centre+generator.integers(-90,91,n),
                                                generator.choice([5,15,35,75],n)):
                            out.append((int(phase-radius),int(phase+radius)))
                probed,_,_,probe_time=analyze(xx,yy,-60,120,exact=False)
                roles,_,calls,seconds=analyze(xx,yy,-60,120,seconds=SECONDS)
                old,old_time=baseline(xx,yy)
                for candidate in (probed,old):
                    assert all(v=="unresolved" or roles[e] in (v,"unresolved") for e,v in candidate.items())
                rows.append(dict(regime=regime,n=n,replicate=rep,edges=len(roles),solver=solved(roles),
                                 probes=solved(probed),enumeration=solved(old),smt_queries=calls,
                                 solver_seconds=seconds,probe_seconds=probe_time,enum_seconds=old_time,
                                 required=sum(v=="required" for v in roles.values()),
                                 optional=sum(v=="optional" for v in roles.values()),
                                 never_optimal=sum(v=="never_optimal" for v in roles.values())))
            print(regime,n,"total/classified:",sum(r["edges"] for r in rows[-10:]),
                  sum(r["solver"] for r in rows[-10:]),flush=True)
    with (OUT/"benchmark.csv").open("w",newline="") as stream:
        w=csv.DictWriter(stream,fieldnames=rows[0])
        w.writeheader();w.writerows(rows)


if __name__=="__main__":
    main()

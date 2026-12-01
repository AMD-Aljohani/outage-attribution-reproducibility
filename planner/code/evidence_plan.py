"""Exact minimum-cost nonadaptive plans over optimal-matching worlds."""
from dataclasses import dataclass
from math import ceil
from time import perf_counter

import z3

from certificates import Component


@dataclass(frozen=True)
class Observation:
    name: str
    cost: int
    clock: int | None = None
    episode: int | None = None
    # Values are the possible readouts under each assigned source. None is a
    # wildcard for genuinely unknown or unlinked evidence, including unmatched.
    signatures: tuple = ()


def count_at_most(variables,k):
    if k>=len(variables):
        return z3.BoolVal(True)
    if k<0:
        return z3.BoolVal(False)
    return z3.PbLe([(v,1) for v in variables],k)


def pb_result(solver,deadline,*conditions):
    if perf_counter()>=deadline:
        return z3.unknown
    solver.set(timeout=max(1,ceil((deadline-perf_counter())*1000)))
    return solver.check(*conditions)


class Conflicts:
    """Disagreeing optimal worlds over the identical graph family."""
    def __init__(self,x,y,a,b,target,observations):
        denominator=2*(len(x)+len(y))+1
        self.left=Component(x,y,a,b,prefix="yes_",grid_scale=denominator)
        self.right=Component(x,y,a,b,prefix="no_",grid_scale=denominator)
        self.target=target
        self.observations=tuple(observations)
        self.solver=z3.Solver()
        self.solver.add(*self.left.solver.assertions(),*self.right.solver.assertions())
        # Matching all vertices on a side is implied when the necessary
        # subgraph already saturates it. Expose these local equalities to
        # the solver rather than making it infer them through global duality.
        for component in (self.left,self.right):
            k=component.low_info[0]
            if k and k==component.n:
                for i in range(component.n):
                    row=[(v,1) for (u,_),v in component.mvar.items() if u==i]
                    self.solver.add(z3.PbEq(row,1))
            if k and k==component.m:
                for j in range(component.m):
                    row=[(v,1) for (_,w),v in component.mvar.items() if w==j]
                    self.solver.add(z3.PbEq(row,1))
        self.solver.add(self.left.mvar.get(target,z3.BoolVal(False)),
                        z3.Not(self.right.mvar.get(target,z3.BoolVal(False))))
        if len({o.name for o in observations})!=len(observations):
            raise ValueError("Observation names must be unique")
        for o in observations:
            if not isinstance(o.cost,int) or o.cost<0:
                raise ValueError("Costs must be nonnegative integer ticks")
            if o.clock is not None and (o.episode is not None or not 0<=o.clock<len(x)+len(y)):
                raise ValueError("Invalid clock observation")
            if o.episode is not None and (not 0<=o.episode<len(x) or len(o.signatures)!=len(y)):
                raise ValueError("Invalid source-dependent observation")
        self.differences=[z3.Bool(f"disjoint_{k}") for k in range(len(observations))]
        for v,o in zip(self.differences,self.observations):
            self.solver.add(v==self._expression(o))

    def _expression(self,o):
        if o.clock is not None:
            return self.left.t[o.clock]!=self.right.t[o.clock]
        if o.episode is None:
            return z3.BoolVal(False)
        # A wildcard can share a readout with every nonempty signature.
        # An unmatched episode is a wildcard unless a separately verified
        # absence observation has been modeled.
        def codes(c):
            labelled=[(c.mvar[o.episode,j],tuple(sig))
                      for j,sig in enumerate(o.signatures)
                      if (o.episode,j) in c.mvar and sig is not None]
            if any(not sig for _,sig in labelled):
                raise ValueError("Each non-wildcard signature must be nonempty")
            known=z3.Or(*(v for v,_ in labelled))
            alpha={token for _,sig in labelled for token in sig}
            possible={token:z3.Or(*(v for v,sig in labelled if token in sig)) for token in alpha}
            return known,possible
        lk,lp=codes(self.left)
        rk,rp=codes(self.right)
        return z3.And(lk,rk,*(z3.Not(z3.And(lp[k],rp[k])) for k in sorted(lp.keys()&rp.keys())))

    def separate(self,selected,demand,deadline):
        choices=[self.differences[k] for k in selected]
        status=pb_result(self.solver,deadline,count_at_most(choices,demand-1))
        if status!=z3.sat:
            return ("identified" if status==z3.unsat else "timeout"),None
        model=self.solver.model()
        l,r=self.left.inspect(model),self.right.inspect(model)
        hit=set()
        left_matches=dict(l.matched)
        right_matches=dict(r.matched)
        for k,o in enumerate(self.observations):
            if o.clock is not None:
                disjoint=l.times[o.clock]!=r.times[o.clock]
            elif o.episode in left_matches and o.episode in right_matches:
                a=o.signatures[left_matches[o.episode]]
                b=o.signatures[right_matches[o.episode]]
                disjoint=a is not None and b is not None and set(a).isdisjoint(b)
            else:
                disjoint=False
            if disjoint:
                hit.add(k)
        if len(hit&set(selected))>=demand or self.target not in l.matched or self.target in r.matched:
            raise RuntimeError("Invalid observation-conflict witness")
        return "conflict",(frozenset(hit),l,r)


def minimum_master(cuts,demand,costs,deadline):
    """Exact pseudo-Boolean cost minimization over accumulated witness cuts."""
    if not cuts:
        return ()
    n=len(costs)
    s=z3.Solver()
    use=[z3.Bool(f"q{i}") for i in range(n)]
    for edge in cuts:
        s.add(z3.PbGe([(use[i],1) for i in sorted(edge)],demand))
    terms=[(use[i],weight) for i,weight in enumerate(costs) if weight]
    # Full menu is feasible because each cut has at least demand elements.
    lo,hi=0,sum(costs)
    answer=tuple(range(n))
    while lo<hi:
        mid=(lo+hi)//2
        status=pb_result(s,deadline,z3.PbLe(terms,mid))
        if status==z3.unknown:
            return None
        if status==z3.unsat:
            lo=mid+1
        else:
            m=s.model()
            answer=tuple(i for i,v in enumerate(use) if z3.is_true(m.eval(v,model_completion=True)))
            hi=sum(costs[i] for i in answer)
    return answer


def greedy_master(cuts,demand,costs):
    chosen=set()
    while True:
        unmet=[edge for edge in cuts if len(chosen&edge)<demand]
        if not unmet:
            return tuple(sorted(chosen))
        gains={i:sum(i in edge for edge in unmet) for i in range(len(costs)) if i not in chosen}
        chosen.add(max(gains,key=lambda i:(bool(gains[i]) and not costs[i],
                                           gains[i]/max(1,costs[i]),-costs[i],-i)))


def plan(problem,demand=1,seconds=10,mode="exact",order=None):
    if demand<1:
        raise ValueError("Separation demand must be positive")
    start=perf_counter()
    deadline=start+seconds
    costs=tuple(o.cost for o in problem.observations)
    cuts=[]
    selected=()
    calls=0
    last=None
    # Feasibility-first prevents needless spending when the full menu fails.
    status,last=problem.separate(tuple(range(len(costs))),demand,deadline)
    calls+=1
    if status=="conflict":
        return dict(status="impossible",selected=None,cost=None,queries=calls,
                    seconds=perf_counter()-start,cuts=[],witness=last)
    if status=="timeout":
        return dict(status="timeout",selected=None,cost=None,queries=calls,
                    seconds=perf_counter()-start,cuts=[],witness=None)
    while True:
        if mode=="exact":
            selected=minimum_master(cuts,demand,costs,deadline)
        elif mode=="greedy":
            selected=greedy_master(cuts,demand,costs)
        elif mode=="random":
            i=0
            while any(len(set(order[:i])&c)<demand for c in cuts):
                i+=1
            selected=tuple(order[:i])
        else:
            raise ValueError("Unknown policy")
        status,last=("timeout",None) if selected is None else problem.separate(selected,demand,deadline)
        calls+=1
        if status!="conflict":
            return dict(status=status,selected=selected if status=="identified" else None,
                        cost=sum(costs[i] for i in selected) if status=="identified" else None,
                        queries=calls,seconds=perf_counter()-start,cuts=cuts,witness=last)
        hit=last[0]
        if len(hit)<demand:
            raise RuntimeError("Full-menu proof and counterexample conflict")
        cuts.append(hit)

"""Temporal edge and group certificates using exact integer SMT feasibility."""
from collections import deque
from dataclasses import dataclass
from fractions import Fraction
from math import ceil
from time import perf_counter

import numpy as np
import z3
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from exact_alignment import components


def static_roles(graph):
    """Return matching size, edges allowed and edges forced in a fixed graph."""
    n, m = graph.shape
    i, j = linear_sum_assignment(~graph)
    pairs = [(int(u), int(v)) for u, v in zip(i, j) if graph[u, v]]
    chosen = set(pairs)
    used_left, used_right = {u for u, _ in pairs}, {v for _, v in pairs}
    arcs = {}
    adjacency, reverse = [[] for _ in range(n+m)], [[] for _ in range(n+m)]
    for u, v in zip(*np.nonzero(graph)):
        left, right = int(u), int(v)
        tail, head = (n+right, left) if (left, right) in chosen else (left, n+right)
        arcs[left, right] = tail, head
        adjacency[tail].append(head)
        reverse[head].append(tail)

    def reachable(graph_list, starts):
        seen = set(starts)
        todo = deque(seen)
        while todo:
            for dst in graph_list[todo.popleft()]:
                if dst not in seen:
                    seen.add(dst)
                    todo.append(dst)
        return seen

    if arcs:
        src, dst = zip(*arcs.values())
        sparse = csr_matrix((np.ones(len(src), dtype=bool), (src, dst)), shape=(n+m,n+m))
        _, scc = connected_components(sparse, directed=True, connection="strong")
    else:
        return 0, set(), set()
    from_free = reachable(adjacency, set(range(n))-used_left)
    to_free = reachable(reverse, {n+v for v in set(range(m))-used_right})
    flexible = {edge for edge, (tail, head) in arcs.items()
                if tail in from_free or head in to_free or scc[tail] == scc[head]}
    return len(pairs), chosen | flexible, chosen-flexible


@dataclass
class Witness:
    times: tuple
    matched: frozenset
    cover: frozenset


class Component:
    """Incremental exact model for one possible-graph component."""
    def __init__(self, x, y, a, b, load_solver=True, prefix="", grid_scale=None):
        self.box = list(x)+list(y)
        self.prefix = prefix
        self.n, self.m = len(x), len(y)
        self.a, self.b = a, b
        self.scale = grid_scale if grid_scale is not None else len(self.box)+1
        self.origin = min((lo for lo, _ in self.box), default=0)
        self.x = np.asarray(x, dtype=np.int64).reshape(-1,2)
        self.y = np.asarray(y, dtype=np.int64).reshape(-1,2)
        low = self.x[:,0,None]-self.y[None,:,1]
        high = self.x[:,1,None]-self.y[None,:,0]
        self.necessary = (low>=a)&(high<=b)
        self.possible = (low<=b)&(high>=a)
        self.edges = [(int(i),int(j)) for i,j in zip(*np.nonzero(self.possible))]
        self.low_info = static_roles(self.necessary)
        self.high_info = static_roles(self.possible)
        self.solver = None
        self.calls = 0
        if load_solver:
            self._load()

    def _load(self):
        count = len(self.box)
        s = z3.Solver()
        self.t = [z3.Int(f"{self.prefix}t{i}") for i in range(count)]
        self.c = [z3.Bool(f"{self.prefix}c{i}") for i in range(count)]
        self.mvar = {e:z3.Bool(f"{self.prefix}m{i}_{j}") for e in self.edges for i,j in [e]}
        incidence = [[] for _ in self.box]
        for k,(lo,hi) in enumerate(self.box):
            s.add(self.t[k]>=(lo-self.origin)*self.scale,
                  self.t[k]<=(hi-self.origin)*self.scale)
        for (i,j), mv in self.mvar.items():
            v = self.n+j
            difference = self.t[i]-self.t[v]
            eligible = z3.And(difference>=self.a*self.scale, difference<=self.b*self.scale)
            s.add(z3.Implies(mv,eligible),z3.Or(self.c[i],self.c[v],z3.Not(eligible)))
            incidence[i].append(mv)
            incidence[v].append(mv)
        for row in incidence:
            if len(row)>1:
                s.add(z3.PbLe([(v,1) for v in row],1))
        s.add(z3.PbEq([(v,1) for v in self.mvar.values()]+[(z3.Not(v),1) for v in self.c],count))
        self.solver = s

    def graph(self, times):
        differences = times[:self.n,None]-times[None,self.n:]
        return (differences>=self.a*self.scale)&(differences<=self.b*self.scale)

    def inspect(self, model):
        times = np.array([model.eval(t, model_completion=True).as_long() for t in self.t],dtype=np.int64)
        matches = frozenset(e for e,m in self.mvar.items() if z3.is_true(model.eval(m,model_completion=True)))
        cover = frozenset(k for k,c in enumerate(self.c) if z3.is_true(model.eval(c,model_completion=True)))
        if not all((lo-self.origin)*self.scale<=t<=(hi-self.origin)*self.scale
                   for (lo,hi),t in zip(self.box,times)):
            raise RuntimeError("Returned timestamps violate the input box")
        graph = self.graph(times)
        if (len(matches)!=len(cover)
            or len({u for u,_ in matches})!=len(matches)
            or len({v for _,v in matches})!=len(matches)
            or any(not graph[u,v] for u,v in matches)
            or any(i not in cover and self.n+j not in cover for i,j in zip(*np.nonzero(graph)))):
            raise RuntimeError("Invalid matching/cover certificate")
        return Witness(tuple(int(t) for t in times),matches,cover)

    def ask(self, condition, deadline):
        if perf_counter() >= deadline:
            return None, None
        self.calls += 1
        self.solver.set(timeout=max(1,ceil((deadline-perf_counter())*1000)))
        value = self.solver.check(condition)
        if value == z3.sat:
            return True, self.inspect(self.solver.model())
        return (False if value == z3.unsat else None),None

    def initialize(self, seed=223, probes=16):
        edges = set(self.edges)
        yes, yes_avoid = {}, {e:True for e in edges if not self.necessary[e]}
        lo, allowed_lo, forced_lo = self.low_info
        hi, allowed_hi, forced_hi = self.high_info
        if lo == hi:
            yes.update({e:True for e in allowed_lo})
            yes.update({e:False for e in edges-allowed_hi})
            yes_avoid.update({e:False for e in forced_hi})
            yes_avoid.update({e:True for e in edges-forced_lo})
        values = (np.asarray(self.box,dtype=np.int64)-self.origin)*self.scale
        rng = np.random.default_rng(seed)
        samples = [(values[:,0]+values[:,1])//2,values[:,0],values[:,1]]
        samples.extend(rng.integers(values[:,0],values[:,1]+1) for _ in range(probes))
        for sample in samples:
            self.propagate(sample,yes,yes_avoid)
        return yes,yes_avoid

    def propagate(self, times, yes, avoid):
        _, allowed, forced = static_roles(self.graph(np.asarray(times,dtype=np.int64)))
        for edge in self.edges:
            if edge in allowed:
                if yes.get(edge) is False:
                    raise RuntimeError("Inclusion witness conflicts with an infeasibility result")
                yes[edge]=True
            if edge not in forced:
                if avoid.get(edge) is False:
                    raise RuntimeError("Exclusion witness conflicts with an infeasibility result")
                avoid[edge]=True

    def classify(self, deadline, probes=16, exact=True):
        yes,avoid=self.initialize(probes=probes)
        witnesses={}
        for edge in self.edges:
            if not exact or perf_counter()>=deadline:
                break
            for include, known in [(True,yes),(False,avoid)]:
                if edge in known or yes.get(edge) is False:
                    continue
                if self.solver is None:
                    self._load()
                mv=self.mvar[edge]
                status,witness=self.ask(mv if include else z3.Not(mv),deadline)
                if status is not None:
                    known[edge]=status
                if witness:
                    witnesses[edge,include]=self.absolute(witness.times)
                    self.propagate(witness.times,yes,avoid)
        roles={}
        for edge in self.edges:
            allowed, removable=yes.get(edge),avoid.get(edge)
            roles[edge]=("never_optimal" if allowed is False else "required" if removable is False
                         else "optional" if allowed and removable else "unresolved")
        return roles,witnesses

    def absolute(self,times):
        return tuple(str(Fraction(int(t),self.scale)+self.origin) for t in times)

    def group(self, edges, deadline):
        """Return bounds on each optimum, as (min lower, min upper, max lower, max upper)."""
        group = [e for e in self.edges if e in edges]
        if not group:
            return (0,0,0,0)
        if self.solver is None:
            self._load()
        terms=[(self.mvar[e],1) for e in group]
        capacity=min(len({u for u,_ in group}),len({v for _,v in group}),self.high_info[0])
        min_lo,max_hi=0,capacity
        min_hi,max_lo=capacity,0
        while min_lo<min_hi and perf_counter()<deadline:
            k=(min_lo+min_hi)//2
            status,witness=self.ask(z3.PbLe(terms,k),deadline)
            if status is None:
                break
            if status:
                v=len(witness.matched & set(group))
                min_hi=min(min_hi,v)
                max_lo=max(max_lo,v)
            else:
                min_lo=k+1
        while max_lo<max_hi and perf_counter()<deadline:
            k=(max_lo+max_hi+1)//2
            status,witness=self.ask(z3.PbGe(terms,k),deadline)
            if status is None:
                break
            if status:
                v=len(witness.matched & set(group))
                max_lo=max(max_lo,v)
                min_hi=min(min_hi,v)
            else:
                max_hi=k-1
        return min_lo,min_hi,max_lo,max_hi


def analyze(x,y,a,b,seconds=10,probes=16,exact=True):
    edges=((np.asarray(x,dtype=int).reshape(-1,2)[:,0,None]-np.asarray(y,dtype=int).reshape(-1,2)[None,:,1]<=b)&
           (np.asarray(x,dtype=int).reshape(-1,2)[:,1,None]-np.asarray(y,dtype=int).reshape(-1,2)[None,:,0]>=a))
    start=perf_counter()
    roles,witnesses,calls={}, {},0
    for left,right in components(edges):
        module=Component([x[i] for i in left],[y[j] for j in right],a,b,load_solver=False)
        local,found=module.classify(start+seconds,probes,exact)
        roles.update({(left[i],right[j]):v for (i,j),v in local.items()})
        witnesses.update({(left[i],right[j],inc):v for ((i,j),inc),v in found.items()})
        calls+=module.calls
    return roles,witnesses,calls,perf_counter()-start


def ambiguity(x, y, a, b, edge, observed, seconds=10):
    """Can two maximum matchings disagree on an edge under the same observations?"""
    scale=2*(len(x)+len(y))+1
    first=Component(x,y,a,b,prefix="include_",grid_scale=scale)
    if edge not in first.mvar:
        return False,None,None
    second=Component(x,y,a,b,prefix="omit_",grid_scale=scale)
    if any(not 0<=v<len(first.box) for v in observed):
        raise ValueError("Observed vertex is outside the component")
    joint=z3.Solver()
    joint.add(*first.solver.assertions(),*second.solver.assertions())
    joint.add(first.mvar[edge],z3.Not(second.mvar[edge]))
    joint.add(*(first.t[v]==second.t[v] for v in observed))
    joint.set(timeout=ceil(seconds*1000))
    decision=joint.check()
    if decision!=z3.sat:
        return (False if decision==z3.unsat else None),None,None
    m=joint.model()
    incl,omit=first.inspect(m),second.inspect(m)
    if edge not in incl.matched or edge in omit.matched or any(incl.times[v]!=omit.times[v] for v in observed):
        raise RuntimeError("Invalid two-world ambiguity witness")
    return True,incl,omit

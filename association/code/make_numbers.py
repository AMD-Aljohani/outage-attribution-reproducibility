"""Write every number quoted in the manuscript as a LaTeX macro (numbers_study.tex)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT, DEST = map(Path, sys.argv[1:3])
m = {}


def put(k, v):
    m[k] = v


CL = pd.read_csv(OUT / "clusters.csv")
D = pd.read_csv(OUT / "methods.csv")
A = pd.read_csv(OUT / "agreement.csv").set_index("method")
EV = pd.read_csv(OUT / "events_text.csv")
L = pd.read_csv(OUT / "delays.csv")
S = pd.read_csv(OUT / "sensitivity.csv")
O = pd.read_csv(OUT / "omission.csv")
DS = pd.read_csv(OUT / "density_summary.csv", index_col=0)
cat = pd.read_csv(OUT / "catalogue.csv")
M = pd.read_csv(OUT / "episode_members.csv")

put("nClusters", len(CL))
put("nEpisodes", int((CL.kind == "D1 episode").sum()))
put("nTriggers", int((CL.kind != "D1 episode").sum()))
put("nMemberRows", int(CL.members.sum()))
put("nRecords", len(cat))
put("nIndex", int((cat.channel == "index").sum()))
put("nLegacy", int((cat.channel == "legacy").sum()))
for meth, key in [("temporal_point", "Point"), ("temporal_certified", "Cert"), ("text", "Text"), ("combined", "Comb")]:
    put(f"dec{key}", int(A.decided[meth]))
put("agreePointText", f"{A.vs_text_agree['temporal_point']}/{A.vs_text_n['temporal_point']}")
put("agreeCertText", f"{A.vs_text_agree['temporal_certified']}/{A.vs_text_n['temporal_certified']}")
put("agreeTextDoc", f"{A.vs_doc_agree['text']}/{A.vs_doc_n['text']}")
put("combRecord", int((~D.combined.str.startswith(("abstain", "provider:"))).sum()))
put("noCandidate", int((D.possible.isna()).sum()))
put("textNoCandidate", int(((D.possible.isna()) & (D.text != "abstain")).sum()))
put("unattributed", int(((D.possible.isna()) & (D.text == "abstain")).sum()))
put("decTriggersComb", int(((D.kind != "D1 episode") & ~D.combined.str.startswith(("abstain", "provider:"))).sum()))
k = 0.05 ** (1 / A.vs_text_n["temporal_point"])  # one-sided 95% Clopper-Pearson lower bound for n/n
put("agreeLowerBound", f"{k:.2f}")
# sensitivity
r = S[(S.band == "primary") & (S.tier == "mention") & (~S.dominance)]
for clock, kk in [("window", "W"), ("first_post", "F")]:
    for rad in [0, 15, 30, 60]:
        row = r[(r.clock == clock) & (r.radius == rad)].iloc[0]
        put(f"cert{kk}{rad}", int(row.temporal_certified_decided))
        put(f"sharp{kk}{rad}", int(row.sharp_lower))
        put(f"nec{kk}{rad}", int(row.necessary))
w = S[(S.band == "wide") & (S.clock == "window") & (S.radius == 30) & (S.tier == "mention") & (~S.dominance)].iloc[0]
put("certWide", int(w.temporal_certified_decided))
f = S[(S.band == "forward") & (S.clock == "window") & (S.radius == 30) & (S.tier == "mention") & (~S.dominance)].iloc[0]
put("pointForward", int(f.temporal_point_decided))
put("combForward", int(f.combined_record))
for tier in ["attr", "cause"]:
    t = S[(S.band == "primary") & (S.clock == "window") & (S.radius == 30) & (S.tier == tier) & (~S.dominance)].iloc[0]
    put(f"text{tier.title()}", int(t.text_decided))
    put(f"comb{tier.title()}", int(t.combined_record))
    put(f"agree{tier.title()}Doc", t.text_vs_doc)
# events
ea = EV[EV.tier == "attr"]
idx = ea[ea.channel == "index"].groupby("event").families.max()
leg = ea[ea.channel == "legacy"].groupby("event").families.max()
put("idxNamed", int((idx >= 3).sum()))
put("idxTotal", len(idx))
put("legNamed", int((leg >= 3).sum()))
put("legTotal", len(leg))
for e in ["C06", "C18", "C02", "C04", "C05", "C00"]:
    put(f"attr{e}", int(ea[ea.event == e].families.max()))
mn = EV[EV.tier == "mention"]
put("mentionCsix", int(mn[(mn.event == "C06")].families.max()))
# baseline firing of the >=3 rule in out-of-event windows (computed in study; recomputed here from stored tails)
# delays
keep = ea[ea.families >= 3].event
l = L[L.event.isin(keep)]
put("nLagFam", len(l))
put("nLagEv", l.event.nunique())
q = l.lag_min.quantile([.25, .5, .75, .9])
put("lagQone", f"{q[.25]:.0f}")
put("lagMed", f"{q[.5]:.0f}")
put("lagQthree", f"{q[.75]:.0f}")
put("lagNinety", f"{q[.9]:.0f}")
put("lagOver", f"{100 * (l.lag_min > 120).mean():.0f}")
put("lagOverTwo", f"{100 * (l.lag_min > 240).mean():.0f}")
first = l.groupby("event").lag_min.min()
put("firstMin", f"{first.min():.0f}")
put("firstMax", f"{first.max():.0f}")
put("firstMed", f"{first.median():.0f}")
put("firstIn", int(((first >= -60) & (first <= 120)).sum()))
# clocks
CL["t0"] = pd.to_datetime(CL.t0, utc=True, format="mixed")
CL["fp"] = pd.to_datetime(CL.first_post, utc=True, format="mixed")
off = ((CL.fp - CL.t0).dt.total_seconds() / 60)[CL.kind == "D1 episode"]
put("clockMin", f"{off.min():.0f}")
put("clockMax", f"{off.max():.0f}")
put("clockMed", f"{off.median():.0f}")
sem = cat[cat.semantics_spread_min > 0]
put("nSem", int((sem.id != "C17").sum()))  # excludes the rollout-to-declaration proxy interval
put("semMax", f"{sem[sem.id != 'C17'].semantics_spread_min.max():.0f}")
# omission
put("nOmit", len(O))
put("omitPoint", int((O.temporal_point_after != "none").sum()))
put("omitComb", int((O.combined_after == "abstain").sum()))
# density
top = DS.index.max()
put("densRate", f"{DS.per_day[top]:.1f}")
put("densPoint", f"{100 * DS.point_other[top]:.0f}")
put("densCertBase", f"{100 * DS.cert[0]:.0f}")
put("densCert", f"{100 * DS.cert[top]:.0f}")
put("densComb", f"{100 * DS.comb_record[top]:.0f}")
put("densProv", f"{100 * DS.comb_provider[top]:.0f}")
put("densOther", f"{100 * DS.comb_other[top]:.0f}")
# january
j = M[M.episode == 6]
put("janMembers", len(j))
put("janMS", int((j.mention_Microsoft | j.attr_Microsoft).sum()))
put("janMSmention", int(j.mention_Microsoft.sum()))
put("janCF", int((j.mention_Cloudflare | j.attr_Cloudflare | j.name_Cloudflare).sum()))
put("janRouting", int(j.scope_routing.sum()))
# uncatalogued
put("clUncat", int((CL.uncatalogued_families > 0).sum()))
put("clGeneric", int((CL.generic_only > 0).sum()))
put("silentShare", f"{100 * CL.silent_members.sum() / CL.members.sum():.0f}")

WORD = {"0": "zero", "1": "one", "2": "two", "3": "three", "4": "four", "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine"}


def name(k):
    """LaTeX macro names cannot contain digits: C06 -> Csix, W30 -> Wthirty."""
    import re
    special = {"30": "thirty", "15": "fifteen", "60": "sixty", "06": "six", "18": "eighteen", "02": "two",
               "04": "four", "05": "five", "00": "zero"}
    return re.sub(r"\d+", lambda mm: special.get(mm.group(0), "".join(WORD[c] for c in mm.group(0))), k)


with open(DEST, "w") as fh:
    for k, v in m.items():
        fh.write(f"\\newcommand{{\\{name(k)}}}{{{v}}}\n")
print(len(m), "macros")
for k, v in m.items():
    print(k, v)

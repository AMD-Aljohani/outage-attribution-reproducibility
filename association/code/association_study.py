"""Evidence-grounded association study on the pinned Vendor Status Watch archive.

Usage: association_study.py FEATURES_DIR REPLAY_OUT OUT_DIR HISTORY_DIR TRIGGERS_CSV

All outputs are text-free tables. Text rules:
  mention  unchanged rule of the original study: >=3 member families mention the provider
         (plurality); no self-exclusion. Fixed before this analysis.
  attr   provider named in a sentence that also describes an outage (self-family excluded)
  cause  provider named in a sentence with a causal connective (self-family excluded)
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parent))
from catalogue import load as load_catalogue  # noqa: E402
from exact_alignment import audit  # noqa: E402

MAIN = ["AWS", "Microsoft", "Google", "Cloudflare", "Salesforce"]
TIERS = ["mention", "attr", "cause"]
K_TEXT = 3
BANDS = {"primary": (-60, 120), "wide": (-120, 240), "forward": (0, 120)}
RADII = [0, 15, 30, 60, 120]
OTHER = {
    "Okta": r"\bokta\b", "Proofpoint": r"\bproofpoint\b", "Mimecast": r"\bmimecast\b", "Twilio": r"\btwilio\b",
    "SendGrid": r"\bsendgrid\b", "Stripe": r"\bstripe\b", "GitHub": r"\bgithub\b", "Fastly": r"\bfastly\b",
    "Akamai": r"\bakamai\b", "Zscaler": r"\bzscaler\b", "Apple": r"\bapple\b|\bicloud\b", "Zoom": r"\bzoom\b",
    "Slack": r"\bslack\b", "Atlassian": r"\batlassian\b|\bjira\b", "Oracle": r"\boracle\b|\boci\b",
    "DigitalOcean": r"\bdigitalocean\b", "Heroku": r"\bheroku\b", "Vercel": r"\bvercel\b", "OpenAI": r"\bopenai\b",
    "Anthropic": r"\banthropic\b", "Datadog": r"\bdatadog\b", "Auth0": r"\bauth0\b", "Mailgun": r"\bmailgun\b",
    "Meta": r"\bmeta\b|\bfacebook\b|\bwhatsapp\b|\binstagram\b", "Intuit": r"\bintuit\b|\bquickbooks\b",
    "Shopify": r"\bshopify\b", "Equinix": r"\bequinix\b", "Lumen": r"\blumen\b", "Verizon": r"\bverizon\b",
    "AT&T": r"\bat&t\b", "Comcast": r"\bcomcast\b", "Hetzner": r"\bhetzner\b", "OVH": r"\bovh\w*\b",
    "Plaid": r"\bplaid\b", "Workday": r"\bworkday\b", "ServiceNow": r"\bservicenow\b", "Zendesk": r"\bzendesk\b",
    "HubSpot": r"\bhubspot\b", "Mailchimp": r"\bmailchimp\b", "MongoDB": r"\bmongodb\b",
}
LINK = r"(?:due to|caused by|because of|related to|as a result of|stemming from|third[- ]party|upstream|provider|vendor|outage (?:at|with|from|affecting)|issue (?:at|with))"
_TEXT = {}


def minutes(ts):
    return (pd.to_datetime(ts, utc=True) - pd.Timestamp("2025-01-01", tz="UTC")).total_seconds() / 60


def uncatalogued(hist, keys):
    import json
    if not _TEXT:
        for f in sorted(hist.glob("*.json")):
            d = json.loads(f.read_text())
            for k, v in (d.get("incidents") or {}).items():
                _TEXT[(d["slug"], k)] = ((v.get("title") or "") + "\n" + (v.get("body") or "")).lower()
    found = set()
    for key in keys:
        for s in re.split(r"(?<=[.!?])\s+|\n+", _TEXT.get(key, "")):
            if re.search(LINK, s):
                found |= {n for n, p in OTHER.items() if re.search(p, s)}
    return found


def text_label(counts, dominance):
    top = max(counts, key=counts.get)
    second = sorted(counts.values())[-2]
    ok = counts[top] >= K_TEXT and counts[top] > second and (not dominance or counts[top] >= 2 * max(second, 1))
    return top if ok else "abstain"


def build_clusters(X, E, T, hist):
    clusters = [dict(cluster=f"E{k:02d}", kind="D1 episode", t0=r.t0, t1=r.t1) for k, r in E.iterrows()]
    for _, r in T.iterrows():
        t0, t1 = r.tau - pd.Timedelta(minutes=70), r.tau + pd.Timedelta(minutes=60)
        if any(c["t0"] - pd.Timedelta(hours=3) <= t0 <= c["t1"] + pd.Timedelta(hours=3) for c in clusters):
            continue
        clusters.append(dict(cluster=f"T{r.tau:%m%d}", kind="sub-threshold trigger", t0=t0, t1=t1))
    C = pd.DataFrame(clusters).sort_values("t0").reset_index(drop=True)
    rows = []
    for _, c in C.iterrows():
        sub = X[(X.start >= c.t0) & (X.start < c.t1)]
        fam = sub.groupby("family")
        row = dict(cluster=c.cluster, kind=c.kind, t0=c.t0, t1=c.t1, members=fam.ngroups,
                   first_post=sub.start.min())
        for tier in TIERS:
            for p in MAIN:
                row[f"{tier}_{p}"] = int(fam[f"{tier}_{p}"].any().sum())
        named_any = fam[[f"attr_{p}" for p in MAIN]].any().any(axis=1)
        generic = fam.generic_upstream.any()
        row["generic_only"] = int((generic & ~named_any).sum())
        others = {}
        for _, g in fam:
            for nm in uncatalogued(hist, list(zip(g.slug, g.id))):
                others[nm] = others.get(nm, 0) + 1
        row["uncatalogued"] = ";".join(f"{k}:{v}" for k, v in sorted(others.items(), key=lambda kv: (-kv[1], kv[0])))
        row["uncatalogued_families"] = sum(others.values())
        row["silent_members"] = int((~named_any & ~generic).sum())
        for tier in TIERS:
            counts = {p: row[f"{tier}_{p}"] for p in MAIN}
            row[f"label_{tier}"] = text_label(counts, dominance=False)
            row[f"label_{tier}_dom"] = text_label(counts, dominance=True)
        rows.append(row)
    return pd.DataFrame(rows)


def timing(CL, cat, r, band, clock):
    on = [minutes(c.t0 if clock == "window" else c.first_post) for _, c in CL.iterrows()]
    x = np.array([(o - r, o + r) for o in on]).round().astype(int)
    y = np.array([(lo - r, hi + r) for lo, hi in zip(cat.lo, cat.hi)]).round().astype(int)
    coarse, lower, upper, complete, _, roles = audit(x, y, *band, state_budget=2_000_000)
    xm, ym = x.mean(axis=1), y.mean(axis=1)
    g0 = (xm[:, None] - ym[None, :] >= band[0]) & (xm[:, None] - ym[None, :] <= band[1])
    rr, cc = linear_sum_assignment(~g0)
    point = {i: j for i, j in zip(rr, cc) if g0[i, j]}
    return roles, point, dict(necessary=coarse, sharp_lower=lower, upper=upper, complete=complete)


def decide(CL, cat, roles, point, tier="mention", dominance=False):
    lab = f"label_{tier}_dom" if dominance else f"label_{tier}"
    out = []
    for i, c in CL.iterrows():
        possible = [j for j in range(len(cat)) if (i, j) in roles]
        req = [j for j in possible if roles[(i, j)] == "required"]
        provs = {j: cat.iloc[j].providers.split("|") for j in possible}
        support = [j for j in possible if c[lab] in provs[j]]
        top = c[f"{tier}_{c[lab]}"] if c[lab] != "abstain" else 0
        if c[lab] == "abstain" or not support or c.uncatalogued_families >= top:
            comb = "abstain"
        elif len(support) == 1:
            comb = cat.iloc[support[0]].id
        else:
            comb = "provider:" + c[lab]
        out.append(dict(cluster=c.cluster, kind=c.kind, members=c.members,
                        possible=";".join(cat.iloc[j].id for j in possible),
                        temporal_point=cat.iloc[point[i]].id if i in point else "none",
                        temporal_certified=cat.iloc[req[0]].id if len(req) == 1 else "abstain",
                        temporal_nonmaximal="abstain", text=c[lab], combined=comb))
    return pd.DataFrame(out)


def providers_of(cat, rid):
    if rid in ("abstain", "none"):
        return None
    if rid.startswith("provider:"):
        return [rid.split(":", 1)[1]]
    return cat.set_index("id").providers[rid].split("|")


def agreement(D, cat):
    """Each method is compared only with a reference built from a channel it does not use."""
    rows = []
    doc = {r.cluster: sorted({p for e in r.possible.split(";") if e for p in providers_of(cat, e)})
           for r in D.itertuples()}
    txt = dict(zip(D.cluster, D.text))
    for method in ["temporal_point", "temporal_certified", "text", "combined"]:
        prov = {cl: ([v] if method == "text" else providers_of(cat, v)) for cl, v in zip(D.cluster, D[method])
                if v not in ("abstain", "none")}
        both = [cl for cl in prov if txt[cl] != "abstain"]
        with_doc = [cl for cl in prov if doc[cl]]
        rows.append(dict(method=method, decided=len(prov), abstained=len(D) - len(prov),
                         vs_text_n=len(both), vs_text_agree=sum(txt[cl] in prov[cl] for cl in both),
                         vs_text_valid=method in ("temporal_point", "temporal_certified"),
                         vs_doc_n=len(with_doc), vs_doc_agree=sum(bool(set(prov[cl]) & set(doc[cl])) for cl in with_doc),
                         vs_doc_valid=method == "text"))
    return pd.DataFrame(rows)


def event_text(X, cat):
    rows, lags = [], []
    grid = np.arange(X.t.min() + 60, X.t.max() - 720, 60.0)
    for tier in TIERS:
        for p in MAIN:
            own = cat[cat.providers.str.contains(p)]
            hits = X.loc[X[f"{tier}_{p}"], ["t", "family"]].sort_values("t")
            excl = np.zeros(len(grid), dtype=bool)
            for lo in own.lo:
                excl |= np.abs(grid - lo) < 2220
            tt, ff = hits.t.values, hits.family.values
            base = np.array([len(set(ff[(tt >= g - 60) & (tt < g + 720)])) for g in grid[~excl]])
            for _, e in own.iterrows():
                sel = (tt >= e.lo - 60) & (tt < e.lo + 720)
                n = len(set(ff[sel]))
                rows.append(dict(tier=tier, event=e.id, provider=p, channel=e.channel, families=n,
                                 baseline_mean=round(base.mean(), 3), baseline_q99=float(np.quantile(base, .99)),
                                 windows=len(base), tail_rank=round((1 + (base >= n).sum()) / (1 + len(base)), 4)))
                if tier == "attr":
                    first = hits[sel].groupby("family").t.min() - e.lo
                    for fam, lag in first.items():
                        lags.append(dict(event=e.id, provider=p, family=fam, lag_min=round(lag, 1),
                                         lag_from_high_min=round(lag - (e.hi - e.lo), 1)))
    return pd.DataFrame(rows), pd.DataFrame(lags)


def omission_test(CL, cat, r=30, band=(-60, 120)):
    """Remove the record chosen by the combined rule; does each method still assign something?"""
    roles, point, _ = timing(CL, cat, r, band, "window")
    base = decide(CL, cat, roles, point)
    rows = []
    for _, b in base.iterrows():
        if b.combined.startswith(("abstain", "provider:")):
            continue
        reduced = cat[cat.id != b.combined].reset_index(drop=True)
        ro, po, _ = timing(CL, reduced, r, band, "window")
        d = decide(CL, reduced, ro, po).set_index("cluster").loc[b.cluster]
        rows.append(dict(cluster=b.cluster, removed=b.combined, temporal_point_after=d.temporal_point,
                         temporal_certified_after=d.temporal_certified, combined_after=d.combined))
    return pd.DataFrame(rows)


def density_test(CL, cat, reps=100, seed=20261130):
    """Add decoy records with providers drawn from the catalogue's provider mix."""
    rng = np.random.default_rng(seed)
    roles, point, _ = timing(CL, cat, 30, BANDS["primary"], "window")
    base = decide(CL, cat, roles, point).set_index("cluster")
    target = base[~base.combined.str.startswith(("abstain", "provider:"))].index.tolist()
    provs = cat.providers.str.split("|").str[0].tolist()
    lo, hi = cat.lo.min() - 30 * 1440, cat.hi.max() + 30 * 1440
    rows = []
    for m in [0, 100, 200, 400, 800, 1600]:
        for rep in range(reps if m else 1):
            t = rng.uniform(lo, hi, m)
            decoy = pd.DataFrame(dict(id=[f"D{k}" for k in range(m)], providers=rng.choice(provs, m), lo=t, hi=t))
            aug = pd.concat([cat[["id", "providers", "lo", "hi"]], decoy], ignore_index=True)
            ro, po, _ = timing(CL, aug, 30, BANDS["primary"], "window")
            d = decide(CL, aug, ro, po).set_index("cluster")
            for cl in target:
                rows.append(dict(decoys=m, rep=rep, cluster=cl, original=base.combined[cl],
                                 temporal_point=d.temporal_point[cl], temporal_certified=d.temporal_certified[cl],
                                 combined=d.combined[cl]))
    return pd.DataFrame(rows)


def main():
    feat, replay, out, hist, trig = map(Path, sys.argv[1:6])
    out.mkdir(parents=True, exist_ok=True)
    X = pd.read_pickle(feat / "incident_features.pkl")
    X["t"] = X.start.map(minutes)
    cat = load_catalogue()
    cat["lo"], cat["hi"] = cat.onset_low.map(minutes), cat.onset_high.map(minutes)
    E = pd.read_csv(feat / "episodes_merged.csv", parse_dates=["t0", "t1"])
    T = pd.read_csv(trig, parse_dates=["tau"])

    EV, LAG = event_text(X, cat)
    EV.to_csv(out / "events_text.csv", index=False)
    LAG.to_csv(out / "delays.csv", index=False)

    CL = build_clusters(X, E, T, hist)
    CL.to_csv(out / "clusters.csv", index=False)

    roles, point, bounds = timing(CL, cat, 30, BANDS["primary"], "window")
    D = decide(CL, cat, roles, point)
    D.to_csv(out / "methods.csv", index=False)
    A = agreement(D, cat)
    A.to_csv(out / "agreement.csv", index=False)

    pairs = []
    for (i, j), role in sorted(roles.items()):
        c, e = CL.iloc[i], cat.iloc[j]
        pv = e.providers.split("|")
        support = {t: max(c[f"{t}_{p}"] for p in pv) for t in TIERS}
        comp = {t: max([c[f"{t}_{p}"] for p in MAIN if p not in pv] + [0]) for t in TIERS}
        lab = ("supported" if support["mention"] >= K_TEXT and support["mention"] > comp["mention"] else
               "conflicting" if comp["mention"] >= K_TEXT and comp["mention"] > support["mention"] else
               "no text evidence" if support["attr"] == 0 and comp["attr"] == 0 else "weak or mixed")
        pairs.append(dict(cluster=c.cluster, kind=c.kind, event=e.id, providers=e.providers, channel=e.channel,
                          documentation=e.documentation, role_r30=role, nominal_match=point.get(i) == j,
                          **{f"support_{t}": support[t] for t in TIERS}, **{f"competitor_{t}": comp[t] for t in TIERS},
                          uncatalogued_families=c.uncatalogued_families, evidence_label=lab, source=e.source))
    pd.DataFrame(pairs).to_csv(out / "benchmark_pairs.csv", index=False)

    sens = []
    for band_name, band in BANDS.items():
        for clock in ["window", "first_post"]:
            for r in RADII:
                ro, po, bd = timing(CL, cat, r, band, clock)
                for tier in TIERS:
                    for dom in (False, True):
                        d = decide(CL, cat, ro, po, tier, dom)
                        a = agreement(d, cat).set_index("method")
                        sens.append(dict(band=band_name, clock=clock, radius=r, tier=tier, dominance=dom, **bd,
                                         **{f"{m}_decided": int(a.decided[m]) for m in a.index},
                                         point_vs_text=f"{a.vs_text_agree['temporal_point']}/{a.vs_text_n['temporal_point']}",
                                         certified_vs_text=f"{a.vs_text_agree['temporal_certified']}/{a.vs_text_n['temporal_certified']}",
                                         text_vs_doc=f"{a.vs_doc_agree['text']}/{a.vs_doc_n['text']}",
                                         combined_record=int((~d.combined.str.startswith(("abstain", "provider:"))).sum())))
    pd.DataFrame(sens).to_csv(out / "sensitivity.csv", index=False)
    omission_test(CL, cat).to_csv(out / "omission.csv", index=False)
    density_test(CL, cat).to_csv(out / "density.csv", index=False)
    print(bounds)
    print(D.to_string())
    print(A.to_string())


if __name__ == "__main__":
    main()

"""Time-aware external evaluation on independent status-feed histories (frozen protocol).

Usage: external_eval.py FEEDS_DIR PROTOCOL_JSON OUT_DIR
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_extract as ex  # noqa: E402  (development-study lexicon, unchanged)

FEEDS, PROTO, OUT = Path(sys.argv[1]), json.load(open(sys.argv[2])), Path(sys.argv[3])
P = ["AWS", "Microsoft", "Google", "Cloudflare", "Salesforce"]
PROV = {"cloudflare": "Cloudflare", "gcp": "Google", "aws": "AWS"}
DOWN = ["atlassian", "github", "netlify", "digitalocean", "chatgpt"]
BAND, R = PROTO["r9_rule"]["band"], PROTO["r9_rule"]["radius"]
B = PROTO["bayes"]
KDE = gaussian_kde(np.array(B["lag_sample_min"]))
W0, W1 = B["window_min"]
G = 1.0 / (W1 - W0)
MAINT = re.compile(r"maintenance|scheduled", re.I)
HORIZONS = [0, 30, 60, 120, "final"]
FAR = pd.Timestamp("2100-01-01", tz="UTC")
# Uncatalogued-name check of the frozen rule (Definition 1; patterns copied verbatim from association/code/association_study.py).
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
SELF = {"github": "GitHub", "atlassian": "Atlassian", "digitalocean": "DigitalOcean", "chatgpt": "OpenAI"}


def uncatalogued(text, source, self_exclude=True):
    """Names outside the catalogue that appear in a sentence with a causal/upstream connective.
    A downstream vendor's own name is not an upstream (self-exclusion, as for catalogue providers in the development study)."""
    found = set()
    for s in re.split(r"(?<=[.!?])\s+|\n+", text.lower()):
        if re.search(LINK, s):
            found |= {n for n, p in OTHER.items() if re.search(p, s)}
    if self_exclude:
        found.discard(SELF.get(source))
    return found


def ts(x):
    return pd.to_datetime(x, utc=True, errors="coerce", format="mixed")


def load():
    I = pd.read_pickle(FEEDS / "incidents.pkl")
    U = pd.read_pickle(FEEDS / "updates.pkl")
    A = pd.read_pickle(FEEDS / "aws.pkl")
    for c in ["created_at", "started_at", "resolved_at"]:
        I[c] = ts(I[c])
    I["seen"] = pd.to_datetime(I.first_seen, unit="s", utc=True)
    U["created"] = ts(U.created_at)
    U["seen"] = pd.to_datetime(U.first_seen, unit="s", utc=True)
    I = I[~I.name.fillna("").str.contains(MAINT) & (I.impact.fillna("") != "maintenance")]
    up = I[I.source.isin(["cloudflare", "gcp"])].copy()
    up["provider"] = up.source.map(PROV)
    up["lo"] = up[["created_at", "started_at"]].min(axis=1)
    up["hi"] = up.created_at
    up["end"] = up.resolved_at.fillna(up.created_at + pd.Timedelta(hours=6))
    A = A[~A.name.fillna("").str.contains(MAINT)].copy()
    A["provider"], A["lo"], A["hi"] = "AWS", A.created_at, A.created_at
    A["seen"] = pd.to_datetime(A.first_seen, unit="s", utc=True)
    A["end"] = A.created_at + pd.Timedelta(hours=6)
    up = pd.concat([up[["incident", "provider", "lo", "hi", "end", "seen"]],
                    A[["incident", "provider", "lo", "hi", "end", "seen"]]], ignore_index=True).dropna(subset=["lo"])
    cover = up.groupby("provider").lo.agg(["min", "max"])
    down = I[I.source.isin(DOWN)].dropna(subset=["created_at"]).copy()
    down = down[down.created_at >= up.lo.min()]
    return down, U, up, cover


UG = {}


def cutoff(d, h):
    """Information cutoff for horizon h. Origin = the incident's first observation (scraper commit time),
    not its vendor-stated creation time; the final horizon sees everything."""
    return FAR if h == "final" else d.seen + pd.Timedelta(minutes=h)


def text_at(d, U, h):
    """(text, cutoff). Title as first observed; updates first observed at or before the cutoff, in the
    text they had when first observed. No update after the cutoff is ever used (no fallback)."""
    if not UG:
        UG.update({k: g.sort_values(["seen", "created"], kind="mergesort") for k, g in U.groupby("incident")})
    u = UG.get(d.incident, U.iloc[:0])
    if h == "final":
        return (d.final_name or "") + "\n" + "\n".join(u.body_last), FAR
    cut = cutoff(d, h)
    v = u[u.seen <= cut]
    return (d["name"] or "") + "\n" + "\n".join(v.body_first), cut


def names(text, tier):
    f = ex.features(text, "downstream")
    key = tier
    return {p for p in P if f[f"{key}_{p}"]}, f


def reference(down, U, up, cover):
    rows = []
    for _, d in down.iterrows():
        txt, _ = text_at(d, U, "final")
        named, f = names(txt, "attr")
        start = d.created_at
        stop = d.resolved_at if pd.notna(d.resolved_at) else start + pd.Timedelta(hours=6)
        cand = up[(up.lo <= stop + pd.Timedelta(minutes=60)) & (up.end >= start - pd.Timedelta(minutes=60))]
        cat_named = [p for p in named if p in cover.index]
        ver = cand[cand.provider.isin(cat_named)]
        if len(cat_named) == 1 and len(ver):
            lab, prov = "verified", cat_named[0]
        elif named or f["generic_upstream"]:
            lab, prov = "uncertain", ";".join(sorted(named)) or "generic"
        else:
            lab, prov = "negative", ""
        rows.append(dict(incident=d.incident, source=d.source, t0=start, label=lab, provider=prov,
                         verified_records=";".join(ver.incident)))
    return pd.DataFrame(rows)


def decide(d, up_h, text_named, t0, uncat=frozenset()):
    lag_mid = (t0 - (up_h.lo + (up_h.hi - up_h.lo) / 2)).dt.total_seconds() / 60
    lo_lag = (t0 - pd.Timedelta(minutes=R) - (up_h.hi + pd.Timedelta(minutes=R))).dt.total_seconds() / 60
    hi_lag = (t0 + pd.Timedelta(minutes=R) - (up_h.lo - pd.Timedelta(minutes=R))).dt.total_seconds() / 60
    inband = up_h[(lag_mid >= BAND[0]) & (lag_mid <= BAND[1])]
    point = inband.loc[lag_mid[inband.index].abs().idxmin()] if len(inband) else None
    possible = up_h[(hi_lag >= BAND[0]) & (lo_lag <= BAND[1])]
    necessary = up_h[(lo_lag >= BAND[0]) & (hi_lag <= BAND[1])]
    cert = necessary.iloc[0] if len(possible) == 1 and len(necessary) == 1 else None
    nm = text_named & set(P)
    naming = next(iter(nm)) if len(nm) == 1 else None
    comb = None
    if naming is not None and not uncat:  # Definition 1: abstain if uncatalogued causal mentions >= provider mentions (k=1)
        S = possible[possible.provider == naming]
        comb = S.iloc[0].incident if len(S) == 1 else ("provider:" + naming if len(S) > 1 else None)
    win = up_h[(lag_mid >= W0) & (lag_mid <= W1)]
    lw = lag_mid[win.index].values
    f = KDE(lw) if len(win) else np.array([])
    pi, t1, t0n = B["prior_pi"], B["theta1"], B["theta0"]
    out = {}
    for name, use_text in [("bayes_time", False), ("bayes_text_time", True)]:
        if not len(win):
            out[name] = (None, 0.0)
            continue
        # cause c (prior pi/N) versus no catalogued cause (1-pi); lags of non-causal records ~ uniform G
        # P(observed naming | cause = record of provider q): q named -> theta1; nothing named -> 1-theta1;
        # another provider named -> chance naming theta0. Null: chance naming theta0 or none 1-theta0.
        tc = np.array([(t1 if q in nm else (1 - t1) if not nm else t0n) for q in win.provider]) if use_text else np.ones(len(win))
        t_null = (t0n if nm else 1 - t0n) if use_text else 1.0
        s = (pi / len(win)) * (f / G) * tc
        s_null = (1 - pi) * t_null
        post = s / (s.sum() + s_null)
        k = int(np.argmax(post))
        out[name] = (win.iloc[k].incident, float(post[k]))
    return dict(point=None if point is None else point.incident, certified=None if cert is None else cert.incident,
                naming=naming, combined=comb, **{k: v[0] for k, v in out.items()}, **{k + "_p": v[1] for k, v in out.items()})


def run(down, U, up, ref, horizons=HORIZONS, shift=0, drop=None, decoys=None, flip=None, tier="mention", self_exclude=True):
    rows = []
    rec_prov = dict(zip(up.incident, up.provider))
    upx = up if drop is None else up[~up.incident.isin(drop)]
    if decoys is not None:
        upx = pd.concat([upx, decoys], ignore_index=True)
        rec_prov.update(dict(zip(decoys.incident, decoys.provider)))
    R_ = ref.set_index("incident")
    for _, d in down.iterrows():
        r = R_.loc[d.incident]
        for h in horizons:
            txt, cut = text_at(d, U, h)
            nm, _ = names(txt, tier)
            unc = uncatalogued(txt, d.source, self_exclude)
            if flip is not None and d.incident in flip:
                nm = {flip[d.incident]}
            t0 = d.created_at + pd.Timedelta(minutes=shift)  # association timestamp (vendor-stated onset)
            up_h = upx[(upx.seen <= cut) & (upx.lo <= t0 + pd.Timedelta(minutes=W1)) & (upx.hi >= t0 - pd.Timedelta(minutes=W1))]
            dec = decide(d, up_h, nm, t0, frozenset(unc))
            rows.append(dict(incident=d.incident, source=d.source, horizon=str(h), label=r.label, ref_provider=r.provider,
                             verified=r.verified_records, cut=cut, obs_delay_min=(d.seen - d.created_at).total_seconds() / 60,
                             uncatalogued=";".join(sorted(unc)), **dec))
    D = pd.DataFrame(rows)
    D.attrs["rec_prov"] = rec_prov
    return D


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    down, U, up, cover = load()
    ref = reference(down, U, up, cover)
    ref.to_csv(OUT / "reference.csv", index=False)
    print(ref.label.value_counts().to_dict(), ref[ref.label == "verified"].provider.value_counts().to_dict(), flush=True)
    up.assign(lo=up.lo.astype(str), hi=up.hi.astype(str), end=up.end.astype(str), seen=up.seen.astype(str)).to_csv(OUT / "catalogue_external.csv", index=False)
    D = run(down, U, up, ref)
    D.to_pickle(OUT / "decisions.pkl")


if __name__ == "__main__":
    main()

"""Extract downstream evidence features from the pinned Vendor Status Watch archive.

Inputs: history directory of the pinned archive and the replay outputs
(ss2_inc_all.pkl, ss2_families_all.pkl, ss2_episodes_all.pkl).
Outputs: text-free feature tables (no vendor prose is written).
"""
import json
import re
import sys
from pathlib import Path

import pandas as pd

HIST, REPLAY, OUT = map(Path, sys.argv[1:4])
OUT.mkdir(parents=True, exist_ok=True)

# Provider lexicon. Product names are included only when they identify the provider's
# own infrastructure or hosted service. The family that *is* the provider is excluded.
PROVIDERS = {
    "AWS": r"\b(?:aws|amazon web services|amazon s3|amazon ec2|ec2|dynamodb|cloudfront|amazon sqs|amazon rds|use1-az\d|us-east-1|us-west-2|me-central-1|eu-west-1)\b",
    "Microsoft": r"\b(?:azure|microsoft|m365|o365|office ?365|outlook|exchange online|sharepoint|ms teams|microsoft teams|entra|front door|afd)\b",
    "Google": r"\b(?:gcp|google cloud|google workspace|gmail|google meet|google drive|us-central1(?:-[a-f])?|us-west1)\b",
    "Cloudflare": r"\bcloudflare\b",
    "Salesforce": r"\bsalesforce\b",
}
SELF_FAMILY = {"AWS": {"amazon.com"}, "Microsoft": {"microsoft.com"}, "Google": {"google.com"},
               "Cloudflare": {"cloudflarestatus.com"}, "Salesforce": set()}
# Pre-specified rule inherited unchanged from the original measurement study (detector/code/analysis2.py).
BASE_PAT = {"AWS": r"\b(?:aws|amazon web services)\b",
          "Microsoft": r"\b(?:azure|microsoft|m365|office 365|outlook|front door|afd)\b",
          "Google": r"\b(?:gcp|google cloud)\b", "Cloudflare": r"\bcloudflare\b", "Salesforce": r"\bsalesforce\b"}
OUTAGE = r"(?:outage|incident|disruption|degrad|issue|problem|\bdown\b|unavailab|resolved|recover|impact|delay|fail|error|interrupt)"
GENERIC = r"\b(?:third[- ]party|upstream|cloud provider|hosting provider|infrastructure provider|service provider|our provider|a provider|vendor|dns provider|cdn provider|isp|carrier|partner)\b"
CAUSAL = r"(?:due to|caused by|because of|related to|as a result of|stemming from|outage (?:at|with|from|affecting)|issue (?:at|with)|incident (?:at|with)|disruption (?:at|with|to)|impacting|affecting|degradation (?:at|with|of)|experiencing)"
REGION = r"\b(?:(?:us|eu|ap|me|sa|ca|af|il|mx)-(?:east|west|central|north|south|northeast|southeast|northwest|southwest)-\d(?:-[a-z]+)?|use1-az\d|mec1-az\d|us-central1(?:-[a-f])?|us-west1|east us ?2?|west us ?\d?|west europe|north europe)\b"
INCIDENT_ID = r"\b(?:MO|EX|TM|SP|IT|OD|DZ|FL|PL|CS|MM)\d{6,7}\b|\btracking id[: ]+[A-Z0-9_-]{5,}"
SCOPE = {
    "dns": r"\bdns\b|name resolution",
    "routing": r"\bbgp\b|rout(?:e|ing)\b|route leak|prefix",
    "network": r"\bnetwork|connectivity|packet loss|latency|timeouts?\b",
    "edge_cdn": r"\bcdn\b|\bedge\b|cache|purge",
    "auth": r"\blog ?in\b|sign[- ]?in|\bsso\b|authenticat",
    "email": r"\bemail|\bmail\b|smtp|outlook",
    "api": r"\bapi\b|webhook",
}


def load_text():
    body = {}
    for f in sorted(HIST.glob("*.json")):
        d = json.loads(f.read_text())
        for k, v in (d.get("incidents") or {}).items():
            body[(d["slug"], k)] = ((v.get("title") or "") + "\n" + (v.get("body") or ""), v.get("state") or "", v.get("url") or "")
    return body


def sentences(text):
    return [s for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]


def features(text, family):
    low = text.lower()
    row = {}
    sents = [s.lower() for s in sentences(text)]
    for p, pat in PROVIDERS.items():
        hit = family not in SELF_FAMILY[p] and re.search(pat, low) is not None
        row[f"name_{p}"] = hit
        row[f"cause_{p}"] = hit and any(re.search(pat, s) and re.search(CAUSAL, s) for s in sents)
        row[f"attr_{p}"] = hit and any(re.search(pat, s) and re.search(OUTAGE, s) for s in sents)
        row[f"mention_{p}"] = re.search(BASE_PAT[p], low) is not None  # unchanged original rule (no self-exclusion)
    row["generic_upstream"] = re.search(GENERIC, low) is not None
    row["regions"] = ";".join(sorted(set(m.group(0) for m in re.finditer(REGION, low))))
    row["incident_ids"] = ";".join(sorted(set(m.group(0) for m in re.finditer(INCIDENT_ID, text, flags=re.I))))
    for k, pat in SCOPE.items():
        row[f"scope_{k}"] = re.search(pat, low) is not None
    row["n_chars"] = len(text)
    return row


def merged_episodes():
    E = pd.read_pickle(REPLAY / "ss2_episodes_all.pkl").sort_values("t0").reset_index(drop=True)
    rows = []
    for _, r in E.iterrows():
        if rows and r.t0 - rows[-1]["t1"] < pd.Timedelta(minutes=60):
            rows[-1]["t1"] = max(rows[-1]["t1"], r.t1)
            rows[-1]["smax"] = max(rows[-1]["smax"], r.smax)
        else:
            rows.append(dict(t0=r.t0, t1=r.t1, smax=r.smax))
    return pd.DataFrame(rows)


def main():
    body = load_text()
    I = pd.read_pickle(REPLAY / "ss2_inc_all.pkl")
    feats = []
    for r in I.itertuples():
        text, state, url = body.get((r.slug, r.id), ("", "", ""))
        f = features(text, r.family)
        f.update(slug=r.slug, family=r.family, id=r.id, start=r.start, impact=r.impact,
                 final_state=state, postmortem=(state == "postmortem"))
        feats.append(f)
    X = pd.DataFrame(feats)
    X.to_pickle(OUT / "incident_features.pkl")
    cols = ["slug", "id", "family", "start", "impact", "final_state", "generic_upstream", "regions", "incident_ids"] + \
           [c for c in X.columns if c.startswith(("name_", "cause_", "attr_", "mention_", "scope_"))]
    X[cols].to_csv(OUT / "incident_features.csv.gz", index=False)
    E = merged_episodes()
    E.to_csv(OUT / "episodes_merged.csv", index=False)
    mem = []
    for e, b in E.iterrows():
        sub = X[(X.start >= b.t0) & (X.start < b.t1)].sort_values("start")
        for fam, g in sub.groupby("family", sort=False):
            agg = {c: bool(g[c].any()) for c in X.columns if c.startswith(("name_", "cause_", "attr_", "mention_", "scope_"))}
            agg.update(episode=e, family=fam, first_post=g.start.min(), n_posts=len(g),
                       generic_upstream=bool(g.generic_upstream.any()),
                       regions=";".join(sorted({x for s in g.regions for x in s.split(";") if x})),
                       incident_ids=";".join(sorted({x for s in g.incident_ids for x in s.split(";") if x})),
                       ids=";".join(g.slug + "/" + g.id), postmortem=bool(g.postmortem.any()))
            mem.append(agg)
    M = pd.DataFrame(mem)
    M.to_csv(OUT / "episode_members.csv", index=False)
    print(len(X), "incidents;", len(E), "episodes;", len(M), "member rows")


if __name__ == "__main__":
    main()

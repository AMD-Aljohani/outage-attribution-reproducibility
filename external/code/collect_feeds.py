"""Reconstruct incident timelines from git-scraped status feeds (the Outages Project).

For every incident, each update is recorded with its stated creation time, the commit
time at which the scraper first observed it, and the text as first observed. The
commit time is the observation time used to prevent future-information leakage.

Usage: collect_feeds.py BARE_REPO_DIR OUT_DIR
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT, OUT = map(Path, sys.argv[1:3])
OUT.mkdir(parents=True, exist_ok=True)
STATUSPAGE = {  # repo: files with Statuspage summary snapshots (active incidents with updates)
    "cloudflare": ["cloudflare_summary.json"], "netlify": ["netlify_summary.json"],
    "github": ["github_summary_v1.json"], "digitalocean": ["digitalocean_summary.json"],
    "chatgpt": ["chatgpt_summary.json"],
}


def versions(repo, path):
    log = subprocess.run(["git", "-C", str(repo), "log", "--reverse", "--format=%H %ct", "--", path],
                         capture_output=True, text=True, check=True).stdout.split("\n")
    commits = [l.split() for l in log if l.strip()]
    proc = subprocess.Popen(["git", "-C", str(repo), "cat-file", "--batch"], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE)
    for sha, ct in commits:
        proc.stdin.write(f"{sha}:{path}\n".encode())
        proc.stdin.flush()
        header = proc.stdout.readline().split()
        if len(header) < 3:
            continue
        data = proc.stdout.read(int(header[2]))
        proc.stdout.read(1)
        try:
            yield int(ct), json.loads(data)
        except Exception:
            continue
    proc.stdin.close()
    proc.wait()


def statuspage(repo_name, files):
    inc, upd = {}, {}
    for f in files:
        for ct, snap in versions(ROOT / f"{repo_name}.git", f):
            for i in snap.get("incidents", []) or []:
                key = i["id"]
                rec = inc.setdefault(key, dict(source=repo_name, incident=key, name=i.get("name"), created_at=i.get("created_at"),
                                               started_at=i.get("started_at"), impact=i.get("impact"), first_seen=ct,
                                               shortlink=i.get("shortlink")))
                rec.update(last_seen=ct, final_status=i.get("status"), resolved_at=i.get("resolved_at"),
                           final_impact=i.get("impact"), final_name=i.get("name"),
                           components=";".join(sorted({c.get("name", "") for c in i.get("components") or []})))
                for u in i.get("incident_updates") or []:
                    uk = (key, u["id"])
                    if uk not in upd:
                        upd[uk] = dict(source=repo_name, incident=key, update=u["id"], status=u.get("status"),
                                       created_at=u.get("created_at"), first_seen=ct, body_first=u.get("body") or "")
                    upd[uk]["body_last"] = u.get("body") or ""
    return pd.DataFrame(inc.values()), pd.DataFrame(upd.values())


def gcp():
    inc, upd = {}, {}
    for ct, snap in versions(ROOT / "gcp.git", "gcp_outages.json"):
        for i in snap if isinstance(snap, list) else []:
            key = i.get("id") or i.get("number")
            if key is None:
                continue
            rec = inc.setdefault(key, dict(source="gcp", incident=key, name=i.get("external_desc"), created_at=i.get("created"),
                                           started_at=i.get("begin"), impact=i.get("severity"), first_seen=ct))
            rec.update(last_seen=ct, resolved_at=i.get("end"), final_name=i.get("external_desc"),
                       components=";".join(sorted({p.get("title", "") for p in i.get("affected_products") or []})))
            for u in i.get("updates") or []:
                uk = (key, u.get("created"))
                if uk not in upd:
                    upd[uk] = dict(source="gcp", incident=key, update=u.get("created"), status=u.get("status"),
                                   created_at=u.get("created"), first_seen=ct, body_first=u.get("text") or "")
                upd[uk]["body_last"] = u.get("text") or ""
    return pd.DataFrame(inc.values()), pd.DataFrame(upd.values())


def main():
    I, U = [], []
    for repo, files in STATUSPAGE.items():
        cache = OUT / f"cache_{repo}.pkl"
        if cache.exists():
            i, u = pd.read_pickle(cache)
        else:
            i, u = statuspage(repo, files)
            pd.to_pickle((i, u), cache)
        I.append(i)
        U.append(u)
        print(repo, len(i), "incidents", len(u), "updates", flush=True)
    atl = subprocess.run(["git", "-C", str(ROOT / "atlassian.git"), "ls-tree", "--name-only", "HEAD"],
                         capture_output=True, text=True).stdout.split()
    i, u = statuspage("atlassian", [f for f in atl if f.endswith("_summary_v1.json")])
    I.append(i)
    U.append(u)
    print("atlassian", len(i), len(u), flush=True)
    i, u = gcp()
    I.append(i)
    U.append(u)
    print("gcp", len(i), len(u), flush=True)
    pd.concat(I, ignore_index=True).to_pickle(OUT / "incidents.pkl")
    pd.concat(U, ignore_index=True).to_pickle(OUT / "updates.pkl")


if __name__ == "__main__" and len(sys.argv) == 3:
    main()


def stable_id(key):
    """Deterministic identifier (SHA-256 of the JSON-encoded key); independent of PYTHONHASHSEED."""
    return hashlib.sha256(json.dumps(list(key), ensure_ascii=False).encode()).hexdigest()[:12]


def aws():
    """AWS status archive entries (2018-2023). Onset = posting epoch; observation = first commit seen."""
    rows = {}
    for ct, snap in versions(ROOT / "aws.git", "aws_outages.json"):
        for e in (snap.get("archive") or []) + (snap.get("current") or []) if isinstance(snap, dict) else []:
            key = (e.get("service_name"), e.get("date"), e.get("summary"))
            if key not in rows:
                rows[key] = dict(source="aws", incident=f"aws-{e.get('date')}-{stable_id(key)}", name=e.get("summary"),
                                 service=e.get("service_name"), created_at=pd.to_datetime(int(e.get("date")), unit="s", utc=True),
                                 first_seen=ct, description=e.get("description") or "")
            rows[key]["last_seen"] = ct
    return pd.DataFrame(rows.values())


if __name__ == "__main__" and len(sys.argv) > 3 and sys.argv[3] == "aws":
    aws().to_pickle(OUT / "aws.pkl")

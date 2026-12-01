"""Independent checks for the association study.

Each check recomputes a result with code that does not call the function under test,
or tests a stated invariant. Usage: verify_study.py OUT_DIR REPLAY_OUT PAPER_DIR
"""
import hashlib
import itertools
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT, REPLAY, PAPER = map(Path, sys.argv[1:4])
sys.path.insert(0, str(HERE))
results = []


def check(name, ok, detail=""):
    results.append((name, bool(ok), detail))
    print(("PASS " if ok else "FAIL ") + name + (f" -- {detail}" if detail else ""), flush=True)


# 1. The mention tier reproduces the original study's episode labels and counts.
M = pd.read_csv(OUT / "episode_members.csv")
orig = pd.read_csv(REPLAY / "v2_episodes_all.csv")
P = ["AWS", "Microsoft", "Google", "Cloudflare", "Salesforce"]
ok = True
for _, r in orig.iterrows():
    g = M[M.episode == r.ep]
    cnt = {p: int(g[f"mention_{p}"].sum()) for p in P}
    top = max(cnt, key=cnt.get)
    lab = top if cnt[top] >= 3 else "unattributed"
    ok &= (lab == r.text_label) and (cnt[top] == r.mentions or lab == "unattributed")
check("mention rule reproduces original episode labels (12 episodes)", ok)

# 2. Lexicon unit tests on synthetic sentences.
import evidence_extract as ex  # noqa: E402
f = ex.features("Email delays due to a Microsoft 365 outage.", "someone.com")
check("attr and cause detect a causal Microsoft sentence", f["attr_Microsoft"] and f["cause_Microsoft"] and f["mention_Microsoft"])
f = ex.features("Our Outlook add-in now supports dark mode.", "someone.com")
check("integration mention counts as mention but not cause", f["mention_Microsoft"] and not f["cause_Microsoft"])
f = ex.features("Cloudflare is investigating elevated errors.", "cloudflarestatus.com")
check("provider's own family excluded from attr/cause", not f["attr_Cloudflare"] and not f["cause_Cloudflare"])
f = ex.features("Degraded performance caused by our upstream provider.", "x.com")
check("generic upstream phrase detected without provider", f["generic_upstream"] and not any(f[f"name_{p}"] for p in P))

# 3. Timing roles: brute force on a half-minute grid for every component at r=30.
import association_study as A  # noqa: E402
cat = A.load_catalogue()
cat["lo"], cat["hi"] = cat.onset_low.map(A.minutes), cat.onset_high.map(A.minutes)
CL = pd.read_csv(OUT / "clusters.csv")
CL["t0"] = pd.to_datetime(CL.t0, utc=True, format="mixed")
CL["first_post"] = pd.to_datetime(CL.first_post, utc=True, format="mixed")
roles, point, bounds = A.timing(CL, cat, 30, (-60, 120), "window")
on = np.array([A.minutes(t) for t in CL.t0]).round().astype(int)
X = [(o - 30, o + 30) for o in on]
Y = [(int(round(lo)) - 30, int(round(hi)) + 30) for lo, hi in zip(cat.lo, cat.hi)]


def brute(xs, ys, a, b, scale=2):
    grids = [np.arange(lo * scale, hi * scale + 1) for lo, hi in xs + ys]
    n = len(xs)
    edges = [(i, j) for i in range(n) for j in range(len(ys))]
    always, ever = set(edges), set()
    for t in itertools.product(*grids):
        G = {(i, j) for i, j in edges if a * scale <= t[i] - t[n + j] <= b * scale}
        best, mats = 0, []
        for k in range(len(G) + 1):
            for M_ in itertools.combinations(sorted(G), k):
                if len({e[0] for e in M_}) == k and len({e[1] for e in M_}) == k:
                    if k > best:
                        best, mats = k, [set(M_)]
                    elif k == best:
                        mats.append(set(M_))
        for m in mats:
            ever |= m
        always &= set.intersection(*mats) if mats and best else set()
    return {e: ("required" if e in always else "optional" if e in ever else "never_optimal") for e in edges}


comp = {}
for (i, j) in roles:
    comp.setdefault(i, []).append(j)
ok, n_checked = True, 0
for i, js in comp.items():
    xs = [X[i]]
    ys = [Y[j] for j in js]
    if len(js) > 1:
        scale = 1  # three-vertex component: integer grid keeps enumeration small; endpoints are integers
    else:
        scale = 2
    br = brute(xs, ys, -60, 120, scale)
    for k, j in enumerate(js):
        n_checked += 1
        ok &= br[(0, k)] == roles[(i, j)]
check("timing roles at r=30 match grid brute force", ok, f"{n_checked} candidate pairs")

# 4. Non-maximal semantics: no required pair, minimum 0, optional iff possible (random instances).
rng = np.random.default_rng(7)
ok = True
for _ in range(200):
    n, m = rng.integers(1, 3), rng.integers(1, 3)
    xs = [(int(v), int(v) + int(w)) for v, w in zip(rng.integers(-3, 4, n), rng.integers(0, 3, n))]
    ys = [(int(v), int(v) + int(w)) for v, w in zip(rng.integers(-3, 4, m), rng.integers(0, 3, m))]
    a, b = sorted(map(int, rng.integers(-2, 3, 2)))
    edges = [(i, j) for i in range(n) for j in range(m)]
    seen, minimum = set(), 10
    possible = {(i, j) for i, j in edges if xs[i][1] - ys[j][0] >= a and xs[i][0] - ys[j][1] <= b}
    for t in itertools.product(*[range(lo, hi + 1) for lo, hi in xs + ys]):
        G = [(i, j) for i, j in edges if a <= t[i] - t[n + j] <= b]
        for k in range(len(G) + 1):
            for M_ in itertools.combinations(G, k):
                if len({e[0] for e in M_}) == k and len({e[1] for e in M_}) == k:
                    seen |= set(M_)
                    minimum = min(minimum, k)
    ok &= minimum == 0 and seen == possible
check("non-maximal proposition on 200 random instances", ok)

# 5. Combined-rule invariants across all sensitivity configurations.
ok = True
for band in A.BANDS.values():
    for clock in ("window", "first_post"):
        for r in A.RADII:
            ro, po, _ = A.timing(CL, cat, r, band, clock)
            for tier in A.TIERS:
                d = A.decide(CL, cat, ro, po, tier)
                for _, row in d.iterrows():
                    c = row.combined
                    if c == "abstain":
                        continue
                    if c.startswith("provider:"):
                        ok &= c.split(":")[1] == row.text
                    else:
                        ok &= row.text in cat.set_index("id").providers[c].split("|") and c in str(row.possible).split(";")
check("combined rule never leaves the candidates or the named provider (180 configurations)", ok)

# 6. Determinism: rerun the study and compare all CSV outputs byte for byte.
with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    for f in ["incident_features.pkl", "episodes_merged.csv"]:
        (tmp / f).write_bytes((OUT / f).read_bytes())
    subprocess.run([sys.executable, "-I", str(HERE / "association_study.py"), str(tmp), str(REPLAY), str(tmp),
                    sys.argv[4], sys.argv[5]], check=True, capture_output=True)
    same = []
    for f in ["events_text.csv", "delays.csv", "clusters.csv", "methods.csv", "agreement.csv", "benchmark_pairs.csv",
              "sensitivity.csv", "omission.csv", "density.csv"]:
        same.append(hashlib.sha256((tmp / f).read_bytes()).hexdigest() == hashlib.sha256((OUT / f).read_bytes()).hexdigest())
    check("study outputs are byte-identical on rerun", all(same), f"{sum(same)}/{len(same)} files")

# 7. Every macro used in the manuscript and supplement is defined, and regenerated numbers match.
defined = set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", (PAPER / "numbers_study.tex").read_text()))
defined |= set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", (PAPER / "numbers_legacy.tex").read_text()))
with tempfile.NamedTemporaryFile(suffix=".tex") as tmpf:
    subprocess.run([sys.executable, "-I", str(HERE / "make_numbers.py"), str(OUT), tmpf.name], check=True, capture_output=True)
    check("regenerated numbers_study.tex is identical", Path(tmpf.name).read_bytes() == (PAPER / "numbers_study.tex").read_bytes())
for doc in ["main.tex", "supplement.tex"]:
    logfile = PAPER / doc.replace(".tex", ".log")
    if not logfile.exists():
        print(f"SKIP {doc} compile-log check (no build log in {PAPER})")
        continue
    log = logfile.read_text(errors="ignore")
    check(f"{doc} compiles without undefined macros, citations or references",
          "Undefined control sequence" not in log and "undefined on input line" not in log and "There were undefined" not in log)

# 8. Consistency of quoted facts with the outputs.
D = pd.read_csv(OUT / "methods.csv").set_index("cluster")
check("January: combined assigns the Microsoft record; point would switch to the route leak on omission",
      D.combined["E06"] == "C06" and pd.read_csv(OUT / "omission.csv").set_index("cluster").temporal_point_after["E06"] == "C18")
j = M[M.episode == 6]
check("January: 14 of 24 families name Microsoft and none names Cloudflare",
      len(j) == 24 and int((j.mention_Microsoft | j.attr_Microsoft).sum()) == 14 and int((j.mention_Cloudflare | j.name_Cloudflare).sum()) == 0)
ev = pd.read_csv(OUT / "events_text.csv")
check("route leak C18 drew no naming in any tier", int(ev[ev.event == "C18"].families.max()) == 0)

fails = [r for r in results if not r[1]]
print(f"{len(results) - len(fails)}/{len(results)} checks passed")
json.dump([dict(check=a, passed=b, detail=c) for a, b, c in results], open(OUT / "verification_study.json", "w"), indent=1)
sys.exit(1 if fails else 0)

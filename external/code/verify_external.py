"""Independent check of the external numbers. Recomputes the provider-level counts of the main table and
the specific-record counts of the combined rule from decisions.csv, reference.csv and catalogue_external.csv
with code separate from the scoring module, compares them with the LaTeX macros, and checks the protocol digests.
Usage: verify_external.py OUT_DIR PAPER_DIR"""
import csv, hashlib, re, sys
O, P = sys.argv[1], sys.argv[2]
mac = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}", open(f"{P}/numbers_external.tex").read()))
prov = {r["incident"]: r["provider"] for r in csv.DictReader(open(f"{O}/external/catalogue_external.csv"))}
rows = list(csv.DictReader(open(f"{O}/external/decisions.csv")))
fails = []
def chk(name, val):
    got = mac.get(name, "").replace(",", "")
    if str(val) != got: fails.append(f"{name}: macro {got!r} != recomputed {val}")
H = {"0": "Zero", "30": "Thirty", "60": "Sixty", "120": "OneTwenty", "final": "Final"}
M = {"point": "Pt", "certified": "Ce", "naming": "Na", "combined": "Co"}
for h, hn in H.items():
    X = [r for r in rows if r["horizon"] == h and r["label"] != "uncertain"]
    for m, mn in M.items():
        good = bad = rec_good = 0
        for r in X:
            x = r[m]
            if x in ("", "None", "nan"): continue
            p = x[9:] if x.startswith("provider:") else (x if m == "naming" else prov.get(x))
            if r["label"] == "verified" and p == r["ref_provider"]:
                good += 1
                if m == "combined" and not x.startswith("provider:") and x in r["verified"].split(";"): rec_good += 1
            else:
                bad += 1
        chk(f"ex{mn}Ok{hn}", good); chk(f"ex{mn}Wr{hn}", bad)
        if m == "combined": chk(f"exCoRec{hn}", rec_good)
R = list(csv.DictReader(open(f"{O}/external/reference.csv")))
chk("exVer", sum(r["label"] == "verified" for r in R)); chk("exNeg", sum(r["label"] == "negative" for r in R)); chk("exDown", len(R))
for f in ["PROTOCOL_frozen.json", "PROTOCOL_addendum.txt"]:
    d = hashlib.sha256(open(f"{O}/{f}", "rb").read()).hexdigest()
    if d not in open(f"{O}/PROTOCOL_frozen.sha256").read(): fails.append(f"digest mismatch {f}")
print("FAIL\n" + "\n".join(fails) if fails else "PASS: provider- and record-level counts, reference sizes, protocol digests")
sys.exit(1 if fails else 0)

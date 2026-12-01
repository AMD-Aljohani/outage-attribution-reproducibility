"""Secondary external summaries: error breakdown by label, cluster-level upper bounds on the error rate among
presumed negatives, naming-only errors and distinct upstream events (no new tuning).
Usage: external_extra.py OUT_DIR"""
import json, pickle, sys
from pathlib import Path
import pandas as pd
from scipy.stats import beta
sys.path.insert(0, str(Path(__file__).resolve().parent))
import external_scoring as S  # noqa: E402
OUT = sys.argv[1] if len(sys.argv) > 1 else "out/external"
D = pickle.load(open(f"{OUT}/decisions.pkl", "rb"))
ref = pd.read_csv(f"{OUT}/reference.csv")
RP = S.rec_prov_from(f"{OUT}/catalogue_external.csv")
day = ref.set_index("incident").t0.str[:10]
res = {}
for h in ["0", "30", "60", "120", "final"]:
    H = D[D.horizon == h]
    for m in ["point", "certified", "naming", "combined"]:
        O = S.outcome(H, m, RP)
        neg = O[O.label == "negative"]
        nd = neg.incident.map(day).nunique(); ed = neg[neg.att].incident.map(day).nunique()
        # one-sided 95% Clopper-Pearson bound on the share of negative incident-days with >=1 wrong attribution,
        # assuming days are independent and presumed negatives are true negatives
        ub = float(beta.ppf(0.95, ed + 1, nd - ed)) if ed < nd else 1.0
        res[f"{h}/{m}"] = dict(on_negative=int(neg.att.sum()), on_negative_days=int(ed), negative_days=int(nd),
                               day_rate_upper95=round(ub, 5), on_uncertain=int(O[O.label == "uncertain"].att.sum()),
                               verified_provider_correct=int(O.p_ok.sum()),
                               verified_provider_wrong=int((O.att & (O.label == "verified") & ~O.p_ok).sum()))
    if h == "60":
        nm = H[H.naming.notna() & (H.label == "negative")]
        res["naming_errors_60"] = nm[["incident", "source", "naming"]].assign(t0=lambda x: x.incident.map(day)).to_dict("records")
v = ref[ref.label == "verified"]
ev = []
for s in v.verified_records:
    T = set(s.split(";"))
    hit = [E for E in ev if E & T]
    for E in hit:
        ev.remove(E); T |= E
    ev.append(T)
res["verified_incidents"] = len(v); res["distinct_upstream_events"] = len(ev)
res["verified_by_source"] = v.source.value_counts().to_dict()
res["verified_by_provider"] = v.provider.value_counts().to_dict()
json.dump(res, open(f"{OUT}/extra.json", "w"), indent=1, default=str)
print(json.dumps({k: res[k] for k in res if k.startswith("60/") or k.startswith("final/") or "events" in k}, indent=0))

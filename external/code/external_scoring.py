"""Scoring shared by the external metrics, stress and sensitivity scripts.

Two levels are scored separately:
  provider level: the provider implied by the decision (the record's provider, or the provider of a
                  provider-only decision) equals the reference provider of a verified incident;
  record level:   a specific-record decision names one of the verified upstream records.
Uncertain incidents are excluded from every rate and counted separately. Every attribution on a
presumed-negative incident counts as wrong at both levels.
"""
import numpy as np
import pandas as pd


def decision_provider(x, rec_prov):
    if not isinstance(x, str) or x == "None":
        return None
    if x.startswith("provider:"):
        return x[len("provider:"):]
    return rec_prov.get(x, x)  # naming returns a provider name directly


def outcome(D, m, rec_prov, tau=None):
    v = D[m]
    if tau is not None:
        v = v.where(D[m + "_p"] >= tau)
    v = v.where(v.notna() & (v.astype(str) != "None"))
    att = v.notna().values
    prov = np.array([decision_provider(x, rec_prov) for x in v.values], dtype=object)
    is_rec = np.array([isinstance(x, str) and not x.startswith("provider:") and m != "naming" for x in v.values], dtype=bool)
    ver = D.label.values == "verified"
    p_ok = att & ver & (prov == D.ref_provider.values)
    r_ok = is_rec & ver & np.array([isinstance(x, str) and x in str(s).split(";") for x, s in zip(v.values, D.verified.values)], dtype=bool)
    return D.assign(att=att, rec=is_rec, p_ok=p_ok, r_ok=r_ok, p_wrong=att & ~p_ok, r_wrong=is_rec & ~r_ok)


def summarize(O):
    L = O[O.label != "uncertain"]
    n, pos, att = len(L), int((L.label == "verified").sum()), int(L.att.sum())
    U = O[O.label == "uncertain"]
    return dict(n=n, positives=pos, attributed=att, coverage=att / n, abstention=1 - att / n,
                provider_correct=int(L.p_ok.sum()), provider_wrong=int(L.p_wrong.sum()),
                provider_recall=L.p_ok.sum() / max(pos, 1), selective_risk=L.p_wrong.sum() / att if att else np.nan,
                wrong_per_1000=1000 * L.p_wrong.sum() / n,
                record_decisions=int(L.rec.sum()), provider_only_decisions=int((L.att & ~L.rec).sum()),
                record_correct=int(L.r_ok.sum()), record_wrong=int(L.r_wrong.sum()),
                record_recall=L.r_ok.sum() / max(pos, 1),
                verified_attributed=int((L.att & (L.label == "verified")).sum()),
                verified_wrong=int((L.p_wrong & (L.label == "verified")).sum()),
                on_uncertain=int(U.att.sum()))


def rec_prov_from(catalogue_csv):
    c = pd.read_csv(catalogue_csv)
    return dict(zip(c.incident.astype(str), c.provider))

"""Generate LaTeX macros and tables for the external evaluation from output files only.
Usage: make_numbers_external.py OUT_DIR PAPER_DIR"""
import json, sys
import pandas as pd
O, P = sys.argv[1], sys.argv[2]
r = pd.read_csv(f"{O}/external/reference.csv"); c = pd.read_csv(f"{O}/external/catalogue_external.csv")
m = pd.read_csv(f"{O}/external/metrics_main.csv"); x = json.load(open(f"{O}/external/extra.json"))
rc = pd.read_csv(f"{O}/external/risk_coverage_main.csv")
dv = pd.read_csv(f"{O}/dev_fullfeed/dev_fullfeed_summary.csv")
s = pd.read_csv(f"{O}/external/stress.csv"); t = pd.read_csv(f"{O}/external/tiers.csv")
sp = pd.read_csv(f"{O}/external/specificity.csv")
D = pd.read_pickle(f"{O}/external/decisions.pkl")
f = lambda v: f"{int(v):,}"
H = {"0": "Zero", "30": "Thirty", "60": "Sixty", "120": "OneTwenty", "final": "Final"}
MM = {"point": "Pt", "certified": "Ce", "naming": "Na", "combined": "Co"}
mm = m[m.attributed.notna()]
g = lambda h, meth, col: mm[(mm.horizon.astype(str) == h) & (mm.method == meth)][col].iloc[0]
gc = lambda h, meth, col: m[(m.horizon.astype(str) == h) & (m.method == meth)][col].iloc[0]
N = {"exDown": f(len(r)), "exSources": r.source.nunique(), "exVer": int((r.label == "verified").sum()),
     "exUnc": f((r.label == "uncertain").sum()), "exNeg": f((r.label == "negative").sum()),
     "exEval": f((r.label != "uncertain").sum()),
     "exEvents": x["distinct_upstream_events"], "exUp": f(len(c)),
     "exUpAWS": f((c.provider == "AWS").sum()), "exUpCF": f((c.provider == "Cloudflare").sum()),
     "exUpG": f((c.provider == "Google").sum()), "exVerAtl": x["verified_by_source"].get("atlassian", 0),
     "exNegDays": f(x["60/combined"]["negative_days"]),
     "exCombUB": f"{1000*x['60/combined']['day_rate_upper95']:.1f}",
     "exNamUB": f"{1000*x['60/naming']['day_rate_upper95']:.1f}",
     "exNamNegSixty": x["60/naming"]["on_negative"], "exNamNegFinal": x["final/naming"]["on_negative"],
     "exNamUncSixty": x["60/naming"]["on_uncertain"], "exCombUncSixty": x["60/combined"]["on_uncertain"]}
q = D[D.horizon == "60"].obs_delay_min
N.update(exObsMed=f"{q.median():.0f}", exObsNinetyFive=f"{q.quantile(.95):.0f}", exObsMax=f"{q.max()/60:.0f}")
for h, hn in H.items():
    for meth, M in MM.items():
        N[f"ex{M}Ok{hn}"] = int(g(h, meth, "provider_correct")); N[f"ex{M}Wr{hn}"] = f(g(h, meth, "provider_wrong"))
    N[f"exCoRec{hn}"] = int(g(h, "combined", "record_correct"))
    N[f"exCoProvOnly{hn}"] = int(g(h, "combined", "provider_only_decisions"))
    b = rc[(rc.horizon.astype(str) == h) & (rc.method == "bayes_text_time")]
    z = b[(b.provider_wrong == 0) & (b.attributed > 0)].sort_values(["provider_correct", "tau"]).iloc[-1]
    N[f"exBtBest{hn}"] = int(z.provider_correct); N[f"exBtTau{hn}"] = z.tau; N[f"exBtBestRec{hn}"] = int(z.record_correct)
    N[f"exBtHalf{hn}"] = int(b[b.tau == 0.5].provider_correct.iloc[0])
N["exCoCovSixty"] = f"{100*g('60','combined','coverage'):.2f}"
N["exNaCovSixty"] = f"{100*g('60','naming','coverage'):.2f}"
N["exPtRiskSixty"] = f"{g('60','point','selective_risk'):.3f}"
N["exNaRiskSixty"] = f"{g('60','naming','selective_risk'):.2f}"
for h in ["60", "final"]:
    hn = H[h]
    N[f"exDiffNaRec{hn}"] = gc(h, "combined - naming", "provider_recall").replace("-", "$-$")
    N[f"exDiffNaWr{hn}"] = gc(h, "combined - naming", "wrong_per_1000").replace("-", "$-$")
    N[f"exCoCI{hn}"] = gc(h, "combined [95% CI]", "provider_recall").replace("-", "--")
    N[f"exCoRecCI{hn}"] = gc(h, "combined [95% CI]", "record_recall").replace("-", "--")
bt = rc[(rc.method == "bayes_time") & (rc.attributed > 0)]
N["exBtimeMinRisk"] = f"{bt.selective_risk.min():.2f}"
sp_ = sp[sp.horizon.isin(["60", "final"])]
N["spOther"] = int(sp.compatible_other.sum())
N["spMultiFinal"] = int(((sp.horizon == "final") & (sp.compatible_verified > 1)).sum())
N["spMultiSixty"] = int(((sp.horizon == "60") & (sp.compatible_verified > 1)).sum())
for R in [0, 30]:
    for meth, M in [("point", "Pt"), ("combined", "Co"), ("certified", "Ce")]:
        qq = dv[(dv.radius == R) & (dv.method == meth)].iloc[0]
        N[f"dev{M}Contra{'Zero' if R == 0 else 'Thirty'}"] = int(qq["contradicts naming"])
        N[f"dev{M}Agree{'Zero' if R == 0 else 'Thirty'}"] = int(qq["agrees with naming"])
sq = lambda test, mth, col: s[(s.test == test) & (s.method == mth)][col].iloc[0]
rem, inj = "verified upstream records removed", "misleading name injected in 5% of negatives"
N.update(stPtRemWr=int(sq(rem, "point", "verified_wrong")), stCoRemAtt=int(sq(rem, "combined", "attributed")),
         stCoDelOk=int(sq("downstream timestamp shifted +120 min", "combined", "provider_correct")),
         stCoDelSixtyOk=int(sq("downstream timestamp shifted +60 min", "combined", "provider_correct")),
         stPtDecOk=int(sq("+16 decoy records per day", "point", "provider_correct")),
         stPtDecWr=f(sq("+16 decoy records per day", "point", "provider_wrong")),
         stCoDecOk=int(sq("+16 decoy records per day", "combined", "provider_correct")),
         stCoDecWr=int(sq("+16 decoy records per day", "combined", "provider_wrong")),
         stNaInjWr=int(sq(inj, "naming", "provider_wrong")), stCoInjWr=int(sq(inj, "combined", "provider_wrong")),
         stBtInjWr=int(sq(inj, "bayes_text_time", "provider_wrong")))
tq = lambda test, mth, col: int(t[(t.test == test) & (t.method == mth)][col].iloc[0])
N.update(tiAttrNaOkSixty=tq("tier=attr, h=60", "naming", "provider_correct"), tiAttrCoOkSixty=tq("tier=attr, h=60", "combined", "provider_correct"),
         tiAttrNaOkFinal=tq("tier=attr, h=final", "naming", "provider_correct"), tiAttrCoOkFinal=tq("tier=attr, h=final", "combined", "provider_correct"))
with open(f"{P}/numbers_external.tex", "w") as fo:
    for k, v in N.items():
        assert not any(ch.isdigit() for ch in k), k
        fo.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
cell = lambda h, meth: f"{int(g(h, meth, 'provider_correct'))} / {f(g(h, meth, 'provider_wrong'))}"
rows = []
for h, lab in [("0", "initial"), ("30", "30 min"), ("60", "60 min"), ("120", "120 min"), ("final", "final")]:
    b = rc[(rc.horizon.astype(str) == h) & (rc.method == "bayes_text_time") & (rc.tau == 0.5)].iloc[0]
    rows.append(lab + " & " + " & ".join(cell(h, mth) for mth in MM) +
                f" & {int(g(h,'combined','record_correct'))} / {int(g(h,'combined','provider_only_decisions'))}"
                f" & {int(b.provider_correct)} / {int(b.provider_wrong)}\\\\")
open(f"{P}/tables/tab_external.tex", "w").write(
    "\\begin{tabular}{lrrrrrr}\\toprule\n & \\multicolumn{4}{c}{provider level: correct / wrong} & Combined & Bayes text+timing\\\\\\cmidrule(lr){2-5}\n"
    "Horizon & Point & Certified & Naming & Combined & record / provider-only & ($\\tau=0.5$)\\\\\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
lines = []
for test in dict.fromkeys(s.test):
    qq = s[s.test == test].set_index("method")
    lines.append(test.replace("%", r"\%").replace("+", "$+$") + " & " + " & ".join(
        f"{int(qq.loc[mth,'provider_correct'])} / {int(qq.loc[mth,'provider_wrong']):,}" for mth in ["point", "certified", "naming", "combined", "bayes_text_time"]) + r"\\")
open(f"{P}/tables/tab_stress.tex", "w").write(
    "\\begin{tabular}{lrrrrr}\\toprule\nPerturbation (60-minute horizon) & Point & Certified & Naming & Combined & Bayes ($\\tau=0.5$)\\\\\\midrule\n"
    + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
lines = []
for test in dict.fromkeys(t.test):
    qq = t[t.test == test].set_index("method")
    lines.append(test.replace("tier=", "").replace(", h=", " & ") + " & " + " & ".join(
        f"{int(qq.loc[mth,'provider_correct'])} / {int(qq.loc[mth,'provider_wrong']):,}" for mth in MM) + r"\\")
open(f"{P}/tables/tab_tiers.tex", "w").write("\\begin{tabular}{llrrrr}\\toprule\nTier & Horizon & Point & Certified & Naming & Combined\\\\\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
# full two-level table (supplement)
lines = []
for h, lab in [("0", "initial"), ("30", "30"), ("60", "60"), ("120", "120"), ("final", "final")]:
    for meth in ["point", "certified", "naming", "combined", "bayes_time", "bayes_text_time"]:
        z = mm[(mm.horizon.astype(str) == h) & (mm.method == meth)].iloc[0]
        rk = "--" if pd.isna(float(z.selective_risk)) else f"{float(z.selective_risk):.3f}"
        lines.append(f"{lab} & {meth.replace('_', ' ')} & {100*z.coverage:.2f} & {100*z.abstention:.2f} & {int(z.provider_correct)} & "
                     f"{int(z.provider_wrong):,} & {float(z.provider_recall):.2f} & {rk} & {int(z.record_decisions):,} & {int(z.record_correct)} & "
                     f"{int(z.record_wrong):,} & {float(z.record_recall):.2f} & {int(z.on_uncertain)}\\\\")
open(f"{P}/tables/tab_twolevel.tex", "w").write(
    "\\begin{tabular}{llrrrrrrrrrrr}\\toprule\n & & & & \\multicolumn{4}{c}{provider level} & \\multicolumn{4}{c}{specific-record level} & \\\\"
    "\\cmidrule(lr){5-8}\\cmidrule(lr){9-12}\nH & Method & Cov.\\,\\% & Abst.\\,\\% & corr. & wrong & recall & risk & dec. & corr. & wrong & recall & Unc.\\\\\\midrule\n"
    + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
print(len(N), "macros")
ce = pd.read_csv(f"{O}/external/corrections_effect.csv")
V = ["A: before correction", "B: earlier origin, no fallback", "C: corrected (reported)"]
lines = []
for h, lab in [("0", "initial"), ("30", "30"), ("60", "60"), ("120", "120"), ("final", "final")]:
    for meth in ["point", "naming", "combined"]:
        cells = []
        for v in V + ["D: C without self-exclusion"]:
            z = ce[(ce.variant == v) & (ce.horizon.astype(str) == h) & (ce.method == meth)]
            cells.append("--" if z.empty else f"{int(z.provider_correct.iloc[0])} / {int(z.provider_wrong.iloc[0]):,}")
        lines.append(f"{lab} & {meth} & " + " & ".join(cells) + r"\\")
open(f"{P}/tables/tab_corrections.tex", "w").write(
    "\\begin{tabular}{llrrrr}\\toprule\nH & Method & (A) before correction & (B) no fallback & (C) corrected & (D) no self-exclusion\\\\\\midrule\n"
    + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
dz = lambda h: int(ce[(ce.variant == "D: C without self-exclusion") & (ce.horizon.astype(str) == h) & (ce.method == "combined")].provider_correct.iloc[0])
with open(f"{P}/numbers_external.tex", "a") as fo:
    fo.write(f"\\newcommand{{\\ceNoSelfSixty}}{{{dz('60')}}}\n\\newcommand{{\\ceNoSelfFinal}}{{{dz('final')}}}\n")

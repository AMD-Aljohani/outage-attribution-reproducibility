"""Generate LaTeX table bodies for the manuscript and supplement from study outputs."""
import sys
from pathlib import Path

import pandas as pd

OUT, DEST = map(Path, sys.argv[1:3])
DEST.mkdir(parents=True, exist_ok=True)
MAIN = ["AWS", "Microsoft", "Google", "Cloudflare", "Salesforce"]
SHORT = {"AWS": "AWS", "Microsoft": "MS", "Google": "GCP", "Cloudflare": "CF", "Salesforce": "SF", "abstain": "--"}


def esc(s):
    return str(s).replace("&", r"\&").replace("_", r"\_").replace("%", r"\%")


CL = pd.read_csv(OUT / "clusters.csv")
D = pd.read_csv(OUT / "methods.csv").set_index("cluster")
CL["t0"] = pd.to_datetime(CL.t0, utc=True, format="mixed")
rows = []
for _, c in CL.iterrows():
    d = D.loc[c.cluster]
    named = ", ".join(f"{SHORT[p]} {c[f'mention_{p}']}" for p in MAIN if c[f"mention_{p}"] > 0) or "--"
    unc = esc(str(c.uncatalogued).replace(";", ", ").replace(":", " ")) if isinstance(c.uncatalogued, str) else "--"
    poss = esc(d.possible) if isinstance(d.possible, str) else "--"
    poss = poss.replace(";", ", ")

    def fmt(v):
        v = str(v)
        return "--" if v in ("abstain", "none") else esc(v.replace("provider:", "prov.~"))
    rows.append(" & ".join([c.cluster, c.t0.strftime("%Y-%m-%d %H:%M"), str(c.members), named, unc, poss,
                            fmt(d.temporal_point), fmt(d.temporal_certified), SHORT.get(d.text, d.text), fmt(d.combined)]) + r"\\")
(DEST / "tab_clusters.tex").write_text("\n".join(rows) + "\n\\bottomrule\n")

EV = pd.read_csv(OUT / "events_text.csv")
cat = pd.read_csv(OUT / "catalogue.csv").set_index("id")
piv = EV.pivot_table(index=["event", "provider"], columns="tier", values="families").reset_index()
rank = EV[EV.tier == "attr"].set_index(["event", "provider"]).tail_rank
rows = []
for _, r in piv.sort_values(["event", "provider"]).iterrows():
    c = cat.loc[r.event]
    rows.append(" & ".join([r.event, str(c.onset_low)[:10], esc(SHORT[r.provider]), esc(c.mechanism), c.channel,
                            f"{int(r.mention)}", f"{int(r.attr)}", f"{int(r.cause)}",
                            f"{rank[(r.event, r.provider)]:.4f}"]) + r"\\")
(DEST / "tab_events.tex").write_text("\n".join(rows) + "\n\\bottomrule\n")

S = pd.read_csv(OUT / "sensitivity.csv")
s = S[(S.tier == "mention") & (~S.dominance)]
rows = []
for band in ["primary", "wide", "forward"]:
    for clock in ["window", "first_post"]:
        g = s[(s.band == band) & (s.clock == clock)].set_index("radius")
        lab = {"primary": "$[-60,120]$", "wide": "$[-120,240]$", "forward": "$[0,120]$"}[band]
        rows.append(" & ".join([lab, clock.replace("_", " ")] +
                               [f"{int(g.temporal_certified_decided[r])}/{int(g.temporal_point_decided[r])}" for r in [0, 15, 30, 60, 120]] +
                               [str(int(g.combined_record[30]))]) + r"\\")
(DEST / "tab_sensitivity.tex").write_text("\n".join(rows) + "\n\\bottomrule\n")

P = pd.read_csv(OUT / "benchmark_pairs.csv")
cnt = P.evidence_label.value_counts()
(DEST / "tab_pairs.tex").write_text("\n".join(f"{k} & {v}\\\\" for k, v in cnt.items()) + "\n\\bottomrule\n")
print("tables written")

cat2 = pd.read_csv(OUT / "catalogue.csv")
lines = [r"\begin{table}[htbp]\centering\scriptsize\setlength{\tabcolsep}{2pt}",
         r"\caption{Upstream catalogue. Onsets in UTC; spread = difference between onsets stated by different sources. Channel: index = provider post-mortem or incident index; legacy = retrospective search partly started from detected episodes.}\label{tab:catalogue}",
         r"\begin{tabular}{p{0.6cm}p{1.5cm}p{1.6cm}rp{2.5cm}p{2.3cm}p{0.9cm}p{4.0cm}}\toprule",
         r"ID & Provider & Onset (low) & Spread & Mechanism & Documentation & Channel & Source\\\midrule"]
for _, r in cat2.iterrows():
    lines.append(" & ".join([r.id, esc(r.providers.replace("|", "/")), str(r.onset_low)[:16], f"{r.semantics_spread_min:.0f}",
                             esc(r.mechanism), esc(r.documentation), r.channel, r"\url{" + r.source + "}"]) + r"\\")
lines += [r"\bottomrule\end{tabular}", r"\end{table}"]
(DEST / "supp_catalogue.tex").write_text("\n".join(lines) + "\n")

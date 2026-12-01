"""Risk-coverage figure for the external evaluation: decision coverage (share of evaluated incidents that
receive an attribution) against selective risk (share of attributions that are wrong at provider level)."""
import sys, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT, FIG = sys.argv[1], sys.argv[2]
rc = pd.read_csv(f"{OUT}/risk_coverage_main.csv"); mm = pd.read_csv(f"{OUT}/metrics_main.csv")
mm = mm[mm.attributed.notna()]
C = {"bayes_text_time": "#257de0", "bayes_time": "#f47230"}
P = {"point": ("s", "#555555"), "certified": ("^", "#555555"), "naming": ("D", "#00b894"), "combined": ("o", "#000000")}
lab = {"bayes_text_time": "Bayes text+timing (τ swept)", "bayes_time": "Bayes timing (τ swept)",
       "point": "point", "certified": "certified", "naming": "naming", "combined": "combined (Def. 1)"}
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=True)
for a, h in zip(ax, ["60", "final"]):
    for m, c in C.items():
        g = rc[(rc.horizon.astype(str) == h) & (rc.method == m) & (rc.attributed > 0)].sort_values("tau")
        a.plot(g.coverage, g.selective_risk, "-", color=c, lw=2, marker="o", ms=3, label=lab[m])
    for m, (mk, c) in P.items():
        r = mm[(mm.horizon.astype(str) == h) & (mm.method == m)].iloc[0]
        a.plot(float(r.coverage), float(r.selective_risk), mk, color=c, ms=7, mfc="white" if m != "combined" else c,
               mew=1.5, ls="none", label=lab[m])
    a.set_xscale("log"); a.set_xlim(1e-4, 1); a.set_ylim(-0.03, 1.03)
    a.set_title(f"horizon {h} min" if h != "final" else "final reports")
    a.set_xlabel("decision coverage (share of incidents attributed)")
    a.grid(alpha=0.25, lw=0.5)
ax[0].set_ylabel("selective risk (wrong / attributed)")
h_, l_ = ax[0].get_legend_handles_labels()
fig.legend(h_, l_, loc="lower center", ncol=6, fontsize=6.5, frameon=False)
fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(FIG); print("ok")

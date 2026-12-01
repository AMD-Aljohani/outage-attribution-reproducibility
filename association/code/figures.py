"""Figures for the main paper, drawn from text-free study outputs."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT, FIG = map(Path, sys.argv[1:3])
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42})
INK, GREY, BLUE, ORANGE, RED = "#222222", "#9a9a9a", "#2a6fb0", "#d17a22", "#b23a3a"

# Figure 2: disclosure lags
L = pd.read_csv(OUT / "delays.csv")
EV = pd.read_csv(OUT / "events_text.csv")
keep = EV[(EV.tier == "attr") & (EV.families >= 3)].event
L = L[L.event.isin(keep)]
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.4), gridspec_kw=dict(width_ratios=[1.25, 1]))
x = np.sort(L.lag_min.values)
ax[0].step(x, np.arange(1, len(x) + 1) / len(x), where="post", color=BLUE, lw=1.2)
first = L.groupby("event").lag_min.min().sort_values()
xf = first.values
ax[0].step(xf, np.arange(1, len(xf) + 1) / len(xf), where="post", color=ORANGE, lw=1.2)
ax[0].axvspan(-60, 120, color=GREY, alpha=.15, lw=0)
ax[0].set_xlim(-90, 720)
ax[0].set_xlabel("Minutes after documented upstream onset")
ax[0].set_ylabel("Cumulative fraction")
ax[0].text(300, .45, f"each naming family\n(n = {len(x)}, {L.event.nunique()} events)", color=BLUE)
ax[0].text(150, .9, f"earliest family per event (n = {len(xf)})", color=ORANGE)
ax[0].text(-50, .55, "lag\nband", color="#555555")
order = L.groupby("event").lag_min.median().sort_values().index
data = [L[L.event == e].lag_min.values for e in order]
ax[1].boxplot(data, vert=False, widths=.6, showfliers=True, flierprops=dict(markersize=2, markeredgecolor=GREY),
              medianprops=dict(color=BLUE), boxprops=dict(color=INK), whiskerprops=dict(color=INK), capprops=dict(color=INK))
ax[1].set_yticks(range(1, len(order) + 1), [f"{e} ({len(d)})" for e, d in zip(order, data)])
ax[1].axvline(120, color=GREY, lw=.8, ls="--")
ax[1].set_xlabel("Minutes after onset")
fig.tight_layout()
fig.savefig(FIG / "fig_delays.pdf")

# Figure 3: January case timeline (positions only; no vendor names)
M = pd.read_csv(OUT / "episode_members.csv")
M = M[M.episode == 6].copy()
M["fp"] = pd.to_datetime(M.first_post, utc=True, format="mixed")
t0 = pd.Timestamp("2026-01-22 18:00", tz="UTC")
M["m"] = (M.fp - t0).dt.total_seconds() / 60
sys.path.insert(0, str(Path(__file__).resolve().parent))
from association_study import uncatalogued  # noqa: E402
HIST = Path(sys.argv[3])
M["other"] = [bool(uncatalogued(HIST, [tuple(k.split("/", 1)) for k in ids.split(";")])) for ids in M.ids]
M["cls"] = np.where(M.attr_Microsoft | M.mention_Microsoft, "Microsoft named",
                    np.where(M.other | M.generic_upstream, "other upstream named", "no upstream named"))
fig, ax = plt.subplots(figsize=(6.6, 1.9))
colors = {"Microsoft named": BLUE, "other upstream named": ORANGE, "no upstream named": GREY}
ys = {"Microsoft named": 2, "other upstream named": 1, "no upstream named": 0}
for k, g in M.groupby("cls"):
    ax.scatter(g.m, [ys[k]] * len(g), s=14, color=colors[k], label=f"{k} ({len(g)})", zorder=3)
for t, lab, c in [(55, "Microsoft 365 onset\n(18:55, relayed notice)", BLUE), (145, "Cloudflare Miami\nroute leak (20:25)", RED)]:
    ax.axvline(t, color=c, lw=1.2, zorder=4)
    ax.text(t + 3, 2.45, lab, color=c, va="bottom")
ax.axvspan(130, 270, color=GREY, alpha=.12, lw=0)
ax.text(198, -0.75, "D1 episode window", ha="center", color="#555555")
ax.set_yticks([])
ax.set_ylim(-1, 3.4)
ax.set_xlim(30, 300)
ticks = np.arange(60, 301, 30)
ax.set_xticks(ticks, [(t0 + pd.Timedelta(minutes=int(t))).strftime("%H:%M") for t in ticks])
ax.set_xlabel("UTC, 22 January 2026 (first post of each member family)")
ax.legend(loc="upper left", bbox_to_anchor=(0.0, -0.32), ncol=3, frameon=False)
fig.tight_layout()
fig.savefig(FIG / "fig_january.pdf", bbox_inches="tight")

# Figure 4: catalogue density stress
D = pd.read_csv(OUT / "density.csv")
g = D.groupby("decoys")
summ = pd.DataFrame({
    "point_other": g.apply(lambda d: ((d.temporal_point != d.original) & (d.temporal_point != "none")).mean(), include_groups=False),
    "cert": g.apply(lambda d: (d.temporal_certified == d.original).mean(), include_groups=False),
    "comb_record": g.apply(lambda d: (d.combined == d.original).mean(), include_groups=False),
    "comb_provider": g.apply(lambda d: d.combined.str.startswith("provider:").mean(), include_groups=False),
    "comb_other": g.apply(lambda d: ((d.combined != d.original) & ~d.combined.str.startswith(("provider:", "abstain"))).mean(), include_groups=False),
})
span_days = 470
rate = summ.index / span_days
fig, ax = plt.subplots(figsize=(3.3, 2.4))
ax.plot(rate, summ.point_other, "o-", color=RED, ms=3, label="point matching: different record")
ax.plot(rate, summ.cert, "s-", color=GREY, ms=3, label="certified timing: original record")
ax.plot(rate, summ.comb_record, "^-", color=BLUE, ms=3, label="timing + text: original record")
ax.plot(rate, summ.comb_provider, "v--", color=BLUE, ms=3, label="timing + text: provider only")
ax.plot(rate, summ.comb_other, "x:", color=INK, ms=3, label="timing + text: different record")
ax.set_xlabel("Added decoy records per day")
ax.set_ylabel("Fraction of decided clusters")
ax.set_ylim(-0.02, 1.02)
ax.legend(frameon=False, fontsize=6.5, loc="center right")
fig.tight_layout()
fig.savefig(FIG / "fig_density.pdf")
summ.assign(per_day=rate).round(4).to_csv(OUT / "density_summary.csv")
print(summ.round(3))

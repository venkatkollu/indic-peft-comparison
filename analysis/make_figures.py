"""
Regenerate every figure in paper/figures/ from the CSV results.

No model, no training, no GPU: matplotlib only.

Usage: python3 analysis/make_figures.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
EXT = RES / "11-no-gpu-extensions"
TOK = RES / "12-tokenizer-analysis"
FIG = ROOT / "paper" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "figure.dpi": 200, "savefig.dpi": 200, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
})

COLORS = {"lora": "#3b6fb6", "dora": "#c2503f", "ia3": "#2e8b57",
          "hybrid_ia3_lora": "#7b4fa8"}
LABELS = {"lora": "LoRA", "dora": "DoRA", "ia3": "IA$^3$",
          "hybrid_ia3_lora": "Hybrid IA$^3$+LoRA"}
LANGS = [("hi", "Hindi (Devanagari)"), ("te", "Telugu (Telugu script)")]
METHODS = ["lora", "dora", "ia3"]

summary = pd.read_csv(RES / "06-results-analysis" / "summary_with_ci.csv")
ranks = pd.read_csv(RES / "06-results-analysis" / "ranking_table.csv")
collapse = pd.read_csv(EXT / "08_collapse_rates_wilson.csv")
eff = pd.read_csv(EXT / "07_compute_efficiency.csv")
cost = pd.read_csv(EXT / "13_grid_cost_pareto.csv")
hyb = pd.read_csv(EXT / "09_hybrid_vs_best_single_test.csv")
cells = pd.read_csv(EXT / "03_cell_level_deltas.csv")
gapm = pd.read_csv(ROOT / "data" / "gap_matrix.csv")

BUDGETS = sorted(ranks["budget"].unique())


def budget_axis(ax):
    ax.set_xscale("log")
    ax.set_xticks(BUDGETS)
    ax.set_xticklabels([f"{b//1000}k" if b >= 1000 else str(b) for b in BUDGETS])
    ax.set_xlabel("Training examples (log scale)")
    ax.minorticks_off()


# ---------------------------------------------------------------- fig 1 curves
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=True)
for ax, (lang, name) in zip(axes, LANGS):
    for m in METHODS:
        d = summary[(summary.language == lang) & (summary["method"] == m)].sort_values("budget")
        ax.plot(d["budget"], d["f1_mean"], marker="o", ms=3.5, lw=1.6,
                color=COLORS[m], label=LABELS[m])
        ax.fill_between(d["budget"], d["f1_mean"] - d["f1_ci95"] / 2,
                        d["f1_mean"] + d["f1_ci95"] / 2, color=COLORS[m], alpha=0.18, lw=0)
    ax.axhline(1 / 3, ls=":", c="grey", lw=1)
    ax.text(BUDGETS[0], 1 / 3 + 0.012, "chance", color="grey", fontsize=7)
    ax.set_title(name)
    budget_axis(ax)
axes[0].set_ylabel("Macro-F1 (validation, mean $\\pm$ 95% seed CI)")
axes[0].legend(frameon=False, fontsize=8)
fig.savefig(FIG / "fig1_learning_curves.png")
plt.close(fig)

# -------------------------------------------------------------- fig 2 collapse
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
pooled = collapse[collapse.scope.str.startswith("budget=")].copy()
pooled["b"] = pooled.scope.str.extract(r"=(\d+)").astype(int)
pooled = pooled.sort_values("b")
x = np.arange(len(pooled))
axes[0].bar(x, pooled.rate * 100, color="#555555", width=0.65)
axes[0].errorbar(x, pooled.rate * 100,
                 yerr=np.clip(np.vstack([(pooled.rate - pooled.wilson_lo) * 100,
                                         (pooled.wilson_hi - pooled.rate) * 100]), 0, None),
                 fmt="none", ecolor="black", capsize=3, lw=1)
axes[0].set_xticks(x)
axes[0].set_xticklabels([f"{b//1000}k" if b >= 1000 else str(b) for b in pooled.b])
axes[0].set_title("Collapse rate by annotation budget")
axes[0].set_xlabel("Training examples")
axes[0].set_ylabel("% of runs collapsed (Wilson 95% CI)")
for i, (r, n) in enumerate(zip(pooled.rate, pooled.runs)):
    axes[0].text(i, r * 100 + 3, f"{r*100:.0f}%", ha="center", fontsize=7)

per_method = collapse[collapse.scope.str.startswith("method=")].copy()
per_method["m"] = per_method.scope.str.replace("method=", "")
per_method = per_method.set_index("m").loc[METHODS].reset_index()
xm = np.arange(len(per_method))
axes[1].bar(xm, per_method.rate * 100, color=[COLORS[m] for m in per_method["m"]], width=0.55)
axes[1].errorbar(xm, per_method.rate * 100,
                 yerr=np.clip(np.vstack([(per_method.rate - per_method.wilson_lo) * 100,
                                         (per_method.wilson_hi - per_method.rate) * 100]), 0, None),
                 fmt="none", ecolor="black", capsize=3, lw=1)
axes[1].set_xticks(xm)
axes[1].set_xticklabels([LABELS[m] for m in per_method["m"]])
axes[1].set_title("Collapse rate by method (36 runs each)")
axes[1].set_ylabel("% of runs collapsed")
fig.savefig(FIG / "fig2_collapse_map.png")
plt.close(fig)

# ----------------------------------------------------------- fig 3 efficiency
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8))
sub = eff[eff.budget >= 500]
w = 0.26
for lang, ax in zip(["hi", "te"], axes):
    d = sub[sub.language == lang]
    for i, m in enumerate(METHODS):
        dd = d[d["method"] == m].sort_values("budget")
        ax.bar(np.arange(len(BUDGETS[2:])) + (i - 1) * w, dd["f1_per_mparam"],
               width=w, color=COLORS[m], label=LABELS[m])
    ax.set_xticks(np.arange(len(BUDGETS[2:])))
    ax.set_xticklabels([f"{b//1000}k" if b >= 1000 else str(b) for b in BUDGETS[2:]])
    ax.set_xlabel("Training examples")
    ax.set_title("Hindi" if lang == "hi" else "Telugu")
    ax.set_ylabel("Macro-F1 per million trainable parameters")
axes[0].legend(frameon=False, fontsize=8)
fig.savefig(FIG / "fig3_parameter_efficiency.png")
plt.close(fig)

# ------------------------------------------------------- fig 4 gap matrix (new)
def _multi_script(s):
    s = str(s).strip().lower()
    return s == "multiple" or "," in s or "+" in s


crit = [
    ("Budget sweep\n(same lang.)", lambda r: str(r.budget_swept).startswith("yes")),
    ("Budget\nvaried (any)", lambda r: not str(r.budget_swept).startswith("no")),
    ("Seeds\n$\\geq$3", lambda r: str(r.n_seeds).startswith(("3", "5"))),
    ("Compute\nreported", lambda r: r.compute_reported == "yes"),
    ("Non-Latin\nscript", lambda r: str(r.scripts).strip().lower() != "latin"),
    ("2+ script\nfamilies", lambda r: _multi_script(r.scripts)),
]
order = list(gapm.index)[::-1]
fig, ax = plt.subplots(figsize=(7.0, 4.0))
for yi, idx in enumerate(order):
    r = gapm.loc[idx]
    for xi, (_, fn) in enumerate(crit):
        on = fn(r)
        ax.scatter(xi, yi, s=105, marker="o",
                   facecolor="#2e8b57" if on else "white",
                   edgecolor="#2e8b57" if on else "#999999", lw=1.4, zorder=3)
ax.set_yticks([])
for yi, idx in enumerate(order):
    ax.text(-0.42, yi, f"{gapm.loc[idx,'study']} ({gapm.loc[idx,'year']})",
            ha="right", va="center", fontsize=9.5, clip_on=False)
ax.set_xticks(range(len(crit)))
ax.set_xticklabels([c[0] for c in crit], fontsize=8.8)
ax.set_xlim(-0.5, len(crit) - 0.5)
ax.set_ylim(-0.7, len(order) - 0.3)
ax.grid(axis="x", color="#e5e5e5", lw=0.8)
ax.set_axisbelow(True)
for s in ax.spines.values():
    s.set_visible(False)
ax.tick_params(length=0)
ax.axhspan(-0.5, 0.5, color="#2e8b57", alpha=0.10)
fig.savefig(FIG / "fig4_gap_matrix.png")
plt.close(fig)

# ------------------------------------------------------------- fig 5 hybrid
fig, ax = plt.subplots(figsize=(5.6, 3.0))
h = hyb.sort_values(["language", "budget"]).reset_index(drop=True)
labels = [f"{'HI' if r.language=='hi' else 'TE'} {r.budget//1000}k" if r.budget >= 1000
          else f"{'HI' if r.language=='hi' else 'TE'} {r.budget}" for r in h.itertuples()]
ypos = np.arange(len(h))[::-1]
ax.barh(ypos, h["delta"] * 100, color=["#2e8b57" if w else "#c2503f" for w in h["win"]])
ax.axvline(0, color="black", lw=0.8)
ax.set_yticks(ypos)
ax.set_yticklabels(labels, fontsize=8)
ax.set_xlabel("Hybrid minus best single method (macro-F1 points, test split)")
fig.savefig(FIG / "fig5_hybrid_delta.png")
plt.close(fig)

# ------------------------------------------------------ fig 6 rank reversal
from matplotlib.colors import ListedColormap

RANK_CMAP = ListedColormap(["#3f9e5f", "#f0e39a", "#c2503f"])  # 1st, 2nd, 3rd
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5), constrained_layout=True)
for ax, (lang, name) in zip(axes, LANGS):
    d = ranks[ranks.language == lang].set_index("budget")[METHODS]
    rk = d.rank(axis=1, ascending=False, method="first")
    ax.imshow(rk.T.values - 1, cmap=RANK_CMAP, vmin=0, vmax=2, aspect="auto")
    ax.set_xticks(range(len(BUDGETS)))
    ax.set_xticklabels([f"{b//1000}k" if b >= 1000 else str(b) for b in BUDGETS], fontsize=8)
    ax.set_yticks(range(3))
    ax.set_yticklabels([LABELS[m] for m in METHODS], fontsize=8)
    for i in range(3):
        for j, b in enumerate(BUDGETS):
            ax.text(j, i, f"{d.loc[b, METHODS[i]]:.2f}", ha="center", va="center", fontsize=7)
    ax.set_title(name)
    ax.set_xlabel("Training examples")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
fig.text(0.5, -0.04, "Cells show macro-F1; colour encodes rank (green = best, red = worst).",
         ha="center", fontsize=8)
fig.savefig(FIG / "fig6_rank_reversal.png")
plt.close(fig)

# ---------------------------------------------------------- fig 7 tokenizer
tp = pd.read_csv(TOK / "tokenizer_stats.csv").set_index("language").loc[["hi", "te"]]
fields = [("subwords_per_word_mean", "Subwords per word"),
          ("pct_words_split_ge2", "Words split into\n2+ pieces (%)"),
          ("pct_words_split_ge3", "Words split into\n3+ pieces (%)"),
          ("pct_single_char_pieces", "Single-character\ntokens (%)")]
fig, axes = plt.subplots(1, len(fields), figsize=(7.0, 2.3), constrained_layout=True)
for ax, (col, title) in zip(axes, fields):
    vals = tp[col].values
    ax.bar([0, 1], vals, color=["#b5651d", "#2e8b57"], width=0.6)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Hindi", "Telugu"], fontsize=8)
    ax.set_title(title, fontsize=8)
    for i, v in enumerate(vals):
        ax.text(i, v, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)
fig.savefig(FIG / "fig7_tokenizer.png")
plt.close(fig)

print("figures written:")
for p in sorted(FIG.glob("*.png")):
    print(f"  {p.relative_to(ROOT)}  ({p.stat().st_size//1024} KB)")

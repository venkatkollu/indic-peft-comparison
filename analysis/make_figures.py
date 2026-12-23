"""
Regenerate every figure in paper/figures/ from the CSV results.

No model, no training, no GPU: matplotlib only.

Inputs:
  results/05-full-experiment-sweep/, results/07-test-set-evaluation/
  results/11-no-gpu-extensions/ (hybrid and Phase 1 summaries)
  results/12-tokenizer-analysis/ (tokenizer stats)
  results/13-phase2-extensions/ (seeds 5, baselines)
  results/14-new-languages/ (Phase 3 summaries, tokenizer gaps)
  results/15-paper-v2/ (five-language summaries, HuRTE, mixed models)
  data/gap_matrix.csv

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
P4 = RES / "15-paper-v2"
P3 = RES / "14-new-languages"
FIG = ROOT / "paper" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "figure.dpi": 200, "savefig.dpi": 200, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
})

COLORS = {"lora": "#3b6fb6", "dora": "#c2503f", "ia3": "#2e8b57",
          "hybrid_ia3_lora": "#7b4fa8"}
LABELS = {"lora": "LoRA", "dora": "DoRA", "ia3": "IA$^3$",
          "hybrid_ia3_lora": "Hybrid IA$^3$+LoRA"}
LANGS = [("hi", "Hindi"), ("te", "Telugu"), ("ur", "Urdu"),
         ("bn", "Bengali"), ("ta", "Tamil")]
METHODS = ["lora", "dora", "ia3"]
BUDGETS = [50, 100, 500, 1000, 2000, 20000]

cell = pd.read_csv(P4 / "01_5lang_cell_summary.csv")
aulc = pd.read_csv(P4 / "02_5lang_aulc.csv")
collapse = pd.read_csv(P4 / "04_5lang_collapse_rates.csv")
stab = pd.read_csv(P4 / "05_5lang_rank_stability.csv")
eff = pd.read_csv(P4 / "10_5lang_efficiency.csv")
hu = pd.read_csv(P4 / "12_hu_cell_summary.csv")
hyb = pd.read_csv(EXT / "09_hybrid_vs_best_single_test.csv")
gapm = pd.read_csv(ROOT / "data" / "gap_matrix.csv")
tok_hi = pd.read_csv(TOK / "tokenizer_stats.csv")
tok_p3 = pd.read_csv(TOK / "phase3_tokenizer_stats.csv")
tok_gap = pd.read_csv(P3 / "06_tokenizer_rank_gap.csv")


def budget_axis(ax, include_20k=True):
    ax.set_xscale("log")
    ticks = BUDGETS if include_20k else BUDGETS[:-1]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{b//1000}k" if b >= 1000 else str(b) for b in ticks])
    ax.set_xlabel("Training examples (log scale)")
    ax.minorticks_off()


# ---------------------------------------------------------------- fig 1 curves
fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.7), sharey=True)
for ax, (lang, name) in zip(axes.flat[:5], LANGS):
    d0 = cell[cell.language == lang]
    for m in METHODS:
        d = d0[d0["method"] == m].sort_values("budget")
        ax.plot(d["budget"], d["val_f1_mean"], marker="o", ms=3, lw=1.4,
                color=COLORS[m], label=LABELS[m])
        ax.fill_between(d["budget"], d["val_f1_mean"] - d["val_f1_ci95_halfwidth"],
                        d["val_f1_mean"] + d["val_f1_ci95_halfwidth"],
                        color=COLORS[m], alpha=0.16, lw=0)
    ax.axhline(1 / 3, ls=":", c="grey", lw=1)
    ax.text(55, 1 / 3 + 0.02, "chance (1/3)", color="grey", fontsize=6.5)
    ax.set_title(name)
    budget_axis(ax)
    ax.set_ylim(0.10, 0.78)

ax = axes.flat[5]
for m in METHODS:
    d = hu[hu["method"] == m].sort_values("budget")
    ax.plot(d["budget"], d["val_f1_mean"], marker="o", ms=3, lw=1.4,
            color=COLORS[m], label=LABELS[m])
    ax.fill_between(d["budget"], d["val_f1_mean"] - d["val_f1_ci95_halfwidth"],
                    d["val_f1_mean"] + d["val_f1_ci95_halfwidth"],
                    color=COLORS[m], alpha=0.16, lw=0)
majority_f1 = 135 / (243 + 135)
ax.axhline(majority_f1, ls=":", c="grey", lw=1)
ax.text(55, majority_f1 + 0.02, "majority macro-F1", color="grey", fontsize=6.5)
ax.set_title("Hungarian (HuRTE, val only)")
budget_axis(ax)
for a in axes[:, 0]:
    a.set_ylabel("Validation macro-F1\n(mean $\\pm$ 95% seed CI)")
axes.flat[0].legend(frameon=False, fontsize=7, loc="upper left")
fig.tight_layout(pad=0.6)
fig.savefig(FIG / "fig1_learning_curves.png")
plt.close(fig)

# -------------------------------------------------------------- fig 2 collapse
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.45))
panel_data = []
for b in BUDGETS:
    r = collapse[(collapse.scope_type == "budget") & (collapse.scope == str(b))].iloc[0]
    panel_data.append(("Budget", r, "#555555"))
for m in METHODS:
    r = collapse[(collapse.scope_type == "method") & (collapse.scope == m)].iloc[0]
    panel_data.append(("Method", r, COLORS[m]))
for lang, _ in LANGS:
    r = collapse[(collapse.scope_type == "language") & (collapse.scope == lang)].iloc[0]
    panel_data.append(("Language", r, "#7b4fa8"))
groups = {
    "Budget": [row for row in panel_data if row[0] == "Budget"],
    "Method": [row for row in panel_data if row[0] == "Method"],
    "Language": [row for row in panel_data if row[0] == "Language"],
}
titles = {
    "Budget": "By budget (45 runs each)",
    "Method": "By method (90 runs each)",
    "Language": "By language (54 runs each)",
}
xlabels = {
    "Budget": [f"{b//1000}k" if b >= 1000 else str(b) for b in BUDGETS],
    "Method": [LABELS[m] for m in METHODS],
    "Language": [name for _, name in LANGS],
}
for ax, key in zip(axes, ["Budget", "Method", "Language"]):
    rows = groups[key]
    rates = np.array([r.rate for _, r, _ in rows]) * 100
    lo = np.array([r.wilson_lo for _, r, _ in rows]) * 100
    hi = np.array([r.wilson_hi for _, r, _ in rows]) * 100
    x = np.arange(len(rows))
    ax.bar(x, rates, color=[c for _, _, c in rows], width=0.62)
    ax.errorbar(x, rates, yerr=[np.clip(rates - lo, 0, None), np.clip(hi - rates, 0, None)],
                fmt="none", ecolor="black", capsize=2.5, lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels[key], rotation=0 if key != "Language" else 35,
                       ha="center" if key != "Language" else "right")
    ax.set_title(titles[key])
    ax.set_ylim(0, 92)
    for i, (r, hi_i) in enumerate(zip(rates, hi)):
        ax.text(i, min(hi_i + 3, 88), f"{r:.0f}%", ha="center", fontsize=6.5)
axes[0].set_ylabel("% collapsed (Wilson 95% CI)")
fig.tight_layout(pad=0.5)
fig.savefig(FIG / "fig2_collapse_map.png")
plt.close(fig)

# ----------------------------------------------------------- fig 3 efficiency
fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.2), sharey=True)
handles = []
for ax, (lang, name) in zip(axes.flat[:5], LANGS):
    d0 = eff[eff.language == lang]
    for m in METHODS:
        d = d0[d0["method"] == m].sort_values("budget")
        line, = ax.plot(d["budget"], d["f1_per_mparam"], marker="o", ms=2.8,
                        lw=1.3, color=COLORS[m], label=LABELS[m])
        if not handles:
            handles.append(line)
    ax.set_title(name)
    budget_axis(ax)
    ax.set_ylim(0, 1.15)
for a in axes[:, 0]:
    a.set_ylabel("F1 per million trainable params")
ax = axes.flat[5]
ax.axis("off")
ax.legend(handles=[axes.flat[0].lines[i] for i in range(3)],
          labels=[LABELS[m] for m in METHODS], frameon=False, fontsize=8,
          loc="upper left")
ax.text(0.0, 0.42,
        "IA$^3$ is rank 1 on F1 per million\ntrainable parameters in 30/30\n"
        "language-budget cells (20/20 at\nbudgets of 500 or more).\n\n"
        "Collapsed 1,000-example cells\ndepress every method's ratio.",
        fontsize=8, va="top", transform=ax.transAxes)
fig.tight_layout(pad=0.5)
fig.savefig(FIG / "fig3_parameter_efficiency.png")
plt.close(fig)

# ------------------------------------------------------- fig 4 gap matrix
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

# ------------------------------------------ fig 6 rank grid and seed agreement
from matplotlib.colors import ListedColormap

RANK_CMAP = ListedColormap(["#3f9e5f", "#f0e39a", "#c2503f"])  # 1st, 2nd, 3rd
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9),
                         gridspec_kw={"width_ratios": [1.25, 1.0]})
ax = axes[0]
d = (cell[cell.budget == 20000]
     .pivot(index="language", columns="method", values="val_f1_mean")
     .loc[[l for l, _ in LANGS], METHODS])
rk = d.rank(axis=1, ascending=False, method="first")
ax.imshow(rk.T.values - 1, cmap=RANK_CMAP, vmin=0, vmax=2, aspect="auto")
ax.set_xticks(range(len(LANGS)))
ax.set_xticklabels([name for _, name in LANGS], fontsize=7.5)
ax.set_yticks(range(3))
ax.set_yticklabels([LABELS[m] for m in METHODS], fontsize=8)
for i, m in enumerate(METHODS):
    for j, (lang, _) in enumerate(LANGS):
        ax.text(j, i, f"{d.loc[lang, m]:.2f}", ha="center", va="center", fontsize=7.5)
ax.set_title("20,000 examples: macro-F1 and rank")
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)

ax = axes[1]
w = (stab.pivot(index="language", columns="budget", values="val_kendall_w_across_seeds")
     .loc[[l for l, _ in LANGS], BUDGETS])
im = ax.imshow(w.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
ax.set_xticks(range(len(BUDGETS)))
ax.set_xticklabels([f"{b//1000}k" if b >= 1000 else str(b) for b in BUDGETS], fontsize=7.5)
ax.set_yticks(range(len(LANGS)))
ax.set_yticklabels([name for _, name in LANGS], fontsize=7.5)
for i in range(len(LANGS)):
    for j in range(len(BUDGETS)):
        val = w.values[i, j]
        ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=6.5,
                color="white" if val > 0.55 else "black")
ax.set_title("Seed agreement: Kendall's $W$ (validation)")
ax.set_xlabel("Training examples")
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
fig.tight_layout(pad=0.7)
fig.savefig(FIG / "fig6_rank_reversal.png")
plt.close(fig)

# ---------------------------------------------------------- fig 7 tokenizer
t = tok_hi.set_index("language")
t3 = tok_p3.set_index("language")
tok_order = ["hi", "te", "ur", "bn", "ta", "hu"]
tok_names = {"hi": "Hindi", "te": "Telugu", "ur": "Urdu",
             "bn": "Bengali", "ta": "Tamil", "hu": "Hungarian"}
sw = []
for lang in tok_order:
    src = t if lang in t.index else t3
    sw.append(float(src.loc[lang, "subwords_per_word_mean"]))
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
ax = axes[0]
bar_colors = ["#3b6fb6", "#2e8b57", "#7b4fa8", "#c2503f", "#b5651d", "#666666"]
x = np.arange(len(tok_order))
ax.bar(x, sw, color=bar_colors, width=0.62)
ax.set_xticks(x)
ax.set_xticklabels([tok_names[l] for l in tok_order], rotation=25, ha="right")
ax.set_ylabel("Subwords per whitespace word")
ax.set_title("XLM-R tokenizer fragmentation")
ax.set_ylim(0, 2.75)
for i, v in enumerate(sw):
    ax.text(i, v + 0.04, f"{v:.2f}", ha="center", fontsize=7)

ax = axes[1]
tg = tok_gap.set_index("language").loc[[l for l, _ in LANGS]]
ax.scatter(tg["subwords_per_word"], tg["val_ia3_minus_lora"], s=46,
           color="#2e8b57", zorder=3)
for lang, name in LANGS:
    row = tg.loc[lang]
    ax.annotate(name, (row["subwords_per_word"], row["val_ia3_minus_lora"]),
                textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7)
ax.axhline(0, color="grey", lw=0.8, ls=":")
ax.set_xlabel("XLM-R subwords per word")
ax.set_ylabel("Mean validation IA$^3$ $-$ LoRA gap")
ax.set_title("Fertility does not order the gap")
ax.set_xlim(1.15, 2.55)
ax.set_ylim(0, 0.055)
fig.tight_layout(pad=0.7)
fig.savefig(FIG / "fig7_tokenizer.png")
plt.close(fig)

print("figures written:")
for p in sorted(FIG.glob("*.png")):
    print(f"  {p.relative_to(ROOT)}  ({p.stat().st_size//1024} KB)")

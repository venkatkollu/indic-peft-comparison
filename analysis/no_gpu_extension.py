"""
No-GPU extension analyses for the Indic PEFT comparison.

Reads only files already present under results/ and writes new derived tables to
results/11-no-gpu-extensions/. No model training, no forward passes, no GPU.

Analyses
--------
1. AULC          area under the macro-F1 learning curve over log2(budget)
2. Critical budget  log-linear crossover where IA3 overtakes max(LoRA, DoRA)
3. Consistency tests  sign test across language x budget cells; seed-paired deltas
4. Rank stability     Kendall's W across seeds; Kendall tau between languages,
                      and validation-vs-test rank agreement
5. Compute efficiency F1 per M trainable params; headroom gain per GPU-hour
6. Collapse rates     Wilson 95% intervals per method and per budget band
7. Hybrid trend       OLS of hybrid gain on log2(budget); win rate by budget
8. Pareto frontier    non-dominated (params, F1) and (GPU-minutes, F1) points

Usage: python3 analysis/no_gpu_extension.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "11-no-gpu-extensions"
OUT.mkdir(parents=True, exist_ok=True)

BASE = 1.0 / 3.0  # one-class chance macro-F1 on 3-way NLI

prim = pd.read_csv(RES / "05-full-experiment-sweep" / "experiment_results.csv")
test = pd.read_csv(RES / "07-test-set-evaluation" / "test_results.csv")
hyb = pd.read_csv(RES / "08-hybrid-ia3-lora" / "hybrid_experiment_results.csv")
hyb_test = pd.read_csv(RES / "09-hybrid-test-eval" / "hybrid_test_results.csv")

METHODS = ["lora", "dora", "ia3"]
LANGS = ["hi", "te"]
BUDGETS = sorted(prim["budget"].unique().tolist())
T95_DF2 = 4.302652729

summary = (
    prim.groupby(["method", "language", "budget"])["macro_f1"]
    .agg(["mean", "std", "count"])
    .reset_index()
)

# ---------------------------------------------------------------- 0. integrity
# Reproduce the published ranking table from the raw logs as a self-check.
published = pd.read_csv(RES / "06-results-analysis" / "ranking_table.csv")
wide = summary.pivot_table(index=["language", "budget"], columns="method", values="mean").reset_index()
chk = published.merge(wide, on=["language", "budget"], suffixes=("_pub", "_raw"))
for m in METHODS:
    assert np.allclose(chk[f"{m}_pub" if f"{m}_pub" in chk else m],
                       chk[f"{m}_raw" if f"{m}_raw" in chk else m], atol=1e-9), f"{m} mismatch"
assert len(prim) == 108, len(prim)
print(f"[ok] raw logs reproduce published ranking table; {len(prim)} primary runs, "
      f"{len(test)} test runs, {len(hyb)} hybrid runs")

# ------------------------------------------------------- 1. AULC (log-budget)
# Trapezoid rule over log2(budget), normalised by log2 range -> "average F1
# across the annotation-budget axis", weighting every order of magnitude equally.
logb = np.log2(np.array(BUDGETS, dtype=float))
aulc_rows = []
for lang in LANGS:
    for m in METHODS:
        f1 = wide[wide.language == lang].sort_values("budget")[m].to_numpy()
        aulc = np.trapezoid(f1, logb) / (logb[-1] - logb[0])
        aulc_lo = np.trapezoid(f1[:4], logb[:4]) / (logb[3] - logb[0])  # 50..1000
        aulc_hi = np.trapezoid(f1[3:], logb[3:]) / (logb[-1] - logb[3])  # 1000..20000
        aulc_rows.append(
            {"language": lang, "method": m, "aulc_overall": aulc,
             "aulc_low_budget_50_1000": aulc_lo, "aulc_high_budget_1000_20000": aulc_hi,
             "f1_at_50": f1[0], "f1_at_20000": f1[-1], "f1_max": f1.max()}
        )
aulc = pd.DataFrame(aulc_rows).sort_values(["language", "aulc_overall"], ascending=[True, False])
aulc.to_csv(OUT / "01_aulc_by_method_language.csv", index=False)

# --------------------------------------------------------- 2. critical budget
# First budget at which IA3 exceeds max(LoRA, DoRA) and stays ahead; the exact
# crossing is interpolated linearly in log2(budget).
crit_rows = []
for lang in LANGS:
    d = wide[wide.language == lang].sort_values("budget").reset_index(drop=True)
    lead = d["ia3"].to_numpy() - d[["lora", "dora"]].max(axis=1).to_numpy()
    sustained = None
    for i in range(len(d)):
        if lead[i] > 0 and all(x > 0 for x in lead[i:]):
            sustained = i
            break
    crossing = None
    for i in range(1, len(d)):
        if lead[i - 1] <= 0 < lead[i]:
            x0, x1 = logb[i - 1], logb[i]
            y0, y1 = lead[i - 1], lead[i]
            crossing = float(2 ** (x0 + (0 - y0) * (x1 - x0) / (y1 - y0)))
            break
    crit_rows.append({
        "language": lang,
        "first_sustained_lead_budget": int(d["budget"].iloc[sustained]) if sustained is not None else None,
        "interpolated_crossover_budget": crossing,
        "n_cells_ia3_leads": int((lead > 0).sum()),
        "n_cells": int(len(lead)),
        "lead_at_20000": float(lead[-1]),
    })
crit = pd.DataFrame(crit_rows)
crit.to_csv(OUT / "02_critical_budget.csv", index=False)

# --------------------------------------------------- 3. consistency / effect
# Unit of analysis = language x budget cell (12 cells). Sign test asks whether
# IA3 leads more often than chance, independent of seed noise.
cell = wide.copy()
cell["best_baseline"] = cell[["lora", "dora"]].max(axis=1)
cell["delta_ia3_vs_best"] = cell["ia3"] - cell["best_baseline"]
cell["ia3_leads"] = cell["delta_ia3_vs_best"] > 0
cell.to_csv(OUT / "03_cell_level_deltas.csv", index=False)


def sign_test(k, n):
    r = stats.binomtest(k, n, 0.5, alternative="two-sided")
    return r.pvalue


cons_rows = []
for label, sub in [("all_cells", cell), ("budget_ge_500", cell[cell.budget >= 500])]:
    k, n = int(sub["ia3_leads"].sum()), len(sub)
    cons_rows.append({"comparison": "ia3_vs_best_baseline", "subset": label,
                      "wins": k, "cells": n, "win_rate": k / n,
                      "sign_test_p": sign_test(k, n),
                      "mean_delta_f1": sub["delta_ia3_vs_best"].mean()})

# Seed-paired deltas: the same seed is reused across methods, so pair on seed.
pairs = prim.pivot_table(index=["language", "budget", "seed"], columns="method", values="macro_f1").reset_index()
pairs["ia3_minus_lora"] = pairs["ia3"] - pairs["lora"]
pairs["ia3_minus_dora"] = pairs["ia3"] - pairs["dora"]
pairs["lora_minus_dora"] = pairs["lora"] - pairs["dora"]
for comp in ["ia3_minus_lora", "ia3_minus_dora", "lora_minus_dora"]:
    for lang in LANGS:
        x = pairs.loc[pairs.language == lang, comp]
        half = T95_DF2 * x.std(ddof=1) / np.sqrt(len(x))  # descriptive only
        cons_rows.append({"comparison": comp, "subset": f"paired_seed_{lang}",
                          "wins": int((x > 0).sum()), "cells": len(x),
                          "win_rate": float((x > 0).mean()),
                          "sign_test_p": sign_test(int((x > 0).sum()), len(x)),
                          "mean_delta_f1": float(x.mean()),
                          "delta_ci95_halfwidth_descriptive": float(half)})
cons = pd.DataFrame(cons_rows)
cons.to_csv(OUT / "04_consistency_tests.csv", index=False)

# ------------------------------------------------------------ 4. rank stability
def kendall_w(block):
    """Kendall's W (no-tie approximation) for seeds x methods rank block."""
    ranks = block.rank(axis=1).to_numpy()  # rank methods within each seed
    m, n = ranks.shape
    rs = ranks.sum(axis=0)
    s = ((rs - rs.mean()) ** 2).sum()
    return 12 * s / (m ** 2 * (n ** 3 - n))


stab_rows = []
for (lang, b), g in prim.groupby(["language", "budget"]):
    block = g.pivot_table(index="seed", columns="method", values="macro_f1")[METHODS]
    stab_rows.append({"scope": "within_cell", "language": lang, "budget": int(b),
                      "kendall_w_across_seeds": kendall_w(block),
                      "mean_range_f1": float((block.max(axis=1) - block.min(axis=1)).mean())})
# agreement between languages at each budget (method order)
for b in BUDGETS:
    a = wide[wide.budget == b].set_index("language")[METHODS]
    tau = stats.kendalltau(a.loc["hi"], a.loc["te"]).statistic
    stab_rows.append({"scope": "hi_vs_te", "language": "hi/te", "budget": int(b),
                      "kendall_w_across_seeds": np.nan, "kendall_tau_hi_te": float(tau)})
# validation vs held-out test rank agreement (same method order?)
vs_rows = []
for lang in LANGS:
    for b in BUDGETS:
        v = wide[(wide.language == lang) & (wide.budget == b)].set_index("language")[METHODS].iloc[0]
        t = test[(test.language == lang) & (test.budget == b)].groupby("method")["test_macro_f1"].mean()[METHODS]
        vs_rows.append({"language": lang, "budget": int(b),
                        "kendall_tau_val_vs_test": float(stats.kendalltau(v, t).statistic),
                        "val_top": v.idxmax(), "test_top": t.idxmax(),
                        "top_agrees": bool(v.idxmax() == t.idxmax()),
                        "max_val_minus_test_gap": float((v - t).max())})
stab = pd.DataFrame(stab_rows)
stab.to_csv(OUT / "05_rank_stability.csv", index=False)
vst = pd.DataFrame(vs_rows)
vst.to_csv(OUT / "06_validation_vs_test_agreement.csv", index=False)

# ------------------------------------------------------- 5. compute efficiency
eff = []
for lang in LANGS:
    for b in BUDGETS:
        for m in METHODS:
            r = prim[(prim.language == lang) & (prim.budget == b) & (prim["method"] == m)]
            f1 = r["macro_f1"].mean()
            params = r["trainable_params"].mean()
            mins = r["training_time_sec"].mean() / 60.0
            eff.append({"language": lang, "budget": int(b), "method": m,
                        "f1_mean": f1, "trainable_params": params,
                        "train_minutes_mean": mins,
                        "f1_per_mparam": f1 / (params / 1e6),
                        "f1_per_gpu_minute": f1 / mins})
eff = pd.DataFrame(eff)
eff.to_csv(OUT / "07_compute_efficiency.csv", index=False)

# ---------------------------------------------------------- 6. collapse rates
prim["collapsed"] = np.isclose(prim["accuracy"], BASE, atol=0.001)


def wilson(k, n, z=1.959963985):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / d
    return (max(0.0, c - h), min(1.0, c + h))


col_rows = []
for scope, g in [("all", prim)] + [(f"method={m}", prim[prim["method"] == m]) for m in METHODS] + \
                [(f"budget<=100", prim[prim.budget <= 100]), (f"budget>=500", prim[prim.budget >= 500])]:
    k, n = int(g["collapsed"].sum()), len(g)
    lo, hi = wilson(k, n)
    col_rows.append({"scope": scope, "collapsed": k, "runs": n, "rate": k / n,
                     "wilson_lo": lo, "wilson_hi": hi})
for b in BUDGETS:
    g = prim[prim.budget == b]
    k, n = int(g["collapsed"].sum()), len(g)
    lo, hi = wilson(k, n)
    col_rows.append({"scope": f"budget={int(b)}", "collapsed": k, "runs": n,
                     "rate": k / n, "wilson_lo": lo, "wilson_hi": hi})
col = pd.DataFrame(col_rows)
col.to_csv(OUT / "08_collapse_rates_wilson.csv", index=False)

# --------------------------------------------------------------- 7. hybrid trend
best_single_test = (test.groupby(["language", "budget", "method"])["test_macro_f1"].mean()
                    .groupby(["language", "budget"]).max().rename("best_single"))
ht = hyb_test.groupby(["language", "budget"])["test_macro_f1"].mean().rename("hybrid")
hyb_cmp = pd.concat([best_single_test, ht], axis=1).reset_index()
hyb_cmp["delta"] = hyb_cmp["hybrid"] - hyb_cmp["best_single"]
hyb_cmp["win"] = hyb_cmp["delta"] > 0
hyb_cmp["log2_budget"] = np.log2(hyb_cmp["budget"])
slope, intercept, r, p, se = stats.linregress(hyb_cmp["log2_budget"], hyb_cmp["delta"])
hyb_cmp.to_csv(OUT / "09_hybrid_vs_best_single_test.csv", index=False)
hyb_stats = {"cells": len(hyb_cmp), "wins": int(hyb_cmp["win"].sum()),
             "win_rate": float(hyb_cmp["win"].mean()),
             "sign_test_p": sign_test(int(hyb_cmp["win"].sum()), len(hyb_cmp)),
             "mean_delta": float(hyb_cmp["delta"].mean()),
             "ols_delta_vs_log2budget_slope": float(slope),
             "ols_r2": float(r ** 2), "ols_p": float(p)}
(OUT / "10_hybrid_trend.json").write_text(json.dumps(hyb_stats, indent=2))

# ----------------------------- 8b. ranking robustness excluding collapsed runs
# Reviewer's first question: are the winners an artefact of collapsed seeds?
rob_rows = []
for lang in LANGS:
    for b in BUDGETS:
        g = prim[(prim.language == lang) & (prim.budget == b)]
        inc = g.groupby("method")["macro_f1"].mean()
        ok = (g[~g["collapsed"]].groupby("method")["macro_f1"].agg(["mean", "count"])
              .reindex(METHODS))
        rob_rows.append({
            "language": lang, "budget": int(b),
            "top_all_runs": inc.idxmax(),
            "top_valid_only": ok["mean"].idxmax() if ok["mean"].notna().any() else "all_collapsed",
            "n_valid_lora": 0 if pd.isna(ok.loc["lora", "count"]) else int(ok.loc["lora", "count"]),
            "n_valid_dora": 0 if pd.isna(ok.loc["dora", "count"]) else int(ok.loc["dora", "count"]),
            "n_valid_ia3": 0 if pd.isna(ok.loc["ia3", "count"]) else int(ok.loc["ia3", "count"]),
            "same_top": bool(inc.idxmax() == ok["mean"].idxmax()),
        })
rob = pd.DataFrame(rob_rows)
rob.to_csv(OUT / "14_ranking_robustness_excluding_collapsed.csv", index=False)

# ------------------------------------------------------------ 8. Pareto fronts
pareto_rows = []
for lang in LANGS:
    d = eff[eff.language == lang]
    for metric in ["f1_per_mparam"]:
        for b in BUDGETS:
            for m in METHODS:
                row = d[(d.budget == b) & (d["method"] == m)].iloc[0]
                pareto_rows.append({"language": lang, "metric": metric, "budget": int(b),
                                    "method": m, "value": row[metric]})
pareto = pd.DataFrame(pareto_rows)
pareto["rank_in_budget"] = pareto.groupby(["language", "metric", "budget"])["value"].rank(ascending=False)
pareto.to_csv(OUT / "11_efficiency_ranks.csv", index=False)
won = (pareto[pareto["rank_in_budget"] == 1]
       .groupby(["language", "metric"])["method"].value_counts().rename("wins").reset_index())
won.to_csv(OUT / "12_efficiency_wins.csv", index=False)

# Whole-grid cost: the two efficiency axes are not aligned, so no method dominates.
cost = prim.groupby("method").agg(trainable_params=("trainable_params", "mean"),
                                   grid_gpu_minutes=("training_time_sec", lambda s: s.sum() / 60.0),
                                   peak_mem_gb=("peak_gpu_memory_gb", "mean")).reset_index()
cost["param_rank"] = cost["trainable_params"].rank().astype(int)
cost["time_rank"] = cost["grid_gpu_minutes"].rank().astype(int)
cost.to_csv(OUT / "13_grid_cost_pareto.csv", index=False)

# ----------------------------------------------------------------- console log
print("\n=== AULC (mean macro-F1 across log-budget axis) ===")
print(aulc.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
print("\n=== Critical budget ===")
print(crit.to_string(index=False))
print("\n=== Consistency ===")
print(cons.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
print("\n=== Collapse rates ===")
print(col.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
print("\n=== Hybrid trend ===")
print(json.dumps(hyb_stats, indent=2))
print("\n=== Efficiency wins (rank 1 cells) ===")
print(won.to_string(index=False))
print("\n=== Ranking robustness (exclude collapsed runs) ===")
print(f"top method unchanged in {int(rob['same_top'].sum())}/{len(rob)} cells")
print(rob.to_string(index=False))
print("\n=== Grid cost (two axes) ===")
print(cost.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
print("\n=== Validation vs test top-method agreement ===")
print(f"{int(vst['top_agrees'].sum())}/{len(vst)} cells agree")
print(vst.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
print(f"\n[wrote] {OUT}")

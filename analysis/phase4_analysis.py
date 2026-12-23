"""
Phase 4 paper-analysis script.

Combines the validated primary sweep (Hindi, Telugu) and Phase 3 sweeps
(Urdu, Bengali, Tamil) into the five-language summary files used by the
paper tables and figures. Also summarises the Hungarian HuRTE 2-way case
study, which is kept separate (validation only, no labeled test).

Reads only files already present under results/; no GPU, no training.
Writes results/15-paper-v2/01..13. The mixed-effects models that produce
files 14..20 live in analysis/mixed_effects.py.

Usage: python3 analysis/phase4_analysis.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "15-paper-v2"
OUT.mkdir(parents=True, exist_ok=True)

LANGS = ["hi", "te", "ur", "bn", "ta"]
METHODS = ["lora", "dora", "ia3"]
BUDGETS = [50, 100, 500, 1000, 2000, 20000]
T95_DF2 = 4.302652729
CHANCE = 1.0 / 3.0
BACKBONE = 278_000_000


def wilson(k, n, z=1.959963985):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def kendall_w(block):
    """Kendall's W (no-tie approximation) for seeds x methods rank block."""
    ranks = block.rank(axis=1).to_numpy()
    m, n = ranks.shape
    rs = ranks.sum(axis=0)
    s = ((rs - rs.mean()) ** 2).sum()
    return 12 * s / (m ** 2 * (n ** 3 - n))


def t_halfwidth(values):
    return T95_DF2 * values.std(ddof=1) / np.sqrt(len(values))


# ------------------------------------------------------------------ load data
val_parts = [
    pd.read_csv(RES / "05-full-experiment-sweep" / "experiment_results.csv")
]
test_parts = [
    pd.read_csv(RES / "07-test-set-evaluation" / "test_results.csv")
]
for lang in ["ur", "bn", "ta"]:
    val_parts.append(pd.read_csv(RES / "14-new-languages" / f"{lang}_validation_results.csv"))
    test_parts.append(pd.read_csv(RES / "14-new-languages" / f"{lang}_test_results.csv"))
val = pd.concat(val_parts, ignore_index=True)
test = pd.concat(test_parts, ignore_index=True)
assert len(val) == 270 and len(test) == 270, (len(val), len(test))
assert sorted(val["language"].unique()) == ["bn", "hi", "ta", "te", "ur"]
assert set(val["method"].unique()) == set(METHODS)
assert sorted(val["budget"].unique()) == BUDGETS
val["collapsed"] = np.isclose(val["accuracy"], CHANCE, atol=0.001)

hu = pd.read_csv(RES / "14-new-languages" / "hu_validation_results.csv")
audit = pd.read_csv(RES / "14-new-languages" / "audit.csv")
hu_valid = audit[(audit.language == "hu") & (audit.party == "valid")].iloc[0]
hu_n = int(hu_valid.rows)
hu_n0, hu_n1 = int(hu_valid.label_0), int(hu_valid.label_1)
hu_majority_class = 1 if hu_n1 >= hu_n0 else 0
hu_n_major = max(hu_n0, hu_n1)
hu_n_minor = min(hu_n0, hu_n1)
HU_MAJ_ACC = hu_n_major / hu_n
HU_MIN_ACC = hu_n_minor / hu_n
HU_MAJ_F1 = hu_n_major / (hu_n + hu_n_major)  # macro-F1 of an all-majority predictor

# ------------------------------------------------------- 01. cell summary
rows = []
for lang in LANGS:
    for b in BUDGETS:
        for m in METHODS:
            v = val[(val.language == lang) & (val.budget == b) & (val.method == m)]
            t = test[(test.language == lang) & (test.budget == b) & (test.method == m)]
            assert len(v) == 3 and len(t) == 3
            rows.append({
                "language": lang, "budget": b, "method": m, "seeds": len(v),
                "val_f1_mean": v["macro_f1"].mean(),
                "val_f1_sd": v["macro_f1"].std(ddof=1),
                "val_f1_ci95_halfwidth": t_halfwidth(v["macro_f1"]),
                "val_acc_mean": v["accuracy"].mean(),
                "val_collapsed": int(v["collapsed"].sum()),
                "test_f1_mean": t["test_macro_f1"].mean(),
                "test_f1_sd": t["test_macro_f1"].std(ddof=1),
                "test_f1_ci95_halfwidth": t_halfwidth(t["test_macro_f1"]),
                "test_acc_mean": t["test_accuracy"].mean(),
                "trainable_params": v["trainable_params"].mean(),
                "mean_training_time_sec": v["training_time_sec"].mean(),
                "mean_peak_gpu_memory_gb": v["peak_gpu_memory_gb"].mean(),
            })
cell = pd.DataFrame(rows)
cell.to_csv(OUT / "01_5lang_cell_summary.csv", index=False)

# ------------------------------------------------------------- 02. AULC
logb = np.log2(np.array(BUDGETS, dtype=float))
aulc_rows = []
for lang in LANGS:
    d = cell[cell.language == lang]
    for m in METHODS:
        dm = d[d.method == m].sort_values("budget")
        f1 = dm["val_f1_mean"].to_numpy()
        f1t = dm["test_f1_mean"].to_numpy()
        aulc_rows.append({
            "language": lang, "method": m,
            "aulc_val": np.trapezoid(f1, logb) / (logb[-1] - logb[0]),
            "aulc_low_val_50_1000": np.trapezoid(f1[:4], logb[:4]) / (logb[3] - logb[0]),
            "aulc_high_val_1000_20000": np.trapezoid(f1[3:], logb[3:]) / (logb[-1] - logb[3]),
            "aulc_test": np.trapezoid(f1t, logb) / (logb[-1] - logb[0]),
        })
aulc = pd.DataFrame(aulc_rows).sort_values(["language", "aulc_val"], ascending=[True, False])
aulc.to_csv(OUT / "02_5lang_aulc.csv", index=False)

# ---------------------------------------------------- 03. critical budget
wide_val = cell.pivot_table(index=["language", "budget"], columns="method", values="val_f1_mean")
crit_rows = []
for lang in LANGS:
    d = wide_val.loc[lang].reindex(BUDGETS)
    lead = (d["ia3"] - d[["lora", "dora"]].max(axis=1)).to_numpy()
    sustained = None
    for i in range(len(d)):
        if lead[i] > 0 and all(x > 0 for x in lead[i:]):
            sustained = int(BUDGETS[i])
            break
    # first crossing from <=0 to >0 (linear interpolation on log2 budget)
    crossing = None
    for i in range(1, len(d)):
        if lead[i - 1] <= 0 < lead[i]:
            x0, x1 = logb[i - 1], logb[i]
            crossing = float(2 ** (x0 + (0 - lead[i - 1]) * (x1 - x0) / (lead[i] - lead[i - 1])))
            break
    crit_rows.append({
        "language": lang,
        "first_sustained_lead_budget": sustained,
        "interpolated_crossover_budget": crossing,
        "n_cells_ia3_leads": int((lead > 0).sum()),
        "n_cells": len(lead),
        "lead_at_20000": float(lead[-1]),
    })
crit = pd.DataFrame(crit_rows)
crit.to_csv(OUT / "03_5lang_critical_budget.csv", index=False)

# -------------------------------------------------- 04. collapse rates
col_rows = []


def add_collapse(scope_type, scope, mask):
    g = val[mask]
    k, n = int(g["collapsed"].sum()), len(g)
    lo, hi = wilson(k, n)
    col_rows.append({"scope_type": scope_type, "scope": scope,
                     "collapsed": k, "runs": n, "rate": k / n,
                     "wilson_lo": lo, "wilson_hi": hi})


add_collapse("all", "all", pd.Series(True, index=val.index))
for m in METHODS:
    add_collapse("method", m, val["method"] == m)
for b in BUDGETS:
    add_collapse("budget", str(b), val["budget"] == b)
for lang in LANGS:
    add_collapse("language", lang, val["language"] == lang)
for lang in LANGS:
    for m in METHODS:
        add_collapse("language_method", f"{lang}:{m}",
                     (val["language"] == lang) & (val["method"] == m))
col = pd.DataFrame(col_rows)
col.to_csv(OUT / "04_5lang_collapse_rates.csv", index=False)

# ---------------------------------------------- 05. rank stability by cell
stab_rows = []
for lang in LANGS:
    for b in BUDGETS:
        gv = val[(val.language == lang) & (val.budget == b)]
        gt = test[(test.language == lang) & (test.budget == b)]
        bv = gv.pivot_table(index="seed", columns="method", values="macro_f1")[METHODS]
        bt = gt.pivot_table(index="seed", columns="method", values="test_macro_f1")[METHODS]
        mv = bv.mean()
        mt = bt.mean()
        stab_rows.append({
            "language": lang, "budget": b,
            "val_kendall_w_across_seeds": kendall_w(bv),
            "val_mean_range_f1": float((bv.max(axis=1) - bv.min(axis=1)).mean()),
            "val_top_method": mv.idxmax(), "val_top_f1_mean": float(mv.max()),
            "test_kendall_w_across_seeds": kendall_w(bt),
            "test_top_method": mt.idxmax(), "test_top_f1_mean": float(mt.max()),
        })
stab = pd.DataFrame(stab_rows)
stab.to_csv(OUT / "05_5lang_rank_stability.csv", index=False)

# ------------------------------------------- 06. agreement between languages
tau_rows = []
for b in BUDGETS:
    d = cell[cell.budget == b].pivot(index="language", columns="method", values="val_f1_mean")
    dt = cell[cell.budget == b].pivot(index="language", columns="method", values="test_f1_mean")
    for i, a in enumerate(LANGS):
        for c in LANGS[i + 1:]:
            tau_rows.append({
                "budget": b, "lang_a": a, "lang_b": c,
                "kendall_tau_val": float(stats.kendalltau(d.loc[a, METHODS], d.loc[c, METHODS]).statistic),
                "kendall_tau_test": float(stats.kendalltau(dt.loc[a, METHODS], dt.loc[c, METHODS]).statistic),
            })
pd.DataFrame(tau_rows).to_csv(OUT / "06_5lang_language_tau.csv", index=False)

# ---------------------------------------------- 07. test vs validation gap
tv = cell[["language", "budget", "method", "val_f1_mean", "test_f1_mean"]].copy()
tv["test_minus_val_f1"] = tv["test_f1_mean"] - tv["val_f1_mean"]
tv["abs_gap"] = tv["test_minus_val_f1"].abs()
tv.to_csv(OUT / "07_5lang_test_vs_val.csv", index=False)

agree_rows = []
for lang in LANGS:
    for b in BUDGETS:
        r = stab[(stab.language == lang) & (stab.budget == b)].iloc[0]
        agree_rows.append({
            "language": lang, "budget": b,
            "val_top_method": r["val_top_method"], "test_top_method": r["test_top_method"],
            "top_agrees": bool(r["val_top_method"] == r["test_top_method"]),
            "val_top_f1_mean": r["val_top_f1_mean"], "test_top_f1_mean": r["test_top_f1_mean"],
        })
pd.DataFrame(agree_rows).to_csv(OUT / "08_5lang_split_agreement.csv", index=False)

# ------------------------------------- 09. robustness excluding collapsed
rob_rows = []
for lang in LANGS:
    for b in BUDGETS:
        g = val[(val.language == lang) & (val.budget == b)]
        inc = g.groupby("method")["macro_f1"].mean()
        ok = g[~g["collapsed"]].groupby("method")["macro_f1"].agg(["mean", "count"]).reindex(METHODS)
        top_valid = ok["mean"].idxmax() if ok["mean"].notna().any() else "all_collapsed"
        rob_rows.append({
            "language": lang, "budget": b,
            "top_all_runs": inc.idxmax(), "top_valid_only": top_valid,
            "same_top": bool(inc.idxmax() == top_valid),
            "n_valid_lora": 0 if pd.isna(ok.loc["lora", "count"]) else int(ok.loc["lora", "count"]),
            "n_valid_dora": 0 if pd.isna(ok.loc["dora", "count"]) else int(ok.loc["dora", "count"]),
            "n_valid_ia3": 0 if pd.isna(ok.loc["ia3", "count"]) else int(ok.loc["ia3", "count"]),
        })
rob = pd.DataFrame(rob_rows)
rob.to_csv(OUT / "09_5lang_robustness.csv", index=False)

# ------------------------------------------------- 10. compute efficiency
eff_rows = []
for lang in LANGS:
    for b in BUDGETS:
        for m in METHODS:
            g = val[(val.language == lang) & (val.budget == b) & (val.method == m)]
            f1 = g["macro_f1"].mean()
            params = g["trainable_params"].mean()
            mins = g["training_time_sec"].mean() / 60.0
            eff_rows.append({
                "language": lang, "budget": b, "method": m,
                "f1_mean": f1, "trainable_params": params,
                "train_minutes_mean": mins,
                "f1_per_mparam": f1 / (params / 1e6),
                "f1_per_gpu_minute": f1 / mins,
            })
eff = pd.DataFrame(eff_rows)
eff["rank_f1_per_mparam"] = eff.groupby(["language", "budget"])["f1_per_mparam"].rank(ascending=False)
eff.to_csv(OUT / "10_5lang_efficiency.csv", index=False)

# --------------------------------------------------------- 11. grid costs
cost_rows = []
for m in METHODS:
    g = val[val.method == m]
    at20 = eff[(eff.method == m) & (eff.budget == 20000)]
    high = eff[(eff.method == m) & (eff.budget >= 500)]
    cost_rows.append({
        "method": m,
        "trainable_params": g["trainable_params"].mean(),
        "pct_of_backbone": g["trainable_params"].mean() / BACKBONE * 100,
        "grid_gpu_minutes": g["training_time_sec"].sum() / 60.0,
        "peak_mem_gb": g["peak_gpu_memory_gb"].mean(),
        "f1_per_mparam_20k_mean": at20["f1_per_mparam"].mean(),
        "rank1_cells_budget_ge_500": int((high["rank_f1_per_mparam"] == 1).sum()),
        "cells_budget_ge_500": len(high),
        "rank1_cells_all": int((eff[eff.method == m]["rank_f1_per_mparam"] == 1).sum()),
    })
pd.DataFrame(cost_rows).to_csv(OUT / "11_5lang_costs.csv", index=False)

# ----------------------------------------------- 12. HuRTE cell summary
hu = hu.copy()
hu["collapsed_chance"] = np.isclose(hu["accuracy"], 0.5, atol=0.001)
hu["single_class"] = (
    np.isclose(hu["accuracy"], HU_MAJ_ACC, atol=1e-4)
    | np.isclose(hu["accuracy"], HU_MIN_ACC, atol=1e-4)
)
hu["at_or_below_majority"] = hu["accuracy"] <= HU_MAJ_ACC + 1e-6
hu["above_majority"] = hu["accuracy"] > HU_MAJ_ACC + 1e-6
hu_cell_rows = []
for b in sorted(hu["budget"].unique()):
    for m in METHODS:
        g = hu[(hu.budget == b) & (hu.method == m)]
        hu_cell_rows.append({
            "language": "hu", "dataset": "HuRTE", "task": "2-way RTE", "budget": int(b), "method": m,
            "val_f1_mean": g["macro_f1"].mean(),
            "val_f1_sd": g["macro_f1"].std(ddof=1),
            "val_f1_ci95_halfwidth": t_halfwidth(g["macro_f1"]),
            "val_acc_mean": g["accuracy"].mean(),
            "single_class_runs": int(g["single_class"].sum()),
            "at_or_below_majority_runs": int(g["at_or_below_majority"].sum()),
            "above_majority_runs": int(g["above_majority"].sum()),
            "collapsed_chance_runs": int(g["collapsed_chance"].sum()),
            "mean_training_time_sec": g["training_time_sec"].mean(),
            "trainable_params": g["trainable_params"].mean(),
        })
pd.DataFrame(hu_cell_rows).to_csv(OUT / "12_hu_cell_summary.csv", index=False)

hu_summary = pd.DataFrame([{
    "language": "hu", "dataset": "HuRTE", "task": "2-way RTE", "runs": len(hu),
    "valid_rows": hu_n, "valid_label_0": hu_n0, "valid_label_1": hu_n1,
    "majority_accuracy": HU_MAJ_ACC, "majority_macro_f1": HU_MAJ_F1,
    "chance_rule_collapsed": int(hu["collapsed_chance"].sum()),
    "single_class_runs": int(hu["single_class"].sum()),
    "at_or_below_majority_runs": int(hu["at_or_below_majority"].sum()),
    "above_majority_runs": int(hu["above_majority"].sum()),
    "max_accuracy": hu["accuracy"].max(),
    "max_macro_f1": hu["macro_f1"].max(),
}])
hu_summary.to_csv(OUT / "13_hu_floor_summary.csv", index=False)

# ------------------------------------------------------------ console log
print(f"[phase4] 5-language validation runs: {len(val)}, test runs: {len(test)}")
print(f"[phase4] collapse: {int(val['collapsed'].sum())}/{len(val)} "
      f"({val['collapsed'].mean()*100:.1f}%)")
print("[phase4] written files:")
for p in sorted(OUT.glob("0*.csv")) + sorted(OUT.glob("1[0-3]_*.csv")):
    print(f"  {p.relative_to(ROOT)}")

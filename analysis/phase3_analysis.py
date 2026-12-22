#!/usr/bin/env python3
"""Summarise the validated Phase 3 new-language results (CPU only).

Inputs (results/14-new-languages/):
    {ur,bn,ta}_validation_results.csv, {ur,bn,ta}_test_results.csv
    hu_validation_results.csv
    {ur,bn,ta,hu}_environment.json
    manifest.json, audit.csv

Outputs (results/14-new-languages/):
    01_cell_summary.csv         3-seed validation/test means per language x method x budget
    02_rank_stability.csv       Kendall's W across seeds, mean per-seed F1 range, top method
    03_collapse_rates.csv       collapse counts/rates with Wilson intervals (chance accuracy)
    04_method_summary.csv       language x method means over budgets and cell wins
    05_test_vs_val.csv          validation vs held-out test gap per cell (3-way languages)
    06_tokenizer_rank_gap.csv   language-level method gaps next to XLM-R tokenizer stats

Run:
    python3 analysis/validate_phase3.py && python3 analysis/phase3_analysis.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "14-new-languages"
PRIMARY_VAL = ROOT / "results" / "05-full-experiment-sweep" / "experiment_results.csv"
PRIMARY_TEST = ROOT / "results" / "07-test-set-evaluation" / "test_results.csv"
TOKENIZER_STATS = ROOT / "results" / "12-tokenizer-analysis" / "phase3_tokenizer_stats_all.csv"

METHODS = ["lora", "dora", "ia3"]
LANGS_3WAY = ["ur", "bn", "ta"]
LANGS_ALL = ["ur", "bn", "ta", "hu"]
TASKS = {
    "ur": ("XNLI", "3-way NLI", 3, 1.0 / 3.0),
    "bn": ("IndicXNLI", "3-way NLI", 3, 1.0 / 3.0),
    "ta": ("IndicXNLI", "3-way NLI", 3, 1.0 / 3.0),
    "hu": ("HuRTE", "2-way RTE", 2, 0.5),
}


def wilson(k: int, n: int, z: float = 1.959963985) -> tuple[float, float]:
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def kendall_w(block: pd.DataFrame) -> float:
    """Kendall's W (no-tie approximation) for seeds x methods rank block."""
    ranks = block.rank(axis=1).to_numpy()
    m, n = ranks.shape
    rs = ranks.sum(axis=0)
    s = ((rs - rs.mean()) ** 2).sum()
    return float(12 * s / (m**2 * (n**3 - n)))


def t_halfwidth(values: pd.Series) -> float:
    n = len(values)
    if n < 2:
        return np.nan
    return float(stats.t.ppf(0.975, n - 1) * values.std(ddof=1) / np.sqrt(n))


def main() -> None:
    val_frames = []
    test_frames = []
    for lang in LANGS_ALL:
        v = pd.read_csv(OUT / f"{lang}_validation_results.csv")
        v["dataset"] = TASKS[lang][0]
        v["task"] = TASKS[lang][1]
        v["num_labels"] = TASKS[lang][2]
        v["chance_accuracy"] = TASKS[lang][3]
        v["collapsed"] = np.isclose(v["accuracy"], TASKS[lang][3], atol=0.001)
        val_frames.append(v)
        if lang in LANGS_3WAY:
            t = pd.read_csv(OUT / f"{lang}_test_results.csv")
            t["dataset"] = TASKS[lang][0]
            t["task"] = TASKS[lang][1]
            test_frames.append(t)

    val = pd.concat(val_frames, ignore_index=True)
    test = pd.concat(test_frames, ignore_index=True)

    # ------------------------------------------------------------------
    # 01: cell summary
    # ------------------------------------------------------------------
    rows = []
    for (lang, m, b), g in val.groupby(["language", "method", "budget"]):
        tg = test[(test["language"] == lang) & (test["method"] == m) & (test["budget"] == b)]
        rows.append(
            {
                "language": lang,
                "dataset": TASKS[lang][0],
                "task": TASKS[lang][1],
                "num_labels": TASKS[lang][2],
                "method": m,
                "budget": int(b),
                "seeds": len(g),
                "val_f1_mean": float(g["macro_f1"].mean()),
                "val_f1_sd": float(g["macro_f1"].std(ddof=1)),
                "val_f1_ci95_halfwidth": t_halfwidth(g["macro_f1"]),
                "val_acc_mean": float(g["accuracy"].mean()),
                "val_collapsed": int(g["collapsed"].sum()),
                "test_f1_mean": float(tg["test_macro_f1"].mean()) if len(tg) else np.nan,
                "test_f1_sd": float(tg["test_macro_f1"].std(ddof=1)) if len(tg) else np.nan,
                "test_acc_mean": float(tg["test_accuracy"].mean()) if len(tg) else np.nan,
                "trainable_params": int(g["trainable_params"].iloc[0]),
                "mean_training_time_sec": float(g["training_time_sec"].mean()),
                "mean_peak_gpu_memory_gb": float(g["peak_gpu_memory_gb"].mean()),
            }
        )
    cell = pd.DataFrame(rows).sort_values(["language", "budget", "method"]).reset_index(drop=True)
    cell.to_csv(OUT / "01_cell_summary.csv", index=False)

    # ------------------------------------------------------------------
    # 02: rank stability across seeds + top method per cell
    # ------------------------------------------------------------------
    stab_rows = []
    for lang in LANGS_ALL:
        budgets = sorted(val[val["language"] == lang]["budget"].unique())
        for b in budgets:
            gv = val[(val["language"] == lang) & (val["budget"] == b)]
            block_v = gv.pivot_table(index="seed", columns="method", values="macro_f1")[METHODS]
            means_v = block_v.mean().sort_values(ascending=False)
            row = {
                "language": lang,
                "task": TASKS[lang][1],
                "budget": int(b),
                "val_kendall_w_across_seeds": kendall_w(block_v),
                "val_mean_range_f1": float((block_v.max(axis=1) - block_v.min(axis=1)).mean()),
                "val_top_method": str(means_v.index[0]),
                "val_top_f1_mean": float(means_v.iloc[0]),
                "test_kendall_w_across_seeds": np.nan,
                "test_mean_range_f1": np.nan,
                "test_top_method": None,
                "test_top_f1_mean": np.nan,
            }
            if lang in LANGS_3WAY:
                gt = test[(test["language"] == lang) & (test["budget"] == b)]
                block_t = gt.pivot_table(index="seed", columns="method", values="test_macro_f1")[METHODS]
                means_t = block_t.mean().sort_values(ascending=False)
                row.update(
                    {
                        "test_kendall_w_across_seeds": kendall_w(block_t),
                        "test_mean_range_f1": float((block_t.max(axis=1) - block_t.min(axis=1)).mean()),
                        "test_top_method": str(means_t.index[0]),
                        "test_top_f1_mean": float(means_t.iloc[0]),
                    }
                )
            stab_rows.append(row)
    stab = pd.DataFrame(stab_rows)
    stab.to_csv(OUT / "02_rank_stability.csv", index=False)

    # ------------------------------------------------------------------
    # 03: collapse rates with Wilson intervals
    # ------------------------------------------------------------------
    col_rows = []
    for (lang, b, m), g in val.groupby(["language", "budget", "method"]):
        k, n = int(g["collapsed"].sum()), len(g)
        lo, hi = wilson(k, n)
        col_rows.append(
            {
                "language": lang,
                "task": TASKS[lang][1],
                "budget": int(b),
                "method": m,
                "chance_accuracy": TASKS[lang][3],
                "collapsed": k,
                "runs": n,
                "rate": k / n,
                "wilson_lo": lo,
                "wilson_hi": hi,
            }
        )
    for (lang, b), g in val.groupby(["language", "budget"]):
        k, n = int(g["collapsed"].sum()), len(g)
        lo, hi = wilson(k, n)
        col_rows.append(
            {
                "language": lang,
                "task": TASKS[lang][1],
                "budget": int(b),
                "method": "all",
                "chance_accuracy": TASKS[lang][3],
                "collapsed": k,
                "runs": n,
                "rate": k / n,
                "wilson_lo": lo,
                "wilson_hi": hi,
            }
        )
    for task_name, g in val.groupby("task"):
        for b, bg in g.groupby("budget"):
            k, n = int(bg["collapsed"].sum()), len(bg)
            lo, hi = wilson(k, n)
            col_rows.append(
                {
                    "language": "all",
                    "task": task_name,
                    "budget": int(b),
                    "method": "all",
                    "chance_accuracy": np.nan,
                    "collapsed": k,
                    "runs": n,
                    "rate": k / n,
                    "wilson_lo": lo,
                    "wilson_hi": hi,
                }
            )
    for (lang, m), g in val.groupby(["language", "method"]):
        k, n = int(g["collapsed"].sum()), len(g)
        lo, hi = wilson(k, n)
        col_rows.append(
            {
                "language": lang,
                "task": TASKS[lang][1],
                "budget": -1,  # overall across budgets
                "method": m,
                "chance_accuracy": TASKS[lang][3],
                "collapsed": k,
                "runs": n,
                "rate": k / n,
                "wilson_lo": lo,
                "wilson_hi": hi,
            }
        )
    pd.DataFrame(col_rows).to_csv(OUT / "03_collapse_rates.csv", index=False)

    # ------------------------------------------------------------------
    # 04: language x method summary over budgets
    # ------------------------------------------------------------------
    ms_rows = []
    for lang in LANGS_ALL:
        budgets = sorted(val[val["language"] == lang]["budget"].unique())
        for m in METHODS:
            gv = val[(val["language"] == lang) & (val["method"] == m)]
            wins_val = 0
            wins_test = 0
            tie_val = 0
            for b in budgets:
                sub = cell[(cell["language"] == lang) & (cell["budget"] == b)]
                top_v = sub.loc[sub["val_f1_mean"].idxmax(), "method"]
                if top_v == m:
                    wins_val += 1
                if np.isclose(sub["val_f1_mean"].max(), sub.loc[sub["method"] == m, "val_f1_mean"].iloc[0]):
                    tie_val += 1
                if lang in LANGS_3WAY:
                    top_t = sub.loc[sub["test_f1_mean"].idxmax(), "method"]
                    if top_t == m:
                        wins_test += 1
            row = {
                "language": lang,
                "task": TASKS[lang][1],
                "method": m,
                "val_f1_mean_over_budgets": float(gv["macro_f1"].mean()),
                "val_acc_mean_over_budgets": float(gv["accuracy"].mean()),
                "val_collapsed_runs": int(gv["collapsed"].sum()),
                "val_runs": len(gv),
                "val_cell_wins": wins_val,
                "val_cell_ties_or_wins": tie_val,
                "test_f1_mean_over_budgets": np.nan,
                "test_cell_wins": np.nan if lang not in LANGS_3WAY else wins_test,
                "mean_training_time_sec": float(gv["training_time_sec"].mean()),
            }
            if lang in LANGS_3WAY:
                gt = test[(test["language"] == lang) & (test["method"] == m)]
                row["test_f1_mean_over_budgets"] = float(gt["test_macro_f1"].mean())
            ms_rows.append(row)
    pd.DataFrame(ms_rows).to_csv(OUT / "04_method_summary.csv", index=False)

    # ------------------------------------------------------------------
    # 05: validation vs held-out test gap (3-way only)
    # ------------------------------------------------------------------
    gap_rows = []
    for (lang, b, m), g in cell[cell["language"].isin(LANGS_3WAY)].groupby(
        ["language", "budget", "method"]
    ):
        gap_rows.append(
            {
                "language": lang,
                "budget": int(b),
                "method": m,
                "val_f1_mean": float(g["val_f1_mean"].iloc[0]),
                "test_f1_mean": float(g["test_f1_mean"].iloc[0]),
                "test_minus_val_f1": float(g["test_f1_mean"].iloc[0] - g["val_f1_mean"].iloc[0]),
                "abs_gap": float(abs(g["test_f1_mean"].iloc[0] - g["val_f1_mean"].iloc[0])),
            }
        )
    pd.DataFrame(gap_rows).to_csv(OUT / "05_test_vs_val.csv", index=False)

    # ------------------------------------------------------------------
    # 06: language-level gaps vs tokenizer stats (3-way incl. primary hi/te)
    # ------------------------------------------------------------------
    tok = pd.read_csv(TOKENIZER_STATS).set_index("language")
    prim_val = pd.read_csv(PRIMARY_VAL)
    prim_test = pd.read_csv(PRIMARY_TEST)
    lang_frames_val = []
    lang_frames_test = []
    for lang in ["hi", "te", "ur", "bn", "ta"]:
        if lang in ["hi", "te"]:
            pv = prim_val[prim_val["language"] == lang].copy()
            pt = prim_test[prim_test["language"] == lang].copy()
            pv["collapsed"] = np.isclose(pv["accuracy"], 1.0 / 3.0, atol=0.001)
            lang_frames_val.append(pv[["language", "method", "budget", "seed", "accuracy", "macro_f1", "collapsed"]])
            lang_frames_test.append(pt[["language", "method", "budget", "seed", "test_accuracy", "test_macro_f1"]])
        else:
            pv = pd.read_csv(OUT / f"{lang}_validation_results.csv")
            pt = pd.read_csv(OUT / f"{lang}_test_results.csv")
            pv["collapsed"] = np.isclose(pv["accuracy"], 1.0 / 3.0, atol=0.001)
            lang_frames_val.append(pv[["language", "method", "budget", "seed", "accuracy", "macro_f1", "collapsed"]])
            lang_frames_test.append(pt[["language", "method", "budget", "seed", "test_accuracy", "test_macro_f1"]])
    all_val = pd.concat(lang_frames_val, ignore_index=True)
    all_test = pd.concat(lang_frames_test, ignore_index=True)

    trows = []
    for lang in ["hi", "te", "ur", "bn", "ta"]:
        gv = all_val[all_val["language"] == lang]
        gt = all_test[all_test["language"] == lang]
        means_v = gv.groupby("method")["macro_f1"].mean()
        means_t = gt.groupby("method")["test_macro_f1"].mean()
        row = {
            "language": lang,
            "subwords_per_word": float(tok.loc[lang, "subwords_per_word_mean"]),
            "tokens_per_example_mean": float(tok.loc[lang, "tokens_per_example_mean"]),
            "val_ia3_minus_lora": float(means_v["ia3"] - means_v["lora"]),
            "test_ia3_minus_lora": float(means_t["ia3"] - means_t["lora"]),
            "val_dora_minus_lora": float(means_v["dora"] - means_v["lora"]),
            "test_dora_minus_lora": float(means_t["dora"] - means_t["lora"]),
            "val_collapse_rate": float(gv["collapsed"].mean()),
            "val_best_method": str(means_v.idxmax()),
            "test_best_method": str(means_t.idxmax()),
        }
        trows.append(row)
    tok_gap = pd.DataFrame(trows)
    tok_gap.to_csv(OUT / "06_tokenizer_rank_gap.csv", index=False)

    print("Phase 3 analysis written to", OUT)
    for f in [
        "01_cell_summary.csv", "02_rank_stability.csv", "03_collapse_rates.csv",
        "04_method_summary.csv", "05_test_vs_val.csv", "06_tokenizer_rank_gap.csv",
    ]:
        df = pd.read_csv(OUT / f)
        print(f"  {f}: {len(df)} rows")


if __name__ == "__main__":
    main()

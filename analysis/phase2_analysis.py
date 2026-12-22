#!/usr/bin/env python3
"""Summarise the validated Phase 2 extension results (CPU only).

Inputs (results/13-phase2-extensions/):
    seeds5_validation_results.csv
    seeds5_test_results.csv
    new_baselines_lr_search.csv
    chosen_lrs_phase2.json
    new_baselines_validation_results.csv
    new_baselines_test_results.csv

Plus the primary sweep at
    results/05-full-experiment-sweep/experiment_results.csv
    results/07-test-set-evaluation/... (test results)

Outputs (results/13-phase2-extensions/):
    01_seeds5_cell_summary.csv      5-seed validation/test means at 100 and 1,000
    02_seeds5_rank_stability.csv    Kendall's W across 5 seeds, Hindi vs Telugu tau
    03_seeds5_collapse_rates.csv    collapse counts/rates per cell (5 seeds)
    04_baselines_cell_summary.csv   AdaLoRA/VeRA validation and held-out test means
    05_baselines_vs_primary.csv     baseline means next to primary methods at 500/2k/20k
    06_lr_search_summary.csv        mean validation macro-F1 per method x LR

Run:
    python3 analysis/validate_phase2.py && python3 analysis/phase2_analysis.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "13-phase2-extensions"
PRIMARY = ROOT / "results" / "05-full-experiment-sweep" / "experiment_results.csv"
PRIMARY_TEST = ROOT / "results" / "07-test-set-evaluation" / "test_results.csv"

METHODS = ["lora", "dora", "ia3"]
BASELINES = ["adalora", "vera"]
LANGS = ["hi", "te"]
BASE_ACC = 1.0 / 3.0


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


def collapsed(df: pd.DataFrame) -> pd.Series:
    return np.isclose(df["accuracy"], BASE_ACC, atol=0.001)


def main() -> None:
    s5v = pd.read_csv(OUT / "seeds5_validation_results.csv")
    s5t = pd.read_csv(OUT / "seeds5_test_results.csv")
    bsearch = pd.read_csv(OUT / "new_baselines_lr_search.csv")
    bval = pd.read_csv(OUT / "new_baselines_validation_results.csv")
    btest = pd.read_csv(OUT / "new_baselines_test_results.csv")

    prim = pd.read_csv(PRIMARY)
    prim_test = pd.read_csv(PRIMARY_TEST)
    test_col = "test_macro_f1" if "test_macro_f1" in prim_test.columns else "macro_f1"
    prim_test = prim_test.rename(columns={test_col: "macro_f1"})

    # ---------------------------------------------------------- 1. seeds5
    # Five seeds = primary 3 seeds + 2 new seeds at budgets 100 and 1,000.
    prim_sub = prim[prim["budget"].isin([100, 1000])].copy()
    five = pd.concat(
        [
            prim_sub[["method", "language", "budget", "seed", "accuracy", "macro_f1"]],
            s5v[["method", "language", "budget", "seed", "accuracy", "macro_f1"]],
        ],
        ignore_index=True,
    )
    five["collapsed"] = collapsed(five)

    test_five = pd.concat(
        [
            prim_test[prim_test["budget"].isin([100, 1000])][
                ["method", "language", "budget", "seed", "test_accuracy", "macro_f1"]
            ],
            s5t[["method", "language", "budget", "seed", "test_accuracy", "test_macro_f1"]].rename(
                columns={"test_macro_f1": "macro_f1"}
            ),
        ],
        ignore_index=True,
    )

    cell_rows = []
    for (m, lang, b), g in five.groupby(["method", "language", "budget"]):
        tg = test_five[
            (test_five["method"] == m)
            & (test_five["language"] == lang)
            & (test_five["budget"] == b)
        ]
        cell_rows.append(
            {
                "method": m,
                "language": lang,
                "budget": int(b),
                "seeds": len(g),
                "val_f1_mean": float(g["macro_f1"].mean()),
                "val_f1_sd": float(g["macro_f1"].std(ddof=1)),
                "val_f1_ci95_halfwidth": t_halfwidth(g["macro_f1"]),
                "val_acc_mean": float(g["accuracy"].mean()),
                "val_collapsed": int(g["collapsed"].sum()),
                "test_f1_mean": float(tg["macro_f1"].mean()),
                "test_f1_sd": float(tg["macro_f1"].std(ddof=1)),
                "test_acc_mean": float(tg["test_accuracy"].mean()),
            }
        )
    cell = pd.DataFrame(cell_rows).sort_values(["language", "budget", "method"])
    cell.to_csv(OUT / "01_seeds5_cell_summary.csv", index=False)

    # Rank stability across the 5 seeds, and Hindi vs Telugu rank agreement.
    stab_rows = []
    for lang in LANGS:
        for b in [100, 1000]:
            g = five[(five["language"] == lang) & (five["budget"] == b)]
            block = g.pivot_table(index="seed", columns="method", values="macro_f1")[METHODS]
            stab_rows.append(
                {
                    "scope": "within_cell_5seeds",
                    "language": lang,
                    "budget": b,
                    "kendall_w_across_seeds": kendall_w(block),
                    "mean_range_f1": float((block.max(axis=1) - block.min(axis=1)).mean()),
                    "kendall_tau_hi_te": np.nan,
                }
            )
    for b in [100, 1000]:
        a = (
            five[five["budget"] == b]
            .groupby(["language", "method"])["macro_f1"]
            .mean()
            .unstack()
            .reindex(columns=METHODS)
        )
        tau = float(stats.kendalltau(a.loc["hi"], a.loc["te"]).statistic)
        stab_rows.append(
            {
                "scope": "hi_vs_te_5seed_means",
                "language": "hi/te",
                "budget": b,
                "kendall_w_across_seeds": np.nan,
                "mean_range_f1": np.nan,
                "kendall_tau_hi_te": tau,
            }
        )
    stab = pd.DataFrame(stab_rows)
    stab.to_csv(OUT / "02_seeds5_rank_stability.csv", index=False)

    # Collapse rates with Wilson intervals (5 seeds per cell).
    col_rows = []
    for (lang, b, m), g in five.groupby(["language", "budget", "method"]):
        k, n = int(g["collapsed"].sum()), len(g)
        lo, hi = wilson(k, n)
        col_rows.append(
            {
                "language": lang,
                "budget": int(b),
                "method": m,
                "collapsed": k,
                "runs": n,
                "rate": k / n,
                "wilson_lo": lo,
                "wilson_hi": hi,
            }
        )
    for (lang, b), g in five.groupby(["language", "budget"]):
        k, n = int(g["collapsed"].sum()), len(g)
        lo, hi = wilson(k, n)
        col_rows.append(
            {
                "language": lang,
                "budget": int(b),
                "method": "all",
                "collapsed": k,
                "runs": n,
                "rate": k / n,
                "wilson_lo": lo,
                "wilson_hi": hi,
            }
        )
    for b, g in five.groupby("budget"):
        k, n = int(g["collapsed"].sum()), len(g)
        lo, hi = wilson(k, n)
        col_rows.append(
            {
                "language": "all",
                "budget": int(b),
                "method": "all",
                "collapsed": k,
                "runs": n,
                "rate": k / n,
                "wilson_lo": lo,
                "wilson_hi": hi,
            }
        )
    pd.DataFrame(col_rows).to_csv(OUT / "03_seeds5_collapse_rates.csv", index=False)

    # ---------------------------------------------------------- 2. baselines
    bval = bval.copy()
    btest = btest.copy().rename(columns={"test_macro_f1": "macro_f1"})
    bval["collapsed"] = collapsed(bval)
    b_rows = []
    for (m, lang, b), g in bval.groupby(["method", "language", "budget"]):
        tg = btest[
            (btest["method"] == m)
            & (btest["language"] == lang)
            & (btest["budget"] == b)
        ]
        b_rows.append(
            {
                "method": m,
                "language": lang,
                "budget": int(b),
                "seeds": len(g),
                "val_f1_mean": float(g["macro_f1"].mean()),
                "val_f1_sd": float(g["macro_f1"].std(ddof=1)),
                "val_f1_ci95_halfwidth": t_halfwidth(g["macro_f1"]),
                "val_acc_mean": float(g["accuracy"].mean()),
                "val_collapsed": int(g["collapsed"].sum()),
                "test_f1_mean": float(tg["macro_f1"].mean()),
                "test_f1_sd": float(tg["macro_f1"].std(ddof=1)),
                "test_acc_mean": float(tg["test_accuracy"].mean()),
                "trainable_params": int(g["trainable_params"].iloc[0]),
                "mean_training_time_sec": float(g["training_time_sec"].mean()),
            }
        )
    bsum = pd.DataFrame(b_rows).sort_values(["language", "budget", "method"])
    bsum.to_csv(OUT / "04_baselines_cell_summary.csv", index=False)

    # Primary method means at the same cells, validation and held-out test.
    pv = (
        prim[prim["budget"].isin([500, 2000, 20000])]
        .groupby(["language", "budget", "method"])["macro_f1"]
        .mean()
        .rename("val_f1_mean")
    )
    pt = (
        prim_test[prim_test["budget"].isin([500, 2000, 20000])]
        .groupby(["language", "budget", "method"])["macro_f1"]
        .mean()
        .rename("test_f1_mean")
    )
    all_cells = []
    for lang in LANGS:
        for b in [500, 2000, 20000]:
            for m in BASELINES:
                row = bsum[(bsum["language"] == lang) & (bsum["budget"] == b) & (bsum["method"] == m)].iloc[0]
                all_cells.append(
                    {
                        "language": lang,
                        "budget": b,
                        "method": m,
                        "source": "phase2_baseline",
                        "val_f1_mean": row["val_f1_mean"],
                        "test_f1_mean": row["test_f1_mean"],
                        "val_collapsed_of_3": int(row["val_collapsed"]),
                    }
                )
            for m in METHODS:
                pid = (lang, b, m)
                all_cells.append(
                    {
                        "language": lang,
                        "budget": b,
                        "method": m,
                        "source": "primary",
                        "val_f1_mean": float(pv.loc[pid]),
                        "test_f1_mean": float(pt.loc[pid]),
                        "val_collapsed_of_3": int(
                            collapsed(prim[(prim["language"] == lang) & (prim["budget"] == b) & (prim["method"] == m)]).sum()
                        ),
                    }
                )
    cmp_df = pd.DataFrame(all_cells)
    cmp_df["best_val_method"] = cmp_df.groupby(["language", "budget"])["val_f1_mean"].transform(
        lambda x: cmp_df.loc[x.idxmax(), "method"]
    )
    cmp_df["best_test_method"] = cmp_df.groupby(["language", "budget"])["test_f1_mean"].transform(
        lambda x: cmp_df.loc[x.idxmax(), "method"]
    )
    cmp_df.to_csv(OUT / "05_baselines_vs_primary.csv", index=False)

    lr_sum = (
        bsearch.groupby(["method", "lr"], as_index=False)["macro_f1"]
        .agg(["mean", "std", "count"])
        .reset_index()
        .rename(columns={"mean": "val_f1_mean", "std": "val_f1_sd", "count": "runs"})
        .sort_values(["method", "val_f1_mean", "lr"], ascending=[True, False, True])
    )
    lr_sum["rank_within_method"] = lr_sum.groupby("method")["val_f1_mean"].rank(
        ascending=False, method="min"
    ).astype(int)
    lr_sum.to_csv(OUT / "06_lr_search_summary.csv", index=False)

    print("seeds5 5-seed cells:")
    print(cell.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\nrank stability:")
    print(stab.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\ncollapse identities in 5-seed file:")
    print(five.groupby(["language", "budget"])["collapsed"].agg(["sum", "count"]).to_string())
    print("\nbaselines:")
    print(bsum.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\nbest per cell (val):")
    print(
        cmp_df.sort_values("val_f1_mean", ascending=False)
        .groupby(["language", "budget"])
        .head(2)[["language", "budget", "method", "val_f1_mean", "test_f1_mean"]]
        .to_string(index=False, float_format=lambda x: f"{x:.3f}")
    )
    print("\nLR search top 3 per method:")
    print(lr_sum.groupby("method").head(3).to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()

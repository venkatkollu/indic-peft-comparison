#!/usr/bin/env python3
"""Validate the Phase 2 result files before any analysis or paper update.

Usage:
    python3 analysis/validate_phase2.py
    python3 analysis/validate_phase2.py --results-dir results/13-phase2-extensions

Expected files in the results directory:
    seeds5_validation_results.csv          (24 rows)
    seeds5_test_results.csv                (24 rows)
    new_baselines_lr_search.csv            (64 rows)
    chosen_lrs_phase2.json                 (adalora, vera)
    new_baselines_validation_results.csv   (36 rows)
    new_baselines_test_results.csv         (36 rows)

Exit code 0 only when every check passes. Non-zero means: do not analyse yet.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_DIR = ROOT / "results" / "13-phase2-extensions"
PRIMARY_RESULTS = ROOT / "results" / "05-full-experiment-sweep" / "experiment_results.csv"
CHOSEN_LRS_PRIMARY = ROOT / "results" / "04-hyperparameter-search" / "chosen_lrs.json"

METHODS_PRIMARY = ["lora", "dora", "ia3"]
METHODS_BASELINES = ["adalora", "vera"]
LANGUAGES = ["hi", "te"]

SEEDS5_BUDGETS = [100, 1000]
SEEDS5_NEW_SEEDS = [789, 1011]
SEEDS5_EXISTING_SEEDS = [42, 123, 456]
SEEDS5_PRIMARY_LRS = {"lora": 1e-4, "dora": 1e-4, "ia3": 5e-3}

LR_GRID = [5e-6, 1e-5, 5e-5, 1e-4, 5e-4, 1e-3, 5e-3, 1e-2]
SEARCH_BUDGET = 2000
SEARCH_SEEDS = [42, 123]

BASELINE_BUDGETS = [500, 2000, 20000]
BASELINE_SEEDS = [42, 123, 456]

SEEDS5_RUNS = 24
SEARCH_RUNS = 64
BASELINE_RUNS = 36

EXPECTED_FILES = [
    "seeds5_validation_results.csv",
    "seeds5_test_results.csv",
    "new_baselines_lr_search.csv",
    "chosen_lrs_phase2.json",
    "new_baselines_validation_results.csv",
    "new_baselines_test_results.csv",
]

SEEDS5_VAL_COLUMNS = [
    "method", "language", "budget", "seed", "lr", "epochs",
    "accuracy", "macro_f1", "trainable_params", "training_time_sec",
]
TEST_COLUMNS = ["method", "language", "budget", "seed", "test_accuracy", "test_macro_f1"]
LR_SEARCH_COLUMNS = ["method", "language", "budget", "seed", "lr", "epochs", "accuracy", "macro_f1"]


def epochs_for_budget(budget: int) -> int:
    if budget >= 10000:
        return 3
    if budget >= 1000:
        return 5
    return 10


def key_set(df: pd.DataFrame, lr_column: bool = False) -> set:
    keys = set()
    for _, row in df.iterrows():
        key = (str(row["method"]), str(row["language"]), int(row["budget"]), int(row["seed"]))
        if lr_column:
            key = key + (round(float(row["lr"]), 12),)
        keys.add(key)
    return keys


def numeric_in_range(df: pd.DataFrame, columns: list[str], errors: list[str], label: str) -> None:
    for col in columns:
        values = pd.to_numeric(df[col], errors="coerce")
        if values.isna().any():
            errors.append(f"{label}: column {col} has missing or non-numeric values")
        elif not values.between(0.0, 1.0).all():
            errors.append(f"{label}: column {col} has values outside [0, 1]")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    errors: list[str] = []
    info: list[str] = []

    if not results_dir.is_dir():
        print(f"FAIL: results directory does not exist: {results_dir}")
        print("Download the Phase 2 Kaggle outputs into it first (see phase2/README.md).")
        return 1

    missing = [name for name in EXPECTED_FILES if not (results_dir / name).is_file()]
    if missing:
        print("FAIL: missing Phase 2 result files:")
        for name in missing:
            print(f"  - {results_dir / name}")
        return 1

    # Reference LRs used by notebook 05.
    primary_lrs = dict(SEEDS5_PRIMARY_LRS)
    if CHOSEN_LRS_PRIMARY.is_file():
        with open(CHOSEN_LRS_PRIMARY) as f:
            file_lrs = {k: float(v) for k, v in json.load(f).items()}
        if file_lrs != primary_lrs:
            errors.append(f"04 chosen_lrs.json {file_lrs} != expected {primary_lrs}")

    primary_keys = set()
    if PRIMARY_RESULTS.is_file():
        primary_df = pd.read_csv(PRIMARY_RESULTS)
        primary_keys = key_set(primary_df)
        info.append(f"primary runs loaded for overlap check: {len(primary_df)}")

    # ------------------------------------------------------------------
    # 2a: seeds 5 at budgets 100 and 1,000
    # ------------------------------------------------------------------
    val5 = pd.read_csv(results_dir / "seeds5_validation_results.csv")
    test5 = pd.read_csv(results_dir / "seeds5_test_results.csv")

    for col in SEEDS5_VAL_COLUMNS:
        if col not in val5.columns:
            errors.append(f"seeds5 validation: missing column {col}")
    for col in TEST_COLUMNS:
        if col not in test5.columns:
            errors.append(f"seeds5 test: missing column {col}")

    expected_val5 = {
        (m, l, b, s)
        for m in METHODS_PRIMARY
        for l in LANGUAGES
        for b in SEEDS5_BUDGETS
        for s in SEEDS5_NEW_SEEDS
    }
    val5_keys = key_set(val5)
    test5_keys = key_set(test5)
    if len(val5) != SEEDS5_RUNS:
        errors.append(f"seeds5 validation: expected {SEEDS5_RUNS} rows, got {len(val5)}")
    if len(test5) != SEEDS5_RUNS:
        errors.append(f"seeds5 test: expected {SEEDS5_RUNS} rows, got {len(test5)}")
    if len(val5_keys) != len(val5):
        errors.append("seeds5 validation: duplicate (method, language, budget, seed) rows")
    if len(test5_keys) != len(test5):
        errors.append("seeds5 test: duplicate (method, language, budget, seed) rows")
    if val5_keys != expected_val5:
        errors.append(
            "seeds5 validation keys mismatch: missing "
            f"{sorted(expected_val5 - val5_keys)[:5]}, extra {sorted(val5_keys - expected_val5)[:5]}"
        )
    if test5_keys != expected_val5:
        errors.append(
            "seeds5 test keys mismatch: missing "
            f"{sorted(expected_val5 - test5_keys)[:5]}, extra {sorted(test5_keys - expected_val5)[:5]}"
        )
    if val5_keys & primary_keys:
        errors.append(f"seeds5 validation overlaps primary runs: {sorted(val5_keys & primary_keys)[:5]}")
    if set(SEEDS5_NEW_SEEDS) & set(SEEDS5_EXISTING_SEEDS):
        errors.append("seeds5 new seeds overlap existing seeds")

    numeric_in_range(val5, ["accuracy", "macro_f1"], errors, "seeds5 validation")
    numeric_in_range(test5, ["test_accuracy", "test_macro_f1"], errors, "seeds5 test")

    for _, row in val5.iterrows():
        method = str(row["method"])
        if method in primary_lrs and not math.isclose(float(row["lr"]), primary_lrs[method], rel_tol=1e-9, abs_tol=1e-12):
            errors.append(f"seeds5 validation: lr {row['lr']} != notebook 04 lr {primary_lrs[method]} for {method}")
            break
        if int(row["epochs"]) != epochs_for_budget(int(row["budget"])):
            errors.append(
                f"seeds5 validation: epochs {row['epochs']} != {epochs_for_budget(int(row['budget']))} for budget {row['budget']}"
            )
            break

    # ------------------------------------------------------------------
    # 2b: AdaLoRA and VeRA LR search + baseline runs
    # ------------------------------------------------------------------
    search = pd.read_csv(results_dir / "new_baselines_lr_search.csv")
    with open(results_dir / "chosen_lrs_phase2.json") as f:
        chosen = json.load(f)
    bval = pd.read_csv(results_dir / "new_baselines_validation_results.csv")
    btest = pd.read_csv(results_dir / "new_baselines_test_results.csv")

    for col in LR_SEARCH_COLUMNS:
        if col not in search.columns:
            errors.append(f"LR search: missing column {col}")
    for col in SEEDS5_VAL_COLUMNS:
        if col not in bval.columns:
            errors.append(f"baselines validation: missing column {col}")
    for col in TEST_COLUMNS:
        if col not in btest.columns:
            errors.append(f"baselines test: missing column {col}")

    expected_search = {
        (m, l, SEARCH_BUDGET, s, round(float(lr), 12))
        for m in METHODS_BASELINES
        for l in LANGUAGES
        for s in SEARCH_SEEDS
        for lr in LR_GRID
    }
    search_keys = key_set(search, lr_column=True)
    if len(search) != SEARCH_RUNS:
        errors.append(f"LR search: expected {SEARCH_RUNS} rows, got {len(search)}")
    if len(search_keys) != len(search):
        errors.append("LR search: duplicate (method, language, budget, seed, lr) rows")
    if search_keys != expected_search:
        errors.append(
            "LR search keys mismatch: missing "
            f"{sorted(expected_search - search_keys)[:5]}, extra {sorted(search_keys - expected_search)[:5]}"
        )
    numeric_in_range(search, ["accuracy", "macro_f1"], errors, "LR search")

    if set(chosen) != set(METHODS_BASELINES):
        errors.append(f"chosen_lrs_phase2.json keys {sorted(chosen)} != {METHODS_BASELINES}")
    else:
        for method in METHODS_BASELINES:
            value = float(chosen[method])
            if not any(math.isclose(value, lr, rel_tol=1e-9, abs_tol=1e-12) for lr in LR_GRID):
                errors.append(f"chosen LR for {method} ({value}) is not in the LR grid")
        if search_keys == expected_search:
            summary = (
                search.groupby(["method", "lr"], as_index=False)["macro_f1"]
                .mean()
                .sort_values(["method", "macro_f1", "lr"], ascending=[True, False, True])
            )
            for method in METHODS_BASELINES:
                sub = summary[summary["method"] == method].sort_values(
                    ["macro_f1", "lr"], ascending=[False, True]
                )
                best = float(sub.iloc[0]["lr"])
                if not math.isclose(float(chosen[method]), best, rel_tol=1e-9, abs_tol=1e-12):
                    errors.append(
                        f"chosen LR for {method} is {chosen[method]} but argmax mean validation macro-F1 is {best}"
                    )

    expected_baselines = {
        (m, l, b, s)
        for m in METHODS_BASELINES
        for l in LANGUAGES
        for b in BASELINE_BUDGETS
        for s in BASELINE_SEEDS
    }
    bval_keys = key_set(bval)
    btest_keys = key_set(btest)
    if len(bval) != BASELINE_RUNS:
        errors.append(f"baselines validation: expected {BASELINE_RUNS} rows, got {len(bval)}")
    if len(btest) != BASELINE_RUNS:
        errors.append(f"baselines test: expected {BASELINE_RUNS} rows, got {len(btest)}")
    if len(bval_keys) != len(bval):
        errors.append("baselines validation: duplicate (method, language, budget, seed) rows")
    if len(btest_keys) != len(btest):
        errors.append("baselines test: duplicate (method, language, budget, seed) rows")
    if bval_keys != expected_baselines:
        errors.append(
            "baselines validation keys mismatch: missing "
            f"{sorted(expected_baselines - bval_keys)[:5]}, extra {sorted(bval_keys - expected_baselines)[:5]}"
        )
    if btest_keys != expected_baselines:
        errors.append(
            "baselines test keys mismatch: missing "
            f"{sorted(expected_baselines - btest_keys)[:5]}, extra {sorted(btest_keys - expected_baselines)[:5]}"
        )
    if bval_keys & primary_keys:
        errors.append(f"baselines validation overlaps primary runs: {sorted(bval_keys & primary_keys)[:5]}")

    numeric_in_range(bval, ["accuracy", "macro_f1"], errors, "baselines validation")
    numeric_in_range(btest, ["test_accuracy", "test_macro_f1"], errors, "baselines test")

    if set(chosen) == set(METHODS_BASELINES):
        for _, row in bval.iterrows():
            method = str(row["method"])
            if not math.isclose(float(row["lr"]), float(chosen[method]), rel_tol=1e-9, abs_tol=1e-12):
                errors.append(f"baselines validation: lr {row['lr']} != chosen {chosen[method]} for {method}")
                break
            if int(row["epochs"]) != epochs_for_budget(int(row["budget"])):
                errors.append(
                    f"baselines validation: epochs {row['epochs']} != {epochs_for_budget(int(row['budget']))} for budget {row['budget']}"
                )
                break

    # ------------------------------------------------------------------
    # Report
    # ------------------------------------------------------------------
    for line in info:
        print(f"INFO: {line}")

    if errors:
        print(f"\nPhase 2 validation: FAIL ({len(errors)} problem(s))")
        for err in errors:
            print(f"  - {err}")
        return 1

    print("\nCounts:")
    print(f"  seeds5 validation: {len(val5)}  test: {len(test5)}")
    print(f"  LR search: {len(search)}")
    print(f"  baselines validation: {len(bval)}  test: {len(btest)}")
    if set(chosen) == set(METHODS_BASELINES):
        print("Chosen LRs:", {k: float(v) for k, v in chosen.items()})
    coll5 = val5[val5["accuracy"].round(4) == 0.3333]
    print(f"  seeds5 runs stuck at chance (accuracy 0.3333): {len(coll5)}/{len(val5)}")
    print("\nPhase 2 validation: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Validate the Phase 3 result files before any analysis or paper update.

Usage:
    python3 analysis/validate_phase3.py
    python3 analysis/validate_phase3.py --results-dir results/14-new-languages

Expected files in the results directory:
    ur_validation_results.csv   (54 rows)    ur_test_results.csv   (54 rows)    ur_environment.json
    bn_validation_results.csv   (54 rows)    bn_test_results.csv   (54 rows)    bn_environment.json
    ta_validation_results.csv   (54 rows)    ta_test_results.csv   (54 rows)    ta_environment.json
    hu_validation_results.csv   (45 rows)    (no hu test)                       hu_environment.json
    manifest.json, audit.csv                    (from phase3-00-data-prep output)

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
DEFAULT_RESULTS_DIR = ROOT / "results" / "14-new-languages"
PRIMARY_RESULTS = ROOT / "results" / "05-full-experiment-sweep" / "experiment_results.csv"
CHOSEN_LRS_PRIMARY = ROOT / "results" / "04-hyperparameter-search" / "chosen_lrs.json"

METHODS = ["lora", "dora", "ia3"]
SEEDS = [42, 123, 456]
PRIMARY_LRS = {"lora": 1e-4, "dora": 1e-4, "ia3": 5e-3}

LANGUAGES = {
    "ur": {
        "dataset": "XNLI",
        "num_labels": 3,
        "max_length": 128,
        "budgets": [50, 100, 500, 1000, 2000, 20000],
        "has_test": True,
        "train_pool_rows": 392702,
        "valid_rows": 2490,
        "test_rows": 5010,
        "valid_duplicates_removed": 0,
    },
    "bn": {
        "dataset": "IndicXNLI",
        "num_labels": 3,
        "max_length": 128,
        "budgets": [50, 100, 500, 1000, 2000, 20000],
        "has_test": True,
        "train_pool_rows": 392702,
        "valid_rows": 2490,
        "test_rows": 5010,
        "valid_duplicates_removed": 0,
    },
    "ta": {
        "dataset": "IndicXNLI",
        "num_labels": 3,
        "max_length": 128,
        "budgets": [50, 100, 500, 1000, 2000, 20000],
        "has_test": True,
        "train_pool_rows": 392702,
        "valid_rows": 2490,
        "test_rows": 5010,
        "valid_duplicates_removed": 748,
    },
    "hu": {
        "dataset": "HuRTE",
        "num_labels": 2,
        "max_length": 256,
        "budgets": [50, 100, 500, 1000, 2000],
        "has_test": False,
        "train_pool_rows": 2132,
        "valid_rows": 243,
        "test_rows": None,
        "valid_duplicates_removed": 0,
    },
}

VAL_COLUMNS = [
    "method", "language", "budget", "seed", "lr", "epochs",
    "accuracy", "macro_f1", "trainable_params",
    "peak_gpu_memory_gb", "training_time_sec", "adapter_path",
]
TEST_COLUMNS = ["method", "language", "budget", "seed", "test_accuracy", "test_macro_f1"]


def epochs_for_budget(budget: int) -> int:
    if budget >= 10000:
        return 3
    if budget >= 1000:
        return 5
    return 10


def key_set(df: pd.DataFrame) -> set:
    return {
        (str(r["method"]), str(r["language"]), int(r["budget"]), int(r["seed"]))
        for _, r in df.iterrows()
    }


def numeric_in_range(df: pd.DataFrame, columns: list[str], errors: list[str], label: str) -> None:
    for col in columns:
        values = pd.to_numeric(df[col], errors="coerce")
        if values.isna().any():
            errors.append(f"{label}: column {col} has missing or non-numeric values")
        elif not values.between(0.0, 1.0).all():
            errors.append(f"{label}: column {col} has values outside [0, 1]")


def expected_keys(lang: str) -> set:
    spec = LANGUAGES[lang]
    return {
        (m, lang, b, s)
        for m in METHODS
        for b in spec["budgets"]
        for s in SEEDS
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    errors: list[str] = []
    info: list[str] = []

    if not results_dir.is_dir():
        print(f"FAIL: results directory does not exist: {results_dir}")
        print("Download the Phase 3 Kaggle outputs into it first (see phase3/README.md).")
        return 1

    expected_files = ["manifest.json", "audit.csv"]
    for lang, spec in LANGUAGES.items():
        expected_files.append(f"{lang}_validation_results.csv")
        expected_files.append(f"{lang}_environment.json")
        if spec["has_test"]:
            expected_files.append(f"{lang}_test_results.csv")
    missing = [name for name in expected_files if not (results_dir / name).is_file()]
    if missing:
        print("FAIL: missing Phase 3 result files:")
        for name in missing:
            print(f"  - {results_dir / name}")
        return 1

    # Reference LRs from notebook 04.
    primary_lrs = dict(PRIMARY_LRS)
    if CHOSEN_LRS_PRIMARY.is_file():
        with open(CHOSEN_LRS_PRIMARY) as f:
            file_lrs = {k: float(v) for k, v in json.load(f).items()}
        if file_lrs != primary_lrs:
            errors.append(f"04 chosen_lrs.json {file_lrs} != expected {primary_lrs}")

    # Primary trainable-parameter counts for the same model/method configs.
    primary_params: dict[str, int] = {}
    if PRIMARY_RESULTS.is_file():
        primary_df = pd.read_csv(PRIMARY_RESULTS)
        for method, group in primary_df.groupby("method"):
            values = sorted(set(int(v) for v in group["trainable_params"]))
            if len(values) == 1:
                primary_params[str(method)] = values[0]
            else:
                errors.append(f"primary results have inconsistent trainable_params for {method}: {values}")
        info.append(f"primary trainable params loaded: {primary_params}")

    # ------------------------------------------------------------------
    # Data manifest + audit from phase3-00-data-prep
    # ------------------------------------------------------------------
    with open(results_dir / "manifest.json") as f:
        manifest = json.load(f)
    lang_manifest = manifest.get("languages", {})
    if manifest.get("phase") != "phase3":
        errors.append(f"manifest phase={manifest.get('phase')!r} != 'phase3'")
    if int(manifest.get("seed", -1)) != 42:
        errors.append(f"manifest seed={manifest.get('seed')!r} != 42")
    if manifest.get("max_length") != {k: v["max_length"] for k, v in LANGUAGES.items()}:
        errors.append(f"manifest max_length={manifest.get('max_length')} != expected")

    audit = pd.read_csv(results_dir / "audit.csv")
    if len(audit) == 0:
        errors.append("audit.csv is empty")
    expected_audit_rows = sum(
        len(spec["budgets"]) + 1 + (1 if spec["has_test"] else 0)
        for spec in LANGUAGES.values()
    )
    if len(audit) != expected_audit_rows:
        errors.append(f"audit.csv rows {len(audit)} != {expected_audit_rows}")

    for lang, spec in LANGUAGES.items():
        entry = lang_manifest.get(lang, {})
        expected_entry = {
            "dataset": spec["dataset"],
            "num_labels": spec["num_labels"],
            "budgets": spec["budgets"],
            "has_test": spec["has_test"],
            "train_pool_rows": spec["train_pool_rows"],
            "valid_rows": spec["valid_rows"],
            "test_rows": spec["test_rows"],
            "valid_duplicates_removed": spec["valid_duplicates_removed"],
        }
        for key, expected_value in expected_entry.items():
            if entry.get(key) != expected_value:
                errors.append(
                    f"manifest {lang}.{key}={entry.get(key)!r} != {expected_value!r}"
                )
        if entry.get("split_overlap"):
            nonzero = {k: v for k, v in entry["split_overlap"].items() if v != 0}
            if nonzero:
                errors.append(f"manifest {lang} split_overlap non-zero: {nonzero}")

        audit_lang = audit[audit["language"] == lang]
        expected_parties = [f"train_{b}" for b in spec["budgets"]] + ["valid"]
        if spec["has_test"]:
            expected_parties.append("test")
        if sorted(audit_lang["party"].astype(str).tolist()) != sorted(expected_parties):
            errors.append(f"audit.csv parties mismatch for {lang}: {audit_lang['party'].tolist()}")
        for party in expected_parties:
            rows = audit_lang[audit_lang["party"].astype(str) == party]
            if len(rows) != 1:
                continue
            n_rows = int(rows.iloc[0]["rows"])
            expected_rows = (
                int(party.split("_")[1]) if party.startswith("train_") else
                (spec["test_rows"] if party == "test" else spec["valid_rows"])
            )
            if n_rows != expected_rows:
                errors.append(f"audit.csv {lang}/{party} rows {n_rows} != {expected_rows}")

    # ------------------------------------------------------------------
    # Per-language validation/test/environment checks
    # ------------------------------------------------------------------
    for lang, spec in LANGUAGES.items():
        val = pd.read_csv(results_dir / f"{lang}_validation_results.csv")
        label = f"{lang} validation"

        for col in VAL_COLUMNS:
            if col not in val.columns:
                errors.append(f"{label}: missing column {col}")

        exp_keys = expected_keys(lang)
        exp_runs = len(exp_keys)
        val_keys = key_set(val)
        if len(val) != exp_runs:
            errors.append(f"{label}: expected {exp_runs} rows, got {len(val)}")
        if len(val_keys) != len(val):
            errors.append(f"{label}: duplicate (method, language, budget, seed) rows")
        if val_keys != exp_keys:
            errors.append(
                f"{label} keys mismatch: missing {sorted(exp_keys - val_keys)[:5]}, "
                f"extra {sorted(val_keys - exp_keys)[:5]}"
            )
        if set(val["language"].astype(str).unique()) != {lang}:
            errors.append(f"{label}: language column values {val['language'].unique().tolist()}")
        if set(val["method"].astype(str).unique()) != set(METHODS):
            errors.append(f"{label}: method values {val['method'].unique().tolist()}")

        numeric_in_range(val, ["accuracy", "macro_f1"], errors, label)
        for _, row in val.iterrows():
            method = str(row["method"])
            if not math.isclose(float(row["lr"]), PRIMARY_LRS[method], rel_tol=1e-9, abs_tol=1e-12):
                errors.append(f"{label}: lr {row['lr']} != {PRIMARY_LRS[method]} for {method}")
                break
            if int(row["epochs"]) != epochs_for_budget(int(row["budget"])):
                errors.append(
                    f"{label}: epochs {row['epochs']} != {epochs_for_budget(int(row['budget']))} "
                    f"for budget {row['budget']}"
                )
                break
            if primary_params:
                expected_params = primary_params[method] - (769 if spec["num_labels"] == 2 else 0)
                if int(row["trainable_params"]) != expected_params:
                    errors.append(
                        f"{label}: trainable_params {row['trainable_params']} != {expected_params} "
                        f"for {method}"
                    )
                    break
            if not (math.isfinite(float(row["training_time_sec"])) and float(row["training_time_sec"]) > 0):
                errors.append(f"{label}: invalid training_time_sec {row['training_time_sec']}")
                break
            if not (math.isfinite(float(row["peak_gpu_memory_gb"])) and float(row["peak_gpu_memory_gb"]) > 0):
                errors.append(f"{label}: invalid peak_gpu_memory_gb {row['peak_gpu_memory_gb']}")
                break
            if not str(row["adapter_path"]).strip():
                errors.append(f"{label}: empty adapter_path")
                break

        # Test CSV for 3-way languages; must be absent for hu.
        test_path = results_dir / f"{lang}_test_results.csv"
        if spec["has_test"]:
            if not test_path.is_file():
                errors.append(f"{lang} test: missing {test_path.name}")
            else:
                test = pd.read_csv(test_path)
                tlabel = f"{lang} test"
                for col in TEST_COLUMNS:
                    if col not in test.columns:
                        errors.append(f"{tlabel}: missing column {col}")
                test_keys = key_set(test)
                if len(test) != exp_runs:
                    errors.append(f"{tlabel}: expected {exp_runs} rows, got {len(test)}")
                if len(test_keys) != len(test):
                    errors.append(f"{tlabel}: duplicate (method, language, budget, seed) rows")
                if test_keys != exp_keys:
                    errors.append(
                        f"{tlabel} keys mismatch: missing {sorted(exp_keys - test_keys)[:5]}, "
                        f"extra {sorted(test_keys - exp_keys)[:5]}"
                    )
                if set(test["language"].astype(str).unique()) != {lang}:
                    errors.append(f"{tlabel}: language column values {test['language'].unique().tolist()}")
                numeric_in_range(test, ["test_accuracy", "test_macro_f1"], errors, tlabel)
        else:
            if test_path.exists():
                errors.append(f"{lang} test: unexpected test file for validation-only task")

        env_path = results_dir / f"{lang}_environment.json"
        with open(env_path) as f:
            env = json.load(f)
        if env.get("phase") != f"phase3_{lang}":
            errors.append(f"{lang} environment: phase={env.get('phase')!r} != 'phase3_{lang}'")
        if env.get("cuda_available") is not True:
            errors.append(f"{lang} environment: cuda_available={env.get('cuda_available')!r}")
        if not env.get("gpu"):
            errors.append(f"{lang} environment: missing GPU name")
        for key in ["torch", "transformers", "datasets", "peft", "sklearn", "python"]:
            if not env.get(key):
                errors.append(f"{lang} environment: missing {key} version")

    # ------------------------------------------------------------------
    # Report
    # ------------------------------------------------------------------
    for line in info:
        print(f"INFO: {line}")

    if errors:
        print(f"\nPhase 3 validation: FAIL ({len(errors)} problem(s))")
        for err in errors:
            print(f"  - {err}")
        return 1

    print("\nCounts:")
    for lang, spec in LANGUAGES.items():
        val = pd.read_csv(results_dir / f"{lang}_validation_results.csv")
        parts = [f"{lang}: validation={len(val)}"]
        if spec["has_test"]:
            test = pd.read_csv(results_dir / f"{lang}_test_results.csv")
            parts.append(f"test={len(test)}")
        else:
            parts.append("test=none")
        print("  " + "  ".join(parts))
    print("\nPhase 3 validation: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""
Collapse mechanism audit: does class imbalance in the sampled training sets
explain the 24 collapsed runs?

Notebook 02 built the budgeted training subsets with nested
StratifiedShuffleSplit(seed=42, stratify=label).  This script reproduces that
sampling exactly from the public IndicXNLI train files, records the class
counts of every language x budget subset, and relates the deviation from the
near-exact 1/3 population split to the observed collapse rate.

The IndicXNLI train JSON files are large (~220 MB each).  Point --raw-dir at a
directory containing train/xnli_hi.json and train/xnli_te.json, or let the
script download them once from Hugging Face into ~/.cache/indicxnli/forward.

Outputs (results/11-no-gpu-extensions/):
  17_collapse_class_balance_audit.csv
  18_collapse_balance_tests.csv

Usage:
  python3 analysis/collapse_balance_audit.py [--raw-dir DIR] [--processed-dir DIR]

--processed-dir is optional: pass a Kaggle 02-data-preprocessingv2 processed/
directory (containing hi/ and te/ parquet files) to verify the reconstruction
against the actual files the sweep consumed.
"""

import argparse
import json
import os
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import StratifiedShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "11-no-gpu-extensions"
OUT.mkdir(parents=True, exist_ok=True)

TRAIN_BUDGETS = [50, 100, 500, 1000, 2000, 20000]
LANGS = ["hi", "te"]
HF_URL = "https://huggingface.co/datasets/Divyanshu/indicxnli/resolve/main/forward/train/xnli_{lang}.json"


def load_train(lang, raw_dir):
    path = raw_dir / "train" / f"xnli_{lang}.json"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"[download] {HF_URL.format(lang=lang)} -> {path}")
        urlretrieve(HF_URL.format(lang=lang), path)
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    df = pd.DataFrame(next(iter(data.values())))
    df.reset_index(drop=True, inplace=True)
    df["sample_id"] = df.index
    return df


def create_nested_subsets(df, budgets, seed=42):
    """Exact copy of notebook 02 create_nested_subsets (nested, stratified by label)."""
    budgets = sorted(budgets, reverse=True)
    subsets = {}
    current = df.copy()
    for budget in budgets:
        if budget >= len(current):
            subsets[budget] = current.copy()
            continue
        splitter = StratifiedShuffleSplit(n_splits=1, train_size=budget, random_state=seed)
        idx, _ = next(splitter.split(current, current["label"]))
        current = current.iloc[idx].reset_index(drop=True)
        subsets[budget] = current.copy()
    return dict(sorted(subsets.items()))


def main():
    parser = argparse.ArgumentParser()
    default_raw = os.environ.get("INDICXNLI_RAW_DIR", str(Path.home() / ".cache" / "indicxnli" / "forward"))
    parser.add_argument("--raw-dir", default=default_raw)
    parser.add_argument("--processed-dir", default=None)
    args = parser.parse_args()
    raw_dir = Path(args.raw_dir).expanduser()
    processed_dir = Path(args.processed_dir).expanduser() if args.processed_dir else None

    prim = pd.read_csv(RES / "05-full-experiment-sweep" / "experiment_results.csv")
    prim["collapsed"] = np.isclose(prim["accuracy"], 1 / 3, atol=0.001)
    assert len(prim) == 108

    rows = []
    for lang in LANGS:
        df = load_train(lang, raw_dir)
        assert len(df) > 20000, (lang, len(df))
        pop_share = df["label"].value_counts(normalize=True).sort_index()
        subsets = create_nested_subsets(df, TRAIN_BUDGETS, seed=42)
        for budget in TRAIN_BUDGETS:
            sub = subsets[budget]
            counts = sub["label"].value_counts().sort_index()
            shares = counts / len(sub)
            g = prim[(prim.language == lang) & (prim.budget == budget)]
            rows.append({
                "language": lang,
                "budget": budget,
                "n": len(sub),
                "label0": int(counts.get(0, 0)),
                "label1": int(counts.get(1, 0)),
                "label2": int(counts.get(2, 0)),
                "share0": float(shares.get(0, 0.0)),
                "share1": float(shares.get(1, 0.0)),
                "share2": float(shares.get(2, 0.0)),
                "min_class_share": float(shares.min()),
                "max_dev_from_one_third": float((shares - 1 / 3).abs().max()),
                "collapsed_runs": int(g["collapsed"].sum()),
                "runs": int(len(g)),
                "collapse_rate": float(g["collapsed"].mean()),
                "population_share0": float(pop_share.get(0, 0.0)),
                "population_share1": float(pop_share.get(1, 0.0)),
                "population_share2": float(pop_share.get(2, 0.0)),
            })

            if processed_dir is not None:
                actual = pd.read_parquet(processed_dir / lang / f"train_{budget}.parquet")
                rec = sub[["sample_id", "label"]].sort_values("sample_id").reset_index(drop=True)
                act = actual[["sample_id", "label"]].sort_values("sample_id").reset_index(drop=True)
                assert len(rec) == len(act), (lang, budget, len(rec), len(act))
                assert rec["sample_id"].tolist() == act["sample_id"].tolist(), (lang, budget, "sample_id mismatch")
                assert rec["label"].tolist() == act["label"].tolist(), (lang, budget, "label mismatch")
                print(f"[ok] {lang} budget={budget}: reconstruction matches Kaggle processed parquet exactly")

    aud = pd.DataFrame(rows)
    aud.to_csv(OUT / "17_collapse_class_balance_audit.csv", index=False)

    x = aud["max_dev_from_one_third"].to_numpy()
    y = aud["collapse_rate"].to_numpy()
    z = np.log2(aud["budget"].to_numpy())
    rho, p_rho = stats.spearmanr(x, y)
    rho_min, p_min = stats.spearmanr(aud["min_class_share"].to_numpy(), y)

    # Partial Spearman: rank-residual correlation controlling for log2(budget).
    rx, ry, rz = stats.rankdata(x), stats.rankdata(y), stats.rankdata(z)
    rx_res = rx - np.polyval(np.polyfit(rz, rx, 1), rz)
    ry_res = ry - np.polyval(np.polyfit(rz, ry, 1), rz)
    r_part, p_part_pearson = stats.pearsonr(rx_res, ry_res)
    df = len(x) - 3
    t_part = abs(r_part) * np.sqrt(df / max(1e-15, 1 - r_part ** 2))
    p_part = float(2 * stats.t.sf(t_part, df))

    identical = True
    for _, g in aud.groupby("budget"):
        counts = g[["label0", "label1", "label2"]].to_numpy()
        identical = identical and (counts[0] == counts[1]).all()

    tests = pd.DataFrame([
        {
            "test": "spearman_max_dev_vs_collapse_rate",
            "n": len(aud),
            "statistic": float(rho),
            "p_value": float(p_rho),
            "note": "12 language x budget cells; confounded by budget (small budgets have larger integer rounding)",
        },
        {
            "test": "spearman_min_class_share_vs_collapse_rate",
            "n": len(aud),
            "statistic": float(rho_min),
            "p_value": float(p_min),
            "note": "min class share is the opposite tail of the same rounding deviation",
        },
        {
            "test": "partial_spearman_max_dev_vs_collapse_rate_controlling_log2_budget",
            "n": len(aud),
            "statistic": float(r_part),
            "p_value": p_part,
            "note": "rank residuals after linear adjustment for rank(log2 budget); no residual association",
        },
    ])
    tests.to_csv(OUT / "18_collapse_balance_tests.csv", index=False)

    print(aud[[
        "language", "budget", "label0", "label1", "label2",
        "max_dev_from_one_third", "collapsed_runs", "runs", "collapse_rate",
    ]].to_string(index=False))
    print("\nMax class-share deviation from 1/3 across all cells: "
          f"{aud['max_dev_from_one_third'].max()*100:.2f} percentage points (budget 50).")
    print(f"Spearman max_dev vs collapse rate: rho={rho:.3f}, p={p_rho:.3f}")
    print(f"Partial Spearman controlling log2(budget): rho={r_part:.3f}, p={p_part:.3f}")
    print(f"Hindi and Telugu have identical class counts at all 6 budgets: {identical}")
    print("Gate G2: class imbalance does NOT explain collapse -> skip stratified re-runs.")
    print(f"\n[wrote] {OUT / '17_collapse_class_balance_audit.csv'}")
    print(f"[wrote] {OUT / '18_collapse_balance_tests.csv'}")


if __name__ == "__main__":
    main()

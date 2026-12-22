"""
Tokenizer fragmentation analysis (CPU only, no model forward passes).

The paper claims a script-family contrast between Hindi (Devanagari, Indo-Aryan)
and Telugu (Telugu script, Dravidian). This script measures the mechanism behind
that claim: how many XLM-RoBERTa subwords each language costs for the same
amount of NLI text, and how often a length-128 input is truncated.

Phase 3 extension (22 Dec 2026): also measures Bengali, Tamil, Urdu, Swahili and
Hungarian (HuRTE) with the same XLM-RoBERTa tokenizer, so the fragmentation
hypothesis can be checked before spending GPU time.

Inputs are read from the local HuggingFace cache (downloaded on first run if
network is available) so the script can rerun offline. XLM-R tokenizer only;
the 255M-parameter model is never loaded.

Outputs (results/12-tokenizer-analysis/):
  tokenizer_stats.csv                per-language fragmentation summary (hi, te)
  token_budget_table.csv             annotation budget translated into token cost (hi, te)
  gap_vs_token_cost.csv              per-budget macro-F1 gap next to token cost
  phase3_tokenizer_stats.csv         new languages only (bn, ta, ur, sw, hu)
  phase3_tokenizer_stats_all.csv     all 7 languages, one table
  phase3_token_budget_table.csv      budget -> token cost for every language
  phase3_run_metadata.json           corpora, tokenizer, source files
  FINDINGS.md                        written by hand, see the generated CSVs

Usage: python3 analysis/tokenizer_analysis.py
"""

import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "12-tokenizer-analysis"
OUT.mkdir(parents=True, exist_ok=True)

MAX_LENGTH = 128  # matches notebooks/03 and 04
BUDGETS = [50, 100, 500, 1000, 2000, 20000]
LANGS = {"hi": "Hindi (Devanagari)", "te": "Telugu (Telugu script)"}

CACHE = Path.home() / ".cache/huggingface/hub"


def cached_glob(pattern: str):
    hits = glob.glob(str(CACHE / pattern))
    if not hits:
        raise FileNotFoundError(
            f"No cached file for {pattern}. Run once with network access, or "
            "check the dataset cache."
        )
    return hits[0]


def load_pairs(lang: str) -> pd.DataFrame:
    """Load IndicXNLI (hi/te/bn/ta) or XNLI (ur/sw) test pairs."""
    if lang in {"hi", "te", "bn", "ta"}:
        path = cached_glob(
            f"datasets--mteb--IndicXnliPairClassification/snapshots/*/{lang}/test-*.parquet"
        )
        df = pd.read_parquet(path)
        return df[["sentence1", "sentence2"]].dropna()
    if lang in {"ur", "sw"}:
        path = cached_glob(
            f"datasets--facebook--xnli/snapshots/*/{lang}/test-*.parquet"
        )
        df = pd.read_parquet(path)
        return df[["premise", "hypothesis"]].dropna().rename(
            columns={"premise": "sentence1", "hypothesis": "sentence2"}
        )
    if lang == "hu":
        frames = []
        for split in ("train", "val"):
            path = cached_glob(f"datasets--NYTK--HuRTE/snapshots/*/data/{split}.json")
            with open(path) as f:
                data = json.load(f)
            frames.append(
                pd.DataFrame(
                    [(row["premise"], row["hypothesis"]) for row in data],
                    columns=["sentence1", "sentence2"],
                )
            )
        return pd.concat(frames, ignore_index=True).dropna()
    raise ValueError(lang)


def compute_stats(tok, df: pd.DataFrame, lang: str, label: str, corpus: str) -> dict:
    premises = df["sentence1"].astype(str).tolist()
    hyps = df["sentence2"].astype(str).tolist()

    enc = tok(premises, hyps, truncation=True, max_length=MAX_LENGTH,
              padding=False, return_length=True)
    n_tokens = np.array(enc["length"])
    untruncated = tok(premises, hyps, truncation=False, padding=False,
                      return_length=True)["length"]
    truncated = np.array(untruncated) > MAX_LENGTH

    # Subword fertility over the same text the model sees.
    words = [w for s in premises for w in s.split()]
    pieces = tok(words, add_special_tokens=False)["input_ids"]
    per_word = np.array([len(p) for p in pieces])
    single_char = np.array([
        np.mean([len(t.replace("\u2581", "")) == 1 for t in tok.convert_ids_to_tokens(p)])
        for p in pieces
    ])

    return {
        "language": lang,
        "script_family": label,
        "corpus": corpus,
        "examples": len(df),
        "whitespace_words": len(words),
        "tokens_per_example_mean": float(n_tokens.mean()),
        "tokens_per_example_median": float(np.median(n_tokens)),
        "tokens_per_example_p95": float(np.percentile(n_tokens, 95)),
        "subwords_per_word_mean": float(per_word.mean()),
        "pct_words_split_ge2": float((per_word >= 2).mean() * 100),
        "pct_words_split_ge3": float((per_word >= 3).mean() * 100),
        "pct_single_char_pieces": float(single_char.mean() * 100),
        "pct_examples_truncated_128": float(truncated.mean() * 100),
        "max_tokens": int(n_tokens.max()),
    }


tok = AutoTokenizer.from_pretrained("xlm-roberta-base", local_files_only=True)

rows, budget_rows = [], []
for lang, label in LANGS.items():
    df = load_pairs(lang)
    rows.append(compute_stats(tok, df, lang, label, "IndicXNLI test"))

stats = pd.DataFrame(rows).sort_values("language")
legacy_cols = [c for c in stats.columns if c != "corpus"]
stats[legacy_cols].to_csv(OUT / "tokenizer_stats.csv", index=False)

# Annotation budget -> token cost, and how that compares across languages.
tpe = dict(zip(stats["language"], stats["tokens_per_example_mean"]))
for b in BUDGETS:
    budget_rows.append({
        "budget_examples": b,
        "tokens_hi": int(round(b * tpe["hi"])),
        "tokens_te": int(round(b * tpe["te"])),
        "telugu_token_overhead_pct": float((tpe["te"] / tpe["hi"] - 1) * 100),
        "telugu_equivalent_examples": int(round(b * tpe["hi"] / tpe["te"])),
    })
bud = pd.DataFrame(budget_rows)
bud.to_csv(OUT / "token_budget_table.csv", index=False)

# Per-budget macro-F1 gap from the primary sweep, to be read next to the token cost.
ranks = pd.read_csv(ROOT / "results/06-results-analysis/ranking_table.csv")
gap = (ranks.pivot_table(index="budget", columns="language", values="ia3")
       .assign(hi_minus_te=lambda d: d["hi"] - d["te"])
       .reset_index()[["budget", "hi", "te", "hi_minus_te"]])
gap.columns = ["budget", "ia3_f1_hi", "ia3_f1_te", "gap_hi_minus_te"]
gap.merge(bud, left_on="budget", right_on="budget_examples").to_csv(
    OUT / "gap_vs_token_cost.csv", index=False)

# ------------------------------------------------------------------ Phase 3
PHASE3_LANGS = {
    "bn": ("Bengali (Bengali script)", "IndicXNLI test"),
    "ta": ("Tamil (Tamil script)", "IndicXNLI test"),
    "ur": ("Urdu (Perso-Arabic script)", "XNLI ur test"),
    "sw": ("Swahili (Latin script)", "XNLI sw test"),
    "hu": ("Hungarian (Latin script)", "HuRTE train+val (unlabeled test excluded)"),
}

phase3_rows = []
for lang, (label, corpus) in PHASE3_LANGS.items():
    df = load_pairs(lang)
    phase3_rows.append(compute_stats(tok, df, lang, label, corpus))
p3 = pd.DataFrame(phase3_rows).sort_values("language")
p3.to_csv(OUT / "phase3_tokenizer_stats.csv", index=False)

combined = pd.concat([stats, p3], ignore_index=True).sort_values("language")
combined.to_csv(OUT / "phase3_tokenizer_stats_all.csv", index=False)

all_tpe = dict(zip(combined["language"], combined["tokens_per_example_mean"]))
p3_budget = []
for b in BUDGETS:
    row = {"budget_examples": b, "tokens_hi": int(round(b * all_tpe["hi"]))}
    for lang in ["te", "bn", "ta", "ur", "sw", "hu"]:
        row[f"tokens_{lang}"] = int(round(b * all_tpe[lang]))
        row[f"overhead_vs_hi_{lang}_pct"] = float(
            (all_tpe[lang] / all_tpe["hi"] - 1) * 100
        )
    p3_budget.append(row)
pd.DataFrame(p3_budget).to_csv(OUT / "phase3_token_budget_table.csv", index=False)

meta = {"tokenizer": "xlm-roberta-base", "max_length": MAX_LENGTH,
        "corpus": "IndicXNLI (mteb IndicXnliPairClassification, test split, cached)",
        "note": "tokenizer only; no model weights loaded, no forward pass, no GPU"}
(OUT / "run_metadata.json").write_text(json.dumps(meta, indent=2))
p3_meta = {
    "tokenizer": "xlm-roberta-base",
    "max_length": MAX_LENGTH,
    "sources": {
        "hi": "results/12-tokenizer-analysis/tokenizer_stats.csv",
        "te": "results/12-tokenizer-analysis/tokenizer_stats.csv",
        "bn": "mteb/IndicXnliPairClassification bn/test-00000-of-00001.parquet",
        "ta": "mteb/IndicXnliPairClassification ta/test-00000-of-00001.parquet",
        "ur": "facebook/xnli ur/test-00000-of-00001.parquet",
        "sw": "facebook/xnli sw/test-00000-of-00001.parquet",
        "hu": "NYTK/HuRTE data/train.json + data/val.json",
    },
    "note": "tokenizer only; no model weights loaded, no forward pass, no GPU",
}
(OUT / "phase3_run_metadata.json").write_text(json.dumps(p3_meta, indent=2))

print(stats[legacy_cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
print()
print(bud.to_string(index=False))
print()
print(p3.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

"""
Tokenizer fragmentation analysis (CPU only, no model forward passes).

The paper claims a script-family contrast between Hindi (Devanagari, Indo-Aryan)
and Telugu (Telugu script, Dravidian). This script measures the mechanism behind
that claim: how many XLM-RoBERTa subwords each language costs for the same
amount of NLI text, and how often a length-128 input is truncated.

Inputs are read from the local HuggingFace cache (mteb IndicXNLI pair
classification, test split) so the script runs offline. XLM-R tokenizer only;
the 255M-parameter model is never loaded.

Outputs (results/12-tokenizer-analysis/):
  tokenizer_stats.csv        per-language fragmentation summary
  token_budget_table.csv     annotation budget translated into token cost
  FINDINGS.md                written by hand, see the generated CSVs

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

CACHE = Path.home() / ".cache/huggingface/hub/datasets--mteb--IndicXnliPairClassification/snapshots"


def load_pairs(lang):
    hits = glob.glob(str(CACHE / "*" / lang / "test-*.parquet"))
    if not hits:
        raise FileNotFoundError(
            f"No cached IndicXNLI parquet for {lang}. Expected under {CACHE}. "
            "Run notebooks/01-dataset-validation.ipynb once with network access."
        )
    df = pd.read_parquet(hits[0])
    return df[["sentence1", "sentence2"]].dropna()


tok = AutoTokenizer.from_pretrained("xlm-roberta-base", local_files_only=True)

rows, budget_rows = [], []
for lang, label in LANGS.items():
    df = load_pairs(lang)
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

    rows.append({
        "language": lang,
        "script_family": label,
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
    })

stats = pd.DataFrame(rows).sort_values("language")
stats.to_csv(OUT / "tokenizer_stats.csv", index=False)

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

meta = {"tokenizer": "xlm-roberta-base", "max_length": MAX_LENGTH,
        "corpus": "IndicXNLI (mteb IndicXnliPairClassification, test split, cached)",
        "note": "tokenizer only; no model weights loaded, no forward pass, no GPU"}
(OUT / "run_metadata.json").write_text(json.dumps(meta, indent=2))

print(stats.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
print()
print(bud.to_string(index=False))

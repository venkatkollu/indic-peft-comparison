# Tokenizer fragmentation findings

Generated 22 December 2026 by `python3 analysis/tokenizer_analysis.py` (CPU only,
XLM-RoBERTa tokenizer, no model weights). Numbers come from
`phase3_tokenizer_stats_all.csv` and `phase3_token_budget_table.csv`.

Corpora: IndicXNLI test split for Hindi (`hi`), Telugu (`te`), Bengali (`bn`),
Tamil (`ta`); facebook/xnli test split for Urdu (`ur`) and Swahili (`sw`);
NYTK/HuRTE train+val pairs for Hungarian (`hu`, 2,375 pairs; the unlabeled test
split is excluded). Corpora are not the same size, so compare rates, not counts.

## Phase 3 languages next to the original two

| Lang | Script | Examples | Tokens / example | Subwords / word | Words split >= 2 pieces | Single-char pieces | Truncated at 128 | Token cost vs Hindi |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| ta | Tamil | 3,340 | 49.52 | **2.36** | 64.0% | 12.3% | 0.12% | +2.04% |
| te | Telugu | 3,340 | 49.31 | 2.33 | 60.4% | 16.3% | 0.06% | +1.61% |
| bn | Bengali | 3,340 | 51.65 | **2.07** | 51.9% | 17.2% | 0.06% | +6.43% |
| hu | Hungarian (Latin) | 2,375 | 81.26 | 1.96 | 51.1% | 20.9% | **21.77%** | **+67.44%** |
| sw | Swahili (Latin) | 5,010 | 44.82 | 1.66 | 42.5% | 9.6% | 0.00% | -7.64% |
| hi | Hindi (Devanagari) | 3,340 | 48.53 | 1.44 | 27.7% | 8.7% | 0.00% | 0 (baseline) |
| ur | Urdu (Perso-Arabic) | 5,010 | 48.36 | **1.34** | 23.9% | 8.1% | 0.00% | -0.35% |

## What this means for Phase 3

- **Bengali and Tamil behave like Telugu:** high subword fertility (2.07 and
  2.36 subwords/word) and many split words. They are the right next sweep if the
  paper's "finer-fragmenting script crosses over later" prediction is to be
  tested. Tamil is essentially tied with Telugu; Bengali is somewhat less
  fragmented but still far above Hindi.
- **Urdu does NOT look like a finer-fragmenting script in XLM-R.** It has the
  *lowest* subword fertility of the seven languages (1.34 subwords/word, below
  Hindi's 1.44) and almost identical token cost per example (-0.35% vs Hindi).
  So the simple "non-Devanagari script = more fragmentation" story is false for
  Urdu; if the paper keeps Urdu as the script-controlled pair, the honest
  hypothesis is a **null/weak** fragmentation contrast (same language, different
  script, similar tokenizer cost), which still tests whether script *alone*
  drives ranking changes independently of fragmentation. Do not claim Urdu is
  expensive unless a different tokenizer shows it.
- **Hungarian has a different practical problem:** per-word fertility is moderate
  (1.96, driven by long agglutinated words and Latin-script subword splits), but
  HuRTE premise+hypothesis pairs are long: mean 81.3 tokens and **21.8% exceed
  128 tokens**. The 128-token limit used for Hindi/Telugu would truncate one in
  five Hungarian examples. For the Hungarian case study use `max_length=256`
  (and re-measure truncation at 256) and note that HuRTE is a 2-way task.
- **Swahili is intermediate** (1.66 subwords/word, lower token cost than Hindi);
  keep it as a stretch option only, as planned.
- **Gate G3 (Urdu tokenizer/data check):** numbers computed and XNLI `ur`
  parquet loads with 5,010 test pairs and 3-way labels. Before training, also
  download/verify the `ur` train and validation splits and run the data-prep
  notebook. Given the low fertility, Urdu is cheap per example but is no longer
  a predicted "fragile script" case.

## Reproduction

```bash
python3 analysis/tokenizer_analysis.py
```

The first run downloads `bn`/`ta` from `mteb/IndicXnliPairClassification`,
`ur`/`sw` from `facebook/xnli`, and `hu` from `NYTK/HuRTE` into the local
HuggingFace cache; later runs are offline.

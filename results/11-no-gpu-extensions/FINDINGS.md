# No-GPU extensions: findings index

Status: 21 December 2026. Everything here is generated from the released
`results/` files by the scripts named in `analysis/`. No model training and no
GPU are used.

## Headline numbers (first version of the study)

- 252 evaluated runs: 108 validation, 108 held-out test, 36 hybrid.
- **LoRA vs DoRA:** paired seed differences +0.008 (Hindi) and -0.011 (Telugu)
  macro-F1; no material difference. DoRA costs 38.3% more grid GPU minutes
  (53.55 vs 38.73) and 2.1% more trainable parameters (906,243 vs 887,811).
- **IA3 vs best baseline:** 8/12 language x budget cells (sign test
  p = 0.388); 7/8 cells at budgets >= 500 (p = 0.070, mean delta +0.055).
- **Critical budget:** interpolated IA3 crossover 176 examples (Hindi) and
  97 examples (Telugu); IA3 loses Telugu at 20k.
- **Collapse:** 24/108 runs (22.2%, Wilson 95% CI 15.4-30.9%): 66.7% at 100,
  38.9% at 1k, 0% at 500/2k/20k; method-independent (8/7/9).
- **Cost:** IA3 best F1 per trainable parameter (rank 1 in 6/6 cells); LoRA
  lowest wall-clock; DoRA last on both axes.
- **Tokenizer:** Telugu 2.33 subwords per word vs 1.44 for Hindi; Telugu uses
  1.6% more tokens per example.
- **Robustness:** top method unchanged in 10/12 cells after dropping collapsed
  runs; validation and test top method agree in 9/12 cells.

## Phase 1 additions (performed 21 December 2026)

### Mixed-effects model (`analysis/mixed_effects.py`, files 15-16)

Model: `macro-F1 ~ method * language * log2(budget) + (1 | seed)`, with
log2(budget) centred at 1,000 examples and LoRA / Hindi as reference levels.
Fitted by maximum likelihood (POWELL) for validation, held-out test, and
validation excluding collapsed runs.

- **Three-way interaction block (2 coefficients), likelihood-ratio test:**
  - validation: chi-square = 0.064, df = 2, p = 0.969
  - held-out test: chi-square = 0.081, df = 2, p = 0.960
  - validation excluding collapsed runs: chi-square = 0.096, df = 2, p = 0.953
- Sensitivity check (OLS with seed fixed effects, standard errors clustered by
  language x budget cell): validation F = 0.368, p = 0.700; test F = 0.546,
  p = 0.594.
- The estimated seed random-intercept variance is effectively zero
  (ICC < 1e-6) with only three seeds. The model therefore reduces to pooled
  OLS, and the p-values must be read with that caveat.
- Main effects at the 1k reference (validation):
  - DoRA vs LoRA: -0.008 (SE 0.028), p = 0.767
  - IA3 vs LoRA: +0.036 (SE 0.028), p = 0.196
  - Telugu vs Hindi: -0.063 (SE 0.028), p = 0.024
  - log2(budget/1000): +0.053 (SE 0.007), p < 0.001
- **Reading:** this design does not support a method x budget x language
  interaction. The reliable effects are the budget slope and the language
  offset; method differences are not significant. The apparent language-specific
  ranking inversion at 20k is not statistically established by this model. This
  is consistent with the paper's "reliability, not ranking" thesis, but the
  Phase 4 rewrite must not present the inversion as a significant interaction.

### Collapse mechanism audit (`analysis/collapse_balance_audit.py`, files 17-18)

Notebook 02 built the budgeted training subsets with nested
`StratifiedShuffleSplit(seed=42, stratify=label)`. This audit reproduces those
subsets from the public IndicXNLI train split and checks them against the
Kaggle processed parquet files (sample IDs and labels matched exactly for all
12 language x budget cells).

- Population train split is balanced: 130,899 / 130,900 / 130,903 per class.
- Stratified subsets stay balanced. The largest deviation from 1/3 is 1.33
  percentage points at budget 50 (16/17/17); at budget 100 it is 0.67 points
  (33/33/34); at 500 and above it is at or below 0.13 points.
- Hindi and Telugu have identical class counts at all six budgets, yet their
  collapse rates differ at 50 (2/9 vs 3/9) and 1k (3/9 vs 4/9).
- Across the 12 cells, Spearman rho between maximum class-share deviation and
  collapse rate is 0.598 (p = 0.040), but that association is confounded by
  budget: small budgets have larger integer-rounding deviations. Partial
  Spearman controlling for log2(budget) is -0.100 (p = 0.770).
- **Gate G2 outcome:** class imbalance does **not** explain collapse. Skip the
  stratified re-runs planned for Phase 2 and report this negative result.

## File index

| File | Contents |
|---|---|
| `01_aulc_by_method_language.csv` | AULC overall and by budget band per method and language |
| `02_critical_budget.csv` | first sustained IA3 lead and interpolated crossover budget |
| `03_cell_level_deltas.csv` | IA3 minus best baseline per language x budget cell |
| `04_consistency_tests.csv` | exact sign tests and seed-paired descriptive intervals |
| `05_rank_stability.csv` | Kendall's W across seeds and Hindi/Telugu rank agreement |
| `06_validation_vs_test_agreement.csv` | rank and top-method agreement between splits |
| `07_compute_efficiency.csv` | F1 per million parameters and per GPU minute |
| `08_collapse_rates_wilson.csv` | collapse rates with Wilson 95% intervals |
| `09_hybrid_vs_best_single_test.csv` | hybrid test delta vs best single method |
| `10_hybrid_trend.json` | hybrid win rate and OLS trend on log budget |
| `11_efficiency_ranks.csv` | per-budget efficiency ranks |
| `12_efficiency_wins.csv` | efficiency rank-1 counts |
| `13_grid_cost_pareto.csv` | whole-grid parameters, GPU minutes, memory |
| `14_ranking_robustness_excluding_collapsed.csv` | top method with collapsed runs removed |
| `15_mixed_effects_coefficients.csv` | fixed-effect coefficients for validation, test, valid-only |
| `16_mixed_effects_tests.csv` | three-way LRT, OLS sensitivity, model diagnostics |
| `17_collapse_class_balance_audit.csv` | class counts and collapse rates per cell |
| `18_collapse_balance_tests.csv` | Spearman and partial Spearman tests |

Regenerate all files with `python3 analysis/no_gpu_extension.py`,
`python3 analysis/mixed_effects.py`, and
`python3 analysis/collapse_balance_audit.py`. The audit needs the IndicXNLI
train JSON files (about 430 MB); see its docstring.

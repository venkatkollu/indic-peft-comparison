# Phase 3 findings: new languages and HuRTE case study

Status: 23 December 2026. Source: Kaggle runs `venkatkolluu/phase3-00-data-prep`
(CPU) and `phase3-01-urdu-sweep`, `phase3-02-bengali-sweep`,
`phase3-03-tamil-sweep`, `phase3-04-hungarian-hurte` (one Tesla T4 each).
Outputs are in this folder and passed `python3 analysis/validate_phase3.py`
(PASS). Summarised by `python3 analysis/phase3_analysis.py` (files `01`-`06`,
CPU only). Collapse means validation accuracy within 0.001 of chance (0.3333
for 3-way, 0.5000 for 2-way), the same rule as Phase 2.

Scope: `ur`, `bn`, `ta` each have 54 validation + 54 held-out test runs
(3 methods x 6 budgets x 3 seeds). `hu` has 45 validation runs only
(3 methods x 5 budgets x 3 seeds, no labeled test split). Protocol matches
Phase 2, except HuRTE uses `max_length=256` and 2 labels. Data prep removed
duplicate validation rows (Tamil 3,238 -> 2,490; other languages unchanged).

## 1. Three new 3-way languages (Urdu, Bengali, Tamil)

Validation macro-F1 / held-out test macro-F1, mean of 3 seeds:

| Lang | Budget | LoRA val / test | DoRA val / test | IA3 val / test |
|---|---:|---|---|---|
| ur | 50 | 0.190 / 0.192 | 0.191 / 0.193 | 0.182 / 0.185 |
| ur | 100 | 0.184 / 0.185 | 0.182 / 0.181 | 0.182 / 0.183 |
| ur | 500 | 0.227 / 0.226 | 0.265 / 0.267 | **0.381 / 0.390** |
| ur | 1000 | 0.240 / 0.244 | 0.222 / 0.227 | **0.252 / 0.255** |
| ur | 2000 | 0.213 / 0.210 | 0.223 / 0.221 | **0.327 / 0.337** |
| ur | 20000 | 0.504 / 0.512 | **0.518 / 0.522** | 0.394 / 0.402 |
| bn | 50 | 0.212 / 0.214 | 0.210 / 0.212 | 0.195 / 0.196 |
| bn | 100 | 0.193 / 0.193 | 0.189 / 0.188 | 0.180 / 0.180 |
| bn | 500 | **0.315 / 0.313** | 0.304 / 0.308 | 0.310 / **0.316** |
| bn | 1000 | 0.208 / 0.202 | 0.205 / 0.205 | **0.243 / 0.243** |
| bn | 2000 | 0.295 / 0.302 | 0.283 / 0.286 | **0.436 / 0.444** |
| bn | 20000 | 0.638 / 0.635 | 0.636 / **0.641** | 0.619 / 0.620 |
| ta | 50 | 0.217 / 0.211 | 0.230 / 0.224 | 0.181 / 0.180 |
| ta | 100 | 0.202 / 0.202 | 0.202 / 0.200 | 0.198 / 0.197 |
| ta | 500 | 0.229 / 0.233 | 0.266 / 0.263 | **0.299 / 0.297** |
| ta | 1000 | 0.204 / 0.203 | 0.202 / 0.204 | **0.215 / 0.214** |
| ta | 2000 | 0.269 / 0.265 | 0.288 / 0.286 | **0.425 / 0.427** |
| ta | 20000 | 0.630 / 0.631 | 0.628 / **0.631** | 0.614 / 0.615 |

- **IA3 leads the mid-budget band (500-2,000) in all three languages.** It
  wins 8/9 validation cells and 9/9 held-out test cells in this band. Mean
  mid-band test macro-F1: Urdu 0.327 (IA3) vs 0.238 (DoRA) and 0.227 (LoRA);
  Bengali 0.334 vs 0.266 and 0.272; Tamil 0.313 vs 0.251 and 0.233. Paired
  seed-level IA3-LoRA differences in the band: +0.101 (Urdu, 7/9 wins,
  Wilcoxon p = 0.039), +0.062 (Bengali, 8/9, p = 0.039), +0.079 (Tamil, 7/9,
  p = 0.129). With 9 pairs and no multiple-comparison correction, treat these
  as descriptive but consistent with the primary sweep.
- **At 20k IA3 is last in all three new languages.** Held-out test macro-F1:
  Urdu DoRA 0.522, LoRA 0.512, IA3 0.402 (IA3 -0.109 vs LoRA); Bengali DoRA
  0.641, LoRA 0.635, IA3 0.620 (-0.015); Tamil DoRA 0.631, LoRA 0.631, IA3
  0.615 (-0.015). LoRA and DoRA are effectively tied at 20k for Bengali and
  Tamil; DoRA has a small lead for Urdu. This is the same mid-budget -> 20k
  reversal seen in the primary languages, not a stable global method order.
- **Budgets 50 and 100 are noise.** Mean macro-F1 stays at 0.180-0.230 for all
  methods; 30/54 low-budget runs collapse (11/18 Urdu, 9/18 Bengali, 10/18
  Tamil). Kendall's W across seeds is low in the 50-100 band (mean validation
  W 0.07-0.60 across languages; file `02`). It rises in the mid band
  (0.29-0.47) and is high at 20k for Urdu (0.78-1.00) and Bengali (0.78-1.00),
  but stays low for Tamil (0.11) because all three methods are within about
  0.02 F1 there.
- **Collapse is common and non-monotone.** Overall 42/162 runs collapsed:
  Urdu 16/54 (29.6%), Bengali 11/54 (20.4%), Tamil 15/54 (27.8%). No method is
  immune (Urdu LoRA/DoRA/IA3 = 5/5/6; Bengali 3/3/5; Tamil 5/5/5). By budget:
  50 -> 5/3/4 (ur/bn/ta), 100 -> 6/6/6, 500 -> 0/0/0, 1,000 -> 3/2/5,
  2,000 -> 2/0/0, 20,000 -> 0/0/0. Collapse therefore returns at 1,000 in all
  three languages, and in Urdu at 2,000, after disappearing at 500.
- **Validation tracks held-out test.** Mean absolute test - validation F1 gap
  is 0.003 or less per language (max 0.010), so selecting on validation does
  not hide a test-set surprise.
- **Cost:** DoRA is the slowest method in every language (mean training time
  per run: Urdu 86.6 s vs LoRA 62.2 s and IA3 77.6 s; Bengali 80.0 / 56.5 /
  71.6 s; Tamil 89.0 / 64.9 / 79.6 s). Full validation training took 1.13 h
  (ur), 1.04 h (bn), 1.17 h (ta) on one T4.

## 2. Hungarian HuRTE 2-way case study (validation only)

HuRTE official test is unlabeled, so this is **45 validation runs, no test**,
reported separately from the 3-way grid. Validation labels are imbalanced:
108 class 0 and 135 class 1; majority-class accuracy is 0.5556 and its macro-F1
is 0.3571.

| Budget | LoRA val F1 | DoRA val F1 | IA3 val F1 |
|---:|---:|---:|---:|
| 50 | 0.380 | 0.380 | 0.341 |
| 100 | 0.357 | 0.357 | 0.324 |
| 500 | 0.435 | 0.431 | 0.445 |
| 1000 | 0.422 | 0.420 | 0.390 |
| 2000 | 0.456 | 0.474 | 0.341 |

- **The task is mostly at a floor for these runs.** Under the chance-accuracy
  rule 0/45 runs collapse (accuracy near 0.500). That rule hides the real
  picture on this imbalanced 2-way task: 25/45 runs predict a single class
  (21 all class 1, 4 all class 0), 40/45 have validation accuracy at or below
  the 0.5556 majority baseline, and only 5/45 beat majority accuracy. Those 5
  reach macro-F1 0.500-0.545.
- **No reliable winner, and IA3 does not transfer to this 2-way task.** Overall
  validation macro-F1 across budgets: DoRA 0.413, LoRA 0.410, IA3 0.368. DoRA
  is best at 2,000 (0.474 mean, seed range 0.372-0.545), LoRA 0.456, IA3 0.341.
  IA3 is below LoRA overall (mean -0.042, 1/15 paired wins, Wilcoxon
  p = 0.023) and never exceeds 0.445 mean in any budget. Seed intervals are
  wide (file `01`), so do not read a method ranking from this case study.
- LoRA and DoRA produce identical validation metrics per seed at 50 and 100
  examples; both sit at the majority/trivial-prediction floor there.

## 3. Tokenizer fragmentation does not explain the ranking

`06_tokenizer_rank_gap.csv` puts method gaps next to XLM-R tokenizer stats
from `results/12-tokenizer-analysis/`:

- Urdu has the lowest fertility (1.34 subwords/word, below Hindi 1.44) and the
  same size IA3-over-LoRA mean edge as the high-fertility languages
  (validation +0.026 Urdu vs +0.020 Bengali 2.07 and +0.030 Tamil 2.36).
- All five 3-way languages (hi, te, ur, bn, ta) have IA3 as the best method on
  mean validation and test F1 averaged over budgets, despite fertility ranging
  from 1.34 to 2.36 subwords/word. Fragmentation does not order the methods.
- At 20k, Urdu (the lowest-fertility language) has the *largest* IA3 drop
  (-0.109 test F1 vs LoRA), so the late-budget reversal is also not a simple
  fragmentation story.

## Reading for the paper (Phase 4)

- The new languages replicate the paper's main claim more strongly than a
  single ranking: IA3 leads the 500-2,000 band in all three, then loses at
  20k in all three; low budgets are noise; collapse is common and non-monotone.
- The 20k winner is not fixed: DoRA/LoRA edge IA3 in the three new languages,
  while the primary pair splits between Hindi (IA3) and Telugu (LoRA/DoRA).
- Keep HuRTE as a separate 2-way case study with an explicit majority-baseline
  caveat. It does not support a method ranking and has no labeled test.
- Do not add these results to `paper/paper.tex` until the Phase 4 rewrite.
  Tables/figures in `paper/` still cover the primary sweep only.

## Reproduction

```bash
python3 analysis/validate_phase3.py       # PASS check on downloaded outputs
python3 analysis/phase3_analysis.py       # writes 01-06 summary CSVs
```

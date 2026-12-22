# Phase 2 extension findings

Status: 22 December 2026. Source: Kaggle T4 runs `venkatkolluu/phase2-01-seeds5`
and `venkatkolluu/phase2-02-new-baselines`, copied to this folder and checked with
`python3 analysis/validate_phase2.py` (PASS). Summarised by
`python3 analysis/phase2_analysis.py` (CPU only). Collapse means validation
accuracy within 0.001 of chance (0.3333), the same rule as `no_gpu_extension.py`.

## 1. Seeds 5 at budgets 100 and 1,000 (`01`-`03`)

Two new seeds (789, 1011) were added to the three primary seeds for LoRA, DoRA
and IA3. Combined grid: 60 validation + 60 held-out test runs at these budgets.

- **Exactly the same ranking problem at 100:** 21/30 runs collapsed (70.0%;
  Hindi 12/15, Telugu 9/15). Mean validation macro-F1 is 0.172-0.211 across all
  six cells. Kendall's W across the 5 seeds is 0.040 in both languages, so the
  100-example ordering is noise.
- **Hindi 1,000 is now a clear IA3 cell:** IA3 validation macro-F1 = 0.358
  (SD 0.068, 0/5 collapsed) vs DoRA 0.206 (2/5) and LoRA 0.199 (3/5).
  Kendall's W across the 5 seeds rises to 0.750. Held-out test agrees:
  IA3 0.361 vs DoRA 0.202 and LoRA 0.198.
- **Telugu 1,000 stays unstable:** IA3 0.256 (1/5 collapsed), LoRA 0.203 (3/5),
  DoRA 0.202 (3/5); Kendall's W = 0.070. Test agrees on IA3's mean lead
  (0.254) but not on a stable method order.
- **Collapse across both budgets (5 seeds):** 21/30 validation runs collapsed
  at 100 (Hindi 12/15, Telugu 9/15) and 12/30 at 1,000 (Hindi 5/15,
  Telugu 7/15). At 1,000 the method split
  is IA3 1/20, LoRA 6/20, DoRA 5/20, so most of the remaining collapse is in
  LoRA/DoRA cells, led by IA3's zero-collapse Hindi cell.
- **Language agreement:** Hindi vs Telugu rank tau = 1.000 at 100 (both
  languages rank methods only by noise) and 0.333 at 1,000 (IA3 first in both,
  LoRA/DoRA swap).

## 2. AdaLoRA and VeRA baselines (`04`-`06`)

LR search at budget 2,000 (64 runs, both languages, seeds 42/123): chosen
learning rates AdaLoRA 5e-4 and VeRA 1e-2 (argmax mean validation macro-F1).
The 36 validation + 36 held-out test runs cover budgets 500 / 2,000 / 20,000
and seeds 42, 123, 456.

| Language | Budget | AdaLoRA val / test | VeRA val / test | Best primary val / test |
|---|---:|---|---|---|
| hi | 500 | 0.227 / 0.229 (1/3 collapsed) | 0.260 / 0.254 (1/3) | IA3 0.380 / 0.376 |
| hi | 2,000 | 0.269 / 0.269 | 0.346 / 0.353 | IA3 0.491 / 0.490 |
| hi | 20,000 | 0.637 / 0.634 | 0.582 / 0.590 | IA3 0.668 / 0.670 |
| te | 500 | 0.232 / 0.228 (1/3 collapsed) | 0.234 / 0.232 (1/3) | IA3 0.351 / 0.354 |
| te | 2,000 | 0.239 / 0.237 | 0.248 / 0.244 (1/3) | IA3 0.395 / 0.401 |
| te | 20,000 | 0.574 / 0.573 | 0.291 / 0.295 (2/3) | LoRA 0.626 / 0.628 |

- **Neither new baseline wins any of the six cells** on validation or held-out
  test. The primary-method ranking at 20k is unchanged: Hindi IA3 > DoRA > LoRA,
  Telugu LoRA > DoRA > IA3.
- **AdaLoRA is competitive only at 20k** and stable there (SD about 0.013), but
  sits 3-5 F1 points below the best primary method in both languages.
- **VeRA is not reliable:** it collapses in 2/3 Telugu 20k seeds (mean 0.291),
  and in 1/3 seeds at both 500 cells and Telugu 2k. Its trainable footprint is
  the smallest (617,475 vs 887,811 LoRA, 1,035,579 AdaLoRA), but the accuracy
  cost is large.
- **Collapse is not gone:** across the 36 baseline validation runs, 7 collapsed
  (AdaLoRA 2, VeRA 5); all were at 500 or in VeRA's Telugu cells.

## Reading for the paper (Phase 4)

- The 5-seed extension sharpens the reliability thesis: budget 100 is pure
  noise, Hindi 1,000 has a real IA3 lead, and Telugu 1,000 remains
  seed-dependent. Report these as cells, not as a global ranking.
- New baselines do not change the main comparison; they strengthen the
  "no cost-dominant method" claim by adding two more non-winners with their
  own collapse failures.
- The mixed-effects model and the paper tables have **not** been re-run with
  Phase 2 data yet; that belongs to Phase 4 (paper rewrite).

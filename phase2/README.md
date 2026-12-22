# Phase 2 — targeted Kaggle T4 re-runs

Code is ready and the runs are **complete** (22 December 2026). Results and
validation are in `results/13-phase2-extensions/`; see `FINDINGS.md` there.
The instructions below are kept for reproducing the Kaggle runs. See
`WORK_LOG.md` for the current state and the change log.

Scope (from `docs/publication-plan.md`):

1. **Seeds 5 at budgets 100 and 1,000** — `01-seeds5.ipynb`
   - LoRA, DoRA, IA3 x Hindi, Telugu x budgets 100, 1000 x new seeds 789, 1011.
   - 24 validation runs + 24 held-out test runs.
2. **AdaLoRA and VeRA baselines** — `02-new-baselines.ipynb`
   - Step 1: pooled LR search at budget 2,000 (8 LRs, both languages, seeds
     42 and 123, validation only) = 64 runs. Pick one LR per method.
   - Step 2: train at 500 / 2,000 / 20,000, both languages, seeds
     42, 123, 456 = 36 validation + 36 held-out test runs.
3. Stratified re-runs: **skipped** (gate G2: class imbalance does not explain
   collapse).
4. Optional hybrid test for the new seeds: **deferred**; decide after the two
   notebooks finish.

## How to run

The notebooks are self-contained. Edit `scripts/build_phase2_notebooks.py` if
you need to change code, then rebuild:

```bash
python3 scripts/build_phase2_notebooks.py
```

### 1. `01-seeds5.ipynb`

1. On Kaggle, create a new notebook from `phase2/01-seeds5.ipynb`.
2. Set the accelerator to **GPU T4 x2** (or T4) and enable internet.
3. Add inputs (Add Input -> Notebook output):
   - `venkatkolluu/02-data-preprocessingv2`
   - `venkatkolluu/04-hyperparameter-search`
4. Run all cells. The notebook prints `Phase 2a ready` when all 24 validation
   and 24 test runs are done.
5. Download these files from `/kaggle/working`:
   - `seeds5_validation_results.csv`
   - `seeds5_test_results.csv`
   - `seeds5_environment.json`
   (Adapters stay on Kaggle; they are not needed for analysis.)

### 2. `02-new-baselines.ipynb`

1. Create a new notebook from `phase2/02-new-baselines.ipynb`.
2. Set the accelerator to **GPU T4 x2** (or T4) and enable internet.
3. Add input: `venkatkolluu/02-data-preprocessingv2`.
4. Run all cells. The LR search cell raises an error before picking LRs if the
   search is incomplete. The last cell prints `Phase 2b ready`.
5. Download these files from `/kaggle/working`:
   - `new_baselines_lr_search.csv`
   - `chosen_lrs_phase2.json`
   - `new_baselines_validation_results.csv`
   - `new_baselines_test_results.csv`
   - `baselines_environment.json`

### Runtime and resume

The primary grid took 140 GPU-min on one T4. Estimates here (one T4):

| Part | Runs | Estimate |
|---|---|---|
| seeds5 | 24 | ~8 min |
| LR search (budget 2,000) | 64 | ~45-60 min |
| baselines (500 / 2,000 / 20,000) | 36 | ~80-100 min |

Total: about 2.5-3 GPU-hours; split across 2 sessions if the Kaggle session
limit interrupts you. Both notebooks are resumable inside the same session:
rerun with `FRESH_START = False` and they skip finished runs that still have
an adapter folder. Set `FRESH_START = True` only for a clean rerun.

## Put the outputs in the repo

```bash
mkdir -p results/13-phase2-extensions
# copy the six CSV/JSON files into results/13-phase2-extensions/
python3 analysis/validate_phase2.py
```

The validator checks counts, exact run keys, duplicate rows, overlap with the
primary 108 runs, LR grid membership, chosen-LR = argmax mean validation
macro-F1, epoch schedule, and metric ranges. Fix any `FAIL` line before analysis.

## Config notes

- Seeds5 uses the same protocol and the same chosen LRs as notebook 05
  (`results/04-hyperparameter-search/chosen_lrs.json`): LoRA 1e-4, DoRA 1e-4,
  IA3 5e-3.
- AdaLoRA: `AdaLoraConfig(init_r=12, target_r=8, lora_alpha=16,
  lora_dropout=0.1, bias="none", target_modules=["query", "value"],
  modules_to_save=["classifier"], orth_reg_weight=0.5, beta1=beta2=0.85)`,
  with `tinit = tfinal = 10%` of total steps, `deltaT = 10%` of total steps,
  `total_step` from the real loader length, and
  `model.base_model.update_and_allocate(global_step)` called every step.
- VeRA: `VeraConfig(r=256, d_initial=0.1, target_modules=["query", "value"],
  modules_to_save=["classifier"], save_projection=True)`.
- Epoch schedule copied from notebook 05: 10 epochs at 50-500, 5 at 1,000-2,000,
  3 at 20,000. Batch 32, max length 128, one T4.
- Both notebooks save the adapter plus `classifier_head.pt`, the same way as
  notebook 05, and evaluate the held-out test split the same way as notebook 07.
- `seeds5_environment.json` / `baselines_environment.json` record the package
  versions used for the new runs; keep them with the results.

# Work log

This is the first file to read if you are an agent or a new contributor.
It says what is happening, what is next, and what changed last.

## Rules for agents

1. Read this file and `docs/publication-plan.md` before you do anything.
2. Do all work on a local branch. Never push or change `main` without an
   explicit user go-ahead. On 23 Dec 2026 the user gave the go-ahead; `main` was
   fast-forwarded to the Phase 4 work and pushed (previous stale tip: `5016b1b`).
   - Current work branch: `publication/phase-2` (based on `publication/phase-0-1`, which is based on the old `main`).
3. Do not commit credentials, tokens, `.agents/`, `.freebuff/`, or `next to do .txt`.
4. Update this file after every change you make. Add one entry at the bottom of
   `Change log` with: date, branch, what changed, files, result, next step.
5. Keep the user-facing text short and in simple English.
6. Phase 4 is done. Keep paper claims tied to generated results; after changing
   analysis or text, rerun `make_tables.py`, `make_figures.py` and rebuild the PDF.

## Current state (23 December 2026)

| Item | State |
|---|---|
| `main` / `origin/main` | Updated 23 Dec 2026 after user go-ahead — contains Phase 4 paper, analysis and results (previous stale tip was `5016b1b`) |
| Local work branches | `publication/phase-0-1` (`183b9d4`), `publication/phase-2` (current) |
| Phase 0 | Done, except the public `main` push (not allowed by the user) |
| Phase 1 | Done (mixed-effects model, collapse audit, tables, citations) |
| Phase 2 | **COMPLETE and validated 22 Dec 2026 (24+24 seeds5 runs, 64 LR search, 36+36 baseline runs)** |
| Phase 3 | **COMPLETE and validated 23 Dec 2026** — `ur`/`bn`/`ta` 54 validation + 54 test runs each; `hu` HuRTE 45 validation runs (no labeled test); outputs in `results/14-new-languages/`; validator PASS; summaries 01-06 and `FINDINGS.md` written |
| Phase 4 | **COMPLETE 23 Dec 2026** — five-language paper rewrite, mixed/band models, collapse audit, baselines, HuRTE case study; `paper/paper.pdf` builds (22 pages) |
| Phase 5 | Not started (submission) |

Author details (CRediT, corresponding author, affiliation): the user confirmed
that they did all co-author-related work themselves on 21 December 2026.
Do not ask for co-author reply sheets again. Gate G1 is closed.

## What is next

1. Phase 4 is complete: review `paper/paper.pdf` and `paper/SUBMISSION.md`.
   All Phase 2/3 validators pass and the PDF compiles with no errors or
   undefined references.
2. Phase 5: the repo is now public and up to date, and
   `paper/arxiv-submission.tar.gz` is ready. Remaining step is the external
   arXiv / venue upload, which needs the user's account and venue choice.

The exact Phase 2 runbook is in `phase2/README.md`; Phase 3 runbook is in
`phase3/README.md`. Phase 2 findings are in
`results/13-phase2-extensions/FINDINGS.md`; Phase 3 findings are in
`results/14-new-languages/FINDINGS.md`.

## Decision gates

| Gate | State |
|---|---|
| G1 — CRediT + corresponding author | CLOSED by the user (21 Dec 2026) |
| G2 — does class imbalance explain collapse? | NO (Phase 1 audit; skip stratified re-runs) |
| G3 — Urdu tokenizer/data check | CLOSED 22 Dec 2026 — tokenizer numbers computed; XNLI `ur` splits verified in local data-prep run: train 392,702 / validation 2,490 / test 5,010, balanced labels, zero split overlaps, zero validation duplicates; 0% truncated at max_length 128. |
| G4 — Kaggle GPU quota | 23 Dec 2026: 8.33 h used of 30 h for the cycle (21.67 h remaining, refresh 26 Dec 2026). Phase 3 used about 5 GPU-hours including the two quick retries. |

## Phase 2 file map

| Path | Purpose |
|---|---|
| `phase2/01-seeds5.ipynb` | Train + test eval for new seeds at budgets 100 and 1,000 |
| `phase2/02-new-baselines.ipynb` | AdaLoRA/VeRA LR search, then train + test eval at 500 / 2,000 / 20,000 |
| `phase2/README.md` | Runbook, inputs, outputs, validation steps |
| `analysis/validate_phase2.py` | Checks downloaded Phase 2 files before analysis |
| `scripts/build_phase2_notebooks.py` | Builds the two notebooks from readable Python cell sources |
| `results/13-phase2-extensions/` | Downloaded Phase 2 outputs, summary files 01-06, and `FINDINGS.md` |

## Phase 3 file map

| Path | Purpose |
|---|---|
| `phase3/00-data-prep.ipynb` | CPU data prep: nested budgets for `ur`/`bn`/`ta`/`hu`, manifest + audit |
| `phase3/01-urdu-sweep.ipynb` | Urdu XNLI 3-way sweep: 54 validation + 54 test runs |
| `phase3/02-bengali-sweep.ipynb` | Bengali IndicXNLI 3-way sweep: 54 validation + 54 test runs |
| `phase3/03-tamil-sweep.ipynb` | Tamil IndicXNLI 3-way sweep: 54 validation + 54 test runs |
| `phase3/04-hungarian-hurte.ipynb` | Hungarian HuRTE 2-way case study: 45 validation runs, no test, max_length 256 |
| `phase3/README.md` | Phase 3 runbook, protocol, outputs, local verification notes |
| `scripts/build_phase3_notebooks.py` | Builds all five Phase 3 notebooks from readable cell sources |
| `analysis/validate_phase3.py` | Checks downloaded Phase 3 files, keys, LRs, counts, env and manifest |
| `analysis/phase3_analysis.py` | Builds Phase 3 summaries 01-06 after validation passes |
| `results/14-new-languages/` | Downloaded Phase 3 outputs, manifest/audit, summary files 01-06, and `FINDINGS.md` |

## Phase 4 file map

| Path | Purpose |
|---|---|
| `analysis/phase4_analysis.py` | Five-language summaries 01-13 and HuRTE summaries |
| `analysis/mixed_effects.py` | Five-language mixed model, band models, five-seed models (14-20); legacy models retained |
| `results/15-paper-v2/` | Phase 4 summary CSVs (01-13) and mixed-model CSVs (14-20) |
| `paper/paper.tex` / `paper/paper.pdf` | Rewritten five-language manuscript and compiled 22-page PDF |
| `paper/tables/` | 15 generated data tables (stale `tab_tests.tex` removed) |
| `paper/figures/` | 7 regenerated figures |
| `data/gap_matrix.csv` | Updated study row for the five-language comparison |

## Change log

New entries go at the bottom. Use `YYYY-MM-DD HH:MM UTC — branch — change — next`.

- 2026-12-21 — `publication/phase-2` — Created this work log and started the
  Phase 2 setup branch. Next: mark Phase 0 author items done and write the
  Phase 2 notebooks, validator, and runbook.
- 2026-12-21 — `publication/phase-2` — Marked Phase 0 author items (CRediT,
  corresponding author, affiliation) DONE by author decision; closed gate G1;
  updated Phase 2 scope in the plan (stratified re-runs skipped, optional hybrid
  deferred) and added the Phase 2 setup description. Files:
  `docs/publication-plan.md`, `paper/SUBMISSION.md`, `docs/author-confirmation.md`.
  Next: write the two Phase 2 notebooks.
- 2026-12-21 — `publication/phase-2` — Added `scripts/build_phase2_notebooks.py`
  and generated `phase2/01-seeds5.ipynb` (9 cells, 24 validation + 24 test runs)
  and `phase2/02-new-baselines.ipynb` (11 cells, 64-run LR search + 36
  validation + 36 test runs). Both notebooks pass `nbformat.validate` and all
  Python cells parse. Notebooks use AdaLoRA with `total_step`/`update_and_allocate`
  and VeRA with `VeraConfig`. Next: add the validator and runbook.
- 2026-12-21 — `publication/phase-2` — Added `analysis/validate_phase2.py` and
  `phase2/README.md`. Validator tested with a synthetic fixture (PASS, exit 0),
  a missing directory (FAIL, exit 1), and one dropped row (FAIL, exit 1).
  Updated `README.md` and `results/README.md` with the Phase 2 pointers. Next:
  review the diff and commit on `publication/phase-2` (no push).
- 2026-12-21 — `publication/phase-2` — Committed the Phase 2 setup as
  `efdb16b`. Next: run `phase2/01-seeds5.ipynb` on Kaggle T4, then
  `phase2/02-new-baselines.ipynb`; copy outputs to
  `results/13-phase2-extensions/` and run `analysis/validate_phase2.py`.
- 2026-12-21 — `publication/phase-2` — Pushed both Phase 2 notebooks to Kaggle as private GPU T4 notebooks (`venkatkolluu/phase2-01-seeds5`, `venkatkolluu/phase2-02-new-baselines`); both are QUEUED. No repo code changed; staging metadata is in `/tmp/kaggle_phase2/`. Next: wait for completion, download the 6 result files into `results/13-phase2-extensions/`, and run `analysis/validate_phase2.py`.
- 2026-12-21 — `publication/phase-2` — `phase2-01-seeds5` completed on Kaggle T4: 24 validation + 24 test runs, no errors. Downloaded `seeds5_validation_results.csv`, `seeds5_test_results.csv`, `seeds5_environment.json` into `results/13-phase2-extensions/`. Next: wait for `phase2-02-new-baselines` (LR search + 36 validation + 36 test), download its 5 outputs, run `analysis/validate_phase2.py`.
- 2026-12-21 17:22 UTC — `publication/phase-2` — `phase2-02-new-baselines` is still RUNNING on Kaggle T4 and has reached LR search run 51/64 (VeRA, Telugu, seed 42). No errors in the log so far. Next: finish the LR search, then the 36 baseline validation + 36 test runs; download the 5 outputs and run `analysis/validate_phase2.py`.
- 2026-12-21 17:36 UTC — `publication/phase-2` — `phase2-02-new-baselines` finished its LR search on Kaggle T4: 64/64 successful runs, no errors. Chosen LRs by best mean validation macro-F1: AdaLoRA 5e-4, VeRA 1e-2. The 36 baseline validation runs have started (500 / 2,000 / 20,000 x 3 seeds x 2 languages x 2 methods). Next: wait for the notebook to finish, download the 5 outputs, run `analysis/validate_phase2.py`.
- 2026-12-21 18:01 UTC — `publication/phase-2` — 40-minute monitoring window ended. `phase2-02-new-baselines` is still RUNNING on Kaggle T4 with no errors: 64/64 LR search runs done, chosen LRs AdaLoRA 5e-4 / VeRA 1e-2, and 13/36 baseline runs complete (14/36 started). Remaining: 22 baseline runs (about 50-55 min) plus 36 test runs. `results/13-phase2-extensions/` has the 3 seeds5 files only; the 5 baseline files and `analysis/validate_phase2.py` wait for notebook completion.
- 2026-12-22 — `publication/phase-2` — Downloaded the completed `phase2-02-new-baselines` Kaggle outputs (64 LR-search + 36 validation + 36 test runs) into `results/13-phase2-extensions/`. `python3 analysis/validate_phase2.py` passes (PASS). Added `analysis/phase2_analysis.py` and wrote summary files 01-06 plus `FINDINGS.md`: 5-seed budget-100 cells stay noise (Kendall W 0.040, 21/30 collapsed); Hindi 1,000 is a clear IA3 cell (0.358 val, W 0.750, 0/5 collapsed); Telugu 1,000 stays unstable (W 0.070); AdaLoRA/VeRA win no cell, VeRA collapses 2/3 at Telugu 20k. Updated `docs/publication-plan.md`, `results/README.md`, `README.md`, `phase2/README.md`, and this log. Next: run Phase 3 tokenizer fragmentation for Bengali, Tamil, Urdu, Swahili, and Hungarian (HuRTE).
- 2026-12-22 — `publication/phase-2` — Phase 3 tokenizer step done: extended `analysis/tokenizer_analysis.py` to Bengali, Tamil (IndicXNLI), Urdu, Swahili (facebook/xnli), and Hungarian (NYTK/HuRTE train+val). Wrote `results/12-tokenizer-analysis/phase3_tokenizer_stats{,_all}.csv`, `phase3_token_budget_table.csv`, `phase3_run_metadata.json`, and `FINDINGS.md`. Findings: Tamil 2.36 and Bengali 2.07 subwords/word (high, like Telugu 2.33); Urdu 1.34 (lowest, below Hindi 1.44); Hungarian 1.96 but 21.8% of pairs truncate at max_length 128 (use 256); Swahili 1.66. Existing hi/te outputs unchanged. Updated `docs/publication-plan.md`, `results/README.md`, `README.md`, and this log. Next: write and run the Phase 3 data-prep + training notebooks (Urdu train/val check, then Urdu/Bengali/Tamil sweeps, then HuRTE at max_length 256).
- 2026-12-22 — `publication/phase-2` — Added `scripts/build_phase3_notebooks.py` and generated `phase3/00-data-prep.ipynb` plus four training notebooks (`01-urdu-sweep`, `02-bengali-sweep`, `03-tamil-sweep`, `04-hungarian-hurte`). Corrected counts in `docs/publication-plan.md`: 54 validation + 54 test per 3-way language; Hungarian 45 validation runs (5 budgets, no labeled test). Data prep ran end-to-end locally on CPU (counts, balance, nesting, overlap, audit pass; Tamil dev 3,238 -> 2,490). All four training notebooks passed local CPU end-to-end tests with a tiny XLM-R model (preflight, train, adapter/classifier save, reload check, val/test CSVs, resume). Added `phase3/README.md`; closed gate G3. Files: `phase3/*.ipynb`, `phase3/README.md`, `scripts/build_phase3_notebooks.py`, `docs/publication-plan.md`, `WORK_LOG.md`. Next: commit, then push and run `phase3-00-data-prep` on Kaggle CPU and the four T4 sweeps one at a time.
- 2026-12-22 17:45 UTC — `publication/phase-2` — Committed Phase 3 notebooks as `19fe21d`. Pushed `venkatkolluu/phase3-00-data-prep` (CPU, no GPU) to Kaggle; it completed and its output was downloaded to `/tmp/opencode/phase3_data_prep_out` with the expected `data/processed/{ur,bn,ta,hu}` layout, `manifest.json`, and `audit.csv`. Added `analysis/validate_phase3.py` and tested it on a synthetic fixture (PASS), a missing directory (FAIL), and one dropped test row (FAIL). Pushed `venkatkolluu/phase3-01-urdu-sweep` and `venkatkolluu/phase3-02-bengali-sweep` (T4) — both queued. Files: `analysis/validate_phase3.py`, `phase3/README.md`, `WORK_LOG.md`. Next: wait for the Kaggle GPU queue, monitor Urdu/Bengali runs, then run Tamil and Hungarian.
- 2026-12-22 18:16 UTC — `publication/phase-2` — Added `analysis/phase3_analysis.py` (summary files 01-06: cell summary, rank stability, collapse rates with Wilson intervals, method summary, validation-vs-test gap, tokenizer-vs-rank gap) and tested it on the synthetic fixture. Kaggle status: `phase3-00-data-prep` is COMPLETE; `phase3-01-urdu-sweep` and re-pushed `phase3-02-bengali-sweep` are still QUEUED (GPU queue). Files: `analysis/phase3_analysis.py`, `phase3/README.md`, `WORK_LOG.md`. Next: wait for T4 sessions to start; then monitor logs and download outputs.
- 2026-12-22 19:48 UTC — `publication/phase-2` — `venkatkolluu/phase3-01-urdu-sweep` completed on Kaggle T4: 54 validation + 54 held-out test runs, no errors. Downloaded `ur_validation_results.csv`, `ur_test_results.csv`, `ur_environment.json` into `results/14-new-languages/`; copied data-prep `manifest.json` and `audit.csv` there as well. Pushed `phase3-03-tamil-sweep` while Bengali was running. Next: wait for Bengali, then push/run Tamil and Hungarian.
- 2026-12-22 20:05 UTC — `publication/phase-2` — `venkatkolluu/phase3-02-bengali-sweep` completed: 54 validation + 54 test runs, no errors; downloaded its 3 outputs. Pushed `phase3-04-hungarian-hurte`. First Tamil and Hungarian sessions errored at preflight because Kaggle did not mount `kernel_sources` (missing `ta/train_50.parquet`, "notebook 04 output not attached") even though pushed metadata listed both sources; deleting and re-pushing both kernels fresh fixed the mount. Both then passed preflight and started training. Next: monitor Tamil (54+54) and Hungarian (45 validation) to completion.
- 2026-12-23 03:16 UTC — `publication/phase-2` — `phase3-03-tamil-sweep` (54 validation + 54 test) and `phase3-04-hungarian-hurte` (45 validation, no test) completed, no errors. Downloaded `ta_*` and `hu_*` outputs into `results/14-new-languages/`. `python3 analysis/validate_phase3.py` -> PASS (ur/bn/ta 54+54 each, hu 45 validation, no test; keys, LRs, epochs, trainable params, env, manifest/audit all OK). Ran `python3 analysis/phase3_analysis.py` -> files 01-06. Wrote `results/14-new-languages/FINDINGS.md` and updated `README.md`, `results/README.md`, `docs/publication-plan.md`, `phase3/README.md`, and this log. Key findings: IA3 leads 8/9 validation and 9/9 test cells at 500-2,000 across ur/bn/ta, then trails at 20k in all three; collapse 42/162 overall and non-monotone; HuRTE mostly at majority-class floor (40/45 at/below majority accuracy). Next: commit locally on `publication/phase-2` (no push); Phase 4 paper rewrite remains.
- 2026-12-23 — `publication/phase-2` — Phase 4 paper rewrite complete. Wrote `analysis/phase4_analysis.py` and ran it (`results/15-paper-v2/01-13`), extended/fixed `analysis/mixed_effects.py` and ran it (`results/14-20`), rewrote `analysis/make_tables.py` and `analysis/make_figures.py` and regenerated all 15 tables and 7 figures, updated `data/gap_matrix.csv`, and rewrote `paper/paper.tex` around five 3-way South Asian languages plus the separate Hungarian HuRTE 2-way case study. Updated `paper/SUBMISSION.md`, `README.md`, `results/README.md`, `docs/publication-plan.md`, and this log. Result: `paper/paper.pdf` compiles to 22 pages (7 figures, 15 data tables + CRediT) with no errors, undefined references or overfull boxes; `validate_phase2.py` and `validate_phase3.py` both PASS. Files: `analysis/phase4_analysis.py`, `analysis/mixed_effects.py`, `analysis/make_tables.py`, `analysis/make_figures.py`, `data/gap_matrix.csv`, `results/15-paper-v2/`, `paper/paper.tex`, `paper/paper.pdf`, `paper/tables/`, `paper/figures/`, `paper/SUBMISSION.md`, `README.md`, `results/README.md`, `docs/publication-plan.md`, `WORK_LOG.md`. Next: user review; Phase 5 submission only after go-ahead (no push).
- 2026-12-23 — `main` / `publication/phase-2` — User gave go-ahead after Phase 4. Built `paper/arxiv-submission.tar.gz` (paper.tex + 15 tables + 7 figures; test-compiled from a clean extraction to 22 pages, no errors) and updated `paper/SUBMISSION.md`, `docs/publication-plan.md`, and this log for the public-main/arXiv status. Fast-forwarded `main` to the Phase 4 work and pushed to `origin`; verified public repo contents. Result: public `main` now contains the paper, analysis, results and arXiv bundle. Files: `paper/arxiv-submission.tar.gz`, `paper/SUBMISSION.md`, `docs/publication-plan.md`, `WORK_LOG.md`. Next: user uploads the bundle to arXiv / chosen venue; no further repo action pending.

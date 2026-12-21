# Work log

This is the first file to read if you are an agent or a new contributor.
It says what is happening, what is next, and what changed last.

## Rules for agents

1. Read this file and `docs/publication-plan.md` before you do anything.
2. Do all work on a local branch. Never push. Never change `main`.
   - `main` and `origin/main` stay at `5016b1b` (the stale public commit).
   - Current work branch: `publication/phase-2` (based on `publication/phase-0-1`, which is based on `main`).
3. Do not commit credentials, tokens, `.agents/`, `.freebuff/`, or `next to do .txt`.
4. Update this file after every change you make. Add one entry at the bottom of
   `Change log` with: date, branch, what changed, files, result, next step.
5. Keep the user-facing text short and in simple English.
6. Do not add new claims to `paper/paper.tex` before the Phase 4 rewrite.

## Current state (21 December 2026)

| Item | State |
|---|---|
| `main` / `origin/main` | `5016b1b` — do not touch, do not push |
| Local work branches | `publication/phase-0-1` (`183b9d4`), `publication/phase-2` (current) |
| Phase 0 | Done, except the public `main` push (not allowed by the user) |
| Phase 1 | Done (mixed-effects model, collapse audit, tables, citations) |
| Phase 2 | **Setup done — code is ready, GPU runs not started** |
| Phase 3 | Not started (new languages: tokenizer analysis, Urdu, Bengali, Tamil, Hungarian) |
| Phase 4 | Not started (paper rewrite) |
| Phase 5 | Not started (submission) |

Author details (CRediT, corresponding author, affiliation): the user confirmed
that they did all co-author-related work themselves on 21 December 2026.
Do not ask for co-author reply sheets again. Gate G1 is closed.

## What is next

1. Run the two Phase 2 notebooks on Kaggle with a T4 GPU:
   - `phase2/01-seeds5.ipynb` — 2 new seeds (789, 1011) at budgets 100 and 1,000
     for LoRA, DoRA and IA3 (24 validation + 24 test runs).
   - `phase2/02-new-baselines.ipynb` — LR search for AdaLoRA and VeRA at
     budget 2,000, then 3 seeds at budgets 500 / 2,000 / 20,000
     (64 search runs + 36 validation + 36 test runs).
2. Download the Kaggle output files into `results/13-phase2-extensions/`.
3. Run `python3 analysis/validate_phase2.py` and fix any mismatch.
4. Update `docs/publication-plan.md`, `results/README.md`, and this log with
   the real results.
5. Then start Phase 3 (tokenizer fragmentation for new languages, then Urdu).

The exact runbook is in `phase2/README.md`.

## Decision gates

| Gate | State |
|---|---|
| G1 — CRediT + corresponding author | CLOSED by the user (21 Dec 2026) |
| G2 — does class imbalance explain collapse? | NO (Phase 1 audit; skip stratified re-runs) |
| G3 — Urdu tokenizer/data check | Open (Phase 3) |
| G4 — Kaggle GPU quota | Checked 21 Dec 2026: 108,000 s allowed, 0 s used, refresh 26 Dec 2026 |

## Phase 2 file map

| Path | Purpose |
|---|---|
| `phase2/01-seeds5.ipynb` | Train + test eval for new seeds at budgets 100 and 1,000 |
| `phase2/02-new-baselines.ipynb` | AdaLoRA/VeRA LR search, then train + test eval at 500 / 2,000 / 20,000 |
| `phase2/README.md` | Runbook, inputs, outputs, validation steps |
| `analysis/validate_phase2.py` | Checks downloaded Phase 2 files before analysis |
| `scripts/build_phase2_notebooks.py` | Builds the two notebooks from readable Python cell sources |
| `results/13-phase2-extensions/` | Target folder for downloaded Phase 2 CSV/JSON files (not created yet) |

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

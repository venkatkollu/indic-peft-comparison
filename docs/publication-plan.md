# Publication extension plan

Status date: 23 December 2026. Basis: current repo (`paper/paper.tex` compiles to
22 pages; 805 evaluated runs reported, including the 270 validation + 270 held-out
test five-language grid and 45 HuRTE validation runs) and `next to do .txt`.

## Where the project stands

- Phases 0-4 are complete. The manuscript covers five 3-way South Asian languages
  (Hindi, Telugu, Urdu, Bengali, Tamil) plus a separate Hungarian HuRTE 2-way
  validation-only case study. All tables and figures regenerate on CPU from
  `results/` (`phase4_analysis.py`, `mixed_effects.py`, `no_gpu_extension.py`,
  `tokenizer_analysis.py`, `make_tables.py`, `make_figures.py`).
- Kaggle holds the notebooks with outputs (private, T4). Kaggle MCP is connected
  to this repo (`docs/kaggle-mcp-setup.md`).
- Blocking items before submission are administrative: the public repo `main`
  still points to the stale commit (no pushes by user request), so the URL/PDF
  check is open. CRediT, affiliation and citation checks are closed
  (`paper/SUBMISSION.md`).
- Remaining reviewer weak points, now answered in the paper: one backbone/task
  family and three main seeds (threats + five-seed check); unexplained collapse
  at 100/1,000 examples (reported as data, class-balance audit negative); the
  linear model misses the non-monotone budget shape (sum-coded band models).

## Plan (in order)

### Phase 0 - Repository and provenance (no compute, 1-2 days)

1. Confirm or change corresponding author, and get written agreement on the CRediT
   table (Appendix A) from every co-author. Do this before new results exist.
2. Make the Kaggle notebooks public (or export them) and link them from README
   and the paper as the run archive. The adapters (`~830 MB`) stay on Kaggle, not
   in git.
3. Check the repo URL is public and `main` matches `paper/paper.pdf`.
4. Verify `liu2024dora` (ICML 2024) and the Antolic & Babac 2027 entry.
5. Update `paper/SUBMISSION.md` status once the above is done.

### Phase 1 - Statistics upgrade (no GPU, 2-3 days)

1. **Mixed-effects model** (`analysis/mixed_effects.py`): replace sign-test
   inference with
   `macro-F1 ~ method * language * log(budget) + (1|seed)` (plus a second model
   for test split). Report the method x budget x language interaction term and
   use it as the paper's central statistical claim. Emit CSV in
   `results/11-no-gpu-extensions/` and a table in `paper/tables/`.
2. **Collapse mechanism audit** (zero GPU): compare class balance of the sampled
   training sets (50/100/1000) against the population 1/3 split, and check
   correlation with the 24 collapsed runs. Decision gate: if imbalance explains
   collapse, run the stratified re-runs in Phase 2; if not, report the negative
   result and stop looking there.
3. Extend `make_tables.py` / `make_figures.py` for any new artifacts.

### Phase 2 - Targeted Kaggle T4 re-runs (about 2-3 GPU-hours, 3-5 days)

Run from Kaggle notebooks (MCP tools: `create_notebook_session`, `save_notebook`,
`get_notebook_session_status`, `download_notebook_output`):

1. **Seeds 5 at the unstable budgets 100 and 1,000 only**:
   2 budgets x 2 languages x 3 methods x 2 new seeds = 24 validation + 24 test
   runs. Directly strengthens the cells reviewers probe most (Kendall's W was
   0.11 there).
2. **Stratified re-run of the collapsed cells**: SKIPPED. Gate G2 says class
   imbalance does not explain collapse (`analysis/collapse_balance_audit.py`).
   Report the negative result; do not spend GPU time here.
3. **New baselines at reduced budgets**: AdaLoRA and VeRA at 500 / 2,000 / 20,000,
   both languages, 3 seeds = 36 validation + 36 test runs. Pre-empts
   "why not compare against X".
4. **Optional: hybrid at test for the new seeds** (keeps hybrid section honest).
   Deferred until the two core notebooks finish. Do not add it to scope now.

Budget: primary grid was 140 GPU-min for 108 runs on one T4. These runs are
smaller-budget and should fit in about 2-3 T4 hours.

**Phase 2 setup (code ready, 21 Dec 2026)**

- `phase2/01-seeds5.ipynb`: 2 new seeds (789, 1011) at budgets 100 and 1,000,
  method x language x budget x seed = 24 validation + 24 test runs. Same
  protocol as notebook 05 (xlm-roberta-base, LoRA/DoRA/IA3 configs, LRs from
  notebook 04, epoch schedule 10/5, batch 32, max length 128).
- `phase2/02-new-baselines.ipynb`: first a pooled LR search for AdaLoRA and
  VeRA at budget 2,000 (both languages, seeds 42 and 123, 8-point grid,
  5 epochs = 64 validation-only runs, same protocol as notebook 04). Then
  36 validation + 36 test runs at 500 / 2,000 / 20,000, both languages, seeds
  42, 123, 456, with the chosen LR per method.
- New baseline configs: AdaLoRA (`init_r=12`, `target_r=8`, `lora_alpha=16`,
  `lora_dropout=0.1`, `target_modules=["query", "value"]`,
  `modules_to_save=["classifier"]`; `tinit`, `tfinal`, `deltaT` each 10% of
  total steps; `beta1=beta2=0.85`, `orth_reg_weight=0.5`) and VeRA
  (`r=256`, `d_initial=0.1`, `target_modules=["query", "value"]`,
  `modules_to_save=["classifier"]`, `save_projection=True`).
- Outputs must be placed in `results/13-phase2-extensions/`:
  `seeds5_validation_results.csv`, `seeds5_test_results.csv`,
  `new_baselines_lr_search.csv`, `chosen_lrs_phase2.json`,
  `new_baselines_validation_results.csv`, `new_baselines_test_results.csv`.
- `analysis/validate_phase2.py` checks counts, keys, LR choice, and value
  ranges after download. `phase2/README.md` is the runbook.
- Notebooks are generated by `scripts/build_phase2_notebooks.py`.

### Phase 3 - New languages (DONE 23 December 2026, ~5 GPU-hours)

**Status: DONE and validated.** All four training notebooks and the CPU
data-prep notebook completed on Kaggle; outputs are in
`results/14-new-languages/`, `analysis/validate_phase3.py` passes, summary
files 01-06 and `FINDINGS.md` are written. Headline: IA3 leads 8/9 validation
and 9/9 held-out test cells at budgets 500-2,000 in Urdu/Bengali/Tamil, then
trails at 20k in all three; collapse is common at 50/100 and non-monotone;
HuRTE (2-way, validation only) sits mostly at the majority-class floor.
Wired into `paper/paper.tex` in Phase 4 (23 Dec 2026).

Order by payoff per GPU-hour:

1. **Tokenizer fragmentation first (free, CPU)**: **DONE 22 Dec 2026** for
   Bengali, Tamil, Urdu, Swahili and Hungarian (HuRTE). Outputs in
   `results/12-tokenizer-analysis/phase3_*.csv` and `FINDINGS.md`. Key numbers
   (subwords/word): Tamil 2.36, Bengali 2.07, Hungarian 1.96 (but 21.8% of pairs
   truncate at 128 tokens; use max_length 256), Swahili 1.66, Hindi 1.44,
   **Urdu 1.34** (lowest; script-controlled pair shows no fragmentation penalty
   in XLM-R). Token overhead vs Hindi: Bengali +6.4%, Tamil +2.0%, Urdu -0.35%,
   Swahili -7.6%, Hungarian +67.4%.
2. **Urdu** (script-controlled pair with Hindi: same language family, Perso-Arabic
   script; XNLI `ur` 3-way). Full 6 budgets x 3 seeds x 3 methods = **54
   validation + 54 test runs** (~80 min on one T4; see `phase3/README.md`).
   This isolates *script* from *language*.
3. **Bengali and Tamil** (both in IndicXNLI; you already predicted their
   crossover in the Discussion). Same 54 validation + 54 test runs per language
   (~80 min on one T4 each).
4. **Hungarian via HuRTE** (out-of-family, agglutinative, Latin script;
   **2-way** task). Report as a paired case study, not merged into the 3-way
   grid. Data is 2,132 train / 243 validation (official test split is
   unlabeled), so budgets 50/100/500/1000/2000 only: 3 methods x 3 seeds x
   5 budgets = **45 validation runs, no test** (~20-25 min on one T4).
   Re-binarized Hindi/Telugu is the optional second comparison.
5. **Swahili**: keep as stretch only. Do not promise it in the abstract.

Each new language needs: data-prep notebook -> sweep -> test eval -> results CSVs
under `results/14-new-languages/` (or per language) -> updated `make_tables` and
`make_figures` -> README table.

### Phase 4 - Paper rewrite (DONE 23 December 2026)

**Status: DONE.** `paper/paper.tex` rewritten around five 3-way South Asian
languages (Hindi, Telugu, Urdu, Bengali, Tamil) plus the separate Hungarian HuRTE
2-way validation-only case study. Primary inference is now the five-language
mixed-effects model and sum-coded band models; the legacy sign-test section is
gone. New outputs are in `results/15-paper-v2/` (01-13 from
`analysis/phase4_analysis.py`, 14-20 from `analysis/mixed_effects.py`). All 15
data tables and 7 figures are regenerated; `paper/paper.pdf` compiles to 22 pages
with no errors or undefined references. `paper/SUBMISSION.md`, `README.md`,
`results/README.md` and `WORK_LOG.md` are updated.

Original instructions (kept for the record):

Inputs ready: Phase 2 (`results/13-phase2-extensions/`) and Phase 3
(`results/14-new-languages/`) results are validated and summarised. Do not add
claims to `paper/paper.tex` before this rewrite.

1. Change framing from "two Indic languages" to the five 3-way South Asian
   languages spanning two language families and five scripts, including the
   script-controlled Hindi--Urdu pair, with the Hungarian case study kept
   separate (2-way, validation only, majority-baseline caveat).
2. Replace the sign-test section with the mixed-effects results; report
   interaction terms and effect sizes, with band models for the non-monotone
   mid-budget and 20k regimes.
3. Add the collapse-imbalance result and the new baselines table.
4. Update title, abstract, threats to validity, and `paper/SUBMISSION.md`
   metadata (page count, figures, tables).
5. Rebuild PDF: `python3 analysis/make_tables.py && python3 analysis/make_figures.py &&
   cd paper && pdflatex paper.tex && pdflatex paper.tex`.

### Phase 5 - Submission (after Phase 0-4)

- Keep the fast track: a workshop version (ICON / LoResMT / LoResLM, 4-8 pages)
  gives a citable accept sooner.
- Journal version with the new languages: **ACM TALLIP** (best fit), **Natural
  Language Engineering**, **Journal of Intelligent Information Systems**,
  **PeerJ Computer Science**.
- arXiv: update the preprint after the extension so the priority date is public.
- Do not target ACL/EMNLP main or TACL for a 3-seed, 1-backbone study.

## Decision gates before spending GPU time

| Gate | Check | If no |
|---|---|---|
| G1 | CRediT + corresponding author agreed in writing | Stop. Do not extend a paper whose ownership is not settled. |
| G2 | Phase 1.2 shows imbalance explains collapse | Skip stratified re-runs, report negative result. |
| G3 | Urdu tokenizer/token numbers computed and data loads | Do Bengali/Tamil first; Urdu after. |
| G4 | Kaggle weekly GPU quota available | Schedule Phase 2 and 3 across 2 weeks. |

## Kaggle MCP tools by phase

- Phase 0: `search_notebooks`, `get_notebook_info`, `list_notebook_files`,
  `download_notebook_output`.
- Phase 1: not needed (local CPU).
- Phase 2/3: `create_notebook_session`, `get_notebook_session_status`,
  `save_notebook`, `list_notebook_session_output`, `download_notebook_output`,
  `download_notebook_output_zip`, `download_dataset`, `get_accelerator_quota`.

Helper for one-off calls without an agent session:
`scripts/kaggle_mcp_call.py <tool> '<json>'`.

## Execution status (23 December 2026)

### Phase 0 - repository and provenance

| Item | Status | Evidence / action |
|---|---|---|
| 1. CRediT + corresponding author | **DONE** | Confirmed by the author on 21 December 2026: the author completed all co-author, CRediT, corresponding-author, and affiliation checks. No co-author reply sheet is needed. `docs/author-confirmation.md` is kept for the record only. |
| 2. Notebooks public / exported and linked | **PARTIAL** | Notebooks 00-10 are exported in `notebooks/`; README and the paper now point to that run archive. Kaggle copies are still private. The Kaggle MCP has 76 tools but no notebook-visibility update tool, so making them public needs the Kaggle web UI (or a deliberate new push/version). |
| 3. Public repo URL and `main` matches PDF | **OPEN (user decision)** | Repo is public (GitHub API: `private: false`, HTTP 200), but `origin/main` is commit `5016b1b` and has no `paper/`, `analysis/`, or `results/11-12`. All new work is on local branches (`publication/phase-0-1`, `publication/phase-2`); the user asked for **no pushes** for now. Push only when the user asks. |
| 4. Verify DoRA and Antolic citations | **DONE** | DoRA verified: ICML 2024, PMLR 235:32100-32121 (bibitem updated). Antolic & Bagic Babac verified: J. Intell. Inf. Syst. 65(1), Article 3 (2027; online 27 Nov 2026), doi:10.1007/s10844-026-01097-w. Fixed the misspelled surname (`Babic` to `Bagic`) and the issue number in `paper/paper.tex`. |
| 5. Update `paper/SUBMISSION.md` | **DONE** | Status and blocking-item notes updated with the checks above. |

### Phase 1 - statistics upgrade

| Item | Status | Result |
|---|---|---|
| 1. Mixed-effects model | **DONE** | `analysis/mixed_effects.py` writes `results/11-no-gpu-extensions/15_mixed_effects_coefficients.csv` and `16_mixed_effects_tests.csv`; `make_tables.py` writes `paper/tables/tab_mixed.tex`. Three-way interaction is not significant: validation LRT chi-square = 0.064, df = 2, p = 0.969; test chi-square = 0.081, df = 2, p = 0.960; excluding collapsed runs p = 0.953. Seed random-intercept variance is effectively zero with 3 seeds. OLS sensitivity clustered by cell: p = 0.700 (validation), 0.594 (test). Main effects: log2 budget +0.053 per doubling (p < 0.001); Telugu -0.063 (p = 0.024); DoRA vs LoRA and IA3 vs LoRA not significant. |
| 2. Collapse class-balance audit | **DONE** | `analysis/collapse_balance_audit.py` writes files 17-18; `make_tables.py` writes `paper/tables/tab_collapse_balance.tex`. Reconstruction matches the Kaggle `02-data-preprocessingv2` processed parquet exactly (sample IDs and labels) for all 12 language x budget cells. Subsets are stratified; maximum deviation from 1/3 is 1.33 pp at budget 50, and Hindi/Telugu have identical class counts at every budget. Overall Spearman rho = 0.598 (p = 0.040) is confounded by budget; partial rho controlling log2 budget = -0.100 (p = 0.770). **Gate G2: imbalance does not explain collapse; skip the stratified re-runs in Phase 2.** |
| 3. Extend table/figure scripts | **DONE** | Wired in Phase 4: `make_tables.py` writes all 15 data tables and `make_figures.py` writes all 7 figures from the CSV results. |

### Phase 2 - targeted Kaggle T4 re-runs

| Item | Status | Evidence / action |
|---|---|---|
| 1. Seeds 5 at budgets 100 and 1,000 | **DONE** | `phase2/01-seeds5.ipynb` completed on Kaggle T4 (24 validation + 24 held-out test runs, no errors). Combined 5-seed results: at 100, 21/30 runs collapse and Kendall's W = 0.040 in both languages; Hindi 1,000 is a clear IA3 cell (0.358 val vs 0.206 DoRA / 0.199 LoRA; W = 0.750; 0/5 collapsed for IA3); Telugu 1,000 stays unstable (IA3 0.256, LoRA 0.203, DoRA 0.202; W = 0.070). See `results/13-phase2-extensions/FINDINGS.md`. |
| 2. Stratified re-runs | **SKIPPED** | Gate G2: imbalance does not explain collapse. |
| 3. AdaLoRA and VeRA baselines | **DONE** | `phase2/02-new-baselines.ipynb` completed on Kaggle T4: 64/64 LR search runs (chosen LRs AdaLoRA 5e-4, VeRA 1e-2) + 36 validation + 36 held-out test runs, no errors. Neither baseline wins any of the 6 cells; AdaLoRA is close only at 20k (hi 0.637, te 0.574), VeRA collapses in 2/3 Telugu 20k seeds (mean 0.291). |
| 4. Hybrid test for new seeds (optional) | **DEFERRED** | Not in current scope; decide after Phase 3 or before the paper rewrite. |
| 5. Validate downloaded outputs | **DONE** | All 6 result files copied to `results/13-phase2-extensions/`; `python3 analysis/validate_phase2.py` exits 0 (PASS: 24/24, 64, 36/36 counts, keys, LR choice, epochs, ranges). `analysis/phase2_analysis.py` writes summary files 01-06 and `FINDINGS.md` is written. |

### Phase 3 - new languages and HuRTE case study

| Item | Status | Evidence / action |
|---|---|---|
| 1. Data prep (CPU) | **DONE** | `venkatkolluu/phase3-00-data-prep` completed; manifest and audit show `ur`/`bn`/`ta` train 392,702, valid 2,490 (Tamil dedup 3,238 -> 2,490), test 5,010; `hu` train 2,132, valid 243, no test; zero split overlap; nested budgets. |
| 2. Urdu sweep (3-way) | **DONE** | `phase3/01-urdu-sweep.ipynb`: 54 validation + 54 test runs, no errors. `results/14-new-languages/ur_*.csv`. |
| 3. Bengali sweep (3-way) | **DONE** | `phase3/02-bengali-sweep.ipynb`: 54 validation + 54 test runs, no errors. `results/14-new-languages/bn_*.csv`. |
| 4. Tamil sweep (3-way) | **DONE** | `phase3/03-tamil-sweep.ipynb`: 54 validation + 54 test runs, no errors. `results/14-new-languages/ta_*.csv`. |
| 5. Hungarian HuRTE (2-way) | **DONE** | `phase3/04-hungarian-hurte.ipynb`: 45 validation runs, no labeled test, max_length 256. `results/14-new-languages/hu_validation_results.csv`. |
| 6. Validate and summarise | **DONE** | `python3 analysis/validate_phase3.py` PASS (54+54 for ur/bn/ta, 45 for hu, keys, LRs, epochs, params, env, manifest/audit); `analysis/phase3_analysis.py` writes 01-06; `results/14-new-languages/FINDINGS.md` written. |

### Phase 4 - paper rewrite

| Item | Status | Evidence / action |
|---|---|---|
| 1. Five-language framing + separate HuRTE case study | **DONE** | `paper/paper.tex` rewritten: five 3-way languages (Hindi, Telugu, Urdu, Bengali, Tamil), two language families, five scripts; Hungarian HuRTE kept separate as a 2-way validation-only case study; title/abstract/threats updated. |
| 2. Analysis outputs | **DONE** | `analysis/phase4_analysis.py` writes `results/15-paper-v2/01-13`; `analysis/mixed_effects.py` writes `14-20` (five-language mixed model, band models, five-seed models); legacy `results/11-no-gpu-extensions/15-16` retained. |
| 3. Tables and figures | **DONE** | `analysis/make_tables.py` writes all 15 data tables (`tab_test`, `tab_collapse_balance`, `tab_seeds5`, `tab_baselines`, `tab_mixed`, `tab_mixed_full`, `tab_bands`, `tab_hu` added; stale `tab_tests.tex` removed). `analysis/make_figures.py` rewrites all 7 figures; `data/gap_matrix.csv` updated. |
| 4. PDF and metadata | **DONE** | `paper/paper.pdf` compiles (22 pages, 7 figures, 16 tables including CRediT) with no errors, undefined references or overfull boxes; `paper/SUBMISSION.md`, `README.md`, `results/README.md`, `WORK_LOG.md` updated. |
| 5. Sanity checks | **DONE** | `python3 analysis/validate_phase2.py` PASS; `python3 analysis/validate_phase3.py` PASS; tables/figures regenerated and compiled twice. |

### Gate status

- **G1 (CRediT + corresponding author):** CLOSED by the author (21 Dec 2026).
- **G2 (imbalance explains collapse):** answered NO; stratified re-runs are removed from Phase 2 scope.
- **G3 (Urdu tokenizer/data check):** CLOSED 22 Dec 2026. Tokenizer numbers computed; XNLI `ur` splits verified (train 392,702 / validation 2,490 / test 5,010, balanced labels, zero overlap, zero validation duplicates, 0% truncated at 128). Urdu fertility is 1.34 subwords/word (below Hindi 1.44), so the script-controlled contrast is a null/weak fragmentation test, not a high-fragmentation case.
- **G4 (Kaggle GPU quota):** 8.33 h used of 30 h for the cycle (21.67 h remaining, refresh 26 Dec 2026); Phase 3 used about 5 GPU-hours including the two quick source-mount retries.

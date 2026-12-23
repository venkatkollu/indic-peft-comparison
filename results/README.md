# Results index

Only small text/CSV files live here. Trained weights (adapters + classifier heads)
were moved to `artifacts/` (gitignored, ~830 MB) and are indexed by
`05-full-experiment-sweep/adapter_manifest.csv`. No reported number needs them.

| Dir | Contents | Produced by |
|---|---|---|
| `04-hyperparameter-search/` | pooled LR sweep raw results and the chosen LRs (1e-4 LoRA/DoRA, 5e-3 IA³) | notebook 04 |
| `05-full-experiment-sweep/` | `experiment_results.csv` — the 108 primary runs, one row each (F1, accuracy, params, time, memory, epochs, LR) | notebook 05 |
| `06-results-analysis/` | corrected summaries: `summary_with_ci.csv`, `ranking_table.csv`, `collapsed_runs.csv`, `rank_order_changes.csv`, `compute_efficiency.csv` | notebook 06 |
| `07-test-set-evaluation/` | 108 held-out test runs | notebook 07 |
| `08-hybrid-ia3-lora/` | 36 hybrid training runs | notebook 08 |
| `09-hybrid-test-eval/` | 36 hybrid held-out test runs | notebook 09 |
| `10-final-comparison/` | hybrid vs best single method, all-method test summary | notebook 10 |
| `11-no-gpu-extensions/` | **new analysis** — AULC, critical budget, sign tests, rank stability, cost, collapse rates, robustness (files 01-14), mixed-effects models (15-16), collapse class-balance audit (17-18); read `FINDINGS.md` first | `analysis/no_gpu_extension.py`, `analysis/mixed_effects.py`, `analysis/collapse_balance_audit.py` |
| `12-tokenizer-analysis/` | tokenizer fragmentation for Hindi and Telugu, plus Phase 3 stats for Bengali, Tamil, Urdu, Swahili, Hungarian (HuRTE) and `FINDINGS.md` | `analysis/tokenizer_analysis.py` |
| `13-phase2-extensions/` | **Phase 2 done** — seeds 5 at 100/1,000 (24 validation + 24 test), AdaLoRA/VeRA LR search (64) + baselines (36 validation + 36 test), plus analysis files 01-06 and `FINDINGS.md` (read first) | Kaggle `phase2/01-seeds5.ipynb`, `phase2/02-new-baselines.ipynb`; `analysis/phase2_analysis.py` |
| `14-new-languages/` | **Phase 3 done** — Urdu/Bengali/Tamil full sweeps (54 validation + 54 test each), Hungarian HuRTE 2-way case study (45 validation, no test), manifest/audit, analysis files 01-06, and `FINDINGS.md` (read first) | Kaggle `phase3/*.ipynb`; `analysis/phase3_analysis.py`, `analysis/validate_phase3.py` |

## Which file should I read first?

- **The paper's claims:** `11-no-gpu-extensions/FINDINGS.md`
- **Raw primary runs:** `05-full-experiment-sweep/experiment_results.csv`
- **Published means with intervals:** `06-results-analysis/summary_with_ci.csv`
- **Collapse rates:** `11-no-gpu-extensions/08_collapse_rates_wilson.csv`
- **Mixed-effects model:** `11-no-gpu-extensions/16_mixed_effects_tests.csv`
- **Class-balance audit:** `11-no-gpu-extensions/17_collapse_class_balance_audit.csv`

## Notes

- **Phase 2 results:** `13-phase2-extensions/FINDINGS.md` (seeds 5 and AdaLoRA/VeRA baselines)
- **Phase 3 results:** `14-new-languages/FINDINGS.md` (Urdu, Bengali, Tamil, HuRTE)
- **Tokenizer / Phase 3 languages:** `12-tokenizer-analysis/FINDINGS.md`
- `13-phase2-extensions/` is validated and complete: run `python3 analysis/validate_phase2.py`
  and `python3 analysis/phase2_analysis.py` to reproduce its summary CSVs.
- `14-new-languages/` is validated and complete: run `python3 analysis/validate_phase3.py`
  and `python3 analysis/phase3_analysis.py` to reproduce its summary CSVs.

- `06-results-analysis/README.md` explains the CI construction and why
  `rank_order_changes.csv` is descriptive only.
- All means include collapsed runs. `11-no-gpu-extensions/14_ranking_robustness_excluding_collapsed.csv`
  gives the sensitivity check (top method unchanged in 10/12 cells).
- Every table and figure in `paper/` is generated from these files by
  `analysis/make_tables.py` and `analysis/make_figures.py`; no number is hand-typed.

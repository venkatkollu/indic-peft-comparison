# Reliability, Not Ranking: PEFT comparison on five South Asian languages

Benchmark of **LoRA**, **DoRA** and **IA³** on XLM-RoBERTa-base for five 3-way NLI
languages — Hindi (Devanagari), Telugu (Telugu), Urdu (Perso-Arabic), Bengali
(Bengali), Tamil (Tamil) — across six annotation budgets from 50 to 20,000 examples
and three seeds: **270 validation + 270 held-out test runs**. A separate Hungarian
HuRTE 2-way case study adds 45 validation runs (no labelled test); with five-seed
checks, AdaLoRA/VeRA baselines, a hybrid adapter and a baseline learning-rate
search, the paper reports **805 evaluated runs** in total. Manuscript:
[`paper/paper.pdf`](paper/paper.pdf).

**Working on this repo?** Read [`WORK_LOG.md`](WORK_LOG.md) first. It lists the
current branch, what changed last, and what is next.

## Headline findings

| Finding | Evidence |
|---|---|
| No global method ranking | Five-language mixed model (`macro-F1 ~ method * language * log2(budget) + (1\|seed)`) finds no three-way interaction: LRT χ² = 2.530, df = 8, p = 0.960 (validation); χ² = 2.365, p = 0.968 (test); OLS clustered sensitivity p = 0.385 / 0.535 |
| IA³ leads the mid-budget band, then trails at 20k | Sum-coded band models: at 500–2,000, IA³−LoRA Δ = +0.081 validation / +0.083 test (p < 0.001), homogeneous across languages (p = 0.993 / 0.995), 14/15 validation and 15/15 test cells; at 20,000, Δ = −0.030 / −0.028 (p < 0.001), heterogeneous (p < 0.001, driven mainly by Urdu) |
| LoRA and DoRA are indistinguishable | Mixed model DoRA−LoRA = −0.008 (p = 0.769) validation and −0.009 (p = 0.759) test; null in both band models; DoRA costs 2.1% more parameters and 38.8% more GPU time |
| Collapse is common and non-monotone | 66/270 runs (24.4%, Wilson 95% CI 19.7–29.9%): 66.7% at 100, 37.8% at 1k, 0% at 500 and 20k; independent of method (LoRA 21/90, DoRA 20/90, IA³ 25/90); class-balance audit rejects imbalance (partial Spearman −0.100, p = 0.770) |
| No cost-dominant method | IA³ trains the fewest parameters (657,411; 0.24%) and is rank 1 on F1 per million parameters in 30/30 cells; LoRA is fastest on wall-clock (93.8 vs 116.4 IA³ and 130.2 DoRA GPU-minutes); DoRA is last on both axes |
| New baselines do not change the picture | AdaLoRA/VeRA win 0/6 cells; 7/36 validation baseline runs collapse (AdaLoRA 2, VeRA 5) |
| HuRTE 2-way case study sits near the majority floor | 40/45 runs at or below majority accuracy, 25/45 single-class; the chance-accuracy collapse rule flags 0/45; validation only, no method ranking |
| Tokenizer fragmentation is a negative result | Subwords/word range from 1.34 (Urdu) to 2.36 (Tamil) but do not order mean IA³−LoRA gaps; Urdu has the lowest fertility and the largest 20k reversal |
| Five-seed check | At 100 examples ranking stays noise (Kendall W = 0.04 in Hindi and Telugu); Hindi 1k is a clear IA³ cell (0.358, 0/5 collapsed, W = 0.75); Telugu 1k stays unstable (W = 0.07) |

The paper deliberately does **not** claim a universal IA³ win or a significant
hybrid gain. The strongest results are the reliability analysis, the mixed and
band-specific models, and the replicated LoRA/DoRA null.

## Repository layout

```
paper/            manuscript source (paper.tex), compiled PDF, figures, generated tables
analysis/         scripts for the paper's numbers and extensions
  phase4_analysis.py      five-language summaries 01-13, HuRTE summaries, AULC,
                          collapse, rank stability, efficiency and costs
  mixed_effects.py        five-language mixed and band models (14-20) + legacy models
  no_gpu_extension.py     legacy two-language AULC, critical budget, sign tests,
                          rank stability, cost, collapse rates, robustness
  collapse_balance_audit.py  class-balance check of the sampled training sets
  tokenizer_analysis.py   tokenizer fragmentation (CPU only, no model weights)
  validate_phase2.py      checks Phase 2 outputs after Kaggle download
  validate_phase3.py      checks Phase 3 outputs, manifest and audit after download
  phase2_analysis.py      Phase 2 summary CSVs 01-06
  phase3_analysis.py      Phase 3 summary CSVs 01-06
  make_tables.py          every LaTeX table, from the CSVs
  make_figures.py         every figure, from the CSVs
results/          result CSVs only (small, all text) — see results/README.md
data/             gap_matrix.csv: coded literature comparison
docs/             validated-results.md, extension-roadmap.md, gap-matrix.md,
                  kaggle-mcp-setup.md, publication-plan.md
phase2/           Phase 2 Kaggle notebooks and runbook (seeds 5, new baselines)
phase3/           Phase 3 Kaggle notebooks and runbook (ur, bn, ta, hu HuRTE)
scripts/          kaggle_mcp_bridge.py / kaggle_mcp_call.py (Kaggle MCP setup),
                  build_phase2_notebooks.py, build_phase3_notebooks.py
notebooks/        run archive: original experiment notebooks 00–10 (provenance)
artifacts/        trained adapters + classifier heads (gitignored, local only)
archive/          superseded capstone report, PDFs, legacy project copy
```

## Reproduce every table and figure

```bash
pip install -r requirements.txt

python3 analysis/validate_phase2.py
python3 analysis/validate_phase3.py
python3 analysis/phase2_analysis.py       # writes results/13-phase2-extensions/
python3 analysis/phase3_analysis.py       # writes results/14-new-languages/
python3 analysis/phase4_analysis.py       # writes results/15-paper-v2/01-13
python3 analysis/no_gpu_extension.py      # writes results/11-no-gpu-extensions/
python3 analysis/mixed_effects.py         # writes results/15-paper-v2/14-20
python3 analysis/collapse_balance_audit.py  # needs IndicXNLI train JSON (~430 MB)
python3 analysis/tokenizer_analysis.py    # writes results/12-tokenizer-analysis/
python3 analysis/make_tables.py           # writes paper/tables/
python3 analysis/make_figures.py          # writes paper/figures/

cd paper && pdflatex paper.tex && pdflatex paper.tex
```

No GPU is needed for any of the above. `tokenizer_analysis.py` uses only the
XLM-RoBERTa tokenizer (no model weights, no forward pass) and reads IndicXNLI from
the local HuggingFace cache. The only steps that required a GPU were the original
sweep and Phases 2–3, already completed; their raw outputs live in `results/`.

## Phase 2 runs (complete, 22 December 2026)

Phase 2 added two seeds (789, 1011) at the unstable budgets (100 and 1,000) and
two new baselines (AdaLoRA, VeRA) at budgets 500 / 2,000 / 20,000. Both Kaggle
T4 notebooks finished without errors; outputs are in
`results/13-phase2-extensions/` (validation PASS; see `FINDINGS.md` there).
The code and runbook stay in `phase2/`. To reproduce the checks:
`python3 analysis/validate_phase2.py && python3 analysis/phase2_analysis.py`.

## Phase 3 runs (complete, 23 December 2026)

Phase 3 extended the comparison to Urdu, Bengali and Tamil full sweeps
(54 validation + 54 held-out test runs each) plus a Hungarian HuRTE 2-way case
study (45 validation runs, no labelled test). All Kaggle notebooks finished
without errors; outputs are in `results/14-new-languages/` with validation
PASS (see `FINDINGS.md` there). The code and runbook stay in `phase3/`.
To reproduce the checks:
`python3 analysis/validate_phase3.py && python3 analysis/phase3_analysis.py`.

## Phase 4 paper rewrite (complete, 23 December 2026)

`paper/paper.tex` was rewritten around the five 3-way languages plus the separate
Hungarian HuRTE case study, with mixed-effects and band-specific models as primary
inference, the collapse and class-balance results, AdaLoRA/VeRA baselines, and the
tokenizer negative result. Phase 4 outputs are in `results/15-paper-v2/` (files
01–13 from `phase4_analysis.py`, 14–20 from `mixed_effects.py`); all 15 data tables
and 7 figures are regenerated by `make_tables.py` and `make_figures.py`. The PDF
compiles to 22 pages with no errors or undefined references.

## Data provenance

- **Model:** `xlm-roberta-base` (278M), frozen backbone + trained classification head.
- **Data:** IndicXNLI (Aggarwal et al., 2022) for Hindi, Telugu, Bengali and Tamil;
  XNLI for Urdu; HuRTE (NYTK) for the separate Hungarian 2-way case study.
  Validation split fixed for reporting; released test split used for held-out
  evaluation (HuRTE has no labelled test split).
- **Budgets:** 50, 100, 500, 1k, 2k, 20k examples (HuRTE: 50–2k only, `max_length`
  256). **Seeds:** 42, 123, 456; five-seed extension adds 789, 1011 at 100 and 1k
  for Hindi and Telugu.
- **Optimisation:** pooled learning-rate searches selected LoRA/DoRA 1e-4 and
  IA³ 5e-3 (AdaLoRA 5e-4, VeRA 1e-2), batch 32, epochs 10/10/10/5/5/3, max length
  128 for the 3-way grid, one NVIDIA Tesla T4, mixed precision.
- **Adapters:** `results/05-full-experiment-sweep/adapter_manifest.csv` and the
  Phase 2/3 manifests index trained adapters; adapter weights are not stored in
  the repository.

## Statistical policy

Primary inference uses mixed-effects models on run-level macro-F1:
`macro-F1 ~ method * language * log2(budget/1000) + (1|seed)`, plus sum-coded band
models for 500–2,000 (with log-budget covariate) and 20,000 only, and an OLS
sensitivity check with seed fixed effects and standard errors clustered by
language × budget cell. Three-seed 95% t-intervals describe seed variation and are
not significance tests. Collapsed runs are retained in all means, and bold in the
main tables marks a row maximum, not a significance claim.

## Citation

```bibtex
@article{kollu2026peftindic,
  title  = {Reliability, Not Ranking: A Budget-Conditioned Comparison of LoRA,
            DoRA and IA3 for Five South Asian Languages},
  author = {Kollu, Venkat and Bindu, Nune and Jaiswal, Yash and Manoj, Suri},
  year   = {2026},
  note   = {Under review. Code: https://github.com/venkatkollu/indic-peft-comparison}
}
```

## License

MIT — see [LICENSE](LICENSE).

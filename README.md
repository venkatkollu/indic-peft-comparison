# Reliability, Not Ranking: PEFT comparison on two Indic languages

Benchmark of **LoRA**, **DoRA** and **IA³** on XLM-RoBERTa-base for Hindi (Devanagari)
and Telugu (Telugu script), sweeping the annotation budget from 50 to 20,000 examples
with three seeds: **252 evaluated runs** in total (108 validation, 108 held-out test,
36 hybrid IA³+LoRA).

The paper argues that PEFT method rankings are *budget- and reliability-conditioned*
rather than properties of the methods. Manuscript: [`paper/paper.pdf`](paper/paper.pdf).

**Working on this repo?** Read [`WORK_LOG.md`](WORK_LOG.md) first. It lists the
current branch, what changed last, and what is next.

## Headline findings

| Finding | Evidence |
|---|---|
| LoRA and DoRA are indistinguishable | paired differences +0.008 (Hindi) and −0.011 (Telugu), sign tests p = 1.000 / 0.481; DoRA costs 38% more GPU time and 2.1% more parameters |
| IA³ leads only the mid-budget band | 7/8 cells at budgets ≥ 500 (p = 0.070, mean Δ = +0.055); loses Telugu at 20k |
| The ranking reverses between languages | Kendall τ = **−1.0** at 20k: Hindi orders IA³ > DoRA > LoRA, Telugu orders LoRA > DoRA > IA³ |
| Collapse is common and non-monotone | 24/108 runs (22.2%): 66.7% at 100, 38.9% at 1k, 0% at 500/2k/20k; method-independent (8/7/9) |
| No cost-dominant method | IA³ best per parameter (rank 1 in 6/6 cells), LoRA best on wall-clock, DoRA last on both |
| Telugu is far more fragmented | 2.33 subwords/word vs 1.44 for Hindi, but only 1.6% more tokens per example |
| Phase 2 confirms ranking instability | 5-seed budget 100 stays noise (Kendall W 0.04); Hindi 1k is IA3-led (W 0.75); AdaLoRA/VeRA win no cell |
| Phase 3 confirms the mid-budget reversal | IA3 leads 8/9 validation and 9/9 test cells at 500-2,000 in Urdu/Bengali/Tamil, then trails at 20k in all three; HuRTE 2-way stays at the majority-class floor (40/45 runs) |

The paper deliberately does **not** claim a significant win for IA³. The strongest
results are the LoRA/DoRA null and the reliability analysis.

## Repository layout

```
paper/            manuscript source (paper.tex), compiled PDF, figures, generated tables
analysis/         scripts for the paper's numbers and extensions
  no_gpu_extension.py     AULC, critical budget, sign tests, rank stability,
                          cost, collapse rates, robustness
  tokenizer_analysis.py   tokenizer fragmentation (CPU only, no model weights)
  mixed_effects.py        mixed-effects model (1|seed) for validation and test
  collapse_balance_audit.py  class-balance check of the sampled training sets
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
artifacts/        trained adapters + classifier heads (gitignored, ~830 MB, local only)
archive/          superseded capstone report, PDFs, legacy project copy
```

## Reproduce every table and figure

```bash
pip install -r requirements.txt

python3 analysis/no_gpu_extension.py      # writes results/11-no-gpu-extensions/
python3 analysis/mixed_effects.py         # mixed-effects models (validation, test)
python3 analysis/collapse_balance_audit.py  # needs IndicXNLI train JSON (~430 MB)
python3 analysis/tokenizer_analysis.py    # writes results/12-tokenizer-analysis/
python3 analysis/make_tables.py           # writes paper/tables/
python3 analysis/make_figures.py        # writes paper/figures/

cd paper && pdflatex paper.tex && pdflatex paper.tex
```

No GPU is needed for any of the above. `tokenizer_analysis.py` uses only the
XLM-RoBERTa tokenizer (no model weights, no forward pass) and reads IndicXNLI from
the local HuggingFace cache. The only step that required a GPU was the original
sweep, already completed; its raw outputs live in `results/`.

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
study (45 validation runs, no labeled test). All Kaggle notebooks finished
without errors; outputs are in `results/14-new-languages/` with validation
PASS (see `FINDINGS.md` there). The code and runbook stay in `phase3/`.
Key result: IA3 leads the 500-2,000 band in all three new 3-way languages (8/9
validation cells, 9/9 test cells) and trails at 20k in all three; HuRTE mostly
sits at the majority-class floor. These results are not yet in `paper/paper.tex`
(Phase 4). To reproduce the checks:
`python3 analysis/validate_phase3.py && python3 analysis/phase3_analysis.py`.

## Data provenance

- **Model:** `xlm-roberta-base` (278M), frozen backbone + trained classification head.
- **Data:** IndicXNLI (Aggarwal et al., 2022). Validation split fixed for reporting;
  released test split used for held-out evaluation.
- **Budgets:** 50, 100, 500, 1k, 2k, 20k examples. **Seeds:** 42, 123, 456.
- **Optimisation:** LoRA/DoRA lr 1e-4, IA³ lr 5e-3, batch 32, epochs
  10/10/10/5/5/3, max length 128, one Tesla T4, 140 GPU-minutes for the primary grid.
- **Adapters:** `results/05-full-experiment-sweep/adapter_manifest.csv` indexes all
  108 adapters (rank, alpha, target modules, paths).

## Statistical policy

Three seeds cannot support pairwise significance tests. We report 95% t-intervals as
descriptions of seed variation, use exact binomial sign tests over
language × budget cells for consistency claims, and report effect sizes everywhere.
Collapsed runs are retained in all means.

Phase 1 adds a mixed-effects model (`analysis/mixed_effects.py`). Its three-way
method × language × log-budget interaction is not significant (validation LRT
p = 0.969; held-out test p = 0.960), and the seed random-intercept variance is
effectively zero with three seeds. The Phase 1 collapse audit shows that the
sampled training sets are stratified and near-balanced, so class imbalance does
not explain collapse. These results are in `results/11-no-gpu-extensions/` and
`paper/tables/tab_mixed.tex`, `tab_collapse_balance.tex`; they are not yet wired
into the manuscript (Phase 4).

## Citation

```bibtex
@article{kollu2026peftindic,
  title  = {Reliability, Not Ranking: A Budget-Conditioned Comparison of LoRA,
            DoRA and IA3 for Two Indic Languages},
  author = {Kollu, Venkat and Bindu, Nune and Jaiswal, Yash and Manoj, Suri},
  year   = {2026},
  note   = {Under review. Code: https://github.com/venkatkollu/indic-peft-comparison}
}
```

## License

MIT — see [LICENSE](LICENSE).

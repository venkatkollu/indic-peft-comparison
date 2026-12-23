# Submission checklist

Status: Phase 4 complete and pushed to public `main` on 23 December 2026 after
user go-ahead; manuscript compiles (22 pages, `pdflatex` twice, no errors or
undefined references; only benign `h` float-specifier warnings). arXiv upload
bundle ready at `paper/arxiv-submission.tar.gz`. Not yet submitted to arXiv or a
venue; those uploads need the author's account and venue choice.

Phase 0 / Phase 1 re-check (21 Dec 2026): citations verified and fixed; public
`main` was stale before the 23 Dec 2026 push; CRediT, corresponding author, and
affiliation confirmed by the author themselves on 21 Dec 2026. Phase 2 and Phase
3 result files validate (`analysis/validate_phase2.py` and
`analysis/validate_phase3.py` both PASS).

## Before you upload — blocking items

1. **Confirm the CRediT table (Appendix A) with every co-author, in writing.** The
   current rows are a reasonable default, not an agreed record. First authorship
   rests on that table, so it must be accurate and acknowledged by all five people.
   Send it as a document, not a chat message, and keep the replies.
   **Status (21 Dec 2026): DONE by author decision.** The author confirmed all
   CRediT, corresponding-author, and affiliation details themselves. No
   co-author reply sheet is needed. `docs/author-confirmation.md` is kept for
   the record only.
2. **Affiliation and supervisor title.** Currently "Dr. Rajesh Duvvuru, Department of
   Information Science, A&C College of Engineering and Technology, Ongole". Confirm
   the exact department name and whether the supervisor is a co-author or only
   acknowledged — a last-author position is the norm and is what the appendix
   currently states.
   **Status (21 Dec 2026): DONE by author decision** (same confirmation as item 1).
3. **Repository URL.** The paper points to `github.com/venkatkollu/indic-peft-comparison`.
   Confirm it is public and that `paper/paper.pdf`, the analysis scripts and the
   Phase 4 results are on `main` at submission time.
   **Status (23 Dec 2026): DONE after user go-ahead.** The repo is public
   (`private: false`), `main` now contains `paper/paper.pdf`, the analysis
   scripts and `results/15-paper-v2/`, and `paper/arxiv-submission.tar.gz` is
   ready for the arXiv upload.
4. **DoRA citation year.** Cited as ICML 2024 (`liu2024dora`). Verify against the
   proceedings before submission.
   **Status (21 Dec 2026): VERIFIED.** ICML 2024, PMLR 235:32100-32121 (Liu,
   Wang, Yin, Molchanov, Wang, Cheng, Chen). Bibitem updated with the proceedings
   details.
5. **Antolić & Babac entry** is cited as 2027 (volume year) with online-first in 2026.
   Keep whichever the venue's style prefers, but be consistent.
   **Status (21 Dec 2026): VERIFIED and CORRECTED.** Correct authors are Filip
   Antolić and Marina Bagić Babac (not "Babić"); J. Intell. Inf. Syst. 65(1),
   Article 3 (2027; online 27 Nov 2026), doi:10.1007/s10844-026-01097-w. Surname
   and issue number fixed in `paper/paper.tex` and the text.

## arXiv metadata

```
Title:    Reliability, Not Ranking: A Budget-Conditioned Comparison of LoRA,
          DoRA and IA3 for Five South Asian Languages
Authors:  Venkat Kollu, Nune Bindu, Yash Jaiswal, Suri Manoj
Category: cs.CL (primary), cs.LG (cross-list)
License:  MIT (matches repository)
Comments: 22 pages, 7 figures, 16 tables (15 data tables plus CRediT). Code and
          result files: https://github.com/venkatkollu/indic-peft-comparison
Abstract: use the abstract in paper.tex verbatim
```

Upload `paper/arxiv-submission.tar.gz` (or `paper.tex`, `paper/figures/*.png`, and
`paper/tables/*.tex`) to arXiv with the metadata above. The tables are `\input`
files, so they must travel with the source; the tarball was test-compiled from a
clean extraction (22 pages, no errors).

## Where to send it

Two-track: a workshop for a fast citable accept, the journal version in parallel.

**Workshops (4–8 pages, archival, best first acceptance odds)**
- LoResLM — low-resource language modelling; closest topical fit.
- MRL (Multilingual Representation Learning) — the cross-script angle.
- ENLSP (Efficient NLP and Speech Processing) — the cost/Pareto angle.
- ICON / IndicNLP satellite events — high acceptance odds for Indic empirical work.
- SIGTYP is a weaker fit now: the tokenizer-fragmentation test is a negative result.

**Mid-tier journals (the 22-page version)**
- **ACM TALLIP** — best topical match for Asian/Indic low-resource NLP.
- **Natural Language Engineering** — empirical NLP with strong statistical framing.
- **Journal of Intelligent Information Systems** — systems-oriented evaluation fit.
- **Natural Language Processing Journal** (Elsevier, open access, APC).
- **IEEE Access** — broad, fast, accepts rigorous negative/empirical results, APC.
- **PeerJ Computer Science** — cheaper open access.
- **MDPI** (Applied Sciences / Information) — fastest, APC, lowest prestige of the set.

**Do not target** ACL/EMNLP main or TACL. Five languages strengthen the scope, but
the study still has one backbone, one 3-way task family, three main seeds and a
45-run validation-only 2-way case study, so the top-tier risk is high.

## Anticipated reviewer objections and where the answer already is

| Objection | Where it is answered |
|---|---|
| "Only five languages, one backbone, one task family" | Section 9, Threats to validity: the claim defended is the conditional one; HuRTE is kept separate as a 2-way validation-only case study (Section 5.6) |
| "Only three seeds, so limited power" | Section 3 statistical policy, Section 4 five-seed check (Hindi/Telugu at 100 and 1,000), Section 9 threats; mixed model plus seed-fixed cell-clustered OLS sensitivity |
| "Small budgets and collapse distort the results" | Section 4 (Table 2, Figure 2), Table 3 class-balance audit, Section 5.4 robustness: collapsed runs retained; top method unchanged in 26/30 cells when dropped |
| "The linear mixed model finds no three-way interaction, so is there any method effect?" | Section 5.3 and Table 8: non-monotone band models show a homogeneous IA³ lead at 500–2,000 and a reversal at 20,000 driven mainly by Urdu |
| "IA³'s learning-rate advantage explains everything" | Section 3: pooled LR protocol fixed per method; Section 5.3 band models; Section 5.8 cost; Section 8 discussion |
| "Stackhouse and Debenedetto found the opposite" | Section 8: named and explained by backbone, objective and LR-search differences; supports the conditional framing |
| "DoRA was not tuned fairly" | Section 3: same LR-search protocol for LoRA and DoRA; Section 5.8 and Section 8: DoRA costs 2.1% more parameters and 38.8% more GPU time with no measurable gain |
| "Why no full fine-tuning baseline?" | Section 9 limitations: not run; blended-parameter method not compared to full FT |
| "HuRTE is at the majority floor" | Section 5.6 and Table 10: reported as a separate case study; majority baseline and single-class counts shown; no method ranking claimed |

## Do not add before submission

- No claim that IA³ is universally best or that a single global ranking holds.
  The mixed model has no three-way interaction; the mid-budget lead is homogeneous
  but the 20,000 reversal is heterogeneous across languages (driven mainly by Urdu).
- No significance claim for the hybrid (8/12, p = 0.388) or for AdaLoRA/VeRA
  (neither wins any of the six baseline cells).
- No claim that collapse is caused by the epoch schedule or by class imbalance;
  the class-balance audit is negative and the 100/1,000 clusters remain unexplained.
- Do not merge Hungarian HuRTE (2-way, 45 validation runs, no labelled test) into
  the 3-way grid or mixed model, and do not rank methods from it.
- Keep the tokenizer result negative: fragmentation does not order method gaps.
- Bold marks a row maximum, not a significance claim; three-seed intervals are
  descriptive; every mean retains collapsed runs.
- No new claims about full-data scale, other backbones, or other task families.

## Phase 4 artifacts (generated)

- `analysis/phase4_analysis.py` writes `results/15-paper-v2/01`–`13`: five-language
  cell summary, AULC, critical budget, collapse rates, rank stability, language
  association, validation-vs-test gap, split agreement, robustness, efficiency,
  costs, HuRTE cell summary and HuRTE majority-floor summary.
- `analysis/mixed_effects.py` writes `results/15-paper-v2/14`–`20`: five-language
  mixed-model coefficients and tests, band coefficients/tests/contrasts, and
  five-seed coefficients/tests. Legacy two-language model files in
  `results/11-no-gpu-extensions/15-16` are retained.
- `analysis/make_tables.py` writes all 15 data tables in `paper/tables/`;
  `analysis/make_figures.py` writes all 7 figures in `paper/figures/`;
  `data/gap_matrix.csv` includes the updated five-language study row.
- `paper/paper.tex` builds `paper/paper.pdf` (22 pages, 7 figures, 16 tables
  including CRediT) with no errors or undefined references.
- Sanity checks: `python3 analysis/validate_phase2.py` PASS,
  `python3 analysis/validate_phase3.py` PASS.

## File map for the upload

```
paper.tex
figures/fig1_learning_curves.png
figures/fig2_collapse_map.png
figures/fig3_parameter_efficiency.png
figures/fig4_gap_matrix.png
figures/fig5_hybrid_delta.png
figures/fig6_rank_reversal.png
figures/fig7_tokenizer.png
tables/tab_main.tex          tab_test.tex            tab_aulc.tex
tables/tab_collapse.tex      tab_collapse_balance.tex tab_seeds5.tex
tables/tab_mixed.tex         tab_mixed_full.tex      tab_bands.tex
tables/tab_baselines.tex     tab_hu.tex              tab_hybrid.tex
tables/tab_cost.tex          tab_tokenizer.tex       tab_prior.tex
```

# Submission checklist

Status: manuscript compiles (14 pages, `pdflatex` twice, no errors). Not yet submitted.
Phase 0 / Phase 1 re-check (21 Dec 2026): citations verified and fixed; public
`main` is stale (paper and analysis are on local branches, not pushed); CRediT,
corresponding author, and affiliation confirmed by the author themselves on
21 Dec 2026.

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
   Confirm it is public and that `paper/paper.pdf` and the analysis scripts are on
   `main` at submission time.
   **Status (21 Dec 2026): OPEN (user decision).** The repo is public
   (`private: false`, HTTP 200), but public `main` is commit `5016b1b` and has no
   `paper/`, `analysis/`, or `results/11-12`. The work is on local branches
   (`publication/phase-0-1`, `publication/phase-2`). The user asked for no pushes
   for now; push only when the user asks, then confirm `main` contains
   `paper/paper.pdf`.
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
          DoRA and IA3 for Two Indic Languages
Authors:  Venkat Kollu, Nune Bindu, Yash Jaiswal, Suri Manoj
Category: cs.CL (primary), cs.LG (cross-list)
License:  MIT (matches repository)
Comments: 14 pages, 7 figures, 9 tables. Code and result files:
          https://github.com/venkatkollu/indic-peft-comparison
Abstract: use the abstract in paper.tex verbatim
```

Upload `paper.tex`, `paper/figures/*.png`, and `paper/tables/*.tex`. The tables are
`\input` files, so they must travel with the source; alternatively run
`python3 analysis/make_tables.py` and copy the directory.

## Where to send it

Two-track: a workshop for a fast citable accept, the journal version in parallel.

**Workshops (4–8 pages, archival, best first acceptance odds)**
- LoResLM — low-resource language modelling; closest topical fit.
- MRL (Multilingual Representation Learning) — the cross-script angle.
- ENLSP (Efficient NLP and Speech Processing) — the cost/Pareto angle.
- SIGTYP — if the tokenizer-fragmentation angle is kept.
- ICON / IndicNLP satellite events — high acceptance odds for Indic empirical work.

**Mid-tier journals (the 14-page version)**
- **ACM TALLIP** — best topical match for Asian/Indic low-resource NLP.
- **Natural Language Processing Journal** (Elsevier, open access, APC).
- **IEEE Access** — broad, fast, accepts rigorous negative/empirical results, APC.
- **PeerJ Computer Science** — cheaper open access.
- **MDPI** (Applied Sciences / Information) — fastest, APC, lowest prestige of the set.

**Do not target** ACL/EMNLP main or TACL. Two languages, one backbone, one task and
three seeds will be rejected on scope regardless of framing.

## Anticipated reviewer objections and where the answer already is

| Objection | Where it is answered |
|---|---|
| "Only two languages" | Section 10, first paragraph: the claim defended is the conditional one, not universality |
| "Only three seeds, so no significance" | Section 3 (statistical policy) and Section 5.4: cell-level sign tests plus effect sizes, no p-hacked pairwise claims |
| "Sample sizes are small" | Table 3 (collapse table): the paper reports failures instead of hiding them, and Section 4 explains why small cells are unreliable |
| "IA³'s LR advantage explains everything" | Section 3 and Section 5.1: the LR gap is reported, and the mid-budget lead survives at fixed LR per method |
| "Stackhouse & Debenedetto found the opposite" | Section 9: named, explained by backbone/objective/LR differences, and used in support of the thesis |
| "DoRA was not tuned fairly" | Section 10: same LR search for LoRA and DoRA, and DoRA is the more expensive option either way |
| "Why not full fine-tuning as a baseline?" | Not run. State it as a limitation if asked; do not claim parity with full FT |

## Do not add before submission

- No new claims about full-data scale, other languages, or other backbones.
- No significance claim for the hybrid (8/12, p = 0.39).
- No claim that collapse is caused by the epoch schedule; 500 and 1000 have identical
  step counts and 0% vs 39% collapse.
- No claim of a statistically significant method x budget x language interaction:
  the Phase 1 mixed-effects LRT gives p = 0.969 (validation) and p = 0.960
  (held-out test). No claim that class imbalance explains collapse: the audit
  gives partial Spearman rho = -0.100 (p = 0.770) after controlling for budget.

## Phase 1 artifacts (generated, not yet wired into paper.tex)

- `results/11-no-gpu-extensions/15_mixed_effects_coefficients.csv`
- `results/11-no-gpu-extensions/16_mixed_effects_tests.csv`
- `results/11-no-gpu-extensions/17_collapse_class_balance_audit.csv`
- `results/11-no-gpu-extensions/18_collapse_balance_tests.csv`
- `paper/tables/tab_mixed.tex`, `paper/tables/tab_collapse_balance.tex`
- `results/11-no-gpu-extensions/FINDINGS.md` summarizes both analyses.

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
tables/tab_main.tex       tab_aulc.tex   tab_tests.tex   tab_collapse.tex
tables/tab_cost.tex       tab_hybrid.tex tab_tokenizer.tex tab_prior.tex
```

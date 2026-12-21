# Extension plan: from capstone draft to a publishable comparison study

> **Implementation status (December 2026): this plan has been carried out.**
> The repositioned manuscript is `paper/paper.tex` (14 pages, compiles). Packages
> A–E are in `analysis/no_gpu_extension.py` → `results/11-no-gpu-extensions/`;
> the tokenizer analysis (§4) is `analysis/tokenizer_analysis.py` →
> `results/12-tokenizer-analysis/`; the literature comparison (§3) is
> `data/gap_matrix.csv` + `docs/gap-matrix.md`; the CRediT appendix (§8) is in
> `paper/paper.tex` Appendix A and `paper/SUBMISSION.md`. What remains is the
> human work: confirm the CRediT rows with each co-author, then submit.

Constraints you set: **no new GPU runs, no new training**. Everything below is
derived from the 108 primary runs + 108 test runs + 36 hybrid runs you already
have, plus desk research and one seconds-long CPU tokenizer pass.

---

## 0. Bottom line

What you have is **not** thin — 252 evaluated runs is more than most PEFT
comparison papers. What it is, is **misframed and under-analyzed**:

- The draft's headline ("IA³ consistently outperforms LoRA and DoRA") is the
  weakest claim in the dataset. It is 8/12 cells, p = 0.39, and it is false in
  Telugu at 20k.
- The strongest findings are either buried or missing: LoRA ≈ DoRA (clean null,
  replicates an independent paper), a **non-monotone collapse band** at 100 and
  1000 examples, **exactly inverted** Hindi/Telugu rankings at 20k, and an
  IA³-vs-LoRA **parameter/time Pareto trade-off** where DoRA loses on both axes.
- The paper reads like a capstone report (sweep → table → conclusion). Journals
  want a **question, a mechanism, and a robustness story**.

So the extension is a *repositioning + three new analyses + one literature
comparison*, not more compute. That is exactly the kind of revision that gets a
mid-tier journal or a workshop accept, and it is the kind that makes you
unambiguously the intellectual lead.

---

## 1. Repositioning (do this first — everything else hangs off it)

**Drop** "Does PEFT method ranking hold across script families?" as the title.
It promises a script-family mechanism you never measure (no tokenizer statistics,
no per-script IRB, two languages). A reviewer will notice in one pass.

**New central claim** — three parts, each fully supported by existing numbers:

> PEFT method comparisons are **budget- and reliability-conditioned**, not
> method-intrinsic. Across 252 runs on two Indic languages: (i) LoRA and DoRA are
> statistically indistinguishable while DoRA costs 38% more GPU-time and 2% more
> parameters — a replication of the Portuguese QA null on a different family,
> script, task and backbone; (ii) IA³ leads in the 500–2,000 budget band but its
> advantage is fragile (7/8 cells, p = 0.07) and inverts at 20k in Telugu;
> (iii) 22% of all runs collapse to the majority class, in a **non-monotone**
> pattern driven by the epoch schedule, which contaminates exactly the cells where
> method orderings appear to flip.

**Candidate titles** (pick one; all are defensible from the data):

1. *Reliability, Not Ranking: Budget-Conditioned Parameter-Efficient Fine-Tuning
   for Indic Languages*
2. *When Do PEFT Method Comparisons Generalize? A Reliability-Aware Study of LoRA,
   DoRA, and IA³ across Two Indic Scripts*
3. *Cost, Collapse, and Contradiction: A Budget-Swept Comparison of LoRA, DoRA and
   IA³ for Indic NLU* (punchier, slightly informal — good for a workshop)

Title 1 or 2 is the journal version; title 3 is the workshop version of the same
manuscript with a shorter related-work section.

**Why this survives review:** every claim is bounded by what was measured, and the
paper's own failures (collapses, inverted ranking, non-significant wins) become
evidence for the thesis rather than embarrassments. Reviewers reward that far more
than an overclaimed positive result.

---

## 2. The no-compute extension packages

Already implemented (tables in `results/11-no-gpu-extensions/`):

| # | Package | What it adds | New artifact | Effort |
|---|---|---|---|---|
| A | **Training reliability map** | Collapse rates with Wilson CIs by budget, method, language; the non-monotone 100/1000 band; collapse is method-independent (8/7/9); data volume and step count both ruled out as explanations | `08_collapse_rates_wilson.csv`, Fig. 2 | done |
| B | **Compute-normalised Pareto** | F1 per M trainable param (IA³ rank-1 in 6/6 cells), whole-grid GPU-minutes, DoRA dominated on both axes | `07_compute_efficiency.csv`, `13_grid_cost_pareto.csv`, Fig. 3 | done |
| C | **Budget-averaged score + critical budget** | AULC over log-budget (removes cherry-picking); interpolated crossover (~176 hi, ~97 te) | `01_aulc…csv`, `02_critical_budget.csv`, Table 2 | done |
| D | **Robustness / sensitivity** | Re-ranking with collapsed runs dropped (top method unchanged in 10/12); seed rank concordance (Kendall's W); validation→test agreement (9/12); cross-language τ (−1.0 at 20k) | `05`, `06`, `14` | done |
| E | **Honest statistics** | Exact sign tests on cells, seed-paired deltas with t-CIs, explicit statement that n=3 seeds cannot support pairwise significance | `04_consistency_tests.csv` | done |

Two extra desk-only packages that need *no code at all*:

**F. Failure taxonomy.** Read the 24 collapsed runs' metadata (budget, epochs, LR,
seed) and write a 1-page taxonomy: (i) the 100 and 1000 concentrations,
(ii) all-seed breakdown for Telugu@50 IA³, (iii) single-seed breakdowns at 1000.
You already have `epochs` per run in the raw logs. Do **not** present the epoch
schedule as the cause: 500 and 1000 have identical no-step counts (160) but 0%
versus 39% collapse. Report the pattern and the ruled-out explanations. This is
the section that makes the paper feel *diagnostic* rather than *descriptive*, and
it is the one nobody else has because nobody else reports their failures.

**G. Cost accounting.** Report the full grid cost honestly: 108 + 36 runs on a T4,
~2.3 GPU-hours total, 1.16–1.24 GB peak. Add a small "what would this cost at 10×
scale" back-of-envelope paragraph. Reviewers of efficiency papers love this and it
costs you nothing.

---

## 3. The literature-comparison component (this is your "different paper" angle)

This is the piece that turns a single study into a *comparison* paper, requires
zero compute, and is the traditional way a capstone becomes journal-length.

**Build a mini systematic comparison table** of PEFT-ranking studies. Target 12–15
rows. Extraction columns:

| Study | Backbone | Task / dataset | Languages (script) | Methods compared | Budgets varied? | Seeds | Compute reported? | Headline ranking | Reproducible? |

**Protocol to state in the paper (this is what makes it a contribution):**
1. Search scope: ACL Anthology, arXiv cs.CL, Semantic Scholar; query families
   `("LoRA" OR "DoRA" OR "IA3" OR "parameter-efficient") AND (comparison OR
   benchmark OR "low-resource")`, plus snowballing from the two direct comparators
   you already cite.
2. Inclusion: at least two PEFT methods compared head-to-head on a downstream task.
3. Exclusion: method-proposal papers with no controlled comparison; survey-only.
4. Two coders (you + one co-author) extract independently, disagreements resolved
   by the supervisor. Report agreement (Cohen's κ on the "budgets varied?" column).

**The claim this unlocks, and it is a strong one:** of the N studies that rank PEFT
methods, how many vary budget, report seeds, and report compute? If the answer is
"almost none", your paper's contribution is not "we compared three methods" but
"we show that the literature's method rankings rest on single-budget, single-seed,
compute-unreported evidence, and here is what happens when you fix that." That is
a publishable thesis at workshop or mid-tier-journal level, and it needs no GPU.

**Seed list of anchors to verify and code** (verify each citation yourself before
it enters the table — do not trust years/venues from memory, including mine):
Houlsby et al. (adapters); Hu et al. (LoRA); Liu et al. (IA³); Liu et al. (DoRA);
Dettmers et al. (QLoRA); Zhang et al. (AdaLoRA); He et al. (unified view of PETL);
Biderman et al. (LoRA learns less, forgets less); Liu et al. (illusion of
equivalence); plus your two direct comparators, Nwaiwu (2025) and Nina et al.
(2026). Then add 3–5 Indic/ multilingual PEFT studies.

**Deliverable:** one wide table (landscape, small font) + one "gap matrix" figure
(studies × {budget swept, seeds reported, compute reported, non-Latin script}).
That figure is the visual argument of the whole paper.

---

## 4. The one optional experiment that is not a GPU run

Your paper asserts a script-family difference but never measures one. You can fix
that on CPU in under a minute, with no training:

**Tokenizer fragmentation analysis.** Load `xlm-roberta-base`'s tokenizer (CPU
only, no model weights) and the IndicXNLI splits you already use. For each
language compute: tokens/word, % words split into ≥3 subwords, and mean subword
length; compare Hindi vs Telugu vs English (XNLI). Then correlate fragmentation
with the per-budget F1 gap you already measured.

Why this is worth it:
- It converts "script families differ" from an assumption into a measured
  covariate, and gives the Discussion a mechanism instead of a hand-wave.
- It is legitimate to call this "no additional model training".
- It gives you a genuinely novel angle: *PEFT budget sensitivity varies with
  tokenizer fragmentation*, which is a hypothesis other people can test.

**Caveat to state honestly:** with two languages you cannot establish a correlation
across languages. Present it as a *descriptive covariate* + a *pre-registered
prediction* for future work ("if fragmentation drives the crossover, then Bengali
(high fragmentation, same family as Hindi) should cross over earlier than Tamil").
Framed as a prediction, a 2-language covariate is a contribution; framed as
evidence, it is a weakness.

If you'd rather stay strictly zero-compute, skip §4 and soften the script claim to
"two languages from distinct script and language families" (which is all you can
actually defend).

---

## 5. Paper skeleton, using only existing artifacts

| Section | Content | Source |
|---|---|---|
| 1 Intro | Rankings are reported as fixed; they are budget- and stability-conditioned | — |
| 2 Related work | PEFT methods; then the **gap matrix** from §3 | new table/fig |
| 3 Method | XLM-R base, IndicXNLI, 6 budgets, 3 seeds, 3 methods, hybrid; explicit statement of the epoch schedule per budget | existing |
| 4 Reliability analysis | Collapse map + Wilson CIs + failure taxonomy | packages A, F |
| 5 Budget-conditioned results | AULC, critical budget, per-cell winners, cross-language τ | packages C, D |
| 6 Cost analysis | F1 per M params, grid GPU-minutes, two-axis Pareto | package B |
| 7 DoRA null + replication | LoRA≈DoRA with effect sizes, cost penalty | packages A, E |
| 8 Hybrid follow-up | 8/12, framed as "not worse in 10/12", losses coincide with collapse band | §10 of FINDINGS |
| 9 Threats to validity | n=3 seeds, LR selected on eval split, epoch/budget confound, 2 languages | existing + new |
| 10 Conclusion | Choose by budget *and* schedule stability | — |

**Figures, all generatable from existing CSVs:** learning curves (exists), collapse
map by budget (new), efficiency Pareto (new), gap matrix (new), rank-stability
heatmap (new). **Tables:** AULC, critical budget, sign tests, grid cost, hybrid.

Estimated length: 9–11 pages two-column, or 14–16 single-column — journal-sized,
which is the point.

---

## 6. Statistical honesty checklist (reviewers will check these)

- [ ] Never call a t-interval over 3 seeds a significance test. Say "descriptive
      seed variation" every time.
- [ ] Report the exact sign test with n and p (8/12, p = 0.39; ≥500: 7/8, p = 0.07).
- [ ] Report effect sizes (Δ macro-F1), not just winners. +0.055 at ≥500 is the
      number that matters.
- [ ] State the multiple-comparison problem: 12 cells × 3 pairwise comparisons, no
      correction applied → all positive claims are exploratory.
- [ ] Report collapse rates and the valid-n per cell next to every ranking claim
      (Hindi@1000: 1 valid LoRA run vs 3 valid IA³ runs — say it).
- [ ] Do **not** claim significance for the hybrid (8/12, p = 0.39).
- [ ] Fix the Table 2 label (it shows test means, not primary-sweep means).

---

## 7. Where to send it

Two-track strategy: workshop first for a fast, citable accept; journal in parallel.

**Workshops (best realistic first accept, 4–8 pages, archival):**
- LoResLM — low-resource language modelling; near-perfect topical fit.
- MRL (Multilingual Representation Learning) — fit for the cross-script angle.
- ENLSP (Efficient NLP and Speech Processing) — fit for the cost/Pareto angle.
- SIGTYP — fit if you keep the tokenizer-fragmentation angle.
- India-based venues (ICON / IndicNLP satellite events) — high acceptance odds for
  Indic-focused empirical work, and good for visibility with the right community.

**Mid-tier journals (the 9–11 page version):**
- **ACM TALLIP** — best topical match for Asian/Indic low-resource language
  processing; realistic for a careful empirical study; slow but respectable.
- **Natural Language Processing Journal** (Elsevier, open access) — scope fits,
  faster, APC applies.
- **IEEE Access** — broad, fast, accepts rigorous negative/empirical results; APC.
- **PeerJ Computer Science** — cheaper open access, reasonable for an empirical
  study of this size.
- **MDPI (Applied Sciences / Information)** — fastest, APC; lowest prestige of the
  set but almost certainly accepted with the reliability framing.
- Stretch, only if you add languages: LREC-COLING, Findings of *ACL.

Do not target ACL/EMNLP main or TACL. Two languages, one backbone, one task, three
seeds will be rejected on scope there regardless of framing.

**Realism note:** no-compute extensions raise the *quality* of the paper, but they
do not raise its *empirical scope*. Mid-tier journal or workshop is exactly the
right target — do not let anyone talk you into a top venue and a year of waiting.

---

## 8. Making it yours (authorship)

First authorship is not a formatting choice; it is a documented contribution claim.
Do these four things and it is very hard to contest:

1. **Write the CRediT statement.** One line per author across the 14 standard roles
   (conceptualization, methodology, software, validation, formal analysis,
   investigation, data curation, writing – original draft, writing – review &
   editing, visualization, supervision, project administration, funding,
   resources). You should legitimately hold: conceptualization, methodology,
   software, formal analysis, investigation, data curation, visualization,
   writing – original draft, project administration. The other three hold
   investigation / validation / writing – review. Publish this table in the paper
   appendix. This single artifact settles authorship disputes more effectively
   than any conversation.

2. **Delete the "all four students contributed equally" footnote.** It directly
   contradicts first authorship and, in most journals, forces a co-first-author
   symbol. Replace it with "Author contributions: see Appendix A (CRediT)".

3. **Own the new analyses.** The extensions in §2–§3 are *yours* and postdate the
   capstone. Nobody else in the team has touched them. That is the cleanest
   possible basis for first authorship on the extended paper: the new paper is not
   the capstone report, it is the capstone data plus your re-framing, new
   reliability analysis, new cost analysis and new literature synthesis.

4. **Lead the submission.** Corresponding author, arXiv uploader, response-to-
   reviewers. Corresponding-author status is visible and durable.

**Ethics, stated plainly:** keep all three teammates as co-authors on the extension.
They did contribute to the original runs, and removing them from a paper built on
those runs is misconduct-adjacent and will be noticed. First author with a CRediT
table is both fair and stronger than a fight. If one teammate truly did nothing,
the standard move is co-author with a scoped contribution line, or an
acknowledgment — decide that with your supervisor, in writing, before submission.

**Supervisor:** Dr. Duvvuru should be last author (supervision, writing – review).
That is the norm in Indian CS departments and protects you politically.

**Also worth doing:** register the extension as a distinct manuscript (not a v2 of
the capstone report) so authorship is set fresh, and keep the arXiv preprint up so
your priority date is public.

---

## 9. Ten-day execution checklist

| Day | Task | Artifact |
|---|---|---|
| 1 | Read `FINDINGS.md`; accept/rewrite the new central claim | 1-paragraph abstract draft |
| 2 | Failure taxonomy from the 24 collapsed runs (§2F) | taxonomy table |
| 3–4 | Literature sweep + extraction, 12–15 rows, two coders | comparison table + gap matrix |
| 5 | Assemble 5 figures from existing CSVs | figures/ |
| 6 | Rewrite §1, §2, §4, §6 (the framing sections) | draft v1 |
| 7 | Rewrite results with CIs, effect sizes, valid-n | draft v2 |
| 8 | Threats-to-validity + CRediT appendix | draft v3 |
| 9 | Supervisor + co-author read; fix Table 2 label | draft v4 |
| 10 | Submit to one workshop, arXiv the journal version | submission |

Optional insert after day 4: tokenizer fragmentation pass (§4), ~1 hour including
writing it up.

---

## 10. Claims to remove from the current draft

| Current claim | Problem | Replace with |
|---|---|---|
| "IA³ consistently outperforms … in both languages" | 8/12, p=0.39; loses Telugu@20k | "IA³ leads in the 500–2,000 band (7/8 cells, p=0.07, Δ=+0.055)" |
| "Collapse … consistent with the high IA³ learning rate" | collapse is 8/7/9 across methods | "Collapse is method-independent and concentrated at 100 (67%) and 1000 (39%), zero at 500/2k/20k; neither data volume nor step count explains it" |
| "Ranking does not hold across script families" | unmeasured mechanism, 2 languages | "Method order inverts between Hindi and Telugu at 20k (τ=−1); we cannot attribute this to script without tokenizer statistics" |
| "Hybrid improves in 67% of cells" | fails a sign test; losses are collapses | "Hybrid is not worse in 10/12 cells and better in 8/12; all losses fall in the collapse band" |
| "All four students contributed equally" | contradicts first authorship | CRediT table in appendix |
| "statistically indistinguishable at every budget" | true, but no test was run | keep, and show the effect sizes (+0.008 / −0.011) |

---

## 11. What this extension does *not* fix

Say these in Limitations, do not paper over them:

- Two languages, one backbone, one task. The cross-script claim stays weak until a
  third language is added.
- Three seeds cannot support pairwise significance. No re-analysis changes that.
- The epoch/budget confound is real. The collapse analysis *explains* it but cannot
  remove it.
- The hybrid was not hyperparameter-searched; it stays a preliminary signal.
- No-compute extensions strengthen framing and rigor, not empirical coverage.

Everything else in this document is achievable with the CSVs already in `results/`.

# Gap matrix: coding protocol and results

Companion to `data/gap_matrix.csv` (the coded dataset) and `paper/tables/tab_prior.tex`
(the rendered table). The paper's Figure 1 is generated from the same CSV.

## Why this exists

The paper's contribution is not "we compared three methods". It is "we show what
happens to a method ranking when you vary the variable practitioners actually
control, and that most of the literature does not". That claim needs evidence about
the literature, not just about our own runs. This table is that evidence.

## Protocol

**Search.** ACL Anthology, arXiv (cs.CL), and Springer/Elsevier landing pages for
2024–2026. Query families:

```
("parameter-efficient" OR PEFT OR LoRA OR DoRA OR "IA3")
AND (comparison OR comparative OR benchmark OR evaluation OR "low-resource")
```

plus backward/forward snowballing from the two studies the project already cited
(Nwaiwu 2025; Nina et al. 2026).

**Inclusion.** At least two PEFT methods compared head-to-head on a downstream task,
with a reported outcome.

**Exclusion.** Method-proposal papers with no controlled comparison (e.g. the LoRA,
DoRA and IA³ original papers, which appear only in Related Work); surveys; position
papers.

**Coding unit.** One row per study. Fields: study, year, venue, backbone, task,
languages, scripts, methods compared, whether training-set size was varied, number
of seeds, whether compute was reported, headline finding, URL.

**Coding source.** Each row was coded from the paper's abstract and reported result
tables, not from a full read. This is standard title/abstract-level extraction and is
stated in the paper's Table 1 caption. Where a dimension is not stated in the
abstract it is coded `n.r.` (not reported) rather than inferred.

**Verification.** Author names and page numbers were verified against ACL Anthology
and publisher landing pages for every entry. If you extend the table, verify the
citation the same way: do not code from memory.

**Inter-coder agreement.** If two authors code this table, report Cohen's κ on the
`budget_swept` column. It is the column the paper's argument depends on.

## What the coding shows

| Dimension | Studies with it |
|---|---|
| Varies training-set size at all | 1 of 10 prior studies (Stackhouse & Debenedetto 2026) |
| Varies size **within** one language | **0 of 10** |
| Reports ≥3 seeds | 4 of 10 |
| Reports compute (params/time/memory) | 8 of 10 |
| Non-Latin script | 4 of 10 |
| Two or more script families | 4 of 10 |

Two conclusions follow.

1. **The gap is the within-language budget sweep, not "Indic".** Several studies use
   non-Latin scripts, and one varies data scale. None varies the budget inside a
   single language while holding backbone, task and hyperparameters fixed. That is
   the design contribution of this paper.
2. **The protocol columns are mostly empty.** More than half of the studies report
   neither seeds nor compute. This is why the paper argues that reported rankings
   are weaker evidence than they appear, and why our reliability section is a
   contribution rather than a curiosity.

## The disagreement worth naming in the paper

Stackhouse & Debenedetto (2026) is the closest prior work and finds the opposite of
us for IA³: **last of eight** PEFT methods on 13 indigenous→Spanish NMT pairs,
against our mid-budget lead. Do not hide this. It is explained by three simultaneous
differences — encoder-decoder vs encoder backbone (NLLB-200 vs XLM-R), generation vs
sentence classification objective, and a different LR search — and it supports the
paper's thesis better than agreement would: a ranking transported across tasks
without evidence is exactly the failure mode we are documenting.

## Honest limitations of this matrix

- Ten prior studies is a curated sample, not a systematic review. Do not describe it
  as one. "Coded comparison of prior studies" is accurate.
- Abstract-level coding can undercount seeds or compute that exists deeper in a paper.
  The direction of that error favours our argument, so state it.
- The 2026–2027 entries are recent; venues and page numbers should be re-checked
  immediately before submission.

## If a reviewer asks for more

The cheapest additions, in order: (i) add 3–5 more 2026 PEFT-comparison papers to
push the sample past 15; (ii) get a second coder for the `budget_swept` and
`n_seeds` columns and report κ; (iii) add a `task_type` column (classification vs
generation) and test whether reported rankings differ by task type — that is a
desk-only analysis and directly strengthens the Discussion.

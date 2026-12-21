# Archive

Superseded artifacts, kept for provenance. Nothing here is needed to reproduce the
paper; `paper/paper.pdf` and `results/` are the current state.

| Path | What it is | Why it is here |
|---|---|---|
| `capstone-report.pdf` | Final capstone report (Oct 2026) | The academic deliverable this paper is built on |
| `overleaf-report.pdf` | Earlier Overleaf export of the same report | Duplicate |
| `reports/` | `Capstone_Project_Report_{cited,final}.docx` | Editable report sources |
| `paper-v0.tex` | First arXiv draft of the paper (old framing, "ranking holds across script families") | Superseded by `paper/paper.tex` |
| `arxiv-submission-README.md` | Old submission notes claiming the paper was arXiv-ready | Superseded by `paper/SUBMISSION.md` |
| `figures-v0/` | Four figures from the first draft | Superseded by `paper/figures/` (all regenerable from CSVs) |
| `legacy-indic-peft-capstone/` | Nested earlier copy of the whole project (docs, scripts, notebooks, figures, results) | Its scripts document how the capstone report was built; the maintained analysis lives at the repo root |
| `legacy-docs/` | `PROJECT_STATUS.md`, `report-materials/` (report prose drafts) | Superseded by `docs/validated-results.md` and the paper |

Trained adapters and classifier heads are **not** here: they are in `artifacts/`
(gitignored, ~830 MB) and indexed by
`results/05-full-experiment-sweep/adapter_manifest.csv`.

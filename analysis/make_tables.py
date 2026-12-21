"""
Generate paper/tables/*.tex from the CSV results.

Every table in the manuscript is produced here, so no number in the paper is
typed by hand. Re-run after any change to the analysis.

Usage: python3 analysis/make_tables.py
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
EXT = RES / "11-no-gpu-extensions"
TOK = RES / "12-tokenizer-analysis"
OUT = ROOT / "paper" / "tables"
OUT.mkdir(parents=True, exist_ok=True)

LANGS = {"hi": "Hindi", "te": "Telugu"}
METHODS = ["lora", "dora", "ia3"]
MLAB = {"lora": "LoRA", "dora": "DoRA", "ia3": r"\ia"}
BUDGETS = [50, 100, 500, 1000, 2000, 20000]


def bfmt(b):
    return f"{b//1000}k" if b >= 1000 else str(b)


def esc(s):
    s = str(s)
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"),
                 ("_", r"\_"), ("#", r"\#"), ("$", r"\$")]:
        s = s.replace(a, b)
    return s


def write(name, body):
    (OUT / name).write_text(body)
    print(f"  wrote paper/tables/{name}")


summary = pd.read_csv(RES / "06-results-analysis" / "summary_with_ci.csv")
ranks = pd.read_csv(RES / "06-results-analysis" / "ranking_table.csv")
aulc = pd.read_csv(EXT / "01_aulc_by_method_language.csv")
crit = pd.read_csv(EXT / "02_critical_budget.csv")
tests = pd.read_csv(EXT / "04_consistency_tests.csv")
collapse = pd.read_csv(EXT / "08_collapse_rates_wilson.csv")
cost = pd.read_csv(EXT / "13_grid_cost_pareto.csv")
eff = pd.read_csv(EXT / "07_compute_efficiency.csv")
hyb = pd.read_csv(EXT / "09_hybrid_vs_best_single_test.csv")
tok = pd.read_csv(TOK / "tokenizer_stats.csv")
priors = pd.read_csv(ROOT / "data" / "gap_matrix.csv")
mixed = pd.read_csv(EXT / "15_mixed_effects_coefficients.csv")
mixed_tests = pd.read_csv(EXT / "16_mixed_effects_tests.csv")
balance = pd.read_csv(EXT / "17_collapse_class_balance_audit.csv")

# ------------------------------------------------------------------ tab:main
rows = []
for lang in ["hi", "te"]:
    for b in BUDGETS:
        cells = []
        best = ranks[(ranks.language == lang) & (ranks.budget == b)][METHODS].max(axis=1).iloc[0]
        for m in METHODS:
            r = summary[(summary.language == lang) & (summary.budget == b) & (summary["method"] == m)].iloc[0]
            mean = f"{r['f1_mean']:.3f}"
            if abs(r["f1_mean"] - best) < 1e-12:
                mean = r"\textbf{" + mean + "}"
            cells.append(f"{mean}\\,\\scriptsize({r['f1_ci95'] / 2:.3f})")
        rows.append(f"{LANGS[lang]} & {bfmt(b)} & " + " & ".join(cells) + r" \\")
write("tab_main.tex", "\n".join([
    r"\begin{tabular}{llccc}",
    r"\toprule",
    r"Language & Budget & LoRA & DoRA & \ia \\",
    r"\midrule",
    *rows[:6],
    r"\midrule",
    *rows[6:],
    r"\bottomrule",
    r"\end{tabular}",
]))

# ------------------------------------------------------------------ tab:aulc
rows = []
for lang in ["hi", "te"]:
    for m in METHODS:
        r = aulc[(aulc.language == lang) & (aulc["method"] == m)].iloc[0]
        rows.append(f"{LANGS[lang]} & {MLAB[m]} & {r['aulc_overall']:.3f} & "
                    f"{r['aulc_low_budget_50_1000']:.3f} & {r['aulc_high_budget_1000_20000']:.3f} \\\\")
write("tab_aulc.tex", "\n".join([
    r"\begin{tabular}{llccc}",
    r"\toprule",
    r"Language & Method & AULC & AULC (50--1k) & AULC (1k--20k) \\",
    r"\midrule",
    *rows[:3], r"\midrule", *rows[3:],
    r"\bottomrule",
    r"\end{tabular}",
]))

# ----------------------------------------------------------------- tab:tests
sel = tests[(tests.comparison.isin(["ia3_vs_best_baseline", "lora_minus_dora"])) |
            (tests.comparison == "ia3_minus_lora")]
rows = []
for r in sel.itertuples():
    comp = {"ia3_vs_best_baseline": r"\ia{} vs best baseline",
            "lora_minus_dora": r"LoRA $-$ DoRA",
            "ia3_minus_lora": r"\ia{} $-$ LoRA"}[r.comparison]
    sub = {"all_cells": "all 12 cells", "budget_ge_500": r"budget $\ge$ 500",
           "paired_seed_hi": "seed-paired, Hindi", "paired_seed_te": "seed-paired, Telugu"}.get(r.subset, r.subset)
    p = "--" if pd.isna(r.sign_test_p) else f"{r.sign_test_p:.3f}"
    rows.append(f"{comp} & {sub} & {r.wins}/{r.cells} & {p} & {r.mean_delta_f1:+.3f} \\\\")
write("tab_tests.tex", "\n".join([
    r"\begin{tabular}{llccc}",
    r"\toprule",
    r"Comparison & Scope & Wins & $p$ (sign test) & Mean $\Delta$ macro-F1 \\",
    r"\midrule",
    *rows,
    r"\bottomrule",
    r"\end{tabular}",
]))

# --------------------------------------------------------------- tab:collapse
order = ["all"] + [f"method={m}" for m in METHODS] + [f"budget={b}" for b in BUDGETS]
nice = {"all": "All runs", "method=lora": "LoRA", "method=dora": "DoRA", "method=ia3": r"\ia"}
rows = []
for scope in order:
    r = collapse[collapse.scope == scope].iloc[0]
    label = nice[scope] if scope in nice else "Budget " + bfmt(int(scope.split("=")[1]))
    rows.append(f"{label} & {int(r.collapsed)}/{int(r.runs)} & {r.rate*100:.1f}\\% & "
                f"[{r.wilson_lo*100:.1f}, {r.wilson_hi*100:.1f}] \\\\")
write("tab_collapse.tex", "\n".join([
    r"\begin{tabular}{lccc}",
    r"\toprule",
    r"Slice & Collapsed & Rate & Wilson 95\% CI \\",
    r"\midrule",
    *rows[:4], r"\midrule", *rows[4:],
    r"\bottomrule",
    r"\end{tabular}",
]))

# ------------------------------------------------------------------ tab:cost
BACKBONE = 278_000_000
at20 = eff[eff.budget == 20000].set_index(["language", "method"])
rows = []
for r in cost.sort_values("trainable_params").itertuples():
    pct = r.trainable_params / BACKBONE * 100
    f1pm = at20.loc[("hi", r.method), "f1_per_mparam"]
    f1pm_te = at20.loc[("te", r.method), "f1_per_mparam"]
    rows.append(f"{MLAB[r.method]} & {int(r.trainable_params):,} & {pct:.2f}\\% & "
                f"{r.grid_gpu_minutes:.1f} & {r.peak_mem_gb:.2f} & {f1pm:.2f} & {f1pm_te:.2f} \\\\")
write("tab_cost.tex", "\n".join([
    r"\begin{tabular}{lcccccc}",
    r"\toprule",
    r"Method & Trainable params & \% of 278M & Grid GPU-min & Peak GB & F1/Mp (Hi) & F1/Mp (Te) \\",
    r"\midrule",
    *rows,
    r"\bottomrule",
    r"\end{tabular}",
]))

# ---------------------------------------------------------------- tab:hybrid
rows = []
for r in hyb.itertuples():
    res = r"win" if r.win else "loss"
    rows.append(f"{LANGS[r.language]} & {bfmt(r.budget)} & {r.best_single:.4f} & "
                f"{r.hybrid:.4f} & {r.delta:+.4f} & {res} \\\\")
write("tab_hybrid.tex", "\n".join([
    r"\begin{tabular}{llcccc}",
    r"\toprule",
    r"Language & Budget & Best single (test) & Hybrid (test) & $\Delta$ & Result \\",
    r"\midrule",
    *rows[:6], r"\midrule", *rows[6:],
    r"\bottomrule",
    r"\end{tabular}",
]))

# ------------------------------------------------------------------ tab:tok
t = tok.set_index("language")
fields = [
    ("examples", "NLI pairs analysed", "{:,.0f}"),
    ("whitespace_words", "Whitespace words", "{:,.0f}"),
    ("tokens_per_example_mean", "Tokens per example", "{:.2f}"),
    ("subwords_per_word_mean", "Subwords per word", "{:.2f}"),
    ("pct_words_split_ge2", "Words split into $\\geq$2 pieces (\\%)", "{:.1f}"),
    ("pct_words_split_ge3", "Words split into $\\geq$3 pieces (\\%)", "{:.1f}"),
    ("pct_single_char_pieces", "Single-character tokens (\\%)", "{:.1f}"),
    ("pct_examples_truncated_128", "Examples truncated at 128 (\\%)", "{:.2f}"),
]
rows = []
for key, label, fmt in fields:
    hi, te = t.loc["hi", key], t.loc["te", key]
    ratio = f"{te/hi:.2f}$\\times$" if hi else "--"
    rows.append(f"{label} & {fmt.format(hi)} & {fmt.format(te)} & {ratio} \\\\")
write("tab_tokenizer.tex", "\n".join([
    r"\begin{tabular}{lccc}",
    r"\toprule",
    r"Statistic & Hindi (Devanagari) & Telugu (Telugu) & Ratio \\",
    r"\midrule",
    *rows,
    r"\bottomrule",
    r"\end{tabular}",
]))

# ----------------------------------------------------------------- tab:prior
rows = []
for r in priors.itertuples():
    setup = f"{esc(r.backbone)}; {esc(r.task)}; {esc(r.languages)}"
    proto = []
    if not str(r.budget_swept).startswith("no"):
        proto.append("budget")
    if str(r.n_seeds) not in ("n.r.", "nan"):
        proto.append(f"seeds={esc(r.n_seeds)}")
    if r.compute_reported == "yes":
        proto.append("compute")
    proto = ", ".join(proto) if proto else "single setting"
    name = esc(r.study) + f" ({r.year})"
    rows.append(r"\begin{minipage}[t]{0.99\linewidth}\raggedright"
                f"\\textbf{{{name}}} --- \\textit{{{esc(r.venue)}}}. {setup}. "
                f"\\textbf{{Protocol:}} {proto}. {esc(r.headline)}."
                r"\end{minipage}\\[0.35em]")
write("tab_prior.tex", "\n".join(rows))

# --------------------------------------------------------------- tab:mixed
TERM_LABELS = {
    "Intercept": "Intercept (1k examples)",
    "C(method)[T.dora]": "DoRA vs LoRA",
    "C(method)[T.ia3]": r"\ia{} vs LoRA",
    "C(language)[T.te]": "Telugu vs Hindi",
    "C(method)[T.dora]:C(language)[T.te]": r"DoRA $\times$ Telugu",
    "C(method)[T.ia3]:C(language)[T.te]": r"\ia{} $\times$ Telugu",
    "log2_budget_c": r"$\log_2(\mathrm{budget}/1000)$",
    "C(method)[T.dora]:log2_budget_c": r"DoRA $\times$ log-budget",
    "C(method)[T.ia3]:log2_budget_c": r"\ia{} $\times$ log-budget",
    "C(language)[T.te]:log2_budget_c": r"Telugu $\times$ log-budget",
    "C(method)[T.dora]:C(language)[T.te]:log2_budget_c": r"DoRA $\times$ Telugu $\times$ log-budget",
    "C(method)[T.ia3]:C(language)[T.te]:log2_budget_c": r"\ia{} $\times$ Telugu $\times$ log-budget",
}


def pfmt(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def cell(split, term, col):
    r = mixed[(mixed.split == split) & (mixed.term == term)].iloc[0]
    return r[col]


MAIN = ["Intercept", "C(method)[T.dora]", "C(method)[T.ia3]",
        "C(language)[T.te]", "log2_budget_c"]
TWO_WAY = [
    "C(method)[T.dora]:C(language)[T.te]",
    "C(method)[T.ia3]:C(language)[T.te]",
    "C(method)[T.dora]:log2_budget_c",
    "C(method)[T.ia3]:log2_budget_c",
    "C(language)[T.te]:log2_budget_c",
]
THREE_WAY = [
    "C(method)[T.dora]:C(language)[T.te]:log2_budget_c",
    "C(method)[T.ia3]:C(language)[T.te]:log2_budget_c",
]

def mixed_row(term):
    label = TERM_LABELS.get(term, esc(term))
    vc = cell("validation", term, "coef")
    vp = cell("validation", term, "p_value")
    tc = cell("test", term, "coef")
    tp = cell("test", term, "p_value")
    return f"{label} & {vc:.3f} & {pfmt(vp)} & {tc:.3f} & {pfmt(tp)} \\\\"


def joint(split):
    r = mixed_tests[(mixed_tests.split == split) &
                    (mixed_tests.model == "MixedLM, (1|seed)")].iloc[0]
    return f"$\\chi^2={r['statistic']:.3f}$, df={int(r['df1'])}, $p={r['p_value']:.3f}$"


write("tab_mixed.tex", "\n".join([
    r"\begin{tabular}{lcccc}",
    r"\toprule",
    r"Term (reference: LoRA, Hindi) & \multicolumn{2}{c}{Validation} & \multicolumn{2}{c}{Held-out test} \\",
    r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
    r" & Coef. & $p$ & Coef. & $p$ \\",
    r"\midrule",
    *[mixed_row(t) for t in MAIN],
    r"\midrule",
    *[mixed_row(t) for t in TWO_WAY],
    r"\midrule",
    *[mixed_row(t) for t in THREE_WAY],
    r"\midrule",
    r"Three-way block (LRT) & \multicolumn{4}{l}{" + joint("validation") + r" (validation); " + joint("test") + r" (test)}\\",
    r"\bottomrule",
    r"\end{tabular}",
]))

# ---------------------------------------------------- tab:collapse balance
rows = []
for lang in ["hi", "te"]:
    for r in balance[balance.language == lang].itertuples():
        counts = f"{int(r.label0)}/{int(r.label1)}/{int(r.label2)}"
        rows.append(f"{LANGS[lang]} & {bfmt(r.budget)} & {counts} & {r.min_class_share:.3f} & "
                    f"{r.max_dev_from_one_third * 100:.2f} & {int(r.collapsed_runs)}/{int(r.runs)} & "
                    f"{r.collapse_rate * 100:.1f}\\% \\\\")
write("tab_collapse_balance.tex", "\n".join([
    r"\begin{tabular}{llccccc}",
    r"\toprule",
    r"Language & Budget & Labels (0/1/2) & Min share & Max dev. (pp) & Collapsed & Rate \\",
    r"\midrule",
    *rows[:6], r"\midrule", *rows[6:],
    r"\bottomrule",
    r"\end{tabular}",
]))

print("done")

"""
Generate paper/tables/*.tex from the CSV results.

Every table in the manuscript is produced here, so no number in the paper is
typed by hand. Re-run after any change to the analysis.

Inputs:
  results/05-full-experiment-sweep/, results/07-test-set-evaluation/,
  results/08-hybrid-ia3-lora/, results/09-hybrid-test-eval/ (primary hi/te)
  results/11-no-gpu-extensions/ (Phase 1 audit and primary mixed model)
  results/12-tokenizer-analysis/ (tokenizer stats, seven languages)
  results/13-phase2-extensions/ (seeds 5, AdaLoRA/VeRA baselines)
  results/14-new-languages/ (Phase 3 ur/bn/ta and hu HuRTE)
  results/15-paper-v2/ (five-language summaries and mixed models)

Usage: python3 analysis/make_tables.py
"""

from pathlib import Path
import re

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
EXT = RES / "11-no-gpu-extensions"
TOK = RES / "12-tokenizer-analysis"
P2 = RES / "13-phase2-extensions"
P3 = RES / "14-new-languages"
P4 = RES / "15-paper-v2"
OUT = ROOT / "paper" / "tables"
OUT.mkdir(parents=True, exist_ok=True)

LANGS = {"hi": "Hindi", "te": "Telugu", "ur": "Urdu", "bn": "Bengali", "ta": "Tamil"}
LANG_ORDER = ["hi", "te", "ur", "bn", "ta"]
METHODS = ["lora", "dora", "ia3"]
MLAB = {"lora": "LoRA", "dora": "DoRA", "ia3": r"\ia{}"}
BUDGETS = [50, 100, 500, 1000, 2000, 20000]


def bfmt(b):
    return f"{b//1000}k" if b >= 1000 else str(b)


def esc(s):
    s = str(s)
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"),
                 ("_", r"\_"), ("#", r"\#"), ("$", r"\$")]:
        s = s.replace(a, b)
    return s


def pfmt(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def write(name, body):
    (OUT / name).write_text(body)
    print(f"  wrote paper/tables/{name}")


cell = pd.read_csv(P4 / "01_5lang_cell_summary.csv")
aulc = pd.read_csv(P4 / "02_5lang_aulc.csv")
collapse = pd.read_csv(P4 / "04_5lang_collapse_rates.csv")
s5 = pd.read_csv(P2 / "01_seeds5_cell_summary.csv")
s5_rank = pd.read_csv(P2 / "02_seeds5_rank_stability.csv")
baseline = pd.read_csv(P2 / "04_baselines_cell_summary.csv")
baseline_cmp = pd.read_csv(P2 / "05_baselines_vs_primary.csv")
mixed = pd.read_csv(P4 / "14_mixed_5lang_coefficients.csv")
mixed_tests = pd.read_csv(P4 / "15_mixed_5lang_tests.csv")
band_coef = pd.read_csv(P4 / "16_mixed_5lang_bands_coefficients.csv")
band_tests = pd.read_csv(P4 / "17_mixed_5lang_bands_tests.csv")
band_contrasts = pd.read_csv(P4 / "18_mixed_5lang_band_contrasts.csv")
hu = pd.read_csv(P4 / "12_hu_cell_summary.csv")
cost = pd.read_csv(P4 / "11_5lang_costs.csv")
eff = pd.read_csv(P4 / "10_5lang_efficiency.csv")
hyb = pd.read_csv(EXT / "09_hybrid_vs_best_single_test.csv")
tok_hi = pd.read_csv(TOK / "tokenizer_stats.csv")
tok_p3 = pd.read_csv(TOK / "phase3_tokenizer_stats.csv")
priors = pd.read_csv(ROOT / "data" / "gap_matrix.csv")
balance = pd.read_csv(EXT / "17_collapse_class_balance_audit.csv")

# ------------------------------------------------------------------ tab:main
def cell_table(metric, ci_col):
    rows = []
    for li, lang in enumerate(LANG_ORDER):
        sub = cell[cell.language == lang]
        for b in BUDGETS:
            g = sub[sub.budget == b]
            best = g[metric].max()
            cells = []
            for m in METHODS:
                r = g[g["method"] == m].iloc[0]
                mean = f"{r[metric]:.3f}"
                if abs(r[metric] - best) < 1e-12:
                    mean = r"\textbf{" + mean + "}"
                cells.append(f"{mean}\\,{{\\scriptsize({r[ci_col]:.3f})}}")
            rows.append(f"{LANGS[lang]} & {bfmt(b)} & " + " & ".join(cells) + r" \\")
        if li < len(LANG_ORDER) - 1:
            rows.append(r"\midrule")
    return "\n".join([
        r"\begin{tabular}{llccc}",
        r"\toprule",
        r"Language & Budget & LoRA & DoRA & \ia \\",
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular}",
    ])


write("tab_main.tex", cell_table("val_f1_mean", "val_f1_ci95_halfwidth"))
write("tab_test.tex", cell_table("test_f1_mean", "test_f1_ci95_halfwidth"))

# ------------------------------------------------------------------ tab:aulc
rows = []
for li, lang in enumerate(LANG_ORDER):
    for m in METHODS:
        r = aulc[(aulc.language == lang) & (aulc["method"] == m)].iloc[0]
        rows.append(f"{LANGS[lang]} & {MLAB[m]} & {r['aulc_val']:.3f} & "
                    f"{r['aulc_low_val_50_1000']:.3f} & {r['aulc_high_val_1000_20000']:.3f} & "
                    f"{r['aulc_test']:.3f} \\\\")
    if li < len(LANG_ORDER) - 1:
        rows.append(r"\midrule")
write("tab_aulc.tex", "\n".join([
    r"\begin{tabular}{llcccc}",
    r"\toprule",
    r"Language & Method & AULC & AULC (50--1k) & AULC (1k--20k) & AULC (test) \\",
    r"\midrule",
    *rows,
    r"\bottomrule",
    r"\end{tabular}",
]))

# --------------------------------------------------------------- tab:collapse
rows = []
all_r = collapse[(collapse.scope_type == "all")].iloc[0]
rows.append(f"All runs & {int(all_r.collapsed)}/{int(all_r.runs)} & {all_r.rate*100:.1f}\\% & "
            f"[{all_r.wilson_lo*100:.1f}, {all_r.wilson_hi*100:.1f}] \\\\")
for m in METHODS:
    r = collapse[(collapse.scope_type == "method") & (collapse.scope == m)].iloc[0]
    rows.append(f"{MLAB[m]} & {int(r.collapsed)}/{int(r.runs)} & {r.rate*100:.1f}\\% & "
                f"[{r.wilson_lo*100:.1f}, {r.wilson_hi*100:.1f}] \\\\")
rows.append(r"\midrule")
for b in BUDGETS:
    r = collapse[(collapse.scope_type == "budget") & (collapse.scope == str(b))].iloc[0]
    rows.append(f"Budget {bfmt(b)} & {int(r.collapsed)}/{int(r.runs)} & {r.rate*100:.1f}\\% & "
                f"[{r.wilson_lo*100:.1f}, {r.wilson_hi*100:.1f}] \\\\")
rows.append(r"\midrule")
for lang in LANG_ORDER:
    r = collapse[(collapse.scope_type == "language") & (collapse.scope == lang)].iloc[0]
    rows.append(f"{LANGS[lang]} & {int(r.collapsed)}/{int(r.runs)} & {r.rate*100:.1f}\\% & "
                f"[{r.wilson_lo*100:.1f}, {r.wilson_hi*100:.1f}] \\\\")
write("tab_collapse.tex", "\n".join([
    r"\begin{tabular}{lccc}",
    r"\toprule",
    r"Slice & Collapsed & Rate & Wilson 95\% CI \\",
    r"\midrule",
    *rows,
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

# --------------------------------------------------------------- tab:seeds5
rows = []
for lang in ["hi", "te"]:
    for b in [100, 1000]:
        w = s5_rank[(s5_rank.scope == "within_cell_5seeds") &
                    (s5_rank.language == lang) & (s5_rank.budget == b)].iloc[0]["kendall_w_across_seeds"]
        cells = []
        for m in METHODS:
            r = s5[(s5.language == lang) & (s5.budget == b) & (s5["method"] == m)].iloc[0]
            cells.append(f"{r['val_f1_mean']:.3f} / {r['test_f1_mean']:.3f} ({int(r['val_collapsed'])})")
        rows.append(f"{LANGS[lang]} & {bfmt(b)} & " + " & ".join(cells) + f" & {w:.2f} \\\\")
write("tab_seeds5.tex", "\n".join([
    r"\begin{tabular}{llcccc}",
    r"\toprule",
    r"Language & Budget & LoRA (val/test) & DoRA (val/test) & \ia{} (val/test) & $W$ \\",
    r"\midrule",
    *rows[:2], r"\midrule", *rows[2:],
    r"\bottomrule",
    r"\end{tabular}",
]))

# ------------------------------------------------------------ tab:baselines
rows = []
for lang in ["hi", "te"]:
    for b in [500, 2000, 20000]:
        comp = baseline_cmp[(baseline_cmp.language == lang) & (baseline_cmp.budget == b)]
        best_m = comp[comp.source == "primary"].sort_values("val_f1_mean").iloc[-1]
        cells = []
        for m in ["adalora", "vera"]:
            r = baseline[(baseline.language == lang) & (baseline.budget == b) &
                         (baseline["method"] == m)].iloc[0]
            cells.append(f"{r['val_f1_mean']:.3f} / {r['test_f1_mean']:.3f} ({int(r['val_collapsed'])})")
        best_lab = MLAB[best_m["method"]]
        best_cell = f"{best_lab} {best_m['val_f1_mean']:.3f} / {best_m['test_f1_mean']:.3f}"
        rows.append(f"{LANGS[lang]} & {bfmt(b)} & " + " & ".join(cells) + f" & {best_cell} \\\\")
    if lang == "hi":
        rows.append(r"\midrule")
write("tab_baselines.tex", "\n".join([
    r"\begin{tabular}{llcccc}",
    r"\toprule",
    r"Language & Budget & AdaLoRA (val/test) & VeRA (val/test) & Best primary (val/test) \\",
    r"\midrule",
    *rows,
    r"\bottomrule",
    r"\end{tabular}",
]))

# --------------------------------------------------------------- tab:mixed
def mcoef(split, term, col):
    return mixed[(mixed.split == split) & (mixed.term == term)].iloc[0][col]


TERMS = [
    ("Intercept", "Intercept (Hindi, LoRA, 1k)"),
    ("C(method)[T.dora]", "DoRA vs LoRA"),
    ("C(method)[T.ia3]", r"\ia{} vs LoRA"),
    ("C(language)[T.te]", "Telugu vs Hindi"),
    ("C(language)[T.ur]", "Urdu vs Hindi"),
    ("C(language)[T.bn]", "Bengali vs Hindi"),
    ("C(language)[T.ta]", "Tamil vs Hindi"),
    ("log2_budget_c", r"$\log_2(\mathrm{budget}/1000)$"),
    ("C(method)[T.dora]:log2_budget_c", r"DoRA $\times$ log-budget"),
    ("C(method)[T.ia3]:log2_budget_c", r"\ia{} $\times$ log-budget"),
    ("C(language)[T.te]:log2_budget_c", r"Telugu $\times$ log-budget"),
    ("C(language)[T.ur]:log2_budget_c", r"Urdu $\times$ log-budget"),
    ("C(language)[T.bn]:log2_budget_c", r"Bengali $\times$ log-budget"),
    ("C(language)[T.ta]:log2_budget_c", r"Tamil $\times$ log-budget"),
]
rows = []
for term, label in TERMS:
    vc = mcoef("validation", term, "coef")
    vp = mcoef("validation", term, "p_value")
    tc = mcoef("test", term, "coef")
    tp = mcoef("test", term, "p_value")
    rows.append(f"{label} & {vc:.3f} & {pfmt(vp)} & {tc:.3f} & {pfmt(tp)} \\\\")


def joint_row(label, model_match, fmt):
    vr = mixed_tests[(mixed_tests.split == "validation") &
                     (mixed_tests.model.str.startswith(model_match))].iloc[0]
    tr = mixed_tests[(mixed_tests.split == "test") &
                     (mixed_tests.model.str.startswith(model_match))].iloc[0]
    return (f"{label} & \\multicolumn{{4}}{{l}}{{{fmt(vr, 'validation')}; "
            f"{fmt(tr, 'test')}.}} \\\\")


def fmt_lrt(r, name):
    tag = "Val" if name == "validation" else "Test"
    return (rf"{tag}: $\chi^2={r['statistic']:.3f}$, df={int(r['df1'])}, "
            rf"$p={r['p_value']:.3f}$")


def fmt_ols(r, name):
    return (rf"{name}: $F={r['statistic']:.3f}$ (df {int(r['df1'])}, "
            rf"{int(r['df2'])}), $p={r['p_value']:.3f}$")


rows.append(r"\midrule")
rows.append(joint_row("Three-way block (LRT)", "MixedLM", fmt_lrt))
rows.append(joint_row("OLS clustered sensitivity", "OLS", fmt_ols))
write("tab_mixed.tex", "\n".join([
    r"\begin{tabular}{lcccc}",
    r"\toprule",
    r"Term (reference: LoRA, Hindi) & \multicolumn{2}{c}{Validation} & \multicolumn{2}{c}{Held-out test} \\",
    r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
    r" & Coef. & $p$ & Coef. & $p$ \\",
    r"\midrule",
    *rows,
    r"\bottomrule",
    r"\end{tabular}",
]))

# ---------------------------------------------------------- tab:mixed full
def term_label(t):
    if t == "Intercept":
        return "Intercept"
    if t == "log2_budget_c":
        return r"$\log_2(\mathrm{budget}/1k)$"
    parts = []
    m = re.search(r"C\(method\)\[T\.(\w+)\]", t)
    lang = re.search(r"C\(language\)\[T\.(\w+)\]", t)
    if m:
        parts.append(MLAB[m.group(1)] if m.group(1) == "ia3" else
                     {"dora": "DoRA", "lora": "LoRA"}[m.group(1)])
    if lang:
        parts.append(LANGS[lang.group(1)])
    if "log2_budget_c" in t:
        parts.append("log-budget")
    return r" $\times$ ".join(parts)


rows = []
for term in mixed[mixed.split == "validation"]["term"]:
    vr = mixed[(mixed.split == "validation") & (mixed.term == term)].iloc[0]
    tr = mixed[(mixed.split == "test") & (mixed.term == term)].iloc[0]
    label = term_label(term)
    rows.append(f"{label} & {vr['coef']:.3f} ({vr['std_err']:.3f}) & {pfmt(vr['p_value'])} & "
                f"{tr['coef']:.3f} ({tr['std_err']:.3f}) & {pfmt(tr['p_value'])} \\\\")
write("tab_mixed_full.tex", "\n".join([
    r"\begin{tabular}{lcccc}",
    r"\toprule",
    r"Term & Validation coef. (SE) & $p$ & Test coef. (SE) & $p$ \\",
    r"\midrule",
    *rows,
    r"\bottomrule",
    r"\end{tabular}",
]))

# --------------------------------------------------------------- tab:bands
rows = []
for band, label in [("mid_500_2000", "500--2,000"), ("20k", "20,000")]:
    for split, slabel in [("validation", "Validation"), ("test", "Held-out test")]:
        ia = band_contrasts[(band_contrasts.split == split) & (band_contrasts.band == band) &
                            (band_contrasts.contrast == "ia3_minus_lora")].iloc[0]
        do = band_contrasts[(band_contrasts.split == split) & (band_contrasts.band == band) &
                            (band_contrasts.contrast == "dora_minus_lora")].iloc[0]
        bt = band_tests[(band_tests.split == split) & (band_tests.band == band)].iloc[0]
        rows.append(f"{label} & {slabel} & {ia['estimate']:+.3f} & {pfmt(ia['p_value'])} & "
                    f"{do['estimate']:+.3f} & {pfmt(do['p_value'])} & {pfmt(bt['p_value'])} \\\\")
    if band == "mid_500_2000":
        rows.append(r"\midrule")
write("tab_bands.tex", "\n".join([
    r"\begin{tabular}{llccccc}",
    r"\toprule",
    r"Band & Split & \multicolumn{2}{c}{\ia{} $-$ LoRA} & \multicolumn{2}{c}{DoRA $-$ LoRA} & Method $\times$ language \\",
    r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
    r" & & $\Delta$ & $p$ & $\Delta$ & $p$ & $p$ (LRT) \\",
    r"\midrule",
    *rows,
    r"\bottomrule",
    r"\end{tabular}",
]))

# ------------------------------------------------------------------ tab:hu
rows = []
for b in sorted(hu.budget.unique()):
    g = hu[hu.budget == b]
    best = g.val_f1_mean.max()
    cells = []
    for m in METHODS:
        r = g[g["method"] == m].iloc[0]
        mean = f"{r['val_f1_mean']:.3f}"
        if abs(r["val_f1_mean"] - best) < 1e-12:
            mean = r"\textbf{" + mean + "}"
        cells.append(f"{mean}\\,{{\\scriptsize({r['val_f1_ci95_halfwidth']:.3f})}}")
    rows.append(f"{bfmt(int(b))} & " + " & ".join(cells) + r" \\")
write("tab_hu.tex", "\n".join([
    r"\begin{tabular}{lccc}",
    r"\toprule",
    r"Budget & LoRA & DoRA & \ia \\",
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

# ------------------------------------------------------------------ tab:cost
rows = []
for r in cost.sort_values("trainable_params").itertuples():
    rows.append(f"{MLAB[r.method]} & {int(round(r.trainable_params)):,} & "
                f"{r.pct_of_backbone:.2f}\\% & {r.grid_gpu_minutes:.1f} & {r.peak_mem_gb:.2f} & "
                f"{r.f1_per_mparam_20k_mean:.2f} & {int(r.rank1_cells_budget_ge_500)}/{int(r.cells_budget_ge_500)} \\\\")
write("tab_cost.tex", "\n".join([
    r"\begin{tabular}{lcccccc}",
    r"\toprule",
    r"Method & Trainable params & \% of 278M & Grid GPU-min & Peak GB & F1/Mp (20k) & F1/Mp rank 1 \\",
    r"\midrule",
    *rows,
    r"\bottomrule",
    r"\end{tabular}",
]))

# ------------------------------------------------------------------ tab:tok
t = tok_hi.set_index("language")
t3 = tok_p3.set_index("language")
langs_tok = ["hi", "te", "ur", "bn", "ta", "hu"]
fields = [
    ("examples", "Pairs analysed", "{:,.0f}"),
    ("tokens_per_example_mean", "Tokens per example", "{:.2f}"),
    ("subwords_per_word_mean", "Subwords per word", "{:.2f}"),
    ("pct_words_split_ge2", r"Words split into $\geq$2 pieces (\%)", "{:.1f}"),
    ("pct_words_split_ge3", r"Words split into $\geq$3 pieces (\%)", "{:.1f}"),
    ("pct_single_char_pieces", "Single-character tokens (\\%)", "{:.1f}"),
    ("pct_examples_truncated_128", "Examples truncated at 128 (\\%)", "{:.2f}"),
]
rows = []
for key, label, fmt in fields:
    vals = []
    for lang in langs_tok:
        src = t if lang in t.index else t3
        vals.append(fmt.format(src.loc[lang, key]))
    rows.append(label + " & " + " & ".join(vals) + r" \\")
write("tab_tokenizer.tex", "\n".join([
    r"\begin{tabular}{lcccccc}",
    r"\toprule",
    r"Statistic & Hindi & Telugu & Urdu & Bengali & Tamil & Hungarian \\",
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

print("done")

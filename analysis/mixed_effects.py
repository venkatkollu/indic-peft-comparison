"""
Mixed-effects analysis of the PEFT runs.

Phase 1 model (primary Hindi/Telugu runs):

    macro-F1 ~ method * language * log2(budget) + (1 | seed)

with log2(budget) centred at 1,000 examples and LoRA / Hindi as the reference
levels. Fitted by maximum likelihood (POWELL). Outputs (results/11-no-gpu-extensions/):
  15_mixed_effects_coefficients.csv
  16_mixed_effects_tests.csv

Phase 4 additions (results/15-paper-v2/, files 14-20):
  * The same full factorial model on all five 3-way languages (hi, te, ur, bn, ta;
    270 validation + 270 held-out test runs), with a cluster-robust OLS
    sensitivity check.
  * Band-specific models with sum-to-zero method and language contrasts:
    mid-budget band (500-2,000) and 20k only. These quantify the non-monotone
    pattern that the linear-in-log-budget interaction cannot capture.
  * The five-seed Hindi/Telugu grid at budgets 100 and 1,000 (Phase 2 seeds 789
    and 1011 added to the primary seeds).

Usage: python3 analysis/mixed_effects.py
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "11-no-gpu-extensions"
OUT.mkdir(parents=True, exist_ok=True)

FULL = "y ~ C(method) * C(language) * log2_budget_c"
REDUCED = "y ~ (C(method) + C(language) + log2_budget_c) ** 2"
THREE_WAY = [
    "C(method)[T.dora]:C(language)[T.te]:log2_budget_c",
    "C(method)[T.ia3]:C(language)[T.te]:log2_budget_c",
]


def load_split(path, y_col):
    d = pd.read_csv(path)
    d = d.rename(columns={y_col: "y"})
    d["method"] = pd.Categorical(d["method"], categories=["lora", "dora", "ia3"])
    d["language"] = pd.Categorical(d["language"], categories=["hi", "te"])
    d["log2_budget_c"] = np.log2(d["budget"]) - np.log2(1000)
    assert len(d) == 108, (path, len(d))
    assert d["y"].notna().all()
    return d


def fit_mixed(d):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        full = smf.mixedlm(FULL, d, groups=d["seed"]).fit(
            reml=False, method="powell", maxiter=2000
        )
        reduced = smf.mixedlm(REDUCED, d, groups=d["seed"]).fit(
            reml=False, method="powell", maxiter=2000
        )
    assert full.converged and reduced.converged, "MixedLM did not converge"
    assert np.isfinite(full.llf) and np.isfinite(reduced.llf), "Non-finite log-likelihood"
    return full, reduced


def coef_rows(split_name, res):
    names = list(res.fe_params.index)
    rows = []
    for name in names:
        coef = float(res.fe_params[name])
        se = float(res.bse_fe[name])
        z = coef / se if se > 0 else np.nan
        p = float(2 * stats.norm.sf(abs(z))) if np.isfinite(z) else np.nan
        rows.append({
            "split": split_name,
            "term": name,
            "coef": coef,
            "std_err": se,
            "z": z,
            "p_value": p,
            "ci_low": coef - 1.959963985 * se,
            "ci_high": coef + 1.959963985 * se,
        })
    return rows


def test_row(split_name, full, reduced, d, model, term, statistic, df1, df2, p, note):
    var_re = float(full.cov_re.iloc[0, 0])
    var_res = float(full.scale)
    icc = var_re / (var_re + var_res) if (var_re + var_res) > 0 else np.nan
    return {
        "split": split_name,
        "model": model,
        "test": term,
        "statistic": statistic,
        "df1": df1,
        "df2": df2,
        "p_value": p,
        "n_obs": len(d),
        "n_groups": int(d["seed"].nunique()),
        "llf_full": float(full.llf),
        "llf_reduced": float(reduced.llf),
        "random_intercept_var": var_re,
        "residual_var": var_res,
        "icc": icc,
        "converged": bool(full.converged),
        "method": "MixedLM ML, POWELL",
        "note": note,
    }


def sensitivity_row(split_name, d):
    """OLS with seed fixed effects and cluster-robust SE by language x budget cell."""
    cell = d["language"].astype(str) + "_" + d["budget"].astype(str)
    ols = smf.ols(FULL + " + C(seed)", d).fit(
        cov_type="cluster", cov_kwds={"groups": cell}
    )
    ftest = ols.f_test(
        "C(method)[T.dora]:C(language)[T.te]:log2_budget_c = 0, "
        "C(method)[T.ia3]:C(language)[T.te]:log2_budget_c = 0"
    )
    return {
        "split": split_name,
        "model": "OLS + seed fixed effects, SE clustered by cell",
        "test": "method_x_language_x_log2_budget",
        "statistic": float(np.asarray(ftest.fvalue).squeeze()),
        "df1": int(ftest.df_num),
        "df2": int(ftest.df_denom),
        "p_value": float(np.asarray(ftest.pvalue).squeeze()),
        "n_obs": len(d),
        "n_groups": 12,
        "llf_full": np.nan,
        "llf_reduced": np.nan,
        "random_intercept_var": np.nan,
        "residual_var": np.nan,
        "icc": np.nan,
        "converged": True,
        "method": "OLS, F-test",
        "note": "sensitivity: seed as fixed effect, 12 cell clusters",
    }


prim = load_split(RES / "05-full-experiment-sweep" / "experiment_results.csv", "macro_f1")
test = load_split(RES / "07-test-set-evaluation" / "test_results.csv", "test_macro_f1")

# Primary collapsed definition: validation accuracy at the 1/3 majority baseline.
prim_valid = prim[~np.isclose(prim["accuracy"], 1 / 3, atol=0.001)].copy()

coefs, tests = [], []
for split_name, d in [
    ("validation", prim),
    ("test", test),
    ("validation_excluding_collapsed", prim_valid),
]:
    full, reduced = fit_mixed(d)
    coefs.extend(coef_rows(split_name, full))
    lr_stat = 2 * (full.llf - reduced.llf)
    lr_df = len(full.fe_params) - len(reduced.fe_params)
    lr_p = float(stats.chi2.sf(lr_stat, lr_df))
    tests.append(test_row(
        split_name, full, reduced, d, "MixedLM, (1|seed)",
        "method_x_language_x_log2_budget (LRT)",
        float(lr_stat), int(lr_df), np.nan, lr_p,
        "three-way interaction block: 2 coefficients; REML not used",
    ))
    # Individual three-way coefficient p-values are in the coefficient table.
    print(f"[{split_name}] 3-way LRT chi2={lr_stat:.3f}, df={lr_df}, p={lr_p:.3f}, "
          f"random-intercept var={float(full.cov_re.iloc[0, 0]):.3g}")

    if split_name in ("validation", "test"):
        tests.append(sensitivity_row(split_name, d))

pd.DataFrame(coefs).to_csv(OUT / "15_mixed_effects_coefficients.csv", index=False)
pd.DataFrame(tests).to_csv(OUT / "16_mixed_effects_tests.csv", index=False)

pd.set_option("display.width", 160)
print("\n=== fixed effects (validation) ===")
val = pd.DataFrame(coefs)
print(val[val.split == "validation"][
    ["term", "coef", "std_err", "z", "p_value"]
].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
print("\n=== tests ===")
print(pd.DataFrame(tests)[
    ["split", "model", "statistic", "df1", "df2", "p_value", "icc", "note"]
].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
print(f"\n[wrote] {OUT / '15_mixed_effects_coefficients.csv'}")
print(f"[wrote] {OUT / '16_mixed_effects_tests.csv'}")

# ============================================================================
# Phase 4: five-language models, band models, five-seed model
# ============================================================================
OUT4 = RES / "15-paper-v2"
OUT4.mkdir(parents=True, exist_ok=True)
FIVE_LANGS = ["hi", "te", "ur", "bn", "ta"]


def load_five(split_name):
    if split_name == "validation":
        parts = [pd.read_csv(RES / "05-full-experiment-sweep" / "experiment_results.csv")
                 .rename(columns={"macro_f1": "y"})]
        for lang in ["ur", "bn", "ta"]:
            parts.append(pd.read_csv(RES / "14-new-languages" / f"{lang}_validation_results.csv")
                         .rename(columns={"macro_f1": "y"}))
    else:
        parts = [pd.read_csv(RES / "07-test-set-evaluation" / "test_results.csv")
                 .rename(columns={"test_macro_f1": "y"})]
        for lang in ["ur", "bn", "ta"]:
            parts.append(pd.read_csv(RES / "14-new-languages" / f"{lang}_test_results.csv")
                         .rename(columns={"test_macro_f1": "y"}))
    d = pd.concat(parts, ignore_index=True)[["method", "language", "budget", "seed", "y"]]
    d["method"] = pd.Categorical(d["method"], categories=["lora", "dora", "ia3"])
    d["language"] = pd.Categorical(d["language"], categories=FIVE_LANGS)
    d["log2_budget_c"] = np.log2(d["budget"]) - np.log2(1000)
    assert len(d) == 270, (split_name, len(d))
    assert d["y"].notna().all()
    return d


def test_row_generic(split_name, full, reduced, d, model, term, statistic, df1, df2, p, note,
                     band=None):
    var_re = float(full.cov_re.iloc[0, 0])
    var_res = float(full.scale)
    icc = var_re / (var_re + var_res) if (var_re + var_res) > 0 else np.nan
    return {
        "split": split_name, "band": band or "", "model": model, "test": term,
        "statistic": float(statistic), "df1": int(df1), "df2": df2,
        "p_value": float(p), "n_obs": len(d), "n_groups": int(d["seed"].nunique()),
        "llf_full": float(full.llf), "llf_reduced": float(reduced.llf),
        "random_intercept_var": var_re, "residual_var": var_res, "icc": icc,
        "converged": bool(full.converged), "note": note,
    }


five_val = load_five("validation")
five_test = load_five("test")
five_coefs, five_tests = [], []
for split_name, d in [("validation", five_val), ("test", five_test)]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        full = smf.mixedlm(FULL, d, groups=d["seed"]).fit(reml=False, method="powell", maxiter=2000)
        reduced = smf.mixedlm(REDUCED, d, groups=d["seed"]).fit(reml=False, method="powell", maxiter=2000)
    assert full.converged and reduced.converged, f"5-lang MixedLM did not converge ({split_name})"
    five_coefs.extend(coef_rows(split_name, full))
    lr_stat = 2 * (full.llf - reduced.llf)
    lr_df = len(full.fe_params) - len(reduced.fe_params)
    lr_p = float(stats.chi2.sf(lr_stat, lr_df))
    five_tests.append(test_row_generic(
        split_name, full, reduced, d, "MixedLM, (1|seed)",
        "method_x_language_x_log2_budget (LRT)", lr_stat, lr_df, np.nan, lr_p,
        "five 3-way languages; three-way interaction block: 8 coefficients; REML not used",
    ))
    # OLS with seed fixed effects, SE clustered by language x budget cell (30 clusters)
    cell_id = d["language"].astype(str) + "_" + d["budget"].astype(str)
    ols = smf.ols(FULL + " + C(seed)", d).fit(cov_type="cluster", cov_kwds={"groups": cell_id})
    names = [f"C(method)[T.{m}]:C(language)[T.{lang}]:log2_budget_c"
             for m in ["dora", "ia3"] for lang in FIVE_LANGS[1:]]
    ftest = ols.f_test(" = 0, ".join(names) + " = 0")
    five_tests.append({
        "split": split_name, "model": "OLS + seed fixed effects, SE clustered by cell",
        "test": "method_x_language_x_log2_budget",
        "statistic": float(np.asarray(ftest.fvalue).squeeze()),
        "df1": int(ftest.df_num), "df2": int(ftest.df_denom),
        "p_value": float(np.asarray(ftest.pvalue).squeeze()),
        "n_obs": len(d), "n_groups": 30, "llf_full": np.nan, "llf_reduced": np.nan,
        "random_intercept_var": np.nan, "residual_var": np.nan, "icc": np.nan,
        "converged": True, "method": "OLS, F-test",
        "note": "sensitivity: seed as fixed effect, 30 language x budget clusters",
    })
    print(f"[5-lang {split_name}] 3-way LRT chi2={lr_stat:.3f}, df={lr_df}, p={lr_p:.3f}, "
          f"random-intercept var={float(full.cov_re.iloc[0, 0]):.3g}")

pd.DataFrame(five_coefs).to_csv(OUT4 / "14_mixed_5lang_coefficients.csv", index=False)
pd.DataFrame(five_tests).to_csv(OUT4 / "15_mixed_5lang_tests.csv", index=False)

# ---------------------------------------------------------- band models
BANDS = {"mid_500_2000": [500, 1000, 2000], "20k": [20000]}
band_coefs, band_tests, band_contrasts = [], [], []
for split_name, d0 in [("validation", five_val), ("test", five_test)]:
    for band, budgets in BANDS.items():
        d = d0[d0["budget"].isin(budgets)].copy()
        log_term = " + log2_budget_c" if band == "mid_500_2000" else ""
        sum_full = f"y ~ C(method, Sum) * C(language, Sum){log_term}"
        sum_red = f"y ~ C(method, Sum) + C(language, Sum){log_term}"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            full = smf.mixedlm(sum_full, d, groups=d["seed"]).fit(reml=False, method="powell", maxiter=2000)
            reduced = smf.mixedlm(sum_red, d, groups=d["seed"]).fit(reml=False, method="powell", maxiter=2000)
        assert full.converged and reduced.converged, f"band MixedLM did not converge ({split_name}, {band})"
        for term in full.fe_params.index:
            coef = float(full.fe_params[term])
            se = float(full.bse_fe[term])
            z = coef / se if se > 0 else np.nan
            band_coefs.append({
                "split": split_name, "band": band, "term": term, "coef": coef,
                "std_err": se, "z": z, "p_value": float(2 * stats.norm.sf(abs(z))),
            })
        lr_stat = 2 * (full.llf - reduced.llf)
        lr_df = len(full.fe_params) - len(reduced.fe_params)
        lr_p = float(stats.chi2.sf(lr_stat, lr_df))
        band_tests.append(test_row_generic(
            split_name, full, reduced, d, "MixedLM, (1|seed), sum contrasts",
            "method_x_language (LRT)", lr_stat, lr_df, np.nan, lr_p,
            f"band={band}; {len(d)} runs; sum-to-zero method and language contrasts",
            band=band,
        ))
        names = list(full.fe_params.index)
        cov = full.cov_params().loc[names, names].to_numpy()
        cl = "C(method, Sum)[S.lora]"
        cd = "C(method, Sum)[S.dora]"
        w_ia3_lora = np.zeros(len(names))
        w_ia3_lora[names.index(cl)] = -2.0
        w_ia3_lora[names.index(cd)] = -1.0  # IA3 - LoRA = -2*coef_lora - coef_dora
        w_dora_lora = np.zeros(len(names))
        w_dora_lora[names.index(cl)] = -1.0
        w_dora_lora[names.index(cd)] = 1.0
        for label, w in [("ia3_minus_lora", w_ia3_lora), ("dora_minus_lora", w_dora_lora)]:
            est = float(w @ full.fe_params.to_numpy())
            se = float(np.sqrt(w @ cov @ w))
            z = est / se
            band_contrasts.append({
                "split": split_name, "band": band, "contrast": label,
                "estimate": est, "std_err": se, "z": z,
                "p_value": float(2 * stats.norm.sf(abs(z))),
                "ci_low": est - 1.959963985 * se, "ci_high": est + 1.959963985 * se,
            })
        print(f"[band {band} {split_name}] n={len(d)} method x language LRT "
              f"chi2={lr_stat:.2f}, df={lr_df}, p={lr_p:.4f}")

pd.DataFrame(band_coefs).to_csv(OUT4 / "16_mixed_5lang_bands_coefficients.csv", index=False)
pd.DataFrame(band_tests).to_csv(OUT4 / "17_mixed_5lang_bands_tests.csv", index=False)
pd.DataFrame(band_contrasts).to_csv(OUT4 / "18_mixed_5lang_band_contrasts.csv", index=False)

# ------------------------------------------------------- five-seed model
def load_seeds5(split_name):
    if split_name == "validation":
        p = pd.read_csv(RES / "05-full-experiment-sweep" / "experiment_results.csv")
        p = p[p["budget"].isin([100, 1000])].rename(columns={"macro_f1": "y"})
        s = pd.read_csv(RES / "13-phase2-extensions" / "seeds5_validation_results.csv")
        s = s.rename(columns={"macro_f1": "y"})
    else:
        p = pd.read_csv(RES / "07-test-set-evaluation" / "test_results.csv")
        p = p[p["budget"].isin([100, 1000])].rename(columns={"test_macro_f1": "y"})
        s = pd.read_csv(RES / "13-phase2-extensions" / "seeds5_test_results.csv")
        s = s.rename(columns={"test_macro_f1": "y"})
    d = pd.concat([p, s], ignore_index=True)[["method", "language", "budget", "seed", "y"]]
    d["method"] = pd.Categorical(d["method"], categories=["lora", "dora", "ia3"])
    d["language"] = pd.Categorical(d["language"], categories=["hi", "te"])
    d["log2_budget_c"] = np.log2(d["budget"]) - np.log2(1000)
    assert len(d) == 60 and d["seed"].nunique() == 5, (split_name, len(d))
    return d


s5_coefs, s5_tests = [], []
for split_name in ["validation", "test"]:
    d = load_seeds5(split_name)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        full = smf.mixedlm(FULL, d, groups=d["seed"]).fit(reml=False, method="powell", maxiter=2000)
        reduced = smf.mixedlm(REDUCED, d, groups=d["seed"]).fit(reml=False, method="powell", maxiter=2000)
    assert full.converged and reduced.converged, f"seeds5 MixedLM did not converge ({split_name})"
    s5_coefs.extend(coef_rows(split_name, full))
    lr_stat = 2 * (full.llf - reduced.llf)
    lr_df = len(full.fe_params) - len(reduced.fe_params)
    lr_p = float(stats.chi2.sf(lr_stat, lr_df))
    s5_tests.append(test_row_generic(
        split_name, full, reduced, d, "MixedLM, (1|seed)",
        "method_x_language_x_log2_budget (LRT)", lr_stat, lr_df, np.nan, lr_p,
        "five seeds (42, 123, 456, 789, 1011) at budgets 100 and 1,000; Hindi/Telugu only",
    ))
    print(f"[seeds5 {split_name}] 3-way LRT chi2={lr_stat:.3f}, df={lr_df}, p={lr_p:.3f}")

pd.DataFrame(s5_coefs).to_csv(OUT4 / "19_mixed_seeds5_coefficients.csv", index=False)
pd.DataFrame(s5_tests).to_csv(OUT4 / "20_mixed_seeds5_tests.csv", index=False)
print(f"\n[wrote] {OUT4} (mixed-effects files 14-20)")

"""
Mixed-effects analysis of the primary and held-out test runs.

Replaces the collection of per-cell sign tests with one model per split:

    macro-F1 ~ method * language * log2(budget) + (1 | seed)

with log2(budget) centred at 1,000 examples and LoRA / Hindi as the reference
levels.  A reduced model without the three-way interaction is fitted by maximum
likelihood so the three-way block can be tested with a likelihood-ratio test.
A seed-fixed-effects OLS model with cluster-robust standard errors (clustered
by language x budget cell) is reported as a sensitivity check because three
seeds give few random-effect groups.

Outputs (results/11-no-gpu-extensions/):
  15_mixed_effects_coefficients.csv
  16_mixed_effects_tests.csv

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

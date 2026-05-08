#!/usr/bin/env python3
"""
analyze_scaling_ols.py
======================
Tests the plasticity scaling theory on the empirical experiment dataset.

Theory recap
------------
The theoretical dimensionless switching strain is
    S = eta * T * C * L * r
where C = curvature and L = loss-landscape sensitivity are both unmeasured.
We use the externally controlled proxy
    S0 = eta * T * r       (r = dH / N)
and test whether NSS modulates the effective CL factor.
If larger NSS corresponds to flatter neutral regions (smaller CL), we expect
the interaction coefficient NSS_z:log_S0_z to be NEGATIVE.

Usage
-----
    python analyze_scaling_ols.py
    python analyze_scaling_ols.py --dataset data/DataSet_parallel.npy --N 128
"""

import argparse
import os
import sys
import warnings
import traceback

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm

# ── output directories ─────────────────────────────────────────────────────────
OUTPUT_DIR = os.path.join("analysis_outputs", "scaling_ols")
PLOTS_DIR  = os.path.join(OUTPUT_DIR, "plots")

# Learning rates and switch periods used in the cluster experiment
_LRS      = [1e-4, 10**-3.5, 1e-3, 10**-2.5, 1e-2, 10**-1.5]
_DELTA_TS = [1, 5, 10, 25, 50, 100]


# ── column-name resolver ───────────────────────────────────────────────────────
_ALIASES = {
    "dU":        ["dU", "d_U", "utopia_distance", "avg_utopia_distance", "distances"],
    "eta":       ["eta", "learning_rate", "lr"],
    "T":         ["T", "DeltaT", "delta_T", "switch_period", "deltaT"],
    "dH":        ["dH", "hamming", "hamming_raw", "dist_level", "hamming_distance"],
    "NSS":       ["NSS", "nss", "log2_NSS", "log_nss", "log2_nss",
                  "nss_raw", "nss_level", "nss_mean"],
    "robustness":["robustness", "delta_a", "variations", "variation"],
}

def resolve_col(df: pd.DataFrame, role: str) -> str:
    for candidate in _ALIASES[role]:
        if candidate in df.columns:
            return candidate
    raise ValueError(
        f"Cannot identify column for '{role}'. "
        f"Available columns: {list(df.columns)}. "
        f"Expected one of: {_ALIASES[role]}"
    )


# ── data loading ───────────────────────────────────────────────────────────────
def load_npy_dataset(path: str) -> pd.DataFrame:
    """
    Load a .npy file that stores a list/array of dicts (one per function pair).
    Handles both 2-D (n_lr, n_dt) and 3-D (n_lr, n_dt, n_mc) distance arrays.
    """
    data = np.load(path, allow_pickle=True)

    rows = []
    for pair_idx, entry in enumerate(data):
        pair    = entry["pair"]
        dH_val  = float(entry["dist_level"])
        # nss_level stores log2 probability for each function in the pair;
        # we take the mean as the pair-level NSS proxy.
        nss_val = float(np.mean(entry["nss_level"]))

        dist_arr = np.asarray(entry["distances"])
        var_raw  = entry.get("variations", None)
        var_arr  = np.asarray(var_raw) if var_raw is not None else None

        if dist_arr.ndim == 2:
            n_lr, n_dt = dist_arr.shape
            for i_lr in range(n_lr):
                for i_dt in range(n_dt):
                    row = {
                        "pair_id": str(pair),
                        "seed":    0,
                        "dU":      float(dist_arr[i_lr, i_dt]),
                        "eta":     _LRS[i_lr],
                        "T":       float(_DELTA_TS[i_dt]),
                        "dH":      dH_val,
                        "NSS":     nss_val,
                    }
                    if var_arr is not None and var_arr.ndim == 2:
                        row["robustness"] = float(var_arr[i_lr, i_dt])
                    rows.append(row)

        elif dist_arr.ndim == 3:
            n_lr, n_dt, n_mc = dist_arr.shape
            for i_lr in range(n_lr):
                for i_dt in range(n_dt):
                    for mc in range(n_mc):
                        row = {
                            "pair_id": str(pair),
                            "seed":    mc,
                            "dU":      float(dist_arr[i_lr, i_dt, mc]),
                            "eta":     _LRS[i_lr],
                            "T":       float(_DELTA_TS[i_dt]),
                            "dH":      dH_val,
                            "NSS":     nss_val,
                        }
                        if var_arr is not None and var_arr.ndim == 3:
                            row["robustness"] = float(var_arr[i_lr, i_dt, mc])
                        rows.append(row)
        else:
            raise ValueError(
                f"Unexpected distances shape {dist_arr.shape} in pair {pair_idx}"
            )

    return pd.DataFrame(rows)


def load_csv_dataset(path: str) -> pd.DataFrame:
    """Load a flat CSV with one row per run (auto-detected column names)."""
    return pd.read_csv(path)


def load_dataset(path: str) -> pd.DataFrame:
    if path.endswith(".npy"):
        return load_npy_dataset(path)
    elif path.endswith(".csv"):
        return load_csv_dataset(path)
    else:
        raise ValueError(f"Unsupported file format: {path}")


# ── derived columns ────────────────────────────────────────────────────────────
def add_derived_columns(df: pd.DataFrame, N: int,
                        col_dU: str, col_eta: str, col_T: str,
                        col_dH: str, col_NSS: str) -> pd.DataFrame:
    """
    Add r, log_eta, log_T, S0, log_S0, and their standardised (_z) versions.
    S0 = eta * T * r is a proxy for the switching strain (see module docstring).
    """
    df = df.copy()

    df["r"]       = df[col_dH] / N
    df["log_eta"] = np.log10(df[col_eta].astype(float))
    df["log_T"]   = np.log10(df[col_T].astype(float))
    df["S0"]      = df[col_eta].astype(float) * df[col_T].astype(float) * df["r"]

    # log10(S0) is undefined when dH = 0; mark as NaN and drop later
    mask_pos = df["S0"] > 0
    df["log_S0"] = np.where(mask_pos, np.log10(df["S0"]), np.nan)

    # Standardise each continuous predictor (z-score)
    _to_standardise = [
        ("r",        "r_z"),
        (col_NSS,    "NSS_z"),
        ("log_S0",   "log_S0_z"),
        ("log_eta",  "log_eta_z"),
        ("log_T",    "log_T_z"),
    ]
    for raw_col, z_col in _to_standardise:
        mu  = df[raw_col].mean()
        sig = df[raw_col].std(ddof=1)
        if sig > 0:
            df[z_col] = (df[raw_col] - mu) / sig
        else:
            df[z_col] = 0.0
            print(f"  WARNING: {raw_col} has zero variance; {z_col} set to 0.")

    return df


# ── model definitions ──────────────────────────────────────────────────────────
# Formulas use 'response' as a placeholder replaced at fit time.
# grouped_interaction is the key model: NSS_z:log_S0_z tests whether
# NSS modulates the effective CL sensitivity factor.
MODELS = {
    "static":              "response ~ r_z + NSS_z",
    "separate_dynamic":    "response ~ r_z + NSS_z + log_eta_z + log_T_z",
    "grouped_dynamic":     "response ~ r_z + NSS_z + log_S0_z",
    "static_interaction":  "response ~ r_z * NSS_z + log_eta_z + log_T_z",
    "grouped_interaction": "response ~ r_z * NSS_z + log_S0_z * NSS_z",
    "full_interaction":    "response ~ r_z * NSS_z * log_S0_z",
}


# ── OLS fitting ────────────────────────────────────────────────────────────────
def fit_models(df: pd.DataFrame, response_col: str) -> dict:
    """
    Fit all OLS models for a given response column.
    Returns {model_name: fitted_model_or_None}.
    """
    required_cols = {response_col, "r_z", "NSS_z", "log_S0_z",
                     "log_eta_z", "log_T_z"}
    df_fit = df.dropna(subset=list(required_cols)).copy()
    # Expose the response as 'response' so the formulas work unchanged
    df_fit["response"] = df_fit[response_col]

    results = {}
    for name, formula in MODELS.items():
        try:
            m = smf.ols(formula, data=df_fit).fit()
            results[name] = m
            print(f"    {name}: R²={m.rsquared:.3f}  AIC={m.aic:.1f}")
        except Exception as e:
            print(f"    WARNING: model '{name}' failed — {e}")
            results[name] = None
    return results


# ── Type II ANOVA helper ───────────────────────────────────────────────────────
def type2_anova(model):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return anova_lm(model, typ=2)


# ── interpretation of key interaction term ─────────────────────────────────────
def interpret_interaction(model, alpha: float = 0.05) -> str:
    """
    Report the coefficient and significance of the NSS_z:log_S0_z interaction term.
    This term tests whether NSS modulates the sensitivity of dU to switching strain S0.
    """
    params  = model.params
    pvalues = model.pvalues

    # Find the interaction term regardless of patsy's ordering
    key = None
    for k in params.index:
        if "NSS_z" in k and "log_S0_z" in k:
            key = k
            break

    if key is None:
        return "Term NSS_z:log_S0_z is not present in this model."

    coef = float(params[key])
    pval = float(pvalues[key])
    lines = [f"  {key}:  coef = {coef:+.4f},  p = {pval:.4g}"]

    if pval < alpha:
        if coef < 0:
            lines.append(
                "  => Larger NSS weakens the effect of switching strain S0 on dU, "
                "consistent with NSS reducing effective CL."
            )
        else:
            lines.append(
                "  => Larger NSS amplifies the effect of switching strain S0 on dU, "
                "opposite to the simplest flattening interpretation."
            )
    else:
        lines.append(
            "  => No statistically significant evidence that NSS modulates "
            "the S0 effect in this model."
        )

    return "\n".join(lines)


# ── diagnostic plots ───────────────────────────────────────────────────────────
def diagnostic_plots(model, response_label: str, outdir: str) -> None:
    fitted    = model.fittedvalues
    residuals = model.resid
    observed  = pd.Series(model.model.endog, index=fitted.index)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # 1. Observed vs predicted
    lo = min(fitted.min(), observed.min())
    hi = max(fitted.max(), observed.max())
    axes[0].scatter(fitted, observed, alpha=0.35, s=8, color="#1565C0")
    axes[0].plot([lo, hi], [lo, hi], "r--", lw=1.2, label="y = x")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Observed")
    axes[0].set_title(f"Observed vs Predicted  ({response_label})")
    axes[0].legend(fontsize=9)

    # 2. Residuals vs fitted
    axes[1].scatter(fitted, residuals, alpha=0.35, s=8, color="#2E7D32")
    axes[1].axhline(0, color="r", lw=1.2, ls="--")
    axes[1].set_xlabel("Fitted")
    axes[1].set_ylabel("Residuals")
    axes[1].set_title(f"Residuals vs Fitted  ({response_label})")

    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f"diag_obs_resid_{response_label}.png"), dpi=150)
    plt.close()

    # 3. Residual histogram
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(residuals, bins=40, color="#6A1B9A", edgecolor="white", lw=0.5)
    ax.set_xlabel("Residual")
    ax.set_title(f"Residual Distribution  ({response_label})")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f"diag_resid_hist_{response_label}.png"), dpi=150)
    plt.close()


def partial_dependence_plot(model, df_fit: pd.DataFrame,
                            response_label: str, outdir: str) -> None:
    """
    Predicted response vs log_S0_z at NSS_z ∈ {-1, 0, +1} with r_z = 0.
    Illustrates how NSS modulates the switching-strain effect.
    """
    log_S0_range = np.linspace(df_fit["log_S0_z"].min(),
                               df_fit["log_S0_z"].max(), 200)
    nss_vals = [-1, 0, 1]
    colors   = ["#1E88E5", "#43A047", "#E53935"]

    fig, ax = plt.subplots(figsize=(7, 5))
    for nss_z, color in zip(nss_vals, colors):
        pred_df = pd.DataFrame({
            "log_S0_z":  log_S0_range,
            "NSS_z":     nss_z,
            "r_z":       0.0,
            "log_eta_z": 0.0,
            "log_T_z":   0.0,
            "response":  0.0,  # placeholder; not used in prediction
        })
        try:
            yhat = model.predict(pred_df)
            ax.plot(log_S0_range, yhat, color=color, lw=2,
                    label=f"NSS_z = {nss_z:+d}")
        except Exception as e:
            print(f"  Partial dependence failed for NSS_z={nss_z}: {e}")

    ax.set_xlabel(r"$\log_{10}(S_0)$  standardised  ($\eta \cdot T \cdot r$)")
    ax.set_ylabel(f"Predicted {response_label}")
    ax.set_title(
        f"Partial dependence: {response_label} vs switching strain $S_0$\n"
        r"($r_z = 0$;  NSS modulates slope $\Leftrightarrow$ effective $CL$)"
    )
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f"partial_dep_{response_label}.png"), dpi=150)
    plt.close()


# ── mixed-effects model ────────────────────────────────────────────────────────
def fit_mixed_model(df: pd.DataFrame, response_col: str,
                    group_col: str, outpath: str):
    """
    Fit grouped_interaction as a linear mixed model with random intercept by pair_id.
    Falls back gracefully if convergence fails.
    """
    try:
        from statsmodels.formula.api import mixedlm
        required = {response_col, "r_z", "NSS_z", "log_S0_z"}
        df_fit = df.dropna(subset=list(required)).copy()
        df_fit["response"] = df_fit[response_col]

        formula = "response ~ r_z * NSS_z + log_S0_z * NSS_z"
        md  = mixedlm(formula, df_fit, groups=df_fit[group_col])
        mdf = md.fit(reml=False)

        with open(outpath, "w") as f:
            f.write(str(mdf.summary()))
        print(f"  Mixed model saved to {outpath}")
        return mdf

    except Exception as e:
        msg = (
            f"Mixed model fitting failed.\n"
            f"Error: {e}\n\n"
            f"{traceback.format_exc()}"
        )
        print(f"  WARNING: {msg.splitlines()[0]}")
        with open(outpath, "w") as f:
            f.write(msg)
        return None


# ── save helpers ───────────────────────────────────────────────────────────────
def save_model_outputs(results: dict, response_label: str, outdir: str) -> pd.DataFrame:
    """Save summaries, ANOVA tables; return model-comparison DataFrame."""
    rows = []
    for name, m in results.items():
        if m is None:
            continue
        # Summary .txt
        with open(os.path.join(outdir, f"summary_{name}_{response_label}.txt"), "w") as f:
            f.write(str(m.summary()))

        # Type II ANOVA .csv
        try:
            at = type2_anova(m)
            at.to_csv(os.path.join(outdir, f"anova_{name}_{response_label}.csv"))
        except Exception as e:
            print(f"  ANOVA failed for {name}: {e}")

        rows.append({
            "model":  name,
            "n_obs":  int(m.nobs),
            "AIC":    m.aic,
            "BIC":    m.bic,
            "R2":     m.rsquared,
            "R2adj":  m.rsquared_adj,
        })

    comp_df = pd.DataFrame(rows).sort_values("AIC").reset_index(drop=True)
    comp_df.to_csv(
        os.path.join(outdir, f"model_comparison_{response_label}.csv"), index=False
    )
    return comp_df


# ── main ───────────────────────────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(
        description="OLS scaling analysis for plasticity experiment"
    )
    parser.add_argument(
        "--dataset", default="data/DataSet_parallel.npy",
        help="Path to results file (.npy list-of-dicts or flat .csv)"
    )
    parser.add_argument(
        "--N", type=int, default=128,
        help="Number of Boolean input points (2^n_bits, default 128 for n=7)"
    )
    args = parser.parse_args()

    os.makedirs(PLOTS_DIR, exist_ok=True)

    # ── Load ──────────────────────────────────────────────────────────────────
    print(f"\nLoading {args.dataset} …")
    df_raw = load_dataset(args.dataset)
    print(f"  Raw rows: {len(df_raw)}")

    # ── Resolve column names ───────────────────────────────────────────────────
    col_dU  = resolve_col(df_raw, "dU")
    col_eta = resolve_col(df_raw, "eta")
    col_T   = resolve_col(df_raw, "T")
    col_dH  = resolve_col(df_raw, "dH")
    col_NSS = resolve_col(df_raw, "NSS")

    try:
        col_rob = resolve_col(df_raw, "robustness")
        has_robustness = True
    except ValueError:
        col_rob = None
        has_robustness = False

    has_pair_id = "pair_id" in df_raw.columns

    print(f"\n  Column mapping:")
    print(f"    dU         → {col_dU}")
    print(f"    eta        → {col_eta}")
    print(f"    T          → {col_T}")
    print(f"    dH         → {col_dH}")
    print(f"    NSS        → {col_NSS}  (log2 probability; already log-transformed)")
    print(f"    robustness → {col_rob if col_rob else 'not found'}")
    print(f"    pair_id    → {'pair_id' if has_pair_id else 'not found'}")

    # ── Add derived columns ────────────────────────────────────────────────────
    N = args.N
    df = add_derived_columns(df_raw, N, col_dU, col_eta, col_T, col_dH, col_NSS)

    # Canonical name alignment
    if col_dU != "dU":
        df["dU"] = df[col_dU]
    if has_robustness and col_rob != "robustness":
        df["robustness"] = df[col_rob]

    # Drop rows where S0 = 0 (dH = 0 → log_S0 undefined)
    n_before = len(df)
    df = df.dropna(subset=["log_S0_z"])
    n_dropped = n_before - len(df)
    if n_dropped:
        print(f"\n  Dropped {n_dropped} rows with dH=0 (log S0 undefined)")

    n_rows = len(df)
    print(f"\n  Rows used in analysis: {n_rows}")

    # ── Fit OLS models for dU ──────────────────────────────────────────────────
    print("\nFitting OLS models for dU …")
    results_dU = fit_models(df, "dU")

    comp_dU = save_model_outputs(results_dU, "dU", OUTPUT_DIR)
    print(f"  Model comparison → {OUTPUT_DIR}/model_comparison_dU.csv")

    # ── Interpretation: grouped_interaction ────────────────────────────────────
    interp_lines_dU = ["=== grouped_interaction (dU) ==="]
    if results_dU.get("grouped_interaction") is not None:
        m_gi = results_dU["grouped_interaction"]
        interp_text = interpret_interaction(m_gi)
        interp_lines_dU.append(interp_text)
        print("\n" + "\n".join(interp_lines_dU))
    else:
        interp_lines_dU.append("grouped_interaction model not available.")

    with open(os.path.join(OUTPUT_DIR, "interpretation_dU.txt"), "w") as f:
        f.write("\n".join(interp_lines_dU))

    # ── Diagnostic plots for grouped_interaction (dU) ──────────────────────────
    if results_dU.get("grouped_interaction") is not None:
        m_gi = results_dU["grouped_interaction"]
        df_fit = df.dropna(subset=["r_z", "NSS_z", "log_S0_z", "dU"])
        diagnostic_plots(m_gi, "dU", PLOTS_DIR)
        partial_dependence_plot(m_gi, df_fit, "dU", PLOTS_DIR)
        print(f"  Diagnostic plots → {PLOTS_DIR}/")

    # ── Robustness response ────────────────────────────────────────────────────
    results_rob = {}
    if has_robustness:
        print("\nFitting OLS models for robustness …")
        results_rob = fit_models(df, "robustness")
        comp_rob = save_model_outputs(results_rob, "robustness", OUTPUT_DIR)

        interp_rob = ["=== grouped_interaction (robustness) ==="]
        if results_rob.get("grouped_interaction") is not None:
            interp_r = interpret_interaction(results_rob["grouped_interaction"])
            interp_rob.append(interp_r)
            print("\n" + "\n".join(interp_rob))

        with open(os.path.join(OUTPUT_DIR, "interpretation_robustness.txt"), "w") as f:
            f.write("\n".join(interp_rob))

        if results_rob.get("grouped_interaction") is not None:
            df_fit_r = df.dropna(subset=["r_z", "NSS_z", "log_S0_z", "robustness"]).copy()
            df_fit_r["dU"] = df_fit_r["robustness"]  # for observed-vs-predicted
            diagnostic_plots(results_rob["grouped_interaction"], "robustness", PLOTS_DIR)
            partial_dependence_plot(
                results_rob["grouped_interaction"], df_fit_r, "robustness", PLOTS_DIR
            )

    # ── Mixed-effects model ────────────────────────────────────────────────────
    if has_pair_id:
        print("\nFitting mixed-effects model for dU (random intercept by pair_id) …")
        fit_mixed_model(
            df, "dU", "pair_id",
            os.path.join(OUTPUT_DIR, "mixed_model_dU.txt")
        )

    # ── Final summary ──────────────────────────────────────────────────────────
    print("\n" + "=" * 62)
    print("ANALYSIS SUMMARY")
    print("=" * 62)
    print(f"  Dataset:          {args.dataset}")
    print(f"  Rows used:        {n_rows}")
    print(f"  N (for r=dH/N):   {N}")
    print(f"  dU  column:       {col_dU}")
    print(f"  eta column:       {col_eta}")
    print(f"  T   column:       {col_T}")
    print(f"  dH  column:       {col_dH}")
    print(f"  NSS column:       {col_NSS}  (log2 prob; already log-transformed)")

    if len(comp_dU) > 0:
        best_aic_row = comp_dU.iloc[0]
        best_bic_row = comp_dU.sort_values("BIC").iloc[0]
        print(f"\n  Best model (AIC): {best_aic_row['model']}"
              f"  AIC={best_aic_row['AIC']:.2f}")
        print(f"  Best model (BIC): {best_bic_row['model']}"
              f"  BIC={best_bic_row['BIC']:.2f}")

    if results_dU.get("grouped_interaction") is not None:
        print(f"\n  grouped_interaction (dU):")
        print(interpret_interaction(results_dU["grouped_interaction"]))

    print(f"\n  Outputs saved to: {OUTPUT_DIR}/")
    print("=" * 62)


if __name__ == "__main__":
    main()
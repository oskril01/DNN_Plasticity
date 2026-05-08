#!/usr/bin/env python3
"""
analyze_theory_predictions.py
==============================
Theory-driven refit of the plasticity scaling experiment.

Theory bounds on time-averaged utopia distance:
    c3 <= d̄u <= c3 + c2
where
    c3 = sqrt(2) * (1 - 2^(-r))
    c2 = a1(0) * (exp(r*eta*T*M(nu)) - 1)

Tests whether log(d̄u - c3) scales linearly with log(r), log(eta), log(T)
with exponents equal to 1, and whether M(nu) rank-correlates with NSS.

Usage
-----
    python analyze_theory_predictions.py
    python analyze_theory_predictions.py --dataset data/DataSet_parallel.npy --N 128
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
import matplotlib.lines as mlines
from scipy import stats as scipy_stats
import statsmodels.api as sm
import statsmodels.formula.api as smf

# Reuse data loader from existing script
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_scaling_ols import load_dataset, add_derived_columns

# ── output directories ─────────────────────────────────────────────────────────
OUTPUT_DIR = os.path.join("analysis_outputs", "theory_refit")
PLOTS_DIR  = os.path.join(OUTPUT_DIR, "plots")

N_DEFAULT = 128
EPSILON   = 1e-3   # floor for log(robustness + eps)

PAIR_COLORS = [
    "#E41A1C", "#377EB8", "#4DAF4A", "#984EA3", "#FF7F00",
    "#A65628", "#F781BF", "#999999", "#1B9E77",
]


# ── theory derived columns ────────────────────────────────────────────────────
def add_theory_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # c3 = sqrt(2) * (1 - 2^(-r)); r must already be present
    if "r" not in df.columns:
        raise KeyError("Column 'r' missing; call add_derived_columns first.")
    df["c3"] = np.sqrt(2.0) * (1.0 - 2.0 ** (-df["r"]))

    # Floor-subtracted response
    df["y_dU"] = df["dU"] - df["c3"]

    # Natural log of the three theory predictors (override log10 from add_derived_columns)
    df["log_r"]   = np.log(df["r"])
    df["log_eta"] = np.log(df["eta"])
    df["log_T"]   = np.log(df["T"])

    # Joint predictor for per-pair M(nu) extraction
    df["log_rT_eta"] = np.log(df["r"] * df["T"] * df["eta"])

    # Standardize NSS (already log-scale; no re-logging)
    nss_mu  = df["NSS"].mean()
    nss_std = df["NSS"].std(ddof=1)
    df["NSS_z"] = (df["NSS"] - nss_mu) / nss_std if nss_std > 0 else 0.0

    # Log-transformed robustness
    if "robustness" in df.columns:
        df["log_robustness"] = np.log(df["robustness"] + EPSILON)
        df["log_y_dU"] = np.where(df["y_dU"] > 0, np.log(df["y_dU"]), np.nan)

    return df


# ── color mapping helper ───────────────────────────────────────────────────────
def pair_color_map(df: pd.DataFrame):
    pairs = sorted(df["pair_id"].unique())
    cmap  = {p: PAIR_COLORS[i % len(PAIR_COLORS)] for i, p in enumerate(pairs)}
    colors = df["pair_id"].map(cmap)
    return colors, cmap


# ── Wald tests ────────────────────────────────────────────────────────────────
def run_wald_tests(ols_model, label: str) -> dict:
    """
    Joint Wald test: β_log_r = β_log_eta = β_log_T = 1.
    Pairwise: β_log_eta = β_log_T  (S0 collapse hypothesis).
    Pairwise: β_log_r   = β_log_eta.
    Returns dict of results and a text block.
    """
    params = ols_model.params
    idx    = {name: i for i, name in enumerate(params.index)}
    k      = len(params)
    lines  = [f"\n{'='*60}", f"Wald Tests ({label})", "="*60]
    out    = {}

    required = ["log_r", "log_eta", "log_T"]
    missing  = [v for v in required if v not in idx]
    if missing:
        msg = f"ERROR: parameters {missing} not found in model params: {list(idx.keys())}"
        lines.append(msg)
        return {"text": "\n".join(lines), "joint_pvalue": np.nan,
                "s0_collapse_pvalue": np.nan, "r_eta_pvalue": np.nan}

    i_lr = idx["log_r"]
    i_le = idx["log_eta"]
    i_lt = idx["log_T"]

    # ── Joint: β_log_r = β_log_eta = β_log_T = 1 ─────────────────────────────
    R_joint = np.zeros((3, k))
    R_joint[0, i_lr] = 1.0
    R_joint[1, i_le] = 1.0
    R_joint[2, i_lt] = 1.0
    r_joint = np.array([1.0, 1.0, 1.0])
    try:
        wt = ols_model.wald_test((R_joint, r_joint), scalar=True)
        pval_joint = float(wt.pvalue)
        out["joint_pvalue"] = pval_joint
        lines += [
            f"\nJoint: β_log_r = β_log_eta = β_log_T = 1",
            f"  F = {float(wt.statistic):.4f},  p = {pval_joint:.6g}",
            "  => CANNOT reject (consistent with theory)" if pval_joint > 0.05
            else "  => REJECT at α=0.05 (slopes deviate from 1)",
        ]
    except Exception as e:
        lines.append(f"\nJoint Wald test failed: {e}")
        out["joint_pvalue"] = np.nan

    # ── Pairwise: β_log_eta = β_log_T (S0 collapse) ──────────────────────────
    R_s0 = np.zeros((1, k))
    R_s0[0, i_le] =  1.0
    R_s0[0, i_lt] = -1.0
    try:
        wt_s0 = ols_model.wald_test((R_s0, np.array([0.0])), scalar=True)
        pval_s0 = float(wt_s0.pvalue)
        out["s0_collapse_pvalue"] = pval_s0
        lines += [
            f"\nPairwise: β_log_eta = β_log_T  (S0 = ηTr collapse hypothesis)",
            f"  F = {float(wt_s0.statistic):.4f},  p = {pval_s0:.6g}",
            "  => S0 collapse plausible" if pval_s0 > 0.05
            else "  => η and T scale differently; S0 collapse is violated",
        ]
    except Exception as e:
        lines.append(f"\nS0 collapse Wald test failed: {e}")
        out["s0_collapse_pvalue"] = np.nan

    # ── Pairwise: β_log_r = β_log_eta ────────────────────────────────────────
    R_re = np.zeros((1, k))
    R_re[0, i_lr] =  1.0
    R_re[0, i_le] = -1.0
    try:
        wt_re = ols_model.wald_test((R_re, np.array([0.0])), scalar=True)
        pval_re = float(wt_re.pvalue)
        out["r_eta_pvalue"] = pval_re
        lines += [
            f"\nPairwise: β_log_r = β_log_eta",
            f"  F = {float(wt_re.statistic):.4f},  p = {pval_re:.6g}",
            "  => r and η scale equally" if pval_re > 0.05
            else "  => r and η have different scaling exponents",
        ]
    except Exception as e:
        lines.append(f"\nβ_log_r = β_log_eta test failed: {e}")
        out["r_eta_pvalue"] = np.nan

    out["text"] = "\n".join(lines)
    return out


# ── coefficient table helper ───────────────────────────────────────────────────
def coef_table(model, title: str) -> str:
    summary = model.summary2().tables[1]
    return f"\n{title}\n" + summary.to_string() + "\n"


# ── Step 1: Floor-subtracted dU regression ────────────────────────────────────
def step1_dU_regression(df: pd.DataFrame, out_dir: str) -> dict:
    print("\n[Step 1] Floor-subtracted dU regression …")
    report = []
    results = {}

    # Drop rows where y_dU <= 0
    n_total = len(df)
    mask_pos = df["y_dU"] > 0
    n_dropped = (~mask_pos).sum()
    dropped_pairs = df.loc[~mask_pos, "pair_id"].value_counts().to_dict() if n_dropped else {}

    report.append(f"Rows in dataset:     {n_total}")
    report.append(f"Rows with y_dU <= 0: {n_dropped}  (these were dropped)")
    if dropped_pairs:
        report.append(f"  Dropped by pair: {dropped_pairs}")
    else:
        report.append("  (floor c3 = sqrt(2)*(1-2^(-r)) is not violated by any row)")

    df_fit = df.loc[mask_pos].copy()
    df_fit["log_y_dU"] = np.log(df_fit["y_dU"])

    # Check for NaN/inf
    df_fit = df_fit.dropna(subset=["log_y_dU", "log_r", "log_eta", "log_T", "NSS_z"])
    df_fit = df_fit[np.isfinite(df_fit["log_y_dU"])]
    report.append(f"Rows used in regression: {len(df_fit)}")

    formula = "log_y_dU ~ log_r + log_eta + log_T + NSS_z"

    # ── Pooled OLS ─────────────────────────────────────────────────────────────
    try:
        ols_model = smf.ols(formula, data=df_fit).fit()
        report.append("\n" + coef_table(ols_model, "Pooled OLS: log(dU - c3) ~ log_r + log_eta + log_T + NSS_z"))
        report.append(f"  R² = {ols_model.rsquared:.4f},  adj-R² = {ols_model.rsquared_adj:.4f}")
        report.append(f"  AIC = {ols_model.aic:.2f},  BIC = {ols_model.bic:.2f}")
        results["ols"] = ols_model
    except Exception as e:
        report.append(f"\nPooled OLS failed: {e}\n{traceback.format_exc()}")
        raise RuntimeError(f"Step 1 OLS failed: {e}") from e

    # ── Mixed effects (random intercept by pair_id) ────────────────────────────
    try:
        me_model = smf.mixedlm(formula, df_fit, groups=df_fit["pair_id"]).fit(
            reml=False, method="lbfgs"
        )
        report.append("\n" + f"Mixed-effects (random intercept by pair_id):\n{me_model.summary()}")
        results["mixed"] = me_model
    except Exception as e:
        report.append(f"\nMixed-effects fit failed: {e}\n{traceback.format_exc()}")
        print(f"  WARNING: mixed model failed — {e}")
        results["mixed"] = None

    # ── Wald tests (on pooled OLS; cleaner constraint interface) ──────────────
    wald_out = run_wald_tests(ols_model, "dU — log(dU - c3)")
    report.append(wald_out["text"])
    results["wald"] = wald_out

    with open(os.path.join(out_dir, "dU_scaling_test.txt"), "w") as f:
        f.write("\n".join(report))
    print(f"  Saved dU_scaling_test.txt  ({len(df_fit)} rows, {n_dropped} dropped)")

    return results


# ── Step 2: Robustness regression ─────────────────────────────────────────────
def step2_robustness_regression(df: pd.DataFrame, out_dir: str) -> dict:
    print("\n[Step 2] Robustness regression …")
    report = []
    results = {}

    if "robustness" not in df.columns:
        msg = "ERROR: 'robustness' column not found in dataset."
        report.append(msg)
        with open(os.path.join(out_dir, "robustness_scaling_test.txt"), "w") as f:
            f.write("\n".join(report))
        raise KeyError(msg)

    df_fit = df.dropna(subset=["log_robustness", "log_r", "log_eta", "log_T", "NSS_z"]).copy()
    df_fit = df_fit[np.isfinite(df_fit["log_robustness"])]

    n_censored = (df["robustness"] <= 0).sum() if "robustness" in df.columns else 0
    report.append(f"Response: log(robustness + epsilon),  epsilon = {EPSILON}")
    report.append(f"Rows with robustness <= 0 (left-censored): {n_censored}")
    report.append(
        "\nNOTE on censoring: statsmodels (v0.14.x) does not include a Tobit model.\n"
        "Primary analysis uses OLS on log(robustness + eps), which regularizes the floor.\n"
        "A two-stage Heckman-style correction is also applied below as a sensitivity check.\n"
        "For a proper Tobit, consider linearmodels or scipy.optimize maximum-likelihood."
    )
    report.append(f"\nRows used in regression: {len(df_fit)}")

    formula = "log_robustness ~ log_r + log_eta + log_T + NSS_z"

    # ── Pooled OLS on log(robustness + eps) ───────────────────────────────────
    try:
        ols_model = smf.ols(formula, data=df_fit).fit()
        report.append("\n" + coef_table(ols_model, "Pooled OLS: log(robustness + eps) ~ log_r + log_eta + log_T + NSS_z"))
        report.append(f"  R² = {ols_model.rsquared:.4f},  adj-R² = {ols_model.rsquared_adj:.4f}")
        results["ols"] = ols_model
    except Exception as e:
        report.append(f"\nPooled OLS failed: {e}")
        raise RuntimeError(f"Step 2 OLS failed: {e}") from e

    # ── Mixed effects ──────────────────────────────────────────────────────────
    try:
        me_model = smf.mixedlm(formula, df_fit, groups=df_fit["pair_id"]).fit(
            reml=False, method="lbfgs"
        )
        report.append(f"\nMixed-effects (random intercept):\n{me_model.summary()}")
        results["mixed"] = me_model
    except Exception as e:
        report.append(f"\nMixed-effects fit failed: {e}")
        results["mixed"] = None

    # ── Two-stage Heckman-style sensitivity check ─────────────────────────────
    # Stage 1: probit whether robustness > median (selection)
    # Stage 2: OLS on selected sample + inverse Mills ratio
    report.append("\n--- Two-stage Heckman-style sensitivity check ---")
    report.append("(Method: Stage 1 probit on robustness > 0; Stage 2 OLS + Mills ratio)")
    try:
        df_heck = df_fit.copy()
        threshold = 0.0
        df_heck["selected"] = (df["robustness"].reindex(df_heck.index) > threshold).astype(float)
        probit_vars = ["log_r", "log_eta", "log_T", "NSS_z"]
        X1 = sm.add_constant(df_heck[probit_vars])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            probit = sm.Probit(df_heck["selected"], X1).fit(disp=False)
        xb  = probit.predict(X1, which="linear")
        phi = scipy_stats.norm.pdf(xb)
        Phi = scipy_stats.norm.cdf(xb)
        df_heck["mills"] = phi / np.clip(Phi, 1e-10, None)
        df_sel = df_heck[df_heck["selected"] == 1].copy()
        X2 = sm.add_constant(df_sel[probit_vars + ["mills"]])
        heck_ols = sm.OLS(df_sel["log_robustness"], X2).fit()
        report.append(heck_ols.summary().as_text())
        results["heckman"] = heck_ols
    except Exception as e:
        report.append(f"Heckman sensitivity check failed: {e}")
        results["heckman"] = None

    # ── Wald tests ─────────────────────────────────────────────────────────────
    wald_out = run_wald_tests(ols_model, "Robustness — log(robustness + eps)")
    report.append(wald_out["text"])
    results["wald"] = wald_out

    with open(os.path.join(out_dir, "robustness_scaling_test.txt"), "w") as f:
        f.write("\n".join(report))
    print(f"  Saved robustness_scaling_test.txt")

    return results


# ── Step 3: Saturation hypothesis check ───────────────────────────────────────
def step3_saturation_check(df: pd.DataFrame, out_dir: str) -> float:
    print("\n[Step 3] Saturation hypothesis check …")
    msg = (
        "SATURATION CHECK SKIPPED\n"
        "========================\n\n"
        "The saturation hypothesis requires per-row empirical ā₁·ā₂ values,\n"
        "computed from individual task accuracies a₁ and a₂ at each time step.\n\n"
        "DataSet_parallel.npy contains the following aggregates per (η, T, MC) cell:\n"
        "  - distances:  time-averaged utopia distance d̄u\n"
        "  - variations: robustness Δa₁\n"
        "  - lengths:    training length (number of gradient steps per phase)\n\n"
        "The per-step accuracy trajectories a₁(t), a₂(t) are NOT stored.\n"
        "Without these, ā₁·ā₂ cannot be recovered, and the saturation plot\n"
        "  ā₁·ā₂  vs  c₁ = 4^(-r)\n"
        "cannot be produced.\n\n"
        "To enable this check, re-run the training experiment saving per-step\n"
        "accuracy arrays of shape (n_steps,) per run.\n\n"
        "SATURATION FRACTION: Not computable from available data.\n"
    )
    with open(os.path.join(out_dir, "saturation_check_note.txt"), "w") as f:
        f.write(msg)
    print("  Skipped — per-step accuracy trajectories not available.")
    return np.nan


# ── Step 4: Per-pair M(nu) extraction ─────────────────────────────────────────
def step4_M_extraction(df: pd.DataFrame, out_dir: str) -> tuple:
    print("\n[Step 4] Per-pair M(ν) extraction …")

    df_fit = df.dropna(subset=["log_rT_eta", "log_robustness", "pair_id"]).copy()
    df_fit = df_fit[np.isfinite(df_fit["log_rT_eta"]) & np.isfinite(df_fit["log_robustness"])]

    rows = []
    for pid, grp in df_fit.groupby("pair_id"):
        if len(grp) < 3:
            continue
        try:
            X = sm.add_constant(grp["log_rT_eta"])
            m = sm.OLS(grp["log_robustness"], X).fit()
            log_M    = float(m.params["const"])
            slope    = float(m.params["log_rT_eta"])
            mean_nss = float(grp["NSS"].mean())
            rows.append({
                "pair_id":   pid,
                "log_M_hat": log_M,
                "M_hat":     float(np.exp(log_M)),
                "slope":     slope,
                "mean_NSS":  mean_nss,
                "n_obs":     len(grp),
                "R2":        float(m.rsquared),
            })
        except Exception as e:
            print(f"  WARNING: M extraction failed for pair {pid}: {e}")

    if not rows:
        raise RuntimeError("No per-pair M(nu) regressions succeeded.")

    m_df = pd.DataFrame(rows).sort_values("mean_NSS").reset_index(drop=True)
    m_df.to_csv(os.path.join(out_dir, "M_extraction.csv"), index=False)

    # Spearman rank correlation M_hat vs NSS
    spear = scipy_stats.spearmanr(m_df["M_hat"], m_df["mean_NSS"])
    spear_rho = float(spear.statistic)
    spear_pval = float(spear.pvalue)

    # Plot M_hat vs mean_NSS with linear trend
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(m_df["mean_NSS"], m_df["M_hat"], s=90, zorder=3, color="#2166ac")
    for _, row in m_df.iterrows():
        ax.annotate(str(row["pair_id"])[:8], (row["mean_NSS"], row["M_hat"]),
                    fontsize=7, xytext=(4, 3), textcoords="offset points")
    # Linear trend
    x_vals = m_df["mean_NSS"].values
    z = np.polyfit(x_vals, m_df["M_hat"].values, 1)
    x_line = np.linspace(x_vals.min(), x_vals.max(), 100)
    ax.plot(x_line, np.polyval(z, x_line), "r--", lw=1.5,
            label=f"Linear trend (slope = {z[0]:.4f})")
    ax.set_xlabel("Mean NSS (log₂ neutral-set probability)")
    ax.set_ylabel(r"$\hat{M}$ = exp(intercept of per-pair regression)")
    ax.set_title(
        r"Per-pair $\hat{M}(\nu)$ vs NSS"
        f"\nSpearman ρ = {spear_rho:.3f}, p = {spear_pval:.4g}"
    )
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "plots", "M_vs_NSS.png"), dpi=150)
    plt.close()

    print(f"  {len(rows)} pairs fitted.  Spearman ρ(M̂, NSS) = {spear_rho:.3f}  p = {spear_pval:.4g}")
    print(f"  Saved M_extraction.csv and plots/M_vs_NSS.png")

    return m_df, spear_rho, spear_pval


# ── Step 5: Underfitting diagnostic ───────────────────────────────────────────
def step5_underfitting_diagnostic(df: pd.DataFrame, out_dir: str) -> None:
    print("\n[Step 5] Underfitting diagnostic …")

    # Compute S0 = eta * T * r for each row
    df_d = df.copy()
    df_d["S0"] = df_d["eta"] * df_d["T"] * df_d["r"]

    # For each pair, find the smallest S0 value
    rows = []
    for pid, grp in df_d.groupby("pair_id"):
        cutoff = grp["S0"].quantile(0.10)   # bottom decile of S0 within pair
        corner = grp[grp["S0"] <= cutoff]
        rows.append({
            "pair_id":       pid,
            "mean_NSS":      float(grp["NSS"].mean()),
            "median_dU_low_S0": float(corner["dU"].median()),
            "S0_cutoff":     float(cutoff),
            "n_corner":      len(corner),
        })

    corner_df = pd.DataFrame(rows).sort_values("mean_NSS").reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(7, 5))
    colors_c, cmap_c = pair_color_map(corner_df.rename(columns={"pair_id": "pair_id"}))
    sc = ax.scatter(corner_df["mean_NSS"], corner_df["median_dU_low_S0"],
                    c=[PAIR_COLORS[i] for i in range(len(corner_df))], s=100, zorder=3)
    for _, row in corner_df.iterrows():
        ax.annotate(str(row["pair_id"])[:8], (row["mean_NSS"], row["median_dU_low_S0"]),
                    fontsize=7, xytext=(4, 3), textcoords="offset points")
    z = np.polyfit(corner_df["mean_NSS"], corner_df["median_dU_low_S0"], 1)
    x_line = np.linspace(corner_df["mean_NSS"].min(), corner_df["mean_NSS"].max(), 100)
    ax.plot(x_line, np.polyval(z, x_line), "k--", lw=1.2, label=f"Trend (slope={z[0]:.4f})")
    ax.set_xlabel("Mean NSS (log₂ neutral-set probability)")
    ax.set_ylabel("Median dU at smallest S₀ (bottom 10%)")
    ax.set_title("Underfitting corner: median dU at low ηTr vs NSS\n"
                 "(Theory: high dU at low NSS → underfitting story)")
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "plots", "underfitting_corner.png"), dpi=150)
    plt.close()

    print("  Saved plots/underfitting_corner.png")
    print("  NOTE: Per-step loss trajectories not available in DataSet_parallel.npy.")
    print("  The min_t ℓ_i(t) diagnostic (smoking-gun for underfitting) is skipped.")
    print("  To enable: re-run experiments saving per-phase minimum loss arrays.")

    # Write note about trajectory part
    note = (
        "UNDERFITTING DIAGNOSTIC: trajectory part SKIPPED\n"
        "=================================================\n\n"
        "The smoking-gun test requires min_t ℓᵢ(t) within the first phase for each run,\n"
        "plotted against ηTr faceted by pair. This requires per-step loss arrays.\n\n"
        "DataSet_parallel.npy provides only:\n"
        "  - distances (6×6×10 time-averaged d̄u)\n"
        "  - variations (6×6×10 robustness Δa₁)\n"
        "  - lengths   (6×6×10 training durations per phase, not per-step losses)\n\n"
        "The aggregate 'underfitting corner' plot (median dU at low S₀ vs NSS) is saved\n"
        "as plots/underfitting_corner.png. It provides indirect evidence for underfitting\n"
        "but cannot confirm the minimum-loss story.\n"
    )
    with open(os.path.join(out_dir, "underfitting_note.txt"), "w") as f:
        f.write(note)


# ── Step 6: Diagnostic plots colored by pair ─────────────────────────────────
def step6_diagnostic_plots_by_pair(
    df_fit_dU: pd.DataFrame, ols_dU,
    df_fit_rob: pd.DataFrame, ols_rob,
    out_dir: str
) -> None:
    print("\n[Step 6] Diagnostic plots colored by pair …")

    pairs = sorted(df_fit_dU["pair_id"].unique())
    cmap  = {p: PAIR_COLORS[i % len(PAIR_COLORS)] for i, p in enumerate(pairs)}

    def _make_diag(df_plot, model, response_label, filename):
        fitted    = model.fittedvalues
        residuals = model.resid
        observed  = pd.Series(model.model.endog, index=fitted.index)
        colors    = [cmap.get(p, "#888888") for p in df_plot.loc[fitted.index, "pair_id"]]

        fig, axes = plt.subplots(1, 2, figsize=(13, 5))

        # Observed vs predicted
        lo = min(fitted.min(), observed.min())
        hi = max(fitted.max(), observed.max())
        axes[0].scatter(fitted, observed, c=colors, alpha=0.45, s=10, edgecolors="none")
        axes[0].plot([lo, hi], [lo, hi], "k--", lw=1.2)
        axes[0].set_xlabel("Predicted")
        axes[0].set_ylabel("Observed")
        axes[0].set_title(f"Observed vs Predicted  ({response_label})")

        # Residuals vs fitted
        axes[1].scatter(fitted, residuals, c=colors, alpha=0.45, s=10, edgecolors="none")
        axes[1].axhline(0, color="k", lw=1.2, ls="--")
        axes[1].set_xlabel("Fitted")
        axes[1].set_ylabel("Residuals")
        axes[1].set_title(f"Residuals vs Fitted  ({response_label})")

        # Legend
        handles = [mlines.Line2D([0], [0], marker="o", color="w",
                                  markerfacecolor=cmap[p], markersize=8, label=str(p)[:12])
                   for p in pairs]
        axes[1].legend(handles=handles, title="pair_id", fontsize=6,
                       loc="upper right", ncol=2)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "plots", filename), dpi=150)
        plt.close()

    _make_diag(df_fit_dU,  ols_dU,  "log(dU − c3)",         "diag_dU_by_pair.png")
    _make_diag(df_fit_rob, ols_rob, "log(robustness + ε)", "diag_robustness_by_pair.png")
    print("  Saved plots/diag_dU_by_pair.png and plots/diag_robustness_by_pair.png")


# ── Step 7: Effect-size summary ───────────────────────────────────────────────
def step7_effect_sizes(df_fit: pd.DataFrame, ols_model, out_dir: str) -> pd.DataFrame:
    print("\n[Step 7] Effect-size summary …")

    predictors = ["log_r", "log_eta", "log_T", "NSS_z"]
    fixed_at   = {p: df_fit[p].median() for p in predictors}
    c3_median  = df_fit["c3"].median()

    rows = []
    for pred in predictors:
        p5  = df_fit[pred].quantile(0.05)
        p95 = df_fit[pred].quantile(0.95)
        rng = p95 - p5

        # Build a two-row prediction grid
        grid = pd.DataFrame({p: [fixed_at[p], fixed_at[p]] for p in predictors})
        grid.loc[0, pred] = p5
        grid.loc[1, pred] = p95

        y_hat = ols_model.predict(grid)          # log(dU - c3) predictions
        dU_p5  = float(np.exp(y_hat.iloc[0])) + c3_median
        dU_p95 = float(np.exp(y_hat.iloc[1])) + c3_median
        delta_dU = dU_p95 - dU_p5

        rows.append({
            "predictor":          pred,
            "range_5_95":         float(rng),
            "predicted_dU_change": float(delta_dU),
            "relative_to_c3":     float(delta_dU / c3_median) if c3_median > 0 else np.nan,
        })

    es_df = pd.DataFrame(rows)
    es_df.to_csv(os.path.join(out_dir, "effect_sizes.csv"), index=False)
    print("  Saved effect_sizes.csv")
    return es_df


# ── Summary markdown ──────────────────────────────────────────────────────────
def write_summary(
    ols_dU, wald_dU: dict,
    ols_rob, wald_rob: dict,
    spear_rho: float, spear_pval: float,
    sat_frac: float,
    es_df: pd.DataFrame,
    out_dir: str,
) -> None:

    lines = [
        "# Theory Refit — Summary",
        "",
        "## 1. Floor-subtracted dU regression: log(dU − c3) ~ log_r + log_eta + log_T + NSS_z",
        "",
        "### Coefficients (pooled OLS)",
        "| Parameter | Coef | 95% CI low | 95% CI high | p-value |",
        "|-----------|------|------------|-------------|---------|",
    ]
    coef_dU = ols_dU.params
    ci_dU   = ols_dU.conf_int()
    pval_dU = ols_dU.pvalues
    for name in coef_dU.index:
        lines.append(
            f"| {name} | {coef_dU[name]:.4f} | {ci_dU.loc[name,0]:.4f} | "
            f"{ci_dU.loc[name,1]:.4f} | {pval_dU[name]:.4g} |"
        )
    pj = wald_dU.get("joint_pvalue", np.nan)
    lines += [
        "",
        f"**Joint Wald test (β_log_r = β_log_eta = β_log_T = 1): p = {pj:.6g}**",
        f"- S0 collapse (β_log_eta = β_log_T): p = {wald_dU.get('s0_collapse_pvalue', np.nan):.6g}",
        f"- β_log_r = β_log_eta: p = {wald_dU.get('r_eta_pvalue', np.nan):.6g}",
        f"- R² = {ols_dU.rsquared:.4f}",
        "",
        "## 2. Robustness regression: log(robustness + ε) ~ log_r + log_eta + log_T + NSS_z",
        "",
        "### Coefficients (pooled OLS)",
        "| Parameter | Coef | 95% CI low | 95% CI high | p-value |",
        "|-----------|------|------------|-------------|---------|",
    ]
    coef_rob = ols_rob.params
    ci_rob   = ols_rob.conf_int()
    pval_rob = ols_rob.pvalues
    for name in coef_rob.index:
        lines.append(
            f"| {name} | {coef_rob[name]:.4f} | {ci_rob.loc[name,0]:.4f} | "
            f"{ci_rob.loc[name,1]:.4f} | {pval_rob[name]:.4g} |"
        )
    pj_r = wald_rob.get("joint_pvalue", np.nan)
    lines += [
        "",
        f"**Joint Wald test (β_log_r = β_log_eta = β_log_T = 1): p = {pj_r:.6g}**",
        f"- S0 collapse: p = {wald_rob.get('s0_collapse_pvalue', np.nan):.6g}",
        f"- β_log_r = β_log_eta: p = {wald_rob.get('r_eta_pvalue', np.nan):.6g}",
        f"- R² = {ols_rob.rsquared:.4f}",
        "",
        "## 3. Saturation hypothesis",
        "",
        f"Satisfaction fraction (ā₁ā₂ ≤ 1.05·c₁): **{sat_frac}** (not computable — see saturation_check_note.txt)",
        "",
        "## 4. Per-pair M(ν) vs NSS",
        "",
        f"Spearman ρ(M̂, NSS) = **{spear_rho:.4f}**  (p = {spear_pval:.4g})",
        f"Theory prediction: *negative* ρ (high NSS → low M).",
        "",
        "## 5. Effect sizes (dU regression, 5–95th percentile sweep)",
        "",
        "| Predictor | 5–95 range | ΔdU | ΔdU / c3_median |",
        "|-----------|-----------|-----|-----------------|",
    ]
    for _, row in es_df.iterrows():
        lines.append(
            f"| {row['predictor']} | {row['range_5_95']:.4f} | "
            f"{row['predicted_dU_change']:.4f} | {row['relative_to_c3']:.4f} |"
        )
    lines += [
        "",
        "## 6 & 7. Diagnostic plots",
        "See `plots/` subdirectory.",
    ]

    with open(os.path.join(out_dir, "summary.md"), "w") as f:
        f.write("\n".join(lines))
    print("\n  Saved summary.md")


# ── main ───────────────────────────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(description="Theory-driven scaling analysis")
    parser.add_argument("--dataset", default="data/DataSet_parallel.npy")
    parser.add_argument("--N", type=int, default=N_DEFAULT)
    args = parser.parse_args()

    os.makedirs(PLOTS_DIR, exist_ok=True)

    # ── Load ──────────────────────────────────────────────────────────────────
    print(f"\nLoading {args.dataset} …")
    df_raw = load_dataset(args.dataset)
    print(f"  Raw rows: {len(df_raw)}")

    col_dU  = "dU"
    col_eta = "eta"
    col_T   = "T"
    col_dH  = "dH"
    col_NSS = "NSS"

    # add_derived_columns from existing script (for r = dH/N)
    df = add_derived_columns(df_raw, args.N, col_dU, col_eta, col_T, col_dH, col_NSS)
    df = add_theory_columns(df)

    print(f"  Rows after loading: {len(df)}")
    print(f"  Pairs: {sorted(df['pair_id'].unique())}")
    print(f"  r range: [{df['r'].min():.4f}, {df['r'].max():.4f}]")
    print(f"  c3 range: [{df['c3'].min():.4f}, {df['c3'].max():.4f}]")
    print(f"  dU range:  [{df['dU'].min():.4f}, {df['dU'].max():.4f}]")
    if "robustness" in df.columns:
        print(f"  robustness range: [{df['robustness'].min():.6f}, {df['robustness'].max():.6f}]")

    # ── Step 1 ────────────────────────────────────────────────────────────────
    res_dU = step1_dU_regression(df, OUTPUT_DIR)

    # Reconstruct df_fit for dU (same filtering as step 1)
    mask_dU = (df["y_dU"] > 0) & df[["log_y_dU","log_r","log_eta","log_T","NSS_z"]].notna().all(axis=1)
    mask_dU = mask_dU & np.isfinite(df["log_y_dU"].fillna(-np.inf))
    df_fit_dU = df.loc[mask_dU].copy()

    # ── Step 2 ────────────────────────────────────────────────────────────────
    res_rob = step2_robustness_regression(df, OUTPUT_DIR)
    mask_rob = df[["log_robustness","log_r","log_eta","log_T","NSS_z"]].notna().all(axis=1)
    mask_rob = mask_rob & np.isfinite(df["log_robustness"].fillna(-np.inf))
    df_fit_rob = df.loc[mask_rob].copy()

    # ── Step 3 ────────────────────────────────────────────────────────────────
    sat_frac = step3_saturation_check(df, OUTPUT_DIR)

    # ── Step 4 ────────────────────────────────────────────────────────────────
    m_df, spear_rho, spear_pval = step4_M_extraction(df, OUTPUT_DIR)

    # ── Step 5 ────────────────────────────────────────────────────────────────
    step5_underfitting_diagnostic(df, OUTPUT_DIR)

    # ── Step 6 ────────────────────────────────────────────────────────────────
    step6_diagnostic_plots_by_pair(
        df_fit_dU,  res_dU["ols"],
        df_fit_rob, res_rob["ols"],
        OUTPUT_DIR,
    )

    # ── Step 7 ────────────────────────────────────────────────────────────────
    es_df = step7_effect_sizes(df_fit_dU, res_dU["ols"], OUTPUT_DIR)

    # ── Summary ───────────────────────────────────────────────────────────────
    write_summary(
        res_dU["ols"],  res_dU["wald"],
        res_rob["ols"], res_rob["wald"],
        spear_rho, spear_pval,
        sat_frac,
        es_df,
        OUTPUT_DIR,
    )

    print(f"\nAll outputs saved to: {OUTPUT_DIR}/")
    print("="*62)


if __name__ == "__main__":
    main()

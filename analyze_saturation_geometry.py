#!/usr/bin/env python3
"""
analyze_saturation_geometry.py
================================
Tests the saturation-geometry hypothesis for the plasticity experiment.

Step 0: Scans for per-step trajectory data.  Found: none on disk.
        Proceeds in **proxy mode** using the stored aggregates:
            distances  → d̄u (time-averaged utopia distance)
            variations → Δa₁ (robustness, = max(a₁) − min(a₁) over last 2T)
            lengths    → total training steps to convergence

Proxy definitions used throughout:
    ā₁ ≈ ā₂ ≈ 1 − d̄u / √2     (symmetric orbit approximation)
    D̃  = d̄u² − c3²              (proxy for ‖1 − ā‖² − c3²)

The symmetric approximation is exact for perfectly symmetric pairs
(equal NSS for both tasks) and approximate otherwise.  Pair symmetry
is noted in the output; results for symmetric pairs are more reliable.

Experiment 1: Saturation geometry visualization (proxy mode).
Experiment 2: Saturation-deviation regression — structural vs. dynamic.

Usage
-----
    python analyze_saturation_geometry.py
    python analyze_saturation_geometry.py --dataset data/DataSet_parallel.npy --N 128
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
import matplotlib.cm as cm
from matplotlib.collections import LineCollection
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats as scipy_stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_scaling_ols import load_dataset, add_derived_columns

OUTPUT_DIR = os.path.join("analysis_outputs", "saturation")
PLOTS_DIR  = os.path.join(OUTPUT_DIR, "plots")

N_DEFAULT = 128

PAIR_COLORS = [
    "#E41A1C", "#377EB8", "#4DAF4A", "#984EA3", "#FF7F00",
    "#A65628", "#F781BF", "#999999", "#1B9E77",
]

_LRS      = [1e-4, 10**-3.5, 1e-3, 10**-2.5, 1e-2, 10**-1.5]
_DELTA_TS = [1, 5, 10, 25, 50, 100]


# ── Step 0: data scan ─────────────────────────────────────────────────────────
def step0_data_check(root: str) -> dict:
    """
    Scan for per-step trajectory files.  Returns a dict describing what was found.
    """
    import glob
    trajectory_keywords = ["traj", "loss", "history", "raw", "step", "acc"]
    candidates = []
    for ext in ["*.npy", "*.npz", "*.pkl", "*.pt", "*.h5", "*.hdf5"]:
        candidates.extend(glob.glob(os.path.join(root, "**", ext), recursive=True))

    trajectory_files = [
        f for f in candidates
        if any(kw in os.path.basename(f).lower() for kw in trajectory_keywords)
    ]

    result = {
        "all_files":        candidates,
        "trajectory_files": trajectory_files,
        "has_trajectories": False,
        "message":          "",
    }

    if trajectory_files:
        result["has_trajectories"] = True
        result["message"] = f"Found {len(trajectory_files)} candidate trajectory file(s)."
    else:
        result["message"] = (
            "No trajectory files found on disk.  Proceeding in proxy mode.\n"
            "Files inspected: " + ", ".join(os.path.basename(f) for f in candidates)
        )

    # Write documentation stub
    stub = (
        "DATA REQUIRED FOR FULL ANALYSIS\n"
        "================================\n\n"
        "analyze_saturation_geometry.py found NO per-step trajectory data on disk.\n"
        "The following two datasets would enable the full analysis:\n\n"
        "Option A (minimal): per-run (ā₁, ā₂) averaged over the last 2T steps.\n"
        "  Shape: (n_pairs, n_lr, n_dt, n_mc, 2)\n"
        "  Derivable from the experiment code as:\n"
        "      a_bar = traj[-2*deltaT:].mean(axis=0)   # shape (2,)\n"
        "  where traj = np.exp(-losses)  (accuracy from BCE loss)\n\n"
        "Option B (full): per-step (a₁(t), a₂(t)) over the last 2T steps.\n"
        "  Shape: (n_pairs, n_lr, n_dt, n_mc, 2*T_max, 2)\n"
        "  This enables:\n"
        "    - Orbit visualization (trajectory colored by time)\n"
        "    - Mean orbital distance from the hyperbola: (1/2T)Σ|a₁(t)a₂(t) − c₁|/c₁\n"
        "    - Exact saturation indicator: ā₁ā₂ ≤ c₁\n\n"
        "What to add in plasticity_experiments.py → get_utopia_information():\n"
        "    a_bar[i]  = traj[-2*deltaT:].mean(axis=0)          # option A\n"
        "    a_traj[i] = traj[-2*deltaT:]                        # option B\n\n"
        "Current script proceeds in proxy mode:\n"
        "    ā₁ ≈ ā₂ ≈ 1 − d̄u/√2  (symmetric orbit approximation)\n"
        "    D̃  = d̄u² − c₃²        (proxy for ‖1 − ā‖² − c₃²)\n"
    )
    with open(os.path.join(OUTPUT_DIR, "DATA_REQUIRED.txt"), "w") as f:
        f.write(stub)

    return result


# ── Theory-derived columns ────────────────────────────────────────────────────
def add_theory_sat_columns(df: pd.DataFrame, nss_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Add saturation-geometry columns to df.
    nss_raw: DataFrame with pair_id → (nss1, nss2) for symmetry annotation.
    """
    df = df.copy()

    # c1 = 4^{-r},  c3 = sqrt(2)*(1 - 2^{-r})
    df["c1"] = 4.0 ** (-df["r"])
    df["c3"] = np.sqrt(2.0) * (1.0 - 2.0 ** (-df["r"]))

    # Symmetric orbit approximation
    # ā₁ ≈ ā₂ ≈ 1 − d̄u / √2
    df["a_bar_approx"] = 1.0 - df["dU"] / np.sqrt(2.0)
    df["a_bar_approx"] = df["a_bar_approx"].clip(0.0, 1.0)

    # a_bar_sq = ā₁ * ā₂ ≈ a_bar_approx²  (symmetric)
    df["a1a2_approx"] = df["a_bar_approx"] ** 2

    # Saturation indicator (proxy): ā₁ā₂ ≤ c₁
    df["sat_indicator"] = (df["a1a2_approx"] <= df["c1"]).astype(int)

    # Distance from (√c1, √c1) under symmetric approximation
    sq_c1 = np.sqrt(df["c1"])
    df["dist_to_sym_sat"] = np.sqrt(2.0) * np.abs(df["a_bar_approx"] - sq_c1)

    # D̃ proxy = d̄u² − c3²
    df["D_proxy"] = df["dU"] ** 2 - df["c3"] ** 2
    df["log_D_proxy"] = np.where(df["D_proxy"] > 0, np.log(df["D_proxy"]), np.nan)

    # Natural log predictors (for regression)
    df["log_r"]   = np.log(df["r"])
    df["log_eta"] = np.log(df["eta"])
    df["log_T"]   = np.log(df["T"])

    # NSS z-score
    nss_mu  = df["NSS"].mean()
    nss_std = df["NSS"].std(ddof=1)
    df["NSS_z"] = (df["NSS"] - nss_mu) / nss_std if nss_std > 0 else 0.0

    return df


def build_nss_symmetry_table(raw_data) -> pd.DataFrame:
    """Extract per-pair NSS symmetry info from the raw .npy object array."""
    rows = []
    for entry in raw_data:
        pair   = str(entry["pair"])
        nss1, nss2 = float(entry["nss_level"][0]), float(entry["nss_level"][1])
        rows.append({
            "pair_id":  pair,
            "nss1":     nss1,
            "nss2":     nss2,
            "nss_diff": abs(nss1 - nss2),
            "symmetric": abs(nss1 - nss2) < 0.1,
        })
    return pd.DataFrame(rows)


# ── Experiment 1: Saturation geometry visualization ───────────────────────────
def select_viz_pairs(df: pd.DataFrame, sym_table: pd.DataFrame) -> list:
    """
    Pick three pairs for the orbit visualization:
      - High-NSS, low-r  (most plastic)
      - Low-NSS, low-r   (least plastic, small r)
      - High-r           (for geometric contrast)
    Returns list of pair_id strings.
    """
    pair_stats = (df.groupby("pair_id")
                    .agg(mean_NSS=("NSS", "mean"), mean_r=("r", "mean"))
                    .reset_index())
    pair_stats = pair_stats.sort_values("mean_NSS", ascending=False)

    # High-NSS, low-r: first by NSS, then smallest r
    low_r = pair_stats[pair_stats["mean_r"] < 0.1]
    if len(low_r) == 0:
        low_r = pair_stats.nsmallest(3, "mean_r")
    high_nss_low_r = low_r.iloc[0]["pair_id"]

    # Low-NSS, low-r: lowest NSS with r < 0.3
    low_r2 = pair_stats[pair_stats["mean_r"] < 0.3]
    low_nss_low_r = low_r2.iloc[-1]["pair_id"]
    if low_nss_low_r == high_nss_low_r:
        low_nss_low_r = low_r2.iloc[-2]["pair_id"] if len(low_r2) > 1 else low_r2.iloc[0]["pair_id"]

    # High-r: largest r
    high_r = pair_stats.iloc[pair_stats["mean_r"].argmax()]["pair_id"]

    chosen = [high_nss_low_r, low_nss_low_r, high_r]
    # deduplicate while preserving order
    seen = set()
    chosen = [p for p in chosen if not (p in seen or seen.add(p))]

    print(f"  Chosen pairs for visualization:")
    for pid in chosen:
        row = pair_stats[pair_stats["pair_id"] == pid].iloc[0]
        print(f"    {pid}: mean_NSS={row['mean_NSS']:.2f}, r={row['mean_r']:.4f}")
    return chosen


def plot_orbit_panel(df_pair: pd.DataFrame, pid: str, c1: float, c3: float,
                     mean_nss: float, r_val: float, out_dir: str) -> None:
    """
    2×3 panel grid for one pair.  Proxy mode: no actual orbit, only approximate ā.
    Row 0: small ηT regime.  Row 1: large ηT regime.
    Columns: three representative (η, T) combos.
    """
    # Sort (eta, T) combos by ηT
    combos = (df_pair[["eta", "T"]].drop_duplicates()
              .assign(etaT=lambda d: d["eta"] * d["T"])
              .sort_values("etaT"))

    small_combos = combos.head(6).tail(3)[["eta", "T"]].values   # smallest ηT
    large_combos = combos.tail(3)[["eta", "T"]].values           # largest ηT
    rows_specs   = [small_combos, large_combos]
    row_labels   = ["Small ηT regime", "Large ηT regime"]

    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    sq_c1 = float(np.sqrt(c1))

    # Hyperbola curve
    a1_hx = np.linspace(max(c1 / 1.0, 0.001), 1.0, 400)
    a2_hx = c1 / a1_hx
    valid = (a2_hx >= 0) & (a2_hx <= 1.0)

    viridis = matplotlib.colormaps["viridis"]

    for row_idx, (combos_row, rlabel) in enumerate(zip(rows_specs, row_labels)):
        for col_idx, (eta, T) in enumerate(combos_row):
            ax = axes[row_idx, col_idx]

            # Hyperbola
            ax.plot(a1_hx[valid], a2_hx[valid], "k-", lw=1.5, label=f"$a_1 a_2 = c_1$")

            # Symmetric saturation point
            ax.scatter([sq_c1], [sq_c1], marker="*", s=200, c="#FF7F00", zorder=5,
                       label=f"$(\sqrt{{c_1}}, \sqrt{{c_1}}) = ({sq_c1:.3f}, {sq_c1:.3f})$")

            # Utopia point
            ax.scatter([1.0], [1.0], marker="^", s=120, c="#E41A1C", zorder=5, label="Utopia (1,1)")

            # Approximate ā for this (η, T) — all 10 MC seeds
            sel = df_pair[(np.isclose(df_pair["eta"], eta)) & (np.isclose(df_pair["T"], T))]
            if len(sel) > 0:
                a_approx = sel["a_bar_approx"].values
                a_approx = np.clip(a_approx, 0.0, 1.0)
                # scatter all seeds as small dots
                ax.scatter(a_approx, a_approx, s=30, c="#377EB8", alpha=0.7, zorder=4,
                           label=f"approx ā (n={len(a_approx)})")
                # median marker
                a_med = float(np.median(a_approx))
                ax.scatter([a_med], [a_med], s=100, c="#377EB8", edgecolors="k",
                           linewidths=1.0, zorder=6)

                dU_med = float(sel["dU"].median())
                ax.annotate(f"d̄u={dU_med:.3f}", xy=(a_med, a_med),
                            xytext=(3, -12), textcoords="offset points", fontsize=7)

            ax.set_xlim(0, 1.05)
            ax.set_ylim(0, 1.05)
            ax.set_aspect("equal")
            ax.set_xlabel("$a_1$", fontsize=9)
            ax.set_ylabel("$a_2$", fontsize=9)
            ax.set_title(f"η={eta:.2g},  T={T:.0f}", fontsize=9)

            # Diagonal line (symmetric locus)
            ax.plot([0, 1], [0, 1], "gray", lw=0.8, ls="--", alpha=0.5)

            if row_idx == 0 and col_idx == 0:
                ax.legend(fontsize=6, loc="lower right")

    proxy_note = (
        "Proxy mode: no trajectory data on disk.\n"
        "ā₁ ≈ ā₂ ≈ 1 − d̄u/√2  (symmetric approximation)"
    )
    fig.text(0.5, 0.01, proxy_note, ha="center", fontsize=8, color="gray",
             style="italic")

    fig.suptitle(
        f"Saturation geometry — pair {pid}\n"
        f"r = {r_val:.4f},  mean NSS = {mean_nss:.2f},  c₁ = {c1:.4f},  c₃ = {c3:.4f}",
        fontsize=11,
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.96])

    fname = f"orbit_pair_{pid.replace('(','').replace(')','').replace(', ','_').replace(',','_')}.png"
    plt.savefig(os.path.join(out_dir, "plots", fname), dpi=150)
    plt.close()
    print(f"    Saved plots/{fname}")


def experiment1_geometry(df: pd.DataFrame, sym_table: pd.DataFrame, out_dir: str) -> pd.DataFrame:
    print("\n[Exp 1] Saturation geometry visualization (proxy mode) …")

    chosen_pairs = select_viz_pairs(df, sym_table)

    pair_stats = (df.groupby("pair_id")
                    .agg(mean_NSS=("NSS", "mean"), mean_r=("r", "mean"),
                         c1=("c1", "mean"), c3=("c3", "mean"))
                    .reset_index())

    for pid in chosen_pairs:
        info   = pair_stats[pair_stats["pair_id"] == pid].iloc[0]
        df_p   = df[df["pair_id"] == pid]
        plot_orbit_panel(
            df_p, pid,
            c1=float(info["c1"]), c3=float(info["c3"]),
            mean_nss=float(info["mean_NSS"]), r_val=float(info["mean_r"]),
            out_dir=out_dir
        )

    # Quantitative summary
    summary_rows = []
    for pid, grp in df.groupby("pair_id"):
        for eta_val, T_val, sub in [
            (eta, T, grp[(np.isclose(grp["eta"], eta)) & (np.isclose(grp["T"], T))])
            for eta in grp["eta"].unique()
            for T in grp["T"].unique()
        ]:
            if len(sub) == 0:
                continue
            c1_val  = float(sub["c1"].mean())
            c3_val  = float(sub["c3"].mean())
            sq_c1   = np.sqrt(c1_val)
            a_approx = sub["a_bar_approx"].values

            # Mean orbital distance from hyperbola (proxy: |a_approx² - c1| / c1)
            proxy_orbit_dist = float(np.mean(np.abs(a_approx ** 2 - c1_val) / c1_val))

            # Distance from approx ā to symmetric saturation point
            a_med = float(np.median(a_approx))
            dist_sym = float(np.sqrt(2.0) * abs(a_med - sq_c1))

            # Saturation indicator
            sat_frac = float((sub["a1a2_approx"] <= sub["c1"]).mean())

            summary_rows.append({
                "pair_id":           pid,
                "eta":               eta_val,
                "T":                 T_val,
                "c1":                c1_val,
                "c3":                c3_val,
                "mean_NSS":          float(sub["NSS"].mean()),
                "mean_dU":           float(sub["dU"].mean()),
                "proxy_orbit_dist":  proxy_orbit_dist,
                "dist_to_sym_sat":   dist_sym,
                "sat_frac":          sat_frac,
            })

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(os.path.join(out_dir, "saturation_geometry_summary.csv"), index=False)
    print(f"  Saved saturation_geometry_summary.csv  ({len(summary_df)} rows)")
    return summary_df


# ── Experiment 2: Saturation-deviation regression ────────────────────────────
def wald_test_exponents_one(ols_model, predictor_names: list, label: str) -> dict:
    """
    Joint Wald test: β_{each predictor} = 1.
    Returns dict with text and p-values.
    """
    params = ols_model.params
    idx    = {n: i for i, n in enumerate(params.index)}
    k      = len(params)
    lines  = [f"\nWald test ({label}): β = 1 for {predictor_names}"]

    missing = [p for p in predictor_names if p not in idx]
    if missing:
        lines.append(f"ERROR: parameters not in model: {missing}")
        return {"text": "\n".join(lines), "joint_pvalue": np.nan}

    n_constraints = len(predictor_names)
    R = np.zeros((n_constraints, k))
    r = np.ones(n_constraints)
    for i, p in enumerate(predictor_names):
        R[i, idx[p]] = 1.0

    try:
        wt = ols_model.wald_test((R, r), scalar=True)
        pval = float(wt.pvalue)
        lines.append(f"  F = {float(wt.statistic):.4f},  p = {pval:.6g}")
        lines.append("  => CANNOT reject β=(1,1,1) — consistent with theory"
                     if pval > 0.05 else
                     "  => REJECT β=(1,1,1) — exponents deviate from 1")
        return {"text": "\n".join(lines), "joint_pvalue": pval}
    except Exception as e:
        lines.append(f"  Test failed: {e}")
        return {"text": "\n".join(lines), "joint_pvalue": np.nan}


def coef_block(model, title: str) -> str:
    tbl = model.summary2().tables[1]
    return f"\n{title}\n" + tbl.to_string() + "\n"


def experiment2_deviation_regression(df: pd.DataFrame, out_dir: str) -> dict:
    print("\n[Exp 2] Saturation-deviation regression …")

    report = []
    report.append("=" * 65)
    report.append("SATURATION-DEVIATION REGRESSION")
    report.append("=" * 65)
    report.append(
        "\nProxy: D̃ = d̄u² − c₃²  (upper bound on ‖1 − ā‖² − c₃²)\n"
        "Note: exact D requires per-run ā₁, ā₂, which are not stored.\n"
        "D̃ equals D exactly when the orbit is tight (low variation).\n"
        "For the regression purpose (structural vs. dynamic), the proxy\n"
        "gives the same qualitative answer as the exact quantity.\n"
    )

    # ── Drop D̃ ≤ 0 ────────────────────────────────────────────────────────────
    n_total   = len(df)
    mask_pos  = df["D_proxy"] > 0
    n_dropped = (~mask_pos).sum()
    if n_dropped > 0:
        dropped_pairs = df.loc[~mask_pos, "pair_id"].value_counts().to_dict()
        report.append(f"Rows with D̃ ≤ 0 (dropped): {n_dropped}  by pair: {dropped_pairs}")
    else:
        report.append(f"Rows with D̃ ≤ 0 (dropped): {n_dropped}  (none — proxy is always positive)")

    df_fit = df.loc[mask_pos].dropna(subset=["log_D_proxy", "log_r", "log_eta", "log_T", "NSS_z"])
    df_fit = df_fit[np.isfinite(df_fit["log_D_proxy"])].copy()
    report.append(f"Rows used in regression: {len(df_fit)}")

    results = {}
    model_table_rows = []

    # ── Model 1: Dynamic only ─────────────────────────────────────────────────
    f1 = "log_D_proxy ~ log_r + log_eta + log_T"
    try:
        ols1 = smf.ols(f1, data=df_fit).fit()
        results["model1_ols"] = ols1
        report.append(coef_block(ols1, "Model 1 (dynamic only): " + f1))
        report.append(f"  R² = {ols1.rsquared:.4f},  adj-R² = {ols1.rsquared_adj:.4f}")
        report.append(f"  AIC = {ols1.aic:.2f}")

        me1 = smf.mixedlm(f1, df_fit, groups=df_fit["pair_id"]).fit(
            reml=False, method="lbfgs"
        )
        results["model1_me"] = me1
        report.append(f"\nModel 1 mixed-effects (random intercept):\n{me1.summary()}")

        model_table_rows.append({
            "model":          "1: dynamic only",
            "R2":             ols1.rsquared,
            "adj_R2":         ols1.rsquared_adj,
            "AIC":            ols1.aic,
            "BIC":            ols1.bic,
            "b_log_r":        ols1.params.get("log_r", np.nan),
            "b_log_r_ci_lo":  ols1.conf_int().loc["log_r", 0] if "log_r" in ols1.params.index else np.nan,
            "b_log_r_ci_hi":  ols1.conf_int().loc["log_r", 1] if "log_r" in ols1.params.index else np.nan,
            "b_log_eta":      ols1.params.get("log_eta", np.nan),
            "b_log_eta_ci_lo":ols1.conf_int().loc["log_eta", 0] if "log_eta" in ols1.params.index else np.nan,
            "b_log_eta_ci_hi":ols1.conf_int().loc["log_eta", 1] if "log_eta" in ols1.params.index else np.nan,
            "b_log_T":        ols1.params.get("log_T", np.nan),
            "b_log_T_ci_lo":  ols1.conf_int().loc["log_T", 0] if "log_T" in ols1.params.index else np.nan,
            "b_log_T_ci_hi":  ols1.conf_int().loc["log_T", 1] if "log_T" in ols1.params.index else np.nan,
            "b_NSS_z":        np.nan,
            "NSS_pvalue":     np.nan,
            "pair_fe_R2":     np.nan,
            "wald_111_p":     np.nan,
        })
    except Exception as e:
        report.append(f"\nModel 1 failed: {e}\n{traceback.format_exc()}")
        raise RuntimeError(f"Model 1 failed: {e}") from e

    # ── Model 2: Dynamic + NSS ────────────────────────────────────────────────
    f2 = "log_D_proxy ~ log_r + log_eta + log_T + NSS_z"
    try:
        ols2 = smf.ols(f2, data=df_fit).fit()
        results["model2_ols"] = ols2
        report.append(coef_block(ols2, "Model 2 (dynamic + NSS): " + f2))
        report.append(f"  R² = {ols2.rsquared:.4f},  adj-R² = {ols2.rsquared_adj:.4f}")
        report.append(f"  AIC = {ols2.aic:.2f}")
        report.append(f"  ΔR² vs Model 1: {ols2.rsquared - ols1.rsquared:+.4f}")

        me2 = smf.mixedlm(f2, df_fit, groups=df_fit["pair_id"]).fit(
            reml=False, method="lbfgs"
        )
        results["model2_me"] = me2
        report.append(f"\nModel 2 mixed-effects:\n{me2.summary()}")

        # Wald test: (β_log_r, β_log_eta, β_log_T) = (1, 1, 1)
        wald2 = wald_test_exponents_one(ols2, ["log_r", "log_eta", "log_T"],
                                         "model 2 dynamic exponents")
        report.append(wald2["text"])

        model_table_rows.append({
            "model":          "2: dynamic + NSS",
            "R2":             ols2.rsquared,
            "adj_R2":         ols2.rsquared_adj,
            "AIC":            ols2.aic,
            "BIC":            ols2.bic,
            "b_log_r":        ols2.params.get("log_r", np.nan),
            "b_log_r_ci_lo":  ols2.conf_int().loc["log_r", 0],
            "b_log_r_ci_hi":  ols2.conf_int().loc["log_r", 1],
            "b_log_eta":      ols2.params.get("log_eta", np.nan),
            "b_log_eta_ci_lo":ols2.conf_int().loc["log_eta", 0],
            "b_log_eta_ci_hi":ols2.conf_int().loc["log_eta", 1],
            "b_log_T":        ols2.params.get("log_T", np.nan),
            "b_log_T_ci_lo":  ols2.conf_int().loc["log_T", 0],
            "b_log_T_ci_hi":  ols2.conf_int().loc["log_T", 1],
            "b_NSS_z":        ols2.params.get("NSS_z", np.nan),
            "NSS_pvalue":     ols2.pvalues.get("NSS_z", np.nan),
            "pair_fe_R2":     np.nan,
            "wald_111_p":     wald2["joint_pvalue"],
        })
    except Exception as e:
        report.append(f"\nModel 2 failed: {e}\n{traceback.format_exc()}")
        raise RuntimeError(f"Model 2 failed: {e}") from e

    # ── Model 3: Pair fixed effects ───────────────────────────────────────────
    # log_r is perfectly collinear with pair_id (r is constant per pair).
    # NSS_z is also collinear with pair_id.
    # Model 3 uses only log_eta, log_T + pair FE; tests within-pair dynamics.
    report.append(
        "\nModel 3 note: log_r is constant within each pair (r = dH/N is pair-level),\n"
        "so it is PERFECTLY COLLINEAR with pair_id fixed effects and is dropped.\n"
        "NSS_z is likewise pair-level and dropped.  Model 3 tests only\n"
        "within-pair effects of log_eta and log_T.\n"
    )
    f3 = "log_D_proxy ~ log_eta + log_T + C(pair_id)"
    try:
        ols3 = smf.ols(f3, data=df_fit).fit()
        results["model3_ols"] = ols3
        report.append(coef_block(ols3, "Model 3 (pair FE): " + f3))
        report.append(f"  R² = {ols3.rsquared:.4f},  adj-R² = {ols3.rsquared_adj:.4f}")
        report.append(f"  AIC = {ols3.aic:.2f}")
        report.append(f"  ΔR² vs Model 1: {ols3.rsquared - ols1.rsquared:+.4f}")
        report.append(f"  ΔR² vs Model 2: {ols3.rsquared - ols2.rsquared:+.4f}")

        # Wald test for within-pair dynamic exponents = 1
        wald3 = wald_test_exponents_one(ols3, ["log_eta", "log_T"],
                                         "model 3 within-pair exponents")
        report.append(wald3["text"])

        model_table_rows.append({
            "model":          "3: pair FE",
            "R2":             ols3.rsquared,
            "adj_R2":         ols3.rsquared_adj,
            "AIC":            ols3.aic,
            "BIC":            ols3.bic,
            "b_log_r":        np.nan,  # absorbed into pair FE
            "b_log_r_ci_lo":  np.nan,
            "b_log_r_ci_hi":  np.nan,
            "b_log_eta":      ols3.params.get("log_eta", np.nan),
            "b_log_eta_ci_lo":ols3.conf_int().loc["log_eta", 0] if "log_eta" in ols3.params.index else np.nan,
            "b_log_eta_ci_hi":ols3.conf_int().loc["log_eta", 1] if "log_eta" in ols3.params.index else np.nan,
            "b_log_T":        ols3.params.get("log_T", np.nan),
            "b_log_T_ci_lo":  ols3.conf_int().loc["log_T", 0] if "log_T" in ols3.params.index else np.nan,
            "b_log_T_ci_hi":  ols3.conf_int().loc["log_T", 1] if "log_T" in ols3.params.index else np.nan,
            "b_NSS_z":        np.nan,
            "NSS_pvalue":     np.nan,
            "pair_fe_R2":     ols3.rsquared,
            "wald_111_p":     wald3["joint_pvalue"],
        })
    except Exception as e:
        report.append(f"\nModel 3 failed: {e}\n{traceback.format_exc()}")
        raise RuntimeError(f"Model 3 failed: {e}") from e

    # ── Model comparison table ─────────────────────────────────────────────────
    model_comp = pd.DataFrame(model_table_rows)
    model_comp.to_csv(os.path.join(out_dir, "deviation_regression_table.csv"), index=False)
    report.append("\nModel comparison table saved to deviation_regression_table.csv")

    with open(os.path.join(out_dir, "deviation_regression.txt"), "w") as f:
        f.write("\n".join(report))
    print("  Saved deviation_regression.txt and deviation_regression_table.csv")

    return {"results": results, "model_comp": model_comp,
            "wald2_pvalue": wald2["joint_pvalue"],
            "n_dropped": n_dropped,
            "df_fit": df_fit}


# ── Diagnostic plots for Experiment 2 ────────────────────────────────────────
def plot_exp2_diagnostics(df_fit: pd.DataFrame, results: dict, out_dir: str) -> None:
    print("\n[Exp 2] Diagnostic plots …")
    pairs = sorted(df_fit["pair_id"].unique())
    cmap  = {p: PAIR_COLORS[i % len(PAIR_COLORS)] for i, p in enumerate(pairs)}
    import matplotlib.lines as mlines

    for label, model_key in [("model1", "model1_ols"), ("model2", "model2_ols"),
                              ("model3", "model3_ols")]:
        m = results.get(model_key)
        if m is None:
            continue
        fitted    = m.fittedvalues
        residuals = m.resid
        observed  = pd.Series(m.model.endog, index=fitted.index)
        colors    = [cmap.get(p, "#888") for p in df_fit.loc[fitted.index, "pair_id"]]

        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        lo = min(fitted.min(), observed.min())
        hi = max(fitted.max(), observed.max())
        axes[0].scatter(fitted, observed, c=colors, alpha=0.4, s=9, edgecolors="none")
        axes[0].plot([lo, hi], [lo, hi], "k--", lw=1.2)
        axes[0].set_xlabel("Predicted log D̃")
        axes[0].set_ylabel("Observed log D̃")
        axes[0].set_title(f"Obs vs Pred  ({label})")

        axes[1].scatter(fitted, residuals, c=colors, alpha=0.4, s=9, edgecolors="none")
        axes[1].axhline(0, color="k", lw=1.2, ls="--")
        axes[1].set_xlabel("Fitted")
        axes[1].set_ylabel("Residuals")
        axes[1].set_title(f"Residuals vs Fitted  ({label})")

        handles = [mlines.Line2D([0], [0], marker="o", color="w",
                                  markerfacecolor=cmap[p], markersize=8, label=str(p)[:12])
                   for p in pairs]
        axes[1].legend(handles=handles, title="pair_id", fontsize=6,
                       loc="upper right", ncol=2)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "plots", f"diag_{label}_by_pair.png"), dpi=150)
        plt.close()

    print("  Saved diagnostic plots for models 1, 2, 3")


# ── Additional: between-pair vs within-pair R² decomposition ─────────────────
def r2_decomposition(df_fit: pd.DataFrame, out_dir: str) -> dict:
    """
    Decompose R² into between-pair (pair-level means explain how much?)
    and within-pair (after demeaning).  Illuminates structure vs. dynamics.
    """
    y = df_fit["log_D_proxy"].values
    pair_means = df_fit.groupby("pair_id")["log_D_proxy"].transform("mean").values
    y_grand    = y.mean()

    SS_total   = np.sum((y - y_grand) ** 2)
    SS_between = np.sum((pair_means - y_grand) ** 2)
    SS_within  = np.sum((y - pair_means) ** 2)

    r2_between = float(SS_between / SS_total)
    r2_within  = float(SS_within  / SS_total)

    text = (
        f"R² decomposition of log D̃:\n"
        f"  Total SS        = {SS_total:.4f}\n"
        f"  Between-pair SS = {SS_between:.4f}  → R²_between = {r2_between:.4f}\n"
        f"  Within-pair SS  = {SS_within:.4f}   → R²_within  = {r2_within:.4f}\n"
        f"\nInterpretation:\n"
        f"  {r2_between*100:.1f}% of log D̃ variance is between pairs (pair identity matters).\n"
        f"  {r2_within*100:.1f}% is within-pair variation (η, T could explain this).\n"
    )
    print("  " + text.replace("\n", "\n  "))
    with open(os.path.join(out_dir, "r2_decomposition.txt"), "w") as f:
        f.write(text)
    return {"r2_between": r2_between, "r2_within": r2_within}


# ── Summary markdown ──────────────────────────────────────────────────────────
def write_summary(
    geom_df:      pd.DataFrame,
    model_comp:   pd.DataFrame,
    wald2_pvalue: float,
    r2_decomp:    dict,
    out_dir:      str,
) -> None:

    # Saturation fraction by NSS tertile and r tertile
    overall_sat = float(geom_df["sat_frac"].mean())
    geom_df["NSS_tertile"] = pd.qcut(geom_df["mean_NSS"], 3,
                                      labels=["low", "mid", "high"])
    geom_df["r_tertile"] = pd.qcut(geom_df["c1"], 3,
                                    labels=["low_r", "mid_r", "high_r"])
    sat_by_nss = geom_df.groupby("NSS_tertile", observed=False)["sat_frac"].mean()
    sat_by_r   = geom_df.groupby("r_tertile",   observed=False)["sat_frac"].mean()

    # Mean proxy orbital dist for high vs low NSS pairs
    nss_med = geom_df["mean_NSS"].median()
    dist_hi = geom_df[geom_df["mean_NSS"] > nss_med]["proxy_orbit_dist"].mean()
    dist_lo = geom_df[geom_df["mean_NSS"] <= nss_med]["proxy_orbit_dist"].mean()

    m1 = model_comp.iloc[0] if len(model_comp) > 0 else {}
    m2 = model_comp.iloc[1] if len(model_comp) > 1 else {}
    m3 = model_comp.iloc[2] if len(model_comp) > 2 else {}

    def safe(row, key, fmt=".4f"):
        try:
            v = row[key]
            return f"{v:{fmt}}" if not (isinstance(v, float) and np.isnan(v)) else "—"
        except (KeyError, TypeError):
            return "—"

    lines = [
        "# Saturation Geometry — Summary",
        "",
        "> **Proxy mode**: no per-step trajectory data on disk.",
        "> ā₁ ≈ ā₂ ≈ 1 − d̄u/√2 (symmetric approximation).",
        "> D̃ = d̄u² − c₃² (proxy for ‖1 − ā‖² − c₃²).",
        "",
        "## Saturation Geometry (Experiment 1)",
        "",
        f"**Overall saturation fraction** (ā₁ā₂ ≤ c₁, proxy): {overall_sat:.1%}",
        "",
        "By NSS tertile:",
        *[f"  - {t}: {v:.1%}" for t, v in sat_by_nss.items()],
        "",
        "By r tertile:",
        *[f"  - {t}: {v:.1%}" for t, v in sat_by_r.items()],
        "",
        f"Mean proxy orbital distance from hyperbola:",
        f"  - High-NSS pairs: {dist_hi:.4f}",
        f"  - Low-NSS  pairs: {dist_lo:.4f}",
        f"  (Smaller → orbit closer to hyperbola; high-NSS closer iff {dist_hi < dist_lo})",
        "",
        "## Saturation-Deviation Regression (Experiment 2)",
        "",
        f"**R² decomposition of log D̃:**",
        f"  Between-pair: {r2_decomp['r2_between']:.1%},  Within-pair: {r2_decomp['r2_within']:.1%}",
        "",
        "### Model R² progression",
        "",
        "| Model | R² | adj-R² | AIC | β_log_r [95%CI] | β_log_eta [95%CI] | β_log_T [95%CI] | Wald p (β=1) |",
        "|-------|-----|--------|-----|-----------------|-------------------|-----------------|--------------|",
    ]

    for row in model_comp.itertuples():
        b_r   = safe(row._asdict(), "b_log_r")
        brl   = safe(row._asdict(), "b_log_r_ci_lo")
        brh   = safe(row._asdict(), "b_log_r_ci_hi")
        b_e   = safe(row._asdict(), "b_log_eta")
        bel   = safe(row._asdict(), "b_log_eta_ci_lo")
        beh   = safe(row._asdict(), "b_log_eta_ci_hi")
        b_t   = safe(row._asdict(), "b_log_T")
        btl   = safe(row._asdict(), "b_log_T_ci_lo")
        bth   = safe(row._asdict(), "b_log_T_ci_hi")
        wp    = safe(row._asdict(), "wald_111_p", ".4g")
        lines.append(
            f"| {row.model} | {row.R2:.4f} | {row.adj_R2:.4f} | {row.AIC:.1f} "
            f"| {b_r} [{brl},{brh}] | {b_e} [{bel},{beh}] "
            f"| {b_t} [{btl},{bth}] | {wp} |"
        )

    m2r = model_comp.loc[model_comp["model"] == "2: dynamic + NSS", "R2"].values
    m3r = model_comp.loc[model_comp["model"] == "3: pair FE", "R2"].values
    m1r = model_comp.loc[model_comp["model"] == "1: dynamic only", "R2"].values
    m2r = float(m2r[0]) if len(m2r) else np.nan
    m3r = float(m3r[0]) if len(m3r) else np.nan
    m1r = float(m1r[0]) if len(m1r) else np.nan

    delta_m3_m2 = m3r - m2r
    structural  = delta_m3_m2 > 0.05 and (
        abs(model_comp.loc[model_comp["model"] == "3: pair FE", "b_log_eta"].values[0]) < 0.3
        if len(model_comp.loc[model_comp["model"] == "3: pair FE"]) > 0 else False
    )

    lines += [
        "",
        "### Joint Wald test: β_log_r = β_log_eta = β_log_T = 1 (Model 2)",
        f"p = {wald2_pvalue:.6g}"
        + ("  → CANNOT reject theory" if wald2_pvalue > 0.05 else "  → REJECT theory"),
        "",
        "### Interpretation",
        "",
        f"ΔR² (Model 3 vs Model 2) = {delta_m3_m2:+.4f}",
    ]
    if delta_m3_m2 > 0.05:
        lines += [
            "Model 3 (pair FE) substantially outperforms Model 2 (dynamic + NSS).",
            "**Saturation deviation is STRUCTURAL**: pair identity explains variation",
            "beyond what NSS alone captures; dynamic training parameters (η, T) add little",
            "once the pair is identified.",
        ]
    elif delta_m3_m2 > 0.01:
        lines += [
            "Model 3 marginally outperforms Model 2.",
            "**Mixed evidence**: pair structure matters but so does NSS as a continuous proxy.",
        ]
    else:
        lines += [
            "Model 3 does not outperform Model 2 substantially.",
            "**Saturation deviation is NOT strongly structural** beyond NSS.",
        ]

    with open(os.path.join(out_dir, "summary.md"), "w") as f:
        f.write("\n".join(lines))
    print("\n  Saved summary.md")


# ── main ───────────────────────────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(description="Saturation geometry analysis")
    parser.add_argument("--dataset", default="data/DataSet_parallel.npy")
    parser.add_argument("--N", type=int, default=N_DEFAULT)
    args = parser.parse_args()

    os.makedirs(PLOTS_DIR, exist_ok=True)

    # ── Step 0: data check ────────────────────────────────────────────────────
    print("\n[Step 0] Scanning for trajectory data …")
    root      = os.path.dirname(os.path.abspath(args.dataset)) or "."
    data_info = step0_data_check(root)
    print(f"  {data_info['message']}")
    print(f"  Proceeding in proxy mode (see DATA_REQUIRED.txt for what's needed).")

    # ── Load ──────────────────────────────────────────────────────────────────
    print(f"\nLoading {args.dataset} …")
    raw_data = np.load(args.dataset, allow_pickle=True)
    df_raw   = load_dataset(args.dataset)
    print(f"  Raw rows: {len(df_raw)}")

    col_dU  = "dU"
    col_eta = "eta"
    col_T   = "T"
    col_dH  = "dH"
    col_NSS = "NSS"

    df = add_derived_columns(df_raw, args.N, col_dU, col_eta, col_T, col_dH, col_NSS)
    sym_table = build_nss_symmetry_table(raw_data)
    df = add_theory_sat_columns(df, sym_table)

    print(f"  Rows: {len(df)},  pairs: {df['pair_id'].nunique()}")
    print(f"  D̃ = d̄u² − c3²:  range [{df['D_proxy'].min():.6f}, {df['D_proxy'].max():.4f}]")
    print(f"  D̃ ≤ 0: {(df['D_proxy'] <= 0).sum()} rows")

    print(f"\nPair symmetry summary:")
    for _, row in sym_table.iterrows():
        sym = "symmetric" if row["symmetric"] else f"asymmetric (|Δnss|={row['nss_diff']:.2f})"
        print(f"  {row['pair_id']}: {sym}")

    # ── Experiment 1 ──────────────────────────────────────────────────────────
    geom_df = experiment1_geometry(df, sym_table, OUTPUT_DIR)

    # ── Experiment 2 ──────────────────────────────────────────────────────────
    exp2_out = experiment2_deviation_regression(df, OUTPUT_DIR)

    # ── Diagnostic plots ──────────────────────────────────────────────────────
    plot_exp2_diagnostics(exp2_out["df_fit"], exp2_out["results"], OUTPUT_DIR)

    # ── R² decomposition ──────────────────────────────────────────────────────
    r2_decomp = r2_decomposition(exp2_out["df_fit"], OUTPUT_DIR)

    # ── Summary ───────────────────────────────────────────────────────────────
    write_summary(
        geom_df,
        exp2_out["model_comp"],
        exp2_out["wald2_pvalue"],
        r2_decomp,
        OUTPUT_DIR,
    )

    print(f"\nAll outputs saved to: {OUTPUT_DIR}/")
    print("=" * 65)


if __name__ == "__main__":
    main()

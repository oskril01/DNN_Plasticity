#!/usr/bin/env python3
"""
figure_52_robustness.py
========================
Figure for Section 5.2 — Robustness Scaling.

Panel:
  (a) Observed log10(Δa1) vs log10(S0), coloured by `color_by`

Output: figures/fig52_robustness.pdf  and  .png  (300 dpi)
"""

import os
import sys
import warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
import statsmodels.formula.api as smf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_scaling_ols import load_dataset, add_derived_columns

# ── Output ────────────────────────────────────────────────────────────────────
os.makedirs("figures", exist_ok=True)
OUT_PDF = os.path.join("figures", "fig52_robustness.pdf")
OUT_PNG = os.path.join("figures", "fig52_robustness.png")

N       = 128
EPSILON = 1e-3
FS      = 16
FIGSIZE = (6,6)

linesize = 2

# ── Color-by selection ────────────────────────────────────────────────────────
COLOR_BY        = "NSS"
COLOR_CMAP      = "viridis"
# COLOR_BAR_LABEL = r"$\log_2 \mathrm{NSS}(f)$"

# ── Style ─────────────────────────────────────────────────────────────────────
matplotlib.rcParams.update({
    "font.family":       "DejaVu Sans",
    "font.size":         FS,
    "axes.labelsize":    FS,
    "xtick.labelsize":   FS - 1,
    "ytick.labelsize":   FS - 1,
    "legend.fontsize":   FS - 1,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.grid":         False,
    "grid.color":        "#DDDDDD",
    "grid.linewidth":    0.6,
    "grid.linestyle":    "-",
    "pdf.fonttype":      42,
    "ps.fonttype":       42,
})

# ── Load & prepare ────────────────────────────────────────────────────────────
print("Loading data …")
df = load_dataset("data/DataSet_parallel.npy")
df = add_derived_columns(df, N, "dU", "eta", "T", "dH", "NSS")

# Natural log predictors
df["log_r"]   = np.log(df["r"])
df["log_eta"] = np.log(df["eta"].astype(float))
df["log_T"]   = np.log(df["T"].astype(float))

# Display-scale (log10) quantities
df["S0"]           = df["r"] * df["eta"].astype(float) * df["T"].astype(float)
df["log10_S0"]     = np.log10(df["S0"])
df["log10_robust"] = np.log10(df["robustness"].astype(float) + EPSILON)

# Response for regression
df["log_robustness"] = np.log(df["robustness"].astype(float) + EPSILON)

# Derived color columns
df["eta*T"] = df["eta"].astype(float) * df["T"].astype(float)

# NSS z-score
nss_mu  = df["NSS"].mean()
nss_std = df["NSS"].std(ddof=1)
df["NSS_z"] = (df["NSS"] - nss_mu) / nss_std

df = df.dropna(subset=["log_r", "log_eta", "log_T", "NSS_z",
                        "log_robustness", "log10_S0", "log10_robust"])
df = df[np.isfinite(df["log_robustness"]) & np.isfinite(df["log10_S0"])]
print(f"  {len(df)} rows, {df['pair_id'].nunique()} pairs")

# ── Fit model ─────────────────────────────────────────────────────────────────
formula    = "log_robustness ~ log_r + log_eta + log_T + NSS_z"
fit_method = "Mixed-effects"

try:
    me = smf.mixedlm(formula, df, groups=df["pair_id"]).fit(
        reml=False, method="lbfgs"
    )
    b0    = float(me.fe_params["Intercept"])
    b_r   = float(me.fe_params["log_r"])
    b_eta = float(me.fe_params["log_eta"])
    b_T   = float(me.fe_params["log_T"])
    b_nss = float(me.fe_params["NSS_z"])
    print(f"  MixedLM: b_r={b_r:.3f}  b_eta={b_eta:.3f}  b_T={b_T:.3f}  b_nss={b_nss:.4f}")
except Exception as e:
    warnings.warn(f"MixedLM failed ({e}); falling back to pooled OLS.")
    fit_method = "OLS (MixedLM fallback)"
    ols = smf.ols(formula, data=df).fit()
    b0    = float(ols.params["Intercept"])
    b_r   = float(ols.params["log_r"])
    b_eta = float(ols.params["log_eta"])
    b_T   = float(ols.params["log_T"])
    b_nss = float(ols.params["NSS_z"])

# Fixed reference values (natural log scale)
log_r_med    = float(df["log_r"].median())
log_eta_med  = float(df["log_eta"].median())
log_T_med    = float(df["log_T"].median())
log10_S0_med = float(df["log10_S0"].median())

# Predicted log(Δa1) at the grand median, NSS_z = 0
pred_med_ln    = b0 + b_r*log_r_med + b_eta*log_eta_med + b_T*log_T_med
pred_med_log10 = pred_med_ln / np.log(10)

print(f"  [{fit_method}]  pred_med_log10={pred_med_log10:.3f}")

# ── Figure ────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=FIGSIZE)

# color_vals = df[COLOR_BY].astype(float)
sc = ax.scatter(
    df["log10_S0"], df["log10_robust"],
    c='grey', #cmap=COLOR_CMAP,
    alpha=0.4, s=8, linewidths=0, rasterized=True,
)
# divider = make_axes_locatable(ax)
# cax     = divider.append_axes("right", size="5%", pad=0.06)
# cb      = fig.colorbar(sc, cax=cax)
# cb.set_label(COLOR_BAR_LABEL, fontsize=FS - 1)
# cb.ax.tick_params(labelsize=FS - 2)

# ── Overlay lines ─────────────────────────────────────────────────────────────
x_lo, x_hi   = np.percentile(df["log10_S0"], [2, 98])
x_line        = np.linspace(-6, 0, 200)
avg_slope     = (b_r + b_eta + b_T) / 3

# Fitted line: fix log_r = median; split log(ηT) equally between log_η and log_T
fit_ln = np.empty(200)
for i, x in enumerate(x_line):
    log_S0_nat    = x * np.log(10)          # log(S0) in natural units
    log_etaT_half = (log_S0_nat - log_r_med) / 2.0
    fit_ln[i]     = b0 + b_r * log_r_med + b_eta * log_etaT_half + b_T * log_etaT_half
fit_log10 = fit_ln / np.log(10)

ax.plot(x_line, fit_log10, color="black", linewidth=linesize,
        label=rf"$\hat{{\beta}} = {avg_slope:.2f}$")

# Theory slope-1 line anchored at median
anchor_x = log10_S0_med
anchor_y = pred_med_log10
ax.plot(x_line, anchor_y + (x_line - anchor_x),
        color="black", linewidth=linesize, linestyle="--",
        label="Theory = 1")

ax.legend(loc = 'upper left', frameon=True, fontsize=FS - 1)

ax.set_xlabel(r"$\log_{10} (\eta rT)$", fontsize=FS)
ax.set_ylabel(r"$\log_{10} \Delta a_1$", fontsize=FS)

ax.set_ylim(-3.1, 0.1)

# ── Save ──────────────────────────────────────────────────────────────────────
fig.tight_layout()
fig.savefig(OUT_PDF, dpi=300, bbox_inches="tight")
fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
print(f"Saved  {OUT_PDF}")
print(f"Saved  {OUT_PNG}")

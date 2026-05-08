#!/usr/bin/env python3
"""
figure_53_saturation.py
========================
Figure for Section 5.3 — Saturation Deviation Grouped Bar Chart.

Shows that excess utopia distance dU - c3 is governed by structural pair
properties (NSS and r) rather than dynamic training parameters (η, T).

Output: figures/fig53_saturation.pdf  and  .png  (300 dpi)
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_scaling_ols import load_dataset, add_derived_columns

# ── Output ────────────────────────────────────────────────────────────────────
os.makedirs("figures", exist_ok=True)
OUT_PDF = os.path.join("figures", "fig53_saturation.pdf")
OUT_PNG = os.path.join("figures", "fig53_saturation.png")

N  = 128
FS = 16
FIGSIZE = (6,6)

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

df["c3"]    = np.sqrt(2) * (1.0 - 2.0 ** (-df["r"]))
df["excess"] = df["dU"].astype(float) - df["c3"]

n_neg = (df["excess"] < 0).sum()
print(f"  Rows with excess < 0 (dropped): {n_neg}")
df = df[df["excess"] >= 0].copy()
print(f"  Rows used: {len(df)}")

# ── Assign NSS and r tertiles per pair ────────────────────────────────────────
pair_summary = (
    df.groupby("pair_id")
    .agg(NSS_mean=("NSS", "mean"), r_val=("r", "first"))
    .reset_index()
    .sort_values("NSS_mean")
)

n_pairs = len(pair_summary)
print(f"\n  Unique pairs: {n_pairs}")
if n_pairs != 9:
    raise ValueError(f"Expected 9 pairs, got {n_pairs}")

pair_summary["NSS_tertile"], nss_bins = pd.qcut(
    pair_summary["NSS_mean"], q=3, labels=["Low", "Med", "High"],
    retbins=True, duplicates="drop"
)
pair_summary["r_tertile"], r_bins = pd.qcut(
    pair_summary["r_val"], q=3, labels=["Low", "Med", "High"],
    retbins=True, duplicates="drop"
)

print("\n  Pair assignment (pair_id | NSS_mean | r | NSS_tertile | r_tertile):")
for _, row in pair_summary.iterrows():
    print(f"    {str(row['pair_id']):14s}  NSS={row['NSS_mean']:6.3f}  "
          f"r={row['r_val']:.4f}  → {row['NSS_tertile']:4s}NSS / {row['r_tertile']:4s}r")

for t in ["Low", "Med", "High"]:
    c_nss = (pair_summary["NSS_tertile"] == t).sum()
    c_r   = (pair_summary["r_tertile"] == t).sum()
    if c_nss != 3:
        raise ValueError(f"NSS tertile '{t}': {c_nss} pairs (expected 3)")
    if c_r != 3:
        raise ValueError(f"r tertile '{t}': {c_r} pairs (expected 3)")
print("\n  Verified: 3 pairs per tertile for NSS and r.")

pid_to_nss = dict(zip(pair_summary["pair_id"], pair_summary["NSS_tertile"]))
pid_to_r   = dict(zip(pair_summary["pair_id"], pair_summary["r_tertile"]))
df["NSS_tertile"] = df["pair_id"].map(pid_to_nss)
df["r_tertile"]   = df["pair_id"].map(pid_to_r)

# ── Cell statistics ───────────────────────────────────────────────────────────
TERTILES = ["Low", "Med", "High"]
cell_stats = {}
for nss_t in TERTILES:
    for r_t in TERTILES:
        mask = (df["NSS_tertile"] == nss_t) & (df["r_tertile"] == r_t)
        vals = df.loc[mask, "excess"].values
        c3v  = df.loc[mask, "c3"].values
        if len(vals) == 0:
            raise ValueError(f"Cell ({nss_t} NSS, {r_t} r) is empty — grouping issue")
        cell_stats[(nss_t, r_t)] = {
            "mean":   np.mean(vals),
            "std":    np.std(vals, ddof=1),
            "min":    np.min(vals),
            "c3_val": float(c3v[0]),   # constant within cell (one pair per cell)
            "n":      len(vals),
        }
        st = cell_stats[(nss_t, r_t)]
        print(f"  ({nss_t:4s} NSS, {r_t:4s} r): n={len(vals):4d}  "
              f"mean={st['mean']:.4f}  std={st['std']:.4f}  min={st['min']:.4f}  c3={st['c3_val']:.4f}")

# ── Colors (viridis at 0.2, 0.5, 0.8) ────────────────────────────────────────
viridis = matplotlib.colormaps["viridis"]
r_colors = {"Low": viridis(0.2), "Med": viridis(0.5), "High": viridis(0.8)}

# ── Figure ────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=FIGSIZE)

bar_width   = 0.22
group_sep   = 0.08
bar_spacing = bar_width + group_sep          # center-to-center between adjacent bars
offsets     = np.array([-bar_spacing, 0.0, bar_spacing])   # Low / Med / High r

print(f"\n  dU range: [{df['dU'].min():.4f}, {df['dU'].max():.4f}]")

for i_nss, nss_t in enumerate(TERTILES):
    for i_r, r_t in enumerate(TERTILES):
        st    = cell_stats[(nss_t, r_t)]
        x     = float(i_nss) + offsets[i_r]
        color = r_colors[r_t]

        mean  = float(st["mean"])
        std   = float(st["std"])
        floor = float(st["min"])
        c3v   = float(st["c3_val"])

        # Bar: height = mean, with ±std error bars
        ax.bar(x, mean, width=bar_width, color=color, alpha=0.85,
               edgecolor="white", linewidth=0.5, zorder=3,
               yerr=std, error_kw=dict(ecolor="black", elinewidth=1.0,
                                       capsize=3, capthick=1.0, zorder=6))

        # Horizontal line at the minimum excess for this cell (black, lw 1.5)
        ax.plot([x - bar_width / 2, x + bar_width / 2], [floor, floor],
                color="black", lw=1.5, zorder=5, solid_capstyle="butt")

        # # "×k" annotation above bar (mean excess / c3)
        # ratio = mean / c3v if c3v > 1e-9 else float("nan")
        # ax.text(x, (mean + std) * 1.18, rf"$\times${ratio:.1f}",
        #         ha="center", va="bottom", fontsize=8, color="#333333", zorder=7)

# ── Axes ──────────────────────────────────────────────────────────────────────
ax.set_yscale("log")
# ax.set_ylim(0.01, 1.2)      # extra headroom for ×k text
ax.set_ylabel(r"Excess utopia distance $\mathbb{E}[d_U] - c_3$", fontsize=FS)

# Boundary values for labels (bin edges from qcut)
nss_bound_lo = float(nss_bins[1])
r_bound_lo   = float(r_bins[1])
r_bound_hi   = float(r_bins[2])

xtick_labels = [
    "Low NSS",
    "Med NSS",
    "High NSS",
]
ax.set_xticks([0, 1, 2])
ax.set_xticklabels(xtick_labels, fontsize=FS - 1)
ax.set_xlim(-0.62, 2.62)

# ── Legend (r levels) ─────────────────────────────────────────────────────────
legend_patches = [
    mpatches.Patch(facecolor=r_colors["Low"],
                   label=f"Low $r$"),
    mpatches.Patch(facecolor=r_colors["Med"],
                   label=f"Med $r$"),
    mpatches.Patch(facecolor=r_colors["High"],
                   label=f"High $r$"),
]
#make legend 3 columns to save space
ax.legend(handles=legend_patches, fontsize=FS - 2, frameon=True,
          loc="upper right", handlelength=1.2, labelspacing=0.3, ncol=3)

# # ── Structural variance annotation ───────────────────────────────────────────
# ax.text(0.98, 0.96,
#         "73.6% of variance is\nbetween-pair structural",
#         transform=ax.transAxes, ha="right", va="top",
#         fontsize=FS - 2, color="#333333",
#         bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
#                   edgecolor="#CCCCCC", linewidth=0.8))

# ── Save ──────────────────────────────────────────────────────────────────────
fig.tight_layout()
fig.savefig(OUT_PDF, dpi=300, bbox_inches="tight")
fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
print(f"\nSaved  {OUT_PDF}")
print(f"Saved  {OUT_PNG}")

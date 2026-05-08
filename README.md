# Neural Network Plasticity — SciML Final Project

Empirical and theoretical study of **plasticity** in neural networks trained on alternating Boolean tasks.
The project tests a scaling theory for switching strain (`S₀ = η·T·r`), verifies Jaynes-prior theory bounds on the utopia distance (`c₃ ≤ d̄u ≤ c₃ + c₂`), and characterises how saturation geometry governs residual deviation.

## Repository Structure

```
.
├── data/                        # Pre-computed datasets and theory priors
│   ├── DataSet_parallel.npy     # Main experiment results (one dict per function pair)
│   ├── DataSet2.npy             # Auxiliary datasets
│   ├── DataSet3.npy
│   ├── utopia_experiment_dataset.npy
│   ├── Pf_K_data.npz            # Jaynes prior P(f|K) lookup table
│   ├── Pf_K_tanh_jaynes.npz     # Tanh-activation Jaynes prior
│   └── Pf_K_ReLU_jaynes.npz.npy # ReLU-activation Jaynes prior
│
├── PythonCode/                  # Core library (importable package)
│   ├── complexity_tools.py      # LZ76 complexity, network Boolean function evaluation
│   ├── generate_datasets.py     # Complexity-controlled Boolean pair generation
│   ├── plasticity_experiments.py# Single training run + utopia statistics
│   └── for_cluster.py           # Parallelised cluster pipeline (generates DataSet_parallel.npy)
│
├── cluster/
│   └── jobfile.sh               # SLURM submission script (A100 GPU)
│
├── analyze_scaling_ols.py       # OLS scaling analysis (Table/Fig 5.1)
├── analyze_theory_predictions.py# Theory-driven refit (bounds, M(ν) extraction)
├── analyze_saturation_geometry.py# Saturation geometry hypothesis tests
├── figure_52_robustness.py      # Figure 5.2(a) — robustness scaling
├── figure_52b_robustness.py     # Figure 5.2(b) — robustness residuals
├── figure_53_saturation.py      # Figure 5.3  — saturation deviation bar chart
│
├── analysis_outputs/            # Generated analysis results (CSV, TXT, plots)
│   ├── scaling_ols/
│   ├── theory_refit/
│   └── saturation/
│
├── figures/                     # Generated figures (PDF + PNG)
├── notebooks/
│   └── main.ipynb               # Exploratory analysis and figure walkthrough
└── docs/
    └── SciML_Project.pdf        # Full project write-up
```

## Setup

```bash
pip install -r requirements.txt
```

Python 3.9+ recommended.

## Reproducing Results

All scripts must be run from the **repository root**.

### 1. OLS scaling analysis

```bash
python analyze_scaling_ols.py
# outputs → analysis_outputs/scaling_ols/
```

### 2. Theory predictions and bounds check

```bash
python analyze_theory_predictions.py
# outputs → analysis_outputs/theory_refit/
```

### 3. Saturation geometry tests

```bash
python analyze_saturation_geometry.py
# outputs → analysis_outputs/saturation/
```

### 4. Generate figures

```bash
python figure_52_robustness.py
python figure_52b_robustness.py
python figure_53_saturation.py
# outputs → figures/
```

### 5. Notebook

Open `notebooks/main.ipynb` with Jupyter. The kernel should be started from the repo root (or `notebooks/` — a `sys.path` fix is included).

## Re-generating the Dataset (GPU cluster)

`data/DataSet_parallel.npy` was produced by a large-scale parallel run on A100 GPUs.
To regenerate it, submit `cluster/jobfile.sh` via SLURM after configuring paths in `PythonCode/for_cluster.py`.
This is **not required** — the pre-computed file is included in `data/`.

## Data Description

| File | Description |
|------|-------------|
| `DataSet_parallel.npy` | List of dicts, one per Boolean function pair. Each dict contains `distances` (η × ΔT grid of utopia distances), `variations` (robustness proxy), `lengths`, `dist_level` (Hamming distance dH), `nss_level` (NSS values). |
| `Pf_K_data.npz` | Jaynes prior lookup: arrays `Ks` (complexity values) and `Ps` (prior probabilities) for MLP networks. |
| `Pf_K_tanh_jaynes.npz` | Same as above for tanh activation. |
| `Pf_K_ReLU_jaynes.npz.npy` | Same as above for ReLU activation. |

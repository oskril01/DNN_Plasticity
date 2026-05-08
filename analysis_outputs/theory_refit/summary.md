# Theory Refit — Summary

## 1. Floor-subtracted dU regression: log(dU − c3) ~ log_r + log_eta + log_T + NSS_z

### Coefficients (pooled OLS)
| Parameter | Coef | 95% CI low | 95% CI high | p-value |
|-----------|------|------------|-------------|---------|
| Intercept | -1.9680 | -2.0727 | -1.8633 | 1.549e-248 |
| log_r | 0.0236 | 0.0052 | 0.0419 | 0.01176 |
| log_eta | -0.0108 | -0.0244 | 0.0029 | 0.123 |
| log_T | -0.0369 | -0.0545 | -0.0193 | 4.166e-05 |
| NSS_z | -0.4558 | -0.4833 | -0.4282 | 2.971e-200 |

**Joint Wald test (β_log_r = β_log_eta = β_log_T = 1): p = 0**
- S0 collapse (β_log_eta = β_log_T): p = 0.0216759
- β_log_r = β_log_eta: p = 0.00327301
- R² = 0.2652

## 2. Robustness regression: log(robustness + ε) ~ log_r + log_eta + log_T + NSS_z

### Coefficients (pooled OLS)
| Parameter | Coef | 95% CI low | 95% CI high | p-value |
|-----------|------|------------|-------------|---------|
| Intercept | -0.0066 | -0.1344 | 0.1211 | 0.919 |
| log_r | 0.7442 | 0.7219 | 0.7666 | 0 |
| log_eta | 0.5313 | 0.5146 | 0.5480 | 0 |
| log_T | 0.5940 | 0.5725 | 0.6155 | 0 |
| NSS_z | -0.0033 | -0.0369 | 0.0303 | 0.8458 |

**Joint Wald test (β_log_r = β_log_eta = β_log_T = 1): p = 0**
- S0 collapse: p = 6.49725e-06
- β_log_r = β_log_eta: p = 5.26452e-49
- R² = 0.7776

## 3. Saturation hypothesis

Satisfaction fraction (ā₁ā₂ ≤ 1.05·c₁): **nan** (not computable — see saturation_check_note.txt)

## 4. Per-pair M(ν) vs NSS

Spearman ρ(M̂, NSS) = **0.1506**  (p = 0.6989)
Theory prediction: *negative* ρ (high NSS → low M).

## 5. Effect sizes (dU regression, 5–95th percentile sweep)

| Predictor | 5–95 range | ΔdU | ΔdU / c3_median |
|-----------|-----------|-----|-----------------|
| log_r | 4.1026 | 0.0112 | 0.0253 |
| log_eta | 5.7565 | -0.0074 | -0.0168 |
| log_T | 4.6052 | -0.0207 | -0.0469 |
| NSS_z | 2.6849 | -0.1723 | -0.3908 |

## 6 & 7. Diagnostic plots
See `plots/` subdirectory.
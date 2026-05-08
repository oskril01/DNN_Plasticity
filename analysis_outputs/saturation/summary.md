# Saturation Geometry — Summary

> **Proxy mode**: no per-step trajectory data on disk.
> ā₁ ≈ ā₂ ≈ 1 − d̄u/√2 (symmetric approximation).
> D̃ = d̄u² − c₃² (proxy for ‖1 − ā‖² − c₃²).

## Saturation Geometry (Experiment 1)

**Overall saturation fraction** (ā₁ā₂ ≤ c₁, proxy): 100.0%

By NSS tertile:
  - low: 100.0%
  - mid: 100.0%
  - high: 100.0%

By r tertile:
  - low_r: 100.0%
  - mid_r: 100.0%
  - high_r: 100.0%

Mean proxy orbital distance from hyperbola:
  - High-NSS pairs: 0.2289
  - Low-NSS  pairs: 0.3911
  (Smaller → orbit closer to hyperbola; high-NSS closer iff True)

## Saturation-Deviation Regression (Experiment 2)

**R² decomposition of log D̃:**
  Between-pair: 73.6%,  Within-pair: 26.4%

### Model R² progression

| Model | R² | adj-R² | AIC | β_log_r [95%CI] | β_log_eta [95%CI] | β_log_T [95%CI] | Wald p (β=1) |
|-------|-----|--------|-----|-----------------|-------------------|-----------------|--------------|
| 1: dynamic only | 0.5231 | 0.5227 | 9631.4 | 0.7414 [0.7169,0.7659] | -0.0226 [-0.0413,-0.0039] | -0.0641 [-0.0883,-0.0400] | — |
| 2: dynamic + NSS | 0.6407 | 0.6403 | 8715.7 | 0.6633 [0.6415,0.6851] | -0.0226 [-0.0388,-0.0063] | -0.0641 [-0.0851,-0.0432] | 0 |
| 3: pair FE | 0.7408 | 0.7400 | 7669.5 | — [—,—] | -0.0226 [-0.0364,-0.0088] | -0.0641 [-0.0819,-0.0463] | 0 |

### Joint Wald test: β_log_r = β_log_eta = β_log_T = 1 (Model 2)
p = 0  → REJECT theory

### Interpretation

ΔR² (Model 3 vs Model 2) = +0.1001
Model 3 (pair FE) substantially outperforms Model 2 (dynamic + NSS).
**Saturation deviation is STRUCTURAL**: pair identity explains variation
beyond what NSS alone captures; dynamic training parameters (η, T) add little
once the pair is identified.
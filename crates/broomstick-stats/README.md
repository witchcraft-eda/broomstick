# `broomstick-stats`

`#![no_std]`-first continuous and extreme-value distributions, correlated
multivariate copulas, `5σ–6σ` rare-event yield estimators, exact binomial
confidence bounds, order statistics, and deterministic quasi-Monte Carlo (QMC)
sequences with `#![forbid(unsafe_code)]`.

## Distributions & Extreme-Value Tails
- `Normal`, `StudentT`, `ChiSquared`, `FDist`, `LogNormal`, `Uniform`, `Exponential`, `Weibull`, `Gpd`, and `Gev`
- Exact PDF, log-PDF, CDF, upper-tail survival (`sf`), inverse CDF (`quantile`), high-sigma `sf_quantile`, analytical moments, and POT tail fitting (`fit_pot_pwm`, `fit_pot_mle`).

## Correlated Sampling, Rare-Event Yield & Order Statistics
- **Multivariate & Copulas** (`alloc`): `MultivariateNormal`, `MultivariateStudentT`, `GaussianCopula`, `StudentTCopula`, Cholesky / PCA factors, `nearest_psd_correlation`, and zero-warm-alloc `sample_correlated_qmc_into`.
- **Rare-Event `5σ–6σ` Engines** (`alloc`): `importance_sampling` (single shift & Gaussian mixture), `adaptive_importance_sampling`, Au–Beck `subset_simulation`, and `line_sampling`.
- **Confidence Bounds & Diagnostics**: exact `clopper_pearson`, `wilson_interval`, `agresti_coull_interval`, `sample_size_zero_failures`, `sample_size_cpk`, streaming `P2Quantile`, `spearman_correlation`, `kendall_tau_b`, `ks_test_normal`, and `anderson_darling_normal`.

## Quasi-Monte Carlo Sequences
- **Sobol** (`SobolFixed<D>` zero-alloc and `Sobol` under `alloc`) up to 1,024 dimensions using verified GF(2) primitive polynomials, Joe–Kuo direction numbers, Gray-code fast advance, and Owen-style nested uniform scrambling.
- **Halton** up to 256 prime bases with optional Cranley–Patterson random shift.
- **Latin Hypercube Sampling (LHS)** (`lhs_into` zero-alloc and `lhs_samples` under `alloc`).

```rust
use broomstick_stats::{ContinuousDistribution, Gpd, Normal, StudentT, clopper_pearson};

let z = Normal::standard();
assert!((z.cdf(0.0) - 0.5).abs() < 1e-15);

let t = StudentT::new(10.0).unwrap();
let q975 = t.quantile(0.975).unwrap();
assert!((t.cdf(q975) - 0.975).abs() < 1e-12);
assert!((q975 - 2.228_138_851_986_273).abs() < 1e-12);

let gpd = Gpd::new(0.0, 1.0, 0.1).unwrap();
assert!((gpd.sf(gpd.sf_quantile(1e-9).unwrap()) - 1e-9).abs() < 1e-20);
assert_eq!(clopper_pearson(0, 100, 0.95).unwrap().lower, 0.0);
```

# `broomstick-stats`

`#![no_std]`-first continuous and extreme-value distributions, correlated
multivariate copulas, `5σ–6σ` rare-event yield estimators, exact binomial
confidence bounds, order statistics, and deterministic quasi-Monte Carlo (QMC)
sequences with `#![forbid(unsafe_code)]`.

## Distributions & Extreme-Value Tails
- **Continuous**: `Normal`, `StudentT`, `ChiSquared`, `FDist`, `LogNormal`, `Uniform`, `Exponential`, `Weibull`, `Beta`, `Gamma`, `Cauchy`, `Laplace`, `Gpd`, and `Gev`
- **Discrete**: `Binomial`, `Poisson`, `Geometric`, and `NegativeBinomial` (`DiscreteDistribution` trait with exact PMF, log-PMF, CDF, upper-tail `sf`, integer `quantile`, and moments)
- Exact PDF/PMF, log-PDF/PMF, CDF, upper-tail survival (`sf`), inverse CDF (`quantile`), high-sigma `sf_quantile`, analytical moments, and POT tail fitting (`fit_pot_pwm`, `fit_pot_mle`).

## Sensitivity, Polynomial Chaos, Correlated Sampling & Rare-Event Yield
- **Global Sensitivity & Mismatch Pareto** (`alloc`): Saltelli/Jansen `sobol_indices` / `sobol_indices_from_samples` (`SobolSensitivityReport::ranked_pareto`), `src_coefficients`, `srrc_coefficients`, and `morris_screening`.
- **Non-Intrusive Polynomial Chaos Expansion** (`alloc`): `PceModel` with orthonormal `Hermite` (Gaussian) and `Legendre` (Uniform) bases, `TotalDegree` & `HyperbolicCross` truncation, QR OLS with analytical LOO MSE, Gaussian-quadrature spectral projection, and exact analytical Sobol indices.
- **Multivariate & Copulas** (`alloc`): `MultivariateNormal`, `MultivariateStudentT`, `GaussianCopula`, `StudentTCopula`, Cholesky / PCA factors, `nearest_psd_correlation`, and zero-warm-alloc `sample_correlated_qmc_into`.
- **Rare-Event `5σ–6σ` Engines** (`alloc`): `importance_sampling` (single shift & Gaussian mixture), `adaptive_importance_sampling`, Au–Beck `subset_simulation`, and `line_sampling`.
- **Bayesian Optimization & Active-Learning Acquisition** (`acquisition`): `#![no_std]` `expected_improvement`, underflow-safe `log_expected_improvement`, `probability_of_improvement`, `ucb`, `echard_u`, `bichon_eff` / `bichon_eff_scaled` with exact gradients; under `alloc`, `constrained_expected_improvement` / `log_constrained_expected_improvement`, exact 2D/3D `ehvi_2d` / `ehvi_3d`, QMC `qnehvi`, `ak_mcs_status`, `select_ak_mcs_batch`, and `ak_ss_select_level`.
- **Statistical Visualization & 2D Contours** (`viz`, `alloc`): 1D Gaussian KDE (`kde_1d`, `kde_1d_at`) with Scott, Silverman, and Sheather–Jones plug-in bandwidths, exact Normal/Student-$t$/GPD `qq_plot_points` with simultaneous KS (DKW) envelopes, `ecdf_bands`, and exact sub-cell `marching_squares_contours` with Nielson–Hamann Asymptotic Decider saddle disambiguation.
- **Confidence Bounds & Diagnostics**: exact `clopper_pearson`, `wilson_interval`, `agresti_coull_interval`, `sample_size_zero_failures`, `sample_size_cpk`, streaming `P2Quantile`, `spearman_correlation`, `kendall_tau_b`, `ks_test_normal`, and `anderson_darling_normal`.

## Quasi-Monte Carlo & Chunked Deterministic Streams
- **Sobol** (`SobolFixed<D>` zero-alloc and `Sobol` under `alloc`) up to 1,024 dimensions using verified GF(2) primitive polynomials, Joe–Kuo direction numbers, Gray-code fast advance, and Owen-style nested uniform scrambling.
- **Chunked Deterministic Streams**: `ChunkedSampleStream` (`StreamKind::CounterPrng` and `StreamKind::Sobol`) producing bit-identical samples regardless of distributed worker partitioning.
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

Continuous & extreme-value distributions, correlated multivariate copulas,
rare-event `5σ–6σ` yield estimators, binomial confidence bounds, order
statistics, and deterministic QMC low-discrepancy sequences.

Enable `stats`. Provides `#![no_std]` continuous and extreme-value distributions
(`Normal`, `StudentT`, `ChiSquared`, `FDist`, `LogNormal`, `Uniform`,
`Exponential`, `Weibull`, `Gpd`, `Gev`), exact binomial yield bounds
(`clopper_pearson`, `wilson_interval`, `agresti_coull_interval`,
`sample_size_cpk`), streaming `$P^2$` quantiles (`P2Quantile`), QMC generators
(`SobolFixed`, 1,024-D `Sobol`, `Halton`, `lhs_into`), and (under `alloc`)
correlated `MultivariateNormal` / `MultivariateStudentT` / `GaussianCopula` /
`StudentTCopula` with `nearest_psd_correlation`, POT tail fitting
(`fit_pot_pwm`/`fit_pot_mle`), rare-event `importance_sampling` /
`subset_simulation` / `line_sampling`, and normality tests (`ks_test_normal`,
`anderson_darling_normal`, `spearman_correlation`, `kendall_tau_b`).

```rust
use broomstick::stats::{
    ContinuousDistribution, Gpd, Normal, P2Quantile, StudentT, clopper_pearson, qmc::SobolFixed,
};

let z = Normal::standard();
assert!((z.cdf(0.0) - 0.5).abs() < 1e-15);

let t = StudentT::new(10.0).unwrap();
let q975 = t.quantile(0.975).unwrap();
assert!((t.cdf(q975) - 0.975).abs() < 1e-12);

let gpd = Gpd::new(0.0, 1.0, 0.1).unwrap();
assert!((gpd.sf(gpd.sf_quantile(1e-9).unwrap()) - 1e-9).abs() < 1e-20);

let ci = clopper_pearson(0, 100, 0.95).unwrap();
assert_eq!(ci.lower, 0.0);
assert!(ci.upper < 0.04);

let mut p2 = P2Quantile::new(0.5).unwrap();
for x in [1.0, 2.0, 3.0, 4.0, 5.0] {
    p2.update(x);
}
assert_eq!(p2.estimate(), Some(3.0));

let mut sobol = SobolFixed::<3>::new().unwrap();
let pt = sobol.next_point();
assert_eq!(pt, [0.0, 0.0, 0.0]);
```

Continuous probability distributions and deterministic quasi-Monte Carlo low-discrepancy sequences.

Enable `stats`. Provides `#![no_std]` continuous distributions (`Normal`,
`StudentT`, `ChiSquared`, `FDist`, `LogNormal`, `Uniform`, `Exponential`,
`Weibull`) with PDF, log-PDF, CDF, survival (`sf`), inverse CDF (`quantile`),
and exact moments, alongside Sobol (up to 1,024 dimensions with Gray-code
stepping and Owen scrambling), Halton, and Latin Hypercube Sampling (`lhs_into`,
`lhs_samples`).

```rust
use broomstick::stats::{ContinuousDistribution, Normal, StudentT, qmc::SobolFixed};

let z = Normal::standard();
assert!((z.cdf(0.0) - 0.5).abs() < 1e-15);

let t = StudentT::new(10.0).unwrap();
let q975 = t.quantile(0.975).unwrap();
assert!((t.cdf(q975) - 0.975).abs() < 1e-12);

let mut sobol = SobolFixed::<3>::new().unwrap();
let pt = sobol.next_point();
assert_eq!(pt, [0.0, 0.0, 0.0]);
```

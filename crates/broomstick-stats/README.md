# `broomstick-stats`

`#![no_std]`-first continuous probability distributions and deterministic
quasi-Monte Carlo (QMC) low-discrepancy sequences with `#![forbid(unsafe_code)]`.

## Distributions
- `Normal`, `StudentT`, `ChiSquared`, `FDist`, `LogNormal`, `Uniform`, `Exponential`, `Weibull`
- Exact PDF, log-PDF, CDF, upper-tail survival (`sf`), inverse CDF (`quantile`), and analytical moments (`mean`, `variance`, `std_dev`, `skewness`, `excess_kurtosis`).

## Quasi-Monte Carlo Sequences
- **Sobol** (`SobolFixed<D>` zero-alloc and `Sobol` under `alloc`) up to 1,024 dimensions using verified GF(2) primitive polynomials, Joe–Kuo direction numbers, Gray-code fast advance, and Owen-style nested uniform scrambling.
- **Halton** up to 1,024 prime bases with optional Cranley–Patterson random shift.
- **Latin Hypercube Sampling (LHS)** (`lhs_into` zero-alloc and `lhs_samples` under `alloc`).

```rust
use broomstick_stats::{ContinuousDistribution, Normal, StudentT};

let z = Normal::standard();
assert!((z.cdf(0.0) - 0.5).abs() < 1e-15);

let t = StudentT::new(10.0).unwrap();
let q975 = t.quantile(0.975).unwrap();
assert!((t.cdf(q975) - 0.975).abs() < 1e-12);
assert!((q975 - 2.228_138_851_986_273).abs() < 1e-12);
```

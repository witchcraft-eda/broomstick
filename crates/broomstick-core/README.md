# broomstick-core

Scalar traits, checked arithmetic, extended-precision `DoubleDouble` (~106-bit,
including elementary functions) and `DoubleSingle` (~48-bit), extended-range
`Scaled`, safe product bounds, compensated polynomial and Chebyshev evaluation
(`poly`), overflow-safe $C^\infty$/$C^2$ compact-model smoothing primitives
(`smooth`), `#![no_std]` + `alloc` Wilkinson–Talbot–Heckbert axis nice-tick
generation (`ticks`: linear, SI engineering, log-decade, and symmetric-log),
and `#![no_std]` special functions (`special`: `erf`, `erfc`,
`erfcx`, `erfinv`, `erfcinv`, `lgamma`, `tgamma`, `ln_beta`, `normal_cdf`,
`normal_inv_cdf`, Bessel, incomplete gamma/beta, digamma/trigamma, Lambert $W$,
and Carlson elliptic integrals). Supports `#![no_std]` with built-in IEEE-754
math fallbacks, and optional `serde` serialization for `DoubleDouble`,
`DoubleSingle`, `Scaled`, and `SmoothJet`.

```rust
use broomstick_core::{Scaled, poly, smooth, special};

let x = Scaled::new(f64::MAX);
let twice = x.shifted(1);
assert_eq!(twice.ratio(x), 2.0);
assert_eq!(poly::horner(&[2.0_f64, -3.0, 1.0], 2.0), 0.0);
assert!((special::normal_cdf(0.0_f64) - 0.5).abs() < 1e-15);
assert!(smooth::smooth_exp_lim(1000.0_f64, 40.0).is_finite());
```

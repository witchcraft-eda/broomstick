# broomstick-quadrature

Compensated quadrature for sampled data (`trapezoid`, `cumulative_trapezoid`,
`simpson`), interpolated curves (`integrate_curve`), power-law spectra
(`power_law`, `integrated_rms`), zero-allocation fixed-order rules
(`gauss_legendre_7`, `gauss_legendre_15`, `gauss_legendre_31`,
`clenshaw_curtis`), globally adaptive `gauss_kronrod` (with explicit
breakpoint splitting via `AdaptiveOptions::with_breakpoints`), `tanh_sinh`,
and improper-domain double-exponential integrators
(`integrate_semi_infinite_upper`, `integrate_semi_infinite_lower`,
`integrate_infinite`). Supports `#![no_std]` with `alloc`.

```rust
use broomstick_quadrature::{gauss_kronrod, gauss_legendre_15, integrate_infinite, trapezoid};

let seconds = [0., 1., 3.];
let watts = [0., 2., 2.];
assert_eq!(trapezoid(&seconds, &watts), Ok(5.));

let area = gauss_kronrod(0.0, 1.0, |x| x * x).unwrap();
assert!((area.value - 1.0 / 3.0).abs() < 1e-12);

let exact = gauss_legendre_15(0.0, core::f64::consts::PI, f64::sin).unwrap();
assert!((exact - 2.0).abs() < 1e-14);

let cauchy = integrate_infinite(|x| 1.0 / (1.0 + x * x)).unwrap();
assert!((cauchy.value - core::f64::consts::PI).abs() < 1e-10);
```

# broomstick-quadrature

Compensated quadrature for sampled data (`trapezoid`, `cumulative_trapezoid`,
`simpson`), interpolated curves (`integrate_curve`), power-law spectra
(`power_law`, `integrated_rms`), zero-allocation fixed-order rules
(`gauss_legendre_7`, `gauss_legendre_15`, `gauss_legendre_31`,
`clenshaw_curtis`), globally adaptive `gauss_kronrod` (with explicit
breakpoint splitting via `AdaptiveOptions::with_breakpoints`), `tanh_sinh`,
improper-domain double-exponential integrators (`integrate_semi_infinite_upper`,
`integrate_semi_infinite_lower`, `integrate_infinite`), and multivariate
integration (`genz_malik` 2D–8D adaptive cubature, `smolyak_clenshaw_curtis`
2D–12D sparse grids, and `qmc_integrate` 1D–1024D Owen-scrambled Sobol QMC).
Supports `#![no_std]` with `alloc`.

```rust
use broomstick_quadrature::{
    gauss_kronrod, gauss_legendre_15, genz_malik, integrate_infinite, trapezoid,
};

let seconds = [0., 1., 3.];
let watts = [0., 2., 2.];
assert_eq!(trapezoid(&seconds, &watts), Ok(5.));

let area = gauss_kronrod(0.0, 1.0, |x| x * x).unwrap();
assert!((area.value - 1.0 / 3.0).abs() < 1e-12);

let exact = gauss_legendre_15(0.0, core::f64::consts::PI, f64::sin).unwrap();
assert!((exact - 2.0).abs() < 1e-14);

let cauchy = integrate_infinite(|x| 1.0 / (1.0 + x * x)).unwrap();
assert!((cauchy.value - core::f64::consts::PI).abs() < 1e-10);

let cube = genz_malik(&[0.0, 0.0], &[1.0, 1.0], |p| p[0] * p[1]).unwrap();
assert!((cube.value - 0.25).abs() < 1e-12);
```

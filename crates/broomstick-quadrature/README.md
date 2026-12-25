# broomstick-quadrature

Compensated quadrature for sampled data (`trapezoid`, `cumulative_trapezoid`,
`simpson`), interpolated curves (`integrate_curve`), power-law spectra
(`power_law`, `integrated_rms`), and adaptive callback integrators
(`gauss_kronrod`, `tanh_sinh`). Supports `#![no_std]` with `alloc`.

```rust
use broomstick_quadrature::{AdaptiveOptions, gauss_kronrod, trapezoid};

let seconds = [0., 1., 3.];
let watts = [0., 2., 2.];
assert_eq!(trapezoid(&seconds, &watts), Ok(5.));

let area = gauss_kronrod(0.0, 1.0, AdaptiveOptions::default(), |x| x * x).unwrap();
assert!((area.value - 1.0 / 3.0).abs() < 1e-12);
```

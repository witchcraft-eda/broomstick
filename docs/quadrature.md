Numerical integration of samples, curves, power-law spectra, fixed rules, and finite or improper callbacks.

Enable `quadrature`. Use `trapezoid` or `simpson` for sampled data,
`gauss_legendre_7`/`15`/`31` or `clenshaw_curtis` for zero-allocation fixed
rules, `gauss_kronrod` (with optional `AdaptiveOptions::with_breakpoints`) for
smooth or kinked callbacks, `tanh_sinh` for endpoint singularities, and
`integrate_semi_infinite_upper` / `integrate_semi_infinite_lower` /
`integrate_infinite` for unbounded domains.

```rust
use broomstick::quadrature::{gauss_kronrod, gauss_legendre_15, integrate_infinite, trapezoid};

fn main() -> Result<(), broomstick::quadrature::Error> {
    let seconds = [0., 1., 3.];
    let watts = [0., 2., 2.];
    assert_eq!(trapezoid(&seconds, &watts)?, 5.);

    let report = gauss_kronrod(0.0, 1.0, |x| x * x).unwrap();
    assert!((report.value - 1.0 / 3.0).abs() <= 1e-12);

    let fixed = gauss_legendre_15(0.0, core::f64::consts::PI, f64::sin).unwrap();
    assert!((fixed - 2.0).abs() <= 1e-14);

    let cauchy = integrate_infinite(|x| 1.0 / (1.0 + x * x)).unwrap();
    assert!((cauchy.value - core::f64::consts::PI).abs() <= 1e-10);
    Ok(())
}
```

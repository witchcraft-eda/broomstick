Numerical integration of samples, curves, power-law spectra and callbacks.

Enable `quadrature`. Use `trapezoid` or `simpson` for sampled data,
`gauss_kronrod` for smooth callbacks, and `tanh_sinh` for integrands with
endpoint singularities. Pass custom tolerances via `AdaptiveOptions`
(`opts.gauss_kronrod(...)` or `gauss_kronrod_with`).

```rust
use broomstick::quadrature::{gauss_kronrod, trapezoid};

fn main() -> Result<(), broomstick::quadrature::Error> {
    let seconds = [0., 1., 3.];
    let watts = [0., 2., 2.];
    assert_eq!(trapezoid(&seconds, &watts)?, 5.);

    let report = gauss_kronrod(0.0, 1.0, |x| x * x).unwrap();
    assert!((report.value - 1.0 / 3.0).abs() <= 1e-12);
    Ok(())
}
```

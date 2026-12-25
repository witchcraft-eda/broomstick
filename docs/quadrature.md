Numerical integration of samples, curves, power-law spectra, 1D fixed/adaptive/improper
rules, and multivariate adaptive cubature, sparse grids, and randomized QMC.

Enable `quadrature`. Use `trapezoid` or `simpson` for sampled data,
`gauss_legendre_7`/`15`/`31` or `clenshaw_curtis` for zero-allocation fixed
rules, `gauss_kronrod` (with optional `AdaptiveOptions::with_breakpoints`) for
smooth or kinked callbacks, `tanh_sinh` for endpoint singularities,
`integrate_semi_infinite_upper` / `integrate_semi_infinite_lower` /
`integrate_infinite` for unbounded domains, and `genz_malik` (2D–8D adaptive),
`smolyak_clenshaw_curtis` (2D–12D sparse grid), or `qmc_integrate` (1D–1024D
Owen-scrambled Sobol with standard error) for multivariate hyperrectangles.

```rust
use broomstick::quadrature::{
    gauss_kronrod, gauss_legendre_15, genz_malik, integrate_infinite, smolyak_clenshaw_curtis,
    trapezoid,
};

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

    let cube = genz_malik(&[0.0, 0.0], &[1.0, 1.0], |p| p[0] * p[1]).unwrap();
    assert!((cube.value - 0.25).abs() <= 1e-12);

    let sparse = smolyak_clenshaw_curtis(&[0.0; 3], &[1.0; 3], 3, |p| p[0] * p[0] + p[1] * p[2]).unwrap();
    assert!((sparse.value - (1.0 / 3.0 + 0.25)).abs() <= 1e-12);
    Ok(())
}
```

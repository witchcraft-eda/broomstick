Brent, TOMS 748, bisection, safeguarded Newton/Halley, certified Interval Newton, polynomial roots, 1D minimization, Anderson acceleration, multi-dimensional Broyden / damped Newton, and pseudo-arclength continuation.

Enable `roots`. Start with `toms748` or `brent` for sign-changing brackets,
`newton` or `halley` when derivatives are available, `bracket_outward` /
`scan_brackets` to locate brackets, and `minimize_brent` for bounded 1D
minimization. With `alloc` (enabled by `std`), use `AndersonAccelerator` /
`anderson_solve` for QR-safeguarded Type-I/Type-II fixed-point acceleration,
`broyden_solve` / `damped_newton_solve` for multi-dimensional systems, and
`ContinuationStepper` for pseudo-arclength continuation around fold points.
Enabling `interval` alongside `roots` adds certified 1D Interval Newton
(`interval_newton`, `interval_newton_all`) and (with `alloc`) certified
multivariate Interval Newton / Krawczyk (`interval_newton_nd_all`,
`interval_newton_nd_taylor`, `D = 2..=6`); enabling `complex` + `alloc` adds
Aberth–Ehrlich complex polynomial root finding (`poly_roots`,
`poly_roots_complex`).

```rust
use broomstick::roots::{
    AndersonOptions, anderson_solve, brent, halley, minimize_brent, toms748,
};

fn main() -> Result<(), broomstick::roots::Error> {
    let solution = brent(1.0_f64, 2.0, |x| x * x - 2.0)?;
    assert!((solution.root - 2.0_f64.sqrt()).abs() <= f64::EPSILON);

    let fast = toms748(1.0_f64, 2.0, |x| x * x - 2.0)?;
    assert!((fast.root - 2.0_f64.sqrt()).abs() <= f64::EPSILON);

    let cubic = halley(1.0_f64, 2.0, 1.5, |x| (x * x * x - 2.0, 3.0 * x * x, 6.0 * x))?;
    assert!((cubic.root - 2.0_f64.cbrt()).abs() <= 2.0 * f64::EPSILON);

    let min = minimize_brent(0.0_f64, 4.0, |x| (x - 1.5).powi(2)).unwrap();
    assert!((min.x - 1.5).abs() <= 1e-6);

    let mut x = [0.5_f64];
    let fp = anderson_solve(&mut x, 4, AndersonOptions::default(), |u, out| {
        out[0] = u[0].cos();
    })?;
    assert!(fp.converged && (x[0] - x[0].cos()).abs() <= 1e-10);
    Ok(())
}
```

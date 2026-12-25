Brent, TOMS 748, bisection, safeguarded Newton, auto-bracketing and 1D minimization.

Enable `roots`. Start with `toms748` or `brent` for sign-changing brackets,
`bracket_outward` / `scan_brackets` to locate brackets, and `minimize_brent`
for bounded 1D minimization (configure tolerances via `Bracket::with_options`
or `MinimizeOptions::minimize_brent`).

```rust
use broomstick::roots::{brent, minimize_brent, toms748};

fn main() -> Result<(), broomstick::roots::Error> {
    let solution = brent(1.0_f64, 2.0, |x| x * x - 2.0)?;
    assert!((solution.root - 2.0_f64.sqrt()).abs() <= f64::EPSILON);

    let fast = toms748(1.0_f64, 2.0, |x| x * x - 2.0)?;
    assert!((fast.root - 2.0_f64.sqrt()).abs() <= f64::EPSILON);

    let min = minimize_brent(0.0_f64, 4.0, |x| (x - 1.5).powi(2)).unwrap();
    assert!((min.x - 1.5).abs() <= 1e-6);
    Ok(())
}
```

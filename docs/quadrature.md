Numerical integration of samples, curves and power-law spectra.

Enable `quadrature`. The trapezoid rule follows sample order, so decreasing
coordinates contribute negative area.

```rust
use broomstick::quadrature::trapezoid;

fn main() -> Result<(), broomstick::quadrature::Error> {
    let seconds = [0., 1., 3.];
    let watts = [0., 2., 2.];
    assert_eq!(trapezoid(&seconds, &watts)?, 5.);
    Ok(())
}
```

Linear, monotone cubic, C² cubic splines, log/complex curves and 2D grids.

Enable `interpolation`. A `Curve` validates samples once and supports root
crossings; `BicubicGrid` provides smooth C¹ 2D interpolation with gradients.
Save a `Cursor` between nearby queries to reuse the current segment.

```rust
use broomstick::interpolation::{Axis, Boundary, Curve, Cursor, Interpolation, SplineBoundary};

fn main() -> Result<(), broomstick::interpolation::Error> {
    let rpm = Axis::new(vec![1000., 2000., 3000.], Boundary::Clamp);
    let torque = Curve::new(
        rpm,
        vec![120., 160., 150.],
        Interpolation::CubicSpline(SplineBoundary::Natural),
    )?;
    let mut cursor = Cursor::default();
    assert!((torque.sample_with_cursor(2000., &mut cursor)? - 160.).abs() <= 1e-12);
    assert!(torque.first_crossing(140.).is_some_and(|x| x > 1000. && x < 2000.));
    Ok(())
}
```

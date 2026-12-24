Linear and monotone cubic curves, grids and derivatives.

Enable `interpolation`. A `Curve` validates the samples once. Save a
`Cursor` between nearby queries to reuse the current segment.

```rust
use broomstick::interpolation::{Axis, Boundary, Curve, Cursor, Interpolation};

fn main() -> Result<(), broomstick::interpolation::Error> {
    let rpm = Axis::new(vec![1000., 2000., 3000.], Boundary::Clamp);
    let torque = Curve::new(rpm, vec![120., 160., 150.], Interpolation::Linear)?;
    let mut cursor = Cursor::default();
    assert_eq!(torque.sample_with_cursor(1500., &mut cursor)?, 140.);
    Ok(())
}
```

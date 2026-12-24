# broomstick-interpolation

Interpolate along a linear or monotone cubic curve, or use multilinear
interpolation on a grid. Reuse a `Cursor` for nearby queries.

```rust
use broomstick_interpolation::{Axis, Boundary, Curve, Interpolation};

let rpm = Axis::new(vec![1000., 2000., 3000.], Boundary::Clamp);
let torque = Curve::new(rpm, vec![120., 160., 150.], Interpolation::Linear).unwrap();
assert_eq!(torque.sample(1500.), Ok(140.));
```

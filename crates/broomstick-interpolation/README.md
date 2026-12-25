# broomstick-interpolation

Shape-preserving PCHIP and global $C^2$ cubic splines (`Curve`), logarithmic
(`LogCurve`) and complex (`ComplexCurve`) curves, root crossings, multilinear
$N$-D grids (`Grid`), and 2D bicubic Hermite surfaces (`BicubicGrid`).
Supports `#![no_std]` with `alloc`, plus optional `complex` and `serde`.

```rust
use broomstick_interpolation::{Axis, Boundary, Curve, Interpolation};

let rpm = Axis::new(vec![1000., 2000., 3000.], Boundary::Clamp);
let torque = Curve::new(rpm, vec![120., 160., 150.], Interpolation::Linear).unwrap();
assert_eq!(torque.sample(1500.), Ok(140.));
assert_eq!(torque.first_crossing(140.), Some(1500.));
```

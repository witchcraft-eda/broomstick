# broomstick-interpolation

Shape-preserving PCHIP, Modified Akima (`Makima`), and global $C^2$ cubic
splines (`Curve` with cursor-accelerated `sample_many_into`), spectral
barycentric Chebyshev interpolation (`ChebyshevCurve` with analytic derivative
and exact Clenshaw–Curtis `integrate`), logarithmic (`LogCurve`) and complex
(`ComplexCurve`) curves, root crossings, multilinear $N$-D grids (`Grid`),
and 2D bicubic Hermite surfaces (`BicubicGrid`). Supports `#![no_std]` with
`alloc`, plus optional `complex` and `serde`.

```rust
use broomstick_interpolation::{Axis, Boundary, ChebyshevCurve, Curve, Interpolation};

let rpm = Axis::new(vec![1000., 2000., 3000.], Boundary::Clamp);
let torque = Curve::new(rpm, vec![120., 160., 150.], Interpolation::Makima).unwrap();
assert_eq!(torque.sample(2000.), Ok(160.));
assert!(torque.first_crossing(140.).is_some());

let cheb = ChebyshevCurve::from_fn(0.0, core::f64::consts::PI, 21, f64::sin).unwrap();
assert!((cheb.integrate() - 2.0).abs() <= 1e-13);
```

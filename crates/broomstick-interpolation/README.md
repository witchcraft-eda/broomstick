# broomstick-interpolation

Shape-preserving PCHIP, Modified Akima (`Makima`), and global $C^2$ cubic
splines (`Curve` with cursor-accelerated `sample_many_into`), spectral
barycentric Chebyshev interpolation (`ChebyshevCurve` with analytic derivative
and exact Clenshaw–Curtis `integrate`), parametric B-splines and rational NURBS
(`BSplineCurve`, `BSplineSurface`, `NurbsCurve`), scattered-data polyharmonic
RBF (`RbfInterpolator`) and Gaussian Process / Kriging (`GaussianProcess`)
surrogates, logarithmic (`LogCurve`) and complex (`ComplexCurve`) curves, root
crossings, multilinear $N$-D grids (`Grid`), and 2D bicubic Hermite surfaces
(`BicubicGrid`). Supports `#![no_std]` with `alloc`, plus optional `complex`
and `serde`.

```rust
use broomstick_interpolation::{
    Axis, Boundary, ChebyshevCurve, Curve, Interpolation, NurbsCurve,
};

let rpm = Axis::new(vec![1000., 2000., 3000.], Boundary::Clamp);
let torque = Curve::new(rpm, vec![120., 160., 150.], Interpolation::Makima).unwrap();
assert_eq!(torque.sample(2000.), Ok(160.));
assert!(torque.first_crossing(140.).is_some());

let cheb = ChebyshevCurve::from_fn(0.0, core::f64::consts::PI, 21, f64::sin).unwrap();
assert!((cheb.integrate() - 2.0).abs() <= 1e-13);

let circle = NurbsCurve::<2>::unit_circle();
let p = circle.sample(0.25).unwrap();
assert!((p[0] * p[0] + p[1] * p[1] - 1.0).abs() <= 1e-14);
```

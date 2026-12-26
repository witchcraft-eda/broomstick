# broomstick-interpolation

Shape-preserving PCHIP, Modified Akima (`Makima`), and global $C^2$ cubic
splines (`Curve` with cursor-accelerated `sample_many_into`), spectral
barycentric Chebyshev interpolation (`ChebyshevCurve` with analytic derivative
and exact Clenshaw–Curtis `integrate`), scalar and multi-port Vector AAA
barycentric rational approximation (`AaaApproximant`, `ComplexAaaApproximant`,
`VectorAaaApproximant`, `MatrixPoleResidueModel` with Lawson refinement,
shared-pole extraction, Froissart cleanup, LHP stability filtering, and convex
passivity verification/enforcement), parametric B-splines and rational NURBS
(`BSplineCurve`, `BSplineSurface`, `NurbsCurve`), scattered-data polyharmonic
RBF (`RbfInterpolator`), Gaussian Process (`GaussianProcess`) and
Gradient-Enhanced Kriging (`GradientEnhancedGp` in `gp` with ARD RBF,
Matérn-3/2, Matérn-5/2 kernels, analytical LML gradients, and bounded L-BFGS
MLE fitting) surrogates, logarithmic (`LogCurve`) and complex (`ComplexCurve`)
curves, root
crossings, multilinear $N$-D grids (`Grid`), 2D bicubic surfaces
(`BicubicGrid`), shape-preserving 2D/3D/4D monotone Hermite tables
(`MonotoneBicubicGrid`, `MonotoneTricubicGrid`, `MonotoneQuadricubicGrid`), and
Smolyak sparse-grid Chebyshev surfaces (`SparseChebyshevGrid`). Supports
`#![no_std]` with `alloc`, plus optional `complex` and `serde`.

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

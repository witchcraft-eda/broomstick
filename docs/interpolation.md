Linear, PCHIP, Modified Akima, C² cubic splines, Chebyshev barycentric curves,
AAA and multi-port Vector AAA rational approximants (with passivity checking &
convex enforcement), B-splines / NURBS, scattered-data RBF & Gaussian Process
surrogates, log/complex curves, shape-preserving 2D/3D/4D monotone Hermite
tables, and Smolyak sparse-grid Chebyshev surfaces.

Enable `interpolation`. A `Curve` validates samples once, supports root
crossings, and accelerates monotone batches with `sample_many_into`;
`ChebyshevCurve` offers `O(N)` barycentric evaluation, analytic derivatives,
and exact Clenshaw–Curtis integration; `rational::AaaApproximant` (and `ComplexAaaApproximant`,
`VectorAaaApproximant`, `MatrixPoleResidueModel`, and `VectorFitting` /
`VectorFittingWorkspace` with `complex`) implements Nakatsukasa–Sète–Trefethen
scalar and shared-pole multi-port AAA barycentric rational fitting,
Gustavsen–Semlyen Relaxed Vector Fitting (`VF3`) with QR column-compressed
multi-port pole relocation and real state-space export, Lawson minimax
refinement, pole-residue extraction, Froissart cleanup, LHP stability
filtering, and convex passivity verification/enforcement; `BSplineCurve` / `BSplineSurface` /
`NurbsCurve` provide Cox–de Boor evaluation, analytic derivatives, knot
insertion, and QR least-squares fitting; `RbfInterpolator` and
`GaussianProcess` provide scattered-data surrogates with predictive variance
and analytical LOOCV; `BicubicGrid`, `MonotoneBicubicGrid`,
`MonotoneTricubicGrid`, `MonotoneQuadricubicGrid`, and `SparseChebyshevGrid`
provide smooth and shape-preserving 2D–8D tables with analytical gradients.

```rust
use broomstick::interpolation::{
    AaaApproximant, AaaOptions, Axis, Boundary, ChebyshevCurve, Curve, Cursor, GaussianProcess,
    GpKernel, Interpolation, MonotoneBicubicGrid, NurbsCurve, SparseChebyshevGrid, SplineBoundary,
};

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

    let cheb = ChebyshevCurve::from_fn(0.0, core::f64::consts::PI, 21, f64::sin)?;
    assert!((cheb.integrate() - 2.0).abs() <= 1e-13);

    let xs: Vec<f64> = (0..60).map(|i| -1.2 + 2.4 * (i as f64) / 59.0).collect();
    let ys: Vec<f64> = xs.iter().map(|&x| x.tan()).collect();
    let aaa = AaaApproximant::fit(&xs, &ys, AaaOptions::default())?;
    assert!((aaa.eval(0.5)? - 0.5_f64.tan()).abs() <= 1e-12);

    let mono = MonotoneBicubicGrid::new(
        [
            Axis::new(vec![0.0, 1.0], Boundary::Clamp),
            Axis::new(vec![0.0, 1.0], Boundary::Clamp),
        ],
        vec![0.0, 1.0, 2.0, 4.0],
        true,
    )?;
    assert!(mono.sample([0.5, 0.5])? >= 0.0);

    let sg = SparseChebyshevGrid::from_fn(&[(0.0, 1.0), (0.0, 1.0)], 3, |p| p[0] + p[1])?;
    assert!((sg.sample(&[0.3, 0.7])? - 1.0).abs() <= 1e-12);

    let circle = NurbsCurve::<2>::unit_circle();
    let p = circle.sample(0.37)?;
    assert!((p[0] * p[0] + p[1] * p[1] - 1.0).abs() <= 1e-14);

    let pts: [&[f64]; 3] = [&[0.0], &[1.0], &[2.0]];
    let gp = GaussianProcess::fit(
        &pts,
        &[0.0, 1.0, 0.0],
        GpKernel::Matern52 {
            length_scale: 1.0,
            variance: 1.0,
        },
        1e-8,
    )?;
    assert!(gp.predict(&[1.0])?.variance < 1e-6);
    Ok(())
}
```

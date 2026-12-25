Linear, PCHIP, Modified Akima, C² cubic splines, Chebyshev barycentric curves, log/complex curves and 2D grids.

Enable `interpolation`. A `Curve` validates samples once, supports root
crossings, and accelerates monotone batches with `sample_many_into`;
`ChebyshevCurve` offers $O(N)$ barycentric evaluation, analytic derivatives,
and exact Clenshaw–Curtis integration; `BicubicGrid` provides smooth 2D
interpolation with gradients.

```rust
use broomstick::interpolation::{
    Axis, Boundary, ChebyshevCurve, Curve, Cursor, Interpolation, SplineBoundary,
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
    Ok(())
}
```

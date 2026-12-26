//! Integration tests for monotonicity, continuity, and shape-preserving interpolation invariants.

use broomstick_interpolation::{Axis, Boundary, Curve, Grid, Interpolation};

const KINDS: [Interpolation; 2] = [Interpolation::Linear, Interpolation::MonotoneCubic];

#[test]
fn flat_segments_are_exact_even_between_nonconstant_neighbors() {
    for kind in KINDS {
        let curve = Curve::new(
            Axis::new(vec![-1., 0., 1., 2.], Boundary::Reject),
            vec![0., 0.1, 0.1, 1.],
            kind,
        )
        .unwrap();

        for x in [0.0001, 0.1, 0.5, 0.9, 0.99999] {
            assert_eq!(curve.sample(x), Ok(0.1));
            assert_eq!(curve.sample_with_slope(x), Ok((0.1, 0.0)));
        }
    }
}

#[test]
fn cubic_derivative_does_not_overflow_before_cancellation() {
    let curve = Curve::new(
        Axis::new(vec![0., 1.], Boundary::Reject),
        vec![0., f64::MAX],
        Interpolation::MonotoneCubic,
    )
    .unwrap();

    assert_eq!(curve.sample_with_slope(0.5), Ok((f64::MAX / 2., f64::MAX)));
}

#[test]
fn extrapolation_does_not_require_a_representable_relative_coordinate() {
    let tiny = f64::from_bits(1);
    let axis = Axis::new(vec![0., tiny], Boundary::Linear);
    let grid = Grid::new([axis.clone()], axis.knots.clone()).unwrap();

    for x in [-1., 1., f64::MAX] {
        for kind in KINDS {
            let curve = Curve::new(axis.clone(), axis.knots.clone(), kind).unwrap();

            assert_eq!(curve.sample(x), Ok(x));
            assert_eq!(curve.sample_with_slope(x), Ok((x, 1.)));
        }

        assert_eq!(grid.sample([x]), Ok(x));
    }
}

#[test]
fn monotone_samples_stay_in_their_segment() {
    let knots = [0., 0.001, 1., 3., 40., 42.];

    for scale in [1e-250, 1., 1e250, -1e-250, -1., -1e250] {
        let values = [-10., -1., 0.1, 0.1, 0.5, 100.].map(|v| v * scale);
        let curve = Curve::new(
            Axis::new(knots.to_vec(), Boundary::Reject),
            values.to_vec(),
            Interpolation::MonotoneCubic,
        )
        .unwrap();

        for (&[x0, x1], &[a, b]) in knots.array_windows().zip(values.array_windows()) {
            let mut last = a;
            for step in 0..=256 {
                let x = x0 + (x1 - x0) * (f64::from(step) / 256.);
                let y = curve.sample(x).unwrap();

                assert!((a.min(b)..=a.max(b)).contains(&y));
                assert!(if scale > 0. { y >= last } else { y <= last });
                last = y;
            }
        }
    }
}

#[test]
fn cached_values_do_not_require_representable_partials() {
    use broomstick_interpolation::{Cursor, Error};

    let axis = Axis::new(vec![0., 0.5], Boundary::Reject);
    let values = vec![0., f64::MAX];
    let curve = Curve::new(axis.clone(), values.clone(), Interpolation::Linear).unwrap();
    let grid = Grid::new([axis], values).unwrap();
    let mut cursor = Cursor::default();

    for x in [0., 0.25, 0.5, 0.125] {
        let expected = Ok(f64::MAX * (2. * x));

        assert_eq!(curve.sample_with_cursor(x, &mut cursor), expected);
        assert_eq!(grid.sample_with_cursor([x], &mut cursor), expected);
        assert_eq!(
            curve.sample_with_slope_and_cursor(x, &mut cursor),
            Err(Error::NonFinite)
        );
        assert_eq!(grid.sample_with_gradient([x]), Err(Error::NonFinite));
    }
}

#[test]
fn cursors_survive_jumps_and_reuse_across_tables() {
    use broomstick_interpolation::Cursor;

    let mut curve_cursor = Cursor::default();
    let mut grid_cursor = Cursor::default();

    for size in [8, 2, 5] {
        let knots: Vec<_> = (0..size).map(f64::from).collect();
        let axis = Axis::new(knots.clone(), Boundary::Clamp);
        let curve = Curve::new(axis.clone(), knots.clone(), Interpolation::MonotoneCubic).unwrap();
        let values = knots
            .iter()
            .flat_map(|x| knots.iter().map(move |y| x + y))
            .collect();
        let grid = Grid::new([axis.clone(), axis], values).unwrap();

        for x in [-1., 1., 3.75, 0.25, 6.5] {
            let point = [x, x / 2.];

            assert_eq!(
                curve.sample_with_cursor(x, &mut curve_cursor),
                curve.sample(x)
            );
            assert_eq!(
                grid.sample_with_cursor(point, &mut grid_cursor),
                grid.sample(point)
            );
            assert_eq!(
                grid.sample_with_gradient_and_cursor(point, &mut grid_cursor),
                grid.sample_with_gradient(point)
            );
        }
    }
}

#[test]
fn hermite_rescales_large_derivatives_without_changing_general_cubics() {
    use broomstick_interpolation::hermite;

    let scale = f64::MAX;
    let (_, slope) = hermite(0.5, 1., 0., 0.75 * scale, scale, 0.5 * scale);

    assert!((slope / scale - 0.75).abs() <= f64::EPSILON);

    // Nonzero tangents on a flat segment are valid for unconstrained cubics.
    let (_, slope) = hermite(0.5, f64::from_bits(1), 0., 0., 0.25, 0.25);
    assert_eq!(slope, -0.125);
}

#[test]
fn cached_search_respects_right_hand_slopes_for_every_knot() {
    use broomstick_interpolation::Cursor;

    for n in 2..40 {
        let knots: Vec<_> = (0..n).map(f64::from).collect();
        let data = knots.iter().map(|x| x * x).collect();
        let curve = Curve::new(
            Axis::new(knots, Boundary::Reject),
            data,
            Interpolation::Linear,
        )
        .unwrap();

        let mut cursor = Cursor::default();

        for i in (0..n).chain((0..n).rev()) {
            let x = f64::from(i);
            let slope = f64::from(2 * i.min(n - 2) + 1);

            assert_eq!(
                curve.sample_with_slope_and_cursor(x, &mut cursor),
                Ok((x * x, slope))
            );
            assert_eq!(curve.sample_with_slope(x), Ok((x * x, slope)));
        }
    }
}

fn identity_curve(kind: Interpolation) -> Curve {
    let axis = Axis::new(vec![-1e16, 0.], Boundary::Reject);
    Curve::new(axis, vec![-1e16, 0.], kind).unwrap()
}

#[test]
fn linear_curve_resolves_points_near_the_right_knot() {
    assert_eq!(identity_curve(Interpolation::Linear).sample(-1.), Ok(-1.));
}

#[test]
fn cubic_curve_resolves_points_near_the_right_knot() {
    assert_eq!(
        identity_curve(Interpolation::MonotoneCubic).sample(-1.),
        Ok(-1.)
    );
}

#[test]
fn grid_resolves_points_near_the_right_knot() {
    let axis = Axis::new(vec![-1e16, 0.], Boundary::Reject);
    let grid = Grid::new([axis], vec![-1e16, 0.]).unwrap();
    assert_eq!(grid.sample([-1.]), Ok(-1.));
}

#[test]
fn reducing_a_periodic_argument_preserves_the_origin() {
    let axis = Axis::new(vec![1., 2., 3.], Boundary::Periodic);
    let curve = Curve::new(axis, vec![0., 10., 0.], Interpolation::Linear).unwrap();

    for x in [2_f64.powi(54), -2_f64.powi(54)] {
        assert_eq!(curve.sample_with_slope(x), Ok((10., -10.)));
    }
    assert_eq!(curve.sample_with_slope(3.), Ok((0., 10.)));
}

#[test]
fn right_anchored_cubics_keep_the_orientation_of_the_tangent() {
    let axis = Axis::new(vec![0., 1., 2.], Boundary::Linear);
    let curve = Curve::new(axis, vec![0., 1., 4.], Interpolation::MonotoneCubic).unwrap();

    // On the first segment the interpolant is (3x² - x³) / 2.
    assert_eq!(curve.sample_with_slope(0.75), Ok((0.6328125, 1.40625)));
    assert_eq!(curve.sample_with_slope(2.5), Ok((6., 4.)));
}

#[test]
fn pchip_endpoints_do_not_overflow_near_max_and_stay_monotone() {
    use broomstick_interpolation::pchip_slopes;

    // Secants are ±0.8 * MAX (both finite), while 3 * |a| and a + w*(a - b) exceed MAX.
    let x = [0., 1., 2.];
    let y = [0., 0.8 * f64::MAX, 0.];
    let slopes = pchip_slopes(&x, &y).unwrap();

    assert!(slopes.iter().all(|s| s.is_finite()));
    assert_eq!(slopes[0], f64::MAX);
    assert_eq!(slopes[1], 0.);
    assert_eq!(slopes[2], -f64::MAX);

    let curve = Curve::new(
        Axis::new(x.to_vec(), Boundary::Reject),
        y.to_vec(),
        Interpolation::MonotoneCubic,
    )
    .unwrap();
    let mut prev = 0.;

    for step in 0..=64 {
        let q = f64::from(step) / 64.;
        let v = curve.sample(q).unwrap();

        assert!(v.is_finite() && v >= prev && v <= y[1]);
        prev = v;
    }

    // Secant is 0.2 * MAX and next secant is -MAX with w = 0.875:
    // intermediate a + w*(a - b) = 1.25 * MAX overflows unscaled, while
    // clamped 3 * a = 0.6 * MAX is finite and exact.
    let slopes2 =
        pchip_slopes(&[0., 0.875, 1.0], &[0., 0.175 * f64::MAX, 0.05 * f64::MAX]).unwrap();

    assert!((slopes2[0] / (0.6 * f64::MAX) - 1.).abs() < 1e-14);
}

#[test]
fn hermite_preserves_balanced_width_and_slope_products() {
    use broomstick_interpolation::hermite;

    // Large h with tiny normal slope: h * k = 2.0, while t * k alone underflows to 0.
    let (v, _) = hermite(1e-20, 1e305, 0., 1., 0., 2e-305);

    assert!((v - 1e-40).abs() <= 1e-55, "got {v:e}");

    // Tiny h with huge normal slope: h * m = 1.0, while h * t * r alone underflows to 0.
    let (v, _) = hermite(1e-20, 1e-305, 0., 1., 1e305, 0.);

    assert!((v - 1e-20).abs() <= 1e-35, "got {v:e}");

    // When h * m overflows but h * t * r is O(1), fallback stays finite.
    let (v, _) = hermite(1e-200, 1e200, 0., 1., 1e200, 0.);

    assert!((v / 1e200 - 1.).abs() <= 1e-14, "got {v:e}");
}

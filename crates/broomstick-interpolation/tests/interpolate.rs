//! Integration tests for 1D curves, N-D grids, and boundary policies.

use broomstick_interpolation::*;

#[test]
fn tiny_slopes_and_plateaus() {
    let x = [0., 1., 2.];

    for y in [1e-200, -1e-200, f64::from_bits(1)] {
        assert_eq!(pchip_slopes(&x, &[0., y, 2. * y]).unwrap(), vec![y; 3]);
    }

    assert_eq!(pchip_slopes(&x, &[1., 2., 1.]).unwrap()[1], 0.);
    assert_eq!(
        pchip_slopes(&x, &[1., 2.]),
        Err(Error::SampleCount {
            expected: 3,
            actual: 2
        })
    );
    assert_eq!(
        pchip_slopes(&[0., 0.], &[1., 2.]),
        Err(Error::NonIncreasing { axis: 0, index: 1 })
    );
}

#[test]
fn seam_and_gradients() {
    let axis = Axis::new(vec![0., 1., 2.], Boundary::Periodic);
    let curve = Curve::new(axis, vec![0., 1., 0.], Interpolation::MonotoneCubic).unwrap();

    assert_eq!(curve.sample_with_slope(-0.2), curve.sample_with_slope(1.8));

    let axis = Axis::new(vec![0., 1.], Boundary::Clamp);
    let grid = Grid::new([axis.clone(), axis], vec![0., 1., 2., 3.]).unwrap();

    assert_eq!(
        grid.sample_with_gradient_and_cursor([0.5, 2.], &mut Cursor::default())
            .unwrap(),
        (2., [2., 0.])
    );
    assert!((log_log([1., 100.], [10., 1000.], 10.).unwrap() - 100.).abs() < 1e-12);
}

#[test]
fn logarithmic_axes_and_extreme_slope_ratios() {
    assert_eq!(log_linear([1., 4.], [-1., 1.], 2.), Ok(0.));
    assert!((log_log([1., 4.], [1., 16.], 2.).unwrap() - 4.).abs() < 1e-14);
    assert_eq!(log_log([1., 4.], [0., 16.], 2.), Err(Error::Outside));

    let (a, b) = clamp_hermite_slopes(1., 0., 1e-210, 1e210, 0.);

    assert_eq!((a, b), (3e-210, 0.));
}

#[test]
fn periodic_table_reproduces_its_own_knots() {
    let knots = vec![-1., 0., 1e-17, 1.];

    for kind in [Interpolation::Linear, Interpolation::MonotoneCubic] {
        let c = Curve::new(
            Axis::new(knots.clone(), Boundary::Periodic),
            vec![0., 0., 1., 0.],
            kind,
        )
        .unwrap();

        assert_eq!(c.sample(knots[2]), Ok(1.), "{kind:?}");
    }
}

#[test]
fn constant_extrapolation_is_constant() {
    let c = Curve::new(
        Axis::new(vec![0., 1.], Boundary::Linear),
        vec![2., 2.],
        Interpolation::Linear,
    )
    .unwrap();

    assert_eq!(c.sample(1e16), Ok(2.));
}

#[test]
fn log_log_extrapolation_preserves_identity() {
    let pair = [10., 10.000000000000002];
    let actual = log_log(pair, pair, 20.).unwrap();

    assert!((actual - 20.).abs() < 1e-12, "identity gave {actual}");
}

#[test]
fn constant_grid_has_zero_gradient() {
    let h = 1e-12;
    let a = Axis::new(vec![0., h], Boundary::Reject);
    let g = Grid::new([a.clone(), a], vec![101_325.; 4]).unwrap();
    let (_, gradient) = g
        .sample_with_gradient_and_cursor([0.7 * h, 0.5 * h], &mut Cursor::default())
        .unwrap();

    assert_eq!(gradient, [0., 0.]);
}

#[test]
fn value_only_lookup_can_succeed_without_a_finite_derivative() {
    let c = Curve::new(
        Axis::new(vec![0., 1.], Boundary::Reject),
        vec![-1e308, 1e308],
        Interpolation::Linear,
    )
    .unwrap();

    assert_eq!(c.sample(0.5), Ok(0.));
}

#[test]
fn scaled_identity_and_power_law_tables() {
    for exponent in [-900, -450, -10, 0, 10, 450, 900] {
        let scale = 2f64.powi(exponent);
        let x = [scale, 2. * scale, 4. * scale];

        for kind in [Interpolation::Linear, Interpolation::MonotoneCubic] {
            let curve =
                Curve::new(Axis::new(x.to_vec(), Boundary::Reject), x.to_vec(), kind).unwrap();

            for i in 4..=16 {
                let t = f64::from(i) / 4.;
                let (y, slope) = curve.sample_with_slope(scale * t).unwrap();

                assert_eq!((y / scale, slope), (t, 1.));
            }
        }

        for t in [0.125, 0.75, 1., 1.5, 2., 8.] {
            let y = log_log([scale, 2. * scale], [scale, 4. * scale], scale * t).unwrap();
            assert!((y / scale / (t * t) - 1.).abs() < 1e-12);
        }
    }
}

#[test]
fn affine_grid_recovers_both_partial_derivatives() {
    for h in [1e-250, 1e-12, 1., 1e250] {
        let axis = Axis::new(vec![0., h], Boundary::Reject);
        let grid = Grid::new([axis.clone(), axis], vec![0., -h, 2. * h, h]).unwrap();

        for i in 0..=8 {
            let x = h * (f64::from(i) / 8.);
            let point = [x, h - x];
            let (value, [dx, dy]) = grid
                .sample_with_gradient_and_cursor(point, &mut Cursor::default())
                .unwrap();

            assert_eq!(grid.sample(point), Ok(value));
            assert!((value / h - (3. * x / h - 1.)).abs() < 1e-14);
            assert!((dx - 2.).abs() < 1e-14 && (dy + 1.).abs() < 1e-14);
        }
    }
}

#[test]
fn grid_validation_locates_the_invalid_input() {
    let axis = |knots| Axis::new(knots, Boundary::Reject);
    let error = |knots| Grid::new([axis(vec![0., 1.]), axis(knots)], vec![0.; 4]).unwrap_err();

    assert_eq!(error(vec![0.]), Error::TooFewKnots { axis: 1, count: 1 });
    assert_eq!(
        error(vec![1., 1.]),
        Error::NonIncreasing { axis: 1, index: 1 }
    );
    assert_eq!(
        error(vec![0., f64::NAN]),
        Error::NonFiniteKnot { axis: 1, index: 1 }
    );
    assert_eq!(
        error(vec![-f64::MAX, f64::MAX]),
        Error::AxisTooWide { axis: 1 }
    );
    assert_eq!(
        error(vec![0., 1., 2.]),
        Error::SampleCount {
            expected: 6,
            actual: 4
        }
    );

    let periodic = Axis::new(vec![0., 1.], Boundary::Periodic);
    let grid = |last| {
        Grid::new(
            [periodic.clone(), axis(vec![0., 1.])],
            vec![1., 2., 1., last],
        )
    };

    assert_eq!(
        grid(3.).unwrap_err(),
        Error::OpenSeam {
            axis: 0,
            first: 1,
            last: 3
        }
    );
    assert_eq!(
        grid(f64::NAN).unwrap_err(),
        Error::NonFiniteSample { index: 3 }
    );
}

#[test]
fn borrowed_slices_domains_and_batch_sampling() {
    let x = [0., 1., 2., 4.];
    let y = [0., 1., 4., 16.];

    let linear = Curve::from_slices(&x, &y, Boundary::Reject, Interpolation::Linear).unwrap();
    let cubic = Curve::from_slices(&x, &y, Boundary::Clamp, Interpolation::MonotoneCubic).unwrap();

    assert_eq!(linear.domain(), (0., 4.));
    assert_eq!(linear.interpolation(), Interpolation::Linear);
    assert_eq!(cubic.domain(), (0., 4.));
    assert_eq!(cubic.interpolation(), Interpolation::MonotoneCubic);

    let queries = [0., 0.5, 1.5, 3.0, 4.0];
    let mut out = [0.; 5];

    linear.sample_many_into(&queries, &mut out).unwrap();

    for (&q, &v) in queries.iter().zip(&out) {
        assert_eq!(v, linear.sample(q).unwrap());
    }

    assert_eq!(
        linear.sample_many_into(&queries, &mut out[..4]),
        Err(Error::SampleCount {
            expected: 5,
            actual: 4
        })
    );

    let x0 = [1., 3.];
    let x1 = [-2., 2.];
    let z = [0., 4., 2., 6.];
    let grid = Grid::from_slices(
        [
            SliceAxis::new(&x0, Boundary::Reject),
            SliceAxis::new(&x1, Boundary::Clamp),
        ],
        &z,
    )
    .unwrap();

    assert_eq!(grid.domains(), [(1., 3.), (-2., 2.)]);

    let pts = [[1., -2.], [2., 0.], [3., 10.]];
    let mut gout = [0.; 3];

    grid.sample_many_into(&pts, &mut gout).unwrap();

    for (&p, &v) in pts.iter().zip(&gout) {
        assert_eq!(v, grid.sample(p).unwrap());
    }

    assert_eq!(
        grid.sample_many_into(&pts, &mut gout[..2]),
        Err(Error::SampleCount {
            expected: 3,
            actual: 2
        })
    );
}

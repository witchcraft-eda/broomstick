//! Integration tests for bicubic grids, logarithmic curves, splines, and cursors.

use broomstick_interpolation::{
    Axis, BicubicGrid, Boundary, Cursor, Curve, Error, Interpolation, LogCurve, LogScale,
    SliceAxis, SplineBoundary,
};

#[test]
fn c2_not_a_knot_and_clamped_splines_reproduce_arbitrary_cubics_and_c2_continuity() {
    let f = |x: f64| 0.5 * x.powi(3) - 2.25 * x.powi(2) + 1.75 * x - 3.0;
    let df = |x: f64| 1.5 * x.powi(2) - 4.5 * x + 1.75;

    let knots = [-2.0, -0.5, 0.25, 1.5, 3.0, 4.25];
    let values: Vec<f64> = knots.iter().map(|&x| f(x)).collect();

    // Not-a-knot reproduces arbitrary cubics exactly for n >= 4.
    let nak = Curve::from_slices(
        &knots,
        &values,
        Boundary::Reject,
        Interpolation::CubicSpline(SplineBoundary::NotAKnot),
    )
    .unwrap();

    assert_eq!(
        nak.interpolation(),
        Interpolation::CubicSpline(SplineBoundary::NotAKnot)
    );

    // Clamped with exact endpoint derivatives also reproduces cubics exactly.
    let clamped = Curve::from_slices(
        &knots,
        &values,
        Boundary::Reject,
        Interpolation::CubicSpline(SplineBoundary::Clamped(
            df(knots[0]),
            df(*knots.last().unwrap()),
        )),
    )
    .unwrap();

    for curve in [&nak, &clamped] {
        for step in 0..=80 {
            let x = -2.0 + 6.25 * (f64::from(step) / 80.0);
            let (y, dy) = curve.sample_with_slope(x).unwrap();

            assert!((y - f(x)).abs() <= 1e-12, "x={x}: {y} vs {}", f(x));
            assert!((dy - df(x)).abs() <= 1e-12, "x={x}: {dy} vs {}", df(x));
        }
    }

    // Natural spline: verify C^2 continuity across every interior knot AND S'' = 0 at ends.
    let natural = Curve::from_slices(
        &knots,
        &[0.0, 1.2, -0.4, 2.5, 0.3, -1.0],
        Boundary::Reject,
        Interpolation::CubicSpline(SplineBoundary::Natural),
    )
    .unwrap();

    let segs: Vec<_> = natural.segments().collect();
    let d2_left = |s: broomstick_interpolation::Segment| {
        let [a, b] = s.values;
        let [m, k] = s.slopes.unwrap();
        let d = (b - a) / s.width;
        (6.0 * d - 4.0 * m - 2.0 * k) / s.width
    };
    let d2_right = |s: broomstick_interpolation::Segment| {
        let [a, b] = s.values;
        let [m, k] = s.slopes.unwrap();
        let d = (b - a) / s.width;
        (-6.0 * d + 2.0 * m + 4.0 * k) / s.width
    };

    assert!(d2_left(segs[0]).abs() <= 1e-12);
    assert!(d2_right(*segs.last().unwrap()).abs() <= 1e-12);

    for w in segs.windows(2) {
        let left_val = d2_right(w[0]);
        let right_val = d2_left(w[1]);

        assert!(
            (left_val - right_val).abs() <= 1e-11,
            "C^2 discontinuity: {left_val} vs {right_val}"
        );
    }

    // Not-a-knot handles n == 2 (linear) and n == 3 (exact quadratic) cleanly.
    let c2 = Curve::from_slices(
        &[1.0, 4.0],
        &[2.0, 11.0],
        Boundary::Reject,
        Interpolation::CubicSpline(SplineBoundary::NotAKnot),
    )
    .unwrap();

    assert_eq!(c2.sample_with_slope(2.5).unwrap(), (6.5, 3.0));

    let q = |x: f64| 2.0 * x * x - 3.0 * x + 1.0;
    let qy = [q(0.0), q(1.0), q(3.5)];
    let c3 = Curve::from_slices(
        &[0.0, 1.0, 3.5],
        &qy,
        Boundary::Reject,
        Interpolation::CubicSpline(SplineBoundary::NotAKnot),
    )
    .unwrap();

    for x in [0.25, 0.75, 2.0, 3.0] {
        let (y, dy) = c3.sample_with_slope(x).unwrap();

        assert!((y - q(x)).abs() <= 1e-13);
        assert!((dy - (4.0 * x - 3.0)).abs() <= 1e-13);
    }

    // Periodic C^2 spline on sin(x) matches C^2 continuity across seam.
    let p_knots: Vec<f64> = (0..=8)
        .map(|i| core::f64::consts::TAU * f64::from(i) / 8.0)
        .collect();
    let mut p_vals_closed: Vec<f64> = p_knots.iter().map(|&x| x.sin()).collect();
    *p_vals_closed.last_mut().unwrap() = p_vals_closed[0];

    let periodic = Curve::new(
        Axis::new(p_knots, Boundary::Periodic),
        p_vals_closed,
        Interpolation::CubicSpline(SplineBoundary::Natural),
    )
    .unwrap();
    let psegs: Vec<_> = periodic.segments().collect();

    assert!((d2_right(*psegs.last().unwrap()) - d2_left(psegs[0])).abs() <= 1e-12);
    assert!((periodic.sample(1.0).unwrap() - 1.0_f64.sin()).abs() <= 1e-3);

    // Non-finite clamped slopes are rejected.
    assert_eq!(
        Curve::from_slices(
            &[0.0, 1.0],
            &[0.0, 1.0],
            Boundary::Reject,
            Interpolation::CubicSpline(SplineBoundary::Clamped(f64::NAN, 0.0)),
        )
        .unwrap_err(),
        Error::NonFinite
    );
}

#[test]
fn curve_crossings_find_exact_linear_pchip_and_spline_roots_and_deduplicate_knots() {
    // Linear curve with interior knot crossing and flat segment on target.
    let lin = Curve::from_slices(
        &[0.0, 1.0, 2.0, 3.0, 4.0],
        &[-1.0, 0.0, 1.0, 0.0, -1.0],
        Boundary::Reject,
        Interpolation::Linear,
    )
    .unwrap();

    assert_eq!(lin.crossings(0.0), vec![1.0, 3.0]);
    assert_eq!(lin.first_crossing(0.0), Some(1.0));
    assert_eq!(lin.crossings(0.5), vec![1.5, 2.5]);
    assert_eq!(lin.first_crossing(0.5), Some(1.5));
    assert_eq!(lin.crossings(2.0), Vec::<f64>::new());
    assert_eq!(lin.first_crossing(2.0), None);
    assert_eq!(lin.crossings(f64::NAN), Vec::<f64>::new());

    // Exact cubic polynomial (x - 0.5)(x - 1.5)(x - 2.5) via NotAKnot spline:
    // crossings at 0.5, 1.5, 2.5 including overshoot above/below knot values!
    let poly = |x: f64| (x - 0.5) * (x - 1.5) * (x - 2.5);
    let knots = [0.0, 1.0, 2.0, 3.0];
    let vals: Vec<f64> = knots.iter().map(|&x| poly(x)).collect();
    let spline = Curve::from_slices(
        &knots,
        &vals,
        Boundary::Reject,
        Interpolation::CubicSpline(SplineBoundary::NotAKnot),
    )
    .unwrap();

    let zeros = spline.crossings(0.0);

    assert_eq!(zeros.len(), 3);
    assert!((zeros[0] - 0.5).abs() <= 1e-13);
    assert!((zeros[1] - 1.5).abs() <= 1e-13);
    assert!((zeros[2] - 2.5).abs() <= 1e-13);
    assert!((spline.first_crossing(0.0).unwrap() - 0.5).abs() <= 1e-13);

    // Overshoot crossing: between knots x=0 (y=-1.875) and x=1 (y=+0.375) and x=2 (y=-0.375),
    // local max near x=0.923 reaches > +0.3849, so target = 0.38 crosses TWICE in [0, 2]!
    let high = spline.crossings(0.38);

    assert_eq!(high.len(), 3, "got {high:?}");

    for &r in &high {
        assert!((spline.sample(r).unwrap() - 0.38).abs() <= 1e-13);
    }

    // MonotoneCubic crossings verify exact residual at every returned root.
    let pchip = Curve::from_slices(
        &[0.0, 1.0, 2.0, 3.0],
        &[0.0, 1.0, 8.0, 27.0],
        Boundary::Reject,
        Interpolation::MonotoneCubic,
    )
    .unwrap();
    let hits = pchip.crossings(4.0);

    assert_eq!(hits.len(), 1);
    assert!((pchip.sample(hits[0]).unwrap() - 4.0).abs() <= 1e-13);
    assert_eq!(pchip.first_crossing(4.0), Some(hits[0]));
}

#[test]
fn log_curve_serves_bode_and_noise_density_metrics_cleanly() {
    // 1. Noise spectral density: 1/f power law S(f) = 1e-12 / f (log-x, log-y)
    let freq = [10.0, 100.0, 1_000.0, 10_000.0];
    let dens = [1e-13, 1e-14, 1e-15, 1e-16];
    let noise = LogCurve::from_slices(
        &freq,
        &dens,
        Boundary::Reject,
        LogScale::Log,
        Interpolation::Linear,
    )
    .unwrap();

    assert_eq!(noise.domain(), (10.0, 10_000.0));
    assert_eq!(noise.y_scale(), LogScale::Log);
    assert!(
        (noise.sample(316.227_766_016_837_96).unwrap() - 1e-12 / 316.227_766_016_837_96).abs()
            <= 1e-26
    );
    assert!((noise.first_crossing(1e-12 / 250.0).unwrap() - 250.0).abs() <= 1e-10);
    assert_eq!(noise.sample(0.0), Err(Error::Outside));

    // 2. Bode magnitude (dB) and phase (deg) on a single-pole rolloff:
    //    40 dB DC gain, -20 dB/dec from 1 kHz to 1 MHz -> 0 dB at 100 kHz, -3 dB at 10^(3 + 3/20) Hz.
    let f_bode = [100.0, 1_000.0, 10_000.0, 100_000.0, 1_000_000.0];
    let mag_db = [40.0, 40.0, 20.0, 0.0, -20.0];
    let phase_deg = [-5.0, -45.0, -84.0, -120.0, -170.0];

    let mag = LogCurve::from_slices(
        &f_bode,
        &mag_db,
        Boundary::Reject,
        LogScale::Linear,
        Interpolation::Linear,
    )
    .unwrap();
    let phase = LogCurve::from_slices(
        &f_bode,
        &phase_deg,
        Boundary::Clamp,
        LogScale::Linear,
        Interpolation::Linear,
    )
    .unwrap();

    // f_3db = first crossing of (dc_gain - 3 dB) = 37 dB
    let f_3db = mag.first_crossing(37.0).unwrap();
    let expected_f3db = 1_000.0 * 10.0_f64.powf(3.0 / 20.0);

    assert!((f_3db - expected_f3db).abs() <= 1e-9);

    // UGF and phase margin
    let ugf = mag.first_crossing(0.0).unwrap();
    let pm = 180.0 + phase.sample(ugf).unwrap();

    assert!((ugf - 100_000.0).abs() <= 1e-9);
    assert!((pm - 60.0).abs() <= 1e-12);

    // Batch sampling with cursor matches single-point queries
    let qs = [200.0, 3_000.0, 50_000.0, 500_000.0];
    let mut batch = [0.0; 4];

    mag.sample_many_into(&qs, &mut batch).unwrap();

    for (&q, &v) in qs.iter().zip(&batch) {
        assert_eq!(v, mag.sample(q).unwrap());
    }
}

#[cfg(feature = "complex")]
#[test]
fn complex_curve_supports_cartesian_and_unwrapped_polar_interpolation() {
    use broomstick_complex::{Complex64, Magnitude};
    use broomstick_interpolation::{ComplexCurve, ComplexInterpolation};

    // Unit phasor rotating past 2*pi so phase wrapping occurs in raw arg().
    let angles: Vec<f64> = (0..=8).map(|i| f64::from(i) * 1.2).collect();
    let phasors: Vec<Complex64> = angles
        .iter()
        .map(|&a| Complex64::new(a.cos(), a.sin()))
        .collect();

    let polar = ComplexCurve::from_slices(
        &angles,
        &phasors,
        Boundary::Reject,
        LogScale::Linear,
        ComplexInterpolation::Polar,
        Interpolation::Linear,
    )
    .unwrap();

    // Midpoint between consecutive angles stays strictly on the unit circle!
    let mut cursor = Cursor::default();

    for step in 0..=40 {
        let a = 9.6 * (f64::from(step) / 40.0);
        let z = polar.sample_with_cursor(a, &mut cursor).unwrap();

        assert!((z.abs() - 1.0).abs() <= 1e-14, "a={a}: |z|={}", z.abs());
        assert!((z.re - a.cos()).abs() <= 1e-13);
        assert!((z.im - a.sin()).abs() <= 1e-13);
    }

    // Cartesian spline on a log-frequency sweep
    let freqs = [1.0, 10.0, 100.0, 1_000.0];
    let vals = [
        Complex64::new(1.0, 0.0),
        Complex64::new(2.0, -1.0),
        Complex64::new(3.0, -2.0),
        Complex64::new(4.0, -3.0),
    ];
    let cart = ComplexCurve::from_slices(
        &freqs,
        &vals,
        Boundary::Reject,
        LogScale::Log,
        ComplexInterpolation::Cartesian,
        Interpolation::Linear,
    )
    .unwrap();

    let mid = cart.sample(10.0_f64.sqrt()).unwrap();

    assert!((mid.re - 1.5).abs() <= 1e-14);
    assert!((mid.im - (-0.5)).abs() <= 1e-14);

    let mut out = [Complex64::new(0.0, 0.0); 2];

    cart.sample_many_into(&[1.0, 100.0], &mut out).unwrap();

    assert_eq!(out[0], vals[0]);
    assert_eq!(out[1], vals[2]);
}

#[test]
fn bicubic_grid_reproduces_all_bicubic_polynomials_and_analytical_gradients() {
    let xs = [-1.5, -0.25, 0.75, 2.0, 3.5];
    let ys = [-2.0, -0.5, 0.5, 1.75, 3.0];
    let nx = xs.len();
    let ny = ys.len();

    // Test every basis monomial x^i * y^j for 0 <= i, j <= 3!
    for ix in 0..=3_i32 {
        for iy in 0..=3_i32 {
            let f = |x: f64, y: f64| x.powi(ix) * y.powi(iy);
            let fx = |x: f64, y: f64| {
                if ix == 0 {
                    0.0
                } else {
                    f64::from(ix) * x.powi(ix - 1) * y.powi(iy)
                }
            };
            let fy = |x: f64, y: f64| {
                if iy == 0 {
                    0.0
                } else {
                    x.powi(ix) * f64::from(iy) * y.powi(iy - 1)
                }
            };

            let mut values = Vec::with_capacity(nx * ny);

            for &x in &xs {
                for &y in &ys {
                    values.push(f(x, y));
                }
            }

            let grid = BicubicGrid::from_slices_with_spline(
                [
                    SliceAxis::new(&xs, Boundary::Reject),
                    SliceAxis::new(&ys, Boundary::Reject),
                ],
                &values,
                SplineBoundary::NotAKnot,
            )
            .unwrap();

            assert_eq!(grid.domains(), [(-1.5, 3.5), (-2.0, 3.0)]);

            let mut cursor = Cursor::<2>::default();

            for &qx in &[-1.5, -0.8, 0.1, 1.3, 2.9, 3.5] {
                for &qy in &[-2.0, -1.1, 0.0, 1.2, 2.4, 3.0] {
                    let (val, [gx, gy]) = grid
                        .sample_with_gradient_and_cursor([qx, qy], &mut cursor)
                        .unwrap();
                    let ev = f(qx, qy);
                    let egx = fx(qx, qy);
                    let egy = fy(qx, qy);
                    let scale = 1.0 + ev.abs() + egx.abs() + egy.abs();

                    assert!(
                        (val - ev).abs() <= 1e-11 * scale,
                        "x^{ix}*y^{iy} at ({qx}, {qy}): val={val}, expected={ev}"
                    );
                    assert!(
                        (gx - egx).abs() <= 1e-11 * scale,
                        "x^{ix}*y^{iy} at ({qx}, {qy}): gx={gx}, expected={egx}"
                    );
                    assert!(
                        (gy - egy).abs() <= 1e-11 * scale,
                        "x^{ix}*y^{iy} at ({qx}, {qy}): gy={gy}, expected={egy}"
                    );
                }
            }
        }
    }

    // Verify PCHIP BicubicGrid, boundary clamping/linear extrapolation, and sample_many.
    let ax = Axis::new(vec![0.0, 1.0, 2.0, 3.0], Boundary::Clamp);
    let ay = Axis::new(vec![0.0, 1.0, 2.0, 3.0], Boundary::Linear);
    let mut plane_vals = Vec::with_capacity(16);

    for i in 0..4 {
        for j in 0..4 {
            plane_vals.push(2.0 * f64::from(i) - 3.0 * f64::from(j) + 5.0);
        }
    }

    let pchip_grid = BicubicGrid::new([ax, ay], plane_vals).unwrap();

    // Exact on affine plane inside and under linear extrapolation along y, clamped along x.
    let (v_in, g_in) = pchip_grid.sample_with_gradient([1.3, 2.4]).unwrap();

    assert!((v_in - (2.0 * 1.3 - 3.0 * 2.4 + 5.0)).abs() <= 1e-13);
    assert!((g_in[0] - 2.0).abs() <= 1e-13);
    assert!((g_in[1] - (-3.0)).abs() <= 1e-13);

    // Clamped on x = 5.0 -> clamped to x = 3.0, gx = 0; linearly extrapolated on y = 4.0
    let (v_ext, g_ext) = pchip_grid.sample_with_gradient([5.0, 4.0]).unwrap();

    assert!((v_ext - (2.0 * 3.0 - 3.0 * 4.0 + 5.0)).abs() <= 1e-13);
    assert_eq!(g_ext[0], 0.0);
    assert!((g_ext[1] - (-3.0)).abs() <= 1e-13);

    let pts = [[0.5, 0.5], [1.5, 2.5], [4.0, -1.0]];
    let mut out = [0.0; 3];

    pchip_grid.sample_many_into(&pts, &mut out).unwrap();

    for (&p, &v) in pts.iter().zip(&out) {
        assert_eq!(v, pchip_grid.sample(p).unwrap());
    }
}

#[test]
fn sample_many_error_handling_for_curve_grid_and_bicubic_grid() {
    use broomstick_interpolation::Grid;

    // Curve::sample_many
    let curve = Curve::from_slices(
        &[0.0, 1.0, 2.0],
        &[1.0, 3.0, 2.0],
        Boundary::Reject,
        Interpolation::MonotoneCubic,
    )
    .unwrap();

    let mut empty = [];
    assert_eq!(curve.sample_many_into(&[], &mut empty), Ok(()));

    let mut out = [0.0; 2];
    assert_eq!(
        curve.sample_many_into(&[0.5, 1.0, 1.5], &mut out),
        Err(Error::SampleCount {
            expected: 3,
            actual: 2,
        })
    );
    assert_eq!(
        curve.sample_many_into(&[0.5, -0.1], &mut out),
        Err(Error::Outside)
    );
    assert_eq!(
        curve.sample_many_into(&[0.5, f64::NAN], &mut out),
        Err(Error::NonFinite)
    );
    assert_eq!(
        curve.sample_many_into(&[f64::INFINITY, 0.5], &mut out),
        Err(Error::NonFinite)
    );

    // Grid::sample_many
    let ax = Axis::new(vec![0.0, 1.0], Boundary::Reject);
    let grid = Grid::new([ax.clone(), ax], vec![0.0, 1.0, 2.0, 3.0]).unwrap();

    assert_eq!(grid.sample_many_into(&[], &mut empty), Ok(()));
    assert_eq!(
        grid.sample_many_into(&[[0.5, 0.5]], &mut out),
        Err(Error::SampleCount {
            expected: 1,
            actual: 2,
        })
    );
    assert_eq!(
        grid.sample_many_into(&[[0.5, 0.5], [1.5, 0.5]], &mut out),
        Err(Error::Outside)
    );
    assert_eq!(
        grid.sample_many_into(&[[0.5, f64::NAN], [0.5, 0.5]], &mut out),
        Err(Error::NonFinite)
    );

    // BicubicGrid::sample_many
    let bx = Axis::new(vec![0.0, 1.0, 2.0], Boundary::Reject);
    let bicubic = BicubicGrid::new([bx.clone(), bx], vec![0.0; 9]).unwrap();

    assert_eq!(bicubic.sample_many_into(&[], &mut empty), Ok(()));
    assert_eq!(
        bicubic.sample_many_into(&[[0.5, 0.5], [1.0, 1.0], [1.5, 1.5]], &mut out),
        Err(Error::SampleCount {
            expected: 3,
            actual: 2,
        })
    );
    assert_eq!(
        bicubic.sample_many_into(&[[0.5, 0.5], [0.5, 2.5]], &mut out),
        Err(Error::Outside)
    );
    assert_eq!(
        bicubic.sample_many_into(&[[0.5, 0.5], [f64::NEG_INFINITY, 0.5]], &mut out),
        Err(Error::NonFinite)
    );
}

#[test]
fn curve_crossings_are_complete_accurate_ordered_and_deduplicated() {
    let knots = [-2.0, -1.2, -0.3, 0.5, 1.4, 2.3, 3.1, 4.0];
    let values = [-1.5, 1.2, -0.4, 0.0, 1.8, -0.9, 0.6, -1.1];

    let modes = [
        Interpolation::Linear,
        Interpolation::MonotoneCubic,
        Interpolation::CubicSpline(SplineBoundary::Natural),
        Interpolation::CubicSpline(SplineBoundary::NotAKnot),
        Interpolation::CubicSpline(SplineBoundary::Clamped(2.0, -3.0)),
    ];

    for kind in modes {
        let curve = Curve::from_slices(&knots, &values, Boundary::Reject, kind).unwrap();
        let (lo, hi) = curve.domain();

        for target in [-0.9, -0.4, 0.0, 0.35, 1.15] {
            let roots = curve.crossings(target);

            assert_eq!(curve.first_crossing(target), roots.first().copied());

            // Every reported root is inside domain, strictly increasing (no duplicates),
            // and has near-zero residual.
            for (idx, &r) in roots.iter().enumerate() {
                assert!(
                    r >= lo && r <= hi,
                    "{kind:?} target={target}: root {r} outside [{lo}, {hi}]"
                );

                if idx > 0 {
                    assert!(
                        r > roots[idx - 1],
                        "{kind:?} target={target}: duplicate or unsorted roots {roots:?}"
                    );
                }

                let val = curve.sample(r).unwrap();

                assert!(
                    (val - target).abs() <= 1e-11 * (1.0 + target.abs()),
                    "{kind:?} target={target}: residual at {r} is {}",
                    val - target
                );
            }

            // Dense scan: every sign change between adjacent sample points must have
            // a reported crossing inside that subinterval.
            let steps = 2000usize;
            let mut prev_x = lo;
            let mut prev_y = curve.sample(lo).unwrap() - target;

            for step in 1..=steps {
                let x = lo + (hi - lo) * (step as f64 / steps as f64);
                let y = curve.sample(x).unwrap() - target;

                if (prev_y < 0.0 && y > 0.0) || (prev_y > 0.0 && y < 0.0) {
                    let covered = roots.iter().any(|&r| r >= prev_x - 1e-12 && r <= x + 1e-12);

                    assert!(
                        covered,
                        "{kind:?} target={target}: missed sign change on [{prev_x}, {x}] (roots={roots:?})"
                    );
                }

                prev_x = x;
                prev_y = y;
            }
        }
    }
}

#[cfg(feature = "serde")]
#[test]
fn interpolation_types_serde_roundtrip_and_reject_corrupted_data() {
    use broomstick_interpolation::{Data, Grid};

    // 1. Axis round-trip
    for boundary in [
        Boundary::Reject,
        Boundary::Clamp,
        Boundary::Linear,
        Boundary::Periodic,
    ] {
        let axis = Axis::new(vec![0.0, 1.5, 4.0], boundary);
        let json = serde_json::to_string(&axis).unwrap();
        let decoded: Axis = serde_json::from_str(&json).unwrap();

        assert_eq!(decoded.knots, axis.knots);
        assert_eq!(decoded.boundary, axis.boundary);
    }

    // 2. Data<N> round-trip (N = 1, 2, 3) and wrong array length rejection
    let data3 = Data {
        axes: [
            Axis::new(vec![0.0, 1.0], Boundary::Reject),
            Axis::new(vec![-1.0, 2.0], Boundary::Clamp),
            Axis::new(vec![10.0, 20.0], Boundary::Linear),
        ],
        values: (0..8).map(f64::from).collect(),
    };
    let d3_json = serde_json::to_string(&data3).unwrap();
    let d3_dec: Data<3> = serde_json::from_str(&d3_json).unwrap();

    assert_eq!(d3_dec.values, data3.values);

    for i in 0..3 {
        assert_eq!(d3_dec.axes[i].knots, data3.axes[i].knots);
        assert_eq!(d3_dec.axes[i].boundary, data3.axes[i].boundary);
    }

    // Data<2> must reject a 3-axis payload and a 1-axis payload.
    assert!(serde_json::from_str::<Data<2>>(&d3_json).is_err());

    let d1_json = serde_json::to_string(&Data {
        axes: [Axis::new(vec![0.0, 1.0], Boundary::Reject)],
        values: vec![1.0, 2.0],
    })
    .unwrap();
    assert!(serde_json::from_str::<Data<2>>(&d1_json).is_err());

    // 3. Curve round-trips across all interpolation modes
    let knots = vec![0.0, 0.5, 1.5, 3.0, 4.0];
    let vals = vec![0.0, 0.8, 0.2, 1.4, 0.0];

    for (boundary, kind) in [
        (Boundary::Reject, Interpolation::Linear),
        (Boundary::Clamp, Interpolation::MonotoneCubic),
        (
            Boundary::Linear,
            Interpolation::CubicSpline(SplineBoundary::Natural),
        ),
        (
            Boundary::Reject,
            Interpolation::CubicSpline(SplineBoundary::NotAKnot),
        ),
        (
            Boundary::Reject,
            Interpolation::CubicSpline(SplineBoundary::Clamped(0.5, -0.5)),
        ),
        (
            Boundary::Periodic,
            Interpolation::CubicSpline(SplineBoundary::Natural),
        ),
    ] {
        let curve = Curve::new(Axis::new(knots.clone(), boundary), vals.clone(), kind).unwrap();
        let json = serde_json::to_string(&curve).unwrap();
        let decoded: Curve = serde_json::from_str(&json).unwrap();

        assert_eq!(decoded.domain(), curve.domain());
        assert_eq!(decoded.interpolation(), curve.interpolation());

        for step in 0..=20 {
            let x = 4.0 * (f64::from(step) / 20.0);
            let (dy, dslope) = decoded.sample_with_slope(x).unwrap();
            let (ey, eslope) = curve.sample_with_slope(x).unwrap();

            assert!((dy - ey).abs() <= 1e-14 * (1.0 + ey.abs()));
            assert!((dslope - eslope).abs() <= 1e-14 * (1.0 + eslope.abs()));
        }

        let d_cross = decoded.crossings(0.5);
        let e_cross = curve.crossings(0.5);

        assert_eq!(d_cross.len(), e_cross.len());

        for (&dr, &er) in d_cross.iter().zip(&e_cross) {
            assert!((dr - er).abs() <= 1e-14 * (1.0 + er.abs()));
        }
    }

    // Corrupted Curve JSON (tangent length mismatch, linear with tangents, non-increasing knots)
    let bad_curve_tangents = r#"{"data":{"axes":[{"knots":[0.0,1.0,2.0],"boundary":"Reject"}],"values":[0.0,1.0,2.0]},"kind":"MonotoneCubic","tangents":[1.0]}"#;
    let bad_curve_linear = r#"{"data":{"axes":[{"knots":[0.0,1.0],"boundary":"Reject"}],"values":[0.0,1.0]},"kind":"Linear","tangents":[1.0]}"#;
    let bad_curve_knots = r#"{"data":{"axes":[{"knots":[1.0,0.0],"boundary":"Reject"}],"values":[0.0,1.0]},"kind":"Linear","tangents":[]}"#;

    for raw in [bad_curve_tangents, bad_curve_linear, bad_curve_knots] {
        assert!(
            serde_json::from_str::<Curve>(raw).is_err(),
            "accepted {raw}"
        );
    }

    // 4. Grid<N> round-trip (2D & 3D) and corrupted Grid rejection
    let grid3 = Grid::from_data(data3).unwrap();
    let g3_json = serde_json::to_string(&grid3).unwrap();
    let g3_dec: Grid<3> = serde_json::from_str(&g3_json).unwrap();

    assert_eq!(g3_dec.domains(), grid3.domains());
    assert_eq!(
        g3_dec.sample_with_gradient([0.4, 0.5, 13.0]),
        grid3.sample_with_gradient([0.4, 0.5, 13.0])
    );

    let bad_grid = r#"{"data":{"axes":[{"knots":[0.0,1.0],"boundary":"Reject"},{"knots":[0.0,1.0],"boundary":"Reject"}],"values":[1.0,2.0]}}"#;
    assert!(serde_json::from_str::<Grid<2>>(bad_grid).is_err());

    // 5. BicubicGrid round-trip (PCHIP and spline) and corrupted rejection
    let xs = vec![-1.0, 0.0, 1.5, 3.0];
    let ys = vec![0.0, 1.0, 2.5, 4.0];
    let mut z = Vec::with_capacity(16);

    for &x in &xs {
        for &y in &ys {
            z.push(x * x * y - 0.5 * x + y * y);
        }
    }

    let bicubic = BicubicGrid::with_spline(
        [
            Axis::new(xs, Boundary::Reject),
            Axis::new(ys, Boundary::Clamp),
        ],
        z,
        SplineBoundary::NotAKnot,
    )
    .unwrap();
    let bc_json = serde_json::to_string(&bicubic).unwrap();
    let bc_dec: BicubicGrid = serde_json::from_str(&bc_json).unwrap();

    assert_eq!(bc_dec.domains(), bicubic.domains());

    for pt in [[-0.5, 0.25], [0.75, 1.8], [2.2, 3.5]] {
        let (dv, dg) = bc_dec.sample_with_gradient(pt).unwrap();
        let (ev, eg) = bicubic.sample_with_gradient(pt).unwrap();

        assert!((dv - ev).abs() <= 1e-14 * (1.0 + ev.abs()));
        assert!((dg[0] - eg[0]).abs() <= 1e-14 * (1.0 + eg[0].abs()));
        assert!((dg[1] - eg[1]).abs() <= 1e-14 * (1.0 + eg[1].abs()));
    }

    let bad_bicubic = r#"{"data":{"axes":[{"knots":[0.0,1.0],"boundary":"Reject"},{"knots":[0.0,1.0],"boundary":"Reject"}],"values":[0.0,1.0,2.0,3.0]},"fx":[0.0],"fy":[0.0,0.0,0.0,0.0],"fxy":[0.0,0.0,0.0,0.0]}"#;
    assert!(serde_json::from_str::<BicubicGrid>(bad_bicubic).is_err());

    // 6. LogCurve round-trips (Linear and Log ordinates) and corrupted rejection
    for scale in [LogScale::Linear, LogScale::Log] {
        let log_curve = LogCurve::new(
            Axis::new(vec![10.0, 100.0, 1000.0], Boundary::Reject),
            vec![2.0, 4.0, 8.0],
            scale,
            Interpolation::MonotoneCubic,
        )
        .unwrap();
        let lc_json = serde_json::to_string(&log_curve).unwrap();
        let lc_dec: LogCurve = serde_json::from_str(&lc_json).unwrap();

        assert_eq!(lc_dec.domain(), log_curve.domain());
        assert_eq!(lc_dec.y_scale(), log_curve.y_scale());
        for q in [35.0, 450.0] {
            let dv = lc_dec.sample(q).unwrap();
            let ev = log_curve.sample(q).unwrap();

            assert!((dv - ev).abs() <= 1e-13 * (1.0 + ev.abs()));
        }

        let d_cross = lc_dec.crossings(5.0);
        let e_cross = log_curve.crossings(5.0);

        assert_eq!(d_cross.len(), e_cross.len());

        for (&dr, &er) in d_cross.iter().zip(&e_cross) {
            assert!((dr - er).abs() <= 1e-12 * (1.0 + er.abs()));
        }
    }

    let bad_log_domain = r#"{"inner":{"data":{"axes":[{"knots":[0.0,1.0],"boundary":"Reject"}],"values":[1.0,2.0]},"kind":"Linear","tangents":[]},"y_scale":"Linear","x_domain":[-1.0,2.0]}"#;
    assert!(serde_json::from_str::<LogCurve>(bad_log_domain).is_err());
}

#[cfg(all(feature = "complex", feature = "serde"))]
#[test]
fn complex_curve_serde_roundtrip_and_reject_corrupted_data() {
    use broomstick_complex::Complex64;
    use broomstick_interpolation::{ComplexCurve, ComplexInterpolation};

    let freqs = vec![1.0, 10.0, 100.0, 1000.0];
    let samples = [
        Complex64::new(1.0, 0.2),
        Complex64::new(0.5, 0.8),
        Complex64::new(-0.4, 0.6),
        Complex64::new(-0.7, -0.3),
    ];

    for (x_scale, repr) in [
        (LogScale::Linear, ComplexInterpolation::Cartesian),
        (LogScale::Log, ComplexInterpolation::Cartesian),
        (LogScale::Linear, ComplexInterpolation::Polar),
        (LogScale::Log, ComplexInterpolation::Polar),
    ] {
        let curve = ComplexCurve::new(
            Axis::new(freqs.clone(), Boundary::Reject),
            &samples,
            x_scale,
            repr,
            Interpolation::MonotoneCubic,
        )
        .unwrap();
        let json = serde_json::to_string(&curve).unwrap();
        let decoded: ComplexCurve = serde_json::from_str(&json).unwrap();

        assert_eq!(decoded.domain(), curve.domain());
        assert_eq!(decoded.x_scale(), curve.x_scale());
        assert_eq!(decoded.representation(), curve.representation());
        assert_eq!(decoded.interpolation(), curve.interpolation());

        for q in [1.0, 3.5, 42.0, 316.0, 1000.0] {
            let dz = decoded.sample(q).unwrap();
            let ez = curve.sample(q).unwrap();

            assert!((dz.re - ez.re).abs() <= 1e-14 * (1.0 + ez.re.abs()));
            assert!((dz.im - ez.im).abs() <= 1e-14 * (1.0 + ez.im.abs()));
        }
    }

    // Corrupted ComplexCurve (mismatched knot lengths between first and second)
    let bad_complex = r#"{"first":{"data":{"axes":[{"knots":[1.0,2.0],"boundary":"Reject"}],"values":[0.0,1.0]},"kind":"Linear","tangents":[]},"second":{"data":{"axes":[{"knots":[1.0,2.0,3.0],"boundary":"Reject"}],"values":[0.0,1.0,2.0]},"kind":"Linear","tangents":[]},"x_scale":"Linear","repr":"Cartesian","x_domain":[1.0,2.0]}"#;
    assert!(serde_json::from_str::<ComplexCurve>(bad_complex).is_err());
}

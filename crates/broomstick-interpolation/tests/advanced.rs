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

    mag.sample_many(&qs, &mut batch).unwrap();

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

    cart.sample_many(&[1.0, 100.0], &mut out).unwrap();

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

    pchip_grid.sample_many(&pts, &mut out).unwrap();

    for (&p, &v) in pts.iter().zip(&out) {
        assert_eq!(v, pchip_grid.sample(p).unwrap());
    }
}

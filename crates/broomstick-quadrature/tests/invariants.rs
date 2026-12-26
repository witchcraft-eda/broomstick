//! Integration tests for adaptive Gauss-Kronrod and tanh-sinh quadrature invariants.

use broomstick_quadrature::{
    AdaptiveOptions, gauss_kronrod, gauss_kronrod_with, tanh_sinh, tanh_sinh_with,
    try_gauss_kronrod, try_tanh_sinh,
};

#[test]
fn adaptive_quadrature_satisfies_true_linearity_across_methods() {
    let opts = AdaptiveOptions::default()
        .with_abs_tol(1e-12)
        .with_rel_tol(1e-12);

    let f = |x: f64| (2.0 * x).exp() * x.cos();
    let g = |x: f64| 1.0 / (1.0 + 4.0 * x * x);

    for (a, b, alpha, beta) in [
        (-0.7, 1.3, 2.5, -1.75),
        (0.0, 2.0, -0.3, 4.2),
        (1.5, -0.5, 1.25, 0.75),
    ] {
        let gk_f = opts.gauss_kronrod(a, b, f).unwrap();
        let gk_g = opts.gauss_kronrod(a, b, g).unwrap();
        let gk_lin = opts
            .gauss_kronrod(a, b, |x| alpha * f(x) + beta * g(x))
            .unwrap();

        assert!(gk_f.converged && gk_g.converged && gk_lin.converged);

        let gk_expected = alpha * gk_f.value + beta * gk_g.value;
        let gk_tol = 1e-10 * (1.0 + gk_expected.abs());

        assert!(
            (gk_lin.value - gk_expected).abs() <= gk_tol,
            "GK linearity mismatch on [{a}, {b}]: {} vs {gk_expected}",
            gk_lin.value
        );

        let ts_f = opts.tanh_sinh(a, b, f).unwrap();
        let ts_g = opts.tanh_sinh(a, b, g).unwrap();
        let ts_lin = opts
            .tanh_sinh(a, b, |x| alpha * f(x) + beta * g(x))
            .unwrap();

        assert!(ts_f.converged && ts_g.converged && ts_lin.converged);

        let ts_expected = alpha * ts_f.value + beta * ts_g.value;
        let ts_tol = 1e-10 * (1.0 + ts_expected.abs());

        assert!(
            (ts_lin.value - ts_expected).abs() <= ts_tol,
            "TS linearity mismatch on [{a}, {b}]: {} vs {ts_expected}",
            ts_lin.value
        );
    }
}

#[test]
fn adaptive_quadrature_satisfies_interval_additivity_orientation_and_zero_width() {
    let opts = AdaptiveOptions::default()
        .with_abs_tol(1e-12)
        .with_rel_tol(1e-12);

    let f = |x: f64| (x * x).sin() + (-0.5 * x).exp();
    let a = -1.25;
    let c = 2.75;

    let gk_whole = opts.gauss_kronrod(a, c, f).unwrap();
    let ts_whole = opts.tanh_sinh(a, c, f).unwrap();

    assert!(gk_whole.converged && ts_whole.converged);

    for split in [-1.1, -0.37, 0.0, 0.83, 2.5] {
        let gk_left = opts.gauss_kronrod(a, split, f).unwrap();
        let gk_right = opts.gauss_kronrod(split, c, f).unwrap();

        assert!(gk_left.converged && gk_right.converged);
        assert!(
            ((gk_left.value + gk_right.value) - gk_whole.value).abs() <= 1e-11,
            "GK additivity failed at split={split}"
        );

        let ts_left = opts.tanh_sinh(a, split, f).unwrap();
        let ts_right = opts.tanh_sinh(split, c, f).unwrap();

        assert!(ts_left.converged && ts_right.converged);
        assert!(
            ((ts_left.value + ts_right.value) - ts_whole.value).abs() <= 1e-11,
            "TS additivity failed at split={split}"
        );
    }

    // Orientation reversal: ∫_b^a f = -∫_a^b f
    let gk_rev = opts.gauss_kronrod(c, a, f).unwrap();
    let ts_rev = opts.tanh_sinh(c, a, f).unwrap();

    assert!((gk_whole.value + gk_rev.value).abs() <= 1e-13);
    assert!((ts_whole.value + ts_rev.value).abs() <= 1e-13);

    // Zero-width intervals perform zero evaluations and return 0.
    for x in [-1e50, 0.0, 3.5] {
        let gk_z = gauss_kronrod(x, x, |_| panic!("zero-width must not evaluate")).unwrap();
        let ts_z = tanh_sinh(x, x, |_| panic!("zero-width must not evaluate")).unwrap();

        assert_eq!(gk_z.value, 0.0);
        assert_eq!(gk_z.error, 0.0);
        assert_eq!(gk_z.evaluations, 0);
        assert!(gk_z.converged);

        assert_eq!(ts_z.value, 0.0);
        assert_eq!(ts_z.error, 0.0);
        assert_eq!(ts_z.evaluations, 0);
        assert!(ts_z.converged);
    }
}

#[test]
fn adaptive_quadrature_handles_pathological_integrands_and_extreme_scales() {
    let tight = AdaptiveOptions::default()
        .with_abs_tol(1e-11)
        .with_rel_tol(1e-11)
        .with_max_subdivisions(400);

    // 1. Interior kink: ∫_0^1 |x - 0.37| dx = 0.37^2 / 2 + 0.63^2 / 2 = 0.2669
    let exact_kink = 0.5 * 0.37 * 0.37 + 0.5 * 0.63 * 0.63;
    let gk_kink = tight.gauss_kronrod(0.0, 1.0, |x| (x - 0.37).abs()).unwrap();

    assert!(gk_kink.converged, "kink report: {gk_kink:?}");
    assert!((gk_kink.value - exact_kink).abs() <= 1e-11);

    // 2. Step discontinuity: ∫_0^1 (if x < 0.3 { 1.0 } else { -2.0 }) dx = -1.1
    let step_opts = AdaptiveOptions::default()
        .with_abs_tol(1e-9)
        .with_rel_tol(1e-9)
        .with_max_subdivisions(400);
    let gk_step = step_opts
        .gauss_kronrod(0.0, 1.0, |x| if x < 0.3 { 1.0 } else { -2.0 })
        .unwrap();

    assert!(gk_step.converged, "step report: {gk_step:?}");
    assert!((gk_step.value - (-1.1)).abs() <= 1e-8);

    // 3. High-frequency oscillation: ∫_0^1 sin(40 * x) dx = (1 - cos(40)) / 40
    let exact_osc = (1.0 - 40.0_f64.cos()) / 40.0;
    let gk_osc = tight.gauss_kronrod(0.0, 1.0, |x| (40.0 * x).sin()).unwrap();
    let ts_osc = tight.tanh_sinh(0.0, 1.0, |x| (40.0 * x).sin()).unwrap();

    assert!(gk_osc.converged, "gk osc: {gk_osc:?}");
    assert!(ts_osc.converged, "ts osc: {ts_osc:?}");
    assert!((gk_osc.value - exact_osc).abs() <= 1e-10);
    assert!((ts_osc.value - exact_osc).abs() <= 1e-10);

    // 4. Endpoint singularities (tanh-sinh avoids evaluating singular endpoints).
    // ∫_0^1 x^(-0.75) dx = 4
    let ts_pow75 = tight.tanh_sinh(0.0, 1.0, |x| x.powf(-0.75)).unwrap();

    assert!(ts_pow75.converged, "x^(-0.75): {ts_pow75:?}");
    assert!(
        (ts_pow75.value - 4.0).abs() <= 1e-10,
        "x^(-0.75) got {}",
        ts_pow75.value
    );

    // ∫_0^1 (1 - x)^(-0.5) dx = 2 (limited near x = 1 by f64 spacing ~2^-53 => tail ~2e-8).
    let right_sing_opts = AdaptiveOptions::default()
        .with_abs_tol(1e-6)
        .with_rel_tol(1e-6);
    let ts_right_sing = right_sing_opts
        .tanh_sinh(0.0, 1.0, |x| (1.0 - x).powf(-0.5))
        .unwrap();

    assert!(ts_right_sing.converged, "(1-x)^(-0.5): {ts_right_sing:?}");
    assert!(
        (ts_right_sing.value - 2.0).abs() <= 1e-6,
        "(1-x)^(-0.5) got {}",
        ts_right_sing.value
    );

    // Shifted right-endpoint singularity at x = 0 recovers full precision: ∫_{-1}^0 (-x)^(-0.5) dx = 2.
    let ts_right_exact = tight.tanh_sinh(-1.0, 0.0, |x| (-x).powf(-0.5)).unwrap();

    assert!(ts_right_exact.converged, "(-x)^(-0.5): {ts_right_exact:?}");
    assert!((ts_right_exact.value - 2.0).abs() <= 1e-10);

    // ∫_0^1 ln(x) dx = -1
    let ts_ln = tight.tanh_sinh(0.0, 1.0, f64::ln).unwrap();

    assert!(ts_ln.converged, "ln(x): {ts_ln:?}");
    assert!((ts_ln.value + 1.0).abs() <= 1e-10);

    // 5. Extreme scales (~1e100): relative tolerance governs convergence without overflow.
    let scale = 1e100;
    let exact_big = scale * (8.0 / 3.0 + 2.0);
    let gk_big = gauss_kronrod(0.0, 2.0, |x| scale * (x * x + 1.0)).unwrap();
    let ts_big = tanh_sinh(0.0, 2.0, |x| scale * (x * x + 1.0)).unwrap();

    assert!(gk_big.converged, "gk big: {gk_big:?}");
    assert!(ts_big.converged, "ts big: {ts_big:?}");
    assert!((gk_big.value - exact_big).abs() <= 1e-12 * exact_big);
    assert!((ts_big.value - exact_big).abs() <= 1e-9 * exact_big);
}

#[test]
fn non_convergence_reports_converged_false_with_finite_error() {
    let tiny_budget = AdaptiveOptions::default()
        .with_abs_tol(1e-14)
        .with_rel_tol(1e-14)
        .with_max_subdivisions(1);

    let gk = gauss_kronrod_with(-1.0, 1.0, tiny_budget, |x| 1.0 / (1e-6 + x * x)).unwrap();

    assert!(!gk.converged);
    assert_eq!(gk.subdivisions, 1);
    assert!(gk.value.is_finite());
    assert!(gk.error.is_finite() && gk.error > 0.0);

    let ts = tanh_sinh_with(0.0, 1.0, tiny_budget, |x| (40.0 * x).sin()).unwrap();

    assert!(!ts.converged);
    assert_eq!(ts.subdivisions, 1);
    assert!(ts.value.is_finite());
    assert!(ts.error.is_finite() && ts.error > 0.0);
}

#[test]
fn error_estimates_are_honest_on_smooth_integrands_and_apis_agree() {
    type Case = (&'static str, f64, f64, f64, fn(f64) -> f64);

    let opts = AdaptiveOptions::default()
        .with_abs_tol(1e-12)
        .with_rel_tol(1e-12);

    let cases: [Case; 6] = [
        ("exp", 0.0, 2.0, 2.0_f64.exp() - 1.0, f64::exp),
        ("sin", 0.0, core::f64::consts::PI, 2.0, f64::sin),
        ("runge", -1.0, 1.0, 2.0 * (5.0_f64).atan() / 5.0, |x| {
            1.0 / (1.0 + 25.0 * x * x)
        }),
        ("lorentzian", -2.0, 2.0, 2.0 * (2.0_f64).atan(), |x| {
            1.0 / (1.0 + x * x)
        }),
        ("poly_deg6", -1.0, 2.0, 129.0 / 7.0 + 1.5, |x| x.powi(6) + x),
        ("cosh", -1.5, 1.5, 2.0 * 1.5_f64.sinh(), f64::cosh),
    ];

    for (name, a, b, exact, f) in cases {
        let gk = gauss_kronrod_with(a, b, opts, f).unwrap();
        let ts = tanh_sinh_with(a, b, opts, f).unwrap();

        assert!(gk.converged, "gk did not converge on {name}");
        assert!(ts.converged, "ts did not converge on {name}");

        let floor = 1e-12 * exact.abs().max(1.0);

        assert!(
            (gk.value - exact).abs() <= gk.error.max(floor),
            "gk error estimate dishonest on {name}: actual={}, est={}",
            (gk.value - exact).abs(),
            gk.error
        );
        assert!(
            (ts.value - exact).abs() <= ts.error.max(floor),
            "ts error estimate dishonest on {name}: actual={}, est={}",
            (ts.value - exact).abs(),
            ts.error
        );
    }

    // Verify top-level defaults, _with, try_, and AdaptiveOptions builder all agree identically.
    let f = |x: f64| x.exp() * x.cos();
    let d_gk = gauss_kronrod(0.0, 1.0, f).unwrap();
    let b_gk = AdaptiveOptions::default()
        .gauss_kronrod(0.0, 1.0, f)
        .unwrap();
    let w_gk = gauss_kronrod_with(0.0, 1.0, AdaptiveOptions::default(), f).unwrap();
    let t_gk = try_gauss_kronrod(0.0, 1.0, |x| Ok::<_, ()>(f(x))).unwrap();

    assert_eq!(d_gk, b_gk);
    assert_eq!(d_gk, w_gk);
    assert_eq!(d_gk, t_gk);

    let d_ts = tanh_sinh(0.0, 1.0, f).unwrap();
    let b_ts = AdaptiveOptions::default().tanh_sinh(0.0, 1.0, f).unwrap();
    let w_ts = tanh_sinh_with(0.0, 1.0, AdaptiveOptions::default(), f).unwrap();
    let t_ts = try_tanh_sinh(0.0, 1.0, |x| Ok::<_, ()>(f(x))).unwrap();

    assert_eq!(d_ts, b_ts);
    assert_eq!(d_ts, w_ts);
    assert_eq!(d_ts, t_ts);
}

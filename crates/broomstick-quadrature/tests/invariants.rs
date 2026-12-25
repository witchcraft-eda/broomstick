use broomstick_quadrature::{AdaptiveOptions, gauss_kronrod, tanh_sinh};

#[test]
fn adaptive_quadrature_methods_preserve_linearity_orientation_and_exact_integrals() {
    type Case = (&'static str, f64, f64, f64, fn(f64) -> f64);

    let opts = AdaptiveOptions::default()
        .with_abs_tol(1e-12)
        .with_rel_tol(1e-12);

    // Smooth analytic family: Gauss-Kronrod and Tanh-Sinh both match exact values and reverse sign.
    let cases: [Case; 4] = [
        ("exp", 0.0, 2.0, 2.0_f64.exp() - 1.0, f64::exp),
        ("oscillatory", 0.0, core::f64::consts::PI, 2.0, f64::sin),
        ("runge", -1.0, 1.0, 2.0 * (5.0_f64).atan() / 5.0, |x| {
            1.0 / (1.0 + 25.0 * x * x)
        }),
        ("gaussian_peak", -2.0, 2.0, 2.0 * (2.0_f64).atan(), |x| {
            1.0 / (1.0 + x * x)
        }),
    ];

    for (name, a, b, exact, f) in cases {
        let gk = gauss_kronrod(a, b, opts, f).unwrap();
        let gk_rev = gauss_kronrod(b, a, opts, f).unwrap();
        let ts = tanh_sinh(a, b, opts, f).unwrap();
        let ts_rev = tanh_sinh(b, a, opts, f).unwrap();

        assert!(gk.converged, "gk failed to converge on {name}");
        assert!(ts.converged, "ts failed to converge on {name}");
        assert!((gk.value - exact).abs() <= 1e-11, "gk {name}");
        assert!((ts.value - exact).abs() <= 1e-11, "ts {name}");
        assert!((gk.value + gk_rev.value).abs() <= 1e-13, "gk rev {name}");
        assert!((ts.value + ts_rev.value).abs() <= 1e-13, "ts rev {name}");
    }

    // Endpoint singularities where tanh-sinh excels without evaluating endpoints.
    let inv_sqrt = tanh_sinh(0.0, 1.0, opts, |x| 1.0 / x.sqrt()).unwrap();
    let log_sing = tanh_sinh(0.0, 1.0, opts, f64::ln).unwrap();

    assert!(inv_sqrt.converged);
    assert!((inv_sqrt.value - 2.0).abs() <= 1e-10);
    assert!(log_sing.converged);
    assert!((log_sing.value + 1.0).abs() <= 1e-10);
}

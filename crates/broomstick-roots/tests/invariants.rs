use broomstick_roots::{MinimizeOptions, bisect, brent, minimize_brent, toms748};

#[test]
fn toms748_brent_and_bisect_agree_across_smooth_and_steep_families() {
    type Case = (&'static str, f64, f64, fn(f64) -> f64);

    let cases: [Case; 5] = [
        ("cubic", -2.0, 3.0, |x| x.powi(3) - 2.0 * x - 5.0),
        ("exp_minus_linear", 0.5, 3.0, |x| x.exp() - 3.0 * x - 1.0),
        ("cos_minus_x", 0.0, 1.5, |x| x.cos() - x),
        ("steep_power", 0.0, 2.0, |x| x.powi(11) - 0.5),
        ("transcendental", 0.1, 2.5, |x| x * x.ln() - 0.25),
    ];

    for (name, a, b, f) in cases {
        let r_brent = brent(a, b, f).unwrap();
        let r_toms = toms748(a, b, f).unwrap();
        let r_bisect = bisect(a, b, f).unwrap();

        for (label, rep) in [
            ("brent", r_brent),
            ("toms748", r_toms),
            ("bisect", r_bisect),
        ] {
            assert!(
                rep.bracket.0 <= rep.root && rep.root <= rep.bracket.1,
                "{name}/{label}: root outside bracket"
            );
            assert!(
                (rep.root - r_bisect.root).abs() <= 4.0 * f64::EPSILON * rep.root.abs().max(1.0),
                "{name}/{label}: root {} disagrees with bisect {}",
                rep.root,
                r_bisect.root
            );
        }

        // TOMS 748 and Brent should both dramatically outperform pure bisection.
        assert!(r_toms.iterations < r_bisect.iterations, "{name}");
        assert!(r_brent.iterations < r_bisect.iterations, "{name}");
    }
}

#[test]
fn minimize_brent_satisfies_local_optimality_across_unimodal_families() {
    let opts = MinimizeOptions::<f64>::default();

    for center in [-3.7_f64, -0.125, 0.0, 1.414, 6.25] {
        let f = |x: f64| {
            let d = x - center;
            d * d + 0.25 * d * d * d * d + (0.5 * d).cosh()
        };
        let rep = minimize_brent(center - 5.0, center + 7.0, opts, f).unwrap();

        assert!(rep.bracket.0 <= rep.x && rep.x <= rep.bracket.1);
        assert!((rep.x - center).abs() <= 1e-6);

        for step in [-1e-3_f64, -1e-5, 1e-5, 1e-3] {
            assert!(rep.value <= f(rep.x + step) + 1e-13);
        }
    }
}

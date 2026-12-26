//! Integration tests for root bracketing and solver convergence invariants.

use broomstick_core::Float;
#[cfg(feature = "alloc")]
use broomstick_roots::scan_brackets;
use broomstick_roots::{
    Bracket, MinimizeOptions, Options, bisect, bracket_outward, brent, minimize_brent,
    minimize_brent_with, toms748,
};

fn check_smooth_and_steep_families<F: Float>() {
    type Case<F> = (&'static str, F, F, fn(F) -> F);

    let cases: [Case<F>; 5] = [
        ("cubic", F::from_f64(-2.0), F::from_f64(3.0), |x| {
            x.powi(3) - F::from_f64(2.0) * x - F::from_f64(5.0)
        }),
        (
            "exp_minus_linear",
            F::from_f64(0.5),
            F::from_f64(3.0),
            |x| x.exp() - F::from_f64(3.0) * x - F::ONE,
        ),
        ("cos_minus_x", F::ZERO, F::from_f64(1.5), |x| x.cos() - x),
        ("steep_power", F::ZERO, F::from_f64(2.0), |x| {
            x.powi(11) - F::from_f64(0.5)
        }),
        ("transcendental", F::from_f64(0.1), F::from_f64(2.5), |x| {
            x * x.ln() - F::from_f64(0.25)
        }),
    ];

    let eps_tol = F::from_f64(4.0) * F::EPSILON;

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
                (rep.root - r_bisect.root).abs() <= eps_tol * rep.root.abs().max(F::ONE),
                "{name}/{label}: root {} disagrees with bisect {}",
                rep.root.to_f64(),
                r_bisect.root.to_f64()
            );
        }

        // TOMS 748 and Brent should both outperform pure bisection.
        assert!(r_toms.iterations < r_bisect.iterations, "{name}");
        assert!(r_brent.iterations < r_bisect.iterations, "{name}");
    }
}

#[test]
fn toms748_brent_and_bisect_agree_across_smooth_and_steep_families_in_f32_and_f64() {
    check_smooth_and_steep_families::<f32>();
    check_smooth_and_steep_families::<f64>();
}

fn check_pathological_root_families<F: Float>(multiplicity_tol: F, wall_tol: F, tail_tol: F) {
    type MultCase<F> = (&'static str, F, F, F, fn(F) -> F);

    // 1. Odd multiplicity roots: (x - 1.25)^3 and (x - 0.7)^5.
    let c3 = F::from_f64(1.25);
    let c5 = F::from_f64(0.7);

    let mult_cases: [MultCase<F>; 2] = [
        ("mult3", F::ZERO, F::from_f64(3.0), c3, |x| {
            (x - F::from_f64(1.25)).powi(3)
        }),
        ("mult5", F::ZERO, F::from_f64(2.0), c5, |x| {
            (x - F::from_f64(0.7)).powi(5)
        }),
    ];

    for (name, a, b, target, f) in mult_cases {
        for (label, rep) in [
            ("brent", brent(a, b, f).unwrap()),
            ("toms748", toms748(a, b, f).unwrap()),
            ("bisect", bisect(a, b, f).unwrap()),
        ] {
            assert!(
                rep.bracket.0 <= rep.root && rep.root <= rep.bracket.1,
                "{name}/{label}: root outside bracket"
            );
            assert!(
                (rep.root - target).abs() <= multiplicity_tol,
                "{name}/{label}: got {}, expected {}",
                rep.root.to_f64(),
                target.to_f64()
            );
        }
    }

    // 2. Steep exponential wall: exp(30 * (x - 0.5)) - 1 on [0, 1].
    let wall = |x: F| (F::from_f64(30.0) * (x - F::from_f64(0.5))).exp() - F::ONE;

    for (label, rep) in [
        ("brent", brent(F::ZERO, F::ONE, wall).unwrap()),
        ("toms748", toms748(F::ZERO, F::ONE, wall).unwrap()),
        ("bisect", bisect(F::ZERO, F::ONE, wall).unwrap()),
    ] {
        assert!(rep.bracket.0 <= rep.root && rep.root <= rep.bracket.1);
        assert!(
            (rep.root - F::from_f64(0.5)).abs() <= wall_tol,
            "wall/{label}: got {}",
            rep.root.to_f64()
        );
    }

    // 3. Flat tails: atan(100 * (x - 0.3)) on [-5, 5].
    let tail = |x: F| (F::from_f64(100.0) * (x - F::from_f64(0.3))).atan();

    for (label, rep) in [
        (
            "brent",
            brent(F::from_f64(-5.0), F::from_f64(5.0), tail).unwrap(),
        ),
        (
            "toms748",
            toms748(F::from_f64(-5.0), F::from_f64(5.0), tail).unwrap(),
        ),
        (
            "bisect",
            bisect(F::from_f64(-5.0), F::from_f64(5.0), tail).unwrap(),
        ),
    ] {
        assert!(rep.bracket.0 <= rep.root && rep.root <= rep.bracket.1);
        assert!(
            (rep.root - F::from_f64(0.3)).abs() <= tail_tol,
            "tail/{label}: got {}",
            rep.root.to_f64()
        );
    }
}

#[test]
fn pathological_root_families_and_wide_scales_converge_in_f32_and_f64() {
    check_pathological_root_families::<f64>(1e-5, 4.0 * f64::EPSILON, 4.0 * f64::EPSILON);
    check_pathological_root_families::<f32>(1e-2, 4.0 * f32::EPSILON, 4.0 * f32::EPSILON);

    // Wide-scale roots in f64: 1e-40 and 1e40 (both linear and scaled quadratic).
    for scale in [1e-40_f64, 1e40_f64] {
        let target = scale * 2.0_f64.sqrt();
        let f = |x: f64| {
            let u = x / scale;
            u * u - 2.0
        };

        for (label, rep) in [
            ("brent", brent(scale, 2.0 * scale, f).unwrap()),
            ("toms748", toms748(scale, 2.0 * scale, f).unwrap()),
            ("bisect", bisect(scale, 2.0 * scale, f).unwrap()),
        ] {
            assert!(rep.bracket.0 <= rep.root && rep.root <= rep.bracket.1);
            assert!(
                (rep.root - target).abs() <= 4.0 * f64::EPSILON * target,
                "f64 scale={scale:e}/{label}: got {:e}, expected {:e}",
                rep.root,
                target
            );
        }
    }

    // Wide-scale roots in f32: 1e-20 and 1e20.
    for scale in [1e-20_f32, 1e20_f32] {
        let target = scale * 2.0_f32.sqrt();
        let f = |x: f32| {
            let u = x / scale;
            u * u - 2.0
        };

        for (label, rep) in [
            ("brent", brent(scale, 2.0 * scale, f).unwrap()),
            ("toms748", toms748(scale, 2.0 * scale, f).unwrap()),
        ] {
            assert!(rep.bracket.0 <= rep.root && rep.root <= rep.bracket.1);
            assert!(
                (rep.root - target).abs() <= 4.0 * f32::EPSILON * target,
                "f32 scale={scale:e}/{label}: got {:e}, expected {:e}",
                rep.root,
                target
            );
        }
    }
}

#[test]
fn bracket_outward_and_scan_brackets_produce_valid_convergent_brackets() {
    fn check_outward<F: Float>() {
        let targets = [F::from_f64(-17.25), F::ZERO, F::from_f64(23.5)];

        for target in targets {
            let f = |x: F| (x - target) * (F::ONE + (x - target).abs() * F::from_f64(0.1));
            let br = bracket_outward(F::from_f64(0.2), F::from_f64(0.125), 60, f).unwrap();
            let rep = br.toms748(f).unwrap();

            assert!(rep.bracket.0 <= rep.root && rep.root <= rep.bracket.1);
            assert!(
                (rep.root - target).abs()
                    <= F::from_f64(8.0) * F::EPSILON * target.abs().max(F::ONE)
            );
            assert!(
                f(rep.bracket.0) * f(rep.bracket.1) <= F::ZERO,
                "final bracket does not change sign"
            );
        }
    }

    check_outward::<f32>();
    check_outward::<f64>();

    #[cfg(feature = "alloc")]
    {
        // Multi-root oscillatory function: sin(3x) - 0.25*x on [-4, 4].
        let f64_fn = |x: f64| (3.0 * x).sin() - 0.25 * x;
        let grid64: Vec<f64> = (0..=80)
            .map(|i| -4.0 + 8.0 * (f64::from(i) / 80.0))
            .collect();
        let brackets64 = scan_brackets(&grid64, f64_fn).unwrap();

        assert!(
            brackets64.len() >= 5,
            "found only {} brackets",
            brackets64.len()
        );

        let mut prev_root = f64::NEG_INFINITY;

        for br in brackets64 {
            let rep = br.toms748(f64_fn).unwrap();

            assert!(rep.bracket.0 <= rep.root && rep.root <= rep.bracket.1);
            assert!(rep.residual.abs() <= 1e-13, "residual={}", rep.residual);
            assert!(
                f64_fn(rep.bracket.0) * f64_fn(rep.bracket.1) <= 0.0,
                "bracket endpoints did not change sign"
            );
            assert!(rep.root > prev_root, "roots not strictly increasing");
            prev_root = rep.root;
        }

        // Same scan invariant in f32.
        let f32_fn = |x: f32| (x + 1.5) * (x - 0.25) * (x - 2.0);
        let grid32: Vec<f32> = (0..=40).map(|i| -3.0 + 6.0 * (i as f32 / 40.0)).collect();
        let brackets32 = scan_brackets(&grid32, f32_fn).unwrap();

        assert_eq!(brackets32.len(), 3);

        let expected = [-1.5_f32, 0.25, 2.0];

        for (br, exp) in brackets32.into_iter().zip(expected) {
            let rep = br.toms748(f32_fn).unwrap();

            assert!(f32_fn(rep.bracket.0) * f32_fn(rep.bracket.1) <= 0.0);
            assert!((rep.root - exp).abs() <= 4.0 * f32::EPSILON * exp.abs().max(1.0));
        }
    }
}

#[test]
fn minimize_brent_handles_smooth_nonsmooth_boundary_asymmetric_plateau_and_f32() {
    // 1. Smooth unimodal family with local optimality check.
    for center in [-3.7_f64, -0.125, 0.0, 1.414, 6.25] {
        let f = |x: f64| {
            let d = x - center;
            d * d + 0.25 * d * d * d * d + (0.5 * d).cosh()
        };
        let rep = minimize_brent(center - 5.0, center + 7.0, f).unwrap();

        assert!(rep.bracket.0 <= rep.x && rep.x <= rep.bracket.1);
        assert!((rep.x - center).abs() <= 1e-6);

        for step in [-1e-3_f64, -1e-5, 1e-5, 1e-3] {
            assert!(rep.value <= f(rep.x + step) + 1e-13);
        }
    }

    // 2. Non-smooth V-shaped objective |x - c| in f64 and f32.
    let rep_abs64 = minimize_brent(-2.0_f64, 3.0, |x| (x - 0.37).abs()).unwrap();

    assert!(rep_abs64.bracket.0 <= rep_abs64.x && rep_abs64.x <= rep_abs64.bracket.1);
    assert!((rep_abs64.x - 0.37).abs() <= 1e-7);
    assert!(rep_abs64.value <= 1e-7);

    let rep_abs32 = minimize_brent(-2.0_f32, 3.0, |x| (x - 0.37_f32).abs()).unwrap();

    assert!(rep_abs32.bracket.0 <= rep_abs32.x && rep_abs32.x <= rep_abs32.bracket.1);
    assert!((rep_abs32.x - 0.37).abs() <= 1e-3);

    // 3. Boundary-attained minima on monotone objectives (both ends, f64 & f32).
    let mono_inc64 = minimize_brent(-1.0_f64, 4.0, f64::exp).unwrap();

    assert!((mono_inc64.x - (-1.0)).abs() <= 1e-7);
    assert_eq!(mono_inc64.bracket.0, -1.0);

    let mono_dec64 = minimize_brent(-1.0_f64, 4.0, |x| -x.exp()).unwrap();

    assert!((mono_dec64.x - 4.0).abs() <= 1e-6);
    assert_eq!(mono_dec64.bracket.1, 4.0);

    let mono_inc32 = minimize_brent(0.0_f32, 2.0, |x| x.powi(3) + x).unwrap();

    assert!(mono_inc32.x <= 1e-3);
    assert_eq!(mono_inc32.bracket.0, 0.0);

    // 4. Steep asymmetric valley: exp(3*(x - 0.4)) + 3*exp(-(x - 0.4)) -> min at x = 0.4.
    let asym = |x: f64| {
        let d = x - 0.4;
        (3.0 * d).exp() + 3.0 * (-d).exp()
    };
    let rep_asym = minimize_brent(-3.0_f64, 2.5, asym).unwrap();

    assert!((rep_asym.x - 0.4).abs() <= 1e-7);
    assert!((rep_asym.value - 4.0).abs() <= 1e-13);

    // 5. Flat plateau: max(|x| - 1, 0) achieves minimum 0 on [-1, 1].
    let plateau = |x: f64| (x.abs() - 1.0).max(0.0);
    let rep_plat = minimize_brent(-4.0_f64, 5.0, plateau).unwrap();

    assert!(rep_plat.x >= -1.0 - 1e-7 && rep_plat.x <= 1.0 + 1e-7);
    assert!(rep_plat.value <= 1e-7);

    // 6. Verify PartialEq and tolerance aliases on Options, Bracket, Report, MinimizeOptions, MinimizeReport.
    let opt_a = Options::<f64>::default()
        .with_x_tolerance(1e-9)
        .with_x_rtol(1e-8);
    let opt_b = Options::<f64>::default()
        .with_abs_tol(1e-9)
        .with_rel_tol(1e-8);

    assert_eq!(opt_a, opt_b);
    assert_eq!(
        Bracket::new(1.0_f64, 2.0).with_options(opt_a),
        Bracket::new(1.0_f64, 2.0).with_options(opt_b)
    );
    assert_eq!(
        brent(1.0_f64, 2.0, |x| x * x - 2.0).unwrap(),
        Bracket::new(1.0_f64, 2.0).brent(|x| x * x - 2.0).unwrap()
    );

    let mopt_a = MinimizeOptions::<f64>::default()
        .with_x_atol(1e-9)
        .with_x_rtol(1e-8);
    let mopt_b = MinimizeOptions::<f64>::default()
        .with_abs_tol(1e-9)
        .with_rel_tol(1e-8);

    assert_eq!(mopt_a, mopt_b);
    assert_eq!(
        minimize_brent_with(-2.0_f64, 2.0, mopt_a, |x| x * x).unwrap(),
        mopt_b.minimize_brent(-2.0_f64, 2.0, |x| x * x).unwrap()
    );
}

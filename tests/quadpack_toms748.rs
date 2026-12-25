//! QUADPACK, Bailey–Borwein–Jeyabalan (BBJ), and Alefeld–Potra–Shi (TOMS 748)
//! external reference benchmark suites for `broomstick-quadrature` and
//! `broomstick-roots`.

use core::f64::consts::{E, FRAC_PI_2, FRAC_PI_4, PI};

use broomstick::complex::Complex64;
use broomstick::differentiation::{Dual, HyperDual};
use broomstick::interval::Interval;
use broomstick::quadrature::{
    AdaptiveOptions, clenshaw_curtis, gauss_kronrod_with, gauss_legendre_7, gauss_legendre_15,
    gauss_legendre_31, tanh_sinh_with,
};
use broomstick::roots::{
    Bracket, IntervalNewtonOptions, Options, RootStatus, interval_newton, interval_newton_all,
    poly_roots,
};

// ---------------------------------------------------------------------------
// QUADPACK & Bailey–Borwein–Jeyabalan (BBJ) Quadrature Reference Suite
// ---------------------------------------------------------------------------

#[test]
fn quadpack_and_bbj_singular_spike_and_oscillatory_integrals() {
    let gk_opts = AdaptiveOptions {
        abs_tol: 1e-11,
        rel_tol: 1e-11,
        max_subdivisions: 512,
    };

    let ts_opts = AdaptiveOptions {
        abs_tol: 1e-11,
        rel_tol: 1e-11,
        max_subdivisions: 12,
    };

    // 1. Algebraic endpoint singularities via tanh-sinh (BBJ benchmark core).
    // Singularity at x = 0 enjoys full 1074-bit f64 subnormal resolution.
    let r1 = tanh_sinh_with(0.0, 1.0, ts_opts, |x: f64| x.powf(-0.5)).unwrap();
    assert!((r1.value - 2.0).abs() < 1e-11, "x^(-1/2): {r1:?}");

    // Right-endpoint singularity at x = 0 enjoys full subnormal resolution too.
    let r2_zero = tanh_sinh_with(-1.0, 0.0, ts_opts, |x: f64| (-x).powf(-0.5)).unwrap();
    assert!(
        (r2_zero.value - 2.0).abs() < 1e-11,
        "(-x)^(-1/2) on [-1,0]: {r2_zero:?}"
    );

    // At nonzero endpoint b = 1, single-argument f(x: f64) cannot probe closer
    // than 0.5 ULP(1) = 2^-54, leaving an exact IEEE-754 floor of 2*sqrt(2^-54) ≈ 1.49e-8.
    let ts_nonzero = AdaptiveOptions {
        abs_tol: 1e-7,
        rel_tol: 1e-7,
        max_subdivisions: 10,
    };
    let r2 = tanh_sinh_with(0.0, 1.0, ts_nonzero, |x: f64| (1.0 - x).powf(-0.5)).unwrap();
    assert!((r2.value - 2.0).abs() < 3e-8, "(1-x)^(-1/2): {r2:?}");

    let r3 = tanh_sinh_with(0.0, 1.0, ts_opts, |x: f64| x.powf(-0.9)).unwrap();
    assert!((r3.value - 10.0).abs() < 1e-9, "x^(-0.9): {r3:?}");

    let r4 = tanh_sinh_with(0.0, 1.0, ts_nonzero, |x: f64| {
        (x * (1.0 - x)).sqrt().recip()
    })
    .unwrap();
    assert!((r4.value - PI).abs() < 3e-8, "1/sqrt(x(1-x)): {r4:?}");

    // Symmetric substitution x = 0.5 + u shifted to endpoints at 0 gives full precision for 1/sqrt(x(1-x)):
    let r4_shifted =
        tanh_sinh_with(0.0, 0.5, ts_opts, |u: f64| 2.0 / (u * (1.0 - u)).sqrt()).unwrap();
    assert!(
        (r4_shifted.value - PI).abs() < 1e-11,
        "shifted 1/sqrt(x(1-x)): {r4_shifted:?}"
    );

    // 2. Logarithmic singularities (QUADPACK QAGS / BBJ).
    let r5 = tanh_sinh_with(0.0, 1.0, ts_opts, |x: f64| x.ln()).unwrap();
    assert!((r5.value - (-1.0)).abs() < 1e-11, "ln(x): {r5:?}");

    let r6 = tanh_sinh_with(0.0, 1.0, ts_opts, |x: f64| x.ln() / x.sqrt()).unwrap();
    assert!((r6.value - (-4.0)).abs() < 1e-10, "ln(x)/sqrt(x): {r6:?}");

    let r7 = tanh_sinh_with(0.0, 1.0, ts_opts, |x: f64| x.ln().powi(2)).unwrap();
    assert!((r7.value - 2.0).abs() < 1e-10, "ln(x)^2: {r7:?}");

    // 3. Interior singularities and kinks via QUADPACK QAGP breakpoint splitting.
    let r8 = gk_opts
        .with_breakpoints(&[FRAC_PI_4])
        .gauss_kronrod(0.0, 2.0, |x: f64| (x - FRAC_PI_4).abs())
        .unwrap();
    let exact8 = 0.5 * FRAC_PI_4 * FRAC_PI_4 + 0.5 * (2.0 - FRAC_PI_4).powi(2);
    assert!((r8.value - exact8).abs() < 1e-12, "|x - pi/4|: {r8:?}");

    let r9 = gk_opts
        .with_breakpoints(&[1.0 / 3.0, 2.0 / 3.0])
        .gauss_kronrod(0.0, 1.0, |x: f64| {
            if x < 1.0 / 3.0 {
                1.0
            } else if x < 2.0 / 3.0 {
                3.0 * x
            } else {
                -2.0
            }
        })
        .unwrap();
    let exact9 = 1.0 / 3.0 + 1.5 * ((2.0 / 3.0_f64).powi(2) - (1.0 / 3.0_f64).powi(2)) - 2.0 / 3.0;
    assert!((r9.value - exact9).abs() < 1e-12, "piecewise jump: {r9:?}");

    // Interior algebraic singularity |x - 0.3|^(-1/2) split and shifted to u = 0.
    let left_sing = tanh_sinh_with(0.0, 0.3, ts_opts, |u: f64| u.powf(-0.5)).unwrap();
    let right_sing = tanh_sinh_with(0.0, 0.7, ts_opts, |u: f64| u.powf(-0.5)).unwrap();
    let exact_sing = 2.0 * (0.3_f64.sqrt() + 0.7_f64.sqrt());
    assert!(
        ((left_sing.value + right_sing.value) - exact_sing).abs() < 1e-11,
        "|x - 0.3|^(-1/2): got {}",
        left_sing.value + right_sing.value
    );

    // 4. Sharp Lorentzian peaks (QUADPACK peak tests).
    let r10 = gauss_kronrod_with(-1.0, 1.0, gk_opts, |x: f64| 1.0 / (1e-6 + x * x)).unwrap();
    let exact10 = 2000.0 * 1000.0_f64.atan();
    assert!(
        (r10.value - exact10).abs() / exact10 < 1e-10,
        "spike 1e-6: {r10:?}"
    );

    // 5. Oscillatory integrals.
    let r11 = gauss_kronrod_with(0.0, 1.0, gk_opts, |x: f64| (50.0 * x).cos()).unwrap();
    let exact11 = 50.0_f64.sin() / 50.0;
    assert!((r11.value - exact11).abs() < 1e-12, "cos(50x): {r11:?}");

    let r12 = gauss_kronrod_with(0.0, 2.0 * PI, gk_opts, |x: f64| x * (30.0 * x).sin()).unwrap();
    let exact12 = -2.0 * PI / 30.0;
    assert!((r12.value - exact12).abs() < 1e-11, "x sin(30x): {r12:?}");

    let r13 = gauss_kronrod_with(0.0, 1.0, gk_opts, |x: f64| x.exp() * (40.0 * x).cos()).unwrap();
    let exact13 = (E * (40.0_f64.cos() + 40.0 * 40.0_f64.sin()) - 1.0) / 1601.0;
    assert!(
        (r13.value - exact13).abs() < 1e-11,
        "exp(x) cos(40x): {r13:?}"
    );
}

#[test]
fn quadpack_improper_and_fixed_order_rules() {
    let opts = AdaptiveOptions {
        abs_tol: 1e-10,
        rel_tol: 1e-10,
        max_subdivisions: 12,
    };

    // Semi-infinite [0, +inf).
    let g1 = opts
        .semi_infinite_upper(0.0, |x: f64| (-x * x).exp())
        .unwrap();
    assert!(
        (g1.value - PI.sqrt() * 0.5).abs() < 1e-10,
        "Gaussian tail: {g1:?}"
    );

    let g2 = opts
        .semi_infinite_upper(0.0, |x: f64| 1.0 / (1.0 + x * x * x))
        .unwrap();
    let exact2 = 2.0 * PI / (3.0 * 3.0_f64.sqrt());
    assert!((g2.value - exact2).abs() < 1e-10, "1/(1+x^3): {g2:?}");

    let g3 = opts
        .semi_infinite_upper(0.0, |x: f64| (-x).exp() / x.sqrt())
        .unwrap();
    assert!(
        (g3.value - PI.sqrt()).abs() < 1e-9,
        "exp(-x)/sqrt(x): {g3:?}"
    );

    let g4 = opts
        .semi_infinite_upper(0.0, |x: f64| 1.0 / ((1.0 + x) * x.sqrt()))
        .unwrap();
    assert!((g4.value - PI).abs() < 1e-9, "1/((1+x)sqrt(x)): {g4:?}");

    // Semi-infinite (-inf, 0].
    let g5 = opts
        .semi_infinite_lower(0.0, |x: f64| (2.0 * x).exp())
        .unwrap();
    assert!(
        (g5.value - 0.5).abs() < 1e-11,
        "exp(2x) on (-inf,0]: {g5:?}"
    );

    // Doubly infinite (-inf, +inf).
    let g6 = opts.infinite(|x: f64| x.cosh().recip()).unwrap();
    assert!((g6.value - PI).abs() < 1e-10, "sech(x): {g6:?}");

    let g7 = opts.infinite(|x: f64| 1.0 / (1.0 + x.powi(4))).unwrap();
    let exact7 = PI / 2.0_f64.sqrt();
    assert!((g7.value - exact7).abs() < 1e-10, "1/(1+x^4): {g7:?}");

    // Zero-alloc fixed rules: exactness on polynomials up to degree 2n-1.
    let p13 = gauss_legendre_7(-1.0, 1.0, |x: f64| {
        x.powi(12) + 3.0 * x.powi(6) - 2.0 * x + 1.0
    })
    .unwrap();
    let exact_p13 = 2.0 / 13.0 + 6.0 / 7.0 + 2.0;
    assert!((p13 - exact_p13).abs() < 1e-13, "GL7 degree 12: {p13}");

    let p29 = gauss_legendre_15(-1.0, 1.0, |x: f64| x.powi(28)).unwrap();
    assert!((p29 - 2.0 / 29.0).abs() < 1e-13, "GL15 degree 28: {p29}");

    let p61 = gauss_legendre_31(-1.0, 1.0, |x: f64| x.powi(60)).unwrap();
    assert!((p61 - 2.0 / 61.0).abs() < 1e-13, "GL31 degree 60: {p61}");

    let cc = clenshaw_curtis(0.0, 1.0, 32, |x: f64| (x * 2.0).exp() * x.cos()).unwrap();
    let exact_cc = (2.0_f64.exp() * (2.0 * 1.0_f64.cos() + 1.0_f64.sin()) - 2.0) / 5.0;
    assert!((cc - exact_cc).abs() < 1e-13, "Clenshaw-Curtis 32: {cc}");
}

// ---------------------------------------------------------------------------
// Alefeld–Potra–Shi (ACM TOMS Algorithm 748, 1995) 15-Problem Suite
// ---------------------------------------------------------------------------

struct Toms748Case {
    id: &'static str,
    a: f64,
    b: f64,
    f: fn(f64) -> f64,
}

fn toms748_problems() -> Vec<Toms748Case> {
    vec![
        // Problem 1: sin(x) - x/2 on [pi/2, pi].
        Toms748Case {
            id: "P01 sin(x) - x/2",
            a: FRAC_PI_2,
            b: PI,
            f: |x| x.sin() - 0.5 * x,
        },
        // Problem 2: -2 * sum_{i=1}^{20} (2i - 5)^2 / (x - i^2)^3 on [1.0001, 3.9999].
        Toms748Case {
            id: "P02 rational poles sum",
            a: 1.0001,
            b: 3.9999,
            f: |x| {
                let mut s = 0.0;

                for i in 1..=20 {
                    let num = f64::from(2 * i - 5).powi(2);
                    let den = (x - f64::from(i * i)).powi(3);
                    s += num / den;
                }

                -2.0 * s
            },
        },
        // Problem 3: a*x*exp(b*x) with a=-40, b=-1 on [-9, 31] -> root at 0.
        Toms748Case {
            id: "P03 -40 x exp(-x)",
            a: -9.0,
            b: 31.0,
            f: |x| -40.0 * x * (-x).exp(),
        },
        // Problem 4: x^n - a with a = 0.2, n = 4 on [0, 5].
        Toms748Case {
            id: "P04 x^4 - 0.2",
            a: 0.0,
            b: 5.0,
            f: |x| x.powi(4) - 0.2,
        },
        // Problem 5: sin(x) - 0.5 on [0, 1.5].
        Toms748Case {
            id: "P05 sin(x) - 0.5",
            a: 0.0,
            b: 1.5,
            f: |x| x.sin() - 0.5,
        },
        // Problem 6: 2*x*exp(-n) + 1 - 2*exp(-n*x) with n = 5 on [0, 1].
        Toms748Case {
            id: "P06 2x e^-5 + 1 - 2 e^-5x",
            a: 0.0,
            b: 1.0,
            f: |x| 2.0 * x * (-5.0_f64).exp() + 1.0 - 2.0 * (-5.0 * x).exp(),
        },
        // Problem 7: (1 + (1 - n)^2)*x - (1 - n*x)^2 with n = 5 on [0, 1].
        Toms748Case {
            id: "P07 quadratic n=5",
            a: 0.0,
            b: 1.0,
            f: |x| 17.0 * x - (1.0 - 5.0 * x).powi(2),
        },
        // Problem 8: x^2 - (1 - x)^n with n = 5 on [0, 1].
        Toms748Case {
            id: "P08 x^2 - (1-x)^5",
            a: 0.0,
            b: 1.0,
            f: |x| x * x - (1.0 - x).powi(5),
        },
        // Problem 9: (1 + (1 - n)^4)*x - (1 - n*x)^4 with n = 4 on [0, 1].
        Toms748Case {
            id: "P09 quartic n=4",
            a: 0.0,
            b: 1.0,
            f: |x| 82.0 * x - (1.0 - 4.0 * x).powi(4),
        },
        // Problem 10: exp(-n*x)*(x - 1) + x^n with n = 5 on [0, 1].
        Toms748Case {
            id: "P10 exp(-5x)(x-1) + x^5",
            a: 0.0,
            b: 1.0,
            f: |x| (-5.0 * x).exp() * (x - 1.0) + x.powi(5),
        },
        // Problem 11: (n*x - 1) / ((n - 1)*x) with n = 5 on [0.01, 1].
        Toms748Case {
            id: "P11 (5x-1)/(4x)",
            a: 0.01,
            b: 1.0,
            f: |x| (5.0 * x - 1.0) / (4.0 * x),
        },
        // Problem 12: x^(1/n) - n^(1/n) with n = 5 on [1, 100].
        Toms748Case {
            id: "P12 x^(1/5) - 5^(1/5)",
            a: 1.0,
            b: 100.0,
            f: |x| x.powf(0.2) - 5.0_f64.powf(0.2),
        },
        // Problem 13: x*exp(-x^-2) (0 at 0) on [-1, 4].
        Toms748Case {
            id: "P13 flat zero x exp(-1/x^2)",
            a: -1.0,
            b: 4.0,
            f: |x| {
                if x == 0.0 {
                    0.0
                } else {
                    x * (-1.0 / (x * x)).exp()
                }
            },
        },
        // Problem 14: piecewise stiff transition with n = 5 on [-10000, 1.0].
        Toms748Case {
            id: "P14 stiff transition n=5",
            a: -1e4,
            b: 1.0,
            f: |x| {
                let n = 5.0_f64;
                let threshold = 1e-3 / (1.0 + n);

                if x >= threshold {
                    (n / 20.0) * (x / 1.5 + (x - 1.0).sin())
                } else {
                    -1.859_f64 / 20.0 * (1.0 - (x - threshold) / (threshold - (-1e4)))
                }
            },
        },
        // Problem 15: nearly-multiple cubic root (x - 1)^3 * exp(-x) + 1e-6 on [0, 2].
        Toms748Case {
            id: "P15 (x - 1)^3 * exp(-x) + 1e-6",
            a: 0.0,
            b: 2.0,
            f: |x| (x - 1.0).powi(3) * (-x).exp() + 1e-6,
        },
    ]
}

#[test]
fn alefeld_potra_shi_toms748_all_15_problems() {
    let opts = Options {
        x_tolerance: 1e-13,
        x_rtol: 1e-13,
        residual_tolerance: 0.0,
        max_iterations: 200,
    };

    for case in toms748_problems() {
        let rb = Bracket::new(case.a, case.b)
            .with_options(opts)
            .brent(case.f)
            .unwrap_or_else(|e| panic!("brent failed on {}: {e}", case.id));

        let rt = Bracket::new(case.a, case.b)
            .with_options(opts)
            .toms748(case.f)
            .unwrap_or_else(|e| panic!("toms748 failed on {}: {e}", case.id));

        let wb = rb.bracket.1 - rb.bracket.0;
        let wt = rt.bracket.1 - rt.bracket.0;

        assert!(
            wb <= 1e-12 * rb.root.abs().max(1.0) || rb.residual.abs() <= 1e-14,
            "brent loose bracket on {}: {rb:?}",
            case.id
        );
        assert!(
            wt <= 1e-12 * rt.root.abs().max(1.0) || rt.residual.abs() <= 1e-14,
            "toms748 loose bracket on {}: {rt:?}",
            case.id
        );

        let agree_tol = 1e-11 * rb.root.abs().max(1.0);
        let both_exact_zeros = rb.residual == 0.0 && rt.residual == 0.0;
        assert!(
            (rb.root - rt.root).abs() <= agree_tol || both_exact_zeros,
            "brent ({}) vs toms748 ({}) disagreed on {}",
            rb.root,
            rt.root,
            case.id
        );
    }

    // Verify safeguarded Newton (Dual), Halley (HyperDual), and certified
    // Interval Newton agree on smooth TOMS 748 Problem 1.
    let f_dual = |x: Dual<f64>| x.sin() - 0.5 * x;
    let f_hdual = |x: HyperDual<f64>| x.sin() - 0.5 * x;

    let initial = 2.0_f64;

    let rn = Bracket::new(FRAC_PI_2, PI)
        .with_options(opts)
        .newton(initial, |x| {
            let d = f_dual(Dual::variable(x));
            (d.value(), d.tangent())
        })
        .unwrap();

    let rh = Bracket::new(FRAC_PI_2, PI)
        .with_options(opts)
        .halley(initial, |x| {
            let h = f_hdual(HyperDual::variable(x));
            (h.value, h.eps1, h.eps12)
        })
        .unwrap();

    let ri = interval_newton(
        Interval::from_bounds(FRAC_PI_2, PI).unwrap(),
        IntervalNewtonOptions::default(),
        |x: Interval<f64>| x.sin() - Interval::point(0.5).unwrap() * x,
        |x: Interval<f64>| x.cos() - Interval::point(0.5).unwrap(),
    )
    .unwrap()
    .expect("P01 must contain a root");

    let RootStatus::Unique(certified_box) = ri else {
        panic!("expected unique certified root for P01, got {ri:?}");
    };

    assert!(certified_box.contains(rn.root));
    assert!(certified_box.contains(rh.root));
    assert!(rh.iterations <= rn.iterations);
}

#[test]
fn wilkinson_polynomial_w20_and_clustered_multiple_roots() {
    // 1. Wilkinson's W_20(x) = prod_{k=1}^{20} (x - k) in factored form:
    // isolate and refine every single integer root k = 1..=20 using TOMS 748 and Halley.
    let w20_factored = |x: f64| -> f64 {
        let mut p = 1.0;

        for k in 1..=20 {
            p *= x - f64::from(k);
        }

        p
    };

    let w20_hdual = |x: HyperDual<f64>| -> HyperDual<f64> {
        let mut p = HyperDual::constant(1.0);

        for k in 1..=20 {
            p *= x - HyperDual::constant(f64::from(k));
        }

        p
    };

    let opts = Options {
        x_tolerance: 1e-13,
        x_rtol: 1e-13,
        residual_tolerance: 0.0,
        max_iterations: 128,
    };

    for k in 1..=20 {
        let lo = f64::from(k) - 0.4;
        let hi = f64::from(k) + 0.4;
        let initial = f64::from(k) + 0.15;

        let rt = Bracket::new(lo, hi)
            .with_options(opts)
            .toms748(w20_factored)
            .unwrap();
        let rh = Bracket::new(lo, hi)
            .with_options(opts)
            .halley(initial, |x| {
                let h = w20_hdual(HyperDual::variable(x));
                (h.value, h.eps1, h.eps12)
            })
            .unwrap();

        assert!(
            (rt.root - f64::from(k)).abs() < 1e-12,
            "W20 TOMS748 root {k}: {}",
            rt.root
        );
        assert!(
            (rh.root - f64::from(k)).abs() < 1e-12,
            "W20 Halley root {k}: {}",
            rh.root
        );
    }

    // 2. Expanded monomial Wilkinson W_12 and W_20 via Aberth–Ehrlich `poly_roots`.
    let build_wilkinson_ascending = |n: usize| -> Vec<f64> {
        let mut coeffs = vec![1.0_f64];

        for k in 1..=n {
            let mut next = vec![0.0_f64; coeffs.len() + 1];

            for (i, &c) in coeffs.iter().enumerate() {
                next[i] -= c * (k as f64);
                next[i + 1] += c;
            }

            coeffs = next;
        }

        coeffs
    };

    let w12_coeffs = build_wilkinson_ascending(12);
    let w12_roots = poly_roots(&w12_coeffs).unwrap();
    let mut real_roots: Vec<f64> = w12_roots.iter().map(|z| z.re).collect();
    real_roots.sort_by(f64::total_cmp);

    for (idx, &r) in real_roots.iter().enumerate() {
        let expected = (idx + 1) as f64;
        assert!(
            (r - expected).abs() < 1e-10,
            "W12 poly_roots[{idx}]: got {r}, expected {expected}"
        );
    }

    // Expanded W_20 in f64 has κ > 10^14, so verify all 20 finite roots are found.
    let w20_coeffs = build_wilkinson_ascending(20);
    let w20_roots = poly_roots(&w20_coeffs).unwrap();
    assert_eq!(w20_roots.len(), 20);

    for &z in &w20_roots {
        assert!(z.is_finite(), "W20 root non-finite: {z:?}");
    }

    // 3. Clustered & multiple roots via Aberth–Ehrlich and certified `interval_newton_all`.
    // p(x) = (x - 1)^2 * (x - 1.001)^2.
    let expected_cluster = [
        Complex64::from(1.0),
        Complex64::from(1.0),
        Complex64::from(1.001),
        Complex64::from(1.001),
    ];
    let mut cluster_coeffs = vec![1.0_f64];

    for root in [1.0, 1.0, 1.001, 1.001] {
        let mut next = vec![0.0_f64; cluster_coeffs.len() + 1];

        for (i, &c) in cluster_coeffs.iter().enumerate() {
            next[i] -= c * root;
            next[i + 1] += c;
        }

        cluster_coeffs = next;
    }

    let cluster_roots = poly_roots(&cluster_coeffs).unwrap();
    assert_eq!(cluster_roots.len(), 4);

    for &root in &cluster_roots {
        let min_dist = expected_cluster
            .iter()
            .map(|&e| (root - e).norm())
            .fold(f64::INFINITY, f64::min);
        assert!(
            min_dist < 1e-4,
            "clustered multiple root too far: {root:?} (dist={min_dist})"
        );
    }

    // Even-multiplicity touching root (x - 0.5)^2 in [0, 1]: interval_newton_all
    // must enclose 0.5 as Possible (since f'(0.5) = 0) and prove emptiness away from 0.5.
    let half = Interval::point(0.5).unwrap();
    let two = Interval::point(2.0).unwrap();

    let touching = interval_newton_all(
        Interval::from_bounds(0.0, 1.0).unwrap(),
        IntervalNewtonOptions::default().with_x_tolerance(1e-10),
        |x: Interval<f64>| (x - half).square(),
        |x: Interval<f64>| two * (x - half),
    )
    .unwrap();

    assert!(
        touching.iter().any(|s| s.interval().contains(0.5)),
        "interval_newton_all missed even-multiplicity root 0.5: {touching:?}"
    );
    assert!(
        touching
            .iter()
            .all(|s| matches!(s, RootStatus::Possible(_))),
        "even-multiplicity root must not be falsely certified as Unique: {touching:?}"
    );

    // Root-free interval [0.6, 1.0] must be certified empty.
    let empty_cert = interval_newton_all(
        Interval::from_bounds(0.6, 1.0).unwrap(),
        IntervalNewtonOptions::default(),
        |x: Interval<f64>| (x - half).square(),
        |x: Interval<f64>| two * (x - half),
    )
    .unwrap();
    assert!(
        empty_cert.is_empty(),
        "expected certified emptiness: {empty_cert:?}"
    );
}

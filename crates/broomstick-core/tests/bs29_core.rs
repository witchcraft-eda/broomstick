//! BS29 core verification: deterministic <= 1 ULP math functions across dense & edge grids,
//! ComplexF64 overflow/cancellation hardening, Layer-0 log_sum_exp, and GivensRotation.

use broomstick_core::special::complex::ComplexF64;
use broomstick_core::{GivensRotation, log_add_exp, log_sum_exp, math};

fn ulp_diff_f64(a: f64, b: f64) -> u64 {
    if a.is_nan() && b.is_nan() {
        return 0;
    }

    if a.is_nan() || b.is_nan() {
        return u64::MAX;
    }

    if a == 0.0 && b == 0.0 {
        return 0;
    }

    if a.is_infinite() || b.is_infinite() {
        return if a == b { 0 } else { u64::MAX };
    }

    if a.is_sign_negative() != b.is_sign_negative() {
        return u64::MAX;
    }

    a.to_bits().abs_diff(b.to_bits())
}

fn ulp_diff_f32(a: f32, b: f32) -> u32 {
    if a.is_nan() && b.is_nan() {
        return 0;
    }

    if a.is_nan() || b.is_nan() {
        return u32::MAX;
    }

    if a == 0.0 && b == 0.0 {
        return 0;
    }

    if a.is_infinite() || b.is_infinite() {
        return if a == b { 0 } else { u32::MAX };
    }

    if a.is_sign_negative() != b.is_sign_negative() {
        return u32::MAX;
    }

    a.to_bits().abs_diff(b.to_bits())
}

#[test]
fn deterministic_math_f64_within_1_ulp_against_std() {
    let mut grid = Vec::new();

    // Dense linear, logarithmic, subnormal, and boundary values.
    for i in -200..=200 {
        grid.push((i as f64) * 0.037);
    }

    for e in -300..=300 {
        let base = 2.0_f64.powi(e);
        grid.push(base);
        grid.push(-base);
        grid.push(base * 1.372_918_4);
        grid.push(-base * 1.372_918_4);
    }

    grid.extend_from_slice(&[
        0.0,
        -0.0,
        f64::from_bits(1),
        -f64::from_bits(1),
        f64::MIN_POSITIVE,
        -f64::MIN_POSITIVE,
        1.0 - f64::EPSILON,
        1.0,
        1.0 + f64::EPSILON,
        -1.0 + f64::EPSILON,
        -1.0,
        -1.0 - f64::EPSILON,
        709.78,
        710.0,
        710.47,
        -710.0,
        1023.9,
        -1074.0,
        f64::MAX,
        -f64::MAX,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ]);

    for &x in &grid {
        // Note: Rust std's `f64::atanh` uses `0.5 * ((1+x)/(1-x)).ln()`, which loses ~10 bits
        // for negative `x` near `-1` (`1 + x` cancellation). Use the exact odd-symmetry `ln_1p`
        // oracle `0.5 * ln_1p(2*|x|/(1-|x|))` for `atanh`.
        let atanh_ref = if x.is_nan() || !(-1.0..=1.0).contains(&x) {
            f64::NAN
        } else if x == 1.0 {
            f64::INFINITY
        } else if x == -1.0 {
            f64::NEG_INFINITY
        } else if x == 0.0 {
            x
        } else {
            let ax = x.abs();
            (0.5 * ((2.0 * ax) / (1.0 - ax)).ln_1p()).copysign(x)
        };

        // macOS libSystem's `acosh` drifts up to 2 ULP near `x = 1.258`; verify against
        // exact 106-bit DoubleDouble `(x + sqrt((x-1)*(x+1))).ln()` for `acosh`.
        let acosh_ref = if x.is_nan() || x < 1.0 {
            f64::NAN
        } else if x == 1.0 {
            0.0
        } else if x.is_infinite() {
            f64::INFINITY
        } else if x > 1.0e150 {
            x.ln() + core::f64::consts::LN_2
        } else {
            let xd = broomstick_core::DoubleDouble::from(x);
            let s = ((xd - broomstick_core::DoubleDouble::from(1.0))
                * (xd + broomstick_core::DoubleDouble::from(1.0)))
            .sqrt();
            (xd + s).ln().rounded()
        };

        let checks: [(&str, f64, f64); 12] = [
            ("cbrt", math::cbrt(x), x.cbrt()),
            ("exp2", math::exp2(x), x.exp2()),
            ("log2", math::log2(x), x.log2()),
            ("log10", math::log10(x), x.log10()),
            ("atan", math::atan(x), x.atan()),
            ("asin", math::asin(x), x.asin()),
            ("acos", math::acos(x), x.acos()),
            ("sinh", math::sinh(x), x.sinh()),
            ("cosh", math::cosh(x), x.cosh()),
            ("asinh", math::asinh(x), x.asinh()),
            ("acosh", math::acosh(x), acosh_ref),
            ("atanh", math::atanh(x), atanh_ref),
        ];

        for (name, got, expected) in checks {
            let ulp = ulp_diff_f64(got, expected);

            assert!(
                ulp <= 1,
                "{name}({x:e}): got={got:e} ({:#x}) expected={expected:e} ({:#x}) ulp={ulp}",
                got.to_bits(),
                expected.to_bits()
            );
        }
    }

    // Signed zero preservation checks.
    assert_eq!(math::cbrt(-0.0_f64).to_bits(), (-0.0_f64).to_bits());
    assert_eq!(math::atan(-0.0_f64).to_bits(), (-0.0_f64).to_bits());
    assert_eq!(math::asin(-0.0_f64).to_bits(), (-0.0_f64).to_bits());
    assert_eq!(math::sinh(-0.0_f64).to_bits(), (-0.0_f64).to_bits());
    assert_eq!(math::asinh(-0.0_f64).to_bits(), (-0.0_f64).to_bits());
    assert_eq!(math::atanh(-0.0_f64).to_bits(), (-0.0_f64).to_bits());
    assert_eq!(math::hypot(-0.0_f64, -0.0_f64).to_bits(), 0.0_f64.to_bits());

    // Exact IEEE-754 hypot(Inf, NaN) == +Inf.
    assert_eq!(math::hypot(f64::INFINITY, f64::NAN), f64::INFINITY);
    assert_eq!(math::hypot(f64::NAN, f64::NEG_INFINITY), f64::INFINITY);

    // Dense hypot pairs across normal, subnormal, and huge scales.
    let pairs = [
        (3.0_f64, 4.0),
        (1e-308, 1e-308),
        (f64::from_bits(1), f64::from_bits(1)),
        (1e308, 1e308),
        (f64::MAX / 2.0, f64::MAX / 2.0),
        (1.0, 1e-16),
        (-7.3, 19.8),
        (0.0, -5.25),
    ];

    for (x, y) in pairs {
        let got = math::hypot(x, y);
        let expected = x.hypot(y);
        let ulp = ulp_diff_f64(got, expected);

        assert!(
            ulp <= 1,
            "hypot({x:e}, {y:e}): got={got:e} expected={expected:e} ulp={ulp}"
        );
    }
}

#[test]
fn deterministic_math_f32_within_1_ulp_against_std() {
    let vals: Vec<f32> = (-120..=120)
        .map(|i| (i as f32) * 0.091)
        .chain([
            0.0,
            -0.0,
            f32::from_bits(1),
            f32::MIN_POSITIVE,
            1.0,
            -1.0,
            88.7,
            89.2,
            -89.2,
            f32::MAX,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ])
        .collect();

    for &x in &vals {
        let xd = f64::from(x);
        let atanh_ref = if xd.is_nan() || !(-1.0..=1.0).contains(&xd) {
            f32::NAN
        } else if xd == 1.0 {
            f32::INFINITY
        } else if xd == -1.0 {
            f32::NEG_INFINITY
        } else if xd == 0.0 {
            x
        } else {
            let ax = xd.abs();
            ((0.5 * ((2.0 * ax) / (1.0 - ax)).ln_1p()).copysign(xd)) as f32
        };

        let checks: [(&str, f32, f32); 12] = [
            ("cbrt", math::cbrt(x), x.cbrt()),
            ("exp2", math::exp2(x), x.exp2()),
            ("log2", math::log2(x), x.log2()),
            ("log10", math::log10(x), x.log10()),
            ("atan", math::atan(x), x.atan()),
            ("asin", math::asin(x), x.asin()),
            ("acos", math::acos(x), x.acos()),
            ("sinh", math::sinh(x), x.sinh()),
            ("cosh", math::cosh(x), x.cosh()),
            ("asinh", math::asinh(x), x.asinh()),
            ("acosh", math::acosh(x), x.acosh()),
            ("atanh", math::atanh(x), atanh_ref),
        ];

        for (name, got, expected) in checks {
            let ulp = ulp_diff_f32(got, expected);

            assert!(
                ulp <= 1,
                "f32 {name}({x:e}): got={got:e} expected={expected:e} ulp={ulp}"
            );
        }
    }

    assert!(ulp_diff_f32(math::hypot(3.0e35_f32, 4.0e35_f32), 5.0e35_f32) <= 1);
}

#[test]
fn complex_f64_hardened_against_extreme_exponents_subnormals_and_unit_circle() {
    // 1. exp(710 + i * pi/2) has small cos(pi/2) ≈ 6.1e-17 -> re ≈ 1.36e292 (FINITE, not Inf/NaN).
    let z_exp = ComplexF64::new(710.0, core::f64::consts::FRAC_PI_2).exp();
    assert!(z_exp.re.is_finite(), "exp(710 + i pi/2).re = {}", z_exp.re);
    assert!(z_exp.re.abs() > 1e290 && z_exp.re.abs() < 1e295);

    // exp(710 + 0i): zero imag must stay 0 (not Inf * 0 = NaN).
    let z_exp_real = ComplexF64::new(710.0, 0.0).exp();
    assert_eq!(z_exp_real.re, f64::INFINITY);
    assert_eq!(z_exp_real.im, 0.0);

    // 2. cosh(710) and sinh(710) are FINITE (~1.117e308 < f64::MAX).
    let ch = ComplexF64::new(710.0, 0.5).cosh();
    let sh = ComplexF64::new(710.0, 0.5).sinh();
    assert!(ch.is_finite(), "cosh(710 + 0.5i) = {ch:?}");
    assert!(sh.is_finite(), "sinh(710 + 0.5i) = {sh:?}");

    let sn = ComplexF64::new(0.5, 710.0).sin();
    let cs = ComplexF64::new(0.5, 710.0).cos();
    assert!(sn.is_finite(), "sin(0.5 + 710i) = {sn:?}");
    assert!(cs.is_finite(), "cos(0.5 + 710i) = {cs:?}");

    // Small-argument sinh/sin have zero catastrophic cancellation.
    let tiny_sh = ComplexF64::new(1e-12, 0.0).sinh();
    assert!((tiny_sh.re - 1e-12).abs() <= 1e-26);

    // 3. sqrt with re < -f64::MAX / 2 and extreme corners: ZERO spurious Inf/NaN.
    let extreme_sqrt_cases = [
        ComplexF64::new(-1.5e308, 1.0),
        ComplexF64::new(-1.5e308, -1.0),
        ComplexF64::new(-f64::MAX, f64::MAX),
        ComplexF64::new(f64::MAX, -f64::MAX),
        ComplexF64::new(-f64::MAX, 0.0),
        ComplexF64::new(f64::from_bits(1), f64::from_bits(1)),
        ComplexF64::new(-f64::from_bits(1), f64::from_bits(1)),
        ComplexF64::new(-1e-320, 1e-320),
    ];

    for z in extreme_sqrt_cases {
        let w = z.sqrt();
        assert!(w.is_finite(), "sqrt({z:?}) overflowed or NaN: {w:?}");
        assert!(w.re >= 0.0);

        // Verify w^2 ≈ z on representable subnormal/large cases via scaled check.
        if z.abs() > 1e-300 && z.abs() < 1e300 {
            let sq = w * w;
            let err = (sq - z).abs() / z.abs();
            assert!(err < 1e-14, "sqrt^2 mismatch for {z:?}: err={err:e}");
        }
    }

    // Specific verification on (-f64::MAX, f64::MAX): |w| = sqrt(sqrt(2)*f64::MAX) ≈ 1.5944e154.
    let w_max = ComplexF64::new(-f64::MAX, f64::MAX).sqrt();
    let expected_mod = ((f64::MAX / 4.0) * core::f64::consts::SQRT_2).sqrt() * 2.0;
    assert!((w_max.abs() - expected_mod).abs() / expected_mod < 1e-14);

    // 4. ln near unit circle |z| ≈ 1 uses DoubleDouble + log1p (zero cancellation).
    let z_unit = ComplexF64::new(1.0, 1e-10);
    let ln_u = z_unit.ln();
    let exact_re = 0.5 * 1e-20;
    assert!(
        (ln_u.re - exact_re).abs() / exact_re < 1e-12,
        "ln(1 + 1e-10 i).re = {:e}, expected {:e}",
        ln_u.re,
        exact_re
    );

    // ln at extreme magnitude (f64::MAX, f64::MAX) stays finite (~710.129).
    let ln_big = ComplexF64::new(f64::MAX, f64::MAX).ln();
    assert!(ln_big.is_finite());
    assert!((ln_big.re - (f64::MAX.ln() + 0.5 * core::f64::consts::LN_2)).abs() < 1e-12);
}

#[test]
fn layer0_log_sum_exp_and_givens_rotation_stability() {
    // Overflow & underflow safety in log_sum_exp.
    assert_eq!(log_sum_exp::<f64>(&[]), f64::NEG_INFINITY);
    assert!(log_sum_exp(&[1.0_f64, f64::NAN]).is_nan());
    assert_eq!(log_sum_exp(&[1.0_f64, f64::INFINITY]), f64::INFINITY);
    assert_eq!(
        log_sum_exp(&[f64::NEG_INFINITY, f64::NEG_INFINITY]),
        f64::NEG_INFINITY
    );

    let big = log_sum_exp(&[1000.0_f64, 1000.0, 1000.0]);
    assert!((big - (1000.0 + 3.0_f64.ln())).abs() < 1e-12);

    let tiny = log_sum_exp(&[-1000.0_f64, -1000.0]);
    assert!((tiny - (-1000.0 + core::f64::consts::LN_2)).abs() < 1e-12);

    let pair = log_add_exp(500.0_f64, 500.0_f64);
    assert!((pair - (500.0 + core::f64::consts::LN_2)).abs() < 1e-12);

    // GivensRotation: orthogonality, annihilation, continuity, and extreme exponents.
    let givens_cases = [
        (3.0_f64, 4.0),
        (-3.0, 4.0),
        (-3.0, -4.0),
        (5.0, 0.0),
        (-5.0, 0.0),
        (0.0, 7.0),
        (0.0, -7.0),
        (1e300, 1e300),
        (-1e300, 2e300),
        (1e-300, 1e-300),
        (f64::from_bits(1), f64::from_bits(1)),
        (-1e-320, 3e-320),
    ];

    for (f, g) in givens_cases {
        let (rot, r) = GivensRotation::compute(f, g);

        assert!(rot.cos().is_finite() && rot.sin().is_finite() && r.is_finite());
        assert!(rot.cos() >= 0.0, "BDKM continuity requires c >= 0");

        let ortho_err = (rot.cos() * rot.cos() + rot.sin() * rot.sin() - 1.0).abs();
        assert!(ortho_err < 1e-14, "orthogonality error {ortho_err:e}");

        let (x_out, y_out) = rot.apply(f, g);
        let scale = f.abs().max(g.abs()).max(f64::MIN_POSITIVE);

        assert!(
            (x_out - r).abs() <= 4.0 * f64::EPSILON * scale,
            "r mismatch for ({f:e}, {g:e})"
        );
        assert!(
            y_out.abs() <= 4.0 * f64::EPSILON * scale,
            "annihilation error {y_out:e} for ({f:e}, {g:e})"
        );
    }

    // Continuity as g -> 0 for negative f: c -> 1, s -> 0, r -> f.
    let (rot_neg, r_neg) = GivensRotation::compute(-5.0_f64, 1e-15);
    assert!((rot_neg.cos() - 1.0).abs() < 1e-14);
    assert!(rot_neg.sin().abs() < 1e-14);
    assert!((r_neg - (-5.0)).abs() < 1e-14);
}

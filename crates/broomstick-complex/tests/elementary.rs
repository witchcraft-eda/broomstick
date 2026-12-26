//! Integration tests for complex elementary functions and branch cuts.

use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, LN_2, PI};

use broomstick_complex::Complex;
use broomstick_core::{Elementary, Float};

type C = Complex<f64>;

fn close(actual: C, expected: C, tolerance: f64) {
    for (a, b) in [(actual.re, expected.re), (actual.im, expected.im)] {
        assert!(
            a == b || (b.is_finite() && (a - b).abs() <= tolerance * b.abs()),
            "{actual:?} != {expected:?}"
        );
    }
}

#[test]
fn generic_complex_functions_match_reference_values() {
    // Independent Cartesian references from Python's cmath.
    fn check<T: Float>() {
        let z = C::new(0.75, -1.25).map(T::from_f64);

        assert_eq!(z.sin_cos(), (z.sin(), z.cos()));

        let cases = [
            (z.sin(), C::new(1.287222910026492, -1.1721063598927026)),
            (z.cos(), C::new(1.381738730634259, 1.0919301355539748)),
            (z.tan(), C::new(0.16080778591620648, -0.9753632850312357)),
            (z.asin(), C::new(0.4532761776387939, -1.1323936316053083)),
            (z.acos(), C::new(1.1175201491561026, 1.1323936316053083)),
            (z.atan(), C::new(1.1071487177940904, -0.5493061443340549)),
            (z.sinh(), C::new(0.2592948545511628, -1.2286345240950955)),
            (z.cosh(), C::new(0.40824259187796885, -0.7803659308458533)),
            (z.tanh(), C::new(1.3726075705337832, -0.38579595260975064)),
            (z.asinh(), C::new(1.0317185344477804, -0.9117382909684876)),
            (z.acosh(), C::new(1.1323936316053083, -1.1175201491561026)),
            (z.atanh(), C::new(0.26149213879567196, -0.9968251264639186)),
        ];

        for (value, expected) in cases {
            close(value.map(T::to_f64), expected, 8.0 * T::EPSILON.to_f64());
        }

        // All of these expressions should need only the Real bound.
        assert_eq!(z.powi(2), z * z);
        assert_eq!(z.powc(Complex::from(T::ONE)), z);
        assert_eq!(z.recip(), Complex::<T>::ONE / z);
        assert_eq!(z.to_polar_radians(), (z.norm(), z.arg()));
    }

    check::<f32>();
    check::<f64>();
}

#[test]
fn inverse_functions_return_to_the_input_in_every_quadrant() {
    for x in [-2.0, -0.25, 0.25, 2.0] {
        for y in [-3.0, -0.5, 0.5, 3.0] {
            let z = C::new(x, y);

            for recovered in [
                z.asin().sin(),
                z.acos().cos(),
                z.atan().tan(),
                z.asinh().sinh(),
                z.acosh().cosh(),
                z.atanh().tanh(),
                z.ln().exp(),
                z.log2().exp2(),
                z.cbrt().powi(3),
            ] {
                close(recovered, z, 48.0 * f64::EPSILON);
            }
        }
    }
}

#[test]
fn signed_zeros_select_each_side_of_the_inverse_cuts() {
    for zero in [0.0_f64, -0.0] {
        let z = C::new(2.0, zero);
        let height = 2.0_f64.acosh().copysign(zero);

        close(z.asin(), C::new(FRAC_PI_2, height), 2e-15);
        close(z.acos(), C::new(0.0, -height), 2e-15);
        close(
            z.atanh(),
            C::new(0.5 * 3.0_f64.ln(), FRAC_PI_2.copysign(zero)),
            2e-15,
        );
        close(
            C::new(-2.0, zero).acosh(),
            C::new(height.abs(), PI.copysign(zero)),
            2e-15,
        );

        let w = C::new(zero, 2.0);
        close(w.asinh(), C::new(height, FRAC_PI_2), 2e-15);
        close(
            w.atan(),
            C::new(FRAC_PI_2.copysign(zero), 0.5 * 3.0_f64.ln()),
            2e-15,
        );

        assert_eq!(C::new(1.0, zero).atanh().im.to_bits(), zero.to_bits());
        assert_eq!(C::new(zero, 1.0).atan().re.to_bits(), zero.to_bits());
        assert_eq!(C::new(0.5, zero).acos().im.to_bits(), (-zero).to_bits());
    }
}

#[test]
fn poles_branch_points_and_extreme_arguments() {
    assert_eq!(C::ONE.atanh().re, f64::INFINITY);
    assert_eq!((-C::I).atan().im, f64::NEG_INFINITY);

    assert_eq!(C::new(1.0, 1000.0).tan(), C::I);
    assert_eq!(C::new(-1000.0, 1.0).tanh(), -C::ONE);
    assert_eq!(Complex::new(100.0_f32, 0.7).tanh(), Complex::ONE);

    assert_eq!(C::new(0.0, f64::INFINITY).sin(), C::new(0.0, f64::INFINITY));
    assert_eq!(
        C::new(f64::INFINITY, -0.0).cosh().im.to_bits(),
        (-0.0_f64).to_bits()
    );

    assert_eq!(C::new(0.0, f64::NAN).sin().re, 0.0);
    assert!(C::new(f64::NAN, 1.0).atanh().is_nan());

    let mixed = C::new(f64::NAN, f64::INFINITY);

    assert!(mixed.is_nan() && mixed.is_infinite() && !mixed.is_finite());

    let tiny = f64::from_bits(1);
    let z = C::new(1.0, tiny);

    close(z.acos(), C::new(tiny.sqrt(), -tiny.sqrt()), 2e-15);
    close(
        z.atanh(),
        C::new((LN_2 - tiny.ln()) / 2.0, FRAC_PI_4),
        2e-15,
    );

    assert_eq!(C::new(0.1, tiny).asin().im, tiny);

    let huge = C::new(f64::MAX, f64::MAX);
    close(
        huge.asin(),
        C::new(FRAC_PI_4, f64::MAX.ln() + 1.5 * LN_2),
        2e-15,
    );

    assert_eq!(huge.atanh().re, 0.5 / f64::MAX);
    assert_eq!(huge.atanh().im, FRAC_PI_2);
}

#[test]
fn exponentials_retain_representable_components() {
    let z = C::new(710.0, 0.75);
    close(
        z.exp(),
        C::new(1.6345891035228982e308, 1.522777422305087e308),
        2e-15,
    );

    let z = C::new(1e-30, 750.0);
    let sin = z.sin();

    assert!(sin.im.is_infinite());

    close(
        C::from(sin.re),
        C::from((375.0_f64.exp() * 1e-30) * 375.0_f64.exp() / 2.0),
        2e-15,
    );

    assert!(C::new(1024.0, 1.0).exp2().is_finite());
}

#[test]
fn exp2_reduces_the_phase_before_rounding_near_quadrants_and_at_extreme_inputs() {
    // Computed as exp(i * y * ln(2)) with 450 decimal digits.
    for (y, expected) in [
        (2.266180070913597, C::new(-1.1984921834551525e-16, 1.0)),
        (f64::MAX, C::new(0.9040143598138408, -0.42750209034620124)),
    ] {
        close(C::new(0.0, y).exp2(), expected, 5e-16);
        close(C::new(0.0, -y).exp2(), expected.conj(), 5e-16);
    }

    let phase = C::new(1024.0, 2.0_f64.powi(55)).exp2();

    assert!(phase.is_finite());

    close(
        phase / f64::MAX,
        C::new(0.6640484557685712, -0.7476895401109849),
        6e-16,
    );
}

#[test]
fn exp2_scales_subnormal_angles_before_rounding() {
    fn check<T: Float>(shift: i32, finite_power: i32) {
        let tiny = T::ZERO.next_float();
        let two = T::from_f64(2.0);

        // For y = ±2^-shift, 2^shift * sin(y * ln 2) rounds to ±ln 2.
        for y in [tiny, -tiny] {
            let expected = T::LN_2.copysign(y);
            let overflow = Complex::new(T::from_f64(shift.into()), y).exp2();

            assert_eq!(overflow, Complex::new(T::INFINITY, expected));

            let finite = Complex::new(T::from_f64(finite_power.into()), y).exp2();

            assert_eq!(finite.re, two.powi(finite_power));
            assert_eq!(finite.im, expected * two.powi(finite_power - shift));
        }
    }

    check::<f32>(149, 127);
    check::<f64>(1074, 1023);
}

#[test]
fn logarithms_and_exponentials_retain_small_increments() {
    let z = C::new(0.0, 1e-10);
    close(z.exp_m1(), C::new(-5e-21, 1e-10), 2e-15);
    close(z.ln_1p(), C::new(5e-21, 1e-10), 2e-15);
    close((z + 1.0).ln(), z.ln_1p(), 2e-15);

    let small = C::new(1e-30, -1e-28);
    close(small.exp_m1().ln_1p(), small, 2e-15);

    close(C::from(100.0).log10(), C::from(2.0), 2e-15);

    assert_eq!(C::from(4.0).log(2.0), C::from(2.0));
}

#[test]
fn powers_use_integer_arithmetic_and_principal_roots() {
    assert_eq!(C::I.powi(i32::MIN), C::ONE);
    assert_eq!(C::I.powi(-3), C::I);
    assert_eq!(C::ZERO.powi(0), C::ONE);
    assert_eq!(C::from(-4.0).powf(0.5), C::new(0.0, 2.0));

    let z = C::new(3.0, 4.0);
    close(z.powf(-0.5), z.sqrt().recip(), 2e-15);

    assert_eq!(z.powi(3), C::new(-117.0, 44.0));

    close(z.powi(-3), C::new(-117.0, -44.0) / 15625.0, 2e-15);
    close(C::from(-8.0).cbrt(), C::new(1.0, 3.0_f64.sqrt()), 2e-15);
}

#[test]
fn real_integer_powers_limit_error_growth_and_preserve_signs() {
    let x = 1.0 + 2.0_f64.powi(-27);
    let n = 1 << 30;

    for (base, exponent, expected) in [
        (x, n, 2980.957898202259_f64),
        (-x, -n - 1, -0.0003354626354006859),
    ] {
        let actual = Elementary::powi(base, exponent);
        assert!(actual.to_bits().abs_diff(expected.to_bits()) <= 2);
    }

    let single = Elementary::powi(1.0 + f32::EPSILON, 1 << 23);

    assert!(single.to_bits().abs_diff(2.718_281_7_f32.to_bits()) <= 1);
    assert_eq!(Elementary::powi(-1.0_f64, i32::MIN), 1.0);
    assert_eq!(Elementary::powi(-0.0_f64, -5), f64::NEG_INFINITY);
    assert!(Elementary::powi(-0.0_f32, 5).is_sign_negative());
}

#[test]
fn integral_powf_retains_phase_and_magnitude_outside_i32() {
    let z = C::new(0.6, 0.8);
    let power = 2.0_f64.powi(54);

    close(
        z.powf(power),
        C::new(-0.6956070108009312, 1.319724143530405),
        2e-15,
    );
    close(
        z.powf(-power),
        C::new(-0.3125563775958594, -0.5929902823330043),
        2e-15,
    );

    let huge = 2.0_f64.powi(100);
    let first = C::new(f64::INFINITY, f64::INFINITY);

    assert_eq!(C::new(2.0, f64::from_bits(1)).powf(huge), first);
    assert_eq!(C::new(0.5, f64::from_bits(1)).powf(-huge), first.conj());
    assert_eq!(C::new(2.0, 2.0).powf(huge), C::from(f64::INFINITY));
}

#[test]
fn integer_powers_preserve_the_axes_across_the_exponent_range() {
    macro_rules! check {
        ($ty:ty, $large:expr, $tiny:expr) => {{
            type Z = Complex<$ty>;

            for exponent in [2_147_483_648.0, 1e20, -1e20] {
                assert_eq!(Z::from(-1.0).powf(exponent), Z::ONE);
                assert_eq!(Z::I.powf(exponent), Z::ONE);
                assert_eq!((-Z::I).powc(Z::from(exponent)), Z::ONE);
            }

            assert_eq!(
                Z::new(0.0, $large).powi(3),
                Z::new(0.0, <$ty>::NEG_INFINITY)
            );
            assert_eq!(Z::new(0.0, -$large).powi(4), Z::from(<$ty>::INFINITY));

            let small = Z::from($large).powi(-2);
            assert!(small.re.is_subnormal());
            assert!(small.re.to_bits().abs_diff(($tiny as $ty).to_bits()) <= 1);
            assert_eq!(<$ty as Elementary>::powi($large, -2), small.re);
            assert_eq!(Z::new(0.0, $large).powi(-2), -small);
        }};
    }

    check!(f64, 1e155, 1e-310);
    check!(f32, 1e20, 1e-40);

    assert_eq!(C::new(0.0, 1e200).powi(3), C::new(0.0, f64::NEG_INFINITY));
    assert_eq!(C::from(-1.0).powf(2_147_483_649.0), -C::ONE);
    assert_eq!(C::I.powf(-2_147_483_649.0), -C::I);
}

#[test]
fn powers_keep_a_finite_component_when_the_other_overflows() {
    fn check<T: Float>(large: T) {
        let small = T::MIN_POSITIVE;
        let z = Complex::new(large, small);

        // large² overflows, but large² * small = 4 in either precision.
        // The imaginary part of z³ rounds to 3 * 4 - small³ = 12.
        let twelve = T::from_f64(12.0);
        let cube = Complex::new(T::INFINITY, twelve);

        assert_eq!(z.powi(3), cube);
        assert_eq!(z.conj().powi(3), cube.conj());
        assert_eq!(
            Complex::new(small, large).powi(3),
            Complex::new(-twelve, T::NEG_INFINITY)
        );
        assert_eq!(z.powf(T::from_f64(3.0)), cube);
        assert_eq!(z.powc(Complex::from(T::from_f64(3.0))), cube);

        // A second squaring must retain 4 * large³ * small.
        assert_eq!(
            z.powi(4),
            Complex::new(T::INFINITY, T::from_f64(16.0) * large)
        );

        // Even the reciprocal overflows for the smallest subnormal.
        let tiny = T::ZERO.next_float();
        let diagonal = Complex::new(tiny, tiny);

        assert_eq!(diagonal.powi(-2), Complex::new(T::ZERO, T::NEG_INFINITY));
        assert_eq!(diagonal.powi(-4), Complex::from(T::NEG_INFINITY));
    }

    check(2.0_f32.powi(64));
    check(2.0_f64.powi(512));
}

#[test]
fn powers_keep_the_quadrant_when_the_binary_exponent_exceeds_i32() {
    fn check<T: Float>(large: T) {
        // Even after multiplying the argument by 2^31 it remains close to
        // the positive real axis. Both components overflow with known signs.
        let z = Complex::new(large, T::MIN_POSITIVE);
        let first = Complex::new(T::INFINITY, T::INFINITY);

        assert_eq!(z.powi(1 << 28), first);
        assert_eq!(z.powi(i32::MAX), first);
        assert_eq!(z.conj().powi(i32::MAX), first.conj());

        let small = Complex::new(large.recip(), T::ZERO.next_float());

        assert_eq!(small.powi(i32::MIN), first.conj());
    }

    check(2.0_f32.powi(64));
    check(2.0_f64.powi(512));
}

#[test]
fn large_powers_preserve_corrections_across_the_exponent_range() {
    // At these tiny angles the imaginary component rounds to n*y*x^(n-1).
    // The references were evaluated at 100 decimal digits.
    for (sign, growing, overflowing) in [
        (1, 1.211730500694325e-92, 6.184551480446578e34),
        (-1, -1.2120275253303888e-92, -6.18909464521891e34),
    ] {
        let x = 1.0 + f64::from(sign) * 2.0_f64.powi(-21);
        let z = C::new(x, f64::from_bits(1));
        let power = z.powi(sign * (1 << 30));

        assert!(power.re.is_normal());
        assert!(power.im.to_bits().abs_diff(f64::to_bits(growing)) <= 2);

        let x = 1.0 + f64::from(sign) * 2.0_f64.powi(-20);
        let z = C::new(x, f64::MIN_POSITIVE);

        close(
            z.powi(sign * (3 << 28)),
            C::new(f64::INFINITY, overflowing),
            5e-16,
        );
    }
}

#[test]
fn fractional_powers_can_have_two_finite_components_at_an_infinite_radius() {
    fn check<T: Float>(power: f64) {
        let expected = T::from_f64((power - 0.5).exp2());
        let exponent = T::from_f64(power);

        for zero in [T::ZERO, -T::ZERO] {
            let z = Complex::new(T::from_f64(-2.0), zero);
            let result = Complex::new(expected, expected.copysign(zero));
            let actual = z.powf(exponent);

            close(
                actual.map(T::to_f64),
                result.map(T::to_f64),
                8.0 * T::EPSILON.to_f64(),
            );

            assert_eq!(z.powc(Complex::from(exponent)), actual);
        }
    }

    check::<f32>(128.25);
    check::<f64>(1024.25);
}

#[test]
fn fractional_powers_preserve_the_distance_to_the_real_axis() {
    for sign in [1.0, -1.0] {
        for z in [
            C::new(-4.0, sign * 2.0_f64.powi(-80)),
            C::new(-1e210, sign),
            C::new(1e210, sign * 1e-150),
        ] {
            close(z.powf(1.5), z.sqrt() * z, 5e-15);
        }

        for z in [
            Complex::new(-1e30_f32, sign as f32),
            Complex::new(-1.0, sign as f32 * 2.0_f32.powi(-22)),
        ] {
            close(
                z.powf(1.5).map(f64::from),
                (z.sqrt() * z).map(f64::from),
                3e-7,
            );
        }
    }
}

#[test]
fn fractional_powers_retain_the_phase_on_both_sides_of_the_cut() {
    for sign in [1.0, -1.0] {
        let z = C::new(-1.0, 0.0 * sign);

        assert_eq!(z.powf(4_503_599_627_370_495.5), C::new(0.0, -sign));
        assert_eq!(z.powf(-1.5), C::new(0.0, sign));

        let z = Complex::new(-1.0_f32, 0.0 * sign as f32);

        assert_eq!(z.powf(8_388_607.5), Complex::new(0.0, -sign as f32));
    }

    assert_eq!(C::from(-1e250).powf(1.5), C::new(0.0, f64::NEG_INFINITY));
}

#[test]
fn non_finite_components_and_signed_zeros_in_both_precisions() {
    fn check<T: Float>() {
        let mixed = Complex::new(T::INFINITY, T::NAN);

        assert!(mixed.is_nan() && mixed.is_infinite() && !mixed.is_finite());
        assert!(Complex::new(T::NAN, T::ONE).atanh().is_nan());
        assert_eq!(Complex::<T>::ONE.atanh().re, T::INFINITY);
        assert_eq!(Complex::<T>::I.atan().im, T::INFINITY);

        for zero in [T::ZERO, -T::ZERO] {
            let z = Complex::new(-T::ONE, zero);

            assert_eq!(z.ln().im, T::PI.copysign(zero));
            assert_eq!(z.sqrt().im, T::ONE.copysign(zero));
            assert_eq!(z.exp().im.is_sign_negative(), zero.is_sign_negative());
            assert_eq!(z.recip().im.is_sign_negative(), !zero.is_sign_negative());
            assert_eq!(
                Complex::new(T::INFINITY, zero).cbrt().im.is_sign_negative(),
                zero.is_sign_negative()
            );
        }
    }

    check::<f32>();
    check::<f64>();
}

#[test]
fn cube_root_retains_tiny_and_signed_imaginary_parts() {
    for sign in [1.0, -1.0] {
        let root = C::new(f64::INFINITY, 0.0 * sign).cbrt();

        assert_eq!(root.re, f64::INFINITY);
        assert_eq!(root.im.to_bits(), (0.0 * sign).to_bits());

        let root = Complex::new(f32::INFINITY, sign as f32).cbrt();

        assert_eq!(root.re, f32::INFINITY);
        assert_eq!(root.im.to_bits(), (0.0 * sign as f32).to_bits());
    }

    let root = C::new(1e99, 3e-250).cbrt();

    assert!(root.im.to_bits().abs_diff(1e-316_f64.to_bits()) <= 1);
}

#[test]
fn logarithm_retains_the_residual_when_twice_x_cancels_y_squared() {
    // For z = -2^-55 + i 2^-27, |1 + z|² = 1 + 2^-110 exactly.
    let z = C::new(-2.0_f64.powi(-55), 2.0_f64.powi(-27));

    assert_eq!(z.ln_1p().re, 2.0_f64.powi(-111));
    assert_eq!(z.map(|x| x as f32).ln_1p().re, 2.0_f32.powi(-111));
}

#[test]
fn logarithms_and_exponentials_avoid_cancellation_across_curved_loci() {
    fn half_mantissa(x: f64) -> i128 {
        debug_assert!((0.5..1.0).contains(&x));

        ((x.to_bits() & ((1_u64 << 52) - 1)) | (1_u64 << 52)) as i128
    }

    fn reference_log_radius(x: f64, y: f64) -> f64 {
        // Compute δ = x² + y² - 1 in integer arithmetic before rounding.
        let mx = half_mantissa(x);
        let my = half_mantissa(y);
        let delta = ((mx * mx + my * my - (1_i128 << 106)) as f64) * 2.0_f64.powi(-106);

        assert!(delta.abs() <= f64::EPSILON);

        // ln(1 + δ) / 2 = δ/2 - δ²/4 + O(δ³). The quadratic term changes
        // the rounded result near 45°, while the cubic term is below 1e-47.
        let half = 0.5 * delta;
        (-half).mul_add(half, half)
    }

    // Just inside the unit circle near 45°, a² falls below the Sterbenz interval.
    let a = std::f64::consts::FRAC_1_SQRT_2.next_down();

    assert!(a * a < 0.5);

    let expected_re = reference_log_radius(a, a);
    let got_ln = C::new(a, a).ln();

    assert!(
        got_ln.re.to_bits().abs_diff(expected_re.to_bits()) <= 1,
        "ln(|z|) near 45 deg: got {}, expected {expected_re}",
        got_ln.re
    );

    // Points on |1 + z| ~ 1 with |y| > 0.5 on both sides of x = -0.5.
    for x in [-0.25_f64, -1.75_f64] {
        let u = (1.0 + x).abs(); // 0.75 in [0.5, 1.0)
        let y = (1.0 - u * u).sqrt(); // sqrt(7)/4 ~ 0.6614 > 0.5
        let expected_re = reference_log_radius(u, y);
        let got = C::new(x, y).ln_1p();

        assert!(
            got.re.to_bits().abs_diff(expected_re.to_bits()) <= 1,
            "ln_1p({x} + {y}i).re: got {}, expected {expected_re}",
            got.re
        );

        let z32 = Complex::new(x as f32, (1.0 - (1.0 + x as f32).powi(2)).sqrt());
        let got32 = z32.ln_1p();
        let ref32 = C::new(z32.re as f64, z32.im as f64)
            .ln_1p()
            .map(|v| v as f32);

        assert!(got32.re.to_bits().abs_diff(ref32.re.to_bits()) <= 1);
        assert!(got32.im.to_bits().abs_diff(ref32.im.to_bits()) <= 1);
    }

    // Complex<f32>::exp_m1 near e^x cos(y) == 1 with |y| > 1.
    let y32 = 1.2_f32;
    let x32 = -(y32.cos().ln());
    let got_expm1 = Complex::new(x32, y32).exp_m1();
    let ref_expm1 = C::new(x32 as f64, y32 as f64).exp_m1().map(|v| v as f32);

    assert!(got_expm1.re.to_bits().abs_diff(ref_expm1.re.to_bits()) <= 1);
    assert!(got_expm1.im.to_bits().abs_diff(ref_expm1.im.to_bits()) <= 1);

    // Complex<f32>::exp2 near cos(y * ln 2) == 0.
    let y_exp2 = (FRAC_PI_2 / LN_2) as f32;
    let got_exp2 = Complex::new(0.5_f32, y_exp2).exp2();
    let ref_exp2 = C::new(0.5, y_exp2 as f64).exp2().map(|v| v as f32);

    assert!(got_exp2.re.to_bits().abs_diff(ref_exp2.re.to_bits()) <= 1);
    assert!(got_exp2.im.to_bits().abs_diff(ref_exp2.im.to_bits()) <= 1);

    // Polar conversion at infinite radius on the positive real axis preserves signed zero.
    for zero in [0.0_f64, -0.0_f64] {
        let p = C::from_polar_radians(f64::INFINITY, zero);

        assert_eq!(p.re, f64::INFINITY);
        assert_eq!(p.im.to_bits(), zero.to_bits());

        let zero32 = zero as f32;
        let p32 = Complex::from_polar_radians(f32::INFINITY, zero32);

        assert_eq!(p32.re, f32::INFINITY);
        assert_eq!(p32.im.to_bits(), zero32.to_bits());
    }
}

#[test]
fn non_finite_inputs_do_not_erase_nans_in_roots_inverses_or_powers() {
    fn check<T: Float>() {
        for zero in [T::ZERO, -T::ZERO] {
            let root = Complex::new(T::NAN, zero).sqrt();

            assert!(root.re.is_nan() && root.im.is_nan());

            let s = Complex::new(zero, T::INFINITY).sin();

            assert!(s.re.is_zero() && s.re.is_sign_negative() == zero.is_sign_negative());
            assert_eq!(s.im, T::INFINITY);
        }

        let pos_inf_nan = Complex::new(T::INFINITY, T::NAN).sqrt();

        assert_eq!(pos_inf_nan.re, T::INFINITY);
        assert!(pos_inf_nan.im.is_nan());

        let neg_inf_nan = Complex::new(T::NEG_INFINITY, T::NAN).sqrt();

        assert!(neg_inf_nan.re.is_nan());
        assert!(neg_inf_nan.im.is_infinite());

        let huge = T::MAX.sqrt();

        for z in [Complex::new(huge, T::NAN), Complex::new(T::NAN, huge)] {
            let th = z.atanh();

            assert!(th.re.is_nan() && th.im.is_nan());

            let tn = z.atan();

            assert!(tn.re.is_nan() && tn.im.is_nan());
        }

        let one_nan = Complex::<T>::ONE.powf(T::NAN);

        assert!(one_nan.re.is_nan() && one_nan.im.is_nan());

        let zero_nan = Complex::<T>::ZERO.powf(T::NAN);

        assert!(zero_nan.re.is_nan() && zero_nan.im.is_nan());

        for bad_exp in [
            Complex::new(T::ONE, T::NAN),
            Complex::new(T::ONE, T::INFINITY),
            Complex::new(T::ONE, T::NEG_INFINITY),
        ] {
            let p = Complex::<T>::ZERO.powc(bad_exp);
            assert!(p.re.is_nan() && p.im.is_nan());
        }
    }

    check::<f32>();
    check::<f64>();
}

#[test]
fn diagonal_infinities_subnormal_powers_periodic_expm1_and_schwarz_symmetry() {
    fn same_bits<T: Float>(a: Complex<T>, b: Complex<T>) -> bool {
        let eq =
            |x: T, y: T| (x.is_nan() && y.is_nan()) || x.to_f64().to_bits() == y.to_f64().to_bits();
        eq(a.re, b.re) && eq(a.im, b.im)
    }

    fn check_generic<T: Float>() {
        for sx in [T::INFINITY, T::NEG_INFINITY] {
            for sy in [T::INFINITY, T::NEG_INFINITY] {
                let diag = Complex::new(sx, sy);
                let q = diag.powf(T::from_f64(0.25));

                assert!(q.re.is_infinite() && q.im.is_infinite() && !q.is_nan());
                assert_eq!(q, diag.powc(Complex::from(T::from_f64(0.25))));

                let inv_sqrt = diag.powf(T::from_f64(-0.5));

                assert!(same_bits(inv_sqrt, diag.sqrt().recip()));
            }
        }

        // Schwarz reflection f(conj(z)) == conj(f(z)) including signed zeros.
        for z in [
            Complex::new(T::ONE, -T::ZERO),
            Complex::new(T::from_f64(-2.0), -T::ZERO),
            Complex::new(T::from_f64(2.0), -T::ZERO),
            Complex::new(T::ZERO, T::from_f64(2.0)),
            Complex::new(-T::ZERO, -T::ZERO),
            Complex::new(T::ZERO, -T::ZERO),
            Complex::new(T::NEG_INFINITY, T::from_f64(-16.0)),
        ] {
            assert!(same_bits((z * z).conj(), z.conj() * z.conj()));
            assert!(same_bits(z.powi(3).conj(), z.conj().powi(3)));
            assert!(same_bits((-z).powi(3), -z.powi(3)));
            assert!(same_bits(z.powi(-2).conj(), z.conj().powi(-2)));

            for p in [0.25, -0.25, 2.5] {
                let p = T::from_f64(p);
                assert!(same_bits(z.powf(p).conj(), z.conj().powf(p)));
            }
        }
    }

    check_generic::<f32>();
    check_generic::<f64>();

    // Periodic 2kπ lobes of exp_m1 where cos(y) rounds to 1:
    // for y = f64::consts::TAU, cos(y) - 1 = -2.999519565323715e-32.
    let tau = std::f64::consts::TAU;
    let e_tau = C::new(1e-20, tau).exp_m1();

    assert!(
        e_tau
            .re
            .to_bits()
            .abs_diff(9.999999999970005e-21_f64.to_bits())
            <= 1
    );

    let e_shifted = C::new(1e-20, tau + 1e-10).exp_m1();

    assert!(
        e_shifted
            .re
            .to_bits()
            .abs_diff(5.00002366550427e-21_f64.to_bits())
            <= 2
    );

    // Complex<f32>::powc matches widened double-precision powc.
    let z32 = Complex::new(-1.0942211e20_f32, -4.5534654e-13);
    let w32 = Complex::new(2.0869372_f32, -5.5431004);
    let got32 = z32.powc(w32);
    let ref32 = C::new(z32.re as f64, z32.im as f64)
        .powc(C::new(w32.re as f64, w32.im as f64))
        .map(|v| v as f32);

    assert!(got32.re.to_bits().abs_diff(ref32.re.to_bits()) <= 1);
    assert!(got32.im.to_bits().abs_diff(ref32.im.to_bits()) <= 1);

    // Subnormal off-axis powf and large-phase exp2 against 160-digit references.
    let sub_pow = C::new(-1e-315, 1e-315).powf(0.25);

    assert!(
        sub_pow
            .re
            .to_bits()
            .abs_diff(1.6124086933163156e-79_f64.to_bits())
            <= 2
    );
    assert!(
        sub_pow
            .im
            .to_bits()
            .abs_diff(1.0773770444693322e-79_f64.to_bits())
            <= 2
    );

    let big_exp2 = C::new(1.0, 67_108_863.0).exp2();

    assert!(
        big_exp2
            .re
            .to_bits()
            .abs_diff(1.3526705118337852_f64.to_bits())
            <= 2
    );
    assert!(
        big_exp2
            .im
            .to_bits()
            .abs_diff(1.4731878652824038_f64.to_bits())
            <= 2
    );
}

#[test]
fn integer_turns_do_not_change_the_phase_of_a_complex_power() {
    let base = C::new(-1., 0.);
    let power = C::new(2_f64.powi(53), 1.);
    let expected = C::from((-PI).exp());
    let actual = base.powc(power);
    assert!(
        (actual - expected).norm() <= 4. * f64::EPSILON * expected.norm(),
        "{actual:?}"
    );
}

#[test]
fn complex_powers_preserve_quarter_turns_and_nearby_offsets() {
    let n = 2_f64.powi(53);
    let exponent = C::new(n, 1.);

    for sign in [-1., 1.] {
        let radius = (-sign * PI).exp();
        let on_cut = C::new(-1., sign * 0.);
        close(on_cut.powc(exponent), C::from(radius), 4. * f64::EPSILON);

        let imaginary = C::new(0., sign);
        close(
            imaginary.powc(exponent),
            C::from((-sign * FRAC_PI_2).exp()),
            4. * f64::EPSILON,
        );

        // atan(1/n) rounds to 1/n. The small offset becomes a full radian.
        let near_cut = C::new(-1., sign / n);
        close(
            near_cut.powc(exponent),
            C::cis(-sign) * radius,
            8. * f64::EPSILON,
        );
    }

    let half_turn = C::new(-1., 0.).powc(C::new(0.5, -230.));
    assert_eq!(half_turn, C::new(0., f64::INFINITY));
}

#[test]
fn off_axis_powers_retain_phase_for_large_real_parts() {
    // 110-digit references from repeated squaring of the exact binary inputs
    // followed by the remaining fractional and imaginary powers.
    let z = C::new(0.6, 0.8);
    let n = 2_f64.powi(53);
    let fractional = 2_f64.powi(50) + 0.5;
    let tol = 8. * f64::EPSILON;

    close(
        z.powc(C::new(n, 1.)),
        C::new(0.24962134343662376, 0.4137452848869788),
        tol,
    );
    close(
        z.powc(C::new(-n, 1.)),
        C::new(0.16732619042391578, -0.27734175841246833),
        tol,
    );
    close(
        z.powc(C::new(fractional, 1.)),
        C::new(-0.22640168661270002, 0.3365770483685101),
        tol,
    );
    close(
        z.powf(fractional),
        C::new(-0.5722671993311859, 0.8507534007840726),
        tol,
    );
}

#[test]
fn base_two_powers_share_phase_reduction_with_exp2() {
    let exponent = C::new(0., 2_f64.powi(100));

    assert_eq!(C::from(2.).powc(exponent), exponent.exp2());
}

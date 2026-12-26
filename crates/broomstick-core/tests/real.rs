//! Integration tests for real scalar traits, `Scaled`, and elementary functions.

use core::num::FpCategory;

use broomstick_core::{Elementary, Float, Scaled};

#[test]
fn real_constants_rounding_classification_and_euclidean_operations() {
    fn check<T: Float>() {
        let x = T::from_f64;

        assert_eq!(T::PI, x(core::f64::consts::PI));
        assert_eq!(T::TAU, T::PI + T::PI);
        assert_eq!(T::FRAC_PI_2.to_degrees(), x(90.0));
        assert_eq!(x(180.0).to_radians(), T::PI);
        assert_eq!(T::E, x(core::f64::consts::E));
        assert_eq!(T::LN_2, x(core::f64::consts::LN_2));
        assert_eq!(T::MIN, -T::MAX);
        assert_eq!(T::NEG_INFINITY, -T::INFINITY);

        assert_eq!(T::NAN.classify(), FpCategory::Nan);
        assert_eq!(T::INFINITY.classify(), FpCategory::Infinite);
        assert_eq!(T::ZERO.classify(), FpCategory::Zero);
        assert_eq!(
            T::MIN_POSITIVE.previous_float().classify(),
            FpCategory::Subnormal
        );
        assert!(T::MIN_POSITIVE.is_normal());
        assert!(!T::ZERO.is_normal());

        assert_eq!(x(-2.5).floor(), x(-3.0));
        assert_eq!(x(-2.5).ceil(), x(-2.0));
        assert_eq!(x(-2.5).round(), x(-3.0));
        assert_eq!(x(-2.5).round_ties_even(), x(-2.0));
        assert_eq!(x(-2.5).trunc(), x(-2.0));
        assert_eq!(x(-2.5).fract(), x(-0.5));

        assert_eq!(x(-7.0).div_euclid(x(3.0)), x(-3.0));
        assert_eq!(x(-7.0).rem_euclid(x(3.0)), x(2.0));
        assert_eq!(x(-2.5).clamp(-T::ONE, T::ONE), -T::ONE);
        assert!(T::NAN.clamp(-T::ONE, T::ONE).is_nan());
    }

    check::<f32>();
    check::<f64>();
}

#[test]
fn half_turns_preserve_exact_axes_and_the_distance_to_a_pole() {
    fn check<T: Float>() {
        let x = T::from_f64;

        for integer in [T::ZERO, T::ONE, x(2.0), x(3.0), T::MAX] {
            assert_eq!(integer.sin_pi(), T::ZERO);
            assert!(integer.sin_pi().is_sign_positive());
            assert_eq!((-integer).sin_pi(), T::ZERO);
            assert!((-integer).sin_pi().is_sign_negative());
        }

        // IEEE 754-2019 tanPi: +0 for positive even / negative odd integers,
        // -0 for positive odd / negative even integers.
        for even in [T::ZERO, x(2.0), T::MAX] {
            assert_eq!(even.tan_pi(), T::ZERO);
            assert!(even.tan_pi().is_sign_positive());
            assert_eq!((-even).tan_pi(), T::ZERO);
            assert!((-even).tan_pi().is_sign_negative());
        }

        for odd in [T::ONE, x(3.0), x(12345.0)] {
            assert_eq!(odd.tan_pi(), T::ZERO);
            assert!(odd.tan_pi().is_sign_negative());
            assert_eq!((-odd).tan_pi(), T::ZERO);
            assert!((-odd).tan_pi().is_sign_positive());
        }

        assert_eq!(T::MAX.cos_pi(), T::ONE);
        assert_eq!(x(12345.0).cos_pi(), -T::ONE);

        let half = x(0.5);

        assert_eq!(half.sin_pi(), T::ONE);
        assert_eq!(x(1.5).sin_pi(), -T::ONE);
        assert_eq!(x(-1.5).cos_pi(), T::ZERO);
        assert_eq!(half.tan_pi(), T::INFINITY);
        assert_eq!(x(-0.5).tan_pi(), T::NEG_INFINITY);
        assert_eq!(x(1.5).tan_pi(), T::NEG_INFINITY);
        assert_eq!(x(-1.5).tan_pi(), T::INFINITY);

        assert_eq!(x(0.75).tan_pi(), -T::ONE);
        assert_eq!(x(-1.25).tan_pi(), -T::ONE);
        assert_eq!(x(0.25).cos_pi(), T::FRAC_1_SQRT_2);

        for t in [half.previous_float(), half.next_float()] {
            let distance = T::PI * (half - t);
            assert!((t.tan_pi() * distance - T::ONE).abs() <= x(2.0) * T::EPSILON);
        }

        for t in [T::INFINITY, T::NEG_INFINITY, T::NAN] {
            assert!(t.sin_pi().is_nan() && t.cos_pi().is_nan() && t.tan_pi().is_nan());
        }
    }

    check::<f32>();
    check::<f64>();

    assert_eq!(4_503_599_627_370_495.5_f64.sin_pi(), -1.0);
    assert_eq!(8_388_607.5_f32.sin_pi(), -1.0);
}

#[test]
fn real_methods_match_the_primitive_in_both_precisions() {
    #[cfg(not(feature = "std"))]
    fn assert_close<T: Float>(actual: T, expected: T, label: &str) {
        let diff = (actual.to_f64() - expected.to_f64()).abs();
        let tol = 8.0 * T::EPSILON.to_f64() * expected.to_f64().abs().max(1.0);

        assert!(
            diff <= tol,
            "{label}: {actual:?} vs {expected:?} (diff {diff})"
        );
    }

    macro_rules! check_val {
        ($ty:ty, $actual:expr, $expected:expr, $label:expr) => {{
            #[cfg(feature = "std")]
            assert_eq!($actual, $expected, "{}", $label);
            #[cfg(not(feature = "std"))]
            assert_close::<$ty>($actual, $expected, $label);
        }};
    }

    macro_rules! check {
        ($ty:ty, $($method:ident),+) => {{
            let x: $ty = 0.75;

            $(
                check_val!($ty, <$ty as Elementary>::$method(x), x.$method(), stringify!($method));
            )+

            let (s_a, c_a) = <$ty as Elementary>::sin_cos(x);
            let (s_e, c_e) = x.sin_cos();
            check_val!($ty, s_a, s_e, "sin_cos.0");
            check_val!($ty, c_a, c_e, "sin_cos.1");

            check_val!($ty, <$ty as Elementary>::acosh(2.0), (2.0 as $ty).acosh(), "acosh");
            check_val!($ty, <$ty as Elementary>::powi(x, -3), x.powi(-3), "powi");
            check_val!($ty, <$ty as Elementary>::powf(x, 0.25), x.powf(0.25), "powf");
            check_val!($ty, <$ty as Elementary>::log(x, 3.0), x.log(3.0), "log");
            let em1_diff = (<$ty as Elementary>::exp_m1(x).to_f64() - x.exp_m1().to_f64()).abs();
            assert!(
                em1_diff <= 2.0 * <$ty as Float>::EPSILON.to_f64() * x.exp_m1().to_f64().abs().max(1.0),
                "exp_m1: {:?} vs {:?}",
                <$ty as Elementary>::exp_m1(x),
                x.exp_m1()
            );

            check_val!($ty, <$ty as Float>::atan2(x, -x), x.atan2(-x), "atan2");
            assert_eq!(<$ty as Float>::next_float(x), x.next_up());
            assert_eq!(<$ty as Float>::previous_float(x), x.next_down());

            assert!(<$ty as Elementary>::acos(1.5).is_nan());
            assert!(<$ty as Elementary>::atanh(1.0).is_infinite());
        }};
    }

    macro_rules! check_precision {
        ($ty:ty) => {
            check!(
                $ty, sin, cos, tan, asin, acos, atan, sinh, cosh, tanh, asinh, atanh, recip, exp,
                exp2, ln, ln_1p, log2, log10, sqrt, cbrt
            );
        };
    }

    check_precision!(f32);
    check_precision!(f64);
}

#[test]
fn scaled_magnitudes_preserve_ieee_order_outside_the_float_range() {
    fn check<F: Float>() {
        let zero = Scaled::new(F::ZERO);
        let one = Scaled::new(F::ONE);
        let tiny = Scaled::new(F::MIN_POSITIVE).product(Scaled::new(F::MIN_POSITIVE));
        let max = Scaled::new(F::MAX);
        let huge = max.product(max);
        let inf = Scaled::new(F::INFINITY);
        let nan = Scaled::new(F::from_f64(f64::NAN));

        assert_eq!(tiny.rounded(), F::ZERO);
        assert_eq!(huge.rounded(), F::INFINITY);

        let ordered = [zero, tiny, one, max, huge, inf];

        for (i, &left) in ordered.iter().enumerate() {
            assert!(!nan.abs_greater_than(left));
            assert!(!left.abs_greater_than(nan));

            for (j, &right) in ordered.iter().enumerate() {
                assert_eq!(left.negative().abs_greater_than(right), i > j);
                assert_eq!(left.abs_greater_than(right.negative()), i > j);
            }
        }

        assert!(!nan.abs_greater_than(nan));
    }

    check::<f32>();
    check::<f64>();
}

#[test]
fn rescaling_by_equal_value_and_divisor_preserves_the_factor() {
    use broomstick_core::checked::{Underflow, rescale};

    for i in 1..=100 {
        let x = i as f64;

        assert_eq!(rescale(x, f64::MAX, x, Underflow::Allow), Ok(f64::MAX));
        assert_eq!(
            rescale(x as f32, f32::MAX, x as f32, Underflow::Allow),
            Ok(f32::MAX)
        );
    }

    assert_eq!(rescale(3f64, f64::MAX, 3., Underflow::Allow), Ok(f64::MAX));
    assert_eq!(
        rescale(-3f64, f64::MAX, 3., Underflow::Allow),
        Ok(-f64::MAX)
    );
}

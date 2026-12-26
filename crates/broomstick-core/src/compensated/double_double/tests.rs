use super::{DD_FRAC_PI_2, DD_LN_2, DD_PI, DoubleDouble as D};
use crate::compensated::{two_prod, two_sum};
#[cfg(not(feature = "std"))]
use std::format;

#[test]
fn constant_scaling_preserves_both_words() {
    const VALUE: D = D::new(1.0, f64::EPSILON / 4.0).shifted(2).halved();
    const WORDS: (f64, f64) = (VALUE.rounded(), VALUE.lo());

    assert_eq!(WORDS, (2.0, f64::EPSILON / 2.0));
}

#[test]
fn transforms_recover_the_discarded_bits() {
    let tiny = f64::EPSILON / 4.0;

    assert_eq!(two_sum(1.0, tiny), (1.0, tiny));
    assert_eq!(two_sum(tiny, 1.0), (1.0, tiny));

    let e = f64::EPSILON;

    assert_eq!(two_prod(1.0 + e, 1.0 - e), (1.0, -e * e));
}

#[test]
fn exceptional_results_follow_the_leading_word() {
    let max = D::from(f64::MAX);
    let one = D::from(1.);
    let zero = D::from(0.);

    for (result, expected) in [
        (max + max, f64::INFINITY),
        (-max * max, f64::NEG_INFINITY),
        (one / -zero, f64::NEG_INFINITY),
        (-zero / one, -0.),
        (zero / -one, -0.),
        (one / D::from(f64::NEG_INFINITY), -0.),
        (max.shifted(1), f64::INFINITY),
        (D::product_sum(max, max, one, one), f64::INFINITY),
    ] {
        assert_eq!(result.rounded().to_bits(), expected.to_bits());
        assert_eq!(result.lo(), 0.);
    }

    for result in [
        zero / D::from(0.),
        zero * D::from(f64::INFINITY),
        D::from(f64::INFINITY) + D::from(f64::NEG_INFINITY),
    ] {
        assert!(result.rounded().is_nan());
        assert_eq!(result.lo(), 0.);
    }
}

#[test]
fn arithmetic_preserves_low_parts_across_operations() {
    let one = D::from(1.0);
    let tiny = f64::EPSILON / 4.0;
    let factor = one + D::from(tiny);

    assert_eq!((factor - one).rounded(), tiny);
    assert_eq!((factor * factor - one).rounded(), 2.0 * tiny);
    assert_eq!((one / factor - one).rounded(), -tiny);

    // Accurate addition retains both low words across full high-word cancellation.
    let a = D::new(1.0e16, 1.0);
    let b = D::new(-1.0e16, 1.0e-16);
    let sum = a + b;

    assert_eq!(sum.rounded(), 1.0);
    assert_eq!(sum.lo(), 1.0e-16);
}

#[test]
fn assign_ops_ordering_abs_and_real_field_traits() {
    use crate::{One, Real, Zero};

    fn midpoint<R: Real>(a: R, b: R) -> R {
        (a + b) / (R::ONE + R::ONE)
    }

    let zero = D::ZERO;
    let one = D::ONE;
    let eps = f64::EPSILON / 4.0;
    let slightly_more = one + D::from(eps);
    let slightly_less = one - D::from(eps);

    assert!(zero.is_zero());
    assert!(D::default().is_zero());
    assert!(one.is_one());
    assert!(!slightly_more.is_one());
    assert_eq!(zero, D::from(-0.0));

    assert!(slightly_less < one);
    assert!(one < slightly_more);
    assert!(D::from(f64::NEG_INFINITY) < -slightly_more);
    assert!(slightly_more < D::from(f64::INFINITY));
    assert!(D::from(f64::NAN).partial_cmp(&one).is_none());
    assert!(D::new(1.0, f64::NAN).partial_cmp(&D::from(2.0)).is_none());
    assert_ne!(D::from(f64::NAN), D::from(f64::NAN));

    // abs negates both words together for negative numbers.
    assert_eq!((-slightly_less).abs(), slightly_less);
    assert_eq!((-slightly_more).abs(), slightly_more);
    assert_eq!(D::from(-0.0).abs().rounded().to_bits(), 0);
    assert_eq!(D::from(f64::NEG_INFINITY).abs(), D::from(f64::INFINITY));
    assert!(D::from(-f64::NAN).abs().rounded().is_nan());

    let mut acc = one;

    acc += D::from(eps);
    assert_eq!(acc, slightly_more);
    acc -= D::from(eps);
    assert_eq!(acc, one);
    acc *= D::from(3.0);
    assert_eq!(acc, D::from(3.0));
    acc /= D::from(3.0);
    assert_eq!(acc, one);

    // DoubleDouble satisfies Real (and Field/Scalar).
    assert_eq!(midpoint(slightly_less, slightly_more), one);
}

#[test]
fn sqrt_keeps_double_double_precision_across_range() {
    use crate::{One, Zero};

    let two = D::from(2.0);
    let root2 = two.sqrt();

    assert!((root2 * root2 - two).abs() <= D::from(1e-31));

    let perturbed = D::ONE + D::from(f64::EPSILON / 4.0);
    let r = perturbed.sqrt();

    assert!((r * r - perturbed).abs() <= D::from(1e-31));

    // Extreme exponents (MAX, MIN_POSITIVE, smallest subnormal, 3 * subnormal).
    let max_root = D::from(f64::MAX).sqrt();

    assert!(
        ((max_root.shifted(-100) * max_root.shifted(-100)) - D::from(f64::MAX).shifted(-200)).abs()
            <= D::from(f64::MAX).shifted(-200) * D::from(1e-30)
    );

    let min_root = D::from(f64::MIN_POSITIVE).sqrt();

    assert_eq!(min_root, D::from(f64::MIN_POSITIVE.sqrt()));

    let tiny = f64::from_bits(1);

    assert_eq!(D::from(tiny).sqrt(), D::from(tiny.sqrt()));

    let three_tiny = D::from(3.0 * tiny);
    let three_tiny_root = three_tiny.sqrt();

    assert!(
        ((three_tiny_root.shifted(550) * three_tiny_root.shifted(550)) - three_tiny.shifted(1100))
            .abs()
            <= three_tiny.shifted(1100) * D::from(1e-30)
    );

    // Exceptional inputs and signed zeros.
    assert_eq!(D::ZERO.sqrt().rounded().to_bits(), 0);
    assert_eq!(
        D::from(-0.0).sqrt().rounded().to_bits(),
        (-0.0_f64).to_bits()
    );
    assert_eq!(D::from(f64::INFINITY).sqrt(), D::from(f64::INFINITY));
    assert!(D::from(-1.0).sqrt().rounded().is_nan());
    assert!(D::from(f64::NAN).sqrt().rounded().is_nan());
}

#[test]
fn elementary_methods_achieve_double_double_accuracy() {
    use crate::One;

    // exp & ln round-trip and exact identities (~105 bits = ~3e-32).
    let e = D::ONE.exp();
    let e_ref = D::new(core::f64::consts::E, 1.445_646_891_729_250_2e-16);

    assert!((e - e_ref).abs() <= D::from(2e-31));
    assert!((e.ln() - D::ONE).abs() <= D::from(2e-31));
    assert!((D::from(2.0).ln() - DD_LN_2).abs() <= D::from(2e-31));

    for x in [-50.0, -3.7, -0.01, -1e-20, 1e-20, 0.25, 1.5, 10.0, 200.0] {
        let dx = D::from(x);
        let round = dx.exp().ln();
        let tol = D::from(1e-30) * D::from(x.abs().max(1.0));

        assert!((round - dx).abs() <= tol, "exp/ln mismatch at x={x}");
    }

    // ln_1p & exp_m1 near zero preserve full 105-bit relative accuracy.
    let tiny = D::from(1.0e-18);

    assert!((tiny.exp_m1().ln_1p() - tiny).abs() <= D::from(1e-48));
    assert!(((D::ONE + tiny).ln() - tiny.ln_1p()).abs() <= D::from(1e-31));

    // sin_cos Pythagorean identity and known values.
    for angle in [
        D::from(0.0),
        D::from(0.5),
        D::from(-2.3),
        DD_FRAC_PI_2,
        DD_PI,
        D::from(100.0),
        D::from(1.0e9),
    ] {
        let (s, c) = angle.sin_cos();

        assert!(
            (s * s + c * c - D::ONE).abs() <= D::from(5e-31),
            "sin^2+cos^2 failed at {angle}"
        );
    }

    let (s_pi2, c_pi2) = DD_FRAC_PI_2.sin_cos();

    assert!((s_pi2 - D::ONE).abs() <= D::from(2e-31));
    assert!(c_pi2.abs() <= D::from(2e-31));

    // atan identities: 4 * atan(1) == pi, 16*atan(1/5) - 4*atan(1/239) == pi (Machin).
    let pi_from_1 = D::ONE.atan().shifted(2);
    let machin =
        (D::ONE / D::from(5.0)).atan().shifted(4) - (D::ONE / D::from(239.0)).atan().shifted(2);

    assert!((pi_from_1 - DD_PI).abs() <= D::from(5e-31));
    assert!((machin - DD_PI).abs() <= D::from(5e-31));
    assert!(
        (D::from(3.0).atan() + (D::ONE / D::from(3.0)).atan() - DD_FRAC_PI_2).abs()
            <= D::from(5e-31)
    );

    // hypot across normal and extreme exponents.
    let h = D::from(3.0).hypot(D::from(4.0));

    assert!((h - D::from(5.0)).abs() <= D::from(1e-31));

    let big = D::from(1.0e300);
    let h_big = big.hypot(big);
    let sqrt2 = D::from(2.0).sqrt();

    assert!((h_big - big * sqrt2).abs() <= big * D::from(5e-31));
    assert_eq!(
        D::from(f64::INFINITY).hypot(D::from(f64::NAN)),
        D::from(f64::INFINITY)
    );

    // powi across positive, negative, zero, and extreme exponents.
    let p = (D::ONE + D::from(1.0e-10)).powi(10);
    let p_inv = (D::ONE + D::from(1.0e-10)).powi(-10);

    assert!((p * p_inv - D::ONE).abs() <= D::from(5e-31));
    assert_eq!(D::from(f64::NAN).powi(0), D::ONE);
    assert_eq!(D::from(2.0).powi(-1025), D::from(scale_pow2(1.0, -1025)));
}

#[test]
fn subnormal_sin_exp_m1_and_ln_1p_preserve_low_bits() {
    for bits in [1_u64, 7, 17, 0x0000_0000_0001_2345] {
        for sign in [0_u64, 1_u64 << 63] {
            let x = f64::from_bits(bits | sign);
            let dd = D::from(x);

            assert_eq!(dd.sin().rounded().to_bits(), x.to_bits());
            assert_eq!(dd.cos().rounded().to_bits(), 1.0_f64.to_bits());
            assert_eq!(dd.exp_m1().rounded().to_bits(), x.to_bits());
            assert_eq!(dd.ln_1p().rounded().to_bits(), x.to_bits());
        }
    }
}

#[test]
fn display_and_exp_formatting_preserve_low_word() {
    use crate::One;

    assert_eq!(format!("{}", D::from(0.0)), "0");
    assert_eq!(format!("{}", D::from(-0.0)), "-0");
    assert_eq!(format!("{}", D::from(1.5)), "1.5");
    assert_eq!(format!("{}", D::from(-42.0)), "-42");
    assert_eq!(format!("{}", D::ONE / D::from(10.0)), "0.1");
    assert_eq!(
        format!("{}", D::ONE / D::from(3.0)),
        "0.3333333333333333333333333333333"
    );
    assert_eq!(
        format!("{}", D::from(2.0).sqrt()),
        "1.41421356237309504880168872421"
    );
    assert_eq!(
        format!("{:.30}", D::from(2.0).sqrt()),
        "1.414213562373095048801688724210"
    );
    assert_eq!(
        format!("{}", D::ONE + D::from(1e-25)),
        "1.0000000000000000000000001"
    );
    assert_eq!(format!("{:.2}", D::from(0.006)), "0.01");
    assert_eq!(format!("{:.2}", D::from(9.999)), "10.00");
    assert_eq!(format!("{:.4e}", D::from(2.0).sqrt()), "1.4142e0");
    assert_eq!(format!("{:.4E}", -D::from(2.0).sqrt()), "-1.4142E0");
    assert_eq!(format!("{}", D::from(f64::INFINITY)), "inf");
    assert_eq!(format!("{}", D::from(f64::NAN)), "NaN");
    // Extreme values format cleanly in scientific notation without panicking.
    assert!(format!("{}", D::from(f64::MAX)).starts_with("1.7976931348623157"));
    assert!(format!("{}", D::from(f64::MAX)).ends_with("e308"));
    assert!(format!("{}", D::from(f64::from_bits(1))).ends_with("e-324"));
}

#[cfg(feature = "serde")]
#[test]
fn double_double_serde_roundtrip_preserves_both_words() {
    // Short exact decimals round-trip bit-for-bit through JSON.
    for value in [
        D::from(0.0),
        D::from(-0.0),
        D::new(1.5, 0.0),
        D::new(-42.5, 0.125),
    ] {
        let json = serde_json::to_string(&value).unwrap();
        let back: D = serde_json::from_str(&json).unwrap();

        assert_eq!(back.rounded().to_bits(), value.rounded().to_bits());
        assert_eq!(back.lo().to_bits(), value.lo().to_bits());
    }

    // General values round-trip within serde_json's decimal float parser precision.
    for value in [
        D::from(2.0).sqrt(),
        D::new(1.0, f64::EPSILON / 4.0),
        D::new(-1e200, 1e180),
        D::from(f64::from_bits(1)),
    ] {
        let json = serde_json::to_string(&value).unwrap();
        let back: D = serde_json::from_str(&json).unwrap();

        assert!(back.rounded().to_bits().abs_diff(value.rounded().to_bits()) <= 2);
        assert!(back.lo().to_bits().abs_diff(value.lo().to_bits()) <= 2);
    }
}

use crate::scaled::scale_pow2;

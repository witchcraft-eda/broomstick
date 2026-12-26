//! Integration tests for `DoubleDouble` and polynomial arithmetic invariants.

use broomstick_core::compensated::DoubleDouble;
use broomstick_core::poly::{
    RealRoots, compensated_horner, cubic_roots, horner, horner_with_deriv, quadratic_roots,
};
use broomstick_core::{One, Zero};

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn unit(&mut self) -> f64 {
        // Uniform in (-1, 1).
        let bits = (self.next_u64() >> 11) as f64 * (1.0 / (1_u64 << 53) as f64);
        2.0 * bits - 1.0
    }
}

fn poly_condition(coeffs: &[f64], x: f64) -> f64 {
    let ax = x.abs();
    let mut acc = 0.0;

    for &c in coeffs.iter().rev() {
        acc = acc * ax + c.abs();
    }

    acc
}

#[test]
fn double_double_field_identities_hold_to_quad_like_precision() {
    let mut rng = Rng(0x1122_3344_5566_7788);

    for _ in 0..200 {
        let a = DoubleDouble::from(rng.unit() * 100.0) + DoubleDouble::from(rng.unit() * 1e-16);
        let b =
            DoubleDouble::from(rng.unit() * 100.0 + 0.5) + DoubleDouble::from(rng.unit() * 1e-16);

        let roundtrip_add = (a + b) - b;
        let add_err = (roundtrip_add - a).abs().rounded();
        let add_scale = (a.abs() + b.abs()).rounded().max(1.0);

        assert!(add_err <= 1e-29 * add_scale, "add_err={add_err:e}");

        let roundtrip_mul = (a * b) / b;
        let mul_err = (roundtrip_mul - a).abs().rounded();

        assert!(
            mul_err <= 1e-29 * a.abs().rounded().max(1.0),
            "mul_err={mul_err:e}"
        );

        let pos = a.abs() + DoubleDouble::from(1e-6);
        let root = pos.sqrt();
        let sq_err = (root * root - pos).abs().rounded();

        assert!(sq_err <= 1e-29 * pos.rounded(), "sq_err={sq_err:e}");
    }
}

#[test]
fn quadratic_and_cubic_roots_are_sorted_and_satisfy_backward_error_bounds() {
    let mut rng = Rng(0xA5A5_5A5A_1234_5678);

    for _ in 0..300 {
        let scale = 10.0_f64.powi((rng.next_u64() % 41) as i32 - 20);
        let a = (rng.unit() * 2.0) * scale;
        let b = (rng.unit() * 2.0) * scale;
        let c = (rng.unit() * 2.0) * scale;
        let d = (rng.unit() * 2.0) * scale;

        if a == 0.0 {
            continue;
        }

        let q_roots: Vec<f64> = quadratic_roots(a, b, c).into_iter().collect();

        for w in q_roots.windows(2) {
            assert!(
                w[0] < w[1],
                "quadratic roots not strictly sorted: {q_roots:?}"
            );
        }

        for r in q_roots {
            assert!(r.is_finite());
            let res = compensated_horner(&[c, b, a], r).abs();
            let cond = poly_condition(&[c, b, a], r);

            assert!(
                res <= 1e-13 * cond.max(f64::MIN_POSITIVE),
                "quadratic residual {res:e} > 1e-13 * {cond:e} for ({a:e}, {b:e}, {c:e}) at {r:e}"
            );
        }

        let c_roots: Vec<f64> = cubic_roots(a, b, c, d).into_iter().collect();

        assert!(
            !c_roots.is_empty(),
            "real cubic must have at least one real root"
        );

        for w in c_roots.windows(2) {
            assert!(w[0] < w[1], "cubic roots not strictly sorted: {c_roots:?}");
        }

        for r in c_roots {
            assert!(r.is_finite());
            let res = compensated_horner(&[d, c, b, a], r).abs();
            let cond = poly_condition(&[d, c, b, a], r);

            assert!(
                res <= 1e-11 * cond.max(f64::MIN_POSITIVE),
                "cubic residual {res:e} > 1e-11 * {cond:e} for ({a:e}, {b:e}, {c:e}, {d:e}) at {r:e}"
            );
        }
    }

    // Planted well-separated real roots across wide scales.
    for exp in [-30_i32, 0, 30] {
        let s = 2.0_f64.powi(exp);
        let expected = [-3.25 * s, 0.5 * s, 4.75 * s];
        let b = -(expected[0] + expected[1] + expected[2]);
        let c = expected[0] * expected[1] + expected[1] * expected[2] + expected[2] * expected[0];
        let d = -(expected[0] * expected[1] * expected[2]);
        let found: Vec<f64> = cubic_roots(1.0, b, c, d).into_iter().collect();

        assert_eq!(found.len(), 3);

        for (got, want) in found.iter().zip(expected.iter()) {
            assert!(
                (got - want).abs() <= 1e-12 * want.abs(),
                "exp={exp}: got {got:e}, expected {want:e}"
            );
        }
    }
}

#[test]
fn double_double_nan_inf_and_subnormal_invariants() {
    let nan = DoubleDouble::from(f64::NAN);
    let inf = DoubleDouble::from(f64::INFINITY);
    let neg_inf = DoubleDouble::from(f64::NEG_INFINITY);
    let one = DoubleDouble::ONE;
    let zero = DoubleDouble::ZERO;

    // Non-finite results always maintain a zero low word.
    for val in [
        nan + one,
        one - nan,
        nan * one,
        nan / one,
        nan.sqrt(),
        inf + neg_inf,
        inf - inf,
        inf * zero,
        inf / inf,
        zero / zero,
        neg_inf.sqrt(),
        DoubleDouble::product_sum(nan, one, one, one),
        DoubleDouble::product_sum(inf, one, neg_inf, one),
        DoubleDouble::new(f64::NAN, 42.0),
        DoubleDouble::new(f64::INFINITY, -1.0),
    ] {
        assert!(val.rounded().is_nan() || val.rounded().is_infinite());
        assert_eq!(val.lo(), 0.0);
    }

    assert_eq!((inf + one).rounded(), f64::INFINITY);
    assert_eq!((inf + one).lo(), 0.0);
    assert_eq!(inf.sqrt(), inf);
    assert_eq!(neg_inf.abs(), inf);
    assert_eq!(inf.parts::<f32>(), (f32::INFINITY, 0.0));
    assert!(nan.parts::<f32>().0.is_nan());
    assert_eq!(nan.parts::<f32>().1, 0.0);

    // Subnormal inputs preserve accuracy under division, sqrt, and rescaling.
    let tiny = f64::from_bits(1);
    let sub_a = DoubleDouble::from(3.0 * tiny);
    let sub_b = DoubleDouble::from(6.0 * tiny);

    assert_eq!(sub_b / sub_a, DoubleDouble::from(2.0));
    assert_eq!((sub_a + sub_a).rounded(), 6.0 * tiny);
    assert_eq!((sub_a - sub_a), DoubleDouble::ZERO);
    assert_eq!((sub_a * sub_a), DoubleDouble::ZERO);
    assert_eq!(sub_a.shifted(600).shifted(-600), sub_a);

    let sub_pair = DoubleDouble::new(f64::MIN_POSITIVE, tiny);
    let upscaled = sub_pair.shifted(60);

    assert_eq!(upscaled.shifted(-60), sub_pair);
    assert_eq!(
        DoubleDouble::from(4.0 * tiny).sqrt(),
        DoubleDouble::from((4.0 * tiny).sqrt())
    );
}

#[test]
fn polynomial_nan_inf_and_subnormal_edge_cases() {
    let coeffs = [1.0_f64, -2.0, 3.0];

    // NaN propagation in evaluators.
    assert!(horner(&coeffs, f64::NAN).is_nan());
    assert!(compensated_horner(&coeffs, f64::NAN).is_nan());
    let (v, d) = horner_with_deriv(&coeffs, f64::NAN);
    assert!(v.is_nan() && d.is_nan());

    let nan_coeffs = [1.0_f64, f64::NAN, 1.0];
    assert!(horner(&nan_coeffs, 2.0).is_nan());
    assert!(compensated_horner(&nan_coeffs, 2.0).is_nan());

    // Overflowing evaluation returns infinity rather than NaN.
    assert_eq!(horner(&[1.0_f64, 1.0, 1.0], f64::MAX), f64::INFINITY);
    assert_eq!(
        compensated_horner(&[1.0_f64, 1.0, 1.0], f64::MAX),
        f64::INFINITY
    );
    assert_eq!(horner(&[1.0_f64, 1.0, 1.0], f64::INFINITY), f64::INFINITY);
    assert_eq!(
        compensated_horner(&[1.0_f64, 1.0, 1.0], f64::INFINITY),
        f64::INFINITY
    );

    // Non-finite coefficients in any slot yield RealRoots::None.
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(quadratic_roots(bad, 1.0, 1.0), RealRoots::None);
        assert_eq!(quadratic_roots(1.0, bad, 1.0), RealRoots::None);
        assert_eq!(quadratic_roots(1.0, 1.0, bad), RealRoots::None);

        assert_eq!(cubic_roots(bad, 1.0, 1.0, 1.0), RealRoots::None);
        assert_eq!(cubic_roots(1.0, bad, 1.0, 1.0), RealRoots::None);
        assert_eq!(cubic_roots(1.0, 1.0, bad, 1.0), RealRoots::None);
        assert_eq!(cubic_roots(1.0, 1.0, 1.0, bad), RealRoots::None);
    }

    // Degenerate zero & constant cubics.
    assert_eq!(cubic_roots(0.0_f64, 0.0, 0.0, 0.0), RealRoots::None);
    assert_eq!(cubic_roots(0.0_f64, 0.0, 0.0, 5.0), RealRoots::None);
    assert_eq!(cubic_roots(0.0_f64, 0.0, 2.0, -8.0), RealRoots::One(4.0));

    // Subnormal-scaled quadratic: tiny * (x - 2)(x - 3) = tiny * (x^2 - 5x + 6).
    let tiny = f64::from_bits(1);

    assert_eq!(
        quadratic_roots(tiny, -5.0 * tiny, 6.0 * tiny),
        RealRoots::Two(2.0, 3.0)
    );

    // Quadratic with one subnormal root and one unit root: (x - r)(x - 1) = x^2 - (1 + r)x + r.
    let sub_root = f64::from_bits(16);
    let RealRoots::Two(r0, r1) = quadratic_roots(1.0_f64, -(1.0 + sub_root), sub_root) else {
        panic!("expected two roots for subnormal-root quadratic");
    };

    assert_eq!(r0, sub_root);
    assert_eq!(r1, 1.0);

    // Subnormal-scaled cubic: tiny * (x + 1)(x - 2)(x - 3) = tiny * (x^3 - 4x^2 + x + 6).
    let RealRoots::Three(c0, c1, c2) = cubic_roots(tiny, -4.0 * tiny, tiny, 6.0 * tiny) else {
        panic!("expected three roots for subnormal-scaled cubic");
    };

    assert!((c0 - (-1.0)).abs() <= 1e-13);
    assert!((c1 - 2.0).abs() <= 1e-13);
    assert!((c2 - 3.0).abs() <= 1e-13);
}

#[cfg(feature = "serde")]
#[test]
fn double_double_and_scaled_serde_roundtrip_invariants() {
    use broomstick_core::Scaled;

    let third = DoubleDouble::ONE / DoubleDouble::from(3.0);
    let sqrt2 = DoubleDouble::from(2.0).sqrt();
    let perturbed = DoubleDouble::ONE + DoubleDouble::from(1e-25);

    for value in [third, sqrt2, perturbed, -sqrt2, DoubleDouble::ZERO] {
        let json = serde_json::to_string(&value).unwrap();
        let back: DoubleDouble = serde_json::from_str(&json).unwrap();

        assert!(back.rounded().to_bits().abs_diff(value.rounded().to_bits()) <= 2);
        assert!(back.lo().to_bits().abs_diff(value.lo().to_bits()) <= 2);
    }

    let third_back: DoubleDouble =
        serde_json::from_str(&serde_json::to_string(&third).unwrap()).unwrap();

    assert!(
        (third_back * DoubleDouble::from(3.0) - DoubleDouble::ONE).abs()
            <= DoubleDouble::from(1e-30)
    );

    // Extended-range Scaled<f64> and Scaled<f32> survive serialization without overflowing.
    let max_sq_64 = Scaled::new(f64::MAX) * Scaled::new(f64::MAX);
    let min_sq_64 = Scaled::new(f64::MIN_POSITIVE) * Scaled::new(f64::MIN_POSITIVE);

    for value in [max_sq_64, -max_sq_64, min_sq_64] {
        let json = serde_json::to_string(&value).unwrap();
        let back: Scaled<f64> = serde_json::from_str(&json).unwrap();

        assert!((1.0..2.0).contains(&back.into_parts().0.abs()));
        assert!((back.ratio(value) - 1.0).abs() <= f64::EPSILON);
    }

    let neg_zero = Scaled::new(-0.0_f64);
    let neg_zero_back: Scaled<f64> =
        serde_json::from_str(&serde_json::to_string(&neg_zero).unwrap()).unwrap();

    assert_eq!(neg_zero_back.into_parts().0.to_bits(), (-0.0_f64).to_bits());
    assert_eq!(neg_zero_back.into_parts().1, 0);

    let max_sq_back: Scaled<f64> =
        serde_json::from_str(&serde_json::to_string(&max_sq_64).unwrap()).unwrap();

    assert!((max_sq_back.sqrt().ratio(Scaled::new(f64::MAX)) - 1.0).abs() <= f64::EPSILON);

    let max_sq_32 = Scaled::new(f32::MAX) * Scaled::new(f32::MAX);
    let back_32: Scaled<f32> =
        serde_json::from_str(&serde_json::to_string(&max_sq_32).unwrap()).unwrap();

    assert!((1.0..2.0).contains(&back_32.into_parts().0.abs()));
    assert!((back_32.sqrt().ratio(Scaled::new(f32::MAX)) - 1.0).abs() <= f32::EPSILON);

    // Deserializing unnormalized JSON restores canonical [1, 2) mantissa ordering.
    let unnorm_a: Scaled<f64> = serde_json::from_str(r#"{"fraction":8.0,"exponent":0}"#).unwrap();
    let unnorm_b: Scaled<f64> = serde_json::from_str(r#"{"fraction":0.25,"exponent":4}"#).unwrap();

    assert_eq!(unnorm_a.into_parts(), (1.0, 3));
    assert_eq!(unnorm_b.into_parts(), (1.0, 2));
    assert!(unnorm_b < unnorm_a);
}

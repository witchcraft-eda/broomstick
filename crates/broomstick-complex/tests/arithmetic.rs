//! Integration tests for compensated complex arithmetic, products, and quotients.

use broomstick_complex::Complex;
use broomstick_core::{Arithmetic, Float, Magnitude, One, Zero};
use broomstick_sum::{ProductAccumulator, sum_products};

#[test]
fn scalar_identities_and_coordinates() {
    fn check<T: Arithmetic>(value: T) {
        assert!(T::zero().is_zero());
        assert!(T::one().is_one());
        assert_eq!(value * T::ONE + T::ZERO, value);
        assert_eq!(value.conj().conj(), value);
        assert_eq!(value.scale_ratio(T::Real::MAX, T::Real::MAX), value);
    }

    check(2.0_f32);
    check(-3.0_f64);
    check(Complex::new(-2.0_f32, 3.0));
    check(Complex::new(3.0_f64, -2.0));

    assert!(i32::zero().is_zero());
    assert!(u64::one().is_one());
}

#[test]
fn division_by_an_infinite_value_agrees_with_reciprocation() {
    fn check<T: Float>() {
        for x in [T::INFINITY, T::NEG_INFINITY] {
            for y in [T::ZERO, -T::ZERO, T::ONE, -T::ONE, x, -x] {
                for z in [Complex::new(x, y), Complex::new(y, x)] {
                    let quotient = Complex::<T>::ONE / z;
                    let expected = z.recip();

                    assert_eq!(quotient, expected);
                    assert_eq!(
                        quotient.re.is_sign_negative(),
                        expected.re.is_sign_negative()
                    );
                    assert_eq!(
                        quotient.im.is_sign_negative(),
                        expected.im.is_sign_negative()
                    );
                }
            }
        }
    }

    check::<f32>();
    check::<f64>();

    let z = Complex::new(f64::INFINITY, 1.0);

    assert_eq!(1.0_f64 / z, z.recip());
    assert_eq!(Complex::new(3.0, -4.0) / z, Complex::<f64>::ZERO);
    assert_eq!(
        Complex::new(f64::MAX, f64::MAX) / Complex::new(z.re, z.re),
        Complex::<f64>::ZERO
    );
    assert!((z / z).is_nan());
}

#[test]
fn product_corrections_survive_cancellation_in_both_precisions() {
    fn check<F: Float>() {
        let e = F::EPSILON;
        let (a, b) = (F::ONE + e, F::ONE - e);
        let residual = -e * e;
        let mut sum = ProductAccumulator::new();

        sum.add_product(a, b);
        sum.sub_term(F::ONE);

        assert_eq!(sum.rounded(), residual);

        let z = Complex::new(a, a);
        let mut sum = ProductAccumulator::new();

        sum.add_term(Complex::new(F::ONE, F::ONE));
        sum.sub_product(z, Complex::from(b));

        assert_eq!(sum.rounded(), Complex::new(-residual, -residual));

        assert_eq!(sum_products([[a, b], [-F::ONE, F::ONE]]), residual);

        let large = F::MAX;
        let small = F::MIN_POSITIVE;

        assert_eq!(
            sum_products([[a, b, large, small], [-F::ONE, F::ONE, large, small]]),
            residual * (large * small)
        );
    }

    check::<f32>();
    check::<f64>();
}

#[test]
fn compensated_multiply_add_retains_both_products_and_the_addend() {
    fn check<F: Float>() {
        let one = F::ONE;
        let e = F::EPSILON;
        let tiny = F::from_f64(0.25) * e;
        let z = Complex::new(one, one);
        let correction = Complex::new(tiny, -tiny);

        assert_eq!(
            z.mul_add_compensated(z, correction),
            Complex::new(tiny, one + one)
        );
        assert_eq!(
            z.mul_add_compensated(z.conj(), correction),
            Complex::new(one + one, -tiny)
        );

        let product = Complex::new(one + e, one)
            .mul_add_compensated(Complex::new(one - e, one), Complex::from(-e));

        assert_eq!(product.re, -e - e * e);

        let big = Complex::new(F::MAX, F::MAX);

        assert_eq!(
            big.mul_add_compensated(z, -big),
            Complex::new(-F::MAX, F::MAX)
        );

        let small = F::ZERO.next_float();
        let half = F::from_f64(0.5);
        let result =
            Complex::new(small, small).mul_add_compensated(Complex::new(half, half), Complex::ZERO);

        assert_eq!(result, Complex::new(F::ZERO, small));

        let inf = Complex::from(F::INFINITY);

        assert_eq!(inf.mul_add_compensated(Complex::ONE, z), inf + z);
    }

    check::<f32>();
    check::<f64>();
}

#[test]
fn complex_products_keep_extended_exponents_until_division() {
    fn check<F: Float>() {
        let mut sum = ProductAccumulator::new();
        let z = Complex::new(F::MAX, F::MIN_POSITIVE);

        sum.add_product(z, Complex::new(F::MAX, F::ZERO));

        assert_eq!(sum.div_real(F::MAX), z);
    }

    check::<f32>();
    check::<f64>();
}

#[test]
fn triple_products_scale_each_cartesian_term_independently() {
    let mut sum = ProductAccumulator::new();
    let a = Complex::new(1.0_f64, -2.0);
    let b = Complex::new(-3.0, 4.0);
    let c = Complex::new(5.0, 6.0);

    sum.add_triple_product(
        a.scale(2.0_f64.powi(600)),
        b.scale(2.0_f64.powi(600)),
        c.scale(2.0_f64.powi(-600)),
    );

    let (phase, scale) = sum.normalized();
    let expected = a * b * c;
    let magnitude = expected.re.abs().max(expected.im.abs());

    assert_eq!(
        phase,
        Complex::new(expected.re / magnitude, expected.im / magnitude)
    );
    assert_eq!(scale.rounded(), magnitude * 2.0_f64.powi(600));
}

#[test]
fn compensated_complex_sum_preserves_each_coordinate() {
    let values = [
        Complex::new(1e20_f32, 1.0),
        Complex::new(2.0, -1e20),
        Complex::new(-1e20, 1e20),
    ];

    let expected = Complex::new(2.0, 1.0);

    assert_eq!(values.iter().sum::<Complex<f32>>(), expected);
    assert_eq!(values.into_iter().sum::<Complex<f32>>(), expected);
}

#[test]
fn complex_products_can_cancel_before_rounding() {
    let z = Complex::new(f64::MAX, -f64::MAX);
    let factor = Complex::new(2.0, 3.0);
    let residual = Complex::new(3.0, 4.0);

    let mut sum = ProductAccumulator::new();

    sum.add_product(z, factor);
    sum.add_term(residual);
    sum.sub_product(z, factor);

    assert_eq!(sum.abs_total().rounded(), 5.0);
}

#[test]
fn infinite_values_preserve_multiplicative_identities() {
    fn check<T: Float>() {
        for z in [
            Complex::from(T::INFINITY),
            Complex::new(T::NEG_INFINITY, T::from_f64(2.0)),
            Complex::new(T::INFINITY, T::INFINITY),
            Complex::new(T::ZERO, T::NEG_INFINITY),
        ] {
            assert_eq!(z * Complex::<T>::ONE, z);
            assert_eq!(Complex::<T>::ONE * z, z);
            assert_eq!(z / Complex::<T>::ONE, z);
            assert_eq!(
                [z, Complex::<T>::ONE].into_iter().product::<Complex<T>>(),
                z
            );
            assert_eq!(Complex::<T>::ONE / z, z.recip());
        }
    }

    check::<f32>();
    check::<f64>();
}

#[test]
fn norm_sqr_matches_squared_magnitude() {
    fn check<T: Float>() {
        let sample = Complex::new(T::from_f64(1.2345679), T::from_f64(-9.876543));

        assert_eq!(sample.norm_sqr(), Magnitude::abs_sq(sample));
    }

    check::<f32>();
    check::<f64>();
}

#[cfg(feature = "serde")]
#[test]
fn serde_uses_cartesian_fields() {
    let z = Complex::new(1.0_f64, -2.5);
    let data = serde_json::to_value(z).unwrap();

    assert_eq!(data, serde_json::json!({"re": 1.0, "im": -2.5}));
    assert_eq!(serde_json::from_value::<Complex<f64>>(data).unwrap(), z);
}

#[test]
fn complex_streams_keep_each_correction_until_the_end() {
    use broomstick_sum::{Accumulator, Neumaier, SumExt};

    let values = [
        Complex::new(1e16, -1e16),
        Complex::new(1.0, 3.0),
        Complex::new(-1e16, 1e16),
    ];

    let mut sum = Accumulator::<Complex<f64>>::new();

    for z in values {
        sum.add(z);
    }

    let expected = Complex::new(1.0, 3.0);

    assert_eq!(sum.total(), expected);
    assert_eq!(values.iter().sum_with::<Neumaier>(), expected);
    assert_eq!(values.into_iter().sum::<Complex<f64>>(), expected);
}

#[test]
fn compensated_complex_dot_retains_product_residuals_and_axis_infinities() {
    use broomstick_sum::{Accuracy, dot, hermitian_sum};

    let e = f64::EPSILON;
    let x = [Complex::new(1.0 + e, 1.0)];
    let y = [Complex::new(1.0 - e, -1.0)];

    assert_eq!(dot(&x, &y).unwrap(), Complex::new(-e * e, -2.0));

    let inf = hermitian_sum(
        [(Complex::new(1.0_f64, 0.0), Complex::new(f64::INFINITY, 0.0))],
        Accuracy::Compensated,
    );

    assert_eq!(inf, Complex::new(f64::INFINITY, 0.0));
}

#[test]
fn complex_accumulators_support_merge_extend_and_add_product() {
    use broomstick_sum::{Accumulator, BlockedNeumaier, WideNeumaier};

    // Accumulator merge + FromIterator + Extend for Complex<f64>
    let mut left: Accumulator<Complex<f64>> = [Complex::new(1e16, -1e16), Complex::new(1.0, 2.0)]
        .into_iter()
        .collect();
    left.extend([Complex::new(0.5, 0.25)]);

    let right: Accumulator<Complex<f64>> = [Complex::new(-1e16, 1e16), Complex::new(0.5, 0.75)]
        .into_iter()
        .collect();

    left.merge(right);
    assert_eq!(left.total(), Complex::new(2.0, 3.0));

    // Accumulator::add_product for Complex<f32>, Complex<f64>, and multiple algorithms
    let e64 = f64::EPSILON;
    let mut c64 = Accumulator::new();

    c64.add_product(Complex::new(1.0 + e64, 1.0), Complex::new(1.0 - e64, 1.0));
    assert_eq!(c64.total(), Complex::new(-e64 * e64, 2.0));

    let e32 = f32::EPSILON;
    let mut c32 = Accumulator::with_algorithm(WideNeumaier);

    c32.add_product(Complex::new(1.0 + e32, 1.0), Complex::new(1.0 - e32, 1.0));
    assert_eq!(c32.total(), Complex::new(-e32 * e32, 2.0));

    let mut c_blocked = Accumulator::with_algorithm(BlockedNeumaier);

    c_blocked.add_product(Complex::new(1.0 + e64, 1.0), Complex::new(1.0 - e64, 1.0));
    assert_eq!(c_blocked.total(), Complex::new(-e64 * e64, 2.0));

    // Non-finite complex product follows C99 infinity rules.
    let mut c_inf = Accumulator::new();

    c_inf.add_product(Complex::new(1.0_f64, 0.0), Complex::new(f64::INFINITY, 0.0));
    assert_eq!(c_inf.total(), Complex::new(f64::INFINITY, 0.0));

    // ProductAccumulator::merge for Complex<f64>
    let mut p1 = ProductAccumulator::new();
    p1.add_product(Complex::new(f64::MAX, 0.0), Complex::new(2.0, 1.0));
    p1.add_term(Complex::new(1.0, -2.0));

    let mut p2 = ProductAccumulator::new();
    p2.sub_product(Complex::new(f64::MAX, 0.0), Complex::new(2.0, 1.0));
    p2.add_term(Complex::new(3.0, 5.0));

    p1.merge(p2);
    assert_eq!(p1.total(), Complex::new(4.0, 3.0));
}

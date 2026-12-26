//! Integration tests for checked complex quotient validation and scaling.

use broomstick_complex::{Complex, Complex64};
use broomstick_core::checked::{self, RangeError, Underflow, validate_quotient};

macro_rules! quotient_check {
    ($name:ident, $float:ident, $exponent:expr) => {
        #[test]
        fn $name() {
            let eps = $float::EPSILON;
            let scale = (2.0 as $float).powi($exponent);

            // The real numerator is -scale * eps². Rounding each product
            // independently gives zero. The exact quotient rounds to -MIN/8.
            let z = Complex::new(1.0 + eps, -1.0);
            let w = Complex::new(scale * (1.0 - eps), scale);
            let q = z / w;

            assert_eq!(q.re, -$float::MIN_POSITIVE / 8.0);
            assert_eq!(validate_quotient(z, w, q), Ok(q));
            assert_eq!(
                validate_quotient(z, w, Complex::new(0.0, q.im)),
                Err(RangeError::Underflow)
            );

            // Rotating the numerator moves the cancellation into the imaginary part.
            let rotated = Complex::new(-z.im, z.re);
            let result = rotated / w;

            assert_eq!(result.im, q.re);
            assert_eq!(validate_quotient(rotated, w, result), Ok(result));
            assert_eq!(
                validate_quotient(rotated, w, Complex::new(result.re, 0.0)),
                Err(RangeError::Underflow)
            );

            let exact = w / w;
            assert_eq!(validate_quotient(w, w, exact), Ok(exact));
        }
    };
}

quotient_check!(checked_quotient_after_cancellation_f32, f32, 82);
quotient_check!(checked_quotient_after_cancellation_f64, f64, 920);

#[test]
fn dividing_by_a_real_complex_number_matches_scalar_division() {
    let factor = 1e-4_f64;
    let value = Complex64::from(f64::MAX * factor);
    let expected = value / factor;

    assert!(expected.is_finite());
    assert_eq!(value / Complex64::from(factor), expected);
}

#[test]
fn checked_div_accepts_a_representable_quotient() {
    let factor = 1e-4_f64;
    let value = Complex64::from(f64::MAX * factor);
    assert_eq!(
        checked::div(value, factor, Underflow::Allow),
        Ok(value / factor)
    );
}

#[test]
fn axis_division_does_not_square_a_tiny_divisor() {
    for d in [1e-200, -1e-200] {
        let z = Complex64::from(f64::INFINITY);

        assert_eq!(z / Complex64::from(d), z / d);
        assert_eq!(
            z / Complex64::new(0., d),
            Complex64::new(0., -f64::INFINITY / d)
        );
    }
}

use alloc::borrow::ToOwned;
use alloc::format;
use alloc::string::String;

use num_bigint::{BigInt, Sign};
use num_integer::Integer;

use super::{EnclosureError, EnclosureScalar, Interval, kernel as k};

impl<F: EnclosureScalar> Interval<F> {
    /// Enclose two exact decimal limits, rounded outward.
    ///
    /// # Errors
    ///
    /// Rejects invalid or oversized decimal inputs and reversed exact bounds.
    pub fn parse_bounds(lower: &str, upper: &str) -> Result<Self, EnclosureError> {
        let (lo, hi) = (k::decimal(lower)?, k::decimal(upper)?);

        if lo > hi {
            return Err(EnclosureError::ReversedBounds);
        }

        Ok(Self::raw(Some((k::round(&lo, false), k::round(&hi, true)))))
    }

    /// Format outward to the given number of decimal places (at most 1074).
    pub fn decimal_bounds(self, places: usize) -> Option<(String, String)> {
        let (lo, hi) = self.bounds?;
        let places = places.min(1074);
        let scale = BigInt::from(10).pow(places as u32);

        let render = |value, up| {
            if !k::is_finite(value) {
                return if up { "inf" } else { "-inf" }.to_owned();
            }

            // Scale the exact binary rational before directed integer division.
            let exact = k::rational(value);
            let numerator = exact.numer() * &scale;
            let rounded = if up {
                numerator.div_ceil(exact.denom())
            } else {
                numerator.div_floor(exact.denom())
            };

            let mut digits = format!("{:0width$}", rounded.magnitude(), width = places + 1);

            if places > 0 {
                digits.insert(digits.len() - places, '.');
            }

            if rounded.sign() == Sign::Minus {
                digits.insert(0, '-');
            }

            digits
        };

        Some((render(lo, false), render(hi, true)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decimal_output_encloses_the_binary_endpoints_and_the_real_quotient() {
        fn check<F: EnclosureScalar>(x: Interval<F>) {
            let (a, b) = x.bounds().unwrap();

            for places in [0, 4, 17, usize::MAX] {
                let (lo, hi) = x.decimal_bounds(places).unwrap();
                let lower = k::decimal(&lo).unwrap();
                let upper = k::decimal(&hi).unwrap();

                assert!(lower <= k::rational(a) && upper >= k::rational(b));

                if places == usize::MAX {
                    assert_eq!(lower, k::rational(a));
                    assert_eq!(upper, k::rational(b));
                }
            }
        }

        let quotient = Interval::point(1.0f64)
            .unwrap()
            .checked_div(Interval::point(15.0).unwrap())
            .unwrap();

        let (lo, hi) = quotient.decimal_bounds(17).unwrap();

        assert_eq!(lo, "0.06666666666666666");
        assert!(k::decimal(&lo).unwrap() * k::integer(15) <= k::integer(1));
        assert!(k::decimal(&hi).unwrap() * k::integer(15) >= k::integer(1));

        check(quotient);
        check(-quotient);
        check(Interval::point(0.1f32).unwrap());
        check(Interval::point(-0.1f32).unwrap());
        check(Interval::from_bounds(-f64::MAX, f64::MAX).unwrap());
        check(Interval::from_bounds(-f64::from_bits(1), f64::from_bits(1)).unwrap());
    }

    #[test]
    fn decimal_output_handles_empty_zero_and_unbounded_directions() {
        assert_eq!(Interval::<f64>::empty().decimal_bounds(2), None);
        assert_eq!(
            Interval::<f32>::entire().decimal_bounds(2),
            Some(("-inf".into(), "inf".into()))
        );
        assert_eq!(
            Interval::from_bounds(-0.0f64, 0.125)
                .unwrap()
                .decimal_bounds(3),
            Some(("0.000".into(), "0.125".into()))
        );
        assert_eq!(
            Interval::from_bounds(-0.125f32, f32::INFINITY)
                .unwrap()
                .decimal_bounds(0),
            Some(("-1".into(), "inf".into()))
        );
    }
}

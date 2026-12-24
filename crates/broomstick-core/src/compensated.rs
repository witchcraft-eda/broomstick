//! Rounding corrections shared by the floating-point kernels.
//!
//! These operations extend precision within the exponent range of `f64`.
//! The transforms recover the exact residual when it and the result fit.

use core::ops::{Add, Div, Mul, Neg, Sub};

use crate::Float;

/// Return the rounded sum and its error in either operand order.
#[inline]
#[must_use]
pub fn two_sum<F: Float>(a: F, b: F) -> (F, F) {
    let sum = a + b;
    let v = sum - a;

    (sum, (a - (sum - v)) + (b - v))
}

/// Shorter form of `two_sum` when `|a| >= |b|`.
#[inline]
#[must_use]
pub fn fast_two_sum<F: Float>(a: F, b: F) -> (F, F) {
    let sum = a + b;
    (sum, fast_sum_error(a, b, sum))
}

/// Recover the error of an existing sum with `|large| >= |small|`.
#[inline]
#[must_use]
pub fn fast_sum_error<F: Float>(large: F, small: F, sum: F) -> F {
    (large - sum) + small
}

/// Return the rounded product and the residual from a fused multiply-add.
#[inline]
#[must_use]
pub fn two_prod<F: Float>(a: F, b: F) -> (F, F) {
    let product = a * b;
    let error = if product == F::ZERO {
        product
    } else {
        a.mul_add(b, -product)
    };

    (product, error)
}

/// A leading value and its signed rounding correction. Each operation
/// folds the correction back into the leading value and retains the rest.
///
/// The leading word follows binary64 for overflow, division by zero and
/// nonfinite operands. A nonfinite result has a zero correction. In
/// particular, nonzero divided by signed zero produces a signed infinity,
/// while indeterminate operations such as zero divided by zero produce NaN.
#[derive(Clone, Copy, Debug)]
#[must_use]
pub struct DoubleDouble {
    hi: f64,
    lo: f64,
}

impl From<f64> for DoubleDouble {
    #[inline]
    fn from(hi: f64) -> Self {
        Self { hi, lo: 0.0 }
    }
}

impl DoubleDouble {
    /// Construct from a leading word and its non-overlapping correction.
    #[inline]
    pub const fn new(hi: f64, lo: f64) -> Self {
        Self {
            hi,
            lo: if hi.is_finite() { lo } else { 0.0 },
        }
    }

    /// Return the leading, rounded word.
    #[inline]
    #[must_use]
    pub const fn rounded(self) -> f64 {
        self.hi
    }

    /// Return the signed low word.
    #[inline]
    #[must_use]
    pub const fn lo(self) -> f64 {
        self.lo
    }

    // Narrowing the high word to f32 can introduce another rounding error.
    /// Split into a leading word and correction at the target precision.
    #[inline]
    #[must_use]
    pub fn parts<F: Float>(self) -> (F, F) {
        let hi = F::from_f64(self.hi);

        if !hi.is_finite() {
            return (hi, F::ZERO);
        }

        let lo = (self.hi - hi.to_f64()) + self.lo;

        (hi, F::from_f64(lo))
    }

    /// Divide both words by two.
    #[inline]
    pub const fn halved(self) -> Self {
        Self {
            hi: self.hi * 0.5,
            lo: self.lo * 0.5,
        }
    }

    /// Scale both words by the indicated power of two.
    pub const fn shifted(self, by: i32) -> Self {
        Self::new(
            crate::scaled::scale_pow2(self.hi, by),
            crate::scaled::scale_pow2(self.lo, by),
        )
    }

    #[inline]
    fn product_parts(self, rhs: Self) -> (f64, f64) {
        let (product, error) = two_prod(self.hi, rhs.hi);
        let cross = self.hi * rhs.lo + self.lo * rhs.hi;

        (product, error + cross)
    }

    /// Combine both products before renormalizing the result.
    #[inline]
    pub fn product_sum(a: Self, b: Self, c: Self, d: Self) -> Self {
        let (p, ep) = a.product_parts(b);
        let (q, eq) = c.product_parts(d);

        Self::sum_parts(p, q, ep + eq)
    }

    #[inline]
    fn sum_parts(a: f64, b: f64, correction: f64) -> Self {
        let (sum, error) = two_sum(a, b);

        if !sum.is_finite() {
            return Self::from(sum);
        }

        if sum == 0.0 && error == 0.0 && correction == 0.0 {
            return Self { hi: sum, lo: 0.0 };
        }

        // Cancellation can leave the correction larger than the sum.
        let (hi, lo) = two_sum(sum, error + correction);

        Self::new(hi, lo)
    }
}

impl Add for DoubleDouble {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self::sum_parts(self.hi, rhs.hi, self.lo + rhs.lo)
    }
}

impl Neg for DoubleDouble {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self {
        Self {
            hi: -self.hi,
            lo: -self.lo,
        }
    }
}

impl Sub for DoubleDouble {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        self + (-rhs)
    }
}

impl Mul for DoubleDouble {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        let (product, error) = self.product_parts(rhs);

        if !product.is_finite() || (product == 0.0 && error == 0.0) {
            return Self {
                hi: product,
                lo: 0.0,
            };
        }

        let (hi, lo) = fast_two_sum(product, error);

        Self::new(hi, lo)
    }
}

impl Div for DoubleDouble {
    type Output = Self;

    #[inline]
    fn div(self, rhs: Self) -> Self {
        // Refine the quotient with the remainder of both words.
        let q = self.hi / rhs.hi;

        if !q.is_finite() || !rhs.hi.is_finite() || self.hi == 0.0 {
            return Self::from(q);
        }

        let remainder = (-q).mul_add(rhs.hi, self.hi) + (-q).mul_add(rhs.lo, self.lo);
        let (hi, lo) = fast_two_sum(q, remainder / rhs.hi);

        Self::new(hi, lo)
    }
}

#[cfg(test)]
mod tests {
    use super::{DoubleDouble as D, two_prod, two_sum};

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
    }
}

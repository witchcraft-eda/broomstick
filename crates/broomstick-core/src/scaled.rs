//! Extended-range floating-point arithmetic with a separate binary exponent.
//!
//! Each [`Scaled`] value retains the precision of its backing float.

use core::cmp::Ordering;
use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use super::compensated::DoubleDouble;
use super::field::{Arithmetic, Field, Float, Magnitude};
use super::identity::{One, Zero};

/// Split a value into a binary fraction and exponent.
#[must_use]
pub const fn decompose(value: f64) -> (f64, i32) {
    if value == 0.0 || !value.is_finite() {
        return (value, 0);
    }

    let bits = value.to_bits();
    let exponent = ((bits >> 52) & 0x7ff) as i32;

    if exponent == 0 {
        let (m, e) = decompose(value * 4_503_599_627_370_496.0);
        return (m, e - 52);
    }

    (
        f64::from_bits((bits & 0x800f_ffff_ffff_ffff) | (1023_u64 << 52)),
        exponent - 1023,
    )
}

/// Multiply by `2^exponent` without separately rounding the power of two.
#[must_use]
pub const fn scale_pow2(value: f64, exponent: i32) -> f64 {
    let (m, e) = decompose(value);

    if m == 0.0 || !m.is_finite() {
        return m;
    }

    let exponent = e.saturating_add(exponent);

    if exponent > 1023 {
        return f64::INFINITY.copysign(m);
    }

    if exponent < -1075 {
        return 0.0_f64.copysign(m);
    }

    if exponent < -1022 {
        return (m * f64::MIN_POSITIVE) * f64::from_bits(((exponent + 2045) as u64) << 52);
    }

    m * f64::from_bits(((exponent + 1023) as u64) << 52)
}

// Multiply the fractions so the product and its residual stay in range.
// For a zero product the correction must preserve the sign of zero.
const fn scaled_product(a: f64, b: f64) -> (f64, f64, i32) {
    let (a, ae) = decompose(a);
    let (b, be) = decompose(b);
    let p = a * b;
    let error = if p == 0.0 {
        p
    } else {
        #[cfg(feature = "std")]
        {
            a.mul_add(b, -p)
        }
        #[cfg(not(feature = "std"))]
        {
            crate::no_std_math::dekker_two_prod_err(a, b, p)
        }
    };

    (p, error, ae + be)
}

/// Compute `a*b + c*d` for finite inputs with compensated products. The result
/// `(fraction, exponent)` represents `fraction * 2^exponent`. Reconstruct it with [`scale_pow2`].
#[must_use]
pub const fn product_sum(a: f64, b: f64, c: f64, d: f64) -> (f64, i32) {
    let (p, p_error, pe) = scaled_product(a, b);
    let (q, q_error, qe) = scaled_product(c, d);
    let exponent = common_exponent(p, pe, q, qe);

    let left = scale_pow2(p, pe - exponent);
    let right = scale_pow2(q, qe - exponent);
    let error = scale_pow2(p_error, pe - exponent) + scale_pow2(q_error, qe - exponent);

    (left + right + error, exponent)
}

// Zero has no preferred exponent and must not displace a tiny nonzero term.
const fn common_exponent(p: f64, pe: i32, q: f64, qe: i32) -> i32 {
    if p == 0.0 || (q != 0.0 && qe > pe) {
        qe
    } else {
        pe
    }
}

/// A real number with a separate, saturating `i32` binary exponent.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
#[must_use]
pub struct Scaled<F> {
    fraction: F,
    exponent: i32,
}

#[cfg(feature = "serde")]
impl<'de, F: Float + serde::Deserialize<'de>> serde::Deserialize<'de> for Scaled<F> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        #[serde(rename = "Scaled")]
        struct RawScaled<F> {
            fraction: F,
            exponent: i32,
        }

        let raw = RawScaled::<F>::deserialize(deserializer)?;

        if raw.fraction == F::ZERO || !raw.fraction.is_finite() {
            Ok(Self::new(raw.fraction))
        } else {
            Ok(Self::normalized(raw.fraction, raw.exponent))
        }
    }
}

impl<F> Scaled<F> {
    /// Multiply by a power of two by adjusting the stored exponent.
    ///
    /// This returns a new value. The original number stays unchanged. Each
    /// arithmetic operation still rounds the fraction at the input precision.
    /// [`rounded`](Self::rounded) also limits the exponent to the target range.
    ///
    /// # Examples
    ///
    /// ```
    #[cfg_attr(any(doc, doctest), doc = "use broomstick_core::Scaled;")]
    #[cfg_attr(not(any(doc, doctest)), doc = "use broomstick::core::Scaled;")]
    ///
    /// let x = Scaled::new(f64::MAX);
    /// let doubled = x.shifted(1);
    /// assert!(doubled.is_finite());
    /// assert!(doubled.rounded().is_infinite());
    /// assert_eq!(doubled.shifted(-1).rounded(), f64::MAX);
    /// ```
    pub const fn shifted(mut self, by: i32) -> Self {
        self.exponent = self.exponent.saturating_add(by);
        self
    }
}

// Complex integer powers can require both a correction and independent
// component exponents. Align both words of each product before adding.
#[doc(hidden)]
impl Scaled<DoubleDouble> {
    pub fn wide(value: Scaled<f64>) -> Self {
        Self {
            fraction: DoubleDouble::from(value.fraction),
            exponent: value.exponent,
        }
    }

    pub fn common_exponent(self, rhs: Self) -> i32 {
        common_exponent(
            self.fraction.rounded(),
            self.exponent,
            rhs.fraction.rounded(),
            rhs.exponent,
        )
    }

    fn normalize_wide(fraction: DoubleDouble, exponent: i32) -> Self {
        let (_, shift) = decompose(fraction.rounded());

        Self {
            fraction: fraction.shifted(-shift),
            exponent: exponent.saturating_add(shift),
        }
    }

    pub fn product_sum(a: Self, b: Self, c: Self, d: Self) -> Self {
        let p = a.fraction * b.fraction;
        let q = c.fraction * d.fraction;
        let pe = a.exponent.saturating_add(b.exponent);
        let qe = c.exponent.saturating_add(d.exponent);
        let exponent = common_exponent(p.rounded(), pe, q.rounded(), qe);
        let left = p.shifted(pe.saturating_sub(exponent));
        let right = q.shifted(qe.saturating_sub(exponent));

        Self::normalize_wide(left + right, exponent)
    }

    pub fn wide_quotient(self, rhs: Self) -> Self {
        Self::normalize_wide(
            self.fraction / rhs.fraction,
            self.exponent.saturating_sub(rhs.exponent),
        )
    }

    pub(crate) fn from_dd(value: DoubleDouble) -> Self {
        Self::normalize_wide(value, 0)
    }

    pub(crate) fn wide_product(self, rhs: Self) -> Self {
        Self::normalize_wide(
            self.fraction * rhs.fraction,
            self.exponent.saturating_add(rhs.exponent),
        )
    }

    pub(crate) fn to_dd(self) -> DoubleDouble {
        self.fraction.shifted(self.exponent)
    }

    #[must_use]
    pub fn rounded_with_shift(self, shift: i32) -> f64 {
        scale_pow2(self.fraction.rounded(), self.exponent.saturating_add(shift))
    }
}

impl<F: Neg<Output = F>> Neg for Scaled<F> {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self {
        Self {
            fraction: -self.fraction,
            ..self
        }
    }
}

impl<F: Float> From<F> for Scaled<F> {
    #[inline]
    fn from(value: F) -> Self {
        Self::new(value)
    }
}

impl<F: Float> Default for Scaled<F> {
    #[inline]
    fn default() -> Self {
        Self::ZERO
    }
}

impl<F: Float> Add for Scaled<F> {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self {
        self.plus(rhs)
    }
}

impl<F: Float> Sub for Scaled<F> {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        self.plus(rhs.negative())
    }
}

impl<F: Float> Mul for Scaled<F> {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        self.product(rhs)
    }
}

impl<F: Float> Div for Scaled<F> {
    type Output = Self;

    #[inline]
    fn div(self, rhs: Self) -> Self {
        self.quotient(rhs)
    }
}

impl<F: Float> AddAssign for Scaled<F> {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

impl<F: Float> SubAssign for Scaled<F> {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}

impl<F: Float> MulAssign for Scaled<F> {
    #[inline]
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

impl<F: Float> DivAssign for Scaled<F> {
    #[inline]
    fn div_assign(&mut self, rhs: Self) {
        *self = *self / rhs;
    }
}

impl<F: Float> PartialEq for Scaled<F> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.partial_cmp(other) == Some(Ordering::Equal)
    }
}

impl<F: Float> PartialOrd for Scaled<F> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        let a = self.fraction;
        let b = other.fraction;

        if a.is_nan() || b.is_nan() {
            return None;
        }

        // Order: -Inf (-2) < negative finite (-1) < ±0 (0) < positive finite (1) < +Inf (2).
        let class = |x: F| -> i8 {
            if x == F::ZERO {
                0
            } else if x.is_infinite() {
                if x > F::ZERO { 2 } else { -2 }
            } else if x > F::ZERO {
                1
            } else {
                -1
            }
        };

        let ca = class(a);
        let cb = class(b);

        if ca != cb {
            return Some(ca.cmp(&cb));
        }

        match ca {
            -2 | 0 | 2 => Some(Ordering::Equal),
            1 => Some(
                self.exponent
                    .cmp(&other.exponent)
                    .then_with(|| a.partial_cmp(&b).unwrap_or(Ordering::Equal)),
            ),
            -1 => Some(
                other
                    .exponent
                    .cmp(&self.exponent)
                    .then_with(|| a.partial_cmp(&b).unwrap_or(Ordering::Equal)),
            ),
            _ => unreachable!(),
        }
    }
}

impl<F: Float> Zero for Scaled<F> {
    const ZERO: Self = Self {
        fraction: F::ZERO,
        exponent: 0,
    };

    #[inline]
    fn is_zero(&self) -> bool {
        self.fraction == F::ZERO
    }
}

impl<F: Float> One for Scaled<F> {
    const ONE: Self = Self {
        fraction: F::ONE,
        exponent: 0,
    };

    #[inline]
    fn is_one(&self) -> bool {
        self.fraction == F::ONE && self.exponent == 0
    }
}

impl<F: Float> Field for Scaled<F> {}

impl<F: Float> Scaled<F> {
    /// Decompose a float, preserving signed zero and non-finite values.
    pub fn new(value: F) -> Self {
        let (fraction, exponent) = decompose(value.to_f64());

        Self {
            fraction: F::from_f64(fraction),
            exponent,
        }
    }

    /// Return the normalized fraction and binary exponent.
    #[must_use]
    pub const fn into_parts(self) -> (F, i32) {
        (self.fraction, self.exponent)
    }

    /// Normalize a fraction multiplied by a power of two.
    pub fn normalized(fraction: F, exponent: i32) -> Self {
        Self::new(fraction).shifted(exponent)
    }

    // Express the fraction at a shared exponent before combining two values.
    fn fraction_at(self, exponent: i32) -> f64 {
        let shift = self.exponent.saturating_sub(exponent);
        scale_pow2(self.fraction.to_f64(), shift)
    }

    /// Multiply significands and combine their exponents.
    pub fn product(self, rhs: Self) -> Self {
        Self::normalized(
            self.fraction * rhs.fraction,
            self.exponent.saturating_add(rhs.exponent),
        )
    }

    /// Align the exponents and add at the precision of `F`.
    pub fn plus(self, rhs: Self) -> Self {
        if self.fraction == F::ZERO && rhs.fraction == F::ZERO {
            return Self::new(self.fraction + rhs.fraction);
        }

        if self.fraction == F::ZERO {
            return rhs;
        }

        if rhs.fraction == F::ZERO {
            return self;
        }

        let exponent = self.exponent.max(rhs.exponent);
        let left = F::from_f64(self.fraction_at(exponent));
        let right = F::from_f64(rhs.fraction_at(exponent));

        Self::normalized(left + right, exponent)
    }

    /// Compute the Euclidean norm in extended range.
    pub fn hypot(self, rhs: Self) -> Self {
        if self.fraction == F::ZERO {
            return rhs.abs();
        }

        if rhs.fraction == F::ZERO {
            return self.abs();
        }

        let exponent = self.exponent.max(rhs.exponent);
        let left = self.fraction_at(exponent);
        let right = rhs.fraction_at(exponent);

        Self::normalized(F::from_f64(left.hypot(right)), exponent)
    }

    /// Take the square root without first rounding to the range of `F`.
    /// Negative values produce NaN.
    pub fn sqrt(self) -> Self {
        // Make the exponent even, including for negative odd exponents.
        let fraction = if self.exponent & 1 == 0 {
            self.fraction
        } else {
            self.fraction + self.fraction
        };

        Self::normalized(fraction.sqrt(), self.exponent >> 1)
    }

    /// Divide without rounding the exponent into the backing float's range.
    pub fn quotient(self, rhs: Self) -> Self {
        Self::normalized(
            self.fraction / rhs.fraction,
            self.exponent.saturating_sub(rhs.exponent),
        )
    }

    /// Divide and round the quotient to the range and precision of `F`.
    #[must_use]
    pub fn ratio(self, rhs: Self) -> F {
        F::from_f64(scale_pow2(
            self.fraction.to_f64() / rhs.fraction.to_f64(),
            self.exponent.saturating_sub(rhs.exponent),
        ))
    }

    /// Reverse the sign without changing the exponent.
    pub fn negative(self) -> Self {
        Self {
            fraction: -self.fraction,
            ..self
        }
    }

    /// Return the magnitude without rounding to `F`.
    pub fn abs(self) -> Self {
        Self {
            fraction: Magnitude::abs(self.fraction),
            ..self
        }
    }

    /// Compare absolute values before rounding. A NaN on either side returns `false`.
    pub fn abs_greater_than(self, rhs: Self) -> bool {
        if !self.is_finite() || !rhs.is_finite() {
            return Magnitude::abs(self.fraction) > Magnitude::abs(rhs.fraction);
        }

        if self.fraction == F::ZERO {
            return false;
        }

        if rhs.fraction == F::ZERO {
            return true;
        }

        self.exponent > rhs.exponent
            || (self.exponent == rhs.exponent
                && Magnitude::abs(self.fraction) > Magnitude::abs(rhs.fraction))
    }

    /// Convert back to `F`, allowing overflow to infinity and underflow to zero.
    #[must_use]
    pub fn rounded(self) -> F {
        F::from_f64(scale_pow2(self.fraction.to_f64(), self.exponent))
    }

    /// Test for either sign of zero before rounding.
    pub fn is_zero(self) -> bool {
        self.fraction == F::ZERO
    }

    /// Test finiteness in extended range. A finite value can overflow when rounded.
    pub fn is_finite(self) -> bool {
        Arithmetic::is_finite(self.fraction)
    }
}

/// Compute `exp(x) * seed` for finite inputs using the supplied exponential.
/// Range reduction uses `f64`, while the exponential and mantissa products
/// use `F`. The product can be finite even when `exp(x)` alone would overflow.
#[must_use]
pub fn exp_product<F: Float>(x: F, seed: F, exp: impl Fn(F) -> F) -> F {
    scaled_exp_product(x, seed, exp, 0)
}

// Keep the factor of 1/2 in sinh and cosh in the binary exponent so that
// neither the exponential nor a tiny trigonometric factor rounds prematurely.
#[doc(hidden)]
#[must_use]
pub fn scaled_exp_product<F: Float>(x: F, seed: F, exp: impl Fn(F) -> F, shift: i32) -> F {
    const LN2_HI: f64 = 0.693_147_167_563_438_4;
    const LN2_LO: f64 = 1.299_650_689_388_988_9e-8;

    let x = x.to_f64();
    let s = seed.to_f64();

    if x.is_nan() || s.is_nan() {
        return F::NAN;
    }

    if !s.is_finite() {
        return if x == f64::NEG_INFINITY { F::NAN } else { seed };
    }

    if seed == F::ZERO {
        return if x == f64::INFINITY { F::NAN } else { seed };
    }

    // Combine the exponents before narrowing to i32. A shift can cancel
    // even a very large exponential. Beyond these limits no nonzero finite
    // binary64 seed can bring the result back into range.
    let k = Float::round(x * core::f64::consts::LOG2_E);
    let exponent = k + f64::from(shift);

    if exponent < -2100.0 {
        return F::ZERO.copysign(seed);
    }

    if exponent > 2100.0 {
        return F::INFINITY.copysign(seed);
    }

    let remainder = Arithmetic::mul_add(-k, LN2_HI, x);
    let remainder = Arithmetic::mul_add(-k, LN2_LO, remainder);

    let exponential = Scaled::new(exp(F::from_f64(remainder)));
    let result = exponential.product(Scaled::new(seed));

    result.shifted(exponent as i32).rounded()
}

#[cfg(test)]
mod tests {
    use super::{Float, Scaled, decompose, exp_product, product_sum, scale_pow2};

    #[test]
    fn constant_products_preserve_cancellation_and_signed_zero() {
        const E: f64 = f64::EPSILON;
        const DIFF: (f64, i32) = product_sum(1.0 + E, 1.0 - E, -1.0, 1.0);
        const RESIDUAL: f64 = scale_pow2(DIFF.0, DIFF.1);
        const ZERO: (f64, i32) = product_sum(-0.0, 1.0, 0.0, -1.0);
        const TINY: (f64, i32) = product_sum(0.0, f64::MAX, f64::from_bits(1), 1.0);

        assert_eq!(RESIDUAL, -E * E);
        assert_eq!(ZERO.0.to_bits(), (-0.0_f64).to_bits());
        assert_eq!(TINY, decompose(f64::from_bits(1)));
    }

    #[test]
    fn extreme_exponents_saturate_without_integer_overflow() {
        assert_eq!(scale_pow2(1.0, i32::MAX), f64::INFINITY);
        assert_eq!(scale_pow2(-1.0, i32::MAX), f64::NEG_INFINITY);
        assert_eq!(scale_pow2(1.0, i32::MIN), 0.0);

        assert_eq!(exp_product(1e20_f64, 1.0, f64::exp), f64::INFINITY);
        assert_eq!(exp_product(1e20_f64, -1.0, f64::exp), f64::NEG_INFINITY);
        assert_eq!(exp_product(-1e20_f64, 1.0, f64::exp), 0.0);
        assert!(exp_product(f64::NAN, 1.0, f64::exp).is_nan());
    }

    #[test]
    fn exponential_and_binary_shifts_combine_before_range_checks() {
        use super::scaled_exp_product;

        let shifted = |x, k| scaled_exp_product(x, 1_f64, f64::exp, k);

        assert_eq!(shifted(1., i32::MAX), f64::INFINITY);
        assert_eq!(shifted(-1., i32::MIN), 0.);

        for k in [-3000, 3000] {
            let x = -f64::from(k) * core::f64::consts::LN_2;
            assert!((shifted(x, k) - 1.).abs() < 5e-13);
        }
    }

    #[test]
    fn roots_and_ratios_keep_extended_exponents_until_the_result() {
        fn check<F: Float>() {
            let large = Scaled::new(F::MAX);
            let tiny = Scaled::new(F::MIN_POSITIVE);

            for value in [large, tiny, Scaled::new(F::from_f64(0.125))] {
                let square = value.product(value);

                assert_eq!(square.sqrt().ratio(value), F::ONE);
                assert_eq!(value.sqrt().rounded(), value.rounded().sqrt());
            }

            assert!(tiny.negative().sqrt().rounded().is_nan());
        }

        check::<f32>();
        check::<f64>();
    }

    #[test]
    fn adding_signed_zeros_preserves_the_result_sign() {
        fn check<T: Float>() {
            let pos_zero = Scaled::new(T::ZERO);
            let neg_zero = Scaled::new(-T::ZERO);

            assert!(pos_zero.plus(neg_zero).rounded().is_sign_positive());
            assert!(neg_zero.plus(pos_zero).rounded().is_sign_positive());
            assert!(neg_zero.plus(neg_zero).rounded().is_sign_negative());
        }

        check::<f32>();
        check::<f64>();
    }

    #[test]
    fn exp_product_handles_nonfinite_inputs_and_zero_seeds() {
        fn check<T: Float>() {
            let huge_x = T::from_f64(2000.0);

            assert!(exp_product(-huge_x, T::NAN, T::exp).is_nan());
            assert!(exp_product(huge_x, T::NAN, T::exp).is_nan());

            assert_eq!(exp_product(-huge_x, T::INFINITY, T::exp), T::INFINITY);
            assert_eq!(
                exp_product(-huge_x, T::NEG_INFINITY, T::exp),
                T::NEG_INFINITY
            );

            assert!(exp_product(T::NEG_INFINITY, T::INFINITY, T::exp).is_nan());
            assert!(exp_product(T::INFINITY, T::ZERO, T::exp).is_nan());
            assert_eq!(exp_product(huge_x, T::ZERO, T::exp), T::ZERO);
        }

        check::<f32>();
        check::<f64>();
    }

    #[test]
    fn operators_and_ordering_work_across_extended_exponents() {
        use crate::{One, Real, Zero};

        fn check<F: Float>() {
            fn harmonic_mean<R: Real>(a: R, b: R) -> R {
                let two = R::ONE + R::ONE;
                (two * a * b) / (a + b)
            }

            let zero = Scaled::<F>::ZERO;
            let neg_zero = Scaled::from(-F::ZERO);
            let one = Scaled::<F>::ONE;
            let two = Scaled::from(F::from_f64(2.0));
            let three = Scaled::from(F::from_f64(3.0));
            let max = Scaled::from(F::MAX);
            let huge = max * max;
            let tiny = Scaled::from(F::MIN_POSITIVE) * Scaled::from(F::MIN_POSITIVE);
            let inf = Scaled::from(F::INFINITY);
            let neg_inf = Scaled::from(F::NEG_INFINITY);
            let nan = Scaled::from(F::NAN);

            assert!(Zero::is_zero(&zero));
            assert!(Zero::is_zero(&neg_zero));
            assert!(Zero::is_zero(&Scaled::<F>::default()));
            assert!(One::is_one(&one));
            assert_eq!(zero, neg_zero);
            assert_eq!(huge - huge, zero);
            assert_eq!((three + one) / two, two);
            assert_eq!((two - three) * three, -three);
            assert_eq!(huge / max, max);
            assert_eq!(inf, inf.shifted(10));

            let mut acc = one;

            acc += two;
            assert_eq!(acc, three);
            acc -= one;
            assert_eq!(acc, two);
            acc *= three;
            assert_eq!(acc, Scaled::from(F::from_f64(6.0)));
            acc /= two;
            assert_eq!(acc, three);

            // Ordering covers -Inf < -huge < -max < -tiny < 0 < tiny < max < huge < +Inf.
            let ordered = [
                neg_inf, -huge, -max, -one, -tiny, zero, tiny, one, max, huge, inf,
            ];

            for (i, &left) in ordered.iter().enumerate() {
                assert!(left.partial_cmp(&nan).is_none());
                assert!(nan.partial_cmp(&left).is_none());
                assert_ne!(left, nan);

                for (j, &right) in ordered.iter().enumerate() {
                    assert_eq!(left.partial_cmp(&right), Some(i.cmp(&j)));
                    assert_eq!(left == right, i == j);
                    assert_eq!(left < right, i < j);
                }
            }

            assert_ne!(nan, nan);

            // Scaled<F> satisfies Real (and Field/Scalar).
            assert_eq!(harmonic_mean(max, max), max);
            assert_eq!(harmonic_mean(huge, huge), huge);
        }

        check::<f32>();
        check::<f64>();
    }

    #[cfg(feature = "serde")]
    #[test]
    fn scaled_serde_roundtrip_and_normalization_invariant() {
        // Dyadic fractions round-trip bit-for-bit even at extreme extended exponents.
        for value in [
            Scaled::new(0.0_f64),
            Scaled::new(-0.0_f64),
            Scaled::new(1.5_f64),
            Scaled::new(-3.25_f64),
            Scaled::new(1.75_f64).shifted(5000),
            Scaled::new(f64::MIN_POSITIVE).shifted(-5000),
        ] {
            let json = serde_json::to_string(&value).unwrap();
            let back: Scaled<f64> = serde_json::from_str(&json).unwrap();

            assert_eq!(
                back.into_parts().0.to_bits(),
                value.into_parts().0.to_bits()
            );
            assert_eq!(back.into_parts().1, value.into_parts().1);
        }

        // Near-binade values (f64::MAX fraction is 2 - 2^-52) stay normalized and within 1 ULP.
        let huge_64 = Scaled::new(f64::MAX).shifted(5000);
        let huge_64_back: Scaled<f64> =
            serde_json::from_str(&serde_json::to_string(&huge_64).unwrap()).unwrap();

        assert!((1.0..2.0).contains(&huge_64_back.into_parts().0.abs()));
        assert!((huge_64_back.ratio(huge_64) - 1.0).abs() <= f64::EPSILON);

        let big_f32 = Scaled::new(1.75_f32).shifted(1000);
        let json32 = serde_json::to_string(&big_f32).unwrap();
        let back32: Scaled<f32> = serde_json::from_str(&json32).unwrap();

        assert_eq!(back32.into_parts(), big_f32.into_parts());

        // Unnormalized wire inputs are re-normalized so ordering and equality hold.
        let unnorm: Scaled<f64> =
            serde_json::from_str(r#"{"fraction":4.0,"exponent":10}"#).unwrap();

        assert_eq!(unnorm.into_parts(), (1.0, 12));
        assert_eq!(unnorm, Scaled::new(4096.0));

        let unnorm_zero: Scaled<f64> =
            serde_json::from_str(r#"{"fraction":-0.0,"exponent":99}"#).unwrap();

        assert_eq!(unnorm_zero.into_parts().0.to_bits(), (-0.0_f64).to_bits());
        assert_eq!(unnorm_zero.into_parts().1, 0);
    }
}

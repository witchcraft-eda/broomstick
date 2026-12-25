//! Double-single (`f32` pair, ~48-bit) compensated arithmetic.
//!
//! Represents a real number as the unevaluated sum `hi + lo` of two non-overlapping
//! IEEE-754 `f32` words, matching standard GPU `float2` double-single arithmetic
//! while executing exact Knuth/Dekker error-free transformations in single precision.

use core::cmp::Ordering;
use core::fmt::{self, Display, LowerExp, UpperExp};
use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use super::{fast_two_sum, two_prod, two_sum};
use crate::{Arithmetic, Elementary, Field, One, Zero};

/// A leading `f32` value and its signed `f32` rounding correction (~48-bit precision).
///
/// Operations use exact single-precision Knuth/Dekker error-free transforms,
/// keeping both words strictly in `f32` (matching GPU `float2` double-single
/// kernels). The leading word follows binary32 for overflow, division by zero,
/// and non-finite operands; a non-finite result has a zero correction.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
#[must_use]
pub struct DoubleSingle {
    hi: f32,
    lo: f32,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for DoubleSingle {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        #[serde(rename = "DoubleSingle")]
        struct RawDoubleSingle {
            hi: f32,
            lo: f32,
        }

        let raw = RawDoubleSingle::deserialize(deserializer)?;

        Ok(Self::new(raw.hi, raw.lo))
    }
}

impl From<f32> for DoubleSingle {
    #[inline]
    fn from(hi: f32) -> Self {
        Self { hi, lo: 0.0 }
    }
}

impl DoubleSingle {
    /// Construct from a leading `f32` word and its non-overlapping correction.
    #[inline]
    pub const fn new(hi: f32, lo: f32) -> Self {
        Self {
            hi,
            lo: if hi.is_finite() { lo } else { 0.0 },
        }
    }

    /// Split an `f64` value into its closest ~48-bit `DoubleSingle` representation.
    ///
    /// Values outside the finite `f32` range saturate to signed infinity with zero
    /// low word; `NaN` and signed zeros are preserved.
    #[inline]
    pub const fn from_f64(value: f64) -> Self {
        let hi = value as f32;

        if !hi.is_finite() {
            return Self { hi, lo: 0.0 };
        }

        let lo = (value - (hi as f64)) as f32;

        Self::new(hi, lo)
    }

    /// Reconstruct the exact sum `hi + lo` as an `f64`.
    ///
    /// Because `DoubleSingle` carries at most 48 bits of significand while `f64`
    /// carries 53 bits, finite non-overlapping `DoubleSingle` values convert to
    /// `f64` without rounding error.
    #[inline]
    #[must_use]
    pub const fn to_f64(self) -> f64 {
        if !self.hi.is_finite() {
            return self.hi as f64;
        }

        (self.hi as f64) + (self.lo as f64)
    }

    /// Return the leading, rounded `f32` word.
    #[inline]
    #[must_use]
    pub const fn rounded(self) -> f32 {
        self.hi
    }

    /// Return the signed low `f32` word.
    #[inline]
    #[must_use]
    pub const fn lo(self) -> f32 {
        self.lo
    }

    /// Divide both words by two.
    #[inline]
    pub const fn halved(self) -> Self {
        Self {
            hi: self.hi * 0.5,
            lo: self.lo * 0.5,
        }
    }

    /// Return the absolute value, preserving both words.
    #[inline]
    pub const fn abs(self) -> Self {
        if !self.hi.is_finite() {
            Self {
                hi: self.hi.abs(),
                lo: 0.0,
            }
        } else if self.hi == 0.0 {
            Self {
                hi: 0.0,
                lo: self.lo.abs(),
            }
        } else if self.hi < 0.0 {
            Self {
                hi: -self.hi,
                lo: -self.lo,
            }
        } else {
            self
        }
    }

    /// Compute the square root to double-single (~48-bit) precision using pure
    /// `f32` error-free transforms.
    ///
    /// Negative inputs yield `NaN` and signed zeros are preserved.
    #[inline]
    pub fn sqrt(self) -> Self {
        const HIGH_LIMIT: f32 = 1.0e32;
        const LOW_LIMIT: f32 = 1.0e-32;
        const SCALE_UP: f32 = 16_777_216.0; // 2^24
        const SCALE_DOWN: f32 = 1.0 / 16_777_216.0;
        const HALF_UP: f32 = 4_096.0; // 2^12
        const HALF_DOWN: f32 = 1.0 / 4_096.0;

        if self.hi.is_nan() || self.lo.is_nan() {
            return Self::from(f32::NAN);
        }

        if self.hi < 0.0 || (self.hi == 0.0 && self.lo < 0.0) {
            return Self::from(f32::NAN);
        }

        if self.hi == 0.0 {
            return if self.lo == 0.0 {
                Self {
                    hi: Elementary::sqrt(self.hi),
                    lo: 0.0,
                }
            } else {
                Self::from(self.lo).sqrt()
            };
        }

        if !self.hi.is_finite() {
            return Self::from(self.hi);
        }

        let (scaled, unscale) = if self.hi > HIGH_LIMIT {
            (
                Self::new(self.hi * SCALE_DOWN, self.lo * SCALE_DOWN),
                HALF_UP,
            )
        } else if self.hi < LOW_LIMIT {
            (Self::new(self.hi * SCALE_UP, self.lo * SCALE_UP), HALF_DOWN)
        } else {
            (self, 1.0)
        };

        let x = Elementary::sqrt(scaled.hi);
        let (x2_hi, x2_lo) = two_prod(x, x);
        let remainder = (scaled.hi - x2_hi) + (scaled.lo - x2_lo);
        let (hi, lo) = fast_two_sum(x, remainder / (x + x));

        if unscale == 1.0 {
            Self::new(hi, lo)
        } else {
            Self::new(hi * unscale, lo * unscale)
        }
    }

    /// Raise this value to an integer power via binary exponentiation.
    pub fn powi(self, exponent: i32) -> Self {
        if exponent == 0 {
            return Self::ONE;
        }

        if !self.hi.is_finite() || self.is_zero() {
            return Self::from(Elementary::powi(self.hi, exponent));
        }

        let abs_exp = exponent.unsigned_abs();

        if exponent < 0 {
            if self.hi.abs() < 1.0 {
                return pow_u32(Self::ONE / self, abs_exp);
            }

            let pos = pow_u32(self, abs_exp);

            if pos.hi.is_finite() {
                return Self::ONE / pos;
            }

            return pow_u32(Self::ONE / self, abs_exp);
        }

        pow_u32(self, abs_exp)
    }

    #[inline]
    fn product_parts(self, rhs: Self) -> (f32, f32) {
        let (product, error) = two_prod(self.hi, rhs.hi);
        let cross = Arithmetic::mul_add(self.hi, rhs.lo, self.lo * rhs.hi);

        (product, error + cross)
    }

    /// Combine both products before renormalizing the result.
    #[inline]
    pub fn product_sum(a: Self, b: Self, c: Self, d: Self) -> Self {
        let (p, ep) = a.product_parts(b);
        let (q, eq) = c.product_parts(d);

        Self::sum_parts(p, q, ep, eq)
    }

    #[inline]
    fn sum_parts(a: f32, b: f32, a_lo: f32, b_lo: f32) -> Self {
        let (s1, s2) = two_sum(a, b);

        if !s1.is_finite() {
            return Self::from(s1);
        }

        if s1 == 0.0 && s2 == 0.0 && a_lo == 0.0 && b_lo == 0.0 {
            return Self { hi: s1, lo: 0.0 };
        }

        let (t1, t2) = two_sum(a_lo, b_lo);
        let (v_hi, v_lo) = two_sum(s1, s2 + t1);
        let (hi, lo) = two_sum(v_hi, t2 + v_lo);

        Self::new(hi, lo)
    }
}

fn pow_u32(mut base: DoubleSingle, mut exp: u32) -> DoubleSingle {
    let mut acc = DoubleSingle::ONE;

    while exp != 0 {
        if exp & 1 != 0 {
            acc *= base;
        }

        exp >>= 1;

        if exp != 0 {
            base *= base;
        }
    }

    acc
}

impl Add for DoubleSingle {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self::sum_parts(self.hi, rhs.hi, self.lo, rhs.lo)
    }
}

impl Neg for DoubleSingle {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self {
        Self {
            hi: -self.hi,
            lo: -self.lo,
        }
    }
}

impl Sub for DoubleSingle {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        self + (-rhs)
    }
}

impl Mul for DoubleSingle {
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

impl Div for DoubleSingle {
    type Output = Self;

    #[inline]
    fn div(self, rhs: Self) -> Self {
        if self.hi == 0.0 && self.lo != 0.0 {
            return Self::from(self.lo) / rhs;
        }

        let q = self.hi / rhs.hi;

        if !q.is_finite() || !rhs.hi.is_finite() || self.hi == 0.0 {
            return Self::from(q);
        }

        let remainder =
            Arithmetic::mul_add(-q, rhs.hi, self.hi) + Arithmetic::mul_add(-q, rhs.lo, self.lo);
        let (hi, lo) = fast_two_sum(q, remainder / rhs.hi);

        Self::new(hi, lo)
    }
}

impl Default for DoubleSingle {
    #[inline]
    fn default() -> Self {
        Self::ZERO
    }
}

impl PartialEq for DoubleSingle {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.hi == other.hi && self.lo == other.lo
    }
}

impl PartialOrd for DoubleSingle {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        if self.hi.is_nan() || self.lo.is_nan() || other.hi.is_nan() || other.lo.is_nan() {
            return None;
        }

        match self.hi.partial_cmp(&other.hi)? {
            Ordering::Equal => self.lo.partial_cmp(&other.lo),
            ordering => Some(ordering),
        }
    }
}

impl AddAssign for DoubleSingle {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

impl SubAssign for DoubleSingle {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}

impl MulAssign for DoubleSingle {
    #[inline]
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

impl DivAssign for DoubleSingle {
    #[inline]
    fn div_assign(&mut self, rhs: Self) {
        *self = *self / rhs;
    }
}

impl Zero for DoubleSingle {
    const ZERO: Self = Self { hi: 0.0, lo: 0.0 };

    #[inline]
    fn is_zero(&self) -> bool {
        self.hi == 0.0 && self.lo == 0.0
    }
}

impl One for DoubleSingle {
    const ONE: Self = Self { hi: 1.0, lo: 0.0 };

    #[inline]
    fn is_one(&self) -> bool {
        self.hi == 1.0 && self.lo == 0.0
    }
}

impl Field for DoubleSingle {}

impl Display for DoubleSingle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        Display::fmt(&self.to_f64(), f)
    }
}

impl LowerExp for DoubleSingle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        LowerExp::fmt(&self.to_f64(), f)
    }
}

impl UpperExp for DoubleSingle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        UpperExp::fmt(&self.to_f64(), f)
    }
}

#[cfg(test)]
mod tests {
    use super::DoubleSingle as DS;
    use crate::{One, Real, Zero};

    #[test]
    fn double_single_preserves_48_bit_precision_and_f64_conversions() {
        let pi = DS::from_f64(core::f64::consts::PI);

        assert!((pi.to_f64() - core::f64::consts::PI).abs() <= 1.0e-14);

        let one = DS::ONE;
        let tiny = f32::EPSILON / 4.0;
        let factor = one + DS::from(tiny);

        assert_eq!((factor - one).rounded(), tiny);
        assert!(((factor * factor - one).to_f64() - 2.0 * f64::from(tiny)).abs() <= 1.0e-14);
        assert!(((one / factor - one).to_f64() + f64::from(tiny)).abs() <= 1.0e-14);

        // Accurate addition across high-word cancellation.
        let a = DS::new(1.0e8_f32, 1.0_f32);
        let b = DS::new(-1.0e8_f32, 1.0e-8_f32);
        let sum = a + b;

        assert_eq!(sum.rounded(), 1.0_f32);
        assert_eq!(sum.lo(), 1.0e-8_f32);
    }

    #[test]
    fn double_single_sqrt_powi_ordering_and_real_traits() {
        fn harmonic_mean<R: Real>(a: R, b: R) -> R {
            let two = R::ONE + R::ONE;
            (two * a * b) / (a + b)
        }

        let two = DS::from(2.0_f32);
        let root2 = two.sqrt();

        assert!((root2.to_f64() - core::f64::consts::SQRT_2).abs() <= 1.0e-14);
        assert!((root2 * root2 - two).to_f64().abs() <= 1.0e-13);

        // Extreme exponents in f32 range.
        let big_f32 = 1.0e36_f32;
        let big = DS::from(big_f32);
        let big_root = big.sqrt();
        let big_exact = f64::from(big_f32).sqrt();

        assert!(((big_root.to_f64() - big_exact).abs() / big_exact) <= 1.0e-13);

        let small_f32 = 1.0e-36_f32;
        let small = DS::from(small_f32);
        let small_root = small.sqrt();
        let small_exact = f64::from(small_f32).sqrt();

        assert!(((small_root.to_f64() - small_exact).abs() / small_exact) <= 1.0e-13);

        // powi and negative powers.
        let base = DS::from_f64(1.000_01);
        let p = base.powi(10);
        let p_inv = base.powi(-10);

        assert!((p * p_inv - DS::ONE).to_f64().abs() <= 1.0e-13);

        // Ordering, Real trait, and exceptional values.
        let eps = f32::EPSILON / 4.0;
        let lo = DS::ONE - DS::from(eps);
        let hi = DS::ONE + DS::from(eps);

        assert!(lo < DS::ONE && DS::ONE < hi);
        assert!((harmonic_mean(lo, hi) - DS::ONE).to_f64().abs() <= 1.0e-14);
        assert!(DS::from(-1.0_f32).sqrt().rounded().is_nan());
        assert_eq!(
            DS::from(-0.0_f32).sqrt().rounded().to_bits(),
            (-0.0_f32).to_bits()
        );
        assert_eq!(DS::from_f64(1.0e100).rounded(), f32::INFINITY);
        assert_eq!(DS::from_f64(1.0e100).lo(), 0.0);
        assert!(DS::ZERO.is_zero());
        assert!(DS::ONE.is_one());
    }

    #[cfg(feature = "serde")]
    #[test]
    fn double_single_serde_roundtrip() {
        let val = DS::from_f64(core::f64::consts::PI);
        let json = serde_json::to_string(&val).unwrap();
        let back: DS = serde_json::from_str(&json).unwrap();

        assert_eq!(back.rounded().to_bits(), val.rounded().to_bits());
        assert_eq!(back.lo().to_bits(), val.lo().to_bits());
    }
}

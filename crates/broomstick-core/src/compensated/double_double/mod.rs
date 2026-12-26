//! Double-double (`f64` pair, ~106-bit) compensated arithmetic and elementary functions.

use core::cmp::Ordering;
use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use super::{fast_two_sum, two_prod, two_sum};
use crate::scaled::{decompose, scale_pow2};
use crate::{Arithmetic, Elementary, Field, Float, One, Zero};

mod fmt_decimal;
#[cfg(test)]
mod tests;

/// Three-word decomposition of `ln(2)` (~159 bits) for range reduction.
const LN2_HI: f64 = core::f64::consts::LN_2;
const LN2_MID: f64 = 2.319_046_813_846_299_6e-17;
const LN2_LO: f64 = 5.707_708_438_416_212e-34;

/// Three-word decomposition of `π/2` (~159 bits) for range reduction.
const PIO2_HI: f64 = core::f64::consts::FRAC_PI_2;
const PIO2_MID: f64 = 6.123_233_995_736_766e-17;
const PIO2_LO: f64 = -1.497_384_904_859_169_8e-33;

/// Exact 106-bit `π/2`.
pub(crate) const DD_FRAC_PI_2: DoubleDouble = DoubleDouble::new(PIO2_HI, PIO2_MID);

/// Exact 106-bit `π`.
pub(crate) const DD_PI: DoubleDouble =
    DoubleDouble::new(core::f64::consts::PI, 1.224_646_799_147_353_2e-16);

/// Exact 106-bit `ln(2)`.
pub(crate) const DD_LN_2: DoubleDouble = DoubleDouble::new(LN2_HI, LN2_MID);

/// Exact 106-bit `1/n` for `n = 1..=14` used in Taylor recurrences.
const INV_INT: [DoubleDouble; 15] = [
    DoubleDouble::ZERO,
    DoubleDouble::ONE,
    DoubleDouble::new(0.5, 0.0),
    DoubleDouble::new(0.333_333_333_333_333_3, 1.850_371_707_708_594e-17),
    DoubleDouble::new(0.25, 0.0),
    DoubleDouble::new(0.2, -1.110_223_024_625_156_6e-17),
    DoubleDouble::new(0.166_666_666_666_666_66, 9.251_858_538_542_97e-18),
    DoubleDouble::new(0.142_857_142_857_142_85, 7.930_164_461_608_26e-18),
    DoubleDouble::new(0.125, 0.0),
    DoubleDouble::new(0.111_111_111_111_111_1, 6.167_905_692_361_980_4e-18),
    DoubleDouble::new(0.1, -5.551_115_123_125_783e-18),
    DoubleDouble::new(0.090_909_090_909_090_91, -2.523_234_146_875_356e-18),
    DoubleDouble::new(0.083_333_333_333_333_33, 4.625_929_269_271_485e-18),
    DoubleDouble::new(0.076_923_076_923_076_93, -4.270_088_556_250_602e-18),
    DoubleDouble::new(0.071_428_571_428_571_42, 3.965_082_230_804_13e-18),
];

/// A leading `f64` value and its signed rounding correction (~106-bit precision).
///
/// Each operation folds the correction back into the leading word and retains
/// the residual. The leading word follows binary64 for overflow, division by
/// zero, and non-finite operands; a non-finite result has a zero correction.
/// In particular, nonzero divided by signed zero produces a signed infinity,
/// while indeterminate operations such as zero divided by zero produce NaN.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
#[must_use]
pub struct DoubleDouble {
    hi: f64,
    lo: f64,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for DoubleDouble {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        #[serde(rename = "DoubleDouble")]
        struct RawDoubleDouble {
            hi: f64,
            lo: f64,
        }

        let raw = RawDoubleDouble::deserialize(deserializer)?;

        Ok(Self::new(raw.hi, raw.lo))
    }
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
        Self::new(scale_pow2(self.hi, by), scale_pow2(self.lo, by))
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

    /// Raise this value to an integer power via binary exponentiation.
    ///
    /// A zero exponent returns one. Negative exponents invert the operand or
    /// positive power while avoiding premature underflow.
    pub fn powi(self, exponent: i32) -> Self {
        if exponent == 0 {
            return Self::ONE;
        }

        if !self.hi.is_finite() {
            return Self::from(Elementary::powi(self.hi, exponent));
        }

        if self.is_zero() {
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

            // Positive power overflowed (e.g. 2^1025), yet its reciprocal may still
            // fit in the subnormal range (2^-1025).
            return pow_u32(Self::ONE / self, abs_exp);
        }

        pow_u32(self, abs_exp)
    }

    /// Compute the Euclidean norm `sqrt(self^2 + other^2)` to double-double
    /// precision without intermediate overflow or underflow.
    ///
    /// Follows IEEE 754 `hypot`: if either operand is infinite, returns `+inf`
    /// even when the other is `NaN`.
    pub fn hypot(self, other: Self) -> Self {
        if self.hi.is_infinite() || other.hi.is_infinite() {
            return Self::from(f64::INFINITY);
        }

        if self.hi.is_nan() || self.lo.is_nan() || other.hi.is_nan() || other.lo.is_nan() {
            return Self::from(f64::NAN);
        }

        let a = self.abs();
        let b = other.abs();

        if a.is_zero() {
            return b;
        }

        if b.is_zero() {
            return a;
        }

        let (_, ea) = decompose(if a.hi != 0.0 { a.hi } else { a.lo });
        let (_, eb) = decompose(if b.hi != 0.0 { b.hi } else { b.lo });
        let scale = ea.max(eb);

        let sa = a.shifted(-scale);
        let sb = b.shifted(-scale);

        (sa * sa + sb * sb).sqrt().shifted(scale)
    }

    /// Compute the square root to double-double precision.
    /// Negative inputs yield NaN and signed zeros are preserved.
    #[inline]
    pub fn sqrt(self) -> Self {
        // Keep `x * x` and its residual strictly inside the normal range.
        const HIGH_LIMIT: f64 = 1.0e280;
        const LOW_LIMIT: f64 = 1.0e-280;

        if self.hi.is_nan() || self.lo.is_nan() {
            return Self::from(f64::NAN);
        }

        if self.hi < 0.0 || (self.hi == 0.0 && self.lo < 0.0) {
            return Self::from(f64::NAN);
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
            (self.shifted(-200), 100)
        } else if self.hi < LOW_LIMIT {
            (self.shifted(1100), -550)
        } else {
            (self, 0)
        };

        let x = Elementary::sqrt(scaled.hi);
        let (x2_hi, x2_lo) = two_prod(x, x);
        let remainder = (scaled.hi - x2_hi) + (scaled.lo - x2_lo);
        let (hi, lo) = fast_two_sum(x, remainder / (x + x));
        let root = Self::new(hi, lo);

        if unscale == 0 {
            root
        } else {
            root.shifted(unscale)
        }
    }

    /// Compute `exp(self)` to double-double (~105-bit) precision.
    pub fn exp(self) -> Self {
        if self.hi.is_nan() || self.lo.is_nan() {
            return Self::from(f64::NAN);
        }

        if self.hi.is_infinite() {
            return if self.hi.is_sign_positive() {
                Self::from(f64::INFINITY)
            } else {
                Self::ZERO
            };
        }

        if self.is_zero() {
            return Self::ONE;
        }

        if self.hi > 710.0 {
            return Self::from(f64::INFINITY);
        }

        if self.hi < -746.0 {
            return Self::ZERO;
        }

        let k = Float::round(self.hi * core::f64::consts::LOG2_E);
        let k_i32 = k as i32;
        let r = (self - Self::from(k) * DD_LN_2) - Self::from(k * LN2_LO);

        let em1 = exp_m1_reduced(r);
        let mantissa = Self::ONE + em1;

        if k_i32 == 0 {
            mantissa
        } else {
            mantissa.shifted(k_i32)
        }
    }

    /// Compute `exp(self) - 1` to double-double precision without cancellation
    /// near zero.
    pub fn exp_m1(self) -> Self {
        if !self.hi.is_finite() || self.is_zero() {
            return if self.is_zero() {
                self
            } else if self.hi == f64::NEG_INFINITY {
                Self::from(-1.0)
            } else {
                Self::from(self.hi)
            };
        }

        if self.hi.abs() <= 0.35 {
            return exp_m1_reduced(self);
        }

        self.exp() - Self::ONE
    }

    /// Compute the natural logarithm `ln(self)` to double-double (~105-bit) precision.
    pub fn ln(self) -> Self {
        if self.hi.is_nan() || self.lo.is_nan() {
            return Self::from(f64::NAN);
        }

        if self.hi < 0.0 || (self.hi == 0.0 && self.lo < 0.0) {
            return Self::from(f64::NAN);
        }

        if self.is_zero() {
            return Self::from(f64::NEG_INFINITY);
        }

        if self.hi.is_infinite() {
            return Self::from(f64::INFINITY);
        }

        if self.hi == 0.0 {
            return Self::from(self.lo).ln();
        }

        let (_, mut e) = decompose(self.hi);
        let mut m = self.shifted(-e);

        if m.hi > core::f64::consts::SQRT_2 {
            m = m.halved();
            e += 1;
        }

        let d = m - Self::ONE;
        let ln_m = if d.abs().hi < 0.0625 {
            // Direct atanh series avoids any cancellation in `m - exp(y0)` near 1.
            let u = d / (Self::from(2.0) + d);
            let u2 = u * u;
            let mut sum = Self::ZERO;
            let mut k = 16_i32;

            while k >= 0 {
                let recip = Self::ONE / Self::from(f64::from(2 * k + 1));
                sum = sum * u2 + recip;
                k -= 1;
            }

            (u * sum).shifted(1)
        } else {
            let y0 = Self::from(Elementary::ln(m.hi));
            let ey = y0.exp();
            let t = (m - ey) / (m + ey);

            y0 + t.shifted(1)
        };

        if e == 0 {
            ln_m
        } else {
            let ef = f64::from(e);

            (ln_m + Self::from(ef) * DD_LN_2) + Self::from(ef * LN2_LO)
        }
    }

    /// Compute `ln(1 + self)` to double-double precision without cancellation
    /// near zero.
    pub fn ln_1p(self) -> Self {
        if self.hi.is_nan() || self.lo.is_nan() {
            return Self::from(f64::NAN);
        }

        if self.is_zero() {
            return self;
        }

        if self.hi.abs() < 1.0e-20 {
            return self - (self * self).halved();
        }

        if self.hi.abs() < 0.0625 {
            let u = self / (Self::from(2.0) + self);
            let u2 = u * u;
            let mut sum = Self::ZERO;
            let mut k = 16_i32;

            while k >= 0 {
                let recip = Self::ONE / Self::from(f64::from(2 * k + 1));
                sum = sum * u2 + recip;
                k -= 1;
            }

            return (u * sum).shifted(1);
        }

        (Self::ONE + self).ln()
    }

    /// Compute `(sin(self), cos(self))` simultaneously to double-double (~105-bit) precision.
    pub fn sin_cos(self) -> (Self, Self) {
        if !self.hi.is_finite() || self.lo.is_nan() {
            let nan = Self::from(f64::NAN);
            return (nan, nan);
        }

        if self.is_zero() {
            return (self, Self::ONE);
        }

        // Below 1e-18, x^2/2 < 5e-37 << 2^-106; avoiding `.shifted(-5)`
        // also prevents subnormal inputs from losing bits before angle doubling.
        if self.hi.abs() < 1.0e-18 {
            return (self, Self::ONE);
        }

        let (q, r) = reduce_pio2_dd(self);

        // Halve 5 times so |u| <= pi/128 ~ 0.02454.
        let u = r.shifted(-5);
        let u2 = u * u;
        let neg_u2 = -u2;

        // sin(u) = u * (1 - u^2/3! + u^4/5! - ... + u^12/13!)
        let mut s = Self::ONE;
        let mut k = 13_usize;

        while k >= 3 {
            s = Self::ONE + (s * neg_u2) * INV_INT[k] * INV_INT[k - 1];
            k -= 2;
        }

        s *= u;

        // 1 - cos(u) = u^2/2! - u^4/4! + ... - u^14/14!
        let mut cm = Self::ONE;
        let mut m = 14_usize;

        while m >= 4 {
            cm = Self::ONE + (cm * neg_u2) * INV_INT[m] * INV_INT[m - 1];
            m -= 2;
        }

        cm = (cm * u2).halved();

        // Five angle doublings using 1 - cos(2θ) = 2 sin²(θ) to avoid cancellation.
        for _ in 0..5 {
            let c = Self::ONE - cm;
            let s_next = (s * c).shifted(1);
            let cm_next = (s * s).shifted(1);

            s = s_next;
            cm = cm_next;
        }

        let c = Self::ONE - cm;

        match q & 3 {
            0 => (s, c),
            1 => (c, -s),
            2 => (-s, -c),
            _ => (-c, s),
        }
    }

    /// Compute `sin(self)` to double-double precision.
    #[inline]
    pub fn sin(self) -> Self {
        self.sin_cos().0
    }

    /// Compute `cos(self)` to double-double precision.
    #[inline]
    pub fn cos(self) -> Self {
        self.sin_cos().1
    }

    /// Compute the principal inverse tangent `atan(self)` to double-double (~105-bit) precision.
    pub fn atan(self) -> Self {
        if self.hi.is_nan() || self.lo.is_nan() {
            return Self::from(f64::NAN);
        }

        if self.is_zero() {
            return self;
        }

        let negative = !self.is_nonnegative();
        let mut x = self.abs();

        if x.hi.is_infinite() {
            return if negative {
                -DD_FRAC_PI_2
            } else {
                DD_FRAC_PI_2
            };
        }

        let invert = x.hi > 1.0;

        if invert {
            x = Self::ONE / x;
        }

        let mut y = if x.hi < 1.0e-10 {
            let x2 = x * x;

            x * (Self::ONE - x2 * (INV_INT[3] - x2 * INV_INT[5]))
        } else {
            let y0 = Self::from(Elementary::atan(x.hi));
            let (s, c) = y0.sin_cos();

            // One Newton step on tan(y) = x: y1 = y0 + cos(y0) * (x * cos(y0) - sin(y0)).
            y0 + c * (c * x - s)
        };

        if invert {
            y = DD_FRAC_PI_2 - y;
        }

        if negative { -y } else { y }
    }

    /// Compute the four-quadrant inverse tangent `atan2(self, x)` to double-double precision.
    pub fn atan2(self, x: Self) -> Self {
        if self.hi.is_nan() || self.lo.is_nan() || x.hi.is_nan() || x.lo.is_nan() {
            return Self::from(f64::NAN);
        }

        if self.hi.is_infinite() {
            let angle = if x.hi.is_infinite() {
                if x.hi.is_sign_positive() {
                    DD_FRAC_PI_2.halved()
                } else {
                    DD_FRAC_PI_2.halved() * Self::from(3.0)
                }
            } else {
                DD_FRAC_PI_2
            };

            return if self.hi.is_sign_negative() {
                -angle
            } else {
                angle
            };
        }

        if x > Self::ZERO {
            (self / x).atan()
        } else if x < Self::ZERO {
            let base = (self / x).atan();

            if !self.is_nonnegative() {
                base - DD_PI
            } else {
                base + DD_PI
            }
        } else if self > Self::ZERO {
            DD_FRAC_PI_2
        } else if self < Self::ZERO {
            -DD_FRAC_PI_2
        } else if x.hi.is_sign_negative() {
            if self.hi.is_sign_negative() {
                -DD_PI
            } else {
                DD_PI
            }
        } else {
            self
        }
    }

    #[inline]
    fn product_parts(self, rhs: Self) -> (f64, f64) {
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

    /// Accurate two-word addition (`ieee_add`) preserving both low words even
    /// when `a + b` cancels completely.
    #[inline]
    fn sum_parts(a: f64, b: f64, a_lo: f64, b_lo: f64) -> Self {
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

/// Evaluate `exp(r) - 1` for `|r| <= 0.35` via 5 halvings and degree-13 Taylor series.
fn exp_m1_reduced(r: DoubleDouble) -> DoubleDouble {
    if r.hi.abs() < 1.0e-20 {
        return r + (r * r).halved();
    }

    let u = r.shifted(-5);
    let mut sum = DoubleDouble::ONE;
    let mut k = 13_usize;

    while k >= 2 {
        sum = DoubleDouble::ONE + (sum * u) * INV_INT[k];
        k -= 1;
    }

    let mut e = u * sum;

    // Five squaring steps using expm1(2x) = 2*expm1(x) + expm1(x)^2.
    for _ in 0..5 {
        e = e.shifted(1) + e * e;
    }

    e
}

fn pow_u32(mut base: DoubleDouble, mut exp: u32) -> DoubleDouble {
    let mut acc = DoubleDouble::ONE;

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

/// Exact Payne–Hanek reduction of a single finite `f64` (`|x| >= 2^25`) into
/// `(quadrant, r)` with `quadrant in 0..4` and `r in [-π/4, π/4]` to ~106 bits.
fn payne_hanek_f64_dd(x: f64) -> (i32, DoubleDouble) {
    // Word 0 is the integer part (0); word k (k >= 1) is floor(2^(64k) / (2π)) mod 2^64.
    const INV_TAU: [u64; 20] = [
        0x0000_0000_0000_0000,
        0x28be_60db_9391_054a,
        0x7f09_d5f4_7d4d_3770,
        0x36d8_a566_4f10_e410,
        0x7f94_58ea_f7ae_f158,
        0x6dc9_1b8e_9093_74b8,
        0x0192_4bba_8274_6487,
        0x3f87_7ac7_2c4a_69cf,
        0xba20_8d7d_4bae_d121,
        0x3a67_1c09_ad17_df90,
        0x4e64_758e_60d4_ce7d,
        0x2721_17e2_ef7e_4a0e,
        0xc7fe_25ff_f781_6603,
        0xfbcb_c462_d682_9b47,
        0xdb4d_9fb3_c9f2_c26d,
        0xd3d1_8fd9_a797_fa8b,
        0x5d49_eeb1_faf9_7c5e,
        0xcf41_ce7d_e294_a4ba,
        0x9afe_d7ec_47e3_5742,
        0x1580_cc11_bf1e_daea,
    ];

    let bits = x.abs().to_bits();
    let significand = u128::from((bits & ((1_u64 << 52) - 1)) | (1_u64 << 52));
    let exponent = ((bits >> 52) as usize) - 1023;
    let start = 64 + exponent - 52;
    let words = &INV_TAU[start / 64..];
    let shift = start % 64;

    let word = |i: usize| {
        let pair = (u128::from(words[i]) << 64) | u128::from(words[i + 1]);
        (pair << shift) >> 64
    };

    let high = (word(0) << 64) | word(1);
    let carry = (word(2) * significand) >> 64;
    let turns = high.wrapping_mul(significand).wrapping_add(carry);
    let turns = if x.is_sign_negative() {
        turns.wrapping_neg()
    } else {
        turns
    };

    let quadrant = (turns.wrapping_add(1_u128 << 125) >> 126) as i32;
    let remainder = (turns << 2) as i128;

    // Split signed 128-bit remainder cleanly into two f64 words (~106 bits).
    let rem_hi = remainder as f64;
    let rem_lo = (remainder - (rem_hi as i128)) as f64;
    let rem_dd = DoubleDouble::new(rem_hi, rem_lo);
    let angle = (rem_dd * DD_FRAC_PI_2).shifted(-128);

    (quadrant & 3, angle)
}

fn reduce_pio2_dd(x: DoubleDouble) -> (i32, DoubleDouble) {
    if x.hi.abs() < 33_554_432.0 {
        let q_f = Float::round(x.hi * core::f64::consts::FRAC_2_PI);
        let r = (x - DoubleDouble::from(q_f) * DD_FRAC_PI_2) - DoubleDouble::from(q_f * PIO2_LO);
        let q = (Float::rem_euclid(q_f, 4.0) as i32) & 3;

        return (q, r);
    }

    let (q_hi, r_hi) = payne_hanek_f64_dd(x.hi);
    let (q_lo, r_lo) = if x.lo.abs() >= 33_554_432.0 {
        payne_hanek_f64_dd(x.lo)
    } else {
        let q_f = Float::round(x.lo * core::f64::consts::FRAC_2_PI);
        let r = (DoubleDouble::from(x.lo) - DoubleDouble::from(q_f) * DD_FRAC_PI_2)
            - DoubleDouble::from(q_f * PIO2_LO);

        ((Float::rem_euclid(q_f, 4.0) as i32) & 3, r)
    };

    let mut q = (q_hi + q_lo) & 3;
    let mut r = r_hi + r_lo;

    if r.hi > core::f64::consts::FRAC_PI_4 {
        r -= DD_FRAC_PI_2;
        q = (q + 1) & 3;
    } else if r.hi < -core::f64::consts::FRAC_PI_4 {
        r += DD_FRAC_PI_2;
        q = (q + 3) & 3;
    }

    (q, r)
}

impl Add for DoubleDouble {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self::sum_parts(self.hi, rhs.hi, self.lo, rhs.lo)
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
        if self.hi == 0.0 && self.lo != 0.0 {
            return Self::from(self.lo) / rhs;
        }

        // Refine the quotient with the remainder of both words.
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

impl Default for DoubleDouble {
    #[inline]
    fn default() -> Self {
        Self::ZERO
    }
}

impl PartialEq for DoubleDouble {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.hi == other.hi && self.lo == other.lo
    }
}

impl PartialOrd for DoubleDouble {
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

impl AddAssign for DoubleDouble {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

impl SubAssign for DoubleDouble {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}

impl MulAssign for DoubleDouble {
    #[inline]
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

impl DivAssign for DoubleDouble {
    #[inline]
    fn div_assign(&mut self, rhs: Self) {
        *self = *self / rhs;
    }
}

impl Zero for DoubleDouble {
    const ZERO: Self = Self { hi: 0.0, lo: 0.0 };

    #[inline]
    fn is_zero(&self) -> bool {
        self.hi == 0.0 && self.lo == 0.0
    }
}

impl One for DoubleDouble {
    const ONE: Self = Self { hi: 1.0, lo: 0.0 };

    #[inline]
    fn is_one(&self) -> bool {
        self.hi == 1.0 && self.lo == 0.0
    }
}

impl Field for DoubleDouble {}

//! ~212-bit (~64 decimal digits) four-limb quad-double floating-point arithmetic
//! ([`QuadDouble`]), following Hida–Li–Bailey (`qd`).
//!
//! Every operation is `#![no_std]`, `#![forbid(unsafe_code)]`, and performs
//! zero heap allocations. Elementary functions achieve `<= 1e-60` accuracy
//! (typically `< 1e-62`, > 206 bits) across their full real domains.

use core::cmp::Ordering;
use core::fmt::{self, Display};
use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use broomstick_core::compensated::DoubleDouble;
use broomstick_core::scaled::{decompose, scale_pow2};
use broomstick_core::{
    Arithmetic, BranchlessReal, Conjugate, Elementary, Field, Float, Magnitude, One, Zero,
};

use crate::expansion::{compress_in_place, fast_expansion_sum_zeroelim, two_prod, two_sum};

// ============================================================================
// High-Precision 212-Bit / 318-Bit Mathematical Constants (Python-Certified)
// ============================================================================

/// Extra 5th and 6th limbs of `π/2` extending range reduction precision to ~318 bits.
const FRAC_PI_2_TAIL: QuadDouble = QuadDouble::from_normalized_limbs([
    f64::from_bits(0x3253_1D89_CD91_28A5),
    f64::from_bits(0x2EB0_F31C_6809_BBDF),
    0.0,
    0.0,
]);

/// Extra 5th and 6th limbs of `ln(2)` extending exponential range reduction to ~318 bits.
const LN_2_TAIL: QuadDouble = QuadDouble::from_normalized_limbs([
    f64::from_bits(0xB242_3A2A_82EA_0C24),
    f64::from_bits(0x2EDD_881B_7AEB_2615),
    0.0,
    0.0,
]);

// ============================================================================
// QuadDouble Struct & Renormalization Helpers
// ============================================================================

/// Four-limb non-overlapping error-free floating-point number (~212-bit
/// significand, ~64 decimal digits of precision).
///
/// Limbs `[c0, c1, c2, c3]` are stored in decreasing order of magnitude with
/// `|c_{i+1}| <= 0.5 * ulp(c_i)` for finite values, and `[c0, 0.0, 0.0, 0.0]`
/// for non-finite values (`NaN`, `±∞`).
///
/// # Examples
///
/// ```
#[cfg_attr(any(doc, doctest), doc = "use broomstick_exact::QuadDouble;")]
#[cfg_attr(not(any(doc, doctest)), doc = "use broomstick::exact::QuadDouble;")]
///
/// // Machin's formula: π = 16*atan(1/5) - 4*atan(1/239)
/// let a = (QuadDouble::ONE / QuadDouble::from(5.0)).atan();
/// let b = (QuadDouble::ONE / QuadDouble::from(239.0)).atan();
/// let pi_machin = a * QuadDouble::from(16.0) - b * QuadDouble::from(4.0);
/// assert!((pi_machin - QuadDouble::PI).abs().to_f64() < 1e-60);
/// ```
#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
#[must_use]
pub struct QuadDouble {
    limbs: [f64; 4],
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for QuadDouble {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        #[serde(rename = "QuadDouble")]
        struct RawQuadDouble {
            limbs: [f64; 4],
        }

        let raw = RawQuadDouble::deserialize(deserializer)?;

        Ok(Self::from_limbs(raw.limbs))
    }
}

#[inline(always)]
fn three_sum(a: f64, b: f64, c: f64) -> (f64, f64, f64) {
    let (t1, t2) = two_sum(a, b);
    let (a_out, t3) = two_sum(c, t1);
    let (b_out, c_out) = two_sum(t2, t3);

    (a_out, b_out, c_out)
}

/// Renormalize 4 components into strictly non-overlapping decreasing order.
#[inline]
fn renorm4(c0: f64, c1: f64, c2: f64, c3: f64) -> [f64; 4] {
    if !c0.is_finite() {
        return [c0, 0.0, 0.0, 0.0];
    }

    let (s0, t3) = two_sum(c2, c3);
    let (s0, t2) = two_sum(c1, s0);
    let (c0_new, t1) = two_sum(c0, s0);

    if !c0_new.is_finite() {
        return [c0_new, 0.0, 0.0, 0.0];
    }

    let mut s = c0_new;
    let mut k = 0_usize;
    let mut out = [0.0_f64; 4];

    for t in [t1, t2, t3] {
        let (hi, lo) = two_sum(s, t);

        if lo != 0.0 {
            out[k] = hi;
            k += 1;
            s = lo;
        } else {
            s = hi;
        }
    }

    if k < 4 {
        out[k] = s;
    }

    out
}

/// Renormalize 5 components into 4 strictly non-overlapping decreasing limbs.
#[inline]
fn renorm5(c0: f64, c1: f64, c2: f64, c3: f64, c4: f64) -> [f64; 4] {
    if !c0.is_finite() {
        return [c0, 0.0, 0.0, 0.0];
    }

    let (s0, t4) = two_sum(c3, c4);
    let (s0, t3) = two_sum(c2, s0);
    let (s0, t2) = two_sum(c1, s0);
    let (c0_new, t1) = two_sum(c0, s0);

    if !c0_new.is_finite() {
        return [c0_new, 0.0, 0.0, 0.0];
    }

    let mut s = c0_new;
    let mut k = 0_usize;
    let mut out = [0.0_f64; 4];

    for t in [t1, t2, t3, t4] {
        let (hi, lo) = two_sum(s, t);

        if lo != 0.0 {
            out[k] = hi;
            k += 1;
            s = lo;

            if k == 4 {
                break;
            }
        } else {
            s = hi;
        }
    }

    if k < 4 {
        out[k] = s;
    }

    out
}

impl QuadDouble {
    /// Additive identity (`0`).
    pub const ZERO: Self = Self { limbs: [0.0; 4] };

    /// Multiplicative identity (`1`).
    pub const ONE: Self = Self {
        limbs: [1.0, 0.0, 0.0, 0.0],
    };

    /// Negative one (`-1`).
    pub const NEG_ONE: Self = Self {
        limbs: [-1.0, 0.0, 0.0, 0.0],
    };

    /// Machine epsilon `2^-211 ≈ 4.930380657631324e-64`.
    pub const EPSILON: Self = Self {
        limbs: [f64::from_bits(0x32C0_0000_0000_0000), 0.0, 0.0, 0.0],
    };

    /// Quiet `NaN`.
    pub const NAN: Self = Self {
        limbs: [f64::NAN, 0.0, 0.0, 0.0],
    };

    /// Positive infinity.
    pub const INFINITY: Self = Self {
        limbs: [f64::INFINITY, 0.0, 0.0, 0.0],
    };

    /// Negative infinity.
    pub const NEG_INFINITY: Self = Self {
        limbs: [f64::NEG_INFINITY, 0.0, 0.0, 0.0],
    };

    /// Archimedes' constant `π` to 212 bits (~64 decimal digits).
    pub const PI: Self = Self::from_normalized_limbs([
        f64::from_bits(0x4009_21FB_5444_2D18),
        f64::from_bits(0x3CA1_A626_3314_5C07),
        f64::from_bits(0xB92F_1976_B7ED_8FBC),
        f64::from_bits(0x35C4_CF98_E804_177D),
    ]);

    /// Full turn `τ = 2π` to 212 bits.
    pub const TAU: Self = Self::from_normalized_limbs([
        f64::from_bits(0x4019_21FB_5444_2D18),
        f64::from_bits(0x3CB1_A626_3314_5C07),
        f64::from_bits(0xB93F_1976_B7ED_8FBC),
        f64::from_bits(0x35D4_CF98_E804_177D),
    ]);

    /// Quarter turn `π / 2` to 212 bits.
    pub const FRAC_PI_2: Self = Self::from_normalized_limbs([
        f64::from_bits(0x3FF9_21FB_5444_2D18),
        f64::from_bits(0x3C91_A626_3314_5C07),
        f64::from_bits(0xB91F_1976_B7ED_8FBC),
        f64::from_bits(0x35B4_CF98_E804_177D),
    ]);

    /// Eighth turn `π / 4` to 212 bits.
    pub const FRAC_PI_4: Self = Self::from_normalized_limbs([
        f64::from_bits(0x3FE9_21FB_5444_2D18),
        f64::from_bits(0x3C81_A626_3314_5C07),
        f64::from_bits(0xB90F_1976_B7ED_8FBC),
        f64::from_bits(0x35A4_CF98_E804_177D),
    ]);

    /// Euler's number `e` to 212 bits.
    pub const E: Self = Self::from_normalized_limbs([
        f64::from_bits(0x4005_BF0A_8B14_5769),
        f64::from_bits(0x3CA4_D57E_E2B1_013A),
        f64::from_bits(0xB926_1871_3A31_D3E2),
        f64::from_bits(0x35CC_5A6D_2B53_C26D),
    ]);

    /// Natural logarithm `ln(2)` to 212 bits.
    pub const LN_2: Self = Self::from_normalized_limbs([
        f64::from_bits(0x3FE6_2E42_FEFA_39EF),
        f64::from_bits(0x3C7A_BC9E_3B39_803F),
        f64::from_bits(0x3907_B57A_079A_1934),
        f64::from_bits(0xB5AA_CE93_A4EB_E5D1),
    ]);

    /// Natural logarithm `ln(10)` to 212 bits.
    pub const LN_10: Self = Self::from_normalized_limbs([
        f64::from_bits(0x4002_6BB1_BBB5_5516),
        f64::from_bits(0xBCAF_48AD_494E_A3E9),
        f64::from_bits(0xB949_EBAE_3AE0_260C),
        f64::from_bits(0xB5E2_D103_78BE_1CF1),
    ]);

    /// Square root `√2` to 212 bits.
    pub const SQRT_2: Self = Self::from_normalized_limbs([
        f64::from_bits(0x3FF6_A09E_667F_3BCD),
        f64::from_bits(0xBC9B_DD34_13B2_6456),
        f64::from_bits(0x3935_7D3E_3ADE_C175),
        f64::from_bits(0x35B2_7750_99DA_2F59),
    ]);

    /// Reciprocal square root `1 / √2` to 212 bits.
    pub const FRAC_1_SQRT_2: Self = Self::from_normalized_limbs([
        f64::from_bits(0x3FE6_A09E_667F_3BCD),
        f64::from_bits(0xBC8B_DD34_13B2_6456),
        f64::from_bits(0x3925_7D3E_3ADE_C175),
        f64::from_bits(0x35A2_7750_99DA_2F59),
    ]);

    /// Base-2 logarithm `log2(e)` to 212 bits.
    pub const LOG2_E: Self = Self::from_normalized_limbs([
        f64::from_bits(0x3FF7_1547_652B_82FE),
        f64::from_bits(0x3C77_77D0_FFDA_0D24),
        f64::from_bits(0xB916_0BB8_A544_2AB9),
        f64::from_bits(0xB594_B52D_3BA6_D74D),
    ]);

    /// Base-10 logarithm `log10(e)` to 212 bits.
    pub const LOG10_E: Self = Self::from_normalized_limbs([
        f64::from_bits(0x3FDB_CB7B_1526_E50E),
        f64::from_bits(0x3C69_5355_BAAA_FAD3),
        f64::from_bits(0x38FE_E191_F71A_3012),
        f64::from_bits(0x3587_2688_08E8_FCB5),
    ]);

    /// Construct from pre-normalized non-overlapping limbs (for `const` initialization).
    #[inline]
    pub const fn from_normalized_limbs(limbs: [f64; 4]) -> Self {
        if !limbs[0].is_finite() {
            Self {
                limbs: [limbs[0], 0.0, 0.0, 0.0],
            }
        } else {
            Self { limbs }
        }
    }

    /// Construct from four arbitrary `f64` limbs, renormalizing into canonical
    /// non-overlapping decreasing form.
    #[inline]
    pub fn from_limbs(limbs: [f64; 4]) -> Self {
        if !limbs[0].is_finite()
            || !limbs[1].is_finite()
            || !limbs[2].is_finite()
            || !limbs[3].is_finite()
        {
            return Self::from(limbs[0] + limbs[1] + limbs[2] + limbs[3]);
        }

        Self::from(limbs[0]) + Self::from(limbs[1]) + Self::from(limbs[2]) + Self::from(limbs[3])
    }

    /// Return the four non-overlapping limbs `[c0, c1, c2, c3]`.
    #[inline]
    #[must_use]
    pub const fn limbs(self) -> [f64; 4] {
        self.limbs
    }

    /// Renormalize the four limbs in place.
    #[inline]
    pub fn renormalize(self) -> Self {
        Self::from_limbs(self.limbs)
    }

    /// Extract the leading rounded `f64`.
    #[inline]
    #[must_use]
    pub const fn to_f64(self) -> f64 {
        self.limbs[0]
    }

    /// Narrow to a ~106-bit [`DoubleDouble`] using the leading two limbs.
    #[inline]
    pub fn to_double_double(self) -> DoubleDouble {
        DoubleDouble::new(self.limbs[0], self.limbs[1])
    }

    /// Return whether the value is finite.
    #[inline]
    #[must_use]
    pub const fn is_finite(self) -> bool {
        self.limbs[0].is_finite()
    }

    /// Return whether the value is `NaN`.
    #[inline]
    #[must_use]
    pub const fn is_nan(self) -> bool {
        self.limbs[0].is_nan()
    }

    /// Return whether the value is infinite.
    #[inline]
    #[must_use]
    pub const fn is_infinite(self) -> bool {
        self.limbs[0].is_infinite()
    }

    /// Return whether the value is strictly negative (`< 0`).
    #[inline]
    #[must_use]
    pub const fn is_negative(self) -> bool {
        if self.limbs[0] != 0.0 {
            self.limbs[0] < 0.0
        } else if self.limbs[1] != 0.0 {
            self.limbs[1] < 0.0
        } else if self.limbs[2] != 0.0 {
            self.limbs[2] < 0.0
        } else {
            self.limbs[3] < 0.0
        }
    }

    /// Exact power-of-two scaling `self * 2^by` across all four limbs.
    #[inline]
    pub const fn shifted(self, by: i32) -> Self {
        if !self.limbs[0].is_finite() || by == 0 {
            return self;
        }

        let c0 = scale_pow2(self.limbs[0], by);

        if !c0.is_finite() {
            return Self {
                limbs: [c0, 0.0, 0.0, 0.0],
            };
        }

        Self {
            limbs: [
                c0,
                scale_pow2(self.limbs[1], by),
                scale_pow2(self.limbs[2], by),
                scale_pow2(self.limbs[3], by),
            ],
        }
    }

    /// Multiply by `0.5` across all four limbs.
    #[inline]
    pub const fn halved(self) -> Self {
        Self {
            limbs: [
                self.limbs[0] * 0.5,
                self.limbs[1] * 0.5,
                self.limbs[2] * 0.5,
                self.limbs[3] * 0.5,
            ],
        }
    }

    /// Full 212-bit absolute value.
    #[inline]
    pub const fn abs(self) -> Self {
        if !self.limbs[0].is_finite() {
            Self {
                limbs: [self.limbs[0].abs(), 0.0, 0.0, 0.0],
            }
        } else if self.is_negative() {
            Self {
                limbs: [
                    -self.limbs[0],
                    -self.limbs[1],
                    -self.limbs[2],
                    -self.limbs[3],
                ],
            }
        } else if self.limbs[0] == 0.0
            && self.limbs[1] == 0.0
            && self.limbs[2] == 0.0
            && self.limbs[3] == 0.0
        {
            Self::ZERO
        } else {
            self
        }
    }

    /// Return the smaller of `self` and `other`, ignoring a single `NaN`.
    #[inline]
    pub fn min(self, other: Self) -> Self {
        if self.is_nan() {
            other
        } else if other.is_nan() || self <= other {
            self
        } else {
            other
        }
    }

    /// Return the larger of `self` and `other`, ignoring a single `NaN`.
    #[inline]
    pub fn max(self, other: Self) -> Self {
        if self.is_nan() {
            other
        } else if other.is_nan() || self >= other {
            self
        } else {
            other
        }
    }

    /// Compute `self * a + b` at full quad-double precision.
    #[inline]
    pub fn mul_add(self, a: Self, b: Self) -> Self {
        self * a + b
    }

    /// Round toward negative infinity (`floor`).
    #[inline]
    pub fn floor(self) -> Self {
        if !self.is_finite() {
            return self;
        }

        let x0 = Float::floor(self.limbs[0]);

        if x0 != self.limbs[0] {
            return Self::from(x0);
        }

        let x1 = Float::floor(self.limbs[1]);

        if x1 != self.limbs[1] {
            return Self {
                limbs: renorm4(x0, x1, 0.0, 0.0),
            };
        }

        let x2 = Float::floor(self.limbs[2]);

        if x2 != self.limbs[2] {
            return Self {
                limbs: renorm4(x0, x1, x2, 0.0),
            };
        }

        let x3 = Float::floor(self.limbs[3]);

        Self {
            limbs: renorm4(x0, x1, x2, x3),
        }
    }

    /// Round toward positive infinity (`ceil`).
    #[inline]
    pub fn ceil(self) -> Self {
        if !self.is_finite() {
            return self;
        }

        let x0 = Float::ceil(self.limbs[0]);

        if x0 != self.limbs[0] {
            return Self::from(x0);
        }

        let x1 = Float::ceil(self.limbs[1]);

        if x1 != self.limbs[1] {
            return Self {
                limbs: renorm4(x0, x1, 0.0, 0.0),
            };
        }

        let x2 = Float::ceil(self.limbs[2]);

        if x2 != self.limbs[2] {
            return Self {
                limbs: renorm4(x0, x1, x2, 0.0),
            };
        }

        let x3 = Float::ceil(self.limbs[3]);

        Self {
            limbs: renorm4(x0, x1, x2, x3),
        }
    }

    /// Round toward zero (`trunc`).
    #[inline]
    pub fn trunc(self) -> Self {
        if self.is_negative() {
            self.ceil()
        } else {
            self.floor()
        }
    }

    /// Round to the nearest integer, breaking ties away from zero.
    #[inline]
    pub fn round(self) -> Self {
        if !self.is_finite() {
            return self;
        }

        if self.is_negative() {
            (self - Self::from(0.5)).ceil()
        } else {
            (self + Self::from(0.5)).floor()
        }
    }

    /// Fast multiplication by a single `f64` scalar.
    #[inline]
    pub fn mul_f64(self, rhs: f64) -> Self {
        if !self.limbs[0].is_finite() || !rhs.is_finite() || self.is_zero() || rhs == 0.0 {
            return Self::from(self.limbs[0] * rhs);
        }

        let (p0, q0) = two_prod(self.limbs[0], rhs);

        if !p0.is_finite() {
            return Self::from(p0);
        }

        let (p1, q1) = two_prod(self.limbs[1], rhs);
        let (p2, q2) = two_prod(self.limbs[2], rhs);
        let p3 = self.limbs[3] * rhs;

        let (s1, s2_a) = two_sum(q0, p1);
        let (s2, t0, t1) = three_sum(s2_a, q1, p2);
        let (s3, s4_a) = two_sum(t0, q2 + p3);
        let s4 = s4_a + t1;

        Self {
            limbs: renorm5(p0, s1, s2, s3, s4),
        }
    }

    /// Fast division by a single `f64` scalar.
    #[inline]
    pub fn div_f64(self, rhs: f64) -> Self {
        if !self.limbs[0].is_finite() || !rhs.is_finite() || self.is_zero() || rhs == 0.0 {
            return Self::from(self.limbs[0] / rhs);
        }

        let q0 = self.limbs[0] / rhs;

        if !q0.is_finite() {
            return Self::from(q0);
        }

        let (p0, e0) = two_prod(q0, rhs);
        let mut r = self - Self::from_normalized_limbs([p0, e0, 0.0, 0.0]);
        let q1 = r.limbs[0] / rhs;

        let (p1, e1) = two_prod(q1, rhs);
        r -= Self::from_normalized_limbs([p1, e1, 0.0, 0.0]);
        let q2 = r.limbs[0] / rhs;

        let (p2, e2) = two_prod(q2, rhs);
        r -= Self::from_normalized_limbs([p2, e2, 0.0, 0.0]);
        let q3 = r.limbs[0] / rhs;

        let (p3, e3) = two_prod(q3, rhs);
        r -= Self::from_normalized_limbs([p3, e3, 0.0, 0.0]);
        let q4 = r.limbs[0] / rhs;

        Self {
            limbs: renorm5(q0, q1, q2, q3, q4),
        }
    }

    /// Reciprocal `1 / self`.
    #[inline]
    pub fn recip(self) -> Self {
        Self::ONE / self
    }

    /// Integer power `self^exponent` via binary exponentiation.
    pub fn powi(self, exponent: i32) -> Self {
        if exponent == 0 {
            return Self::ONE;
        }

        if !self.is_finite() || self.is_zero() {
            return Self::from(Elementary::powi(self.limbs[0], exponent));
        }

        let abs_exp = exponent.unsigned_abs();

        if exponent < 0 {
            if self.limbs[0].abs() < 1.0 {
                return pow_u32(self.recip(), abs_exp);
            }

            let pos = pow_u32(self, abs_exp);

            if pos.is_finite() {
                return pos.recip();
            }

            return pow_u32(self.recip(), abs_exp);
        }

        pow_u32(self, abs_exp)
    }

    /// Square root accurate to `<= 1e-62` (~210+ bits).
    pub fn sqrt(self) -> Self {
        const HIGH_LIMIT: f64 = 1.0e280;
        const LOW_LIMIT: f64 = 1.0e-280;

        if self.is_nan() || self.is_negative() {
            return Self::NAN;
        }

        if self.is_zero() {
            return Self::from(Elementary::sqrt(self.limbs[0]));
        }

        if !self.is_finite() {
            return Self::INFINITY;
        }

        let (scaled, unscale) = if self.limbs[0] > HIGH_LIMIT {
            (self.shifted(-200), 100)
        } else if self.limbs[0] < LOW_LIMIT {
            (self.shifted(1100), -550)
        } else {
            (self, 0)
        };

        // Inverse square root Newton-Raphson: y_{k+1} = y_k + 0.5 * y_k * (1 - a * y_k^2).
        // 53 -> 106 -> 212 -> 212+ bits in 3 iterations.
        let mut y = Self::from(1.0 / Elementary::sqrt(scaled.limbs[0]));

        for _ in 0..3 {
            let resid = Self::ONE - scaled * (y * y);
            y += (y * resid).halved();
        }

        let root = scaled * y;

        if unscale == 0 {
            root
        } else {
            root.shifted(unscale)
        }
    }

    /// Real cube root accurate to `<= 1e-62` (~210+ bits).
    pub fn cbrt(self) -> Self {
        if !self.is_finite() || self.is_zero() {
            return self;
        }

        let neg = self.is_negative();
        let a = self.abs();

        let (_, exp) = decompose(a.limbs[0]);
        let q = exp.div_euclid(3);
        let scaled = a.shifted(-3 * q);

        // Halley's method on y^3 = scaled (cubic convergence: 53 -> 159 -> 212+ bits).
        let mut y = Self::from(Elementary::cbrt(scaled.limbs[0]));

        for _ in 0..2 {
            let y3 = y * y * y;
            let num = y * (y3 - scaled);
            let den = y3.shifted(1) + scaled;
            y -= num / den;
        }

        let root = y.shifted(q);

        if neg { -root } else { root }
    }

    /// Natural exponential `exp(self)` accurate to `<= 1e-62`.
    pub fn exp(self) -> Self {
        if self.is_nan() {
            return Self::NAN;
        }

        if self.is_infinite() {
            return if self.limbs[0].is_sign_positive() {
                Self::INFINITY
            } else {
                Self::ZERO
            };
        }

        if self.is_zero() {
            return Self::ONE;
        }

        if self.limbs[0] > 710.0 {
            return Self::INFINITY;
        }

        if self.limbs[0] < -746.0 {
            return Self::ZERO;
        }

        let k_f = Float::round(self.limbs[0] * core::f64::consts::LOG2_E);
        let k = k_f as i32;
        let r = (self - Self::LN_2.mul_f64(k_f)) - LN_2_TAIL.mul_f64(k_f);

        let mantissa = Self::ONE + exp_m1_reduced(r);

        if k == 0 {
            mantissa
        } else {
            mantissa.shifted(k)
        }
    }

    /// Compute `exp(self) - 1` without cancellation near zero, accurate to `<= 1e-62`.
    pub fn exp_m1(self) -> Self {
        if self.is_nan() || self.is_zero() {
            return self;
        }

        if self.is_infinite() {
            return if self.limbs[0].is_sign_positive() {
                Self::INFINITY
            } else {
                Self::NEG_ONE
            };
        }

        if self.limbs[0].abs() <= 0.35 {
            return exp_m1_reduced(self);
        }

        self.exp() - Self::ONE
    }

    /// Base-2 exponential `2^self`, exact for integer inputs and accurate to `<= 1e-62`.
    pub fn exp2(self) -> Self {
        if self.is_nan() {
            return Self::NAN;
        }

        if self.is_infinite() {
            return if self.limbs[0].is_sign_positive() {
                Self::INFINITY
            } else {
                Self::ZERO
            };
        }

        if self.is_zero() {
            return Self::ONE;
        }

        if self.limbs[0] > 1024.0 {
            return Self::INFINITY;
        }

        if self.limbs[0] < -1075.0 {
            return Self::ZERO;
        }

        let k_qd = self.round();
        let k = k_qd.to_f64() as i32;
        let frac = self - k_qd;

        if frac.is_zero() {
            return Self::ONE.shifted(k);
        }

        (frac * Self::LN_2).exp().shifted(k)
    }

    /// Natural logarithm `ln(self)` accurate to `<= 1e-62`.
    pub fn ln(self) -> Self {
        if self.is_nan() || self.is_negative() {
            return Self::NAN;
        }

        if self.is_zero() {
            return Self::NEG_INFINITY;
        }

        if self.is_infinite() {
            return Self::INFINITY;
        }

        if self == Self::ONE {
            return Self::ZERO;
        }

        let (_, mut e) = decompose(self.limbs[0]);
        let mut m = self.shifted(-e);

        if m.limbs[0] > core::f64::consts::SQRT_2 {
            m = m.halved();
            e += 1;
        }

        let d = m - Self::ONE;
        let ln_m = if d.abs().limbs[0] < 0.05 {
            ln_1p_series(d)
        } else {
            // Halley iteration on exp(y) = m: cubic convergence (53 -> 159 -> 212+ bits).
            let mut y = Self::from(Elementary::ln(m.limbs[0]));

            for _ in 0..2 {
                let ey = y.exp();
                let step = ((m - ey) / (m + ey)).shifted(1);
                y += step;
            }

            y
        };

        if e == 0 {
            ln_m
        } else {
            let ef = f64::from(e);
            (ln_m + Self::LN_2.mul_f64(ef)) + LN_2_TAIL.mul_f64(ef)
        }
    }

    /// Compute `ln(1 + self)` without cancellation near zero, accurate to `<= 1e-62`.
    pub fn ln_1p(self) -> Self {
        if self.is_nan() {
            return Self::NAN;
        }

        if self.is_zero() {
            return self;
        }

        if self.limbs[0].abs() < 0.05 {
            return ln_1p_series(self);
        }

        (Self::ONE + self).ln()
    }

    /// Base-2 logarithm `log2(self)` accurate to `<= 1e-62`.
    pub fn log2(self) -> Self {
        if self.is_nan() || self.is_negative() {
            return Self::NAN;
        }

        if self.is_zero() {
            return Self::NEG_INFINITY;
        }

        if self.is_infinite() {
            return Self::INFINITY;
        }

        // Exact for exact powers of two.
        if self.limbs[1] == 0.0 && self.limbs[2] == 0.0 && self.limbs[3] == 0.0 {
            let (m, e) = decompose(self.limbs[0]);

            if m == 1.0 {
                return Self::from(f64::from(e));
            }
        }

        self.ln() / Self::LN_2
    }

    /// Base-10 logarithm `log10(self)` accurate to `<= 1e-62`.
    pub fn log10(self) -> Self {
        self.ln() / Self::LN_10
    }

    /// Logarithm in an arbitrary base `base`.
    pub fn log(self, base: Self) -> Self {
        self.ln() / base.ln()
    }

    /// Real power `self^exponent` accurate to `<= 1e-61`.
    pub fn powf(self, exponent: Self) -> Self {
        if exponent.is_zero() {
            return Self::ONE;
        }

        if self == Self::ONE {
            return Self::ONE;
        }

        if self.is_nan() || exponent.is_nan() {
            return Self::NAN;
        }

        if self.is_zero() {
            return if exponent.is_negative() {
                Self::INFINITY
            } else {
                Self::ZERO
            };
        }

        if self.is_negative() {
            let rounded = exponent.round();

            if rounded != exponent {
                return Self::NAN;
            }

            let abs_pow = (exponent * self.abs().ln()).exp();
            let half = rounded.halved();

            return if half.floor() == half {
                abs_pow
            } else {
                -abs_pow
            };
        }

        (exponent * self.ln()).exp()
    }

    /// Simultaneous `(sin(self), cos(self))` accurate to `<= 1e-62`.
    pub fn sin_cos(self) -> (Self, Self) {
        if !self.is_finite() {
            return (Self::NAN, Self::NAN);
        }

        if self.is_zero() {
            return (self, Self::ONE);
        }

        if self.limbs[0].abs() < 1.0e-33 {
            return (self, Self::ONE);
        }

        // Extended ~318-bit π/2 range reduction.
        let q_qd = (self / Self::FRAC_PI_2).round();
        let r = (self - q_qd * Self::FRAC_PI_2) - q_qd * FRAC_PI_2_TAIL;
        let q_mod4 = ((q_qd - q_qd.shifted(-2).floor().shifted(2)).to_f64() as i32) & 3;

        // Halve 8 times so |u| <= π / 1024 ≈ 3.07e-3.
        let u = r.shifted(-8);
        let neg_u2 = -(u * u);

        // sin(u) = u + sum_{k=1..=12} (-1)^k * u^{2k+1} / (2k+1)!
        let mut s = u;
        let mut term_s = u;

        for k in 1..=12_u32 {
            let denom = f64::from((2 * k) * (2 * k + 1));
            term_s = (term_s * neg_u2).div_f64(denom);
            s += term_s;

            if term_s.limbs[0].abs() < 1.0e-67 * s.limbs[0].abs() {
                break;
            }
        }

        // 1 - cos(u) = u^2/2! - u^4/4! + ...
        let u2 = u * u;
        let mut term_c = u2.halved();
        let mut cm = term_c;

        for k in 2..=12_u32 {
            let denom = f64::from((2 * k - 1) * (2 * k));
            term_c = (term_c * neg_u2).div_f64(denom);
            cm += term_c;

            if term_c.limbs[0].abs() < 1.0e-67 * cm.limbs[0].abs() {
                break;
            }
        }

        // 8 angle doublings using 1 - cos(2θ) = 2 sin²(θ) to avoid cancellation.
        for _ in 0..8 {
            let c = Self::ONE - cm;
            let s_next = (s * c).shifted(1);
            let cm_next = (s * s).shifted(1);
            s = s_next;
            cm = cm_next;
        }

        let c = Self::ONE - cm;

        match q_mod4 {
            0 => (s, c),
            1 => (c, -s),
            2 => (-s, -c),
            _ => (-c, s),
        }
    }

    /// Sine `sin(self)` accurate to `<= 1e-62`.
    #[inline]
    pub fn sin(self) -> Self {
        self.sin_cos().0
    }

    /// Cosine `cos(self)` accurate to `<= 1e-62`.
    #[inline]
    pub fn cos(self) -> Self {
        self.sin_cos().1
    }

    /// Tangent `tan(self)` accurate to `<= 1e-62`.
    #[inline]
    pub fn tan(self) -> Self {
        let (s, c) = self.sin_cos();
        s / c
    }

    /// Principal inverse tangent `atan(self)` accurate to `<= 1e-62`.
    pub fn atan(self) -> Self {
        if self.is_nan() || self.is_zero() {
            return self;
        }

        let neg = self.is_negative();
        let mut x = self.abs();

        if x.is_infinite() {
            return if neg {
                -Self::FRAC_PI_2
            } else {
                Self::FRAC_PI_2
            };
        }

        let invert = x > Self::ONE;

        if invert {
            x = x.recip();
        }

        let mut y = if x.limbs[0] < 1.0e-12 {
            let neg_x2 = -(x * x);
            let mut sum = x;
            let mut pow = x;

            for k in 1..=6_u32 {
                pow *= neg_x2;
                let term = pow.div_f64(f64::from(2 * k + 1));
                sum += term;

                if term.limbs[0].abs() < 1.0e-67 * sum.limbs[0].abs() {
                    break;
                }
            }

            sum
        } else {
            // Newton iteration on tan(y) = x: y <- y + cos(y) * (x * cos(y) - sin(y)).
            // 3 iterations take 53 -> 106 -> 212 -> 212+ bits.
            let mut y = Self::from(Elementary::atan(x.limbs[0]));

            for _ in 0..3 {
                let (s, c) = y.sin_cos();
                y += c * (x * c - s);
            }

            y
        };

        if invert {
            y = Self::FRAC_PI_2 - y;
        }

        if neg { -y } else { y }
    }

    /// Four-quadrant inverse tangent `atan2(self, x)` accurate to `<= 1e-62`.
    pub fn atan2(self, x: Self) -> Self {
        if self.is_nan() || x.is_nan() {
            return Self::NAN;
        }

        if self.is_infinite() {
            let angle = if x.is_infinite() {
                if x.limbs[0].is_sign_positive() {
                    Self::FRAC_PI_4
                } else {
                    Self::FRAC_PI_4.mul_f64(3.0)
                }
            } else {
                Self::FRAC_PI_2
            };

            return if self.limbs[0].is_sign_negative() {
                -angle
            } else {
                angle
            };
        }

        if x > Self::ZERO {
            (self / x).atan()
        } else if x < Self::ZERO {
            let base = (self / x).atan();

            if self.is_negative() {
                base - Self::PI
            } else {
                base + Self::PI
            }
        } else if self > Self::ZERO {
            Self::FRAC_PI_2
        } else if self < Self::ZERO {
            -Self::FRAC_PI_2
        } else if x.limbs[0].is_sign_negative() {
            if self.limbs[0].is_sign_negative() {
                -Self::PI
            } else {
                Self::PI
            }
        } else {
            self
        }
    }

    /// Principal inverse sine `asin(self)` accurate to `<= 1e-62`.
    pub fn asin(self) -> Self {
        if self.is_nan() {
            return Self::NAN;
        }

        let ax = self.abs();

        if ax > Self::ONE {
            return Self::NAN;
        }

        if ax == Self::ONE {
            return if self.is_negative() {
                -Self::FRAC_PI_2
            } else {
                Self::FRAC_PI_2
            };
        }

        if self.is_zero() {
            return self;
        }

        let denom = ((Self::ONE - ax) * (Self::ONE + ax)).sqrt();

        (self / denom).atan()
    }

    /// Principal inverse cosine `acos(self)` accurate to `<= 1e-62`.
    pub fn acos(self) -> Self {
        if self.is_nan() {
            return Self::NAN;
        }

        let ax = self.abs();

        if ax > Self::ONE {
            return Self::NAN;
        }

        if self == Self::ONE {
            return Self::ZERO;
        }

        if self == Self::NEG_ONE {
            return Self::PI;
        }

        if self.is_zero() {
            return Self::FRAC_PI_2;
        }

        if self.limbs[0] > 0.5 {
            let num = ((Self::ONE - self) * (Self::ONE + self)).sqrt();
            (num / self).atan()
        } else if self.limbs[0] < -0.5 {
            let num = ((Self::ONE - ax) * (Self::ONE + ax)).sqrt();
            Self::PI - (num / ax).atan()
        } else {
            Self::FRAC_PI_2 - self.asin()
        }
    }

    /// Hyperbolic sine `sinh(self)` accurate to `<= 1e-62`.
    pub fn sinh(self) -> Self {
        if !self.is_finite() || self.is_zero() {
            return self;
        }

        let neg = self.is_negative();
        let ax = self.abs();

        let val = if ax.limbs[0] <= 0.5 {
            let em = ax.exp_m1();
            (em + em / (Self::ONE + em)).halved()
        } else {
            let e = ax.exp();
            (e - e.recip()).halved()
        };

        if neg { -val } else { val }
    }

    /// Hyperbolic cosine `cosh(self)` accurate to `<= 1e-62`.
    pub fn cosh(self) -> Self {
        if self.is_nan() {
            return Self::NAN;
        }

        if self.is_infinite() {
            return Self::INFINITY;
        }

        if self.is_zero() {
            return Self::ONE;
        }

        let ax = self.abs();

        if ax.limbs[0] <= 0.5 {
            let em = ax.exp_m1();
            return Self::ONE + ((em * em) / (Self::ONE + em)).halved();
        }

        let e = ax.exp();

        (e + e.recip()).halved()
    }

    /// Simultaneous `(sinh(self), cosh(self))`.
    pub fn sinh_cosh(self) -> (Self, Self) {
        if !self.is_finite() || self.is_zero() {
            let c = if self.is_nan() {
                Self::NAN
            } else if self.is_infinite() {
                Self::INFINITY
            } else {
                Self::ONE
            };

            return (self, c);
        }

        let neg = self.is_negative();
        let ax = self.abs();

        let (s_pos, c) = if ax.limbs[0] <= 0.5 {
            let em = ax.exp_m1();
            let q = em / (Self::ONE + em);
            ((em + q).halved(), Self::ONE + (em * q).halved())
        } else {
            let e = ax.exp();
            let inv = e.recip();
            ((e - inv).halved(), (e + inv).halved())
        };

        (if neg { -s_pos } else { s_pos }, c)
    }

    /// Hyperbolic tangent `tanh(self)` accurate to `<= 1e-62`.
    pub fn tanh(self) -> Self {
        if self.is_nan() || self.is_zero() {
            return self;
        }

        if self.limbs[0].abs() > 100.0 {
            return if self.is_negative() {
                Self::NEG_ONE
            } else {
                Self::ONE
            };
        }

        if self.limbs[0].abs() <= 0.5 {
            let em2 = self.shifted(1).exp_m1();
            return em2 / (em2 + Self::from(2.0));
        }

        let neg = self.is_negative();
        let e2 = self.abs().shifted(1).exp();
        let val = (e2 - Self::ONE) / (e2 + Self::ONE);

        if neg { -val } else { val }
    }

    /// Inverse hyperbolic sine `asinh(self)` accurate to `<= 1e-62`.
    pub fn asinh(self) -> Self {
        if !self.is_finite() || self.is_zero() {
            return self;
        }

        let neg = self.is_negative();
        let u = self.abs();

        let val = if u.limbs[0] >= 1.0e150 {
            u.ln() + Self::LN_2
        } else if u.limbs[0] < 1.0 {
            let u2 = u * u;
            (u + u2 / (Self::ONE + (Self::ONE + u2).sqrt())).ln_1p()
        } else {
            (u + (u * u + Self::ONE).sqrt()).ln()
        };

        if neg { -val } else { val }
    }

    /// Principal inverse hyperbolic cosine `acosh(self)` accurate to `<= 1e-62`.
    pub fn acosh(self) -> Self {
        if self.is_nan() || self < Self::ONE {
            return Self::NAN;
        }

        if self.is_infinite() {
            return Self::INFINITY;
        }

        if self == Self::ONE {
            return Self::ZERO;
        }

        if self.limbs[0] >= 1.0e150 {
            return self.ln() + Self::LN_2;
        }

        let d = self - Self::ONE;

        if d.limbs[0] < 1.0 {
            (d + (d * (self + Self::ONE)).sqrt()).ln_1p()
        } else {
            (self + (d * (self + Self::ONE)).sqrt()).ln()
        }
    }

    /// Principal inverse hyperbolic tangent `atanh(self)` accurate to `<= 1e-62`.
    pub fn atanh(self) -> Self {
        if self.is_nan() || self.is_zero() {
            return self;
        }

        let neg = self.is_negative();
        let u = self.abs();

        if u > Self::ONE {
            return Self::NAN;
        }

        if u == Self::ONE {
            return if neg {
                Self::NEG_INFINITY
            } else {
                Self::INFINITY
            };
        }

        let val = ((u.shifted(1)) / (Self::ONE - u)).ln_1p().halved();

        if neg { -val } else { val }
    }
}

/// Evaluate `exp(r) - 1` for `|r| <= 0.35` via 9 halvings and Taylor series.
fn exp_m1_reduced(r: QuadDouble) -> QuadDouble {
    if r.limbs[0].abs() < 1.0e-33 {
        return r + (r * r).halved();
    }

    let u = r.shifted(-9);
    let mut sum = u;
    let mut term = u;

    for k in 2..=20_u32 {
        term = (term * u).div_f64(f64::from(k));
        sum += term;

        if term.limbs[0].abs() < 1.0e-67 * sum.limbs[0].abs() {
            break;
        }
    }

    let mut e = sum;

    for _ in 0..9 {
        e = e.shifted(1) + e * e;
    }

    e
}

/// Direct `atanh` series for `ln(1 + x)` with `|x| < 0.05` (zero cancellation).
fn ln_1p_series(x: QuadDouble) -> QuadDouble {
    let u = x / (QuadDouble::from(2.0) + x);
    let u2 = u * u;
    let mut sum = u;
    let mut pow = u;

    for k in 1..=30_u32 {
        pow *= u2;
        let term = pow.div_f64(f64::from(2 * k + 1));
        sum += term;

        if term.limbs[0].abs() < 1.0e-67 * sum.limbs[0].abs() {
            break;
        }
    }

    sum.shifted(1)
}

fn pow_u32(mut base: QuadDouble, mut exp: u32) -> QuadDouble {
    let mut acc = QuadDouble::ONE;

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

// ============================================================================
// Arithmetic Operators, Conversions, Comparisons, and Display
// ============================================================================

impl Add for QuadDouble {
    type Output = Self;

    /// Exact expansion-merged addition preserving accuracy even under total
    /// catastrophic cancellation across leading limbs.
    #[inline]
    fn add(self, rhs: Self) -> Self {
        if !self.limbs[0].is_finite() || !rhs.limbs[0].is_finite() {
            return Self::from(self.limbs[0] + rhs.limbs[0]);
        }

        if self.is_zero() && rhs.is_zero() {
            return Self::from(self.limbs[0] + rhs.limbs[0]);
        }

        // Convert decreasing limbs to increasing Shewchuk expansion slices.
        let mut a = [0.0_f64; 4];
        let mut a_len = 0_usize;

        for &v in self.limbs.iter().rev() {
            if v != 0.0 {
                a[a_len] = v;
                a_len += 1;
            }
        }

        let mut b = [0.0_f64; 4];
        let mut b_len = 0_usize;

        for &v in rhs.limbs.iter().rev() {
            if v != 0.0 {
                b[b_len] = v;
                b_len += 1;
            }
        }

        let mut merged = [0.0_f64; 8];
        let mlen = fast_expansion_sum_zeroelim(&a[..a_len], &b[..b_len], &mut merged);
        let clen = compress_in_place(&mut merged[..mlen]);

        let mut top = [0.0_f64; 5];
        let take = clen.min(5);

        for i in 0..take {
            top[i] = merged[clen - 1 - i];
        }

        if !top[0].is_finite() {
            return Self::from(top[0]);
        }

        Self {
            limbs: renorm5(top[0], top[1], top[2], top[3], top[4]),
        }
    }
}

impl Neg for QuadDouble {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self {
        Self {
            limbs: [
                -self.limbs[0],
                -self.limbs[1],
                -self.limbs[2],
                -self.limbs[3],
            ],
        }
    }
}

impl Sub for QuadDouble {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        self + (-rhs)
    }
}

impl Mul for QuadDouble {
    type Output = Self;

    /// Full accurate Hida–Li–Bailey quad-double multiplication (~212-bit precision).
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        let a = self.limbs;
        let b = rhs.limbs;

        if !a[0].is_finite() || !b[0].is_finite() || self.is_zero() || rhs.is_zero() {
            return Self::from(a[0] * b[0]);
        }

        let (p0, q0) = two_prod(a[0], b[0]);

        if !p0.is_finite() {
            return Self::from(p0);
        }

        let (p1, q1) = two_prod(a[0], b[1]);
        let (p2, q2) = two_prod(a[1], b[0]);
        let (p3, q3) = two_prod(a[0], b[2]);
        let (p4, q4) = two_prod(a[1], b[1]);
        let (p5, q5) = two_prod(a[2], b[0]);
        let (p6, q6) = two_prod(a[0], b[3]);
        let (p7, q7) = two_prod(a[1], b[2]);
        let (p8, q8) = two_prod(a[2], b[1]);
        let (p9, q9) = two_prod(a[3], b[0]);

        // O(eps) terms
        let (s1, t1, u1) = three_sum(p1, p2, q0);

        // O(eps^2) terms: t1, q1, q2, p3, p4, p5
        let (a2, b2, c2) = three_sum(t1, q1, q2);
        let (d2, e2, f2) = three_sum(p3, p4, p5);
        let (s2, r0) = two_sum(a2, d2);
        let (t2_a, r1) = two_sum(b2, e2);
        let (t2, r0_b) = two_sum(t2_a, r0);
        let u2 = c2 + f2 + r1 + r0_b;

        // O(eps^3) terms: p6, p7, p8, p9, q3, q4, q5, u1, t2
        let (x0, x1, x2) = three_sum(p6, p7, p8);
        let (y0, y1, y2) = three_sum(p9, q3, q4);
        let (z0, z1, z2) = three_sum(q5, u1, t2);
        let (s3, w0, w1) = three_sum(x0, y0, z0);

        // O(eps^4) residual terms
        let s4 = w0
            + w1
            + x1
            + x2
            + y1
            + y2
            + z1
            + z2
            + u2
            + q6
            + q7
            + q8
            + q9
            + a[1] * b[3]
            + a[2] * b[2]
            + a[3] * b[1];

        Self {
            limbs: renorm5(p0, s1, s2, s3, s4),
        }
    }
}

impl Div for QuadDouble {
    type Output = Self;

    /// Five-step Hida–Li–Bailey long division (~212-bit precision).
    #[inline]
    fn div(self, rhs: Self) -> Self {
        if !self.limbs[0].is_finite()
            || !rhs.limbs[0].is_finite()
            || self.is_zero()
            || rhs.is_zero()
        {
            return Self::from(self.limbs[0] / rhs.limbs[0]);
        }

        let q0 = self.limbs[0] / rhs.limbs[0];

        if !q0.is_finite() {
            return Self::from(q0);
        }

        let mut r = self - rhs.mul_f64(q0);
        let q1 = r.limbs[0] / rhs.limbs[0];

        r -= rhs.mul_f64(q1);
        let q2 = r.limbs[0] / rhs.limbs[0];

        r -= rhs.mul_f64(q2);
        let q3 = r.limbs[0] / rhs.limbs[0];

        r -= rhs.mul_f64(q3);
        let q4 = r.limbs[0] / rhs.limbs[0];

        Self {
            limbs: renorm5(q0, q1, q2, q3, q4),
        }
    }
}

impl AddAssign for QuadDouble {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

impl SubAssign for QuadDouble {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}

impl MulAssign for QuadDouble {
    #[inline]
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

impl DivAssign for QuadDouble {
    #[inline]
    fn div_assign(&mut self, rhs: Self) {
        *self = *self / rhs;
    }
}

impl Default for QuadDouble {
    #[inline]
    fn default() -> Self {
        Self::ZERO
    }
}

impl PartialEq for QuadDouble {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.limbs[0] == other.limbs[0]
            && self.limbs[1] == other.limbs[1]
            && self.limbs[2] == other.limbs[2]
            && self.limbs[3] == other.limbs[3]
    }
}

impl PartialOrd for QuadDouble {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        if self.is_nan() || other.is_nan() {
            return None;
        }

        for i in 0..4 {
            match self.limbs[i].partial_cmp(&other.limbs[i])? {
                Ordering::Equal => continue,
                ord => return Some(ord),
            }
        }

        Some(Ordering::Equal)
    }
}

impl From<f64> for QuadDouble {
    #[inline]
    fn from(v: f64) -> Self {
        Self {
            limbs: [v, 0.0, 0.0, 0.0],
        }
    }
}

impl From<DoubleDouble> for QuadDouble {
    #[inline]
    fn from(dd: DoubleDouble) -> Self {
        let hi = dd.rounded();

        if !hi.is_finite() {
            return Self::from(hi);
        }

        Self {
            limbs: renorm4(hi, dd.lo(), 0.0, 0.0),
        }
    }
}

impl From<i64> for QuadDouble {
    #[inline]
    fn from(v: i64) -> Self {
        if v >= 0 {
            Self::from(v as u64)
        } else {
            -Self::from(v.unsigned_abs())
        }
    }
}

impl From<u64> for QuadDouble {
    #[inline]
    fn from(v: u64) -> Self {
        // Split into exact 32-bit halves so no rounding occurs for any `u64`.
        let hi_part = f64::from((v >> 32) as u32) * 4_294_967_296.0;
        let lo_part = f64::from(v as u32);
        let (hi, lo) = two_sum(hi_part, lo_part);

        Self {
            limbs: [hi, lo, 0.0, 0.0],
        }
    }
}

impl From<i32> for QuadDouble {
    #[inline]
    fn from(v: i32) -> Self {
        Self::from(f64::from(v))
    }
}

impl From<u32> for QuadDouble {
    #[inline]
    fn from(v: u32) -> Self {
        Self::from(f64::from(v))
    }
}

impl Display for QuadDouble {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_nan() {
            return f.write_str("NaN");
        }

        if self.is_infinite() {
            return if self.limbs[0].is_sign_negative() {
                f.write_str("-inf")
            } else {
                f.write_str("inf")
            };
        }

        if self.is_zero() {
            return f.write_str("0");
        }

        let prec = f.precision().unwrap_or(62).clamp(1, 64);
        let neg = self.is_negative();
        let abs_val = self.abs();

        // Normalize into [1, 10) using QuadDouble powers of 10.
        let mut exp10 = Float::floor(Elementary::log10(abs_val.limbs[0])) as i32;
        let ten = Self::from(10.0);
        let mut y = if exp10 > 0 {
            abs_val / ten.powi(exp10)
        } else if exp10 < -300 {
            (abs_val * ten.powi(300)) * ten.powi(-exp10 - 300)
        } else if exp10 < 0 {
            abs_val * ten.powi(-exp10)
        } else {
            abs_val
        };

        while y >= ten {
            y /= ten;
            exp10 += 1;
        }

        while y < Self::ONE {
            y *= ten;
            exp10 -= 1;
        }

        let mut digits = [0_u8; 64];

        for slot in digits.iter_mut().take(prec) {
            let d = y.floor().to_f64().clamp(0.0, 9.0) as u8;
            *slot = d;
            y = (y - Self::from(f64::from(d))) * ten;
        }

        // Round half up from remaining fractional digit.
        if y >= Self::from(5.0) {
            let mut carry = true;

            for slot in digits[..prec].iter_mut().rev() {
                if *slot < 9 {
                    *slot += 1;
                    carry = false;
                    break;
                }

                *slot = 0;
            }

            if carry {
                digits[0] = 1;
                exp10 += 1;
            }
        }

        if neg {
            f.write_str("-")?;
        }

        let mut buf = [0_u8; 80];
        let mut len = 0_usize;
        buf[len] = b'0' + digits[0];
        len += 1;

        if prec > 1 {
            buf[len] = b'.';
            len += 1;

            for &d in &digits[1..prec] {
                buf[len] = b'0' + d;
                len += 1;
            }
        }

        let mant = core::str::from_utf8(&buf[..len]).unwrap_or("0");

        if exp10 == 0 {
            f.write_str(mant)
        } else {
            write!(f, "{mant}e{exp10}")
        }
    }
}

// ============================================================================
// broomstick-core Algebraic & Elementary Trait Implementations
// ============================================================================

impl Zero for QuadDouble {
    const ZERO: Self = Self::ZERO;

    #[inline]
    fn is_zero(&self) -> bool {
        self.limbs[0] == 0.0 && self.limbs[1] == 0.0 && self.limbs[2] == 0.0 && self.limbs[3] == 0.0
    }
}

impl One for QuadDouble {
    const ONE: Self = Self::ONE;

    #[inline]
    fn is_one(&self) -> bool {
        self.limbs[0] == 1.0 && self.limbs[1] == 0.0 && self.limbs[2] == 0.0 && self.limbs[3] == 0.0
    }
}

impl Field for QuadDouble {}

impl Conjugate for QuadDouble {
    #[inline]
    fn conj(self) -> Self {
        self
    }
}

impl Magnitude for QuadDouble {
    type Real = f64;

    #[inline]
    fn abs(self) -> Self::Real {
        QuadDouble::abs(self).to_f64()
    }

    #[inline]
    fn abs_sq(self) -> Self::Real {
        (self * self).to_f64()
    }
}

impl Arithmetic for QuadDouble {
    #[inline]
    fn is_finite(self) -> bool {
        QuadDouble::is_finite(self)
    }

    #[inline]
    fn from_real(re: Self::Real) -> Self {
        Self::from(re)
    }

    #[inline]
    fn real(self) -> Self::Real {
        self.to_f64()
    }

    #[inline]
    fn imag(self) -> Self::Real {
        0.0
    }

    #[inline]
    fn scale(self, s: Self::Real) -> Self {
        self.mul_f64(s)
    }

    #[inline]
    fn scale_ratio(self, factor: Self::Real, divisor: Self::Real) -> Self {
        if divisor.is_finite() && divisor != 0.0 && factor.abs() == divisor.abs() {
            return if factor == divisor { self } else { -self };
        }

        self.mul_f64(factor).div_f64(divisor)
    }

    #[inline]
    fn mul_add(self, a: Self, b: Self) -> Self {
        QuadDouble::mul_add(self, a, b)
    }
}

impl Elementary for QuadDouble {
    #[inline]
    fn sin(self) -> Self {
        QuadDouble::sin(self)
    }

    #[inline]
    fn cos(self) -> Self {
        QuadDouble::cos(self)
    }

    #[inline]
    fn tan(self) -> Self {
        QuadDouble::tan(self)
    }

    #[inline]
    fn sin_cos(self) -> (Self, Self) {
        QuadDouble::sin_cos(self)
    }

    #[inline]
    fn asin(self) -> Self {
        QuadDouble::asin(self)
    }

    #[inline]
    fn acos(self) -> Self {
        QuadDouble::acos(self)
    }

    #[inline]
    fn atan(self) -> Self {
        QuadDouble::atan(self)
    }

    #[inline]
    fn sinh(self) -> Self {
        QuadDouble::sinh(self)
    }

    #[inline]
    fn cosh(self) -> Self {
        QuadDouble::cosh(self)
    }

    #[inline]
    fn sinh_cosh(self) -> (Self, Self) {
        QuadDouble::sinh_cosh(self)
    }

    #[inline]
    fn tanh(self) -> Self {
        QuadDouble::tanh(self)
    }

    #[inline]
    fn asinh(self) -> Self {
        QuadDouble::asinh(self)
    }

    #[inline]
    fn acosh(self) -> Self {
        QuadDouble::acosh(self)
    }

    #[inline]
    fn atanh(self) -> Self {
        QuadDouble::atanh(self)
    }

    #[inline]
    fn recip(self) -> Self {
        QuadDouble::recip(self)
    }

    #[inline]
    fn powi(self, exponent: i32) -> Self {
        QuadDouble::powi(self, exponent)
    }

    #[inline]
    fn powf(self, exponent: Self::Real) -> Self {
        QuadDouble::powf(self, Self::from(exponent))
    }

    #[inline]
    fn exp(self) -> Self {
        QuadDouble::exp(self)
    }

    #[inline]
    fn exp2(self) -> Self {
        QuadDouble::exp2(self)
    }

    #[inline]
    fn exp_m1(self) -> Self {
        QuadDouble::exp_m1(self)
    }

    #[inline]
    fn ln(self) -> Self {
        QuadDouble::ln(self)
    }

    #[inline]
    fn ln_1p(self) -> Self {
        QuadDouble::ln_1p(self)
    }

    #[inline]
    fn log(self, base: Self::Real) -> Self {
        QuadDouble::log(self, Self::from(base))
    }

    #[inline]
    fn log2(self) -> Self {
        QuadDouble::log2(self)
    }

    #[inline]
    fn log10(self) -> Self {
        QuadDouble::log10(self)
    }

    #[inline]
    fn sqrt(self) -> Self {
        QuadDouble::sqrt(self)
    }

    #[inline]
    fn cbrt(self) -> Self {
        QuadDouble::cbrt(self)
    }
}

impl BranchlessReal for QuadDouble {
    type Mask = bool;

    #[inline(always)]
    fn constant_like(self, x: f64) -> Self {
        QuadDouble::from(x)
    }

    #[inline]
    fn mul_add(self, a: Self, b: Self) -> Self {
        QuadDouble::mul_add(self, a, b)
    }

    #[inline(always)]
    fn lt(self, rhs: Self) -> bool {
        self < rhs
    }

    #[inline(always)]
    fn le(self, rhs: Self) -> bool {
        self <= rhs
    }

    #[inline(always)]
    fn gt(self, rhs: Self) -> bool {
        self > rhs
    }

    #[inline(always)]
    fn ge(self, rhs: Self) -> bool {
        self >= rhs
    }

    #[inline(always)]
    fn select(mask: bool, if_true: Self, if_false: Self) -> Self {
        if mask { if_true } else { if_false }
    }

    #[inline(always)]
    fn abs(self) -> Self {
        QuadDouble::abs(self)
    }

    #[inline]
    fn min(self, rhs: Self) -> Self {
        if self.limbs[0].is_nan() {
            if rhs.limbs[0].is_nan() {
                QuadDouble::NAN
            } else {
                rhs
            }
        } else if rhs.limbs[0].is_nan() {
            self
        } else if self.is_zero() && rhs.is_zero() {
            QuadDouble::from(f64::from_bits(
                self.limbs[0].to_bits() | rhs.limbs[0].to_bits(),
            ))
        } else if self <= rhs {
            self
        } else {
            rhs
        }
    }

    #[inline]
    fn max(self, rhs: Self) -> Self {
        if self.limbs[0].is_nan() {
            if rhs.limbs[0].is_nan() {
                QuadDouble::NAN
            } else {
                rhs
            }
        } else if rhs.limbs[0].is_nan() {
            self
        } else if self.is_zero() && rhs.is_zero() {
            QuadDouble::from(f64::from_bits(
                self.limbs[0].to_bits() & rhs.limbs[0].to_bits(),
            ))
        } else if self >= rhs {
            self
        } else {
            rhs
        }
    }

    #[inline]
    fn sqrt(self) -> Self {
        QuadDouble::sqrt(self)
    }

    #[inline]
    fn recip(self) -> Self {
        QuadDouble::recip(self)
    }

    #[inline]
    fn exp(self) -> Self {
        QuadDouble::exp(self)
    }

    #[inline]
    fn exp_m1(self) -> Self {
        QuadDouble::exp_m1(self)
    }

    #[inline]
    fn ln(self) -> Self {
        QuadDouble::ln(self)
    }

    #[inline]
    fn ln_1p(self) -> Self {
        QuadDouble::ln_1p(self)
    }

    #[inline]
    fn tanh(self) -> Self {
        QuadDouble::tanh(self)
    }

    #[inline]
    fn sin_cos(self) -> (Self, Self) {
        QuadDouble::sin_cos(self)
    }

    #[inline]
    fn limexp_with_deriv(self, x_max: f64) -> (Self, Self) {
        if self.limbs[0].is_nan() || x_max.is_nan() {
            return (QuadDouble::NAN, QuadDouble::NAN);
        }

        let xmax = QuadDouble::from(x_max);

        if self <= xmax {
            let e = self.exp();
            return (e, e);
        }

        let em = xmax.exp();

        if self.limbs[0].is_infinite() {
            return (QuadDouble::INFINITY, em * QuadDouble::from(1.5));
        }

        let d = self - xmax;
        let p = QuadDouble::ONE + d;
        let inv_p = p.recip();
        let half = QuadDouble::from(0.5);
        let poly_val = p + (half * d) * (d * inv_p);
        let poly_der = QuadDouble::from(1.5) - half * (inv_p * inv_p);

        (em * poly_val, em * poly_der)
    }

    #[inline]
    fn softplus_sigmoid(self) -> (Self, Self) {
        if self.limbs[0].is_nan() {
            return (QuadDouble::NAN, QuadDouble::NAN);
        }

        let ax = self.abs();

        if ax.to_f64() > 708.0 {
            return if self >= QuadDouble::ZERO {
                (self, QuadDouble::ONE)
            } else {
                let e = self.exp();
                (e, e)
            };
        }

        let e = (-ax).exp();
        let ln_term = e.ln_1p();
        let pos = self >= QuadDouble::ZERO;
        let sp = (if pos { self } else { QuadDouble::ZERO }) + ln_term;
        let sig = (if pos { QuadDouble::ONE } else { e }) / (QuadDouble::ONE + e);

        (sp, sig)
    }

    #[inline]
    fn smooth_abs(self, eps: f64) -> Self {
        if self.limbs[0].is_nan() || eps.is_nan() {
            return QuadDouble::NAN;
        }

        let ax = self.abs();
        let ae = QuadDouble::from(eps.abs());

        if ax.limbs[0].is_infinite() || ae.limbs[0].is_infinite() {
            return QuadDouble::INFINITY;
        }

        let scale = ax.max(ae);

        if scale.is_zero() {
            return QuadDouble::ZERO;
        }

        let inv = scale.recip();
        let xs = ax * inv;
        let es = ae * inv;

        (xs * xs + es * es).sqrt() * scale
    }
}

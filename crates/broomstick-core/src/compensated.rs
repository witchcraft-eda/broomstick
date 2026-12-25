//! Rounding corrections shared by the floating-point kernels.
//!
//! These operations extend precision within the exponent range of `f64`.
//! The transforms recover the exact residual when it and the result fit.

use core::cmp::Ordering;
use core::fmt::{self, Display, LowerExp, UpperExp, Write as _};
use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use crate::{Arithmetic, Elementary, Field, Float, One, Scaled, Zero};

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
        Self::new(
            crate::scaled::scale_pow2(self.hi, by),
            crate::scaled::scale_pow2(self.lo, by),
        )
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

const MAX_DISPLAY_DIGITS: usize = 31;

fn pow10_scaled(mut exp: u32) -> Scaled<DoubleDouble> {
    let mut result = Scaled::from_dd(DoubleDouble::ONE);
    let mut base = Scaled::from_dd(DoubleDouble::from(10.0));

    while exp != 0 {
        if exp & 1 != 0 {
            result = result.wide_product(base);
        }

        exp >>= 1;

        if exp != 0 {
            base = base.wide_product(base);
        }
    }

    result
}

fn normalize_decimal(x: DoubleDouble) -> (DoubleDouble, i32) {
    let lead = if x.hi == 0.0 { x.lo } else { x.hi };
    let mut exp10 = Float::floor(Elementary::log10(lead)) as i32;
    let sx = Scaled::from_dd(x);

    let mut y = match exp10.cmp(&0) {
        Ordering::Greater => sx.wide_quotient(pow10_scaled(exp10 as u32)).to_dd(),
        Ordering::Less => sx.wide_product(pow10_scaled((-exp10) as u32)).to_dd(),
        Ordering::Equal => x,
    };

    let ten = DoubleDouble::from(10.0);

    while y >= ten {
        y /= ten;
        exp10 += 1;
    }

    while y < DoubleDouble::ONE {
        y *= ten;
        exp10 -= 1;
    }

    (y, exp10)
}

fn extract_digits(mut y: DoubleDouble, count: usize) -> ([u8; MAX_DISPLAY_DIGITS], bool) {
    debug_assert!((1..=MAX_DISPLAY_DIGITS).contains(&count));

    let mut digits = [0_u8; MAX_DISPLAY_DIGITS];
    let ten = DoubleDouble::from(10.0);

    for slot in digits.iter_mut().take(count) {
        let mut d = Float::floor(y.hi);

        if d == y.hi && y.lo < 0.0 {
            d -= 1.0;
        }

        let digit = (d as i32).clamp(0, 9) as u8;
        *slot = digit;
        y = (y - DoubleDouble::from(f64::from(digit))) * ten;
    }

    if y < DoubleDouble::from(5.0) {
        return (digits, false);
    }

    for slot in digits[..count].iter_mut().rev() {
        if *slot < 9 {
            *slot += 1;
            return (digits, false);
        }

        *slot = 0;
    }

    digits[0] = 1;

    (digits, true)
}

#[cfg(feature = "alloc")]
type DecimalBuf = alloc::string::String;

#[cfg(not(feature = "alloc"))]
struct DecimalBuf {
    bytes: [u8; 160],
    len: usize,
}

#[cfg(not(feature = "alloc"))]
impl DecimalBuf {
    fn with_capacity(_: usize) -> Self {
        Self {
            bytes: [0; 160],
            len: 0,
        }
    }

    fn push(&mut self, c: char) {
        let mut enc = [0_u8; 4];
        self.push_str(c.encode_utf8(&mut enc));
    }

    fn push_str(&mut self, s: &str) {
        let avail = self.bytes.len().saturating_sub(self.len);
        let n = s.len().min(avail);

        self.bytes[self.len..self.len + n].copy_from_slice(&s.as_bytes()[..n]);
        self.len += n;
    }

    fn as_str(&self) -> &str {
        core::str::from_utf8(&self.bytes[..self.len]).unwrap_or("")
    }
}

#[cfg(not(feature = "alloc"))]
impl fmt::Write for DecimalBuf {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        self.push_str(s);
        Ok(())
    }
}

#[cfg(not(feature = "alloc"))]
impl core::ops::Deref for DecimalBuf {
    type Target = str;

    fn deref(&self) -> &str {
        self.as_str()
    }
}

fn push_scientific(
    buf: &mut DecimalBuf,
    digits: &[u8],
    exp10: i32,
    prec: Option<usize>,
    marker: char,
) {
    buf.push((b'0' + digits[0]) as char);

    match prec {
        Some(0) => {}
        Some(p) => {
            buf.push('.');

            for i in 0..p {
                let d = digits.get(i + 1).copied().unwrap_or(0);
                buf.push((b'0' + d) as char);
            }
        }
        None => {
            if digits.len() > 1 {
                buf.push('.');

                for &d in &digits[1..] {
                    buf.push((b'0' + d) as char);
                }
            }
        }
    }

    let _ = write!(buf, "{marker}{exp10}");
}

fn push_fixed(buf: &mut DecimalBuf, digits: &[u8], exp10: i32, prec: Option<usize>) {
    if exp10 >= 0 {
        let int_len = (exp10 + 1) as usize;

        for i in 0..int_len {
            let d = digits.get(i).copied().unwrap_or(0);
            buf.push((b'0' + d) as char);
        }

        match prec {
            Some(0) => {}
            Some(p) => {
                buf.push('.');

                for i in 0..p {
                    let d = digits.get(int_len + i).copied().unwrap_or(0);
                    buf.push((b'0' + d) as char);
                }
            }
            None => {
                if digits.len() > int_len {
                    buf.push('.');

                    for &d in &digits[int_len..] {
                        buf.push((b'0' + d) as char);
                    }
                }
            }
        }
    } else {
        buf.push('0');
        let leading_zeros = (-exp10 - 1) as usize;

        match prec {
            Some(0) => {}
            Some(p) => {
                buf.push('.');

                for i in 0..p {
                    let d = if i < leading_zeros {
                        0
                    } else {
                        digits.get(i - leading_zeros).copied().unwrap_or(0)
                    };
                    buf.push((b'0' + d) as char);
                }
            }
            None => {
                buf.push('.');

                for _ in 0..leading_zeros {
                    buf.push('0');
                }

                for &d in digits {
                    buf.push((b'0' + d) as char);
                }
            }
        }
    }
}

impl DoubleDouble {
    fn is_nonnegative(self) -> bool {
        if self.hi == 0.0 {
            if self.lo == 0.0 {
                self.hi.is_sign_positive()
            } else {
                self.lo.is_sign_positive()
            }
        } else {
            self.hi.is_sign_positive()
        }
    }

    fn fmt_exp(self, f: &mut fmt::Formatter<'_>, marker: char) -> fmt::Result {
        if !self.hi.is_finite() || (self.hi == 0.0 && self.lo == 0.0) {
            return if marker == 'e' {
                LowerExp::fmt(&self.hi, f)
            } else {
                UpperExp::fmt(&self.hi, f)
            };
        }

        let (y, mut exp10) = normalize_decimal(self.abs());
        let prec = f.precision();
        let count = prec.map_or(MAX_DISPLAY_DIGITS, |p| {
            p.saturating_add(1).min(MAX_DISPLAY_DIGITS)
        });
        let (digits, carried) = extract_digits(y, count);

        if carried {
            exp10 += 1;
        }

        let mut len = count;

        if prec.is_none() {
            while len > 1 && digits[len - 1] == 0 {
                len -= 1;
            }
        }

        let mut buf = DecimalBuf::with_capacity(len + 16);
        push_scientific(&mut buf, &digits[..len], exp10, prec, marker);

        f.pad_integral(self.is_nonnegative(), "", &buf)
    }
}

impl Display for DoubleDouble {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if !self.hi.is_finite() || (self.hi == 0.0 && self.lo == 0.0) {
            return Display::fmt(&self.hi, f);
        }

        let (y, mut exp10) = normalize_decimal(self.abs());
        let mut buf = DecimalBuf::with_capacity(MAX_DISPLAY_DIGITS + 16);

        if let Some(prec) = f.precision() {
            let needed = i64::from(exp10) + 1 + prec as i64;

            match needed.cmp(&0) {
                Ordering::Less => {
                    buf.push('0');

                    if prec > 0 {
                        buf.push('.');

                        for _ in 0..prec {
                            buf.push('0');
                        }
                    }
                }
                Ordering::Equal => {
                    if y >= DoubleDouble::from(5.0) {
                        if prec == 0 {
                            buf.push('1');
                        } else {
                            buf.push_str("0.");

                            for _ in 1..prec {
                                buf.push('0');
                            }

                            buf.push('1');
                        }
                    } else {
                        buf.push('0');

                        if prec > 0 {
                            buf.push('.');

                            for _ in 0..prec {
                                buf.push('0');
                            }
                        }
                    }
                }
                Ordering::Greater => {
                    let count = (needed as usize).min(MAX_DISPLAY_DIGITS);
                    let (digits, carried) = extract_digits(y, count);

                    if carried {
                        exp10 += 1;
                    }

                    push_fixed(&mut buf, &digits[..count], exp10, Some(prec));
                }
            }
        } else {
            let (digits, carried) = extract_digits(y, MAX_DISPLAY_DIGITS);

            if carried {
                exp10 += 1;
            }

            let mut len = MAX_DISPLAY_DIGITS;

            while len > 1 && digits[len - 1] == 0 {
                len -= 1;
            }

            if (-4..MAX_DISPLAY_DIGITS as i32).contains(&exp10) {
                push_fixed(&mut buf, &digits[..len], exp10, None);
            } else {
                push_scientific(&mut buf, &digits[..len], exp10, None, 'e');
            }
        }

        f.pad_integral(self.is_nonnegative(), "", &buf)
    }
}

impl LowerExp for DoubleDouble {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.fmt_exp(f, 'e')
    }
}

impl UpperExp for DoubleDouble {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.fmt_exp(f, 'E')
    }
}

#[cfg(test)]
mod tests {
    use super::{DoubleDouble as D, two_prod, two_sum};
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
            ((max_root.shifted(-100) * max_root.shifted(-100)) - D::from(f64::MAX).shifted(-200))
                .abs()
                <= D::from(f64::MAX).shifted(-200) * D::from(1e-30)
        );

        let min_root = D::from(f64::MIN_POSITIVE).sqrt();

        assert_eq!(min_root, D::from(f64::MIN_POSITIVE.sqrt()));

        let tiny = f64::from_bits(1);

        assert_eq!(D::from(tiny).sqrt(), D::from(tiny.sqrt()));

        let three_tiny = D::from(3.0 * tiny);
        let three_tiny_root = three_tiny.sqrt();

        assert!(
            ((three_tiny_root.shifted(550) * three_tiny_root.shifted(550))
                - three_tiny.shifted(1100))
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
}

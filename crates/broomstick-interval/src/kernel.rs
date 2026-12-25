//! Directed rounding without floating-point arithmetic or environment changes.
//! Finite endpoints are decoded as integer significands and binary exponents.
//! Integer quotient and remainder select adjacent representable endpoints, including gradual
//! underflow and overflow.

use core::cmp::Ordering;

#[cfg(feature = "exact")]
use num_bigint::{BigInt, BigUint};
#[cfg(feature = "exact")]
use num_rational::BigRational;
#[cfg(feature = "exact")]
use num_traits::{One, Signed, ToPrimitive, Zero};

#[cfg(feature = "exact")]
pub type Rational = BigRational;

/// Supported binary endpoints. Only `f32` and `f64` implement this trait.
pub trait EnclosureScalar: Binary {}

impl EnclosureScalar for f32 {}
impl EnclosureScalar for f64 {}

/// All stored bounds and kernel intermediates are integer encodings. Floating
/// values cross the opaque bitcast boundary only when entering the public API;
/// subsequent classification/rounding cannot be rewritten as FP operations.
#[derive(Clone, Copy, Debug)]
pub struct Endpoint<F: EnclosureScalar> {
    bits: F::Encoding,
}

impl<F: EnclosureScalar> Endpoint<F> {
    // Canonical zero enclosure has a negative lower and positive upper zero.
    pub(super) const ZERO_BOUNDS: (Self, Self) = (
        Self {
            bits: F::ZERO_BOUNDS.0,
        },
        Self {
            bits: F::ZERO_BOUNDS.1,
        },
    );

    pub(super) const ONE_BOUNDS: (Self, Self) =
        (Self { bits: F::ONE_BITS }, Self { bits: F::ONE_BITS });

    /// Width of the binary representation in bits.
    pub const BITS: u32 = F::SIGN_BITS.ilog2() + 1;

    /// Construct from IEEE bits. For binary32 only the low 32 bits are used.
    pub fn from_bits(bits: u64) -> Self {
        Self {
            bits: F::pack_bits(bits),
        }
    }

    /// IEEE bits, zero-extended for binary32.
    pub fn to_bits(self) -> u64 {
        F::encoding_bits(self.bits)
    }

    /// Preserve the input bit pattern, including signed zeros and subnormals.
    pub fn from_float(value: F) -> Self {
        Self::from_bits(value.bits())
    }

    /// Recover the floating-point value without rounding.
    pub fn to_float(self) -> F {
        F::from_bits(F::encoding_bits(self.bits))
    }
}

impl<F: EnclosureScalar> Binary for Endpoint<F> {
    type Encoding = F::Encoding;
    const ZERO_BOUNDS: (Self::Encoding, Self::Encoding) = F::ZERO_BOUNDS;
    const ONE_BITS: Self::Encoding = F::ONE_BITS;
    const FRACTION: u32 = F::FRACTION;
    const BIAS: i32 = F::BIAS;
    const INFINITY_BITS: u64 = F::INFINITY_BITS;
    const SIGN_BITS: u64 = F::SIGN_BITS;

    fn bits(self) -> u64 {
        self.to_bits()
    }

    fn from_bits(bits: u64) -> Self {
        Self::from_bits(bits)
    }

    fn pack_bits(bits: u64) -> Self::Encoding {
        F::pack_bits(bits)
    }

    fn encoding_bits(bits: Self::Encoding) -> u64 {
        F::encoding_bits(bits)
    }
}

// The private kernel also operates on integer encodings. Keep those
// implementation details out of the public scalar contract.
pub trait Binary: Copy + core::fmt::Debug + core::fmt::Display {
    type Encoding: Copy + core::fmt::Debug;
    const ZERO_BOUNDS: (Self::Encoding, Self::Encoding);
    const ONE_BITS: Self::Encoding;
    const FRACTION: u32;
    const BIAS: i32;
    const INFINITY_BITS: u64;
    const SIGN_BITS: u64;

    fn bits(self) -> u64;
    fn from_bits(bits: u64) -> Self;
    fn pack_bits(bits: u64) -> Self::Encoding;
    fn encoding_bits(bits: Self::Encoding) -> u64;
}

impl<F: EnclosureScalar> core::fmt::Display for Endpoint<F> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        core::fmt::Display::fmt(&self.to_float(), f)
    }
}

macro_rules! endpoints {
    ($f:ty, $bits:ty, $one:expr, $frac:expr, $bias:expr, $inf:expr, $sign:expr) => {
        impl Binary for $f {
            type Encoding = $bits;
            const ZERO_BOUNDS: ($bits, $bits) = ($sign, 0);
            const ONE_BITS: $bits = $one;
            const FRACTION: u32 = $frac;
            const BIAS: i32 = $bias;
            const INFINITY_BITS: u64 = $inf;
            const SIGN_BITS: u64 = $sign;
            // Keep the bitcast behind a non-inlined ABI boundary. LLVM can
            // otherwise rewrite integer zero/classification tests of float
            // bitcasts into FP comparisons, whose subnormal behavior depends
            // on FTZ/DAZ. The caller must receive an opaque integer encoding.
            #[inline(never)]
            fn bits(self) -> u64 {
                self.to_bits() as u64
            }

            fn from_bits(bits: u64) -> Self {
                <$f>::from_bits(bits as $bits)
            }

            fn pack_bits(bits: u64) -> $bits {
                bits as $bits
            }

            fn encoding_bits(bits: $bits) -> u64 {
                bits as u64
            }
        }
    };
}

endpoints!(f32, u32, 0x3f80_0000, 23, 127, 0x7f80_0000, 0x8000_0000);
endpoints!(
    f64,
    u64,
    0x3ff0_0000_0000_0000,
    52,
    1023,
    0x7ff0_0000_0000_0000,
    0x8000_0000_0000_0000
);

pub fn zero<F: Binary>() -> F {
    F::from_bits(0)
}

pub(crate) fn infinity<F: Binary>(negative: bool) -> F {
    F::from_bits(F::INFINITY_BITS | if negative { F::SIGN_BITS } else { 0 })
}

pub fn is_zero<F: Binary>(x: F) -> bool {
    x.bits() & !F::SIGN_BITS == 0
}

pub fn is_finite<F: Binary>(x: F) -> bool {
    x.bits() & !F::SIGN_BITS < F::INFINITY_BITS
}

pub(crate) fn is_nan<F: Binary>(x: F) -> bool {
    x.bits() & !F::SIGN_BITS > F::INFINITY_BITS
}

pub fn negative<F: Binary>(x: F) -> bool {
    x.bits() & F::SIGN_BITS != 0
}

pub fn negate<F: Binary>(x: F) -> F {
    F::from_bits(x.bits() ^ F::SIGN_BITS)
}

pub fn cmp<F: Binary>(a: F, b: F) -> Ordering {
    if is_zero(a) && is_zero(b) {
        return Ordering::Equal;
    }

    match (negative(a), negative(b)) {
        (true, false) => Ordering::Less,
        (false, true) => Ordering::Greater,
        (true, true) => b.bits().cmp(&a.bits()),
        (false, false) => a.bits().cmp(&b.bits()),
    }
}

pub(crate) fn min<F: Binary>(a: F, b: F) -> F {
    if cmp(a, b).is_le() { a } else { b }
}

pub fn max<F: Binary>(a: F, b: F) -> F {
    if cmp(a, b).is_ge() { a } else { b }
}

pub(crate) fn abs_bits<F: Binary>(x: F) -> F {
    F::from_bits(x.bits() & !F::SIGN_BITS)
}

pub(crate) fn one<F: Binary>() -> F {
    F::from_bits(F::encoding_bits(F::ONE_BITS))
}

#[cfg(feature = "exact")]
pub fn rational<F: Binary>(value: F) -> Rational {
    assert!(is_finite(value));

    let (significand, power) = decode(value);
    let numerator = BigInt::from(significand) * if negative(value) { -1 } else { 1 };

    if power >= 0 {
        Rational::from_integer(numerator << power as usize)
    } else {
        Rational::new(numerator, BigInt::one() << (-power) as usize)
    }
}

pub fn decode<F: Binary>(value: F) -> (u128, i32) {
    let bits = value.bits() & !F::SIGN_BITS;
    let exponent = (bits >> F::FRACTION) as i32;
    let fraction = bits & ((1u64 << F::FRACTION) - 1);
    let significand = if exponent == 0 {
        fraction
    } else {
        fraction | (1u64 << F::FRACTION)
    };

    let power = exponent.max(1) - F::BIAS - F::FRACTION as i32;

    (u128::from(significand), power)
}

#[cfg(feature = "exact")]
pub(crate) fn log2_floor(n: &BigUint, d: &BigUint) -> i32 {
    let mut e = n.bits() as i32 - d.bits() as i32;
    let below = if e >= 0 {
        n < &(d << e as usize)
    } else {
        &(n << (-e) as usize) < d
    };

    if below {
        e -= 1;
    }

    e
}

#[cfg(feature = "exact")]
fn encode<F: Binary>(significand: BigUint, unit: i32, up: bool) -> F {
    encode_u64(
        significand
            .to_u64()
            .expect("rounded significand fits endpoint precision"),
        unit,
        up,
    )
}

fn encode_u64<F: Binary>(mut significand: u64, mut unit: i32, up: bool) -> F {
    if significand == 0 {
        return F::from_bits(if up { 0 } else { F::SIGN_BITS });
    }

    if significand >= (1u64 << (F::FRACTION + 1)) {
        significand >>= 1;
        unit += 1;
    }

    let hidden = 1u64 << F::FRACTION;

    if significand < hidden {
        return F::from_bits(significand);
    }

    let exponent = unit + F::FRACTION as i32 + F::BIAS;
    let bits = ((exponent as u64) << F::FRACTION) | (significand - hidden);

    if bits >= F::INFINITY_BITS {
        F::from_bits(if up {
            F::INFINITY_BITS
        } else {
            F::INFINITY_BITS - 1
        })
    } else {
        F::from_bits(bits)
    }
}

// Exact dyadic/rational rounding for arbitrary u128 ratios.
// Uses direct division when shifting fits in u128, and bit-by-bit restoring
// division when denominator bit-width leaves too few headroom bits.
pub fn round_ratio<F: Binary>(n: u128, d: u128, power: i32, neg: bool, up: bool) -> F {
    if n == 0 {
        return F::from_bits(if up { 0 } else { F::SIGN_BITS });
    }

    let upward = up != neg;
    let mut e = n.ilog2() as i32 - d.ilog2() as i32;

    if if e >= 0 {
        n < (d << e)
    } else {
        (n << (-e)) < d
    } {
        e -= 1;
    }

    let exponent = e + power;
    let signed = |magnitude: u64| F::from_bits(magnitude | if neg { F::SIGN_BITS } else { 0 });

    if exponent > F::BIAS {
        return signed(if upward {
            F::INFINITY_BITS
        } else {
            F::INFINITY_BITS - 1
        });
    }

    let minimum = 1 - F::BIAS - F::FRACTION as i32;

    if exponent < minimum {
        return signed(if upward { 1 } else { 0 });
    }

    let unit = (exponent - F::FRACTION as i32).max(minimum);
    let shift = power - unit;

    let q = if (shift >= 0 && n.leading_zeros() >= shift as u32)
        || (shift < 0 && d.leading_zeros() >= (-shift) as u32)
    {
        let (num, den) = if shift >= 0 {
            (n << shift as u32, d)
        } else {
            (n, d << (-shift) as u32)
        };

        (num / den + u128::from(upward && !num.is_multiple_of(den))) as u64
    } else {
        // Restoring binary long division over the exact k + 1 significand bits.
        let k = (exponent - unit) as u32;
        let (mut rem, mut rem_hi, denom) = if e >= 0 {
            (n, false, d << e as u32)
        } else {
            let v = n << ((-e - 1) as u32);
            (v << 1, (v >> 127) != 0, d)
        };

        let mut quot = 0_u64;

        for step in 0..=k {
            quot <<= 1;

            if rem_hi || rem >= denom {
                rem = rem.wrapping_sub(denom);
                rem_hi = false;
                quot |= 1;
            }

            if step < k {
                rem_hi = (rem >> 127) != 0;
                rem <<= 1;
            }
        }

        quot + u64::from(upward && (rem_hi || rem != 0))
    };

    let result = encode_u64::<F>(q, unit, upward);

    if neg { negate(result) } else { result }
}

#[cfg(feature = "exact")]
pub fn round<F: Binary>(value: &Rational, up: bool) -> F {
    if value.is_zero() {
        return F::from_bits(if up { 0 } else { F::SIGN_BITS });
    }

    let neg = value.is_negative();
    let upward_magnitude = up != neg;
    let n = value.numer().magnitude();
    let d = value.denom().magnitude();
    let exponent = log2_floor(n, d);

    if exponent > F::BIAS {
        return F::from_bits(
            (if upward_magnitude {
                F::INFINITY_BITS
            } else {
                F::INFINITY_BITS - 1
            }) | if neg { F::SIGN_BITS } else { 0 },
        );
    }

    let unit = (exponent - F::FRACTION as i32).max(1 - F::BIAS - F::FRACTION as i32);
    let (n, d) = if unit >= 0 {
        (n.clone(), d << unit as usize)
    } else {
        (n << (-unit) as usize, d.clone())
    };

    let mut q = &n / &d;

    if upward_magnitude && &q * &d != n {
        q += 1u32;
    }

    let result: F = encode(q, unit, upward_magnitude);

    if neg { negate(result) } else { result }
}

pub fn add<F: Binary>(a: F, b: F, up: bool) -> F {
    if !is_finite(a) {
        return a;
    }

    if !is_finite(b) {
        return b;
    }

    if is_zero(a) {
        return b;
    }

    if is_zero(b) {
        return a;
    }

    add_finite(a, b, up, false)
}

/// Round the exact midpoint once, without overflowing a sum or prematurely
/// underflowing either endpoint's half. The public caller supplies finite bounds.
pub(super) fn midpoint<F: Binary>(a: F, b: F) -> F {
    debug_assert!(is_finite(a) && is_finite(b));

    let half = |value: F| {
        let (n, power) = decode(value);
        round_ratio(n, 1, power - 1, negative(value), false)
    };

    let result = if is_zero(a) {
        half(b)
    } else if is_zero(b) {
        half(a)
    } else {
        add_finite(a, b, false, true)
    };

    if is_zero(result) {
        F::from_bits(F::SIGN_BITS)
    } else {
        result
    }
}

// Sharing the aligned significand sum keeps ordinary addition and midpoint
// rounding on the same integer path. Inline to specialize the constant scale.
#[inline(always)]
fn add_finite<F: Binary>(a: F, b: F, up: bool, halve: bool) -> F {
    debug_assert!(is_finite(a) && is_finite(b) && !is_zero(a) && !is_zero(b));

    let ((a, b), (an, ae), (bn, be)) = if decode(a).1 >= decode(b).1 {
        ((a, b), decode(a), decode(b))
    } else {
        ((b, a), decode(b), decode(a))
    };

    let gap = (ae - be) as u32;

    if gap > 64 {
        // With this gap the larger operand's half is exactly representable and
        // normal: its exponent exceeds the minimum quantum by at least 65.
        // The smaller half still determines which directed neighbor is needed.
        let magnitude = (a.bits() & !F::SIGN_BITS) - (u64::from(halve) << F::FRACTION);
        let same_sign = negative(a) == negative(b);
        let upward = up != negative(a);
        let magnitude = match (same_sign, upward) {
            (true, true) => magnitude + 1,
            (false, false) => magnitude - 1,
            _ => magnitude,
        };

        return F::from_bits(magnitude | if negative(a) { F::SIGN_BITS } else { 0 });
    }

    let an = an << gap;
    let (n, neg) = if negative(a) == negative(b) {
        (an + bn, negative(a))
    } else if an >= bn {
        (an - bn, negative(a))
    } else {
        (bn - an, negative(b))
    };

    round_ratio(n, 1, be - i32::from(halve), neg, up)
}

pub fn multiply<F: Binary>(a: F, b: F, up: bool) -> F {
    if is_zero(a) || is_zero(b) {
        return zero();
    }

    if !is_finite(a) || !is_finite(b) {
        return infinity(negative(a) != negative(b));
    }

    let (an, ae) = decode(a);
    let (bn, be) = decode(b);

    round_ratio(an * bn, 1, ae + be, negative(a) != negative(b), up)
}

pub fn divide<F: Binary>(a: F, b: F, up: bool) -> F {
    assert!(!is_zero(b));

    if !is_finite(b) {
        return zero();
    }

    if !is_finite(a) {
        return infinity(negative(a) != negative(b));
    }

    let (an, ae) = decode(a);
    let (bn, be) = decode(b);

    round_ratio(an, bn, ae - be, negative(a) != negative(b), up)
}

/// Upward-rounded half-width `(b - a) / 2` without overflowing `b - a`.
pub(super) fn radius<F: Binary>(a: F, b: F) -> F {
    if !is_finite(a) || !is_finite(b) {
        return infinity(false);
    }

    let neg_a = negate(a);
    let half = |value: F| {
        let (n, power) = decode(value);
        round_ratio(n, 1, power - 1, negative(value), true)
    };

    if is_zero(b) {
        half(neg_a)
    } else if is_zero(neg_a) {
        half(b)
    } else {
        add_finite(b, neg_a, true, true)
    }
}

/// Directed nonnegative integer power `a^exp`.
pub(super) fn pow_u32<F: Binary>(a: F, mut exp: u32, up: bool) -> F {
    if exp == 0 {
        return one();
    }

    if exp == 1 {
        return a;
    }

    let neg_result = negative(a) && (exp & 1 != 0);
    let upward = up != neg_result;
    let mut base = abs_bits(a);
    let mut acc = one::<F>();

    while exp != 0 {
        if exp & 1 != 0 {
            acc = multiply(acc, base, upward);
        }

        exp >>= 1;

        if exp != 0 {
            base = multiply(base, base, upward);
        }
    }

    if neg_result { negate(acc) } else { acc }
}

/// Directed Euclidean norm `sqrt(x^2 + y^2)` for nonnegative operands without
/// intermediate overflow or underflow.
pub(super) fn hypot_point<F: Binary>(x: F, y: F, up: bool) -> F {
    if !is_finite(x) || !is_finite(y) {
        return infinity(false);
    }

    if is_zero(x) {
        return y;
    }

    if is_zero(y) {
        return x;
    }

    let (big, small) = if cmp(x, y).is_ge() { (x, y) } else { (y, x) };
    let (bn, be) = decode(big);
    let (sn, se) = decode(small);
    let e_big = be + bn.ilog2() as i32;
    let e_small = se + sn.ilog2() as i32;

    if e_big - e_small > 60 {
        return if up {
            F::from_bits(big.bits() + 1)
        } else {
            big
        };
    }

    // Both scaled operands have exponent in [-60, 0], so scaling by 2^-e_big is exact.
    let big_s: F = round_ratio(bn, 1, be - e_big, false, false);
    let small_s: F = round_ratio(sn, 1, se - e_big, false, false);
    let sum_sq = add(
        multiply(big_s, big_s, up),
        multiply(small_s, small_s, up),
        up,
    );
    let root_s = sqrt(sum_sq, up);
    let (rn, re) = decode(root_s);

    round_ratio(rn, 1, re + e_big, false, up)
}

pub(crate) fn sqrt<F: Binary>(a: F, up: bool) -> F {
    if !is_finite(a) || is_zero(a) {
        return a;
    }

    let (sig, pow) = decode(a);
    let e = pow + sig.ilog2() as i32;
    let exp = e.div_euclid(2);
    let unit = exp - F::FRACTION as i32;
    let shift = (pow - 2 * unit) as u32;
    let radicand = sig << shift;
    let mut q = radicand.isqrt();

    if up && q * q != radicand {
        q += 1;
    }

    encode_u64(q as u64, unit, up)
}

#[cfg(feature = "exact")]
pub fn decimal(text: &str) -> Result<Rational, super::EnclosureError> {
    use super::EnclosureError;

    // Bound resource use on untrusted input. This is a parse error, never a
    // fallback to rounded conversion. Exponents cover binary64's full range.
    if text.len() > 4096 {
        return Err(EnclosureError::InvalidDecimal);
    }

    let (mantissa, exponent) = match text.split_once(['e', 'E']) {
        Some((m, e)) => (
            m,
            e.parse::<i32>()
                .map_err(|_| EnclosureError::InvalidDecimal)?,
        ),
        None => (text, 0),
    };

    let (negative, digits) = if let Some(s) = mantissa.strip_prefix('-') {
        (true, s)
    } else {
        (false, mantissa.strip_prefix('+').unwrap_or(mantissa))
    };

    let (whole, fraction) = digits.split_once('.').unwrap_or((digits, ""));

    if whole.len() + fraction.len() == 0
        || !whole
            .bytes()
            .chain(fraction.bytes())
            .all(|b| b.is_ascii_digit())
    {
        return Err(EnclosureError::InvalidDecimal);
    }

    let power = exponent
        .checked_sub(fraction.len() as i32)
        .filter(|p| p.unsigned_abs() <= 4096)
        .ok_or(EnclosureError::InvalidDecimal)?;

    let n = whole
        .bytes()
        .chain(fraction.bytes())
        .fold(BigInt::zero(), |n, digit| {
            n * 10 + BigInt::from(digit - b'0')
        });

    let n = if negative { -n } else { n };
    let ten = BigInt::from(10).pow(power.unsigned_abs());

    Ok(if power >= 0 {
        Rational::from_integer(n * ten)
    } else {
        Rational::new(n, ten)
    })
}

#[cfg(feature = "exact")]
pub fn integer(n: i64) -> Rational {
    Rational::from_integer(BigInt::from(n))
}

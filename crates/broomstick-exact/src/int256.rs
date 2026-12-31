//! Fixed-width 256-bit exact integer arithmetic ([`U256`], [`I256`]) and
//! overflow-free exact `i64` geometric determinant primitives.
//!
//! Every operation is `#![no_std]`, `#![forbid(unsafe_code)]`, and performs
//! zero heap allocations.

use core::cmp::Ordering;
use core::fmt::{self, Debug, Display};
use core::ops::{
    Add, AddAssign, BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Div, DivAssign,
    Mul, MulAssign, Neg, Not, Rem, RemAssign, Shl, ShlAssign, Shr, ShrAssign, Sub, SubAssign,
};

use crate::ExactError;

// ============================================================================
// U256 — Fixed-Width Unsigned 256-Bit Integer (Little-Endian Limbs)
// ============================================================================

/// Fixed-width 256-bit unsigned integer stored as four little-endian `u64` limbs.
///
/// Limb `0` holds the least significant 64 bits and limb `3` holds the most
/// significant 64 bits.
///
/// # Examples
///
/// ```
#[cfg_attr(any(doc, doctest), doc = "use broomstick_exact::U256;")]
#[cfg_attr(not(any(doc, doctest)), doc = "use broomstick::exact::U256;")]
///
/// let prod = U256::mul_wide_u128(u128::MAX, u128::MAX);
/// let (q, r) = prod.div_rem(U256::from_u128(u128::MAX));
/// assert_eq!(q, U256::from_u128(u128::MAX));
/// assert_eq!(r, U256::ZERO);
/// ```
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct U256 {
    limbs: [u64; 4],
}

impl U256 {
    /// Bit width of [`U256`].
    pub const BITS: u32 = 256;

    /// Additive identity (`0`).
    pub const ZERO: Self = Self { limbs: [0; 4] };

    /// Multiplicative identity (`1`).
    pub const ONE: Self = Self {
        limbs: [1, 0, 0, 0],
    };

    /// Smallest representable value (`0`).
    pub const MIN: Self = Self::ZERO;

    /// Largest representable value (`2^256 - 1`).
    pub const MAX: Self = Self {
        limbs: [u64::MAX; 4],
    };

    /// Construct directly from little-endian `[l0, l1, l2, l3]` limbs.
    #[inline]
    #[must_use]
    pub const fn from_limbs(limbs: [u64; 4]) -> Self {
        Self { limbs }
    }

    /// Extract the four little-endian `u64` limbs.
    #[inline]
    #[must_use]
    pub const fn limbs(self) -> [u64; 4] {
        self.limbs
    }

    /// Construct from a `u64`.
    #[inline]
    #[must_use]
    pub const fn from_u64(v: u64) -> Self {
        Self {
            limbs: [v, 0, 0, 0],
        }
    }

    /// Construct from a `u128`.
    #[inline]
    #[must_use]
    pub const fn from_u128(v: u128) -> Self {
        Self {
            limbs: [v as u64, (v >> 64) as u64, 0, 0],
        }
    }

    /// Construct directly from low and high 128-bit halves.
    #[inline]
    #[must_use]
    pub const fn from_lo_hi(lo: u128, hi: u128) -> Self {
        Self {
            limbs: [lo as u64, (lo >> 64) as u64, hi as u64, (hi >> 64) as u64],
        }
    }

    /// Extract the low 128 bits.
    #[inline]
    #[must_use]
    pub const fn lo(self) -> u128 {
        (self.limbs[0] as u128) | ((self.limbs[1] as u128) << 64)
    }

    /// Extract the high 128 bits.
    #[inline]
    #[must_use]
    pub const fn hi(self) -> u128 {
        (self.limbs[2] as u128) | ((self.limbs[3] as u128) << 64)
    }

    /// Whether this integer is even (`(self & 1) == 0`).
    #[inline]
    #[must_use]
    pub const fn is_even(self) -> bool {
        (self.limbs[0] & 1) == 0
    }

    /// Return `Some(u128)` if `self <= u128::MAX`, or `None` otherwise.
    #[inline]
    #[must_use]
    pub const fn to_u128_checked(self) -> Option<u128> {
        if (self.limbs[2] | self.limbs[3]) == 0 {
            Some(self.lo())
        } else {
            None
        }
    }

    /// Convert to `u128`, clamping values above `u128::MAX` to `u128::MAX`.
    #[inline]
    #[must_use]
    pub const fn to_u128_saturating(self) -> u128 {
        if (self.limbs[2] | self.limbs[3]) == 0 {
            self.lo()
        } else {
            u128::MAX
        }
    }

    /// Compare two [`U256`] values in `const` context.
    #[inline]
    #[must_use]
    pub const fn cmp_const(self, rhs: Self) -> Ordering {
        let mut i = 4;

        while i > 0 {
            i -= 1;

            if self.limbs[i] < rhs.limbs[i] {
                return Ordering::Less;
            }

            if self.limbs[i] > rhs.limbs[i] {
                return Ordering::Greater;
            }
        }

        Ordering::Equal
    }

    /// Construct from 32 little-endian bytes.
    #[inline]
    #[must_use]
    pub const fn from_le_bytes(bytes: [u8; 32]) -> Self {
        let l0 = u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]);
        let l1 = u64::from_le_bytes([
            bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
        ]);
        let l2 = u64::from_le_bytes([
            bytes[16], bytes[17], bytes[18], bytes[19], bytes[20], bytes[21], bytes[22], bytes[23],
        ]);
        let l3 = u64::from_le_bytes([
            bytes[24], bytes[25], bytes[26], bytes[27], bytes[28], bytes[29], bytes[30], bytes[31],
        ]);

        Self {
            limbs: [l0, l1, l2, l3],
        }
    }

    /// Convert to 32 little-endian bytes.
    #[inline]
    #[must_use]
    pub const fn to_le_bytes(self) -> [u8; 32] {
        let b0 = self.limbs[0].to_le_bytes();
        let b1 = self.limbs[1].to_le_bytes();
        let b2 = self.limbs[2].to_le_bytes();
        let b3 = self.limbs[3].to_le_bytes();

        [
            b0[0], b0[1], b0[2], b0[3], b0[4], b0[5], b0[6], b0[7], b1[0], b1[1], b1[2], b1[3],
            b1[4], b1[5], b1[6], b1[7], b2[0], b2[1], b2[2], b2[3], b2[4], b2[5], b2[6], b2[7],
            b3[0], b3[1], b3[2], b3[3], b3[4], b3[5], b3[6], b3[7],
        ]
    }

    /// Whether this integer equals zero.
    #[inline]
    #[must_use]
    pub const fn is_zero(self) -> bool {
        (self.limbs[0] | self.limbs[1] | self.limbs[2] | self.limbs[3]) == 0
    }

    /// Number of leading zero bits in `[0, 256]`.
    #[inline]
    #[must_use]
    pub const fn leading_zeros(self) -> u32 {
        if self.limbs[3] != 0 {
            self.limbs[3].leading_zeros()
        } else if self.limbs[2] != 0 {
            64 + self.limbs[2].leading_zeros()
        } else if self.limbs[1] != 0 {
            128 + self.limbs[1].leading_zeros()
        } else {
            192 + self.limbs[0].leading_zeros()
        }
    }

    /// Number of trailing zero bits in `[0, 256]`.
    #[inline]
    #[must_use]
    pub const fn trailing_zeros(self) -> u32 {
        if self.limbs[0] != 0 {
            self.limbs[0].trailing_zeros()
        } else if self.limbs[1] != 0 {
            64 + self.limbs[1].trailing_zeros()
        } else if self.limbs[2] != 0 {
            128 + self.limbs[2].trailing_zeros()
        } else {
            192 + self.limbs[3].trailing_zeros()
        }
    }

    /// Minimum number of bits required to represent this value (`0` for zero).
    #[inline]
    #[must_use]
    pub const fn bits(self) -> u32 {
        256 - self.leading_zeros()
    }

    /// Test whether bit `idx` (`0 <= idx < 256`) is set.
    #[inline]
    #[must_use]
    pub const fn bit(self, idx: u32) -> bool {
        if idx >= 256 {
            return false;
        }

        let limb = (idx / 64) as usize;
        let offset = idx % 64;

        ((self.limbs[limb] >> offset) & 1) != 0
    }

    /// Return a copy of `self` with bit `idx` (`0 <= idx < 256`) set to `1`.
    ///
    /// If `idx >= 256`, returns `self` unchanged.
    #[inline]
    #[must_use]
    pub const fn with_bit_set(mut self, idx: u32) -> Self {
        if idx < 256 {
            let limb = (idx / 64) as usize;
            let offset = idx % 64;
            self.limbs[limb] |= 1_u64 << offset;
        }

        self
    }

    /// Addition returning `(wrapped_sum, overflowed)`.
    #[inline]
    #[must_use]
    pub const fn overflowing_add(self, rhs: Self) -> (Self, bool) {
        let (l0, c0) = self.limbs[0].overflowing_add(rhs.limbs[0]);

        let (t1, c1a) = self.limbs[1].overflowing_add(rhs.limbs[1]);
        let (l1, c1b) = t1.overflowing_add(c0 as u64);
        let c1 = c1a | c1b;

        let (t2, c2a) = self.limbs[2].overflowing_add(rhs.limbs[2]);
        let (l2, c2b) = t2.overflowing_add(c1 as u64);
        let c2 = c2a | c2b;

        let (t3, c3a) = self.limbs[3].overflowing_add(rhs.limbs[3]);
        let (l3, c3b) = t3.overflowing_add(c2 as u64);
        let c3 = c3a | c3b;

        (
            Self {
                limbs: [l0, l1, l2, l3],
            },
            c3,
        )
    }

    /// Checked unsigned addition, returning `None` on overflow.
    #[inline]
    #[must_use]
    pub const fn checked_add(self, rhs: Self) -> Option<Self> {
        let (sum, overflow) = self.overflowing_add(rhs);

        if overflow { None } else { Some(sum) }
    }

    /// Wrapping unsigned addition modulo `2^256`.
    #[inline]
    #[must_use]
    pub const fn wrapping_add(self, rhs: Self) -> Self {
        self.overflowing_add(rhs).0
    }

    /// Subtraction returning `(wrapped_diff, borrowed)`.
    #[inline]
    #[must_use]
    pub const fn overflowing_sub(self, rhs: Self) -> (Self, bool) {
        let (l0, b0) = self.limbs[0].overflowing_sub(rhs.limbs[0]);

        let (t1, b1a) = self.limbs[1].overflowing_sub(rhs.limbs[1]);
        let (l1, b1b) = t1.overflowing_sub(b0 as u64);
        let b1 = b1a | b1b;

        let (t2, b2a) = self.limbs[2].overflowing_sub(rhs.limbs[2]);
        let (l2, b2b) = t2.overflowing_sub(b1 as u64);
        let b2 = b2a | b2b;

        let (t3, b3a) = self.limbs[3].overflowing_sub(rhs.limbs[3]);
        let (l3, b3b) = t3.overflowing_sub(b2 as u64);
        let b3 = b3a | b3b;

        (
            Self {
                limbs: [l0, l1, l2, l3],
            },
            b3,
        )
    }

    /// Checked unsigned subtraction, returning `None` on underflow.
    #[inline]
    #[must_use]
    pub const fn checked_sub(self, rhs: Self) -> Option<Self> {
        let (diff, borrow) = self.overflowing_sub(rhs);

        if borrow { None } else { Some(diff) }
    }

    /// Wrapping unsigned subtraction modulo `2^256`.
    #[inline]
    #[must_use]
    pub const fn wrapping_sub(self, rhs: Self) -> Self {
        self.overflowing_sub(rhs).0
    }

    /// Multiply by a single `u64`, returning `(low_256_bits, carry_u64)`.
    #[inline]
    #[must_use]
    pub const fn overflowing_mul_u64(self, rhs: u64) -> (Self, u64) {
        let r = rhs as u128;

        let p0 = (self.limbs[0] as u128) * r;
        let l0 = p0 as u64;
        let c0 = p0 >> 64;

        let p1 = (self.limbs[1] as u128) * r + c0;
        let l1 = p1 as u64;
        let c1 = p1 >> 64;

        let p2 = (self.limbs[2] as u128) * r + c1;
        let l2 = p2 as u64;
        let c2 = p2 >> 64;

        let p3 = (self.limbs[3] as u128) * r + c2;
        let l3 = p3 as u64;
        let c3 = (p3 >> 64) as u64;

        (
            Self {
                limbs: [l0, l1, l2, l3],
            },
            c3,
        )
    }

    /// Checked multiplication by a `u64`, returning `None` on overflow.
    #[inline]
    #[must_use]
    pub const fn checked_mul_u64(self, rhs: u64) -> Option<Self> {
        let (prod, carry) = self.overflowing_mul_u64(rhs);

        if carry != 0 { None } else { Some(prod) }
    }

    /// Wrapping multiplication by a `u64` (panics in debug builds on overflow).
    #[inline]
    #[must_use]
    pub const fn mul_u64(self, rhs: u64) -> Self {
        let (prod, carry) = self.overflowing_mul_u64(rhs);
        debug_assert!(carry == 0, "U256::mul_u64 overflow");
        prod
    }

    /// Exact widening multiplication `u128 × u128 -> U256` (never overflows).
    #[inline]
    #[must_use]
    pub const fn mul_wide_u128(a: u128, b: u128) -> Self {
        let a0 = a as u64 as u128;
        let a1 = (a >> 64) as u64 as u128;
        let b0 = b as u64 as u128;
        let b1 = (b >> 64) as u64 as u128;

        let p00 = a0 * b0;
        let p01 = a0 * b1;
        let p10 = a1 * b0;
        let p11 = a1 * b1;

        let l0 = p00 as u64;

        let mid = (p00 >> 64) + (p01 as u64 as u128) + (p10 as u64 as u128);
        let l1 = mid as u64;

        let hi = (mid >> 64) + (p01 >> 64) + (p10 >> 64) + (p11 as u64 as u128);
        let l2 = hi as u64;

        let l3 = ((hi >> 64) + (p11 >> 64)) as u64;

        Self {
            limbs: [l0, l1, l2, l3],
        }
    }

    /// Full 256×256 multiplication returning `(low_256_bits, overflowed)`.
    #[inline]
    #[must_use]
    pub const fn overflowing_mul(self, rhs: Self) -> (Self, bool) {
        let mut out = [0_u64; 4];
        let mut overflow = false;
        let mut i = 0;

        while i < 4 {
            let ai = self.limbs[i] as u128;

            if ai != 0 {
                let mut carry = 0_u128;
                let mut j = 0;

                while j < 4 {
                    let prod = ai * (rhs.limbs[j] as u128) + carry;
                    let k = i + j;

                    if k < 4 {
                        let sum = (out[k] as u128) + (prod & (u64::MAX as u128));
                        out[k] = sum as u64;
                        carry = (prod >> 64) + (sum >> 64);
                    } else {
                        if prod != 0 {
                            overflow = true;
                        }

                        carry = prod >> 64;
                    }

                    j += 1;
                }

                if carry != 0 {
                    overflow = true;
                }
            }

            i += 1;
        }

        (Self { limbs: out }, overflow)
    }

    /// Checked 256×256 unsigned multiplication, returning `None` on overflow.
    #[inline]
    #[must_use]
    pub const fn checked_mul(self, rhs: Self) -> Option<Self> {
        let (prod, overflow) = self.overflowing_mul(rhs);

        if overflow { None } else { Some(prod) }
    }

    /// Wrapping 256×256 unsigned multiplication modulo `2^256`.
    #[inline]
    #[must_use]
    pub const fn wrapping_mul(self, rhs: Self) -> Self {
        self.overflowing_mul(rhs).0
    }

    /// Shift left by `bits` (`0..256`; shifts `>= 256` yield `ZERO`).
    #[inline]
    #[must_use]
    pub const fn shl_bits(self, bits: u32) -> Self {
        if bits == 0 {
            return self;
        }

        if bits >= 256 {
            return Self::ZERO;
        }

        let limb_shift = (bits / 64) as usize;
        let bit_shift = bits % 64;
        let mut out = [0_u64; 4];

        if bit_shift == 0 {
            let mut i = 3_usize;

            while i >= limb_shift {
                out[i] = self.limbs[i - limb_shift];

                if i == 0 {
                    break;
                }

                i -= 1;
            }
        } else {
            let rev_shift = 64 - bit_shift;
            let mut i = 3_usize;

            while i >= limb_shift {
                let lo = self.limbs[i - limb_shift] << bit_shift;
                let hi = if i > limb_shift {
                    self.limbs[i - limb_shift - 1] >> rev_shift
                } else {
                    0
                };
                out[i] = lo | hi;

                if i == 0 {
                    break;
                }

                i -= 1;
            }
        }

        Self { limbs: out }
    }

    /// Logical shift right by `bits` (`0..256`; shifts `>= 256` yield `ZERO`).
    #[inline]
    #[must_use]
    pub const fn shr_bits(self, bits: u32) -> Self {
        if bits == 0 {
            return self;
        }

        if bits >= 256 {
            return Self::ZERO;
        }

        let limb_shift = (bits / 64) as usize;
        let bit_shift = bits % 64;
        let mut out = [0_u64; 4];

        if bit_shift == 0 {
            let mut i = 0_usize;

            while i + limb_shift < 4 {
                out[i] = self.limbs[i + limb_shift];
                i += 1;
            }
        } else {
            let rev_shift = 64 - bit_shift;
            let mut i = 0_usize;

            while i + limb_shift < 4 {
                let lo = self.limbs[i + limb_shift] >> bit_shift;
                let hi = if i + limb_shift + 1 < 4 {
                    self.limbs[i + limb_shift + 1] << rev_shift
                } else {
                    0
                };
                out[i] = lo | hi;
                i += 1;
            }
        }

        Self { limbs: out }
    }

    #[inline]
    const fn shr_one(self) -> Self {
        Self {
            limbs: [
                (self.limbs[0] >> 1) | (self.limbs[1] << 63),
                (self.limbs[1] >> 1) | (self.limbs[2] << 63),
                (self.limbs[2] >> 1) | (self.limbs[3] << 63),
                self.limbs[3] >> 1,
            ],
        }
    }

    /// Divide by a non-zero `u64`, returning `(quotient, remainder)`.
    ///
    /// # Panics
    ///
    /// Panics if `rhs == 0`.
    #[inline]
    #[must_use]
    pub const fn div_rem_u64(self, rhs: u64) -> (Self, u64) {
        assert!(rhs != 0, "U256::div_rem_u64 division by zero");

        let d = rhs as u128;

        let n3 = self.limbs[3] as u128;
        let q3 = (n3 / d) as u64;
        let r3 = n3 % d;

        let n2 = (r3 << 64) | (self.limbs[2] as u128);
        let q2 = (n2 / d) as u64;
        let r2 = n2 % d;

        let n1 = (r2 << 64) | (self.limbs[1] as u128);
        let q1 = (n1 / d) as u64;
        let r1 = n1 % d;

        let n0 = (r1 << 64) | (self.limbs[0] as u128);
        let q0 = (n0 / d) as u64;
        let r0 = (n0 % d) as u64;

        (
            Self {
                limbs: [q0, q1, q2, q3],
            },
            r0,
        )
    }

    /// Checked unsigned Euclidean division returning `Some((quotient, remainder))`,
    /// or `None` if `rhs == 0`.
    #[inline]
    #[must_use]
    pub const fn checked_div_rem(self, rhs: Self) -> Option<(Self, Self)> {
        if rhs.is_zero() {
            return None;
        }

        match self.cmp_const(rhs) {
            Ordering::Less => return Some((Self::ZERO, self)),
            Ordering::Equal => return Some((Self::ONE, Self::ZERO)),
            Ordering::Greater => {}
        }

        // Fast path: 64-bit divisor.
        if (rhs.limbs[1] | rhs.limbs[2] | rhs.limbs[3]) == 0 {
            let (q, r) = self.div_rem_u64(rhs.limbs[0]);
            return Some((q, Self::from_u64(r)));
        }

        // Fast path: both operands fit in 128 bits.
        if (self.limbs[2] | self.limbs[3] | rhs.limbs[2] | rhs.limbs[3]) == 0 {
            let a = (self.limbs[0] as u128) | ((self.limbs[1] as u128) << 64);
            let b = (rhs.limbs[0] as u128) | ((rhs.limbs[1] as u128) << 64);

            return Some((Self::from_u128(a / b), Self::from_u128(a % b)));
        }

        // General 256-bit shift-restoring binary long division (0 allocations).
        let shift = self.bits() - rhs.bits();
        let mut rem = self;
        let mut quot = Self::ZERO;
        let mut divisor = rhs.shl_bits(shift);
        let mut bit = shift;

        loop {
            if !matches!(rem.cmp_const(divisor), Ordering::Less) {
                rem = rem.wrapping_sub(divisor);
                quot = quot.with_bit_set(bit);
            }

            if bit == 0 {
                break;
            }

            bit -= 1;
            divisor = divisor.shr_one();
        }

        Some((quot, rem))
    }

    /// Unsigned division returning `(quotient, remainder)`.
    ///
    /// # Panics
    ///
    /// Panics if `rhs == U256::ZERO`.
    #[inline]
    #[must_use]
    pub const fn div_rem(self, rhs: Self) -> (Self, Self) {
        match self.checked_div_rem(rhs) {
            Some(qr) => qr,
            None => panic!("U256::div_rem division by zero"),
        }
    }

    /// Exact full widening `256 × 256 -> 512`-bit product returning `(low, high)`.
    #[inline]
    #[must_use]
    pub const fn widening_mul(self, rhs: Self) -> (Self, Self) {
        let mut acc = [0_u64; 8];
        let mut i = 0;

        while i < 4 {
            let mut carry = 0_u128;
            let mut j = 0;

            while j < 4 {
                let prod =
                    (self.limbs[i] as u128) * (rhs.limbs[j] as u128) + (acc[i + j] as u128) + carry;
                acc[i + j] = prod as u64;
                carry = prod >> 64;
                j += 1;
            }

            acc[i + 4] = carry as u64;
            i += 1;
        }

        (
            Self {
                limbs: [acc[0], acc[1], acc[2], acc[3]],
            },
            Self {
                limbs: [acc[4], acc[5], acc[6], acc[7]],
            },
        )
    }

    /// Exact unsigned greatest common divisor (binary Stein algorithm, zero divisions).
    ///
    /// Returns `U256::ZERO` if both inputs are zero.
    #[inline]
    #[must_use]
    pub const fn gcd(mut a: Self, mut b: Self) -> Self {
        if a.is_zero() {
            return b;
        }

        if b.is_zero() {
            return a;
        }

        let shift_a = a.trailing_zeros();
        let shift_b = b.trailing_zeros();
        let common_shift = if shift_a < shift_b { shift_a } else { shift_b };

        a = a.shr_bits(shift_a);

        loop {
            b = b.shr_bits(b.trailing_zeros());

            if matches!(a.cmp_const(b), Ordering::Greater) {
                (a, b) = (b, a);
            }

            b = b.wrapping_sub(a);

            if b.is_zero() {
                break;
            }
        }

        a.shl_bits(common_shift)
    }

    /// Compare exact 512-bit products `a * b` against `c * d` with zero overflow.
    #[inline]
    #[must_use]
    pub const fn cmp_mul(a: Self, b: Self, c: Self, d: Self) -> Ordering {
        let (lo1, hi1) = a.widening_mul(b);
        let (lo2, hi2) = c.widening_mul(d);

        match hi1.cmp_const(hi2) {
            Ordering::Equal => lo1.cmp_const(lo2),
            other => other,
        }
    }

    /// Convert to `f64` with round-to-nearest-even semantics (exact up to 53 bits,
    /// `<= 0.5 ULP` over the entire `[0, 2^256 - 1]` range).
    #[inline]
    #[must_use]
    pub fn to_f64_lossy(self) -> f64 {
        if self.is_zero() {
            return 0.0;
        }

        let bit_len = self.bits();

        if bit_len <= 64 {
            return self.limbs[0] as f64;
        }

        // Extract top 54 bits (53 significand + 1 round bit) plus sticky bit.
        let shift = bit_len - 54;
        let top54 = self.shr_bits(shift).limbs[0];
        let low_mask_nonzero = !self.shl_bits(256 - shift).is_zero();

        let mant = top54 >> 1;
        let round_bit = (top54 & 1) != 0;
        let rounded = if round_bit && (low_mask_nonzero || (mant & 1) != 0) {
            mant + 1
        } else {
            mant
        };

        let exp = (shift + 1) as i32;

        broomstick_core::scaled::scale_pow2(rounded as f64, exp)
    }
}

impl Ord for U256 {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        for i in (0..4).rev() {
            match self.limbs[i].cmp(&other.limbs[i]) {
                Ordering::Equal => continue,
                ord => return ord,
            }
        }

        Ordering::Equal
    }
}

impl PartialOrd for U256 {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl From<u64> for U256 {
    #[inline]
    fn from(v: u64) -> Self {
        Self::from_u64(v)
    }
}

impl From<u128> for U256 {
    #[inline]
    fn from(v: u128) -> Self {
        Self::from_u128(v)
    }
}

impl Add for U256 {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self {
        let (sum, overflow) = self.overflowing_add(rhs);
        debug_assert!(!overflow, "U256 addition overflow");
        sum
    }
}

impl AddAssign for U256 {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

impl Sub for U256 {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        let (diff, borrow) = self.overflowing_sub(rhs);
        debug_assert!(!borrow, "U256 subtraction underflow");
        diff
    }
}

impl SubAssign for U256 {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}

impl Mul for U256 {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        let (prod, overflow) = self.overflowing_mul(rhs);
        debug_assert!(!overflow, "U256 multiplication overflow");
        prod
    }
}

impl MulAssign for U256 {
    #[inline]
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

impl Div for U256 {
    type Output = Self;

    #[inline]
    fn div(self, rhs: Self) -> Self {
        self.div_rem(rhs).0
    }
}

impl DivAssign for U256 {
    #[inline]
    fn div_assign(&mut self, rhs: Self) {
        *self = *self / rhs;
    }
}

impl Rem for U256 {
    type Output = Self;

    #[inline]
    fn rem(self, rhs: Self) -> Self {
        self.div_rem(rhs).1
    }
}

impl RemAssign for U256 {
    #[inline]
    fn rem_assign(&mut self, rhs: Self) {
        *self = *self % rhs;
    }
}

impl Shl<u32> for U256 {
    type Output = Self;

    #[inline]
    fn shl(self, rhs: u32) -> Self {
        self.shl_bits(rhs)
    }
}

impl ShlAssign<u32> for U256 {
    #[inline]
    fn shl_assign(&mut self, rhs: u32) {
        *self = self.shl_bits(rhs);
    }
}

impl Shr<u32> for U256 {
    type Output = Self;

    #[inline]
    fn shr(self, rhs: u32) -> Self {
        self.shr_bits(rhs)
    }
}

impl ShrAssign<u32> for U256 {
    #[inline]
    fn shr_assign(&mut self, rhs: u32) {
        *self = self.shr_bits(rhs);
    }
}

impl BitAnd for U256 {
    type Output = Self;

    #[inline]
    fn bitand(self, rhs: Self) -> Self {
        Self {
            limbs: [
                self.limbs[0] & rhs.limbs[0],
                self.limbs[1] & rhs.limbs[1],
                self.limbs[2] & rhs.limbs[2],
                self.limbs[3] & rhs.limbs[3],
            ],
        }
    }
}

impl BitAndAssign for U256 {
    #[inline]
    fn bitand_assign(&mut self, rhs: Self) {
        *self = *self & rhs;
    }
}

impl BitOr for U256 {
    type Output = Self;

    #[inline]
    fn bitor(self, rhs: Self) -> Self {
        Self {
            limbs: [
                self.limbs[0] | rhs.limbs[0],
                self.limbs[1] | rhs.limbs[1],
                self.limbs[2] | rhs.limbs[2],
                self.limbs[3] | rhs.limbs[3],
            ],
        }
    }
}

impl BitOrAssign for U256 {
    #[inline]
    fn bitor_assign(&mut self, rhs: Self) {
        *self = *self | rhs;
    }
}

impl BitXor for U256 {
    type Output = Self;

    #[inline]
    fn bitxor(self, rhs: Self) -> Self {
        Self {
            limbs: [
                self.limbs[0] ^ rhs.limbs[0],
                self.limbs[1] ^ rhs.limbs[1],
                self.limbs[2] ^ rhs.limbs[2],
                self.limbs[3] ^ rhs.limbs[3],
            ],
        }
    }
}

impl BitXorAssign for U256 {
    #[inline]
    fn bitxor_assign(&mut self, rhs: Self) {
        *self = *self ^ rhs;
    }
}

impl Not for U256 {
    type Output = Self;

    #[inline]
    fn not(self) -> Self {
        Self {
            limbs: [
                !self.limbs[0],
                !self.limbs[1],
                !self.limbs[2],
                !self.limbs[3],
            ],
        }
    }
}

impl Display for U256 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_zero() {
            return f.write_str("0");
        }

        // 2^256 - 1 has 78 decimal digits.
        let mut buf = [0_u8; 80];
        let mut idx = buf.len();
        let mut cur = *self;

        while !cur.is_zero() {
            let (q, rem) = cur.div_rem_u64(1_000_000_000);
            cur = q;

            let mut chunk = rem;

            if cur.is_zero() {
                while chunk > 0 {
                    idx -= 1;
                    buf[idx] = b'0' + (chunk % 10) as u8;
                    chunk /= 10;
                }
            } else {
                for _ in 0..9 {
                    idx -= 1;
                    buf[idx] = b'0' + (chunk % 10) as u8;
                    chunk /= 10;
                }
            }
        }

        let s = core::str::from_utf8(&buf[idx..]).unwrap_or("0");

        f.write_str(s)
    }
}

impl Debug for U256 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "U256({self})")
    }
}

// ============================================================================
// I256 — Fixed-Width Signed 256-Bit Two's-Complement Integer
// ============================================================================

/// Fixed-width 256-bit signed two's-complement integer stored as four
/// little-endian `u64` limbs.
///
/// # Examples
///
/// ```
#[cfg_attr(any(doc, doctest), doc = "use broomstick_exact::I256;")]
#[cfg_attr(not(any(doc, doctest)), doc = "use broomstick::exact::I256;")]
///
/// let a = I256::mul_wide_i128(i128::MIN, i128::MAX);
/// assert!(a.is_negative());
/// assert_eq!(a.signum(), -1);
/// ```
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct I256 {
    limbs: [u64; 4],
}

impl I256 {
    /// Bit width of [`I256`].
    pub const BITS: u32 = 256;

    /// Additive identity (`0`).
    pub const ZERO: Self = Self { limbs: [0; 4] };

    /// Multiplicative identity (`+1`).
    pub const ONE: Self = Self {
        limbs: [1, 0, 0, 0],
    };

    /// Negative one (`-1`).
    pub const NEG_ONE: Self = Self {
        limbs: [u64::MAX; 4],
    };

    /// Smallest representable value (`-2^255`).
    pub const MIN: Self = Self {
        limbs: [0, 0, 0, 1_u64 << 63],
    };

    /// Largest representable value (`2^255 - 1`).
    pub const MAX: Self = Self {
        limbs: [u64::MAX, u64::MAX, u64::MAX, i64::MAX as u64],
    };

    /// Construct directly from two's-complement little-endian limbs.
    #[inline]
    #[must_use]
    pub const fn from_limbs(limbs: [u64; 4]) -> Self {
        Self { limbs }
    }

    /// Extract the underlying two's-complement little-endian limbs.
    #[inline]
    #[must_use]
    pub const fn limbs(self) -> [u64; 4] {
        self.limbs
    }

    /// Reinterpret the raw bits of a [`U256`] as a two's-complement [`I256`].
    #[inline]
    #[must_use]
    pub const fn from_u256_wrapping(u: U256) -> Self {
        Self { limbs: u.limbs }
    }

    /// Reinterpret the raw two's-complement bits of this [`I256`] as [`U256`].
    #[inline]
    #[must_use]
    pub const fn to_u256_wrapping(self) -> U256 {
        U256 { limbs: self.limbs }
    }

    /// Construct from a `u64`.
    #[inline]
    #[must_use]
    pub const fn from_u64(v: u64) -> Self {
        Self {
            limbs: [v, 0, 0, 0],
        }
    }

    /// Construct from an `i64` with sign extension.
    #[inline]
    #[must_use]
    pub const fn from_i64(v: i64) -> Self {
        let sign = (v >> 63) as u64;

        Self {
            limbs: [v as u64, sign, sign, sign],
        }
    }

    /// Construct from a `u128`.
    #[inline]
    #[must_use]
    pub const fn from_u128(v: u128) -> Self {
        Self {
            limbs: [v as u64, (v >> 64) as u64, 0, 0],
        }
    }

    /// Construct directly from raw two's-complement low and high 128-bit bit halves.
    #[inline]
    #[must_use]
    pub const fn from_lo_hi(lo: u128, hi: u128) -> Self {
        Self {
            limbs: [lo as u64, (lo >> 64) as u64, hi as u64, (hi >> 64) as u64],
        }
    }

    /// Extract the raw two's-complement low 128-bit half.
    #[inline]
    #[must_use]
    pub const fn lo(self) -> u128 {
        (self.limbs[0] as u128) | ((self.limbs[1] as u128) << 64)
    }

    /// Extract the raw two's-complement high 128-bit half.
    #[inline]
    #[must_use]
    pub const fn hi(self) -> u128 {
        (self.limbs[2] as u128) | ((self.limbs[3] as u128) << 64)
    }

    /// Whether this integer is even (`(self & 1) == 0`).
    #[inline]
    #[must_use]
    pub const fn is_even(self) -> bool {
        (self.limbs[0] & 1) == 0
    }

    /// Return `Some(u128)` if `0 <= self <= u128::MAX`, or `None` otherwise.
    #[inline]
    #[must_use]
    pub const fn to_u128_checked(self) -> Option<u128> {
        if (self.limbs[2] | self.limbs[3]) == 0 {
            Some(self.lo())
        } else {
            None
        }
    }

    /// Convert to `u128`, clamping negative values to `0` and values above
    /// `u128::MAX` to `u128::MAX`.
    #[inline]
    #[must_use]
    pub const fn to_u128_saturating(self) -> u128 {
        if self.is_negative() {
            return 0;
        }

        if (self.limbs[2] | self.limbs[3]) == 0 {
            self.lo()
        } else {
            u128::MAX
        }
    }

    /// Compare two [`I256`] values in `const` context.
    #[inline]
    #[must_use]
    pub const fn cmp_const(self, rhs: Self) -> Ordering {
        let lhs_hi = self.limbs[3] as i64;
        let rhs_hi = rhs.limbs[3] as i64;

        if lhs_hi < rhs_hi {
            return Ordering::Less;
        }

        if lhs_hi > rhs_hi {
            return Ordering::Greater;
        }

        let mut i = 3;

        while i > 0 {
            i -= 1;

            if self.limbs[i] < rhs.limbs[i] {
                return Ordering::Less;
            }

            if self.limbs[i] > rhs.limbs[i] {
                return Ordering::Greater;
            }
        }

        Ordering::Equal
    }

    /// Construct from an `i128` with sign extension.
    #[inline]
    #[must_use]
    pub const fn from_i128(v: i128) -> Self {
        let sign = (v >> 127) as u64;

        Self {
            limbs: [v as u64, (v >> 64) as u64, sign, sign],
        }
    }

    /// Construct from an unsigned magnitude and sign flag, returning `None` if
    /// the signed value lies outside `[I256::MIN, I256::MAX]`.
    #[inline]
    #[must_use]
    pub const fn from_u256_sign(mag: U256, neg: bool) -> Option<Self> {
        if mag.is_zero() {
            return Some(Self::ZERO);
        }

        if neg {
            if matches!(
                mag.cmp_const(Self::MIN.to_u256_wrapping()),
                Ordering::Greater
            ) {
                return None;
            }

            Some(Self::from_u256_wrapping(mag).wrapping_neg())
        } else {
            if matches!(
                mag.cmp_const(Self::MAX.to_u256_wrapping()),
                Ordering::Greater
            ) {
                return None;
            }

            Some(Self::from_u256_wrapping(mag))
        }
    }

    /// Convert to `i128` if `self` lies within `[i128::MIN, i128::MAX]`.
    #[inline]
    #[must_use]
    pub const fn to_i128_checked(self) -> Option<i128> {
        let lo = (self.limbs[0] as u128) | ((self.limbs[1] as u128) << 64);
        let val = lo as i128;
        let expected_sign = (val >> 127) as u64;

        if self.limbs[2] == expected_sign && self.limbs[3] == expected_sign {
            Some(val)
        } else {
            None
        }
    }

    /// Convert to `i64` if `self` lies within `[i64::MIN, i64::MAX]`.
    #[inline]
    #[must_use]
    pub const fn to_i64_checked(self) -> Option<i64> {
        let val = self.limbs[0] as i64;
        let expected_sign = (val >> 63) as u64;

        if self.limbs[1] == expected_sign
            && self.limbs[2] == expected_sign
            && self.limbs[3] == expected_sign
        {
            Some(val)
        } else {
            None
        }
    }

    /// Convert to `i64`, clamping out-of-range values to `[i64::MIN, i64::MAX]`.
    #[inline]
    #[must_use]
    pub const fn to_i64_saturating(self) -> i64 {
        if let Some(v) = self.to_i64_checked() {
            v
        } else if self.is_negative() {
            i64::MIN
        } else {
            i64::MAX
        }
    }

    /// Whether this integer equals zero.
    #[inline]
    #[must_use]
    pub const fn is_zero(self) -> bool {
        (self.limbs[0] | self.limbs[1] | self.limbs[2] | self.limbs[3]) == 0
    }

    /// Whether this integer is strictly negative (`< 0`).
    #[inline]
    #[must_use]
    pub const fn is_negative(self) -> bool {
        (self.limbs[3] as i64) < 0
    }

    /// Whether this integer is strictly positive (`> 0`).
    #[inline]
    #[must_use]
    pub const fn is_positive(self) -> bool {
        !self.is_negative() && !self.is_zero()
    }

    /// Return `-1` if negative, `0` if zero, and `+1` if positive.
    #[inline]
    #[must_use]
    pub const fn signum(self) -> i8 {
        if self.is_negative() {
            -1
        } else if self.is_zero() {
            0
        } else {
            1
        }
    }

    /// Exact unsigned magnitude as [`U256`] (exact even for [`Self::MIN`]).
    #[inline]
    #[must_use]
    pub const fn abs_u256(self) -> U256 {
        if self.is_negative() {
            self.wrapping_neg().to_u256_wrapping()
        } else {
            self.to_u256_wrapping()
        }
    }

    /// Wrapping two's-complement negation (`wrapping_neg(MIN) == MIN`).
    #[inline]
    #[must_use]
    pub const fn wrapping_neg(self) -> Self {
        let inv = U256::from_limbs([
            !self.limbs[0],
            !self.limbs[1],
            !self.limbs[2],
            !self.limbs[3],
        ]);

        Self::from_u256_wrapping(inv.wrapping_add(U256::ONE))
    }

    /// Checked negation, returning `None` only for [`Self::MIN`].
    #[inline]
    #[must_use]
    pub const fn checked_neg(self) -> Option<Self> {
        if self.limbs[0] == 0
            && self.limbs[1] == 0
            && self.limbs[2] == 0
            && self.limbs[3] == (1_u64 << 63)
        {
            None
        } else {
            Some(self.wrapping_neg())
        }
    }

    /// Signed addition returning `(wrapped_sum, overflowed)`.
    #[inline]
    #[must_use]
    pub const fn overflowing_add(self, rhs: Self) -> (Self, bool) {
        let sum =
            Self::from_u256_wrapping(self.to_u256_wrapping().wrapping_add(rhs.to_u256_wrapping()));
        let lhs_neg = self.is_negative();
        let rhs_neg = rhs.is_negative();
        let sum_neg = sum.is_negative();
        let overflow = (lhs_neg == rhs_neg) && (sum_neg != lhs_neg);

        (sum, overflow)
    }

    /// Checked signed addition, returning `None` on overflow.
    #[inline]
    #[must_use]
    pub const fn checked_add(self, rhs: Self) -> Option<Self> {
        let (sum, overflow) = self.overflowing_add(rhs);

        if overflow { None } else { Some(sum) }
    }

    /// Wrapping two's-complement addition.
    #[inline]
    #[must_use]
    pub const fn wrapping_add(self, rhs: Self) -> Self {
        self.overflowing_add(rhs).0
    }

    /// Signed subtraction returning `(wrapped_diff, overflowed)`.
    #[inline]
    #[must_use]
    pub const fn overflowing_sub(self, rhs: Self) -> (Self, bool) {
        let diff =
            Self::from_u256_wrapping(self.to_u256_wrapping().wrapping_sub(rhs.to_u256_wrapping()));
        let lhs_neg = self.is_negative();
        let rhs_neg = rhs.is_negative();
        let diff_neg = diff.is_negative();
        let overflow = (lhs_neg != rhs_neg) && (diff_neg != lhs_neg);

        (diff, overflow)
    }

    /// Checked signed subtraction, returning `None` on overflow.
    #[inline]
    #[must_use]
    pub const fn checked_sub(self, rhs: Self) -> Option<Self> {
        let (diff, overflow) = self.overflowing_sub(rhs);

        if overflow { None } else { Some(diff) }
    }

    /// Wrapping two's-complement subtraction.
    #[inline]
    #[must_use]
    pub const fn wrapping_sub(self, rhs: Self) -> Self {
        self.overflowing_sub(rhs).0
    }

    /// Exact widening multiplication `i128 × i128 -> I256` (never overflows,
    /// because `|i128::MIN|^2 = 2^254 < 2^255`).
    #[inline]
    #[must_use]
    pub const fn mul_wide_i128(a: i128, b: i128) -> Self {
        let neg = (a < 0) ^ (b < 0);
        let mag = U256::mul_wide_u128(a.unsigned_abs(), b.unsigned_abs());
        let signed = Self::from_u256_wrapping(mag);

        if neg { signed.wrapping_neg() } else { signed }
    }

    /// Exact widening multiplication `i64 × i64 -> i128` (never overflows).
    #[inline]
    #[must_use]
    pub const fn mul_wide_i64(a: i64, b: i64) -> i128 {
        (a as i128) * (b as i128)
    }

    /// Multiply by an unsigned `u64` (panics in debug builds on signed overflow).
    #[inline]
    #[must_use]
    pub const fn mul_u64(self, rhs: u64) -> Self {
        let neg = self.is_negative();
        let (mag, carry) = self.abs_u256().overflowing_mul_u64(rhs);
        let max_mag = if neg {
            Self::MIN.to_u256_wrapping()
        } else {
            Self::MAX.to_u256_wrapping()
        };
        debug_assert!(
            carry == 0 && !matches!(mag.cmp_const(max_mag), Ordering::Greater),
            "I256::mul_u64 signed overflow"
        );
        let signed = Self::from_u256_wrapping(mag);

        if neg { signed.wrapping_neg() } else { signed }
    }

    /// Checked signed 256×256 multiplication.
    #[inline]
    #[must_use]
    pub const fn checked_mul(self, rhs: Self) -> Option<Self> {
        let neg = self.is_negative() ^ rhs.is_negative();
        let (mag, overflow) = self.abs_u256().overflowing_mul(rhs.abs_u256());

        if overflow {
            return None;
        }

        if neg {
            if matches!(
                mag.cmp_const(Self::MIN.to_u256_wrapping()),
                Ordering::Greater
            ) {
                return None;
            }

            Some(Self::from_u256_wrapping(mag).wrapping_neg())
        } else {
            if matches!(
                mag.cmp_const(Self::MAX.to_u256_wrapping()),
                Ordering::Greater
            ) {
                return None;
            }

            Some(Self::from_u256_wrapping(mag))
        }
    }

    /// Wrapping two's-complement 256×256 multiplication.
    #[inline]
    #[must_use]
    pub const fn wrapping_mul(self, rhs: Self) -> Self {
        Self::from_u256_wrapping(self.to_u256_wrapping().wrapping_mul(rhs.to_u256_wrapping()))
    }

    /// Checked truncating signed division returning `Some((quotient, remainder))`,
    /// or `None` on division by zero or `I256::MIN / -1`.
    #[inline]
    #[must_use]
    pub const fn checked_div_rem(self, rhs: Self) -> Option<(Self, Self)> {
        let is_min_div_neg_one = matches!(self.cmp_const(Self::MIN), Ordering::Equal)
            && matches!(rhs.cmp_const(Self::NEG_ONE), Ordering::Equal);

        if rhs.is_zero() || is_min_div_neg_one {
            return None;
        }

        let Some((q_mag, r_mag)) = self.abs_u256().checked_div_rem(rhs.abs_u256()) else {
            return None;
        };

        let q_neg = self.is_negative() ^ rhs.is_negative();
        let r_neg = self.is_negative();

        let q = if q_neg {
            Self::from_u256_wrapping(q_mag).wrapping_neg()
        } else {
            Self::from_u256_wrapping(q_mag)
        };
        let r = if r_neg {
            Self::from_u256_wrapping(r_mag).wrapping_neg()
        } else {
            Self::from_u256_wrapping(r_mag)
        };

        Some((q, r))
    }

    /// Truncating signed division returning `(quotient, remainder)`.
    ///
    /// # Panics
    ///
    /// Panics if `rhs == 0` or `(self == I256::MIN && rhs == -1)`.
    #[inline]
    #[must_use]
    pub const fn div_rem(self, rhs: Self) -> (Self, Self) {
        match self.checked_div_rem(rhs) {
            Some(qr) => qr,
            None => panic!("I256::div_rem division by zero or overflow"),
        }
    }

    /// Checked truncating signed division by an arbitrary unsigned [`U256`]
    /// divisor (including `den >= 2^255`), returning `Some((quotient, remainder))`,
    /// or `None` if `den == U256::ZERO`.
    #[inline]
    #[must_use]
    pub const fn checked_div_rem_u256(self, den: U256) -> Option<(Self, Self)> {
        let Some((q_mag, r_mag)) = self.abs_u256().checked_div_rem(den) else {
            return None;
        };

        let neg = self.is_negative();

        let Some(q) = Self::from_u256_sign(q_mag, neg) else {
            return None;
        };

        let Some(r) = Self::from_u256_sign(r_mag, neg) else {
            return None;
        };

        Some((q, r))
    }

    /// Exact mathematical floor `floor(self / rhs)` for non-zero `rhs`.
    #[inline]
    #[must_use]
    pub const fn div_floor(self, rhs: Self) -> Option<Self> {
        let Some((q, r)) = self.checked_div_rem(rhs) else {
            return None;
        };

        if !r.is_zero() && (self.is_negative() ^ rhs.is_negative()) {
            q.checked_sub(Self::ONE)
        } else {
            Some(q)
        }
    }

    /// Exact mathematical floor `floor(self / den)` for any non-zero unsigned
    /// [`U256`] divisor `den` (including `den >= 2^255`), returning `None` if
    /// `den == U256::ZERO`.
    #[inline]
    #[must_use]
    pub const fn div_floor_u256(self, den: U256) -> Option<Self> {
        let Some((q, r)) = self.checked_div_rem_u256(den) else {
            return None;
        };

        if !r.is_zero() && self.is_negative() {
            q.checked_sub(Self::ONE)
        } else {
            Some(q)
        }
    }

    /// Exact round-half-up `floor(self / den + 1/2)` for strictly positive `den > 0`.
    ///
    /// Maps half-integers toward `+∞`: `-1/2 -> 0`, `+1/2 -> 1`, `-3/2 -> -1`, `+3/2 -> 2`.
    #[inline]
    #[must_use]
    pub const fn div_floor_half_up(self, den: U256) -> Option<Self> {
        let neg = self.is_negative();
        let Some((q_mag, r_mag)) = self.abs_u256().checked_div_rem(den) else {
            return None;
        };

        if r_mag.is_zero() {
            return Self::from_u256_sign(q_mag, neg);
        }

        let rem_cmp = r_mag.cmp_const(den.wrapping_sub(r_mag));

        if !neg {
            if !matches!(rem_cmp, Ordering::Less) {
                let Some(next) = q_mag.checked_add(U256::ONE) else {
                    return None;
                };

                Self::from_u256_sign(next, false)
            } else {
                Self::from_u256_sign(q_mag, false)
            }
        } else if matches!(rem_cmp, Ordering::Greater) {
            let Some(next) = q_mag.checked_add(U256::ONE) else {
                return None;
            };

            Self::from_u256_sign(next, true)
        } else {
            Self::from_u256_sign(q_mag, true)
        }
    }

    /// Exact round-half-away-from-zero for strictly positive `den > 0` (`+1/2 -> +1`, `-1/2 -> -1`).
    #[inline]
    #[must_use]
    pub const fn div_round_half_away(self, den: U256) -> Option<Self> {
        let neg = self.is_negative();
        let Some((q_mag, r_mag)) = self.abs_u256().checked_div_rem(den) else {
            return None;
        };

        if r_mag.is_zero() {
            return Self::from_u256_sign(q_mag, neg);
        }

        let rem_cmp = r_mag.cmp_const(den.wrapping_sub(r_mag));

        if !matches!(rem_cmp, Ordering::Less) {
            let Some(next) = q_mag.checked_add(U256::ONE) else {
                return None;
            };

            Self::from_u256_sign(next, neg)
        } else {
            Self::from_u256_sign(q_mag, neg)
        }
    }

    /// Exact IEEE round-to-nearest-even (ties to even) for strictly positive `den > 0`.
    #[inline]
    #[must_use]
    pub const fn div_round_nearest_even(self, den: U256) -> Option<Self> {
        let neg = self.is_negative();
        let Some((q_mag, r_mag)) = self.abs_u256().checked_div_rem(den) else {
            return None;
        };

        if r_mag.is_zero() {
            return Self::from_u256_sign(q_mag, neg);
        }

        let round_up = match r_mag.cmp_const(den.wrapping_sub(r_mag)) {
            Ordering::Greater => true,
            Ordering::Equal => !q_mag.is_even(),
            Ordering::Less => false,
        };

        if round_up {
            let Some(next) = q_mag.checked_add(U256::ONE) else {
                return None;
            };

            Self::from_u256_sign(next, neg)
        } else {
            Self::from_u256_sign(q_mag, neg)
        }
    }

    /// Compare exact signed 512-bit products `a * b` against `c * d` with zero overflow.
    #[inline]
    #[must_use]
    pub const fn cmp_mul(a: Self, b: Self, c: Self, d: Self) -> Ordering {
        let ab_zero = a.is_zero() || b.is_zero();
        let cd_zero = c.is_zero() || d.is_zero();
        let ab_neg = !ab_zero && (a.is_negative() ^ b.is_negative());
        let cd_neg = !cd_zero && (c.is_negative() ^ d.is_negative());

        match (ab_neg, cd_neg) {
            (true, false) => Ordering::Less,
            (false, true) => Ordering::Greater,
            (false, false) => U256::cmp_mul(a.abs_u256(), b.abs_u256(), c.abs_u256(), d.abs_u256()),
            (true, true) => U256::cmp_mul(c.abs_u256(), d.abs_u256(), a.abs_u256(), b.abs_u256()),
        }
    }

    /// Logical left shift by `bits`.
    #[inline]
    #[must_use]
    pub const fn shl_bits(self, bits: u32) -> Self {
        Self::from_u256_wrapping(self.to_u256_wrapping().shl_bits(bits))
    }

    /// Arithmetic right shift by `bits`, preserving the sign bit.
    #[inline]
    #[must_use]
    pub const fn shr_bits(self, bits: u32) -> Self {
        if bits == 0 {
            return self;
        }

        if bits >= 256 {
            return if self.is_negative() {
                Self::NEG_ONE
            } else {
                Self::ZERO
            };
        }

        let logical = self.to_u256_wrapping().shr_bits(bits);

        if !self.is_negative() {
            return Self::from_u256_wrapping(logical);
        }

        // Fill the upper `bits` positions with 1s.
        let fill = U256::MAX.shl_bits(256 - bits);

        Self::from_u256_wrapping(U256::from_limbs([
            logical.limbs[0] | fill.limbs[0],
            logical.limbs[1] | fill.limbs[1],
            logical.limbs[2] | fill.limbs[2],
            logical.limbs[3] | fill.limbs[3],
        ]))
    }

    /// Convert to `f64` with `<= 0.5 ULP` round-to-nearest-even accuracy.
    #[inline]
    #[must_use]
    pub fn to_f64_lossy(self) -> f64 {
        let mag = self.abs_u256().to_f64_lossy();

        if self.is_negative() { -mag } else { mag }
    }
}

impl Ord for I256 {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        match (self.limbs[3] as i64).cmp(&(other.limbs[3] as i64)) {
            Ordering::Equal => {}
            ord => return ord,
        }

        for i in (0..3).rev() {
            match self.limbs[i].cmp(&other.limbs[i]) {
                Ordering::Equal => continue,
                ord => return ord,
            }
        }

        Ordering::Equal
    }
}

impl PartialOrd for I256 {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl From<i64> for I256 {
    #[inline]
    fn from(v: i64) -> Self {
        Self::from_i64(v)
    }
}

impl From<u64> for I256 {
    #[inline]
    fn from(v: u64) -> Self {
        Self::from_u64(v)
    }
}

impl From<i128> for I256 {
    #[inline]
    fn from(v: i128) -> Self {
        Self::from_i128(v)
    }
}

impl From<u128> for I256 {
    #[inline]
    fn from(v: u128) -> Self {
        Self::from_u128(v)
    }
}

impl Neg for I256 {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self {
        debug_assert!(self != Self::MIN, "I256 negation overflow on I256::MIN");
        self.wrapping_neg()
    }
}

impl Add for I256 {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self {
        let (sum, overflow) = self.overflowing_add(rhs);
        debug_assert!(!overflow, "I256 addition overflow");
        sum
    }
}

impl AddAssign for I256 {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

impl Sub for I256 {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        let (diff, overflow) = self.overflowing_sub(rhs);
        debug_assert!(!overflow, "I256 subtraction overflow");
        diff
    }
}

impl SubAssign for I256 {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}

impl Mul for I256 {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        let checked = self.checked_mul(rhs);
        debug_assert!(checked.is_some(), "I256 multiplication overflow");
        checked.unwrap_or_else(|| self.wrapping_mul(rhs))
    }
}

impl MulAssign for I256 {
    #[inline]
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

impl Div for I256 {
    type Output = Self;

    #[inline]
    fn div(self, rhs: Self) -> Self {
        self.div_rem(rhs).0
    }
}

impl DivAssign for I256 {
    #[inline]
    fn div_assign(&mut self, rhs: Self) {
        *self = *self / rhs;
    }
}

impl Rem for I256 {
    type Output = Self;

    #[inline]
    fn rem(self, rhs: Self) -> Self {
        self.div_rem(rhs).1
    }
}

impl RemAssign for I256 {
    #[inline]
    fn rem_assign(&mut self, rhs: Self) {
        *self = *self % rhs;
    }
}

impl Shl<u32> for I256 {
    type Output = Self;

    #[inline]
    fn shl(self, rhs: u32) -> Self {
        self.shl_bits(rhs)
    }
}

impl ShlAssign<u32> for I256 {
    #[inline]
    fn shl_assign(&mut self, rhs: u32) {
        *self = self.shl_bits(rhs);
    }
}

impl Shr<u32> for I256 {
    type Output = Self;

    #[inline]
    fn shr(self, rhs: u32) -> Self {
        self.shr_bits(rhs)
    }
}

impl ShrAssign<u32> for I256 {
    #[inline]
    fn shr_assign(&mut self, rhs: u32) {
        *self = self.shr_bits(rhs);
    }
}

impl Display for I256 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_negative() {
            f.write_str("-")?;
        }

        Display::fmt(&self.abs_u256(), f)
    }
}

impl Debug for I256 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "I256({self})")
    }
}

// ============================================================================
// Exact Integer Geometric Determinant & Rational Comparison Primitives
// ============================================================================

/// Exact widening multiplication `i64 × i64 -> i128` (never overflows).
#[inline]
#[must_use]
pub const fn mul_wide_i64(a: i64, b: i64) -> i128 {
    (a as i128) * (b as i128)
}

/// Exact sign (`-1`, `0`, or `+1`) of the `2 × 2` determinant `a * d - b * c`
/// over the entire `i64::MIN..=i64::MAX` range with zero overflow.
#[inline]
#[must_use]
pub const fn det2x2_sign_i64(a: i64, b: i64, c: i64, d: i64) -> i8 {
    let lhs = mul_wide_i64(a, d);
    let rhs = mul_wide_i64(b, c);

    if lhs > rhs {
        1
    } else if lhs < rhs {
        -1
    } else {
        0
    }
}

/// Exact sign (`-1`, `0`, or `+1`) of the `2 × 2` determinant `a * d - b * c`
/// over the entire `i128::MIN..=i128::MAX` range with zero overflow.
///
/// Uses an overflow-free native `i128` fast path when all magnitudes satisfy
/// `|x| < 2^63`, falling back to exact 256-bit widening products otherwise.
#[inline]
#[must_use]
pub const fn det2x2_sign_i128(a: i128, b: i128, c: i128, d: i128) -> i8 {
    if (a.unsigned_abs() | b.unsigned_abs() | c.unsigned_abs() | d.unsigned_abs()) < (1_u128 << 63)
    {
        let lhs = a * d;
        let rhs = b * c;

        return if lhs > rhs {
            1
        } else if lhs < rhs {
            -1
        } else {
            0
        };
    }

    let lhs = I256::mul_wide_i128(a, d);
    let rhs = I256::mul_wide_i128(b, c);

    match lhs.cmp_const(rhs) {
        Ordering::Greater => 1,
        Ordering::Less => -1,
        Ordering::Equal => 0,
    }
}

/// Exact sign (`-1`, `0`, or `+1`) of the `3 × 3` matrix determinant `det(m)`
/// over the entire `i64::MIN..=i64::MAX` range with zero overflow.
#[inline]
#[must_use]
pub const fn det3x3_sign_i64(m: [[i64; 3]; 3]) -> i8 {
    let c0 = mul_wide_i64(m[1][1], m[2][2]) - mul_wide_i64(m[1][2], m[2][1]);
    let c1 = mul_wide_i64(m[1][0], m[2][2]) - mul_wide_i64(m[1][2], m[2][0]);
    let c2 = mul_wide_i64(m[1][0], m[2][1]) - mul_wide_i64(m[1][1], m[2][0]);

    let t0 = I256::mul_wide_i128(m[0][0] as i128, c0);
    let t1 = I256::mul_wide_i128(m[0][1] as i128, c1);
    let t2 = I256::mul_wide_i128(m[0][2] as i128, c2);

    t0.wrapping_sub(t1).wrapping_add(t2).signum()
}

/// Exact 2D orientation sign (`+1` CCW, `0` collinear, `-1` CW) for integer
/// coordinates over the full `i64::MIN..=i64::MAX` range with zero overflow.
///
/// Computes the sign of `(a[0] - c[0]) * (b[1] - c[1]) - (a[1] - c[1]) * (b[0] - c[0])`.
#[inline]
#[must_use]
pub const fn orient2d_i64(a: [i64; 2], b: [i64; 2], c: [i64; 2]) -> i8 {
    let acx = (a[0] as i128) - (c[0] as i128);
    let acy = (a[1] as i128) - (c[1] as i128);
    let bcx = (b[0] as i128) - (c[0] as i128);
    let bcy = (b[1] as i128) - (c[1] as i128);

    det2x2_sign_i128(acx, acy, bcx, bcy)
}

/// Exact 320-bit two's-complement accumulator (internal helper for full-range `incircle2d_i64`,
/// where worst-case intermediate products reach `2^258` for `i64::MIN`/`i64::MAX`).
#[derive(Clone, Copy)]
struct I320([u64; 5]);

impl I320 {
    const ZERO: Self = Self([0; 5]);

    #[inline]
    const fn add_limbs(a: [u64; 5], b: [u64; 5]) -> [u64; 5] {
        let mut out = [0_u64; 5];
        let mut carry = 0_u64;
        let mut i = 0;

        while i < 5 {
            let (s1, c1) = a[i].overflowing_add(b[i]);
            let (s2, c2) = s1.overflowing_add(carry);
            out[i] = s2;
            carry = (c1 as u64) + (c2 as u64);
            i += 1;
        }

        out
    }

    #[inline]
    const fn neg(self) -> Self {
        let inv = [!self.0[0], !self.0[1], !self.0[2], !self.0[3], !self.0[4]];
        Self(Self::add_limbs(inv, [1, 0, 0, 0, 0]))
    }

    #[inline]
    const fn add(self, rhs: Self) -> Self {
        Self(Self::add_limbs(self.0, rhs.0))
    }

    /// Exact product of a `<= 129`-bit `U256` (`limbs[3] == 0`) with a signed
    /// `<= 129`-bit `I256` (`abs` has `limbs[3] == 0`), fitting in `< 2^260 << 2^319`.
    #[inline]
    const fn mul_u256_i256(a: U256, b: I256) -> Self {
        let neg = b.is_negative();
        let ub = b.abs_u256();
        let mut out = [0_u64; 5];
        let mut i = 0;

        while i < 3 {
            let ai = a.limbs[i] as u128;

            if ai != 0 {
                let mut carry = 0_u128;
                let mut j = 0;

                while j < 3 {
                    let k = i + j;
                    let prod = ai * (ub.limbs[j] as u128) + carry;
                    let sum = (out[k] as u128) + (prod & (u64::MAX as u128));
                    out[k] = sum as u64;
                    carry = (prod >> 64) + (sum >> 64);
                    j += 1;
                }

                if carry != 0 {
                    let mut k = i + 3;

                    while carry != 0 && k < 5 {
                        let sum = (out[k] as u128) + carry;
                        out[k] = sum as u64;
                        carry = sum >> 64;
                        k += 1;
                    }
                }
            }

            i += 1;
        }

        let res = Self(out);

        if neg { res.neg() } else { res }
    }

    #[inline]
    const fn signum(self) -> i8 {
        if (self.0[4] as i64) < 0 {
            -1
        } else if (self.0[0] | self.0[1] | self.0[2] | self.0[3] | self.0[4]) == 0 {
            0
        } else {
            1
        }
    }
}

/// Exact 2D incircle sign (`+1` inside, `0` cocircular, `-1` outside when
/// `(a, b, c)` is counterclockwise) over the full `i64::MIN..=i64::MAX` range
/// with zero overflow and zero heap allocation.
#[inline]
#[must_use]
pub const fn incircle2d_i64(a: [i64; 2], b: [i64; 2], c: [i64; 2], d: [i64; 2]) -> i8 {
    let adx = (a[0] as i128) - (d[0] as i128);
    let ady = (a[1] as i128) - (d[1] as i128);
    let bdx = (b[0] as i128) - (d[0] as i128);
    let bdy = (b[1] as i128) - (d[1] as i128);
    let cdx = (c[0] as i128) - (d[0] as i128);
    let cdy = (c[1] as i128) - (d[1] as i128);

    // Lifted squared norms fit in <= 129 bits unsigned (`U256`).
    let alift = U256::mul_wide_u128(adx.unsigned_abs(), adx.unsigned_abs())
        .wrapping_add(U256::mul_wide_u128(ady.unsigned_abs(), ady.unsigned_abs()));
    let blift = U256::mul_wide_u128(bdx.unsigned_abs(), bdx.unsigned_abs())
        .wrapping_add(U256::mul_wide_u128(bdy.unsigned_abs(), bdy.unsigned_abs()));
    let clift = U256::mul_wide_u128(cdx.unsigned_abs(), cdx.unsigned_abs())
        .wrapping_add(U256::mul_wide_u128(cdy.unsigned_abs(), cdy.unsigned_abs()));

    // 2×2 minors fit in <= 129 bits signed (`I256`).
    let bc = I256::mul_wide_i128(bdx, cdy).wrapping_sub(I256::mul_wide_i128(bdy, cdx));
    let ca = I256::mul_wide_i128(cdx, ady).wrapping_sub(I256::mul_wide_i128(cdy, adx));
    let ab = I256::mul_wide_i128(adx, bdy).wrapping_sub(I256::mul_wide_i128(ady, bdx));

    let total = I320::ZERO
        .add(I320::mul_u256_i256(alift, bc))
        .add(I320::mul_u256_i256(blift, ca))
        .add(I320::mul_u256_i256(clift, ab));

    total.signum()
}

/// Exact comparison of two signed rationals `n1 / d1` and `n2 / d2` over the
/// full `i128` range using an overflow-free native `i128` fast path when all
/// magnitudes are `< 2^63` and exact 256-bit cross-multiplication otherwise
/// (never overflows, even for `i128::MIN`).
///
/// # Panics
///
/// Panics if `d1 == 0` or `d2 == 0`.
#[inline]
#[must_use]
pub const fn cmp_rational_i128(n1: i128, d1: i128, n2: i128, d2: i128) -> Ordering {
    assert!(
        d1 != 0 && d2 != 0,
        "cmp_rational_i128 requires non-zero denominators"
    );

    let flip = (d1 < 0) ^ (d2 < 0);

    if (n1.unsigned_abs() | d1.unsigned_abs() | n2.unsigned_abs() | d2.unsigned_abs())
        < (1_u128 << 63)
    {
        let lhs = n1 * d2;
        let rhs = n2 * d1;
        let (a, b) = if flip { (rhs, lhs) } else { (lhs, rhs) };

        return if a < b {
            Ordering::Less
        } else if a > b {
            Ordering::Greater
        } else {
            Ordering::Equal
        };
    }

    let lhs = I256::mul_wide_i128(n1, d2);
    let rhs = I256::mul_wide_i128(n2, d1);

    if flip {
        rhs.cmp_const(lhs)
    } else {
        lhs.cmp_const(rhs)
    }
}

/// Fallible version of [`cmp_rational_i128`] returning [`ExactError::DivisionByZero`]
/// if either denominator is zero.
///
/// # Errors
///
/// Returns [`ExactError::DivisionByZero`] when `d1 == 0 || d2 == 0`.
#[inline]
pub const fn try_cmp_rational_i128(
    n1: i128,
    d1: i128,
    n2: i128,
    d2: i128,
) -> Result<Ordering, ExactError> {
    if d1 == 0 || d2 == 0 {
        return Err(ExactError::DivisionByZero);
    }

    Ok(cmp_rational_i128(n1, d1, n2, d2))
}

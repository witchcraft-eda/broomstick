use core::ops::Deref;

#[cfg(feature = "std")]
use std::sync::LazyLock;

use num_bigint::{BigInt, BigUint};
use num_traits::{One, Zero};

use super::RatBounds;
use crate::kernel::{self as k, Rational};

/// Fixed-point binary precision for certified Taylor series evaluation.
pub(super) const FIXED_BITS: usize = 192;

/// Wrapper providing zero-allocation cached `&'static T` under `std` and
/// owned computation under `#![no_std]` + `alloc`.
pub(super) struct Cached<T: 'static>(
    #[cfg(feature = "std")] &'static T,
    #[cfg(not(feature = "std"))] T,
);

impl<T: 'static> Deref for Cached<T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &Self::Target {
        #[cfg(feature = "std")]
        {
            self.0
        }

        #[cfg(not(feature = "std"))]
        {
            &self.0
        }
    }
}

/// Certified `2^-192` upper bound on the Lagrange remainder of the fixed-point
/// Taylor evaluators.
#[cfg(test)]
pub(super) fn taylor_error() -> Rational {
    Rational::new(BigInt::one(), BigInt::one() << FIXED_BITS)
}

fn compute_fixed_scale() -> BigInt {
    BigInt::one() << FIXED_BITS
}

/// Cached fixed-point scale `2^192`.
pub(super) fn fixed_scale() -> Cached<BigInt> {
    #[cfg(feature = "std")]
    {
        static SCALE: LazyLock<BigInt> = LazyLock::new(compute_fixed_scale);
        Cached(&SCALE)
    }

    #[cfg(not(feature = "std"))]
    {
        Cached(compute_fixed_scale())
    }
}

fn compute_small_threshold() -> Rational {
    Rational::new(BigInt::one(), BigInt::one() << 32usize)
}

/// Cached small-argument threshold `2^-32` for direct Taylor-bracket shortcuts.
pub(super) fn small_threshold() -> Cached<Rational> {
    #[cfg(feature = "std")]
    {
        static THRESHOLD: LazyLock<Rational> = LazyLock::new(compute_small_threshold);
        Cached(&THRESHOLD)
    }

    #[cfg(not(feature = "std"))]
    {
        Cached(compute_small_threshold())
    }
}

fn atan_inv_int(q: u32, scale: &BigUint) -> (BigInt, BigInt) {
    let mut power = BigUint::from(q);
    let mut lower = BigInt::zero();
    let mut upper = BigInt::zero();

    for i in 0u32.. {
        let d = &power * BigUint::from(2 * i + 1);
        let term = scale / &d;
        let lo = BigInt::from(term.clone());
        let hi = &lo + if &term * &d == *scale { 0 } else { 1 };

        if term.is_zero() {
            if i % 2 == 0 {
                upper += 1;
            } else {
                lower -= 1;
            }

            break;
        }

        if i % 2 == 0 {
            lower += lo;
            upper += hi;
        } else {
            lower -= hi;
            upper -= lo;
        }

        power *= q * q;
    }

    (lower, upper)
}

// Evaluate `sum_{i >= 0} 1 / ((2i + 1) * q^(2i + 1))` for `q >= 3` on a
// fixed-point grid. All terms are positive; once `scale / d == 0`, the
// geometric tail is `< (q^2 / (q^2 - 1)) / d <= (9 / 8) / d < 2 / scale`.
fn atanh_inv_int(q: u32, scale: &BigUint) -> (BigInt, BigInt) {
    let mut power = BigUint::from(q);
    let mut lower = BigInt::zero();
    let mut upper = BigInt::zero();
    let q2 = q * q;

    for i in 0u32.. {
        let d = &power * BigUint::from(2 * i + 1);
        let term = scale / &d;
        let lo = BigInt::from(term.clone());
        let hi = &lo + if &term * &d == *scale { 0 } else { 1 };

        if term.is_zero() {
            upper += 2;
            break;
        }

        lower += lo;
        upper += hi;
        power *= q2;
    }

    (lower, upper)
}

// Machin's identity π = 16 atan(1/5) - 4 atan(1/239). Each term is
// enclosed by integer division on a 1216-bit fixed-point grid; the first
// omitted alternating term bounds the remaining tail. Width < 2^-1200.
fn compute_pi() -> RatBounds {
    let scale = BigUint::one() << 1216usize;
    let (a, b) = atan_inv_int(5, &scale);
    let (c, d) = atan_inv_int(239, &scale);
    let denominator = BigInt::from(scale);

    (
        Rational::new(16 * a - 4 * d, denominator.clone()),
        Rational::new(16 * b - 4 * c, denominator),
    )
}

/// Certified lower and upper rational limits on pi.
pub(super) fn pi() -> Cached<RatBounds> {
    #[cfg(feature = "std")]
    {
        static PI: LazyLock<RatBounds> = LazyLock::new(compute_pi);
        Cached(&PI)
    }

    #[cfg(not(feature = "std"))]
    {
        Cached(compute_pi())
    }
}

// Euler's identity atan(1/2) = atan(1/3) + atan(1/7). Width < 2^-240.
fn compute_atan_half() -> RatBounds {
    let scale = BigUint::one() << 256usize;
    let (a, b) = atan_inv_int(3, &scale);
    let (c, d) = atan_inv_int(7, &scale);
    let denominator = BigInt::from(scale);

    (
        Rational::new(a + c, denominator.clone()),
        Rational::new(b + d, denominator),
    )
}

pub(super) fn atan_half() -> Cached<RatBounds> {
    #[cfg(feature = "std")]
    {
        static ATAN_HALF: LazyLock<RatBounds> = LazyLock::new(compute_atan_half);
        Cached(&ATAN_HALF)
    }

    #[cfg(not(feature = "std"))]
    {
        Cached(compute_atan_half())
    }
}

// ln(2) = 2 * atanh(1/3). Width < 2^-240.
fn compute_ln2() -> RatBounds {
    let scale = BigUint::one() << 256usize;
    let (lower, upper) = atanh_inv_int(3, &scale);
    let denominator = BigInt::from(scale);

    (
        Rational::new(2 * lower, denominator.clone()),
        Rational::new(2 * upper, denominator),
    )
}

pub(super) fn ln2() -> Cached<RatBounds> {
    #[cfg(feature = "std")]
    {
        static LN2: LazyLock<RatBounds> = LazyLock::new(compute_ln2);
        Cached(&LN2)
    }

    #[cfg(not(feature = "std"))]
    {
        Cached(compute_ln2())
    }
}

// ln(10) = 3 * ln(2) + ln(5/4), with ln(5/4) = 2 * atanh(1/9). Width < 2^-238.
fn compute_ln10() -> RatBounds {
    let scale = BigUint::one() << 256usize;
    let (lower, upper) = atanh_inv_int(9, &scale);
    let denominator = BigInt::from(scale);
    let l54_lo = Rational::new(2 * lower, denominator.clone());
    let l54_hi = Rational::new(2 * upper, denominator);
    let l2 = ln2();
    let (l2_lo, l2_hi) = &*l2;

    (
        l2_lo * k::integer(3) + l54_lo,
        l2_hi * k::integer(3) + l54_hi,
    )
}

pub(super) fn ln10() -> Cached<RatBounds> {
    #[cfg(feature = "std")]
    {
        static LN10: LazyLock<RatBounds> = LazyLock::new(compute_ln10);
        Cached(&LN10)
    }

    #[cfg(not(feature = "std"))]
    {
        Cached(compute_ln10())
    }
}

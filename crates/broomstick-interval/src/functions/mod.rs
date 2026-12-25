mod constants;
mod exp_log;
mod hyperbolic;
mod trig;

use num_bigint::BigInt;
use num_integer::Integer;
use num_traits::{One, Signed};

use super::kernel as k;
use k::Rational;

pub(super) use exp_log::{cbrt, exp, exp_m1, exp2, ln, ln_1p, log2, log10, powf};
pub(super) use hyperbolic::{acosh, asinh, atanh, cosh, sinh, tanh};
pub(super) use trig::{acos, asin, atan, atan2, tan, trig};

/// Certified `(lower, upper)` rational enclosure of a real value.
pub(super) type RatBounds = (Rational, Rational);

/// Certified `(lower, upper)` fixed-point enclosure scaled by [`constants::fixed_scale`].
pub(super) type Fixed = (BigInt, BigInt);

/// Select the directed endpoint (`lo` for `!up`, `hi` for `up`) of a rational enclosure.
pub(super) fn pick(bounds: &RatBounds, up: bool) -> &Rational {
    if up { &bounds.1 } else { &bounds.0 }
}

/// Round the directed endpoint (`lo` for `!up`, `hi` for `up`) of a rational enclosure.
pub(super) fn round_bound<F: k::Binary>(bounds: &RatBounds, up: bool) -> F {
    k::round(pick(bounds, up), up)
}

/// Multiply a rational enclosure by a signed rational factor.
pub(super) fn scale_bounds(factor: &Rational, bounds: &RatBounds) -> RatBounds {
    if factor.is_negative() {
        (factor * &bounds.1, factor * &bounds.0)
    } else {
        (factor * &bounds.0, factor * &bounds.1)
    }
}

/// Subtract a rational enclosure from an exact rational point.
pub(super) fn sub_bounds(value: &Rational, shift: &RatBounds) -> RatBounds {
    (value - &shift.1, value - &shift.0)
}

/// Divide `num` by a strictly positive enclosure `denom`, returning the directed bound.
pub(super) fn div_by_pos(num: &Rational, denom: &RatBounds, up: bool) -> Rational {
    if num.is_negative() == up {
        num / &denom.1
    } else {
        num / &denom.0
    }
}

/// Scale a rational value by `2^exp`.
pub(super) fn scale_pow2(value: Rational, exp: i32) -> Rational {
    if exp >= 0 {
        value * Rational::from_integer(BigInt::one() << exp as usize)
    } else {
        value / Rational::from_integer(BigInt::one() << (-exp) as usize)
    }
}

/// Directed overflow endpoint (`+inf` when `up`, `F::MAX` when `!up`).
pub(super) fn overflow_bound<F: k::Binary>(up: bool) -> F {
    if up {
        k::infinity(false)
    } else {
        F::from_bits(F::INFINITY_BITS - 1)
    }
}

/// Directed positive-underflow endpoint (`min_subnormal` when `up`, `0` when `!up`).
pub(super) fn underflow_bound<F: k::Binary>(up: bool) -> F {
    if up { F::from_bits(1) } else { k::zero() }
}

/// Binary exponent `floor(log2(|x|))` of a finite nonzero endpoint.
pub(super) fn log2_exponent<F: k::Binary>(x: F) -> i32 {
    let (sig, pow) = k::decode(x);
    pow + sig.ilog2() as i32
}

/// Convert an exact rational to a directed fixed-point enclosure at `scale`.
pub(super) fn fixed(value: &Rational, scale: &BigInt) -> Fixed {
    let n = value.numer() * scale;
    (n.div_floor(value.denom()), n.div_ceil(value.denom()))
}

/// Directed fixed-point multiplication of two scaled enclosures.
pub(super) fn fixed_mul(a: &Fixed, b: &Fixed, scale: &BigInt) -> Fixed {
    let products = [&a.0 * &b.0, &a.0 * &b.1, &a.1 * &b.0, &a.1 * &b.1];

    (
        products.iter().min().unwrap().div_floor(scale),
        products.iter().max().unwrap().div_ceil(scale),
    )
}

/// Widen a fixed-point sum by 1 grid unit (`TAYLOR_ERROR`) and convert to rational bounds.
pub(super) fn enclose_fixed(sum: Fixed, scale: &BigInt) -> RatBounds {
    (
        Rational::new(sum.0 - 1, scale.clone()),
        Rational::new(sum.1 + 1, scale.clone()),
    )
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use num_bigint::BigInt;
    use num_traits::One;

    use super::constants::{atan_half, ln2, ln10, pi, taylor_error};
    use super::*;

    #[test]
    fn pi_and_taylor_error_constants_have_independent_bounds() {
        let reference: Vec<_> = include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/enclosure_pi_reference.txt"
        ))
        .lines()
        .filter(|s| !s.starts_with('#'))
        .map(|s| k::decimal(s).unwrap())
        .collect();

        let (pl, pu) = (
            core::f64::consts::PI,
            f64::from_bits(core::f64::consts::PI.to_bits() + 1),
        );

        assert!(k::rational(pl) <= reference[0] && k::rational(pu) >= reference[1]);

        let pi_bounds = pi();
        let (lo, hi) = &*pi_bounds;

        assert!(lo <= &reference[0] && &reference[1] <= hi);
        assert!(hi - lo < Rational::new(BigInt::one(), BigInt::one() << 1200usize));

        let factorial = (1..=255).fold(BigInt::one(), |product, n| product * n);

        assert!(Rational::new(BigInt::from(13).pow(255), factorial) < taylor_error());

        let l2 = ln2();
        let (l2_lo, l2_hi) = &*l2;
        let ln2_f64 = core::f64::consts::LN_2;

        assert!(k::rational(f64::from_bits(ln2_f64.to_bits() - 1)) < *l2_lo);
        assert!(*l2_hi < k::rational(f64::from_bits(ln2_f64.to_bits() + 1)));
        assert!(l2_hi - l2_lo < Rational::new(BigInt::one(), BigInt::one() << 240usize));

        let l10 = ln10();
        let (l10_lo, l10_hi) = &*l10;
        let ln10_f64 = core::f64::consts::LN_10;

        assert!(k::rational(f64::from_bits(ln10_f64.to_bits() - 1)) < *l10_lo);
        assert!(*l10_hi < k::rational(f64::from_bits(ln10_f64.to_bits() + 1)));
        assert!(l10_hi - l10_lo < Rational::new(BigInt::one(), BigInt::one() << 238usize));

        let ah = atan_half();
        let (ah_lo, ah_hi) = &*ah;
        let ah_f64 = 0.5_f64.atan();

        assert!(k::rational(f64::from_bits(ah_f64.to_bits() - 1)) < *ah_lo);
        assert!(*ah_hi < k::rational(f64::from_bits(ah_f64.to_bits() + 1)));
        assert!(ah_hi - ah_lo < Rational::new(BigInt::one(), BigInt::one() << 240usize));
    }
}

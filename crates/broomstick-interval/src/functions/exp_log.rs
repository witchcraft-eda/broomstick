use num_bigint::{BigInt, BigUint};
use num_integer::Integer;
use num_traits::{One, Signed, ToPrimitive, Zero};

use super::constants::{fixed_scale, ln2, ln10, small_threshold};
use super::{
    RatBounds, div_by_pos, enclose_fixed, fixed, fixed_mul, log2_exponent, overflow_bound, pick,
    round_bound, scale_bounds, scale_pow2, sub_bounds, underflow_bound,
};
use crate::EnclosureError;
use crate::kernel::{self as k, Rational};

fn exp_taylor(range: &RatBounds) -> RatBounds {
    let scale_cache = fixed_scale();
    let scale = &*scale_cache;
    let r = (fixed(&range.0, scale).0, fixed(&range.1, scale).1);
    let mut term = (scale.clone(), scale.clone());
    let mut sum = term.clone();

    // For |r| <= 0.5, the tail after j = 56 is <= 2 * 0.5^57 / 57! < 2^-300 << 2^-192.
    for j in 1..=56i64 {
        let product = fixed_mul(&term, &r, scale);
        let denom = BigInt::from(j);

        term = (product.0.div_floor(&denom), product.1.div_ceil(&denom));
        sum.0 += &term.0;
        sum.1 += &term.1;
    }

    enclose_fixed(sum, scale)
}

pub(super) fn exp_rat(rx: &Rational) -> RatBounds {
    if rx.is_zero() {
        return (k::integer(1), k::integer(1));
    }

    if rx.abs() < *small_threshold() {
        let one = k::integer(1);
        let hi = if rx.is_negative() {
            &one + rx + rx * rx / k::integer(2)
        } else {
            &one + rx + rx * rx
        };

        return (one + rx, hi);
    }

    let l2 = ln2();
    let l2_mid = (&l2.0 + &l2.1) / k::integer(2);
    let q = rx / &l2_mid + Rational::new(BigInt::one(), BigInt::from(2));
    let k_int = q.numer().div_floor(q.denom());
    let k_i32 = k_int.to_i32().expect("reduced exp exponent fits i32");
    let k_rat = Rational::from_integer(k_int);
    let r = sub_bounds(rx, &scale_bounds(&k_rat, &l2));
    let (lo, hi) = exp_taylor(&r);

    (scale_pow2(lo, k_i32), scale_pow2(hi, k_i32))
}

fn exp_rat_to_float<F: k::Binary>(rx: &Rational, up: bool) -> F {
    if rx.is_zero() {
        return k::one();
    }

    if *rx >= k::integer(1024) {
        return overflow_bound(up);
    }

    if *rx <= k::integer(-1024) {
        return underflow_bound(up);
    }

    round_bound(&exp_rat(rx), up)
}

fn exp_point<F: k::Binary>(x: F, up: bool) -> F {
    if k::is_zero(x) {
        return k::one();
    }

    if !k::is_finite(x) {
        return if k::negative(x) {
            k::zero()
        } else {
            k::infinity(false)
        };
    }

    if log2_exponent(x) >= 10 {
        return if k::negative(x) {
            underflow_bound(up)
        } else {
            overflow_bound(up)
        };
    }

    round_bound(&exp_rat(&k::rational(x)), up)
}

pub(crate) fn exp<F: k::Binary>(bounds: Option<(F, F)>) -> Option<(F, F)> {
    bounds.map(|(a, b)| (exp_point(a, false), exp_point(b, true)))
}

fn exp_m1_taylor(range: &RatBounds) -> RatBounds {
    let scale_cache = fixed_scale();
    let scale = &*scale_cache;
    let r = (fixed(&range.0, scale).0, fixed(&range.1, scale).1);
    let mut term = r.clone();
    let mut sum = term.clone();

    // For |r| <= 0.5, the tail after j = 56 is <= 2 * 0.5^57 / 57! < 2^-300 << 2^-192.
    for j in 2..=56i64 {
        let product = fixed_mul(&term, &r, scale);
        let denom = BigInt::from(j);

        term = (product.0.div_floor(&denom), product.1.div_ceil(&denom));
        sum.0 += &term.0;
        sum.1 += &term.1;
    }

    enclose_fixed(sum, scale)
}

fn exp_m1_point<F: k::Binary>(x: F, up: bool) -> F {
    if k::is_zero(x) {
        return k::zero();
    }

    if !k::is_finite(x) {
        return if k::negative(x) {
            k::negate(k::one())
        } else {
            k::infinity(false)
        };
    }

    let e_log2 = log2_exponent(x);

    if !k::negative(x) && e_log2 >= 10 {
        return overflow_bound(up);
    }

    if k::negative(x) && e_log2 >= 6 {
        // For x <= -64, 0 < exp(x) < 2^-92 << ulp(-1) / 2.
        return if up {
            F::from_bits((F::encoding_bits(F::ONE_BITS) - 1) | F::SIGN_BITS)
        } else {
            k::negate(k::one())
        };
    }

    let rx = k::rational(x);

    if e_log2 < -32 {
        let x2 = &rx * &rx;
        let val = if !k::negative(x) {
            if up {
                &rx + &x2
            } else {
                &rx + &x2 / k::integer(2)
            }
        } else if up {
            &rx + &x2 / k::integer(2)
        } else {
            &rx + &x2 / k::integer(2) + &x2 * &rx / k::integer(6)
        };

        return k::round(&val, up);
    }

    if e_log2 <= -1 {
        let bounds = exp_m1_taylor(&(rx.clone(), rx));

        return round_bound(&bounds, up);
    }

    let bounds = exp_rat(&rx);
    let val = pick(&bounds, up) - k::integer(1);

    k::round(&val, up)
}

pub(crate) fn exp_m1<F: k::Binary>(bounds: Option<(F, F)>) -> Option<(F, F)> {
    bounds.map(|(a, b)| (exp_m1_point(a, false), exp_m1_point(b, true)))
}

fn exp2_point<F: k::Binary>(x: F, up: bool) -> F {
    if k::is_zero(x) {
        return k::one();
    }

    if !k::is_finite(x) {
        return if k::negative(x) {
            k::zero()
        } else {
            k::infinity(false)
        };
    }

    let e_log2 = log2_exponent(x);

    if e_log2 >= 11 {
        return if k::negative(x) {
            underflow_bound(up)
        } else {
            overflow_bound(up)
        };
    }

    let rx = k::rational(x);

    if e_log2 < -32 {
        let (r_lo, r_hi) = scale_bounds(&rx, &ln2());
        let one = k::integer(1);
        let lo = &one + &r_lo;
        let hi = if r_hi.is_negative() {
            &one + &r_hi + &r_hi * &r_hi / k::integer(2)
        } else {
            &one + &r_hi + &r_hi * &r_hi
        };

        return round_bound(&(lo, hi), up);
    }

    let half = Rational::new(BigInt::one(), BigInt::from(2));
    let shifted = &rx + &half;
    let k_int = shifted.numer().div_floor(shifted.denom());
    let k_i32 = k_int.to_i32().expect("reduced exp2 exponent fits i32");

    if k_i32 > F::BIAS + 2 {
        return overflow_bound(up);
    }

    if k_i32 < -1080 {
        return underflow_bound(up);
    }

    let frac = &rx - Rational::from_integer(k_int);
    let bounds = if frac.is_zero() {
        (k::integer(1), k::integer(1))
    } else {
        exp_taylor(&scale_bounds(&frac, &ln2()))
    };

    let val = scale_pow2(pick(&bounds, up).clone(), k_i32);

    k::round(&val, up)
}

pub(crate) fn exp2<F: k::Binary>(bounds: Option<(F, F)>) -> Option<(F, F)> {
    bounds.map(|(a, b)| (exp2_point(a, false), exp2_point(b, true)))
}

pub(super) fn ln_rat_rational(v: &Rational) -> RatBounds {
    let one = k::integer(1);

    if *v == one {
        return (k::integer(0), k::integer(0));
    }

    let mut e = k::log2_floor(v.numer().magnitude(), v.denom().magnitude());
    let mut m = scale_pow2(v.clone(), -e);

    if &m * &m > k::integer(2) {
        m /= k::integer(2);
        e += 1;
    }

    let t = (&m - &one) / (&m + &one);

    let (ln_m_lo, ln_m_hi) = if e == 0 && t.abs() < *small_threshold() {
        let two_t = &t * k::integer(2);
        let t3 = &t * &t * &t;

        if t.is_negative() {
            (&two_t + &t3, two_t)
        } else {
            (two_t.clone(), two_t + t3)
        }
    } else {
        let scale_cache = fixed_scale();
        let scale = &*scale_cache;
        let tf = fixed(&t, scale);
        let t2 = fixed_mul(&tf, &tf, scale);
        let mut term = tf;
        let mut sum = term.clone();

        // |t| < 0.172, so tail after j = 40 is < 2^-210 << 2^-192.
        for j in 1..=40i64 {
            term = fixed_mul(&term, &t2, scale);
            let denom = BigInt::from(2 * j + 1);

            sum.0 += term.0.div_floor(&denom);
            sum.1 += term.1.div_ceil(&denom);
        }

        let (lo, hi) = enclose_fixed(sum, scale);
        let two = k::integer(2);

        (lo * &two, hi * two)
    };

    if e == 0 {
        return (ln_m_lo, ln_m_hi);
    }

    let (e_lo, e_hi) = scale_bounds(&k::integer(i64::from(e)), &ln2());

    (ln_m_lo + e_lo, ln_m_hi + e_hi)
}

pub(super) fn ln_rat<F: k::Binary>(x: F) -> RatBounds {
    if k::cmp(x, k::one()).is_eq() {
        return (k::integer(0), k::integer(0));
    }

    let (sig, pow) = k::decode(x);
    let top = sig.ilog2() as usize;
    let e = pow + top as i32;
    let m = Rational::new(BigInt::from(sig), BigInt::one() << top);
    let (mut ln_m_lo, mut ln_m_hi) = ln_rat_rational(&m);

    if e != 0 {
        let (e_lo, e_hi) = scale_bounds(&k::integer(i64::from(e)), &ln2());

        ln_m_lo += e_lo;
        ln_m_hi += e_hi;
    }

    (ln_m_lo, ln_m_hi)
}

fn ln_point<F: k::Binary>(x: F, up: bool) -> F {
    if !k::is_finite(x) {
        return k::infinity(false);
    }

    if k::cmp(x, k::one()).is_eq() {
        return k::zero();
    }

    round_bound(&ln_rat(x), up)
}

pub(crate) fn ln<F: k::Binary>(bounds: Option<(F, F)>) -> Result<Option<(F, F)>, EnclosureError> {
    let Some((a, b)) = bounds else {
        return Ok(None);
    };

    if k::cmp(a, k::zero()).is_le() {
        return Err(EnclosureError::OutsideDomain);
    }

    Ok(Some((ln_point(a, false), ln_point(b, true))))
}

fn ln_1p_point<F: k::Binary>(x: F, up: bool) -> F {
    if k::is_zero(x) {
        return k::zero();
    }

    if !k::is_finite(x) {
        return k::infinity(false);
    }

    let e_log2 = log2_exponent(x);
    let rx = k::rational(x);

    if e_log2 < -32 {
        let x2 = &rx * &rx;
        let val = if !k::negative(x) {
            if up {
                &rx - &x2 / k::integer(2) + &x2 * &rx / k::integer(3)
            } else {
                &rx - &x2 / k::integer(2)
            }
        } else if up {
            &rx - &x2 / k::integer(2)
        } else {
            &rx - &x2
        };

        return k::round(&val, up);
    }

    let one_plus_x = k::integer(1) + rx;

    round_bound(&ln_rat_rational(&one_plus_x), up)
}

pub(crate) fn ln_1p<F: k::Binary>(
    bounds: Option<(F, F)>,
) -> Result<Option<(F, F)>, EnclosureError> {
    let Some((a, b)) = bounds else {
        return Ok(None);
    };

    let neg_one = k::negate(k::one());

    if k::cmp(a, neg_one).is_le() {
        return Err(EnclosureError::OutsideDomain);
    }

    Ok(Some((ln_1p_point(a, false), ln_1p_point(b, true))))
}

fn cbrt_point<F: k::Binary>(x: F, up: bool) -> F {
    const SHIFT: usize = 80;

    if k::is_zero(x) {
        return k::zero();
    }

    if k::negative(x) {
        return k::negate(cbrt_point(k::abs_bits(x), !up));
    }

    if !k::is_finite(x) {
        return k::infinity(false);
    }

    let (sig, pow) = k::decode(x);
    let q = pow.div_euclid(3);
    let rem = pow.rem_euclid(3) as usize;
    let scaled = BigUint::from(sig) << (rem + 3 * SHIFT);
    let c_lo = scaled.cbrt();
    let exact = &c_lo * &c_lo * &c_lo == scaled;
    let root = if up && !exact { &c_lo + 1u32 } else { c_lo };
    let val = scale_pow2(Rational::new(BigInt::from(root), BigInt::one() << SHIFT), q);

    k::round(&val, up)
}

pub(crate) fn cbrt<F: k::Binary>(bounds: Option<(F, F)>) -> Option<(F, F)> {
    bounds.map(|(a, b)| (cbrt_point(a, false), cbrt_point(b, true)))
}

fn log_base_point<F: k::Binary>(x: F, base_ln: &RatBounds, up: bool) -> F {
    if !k::is_finite(x) {
        return k::infinity(false);
    }

    if k::cmp(x, k::one()).is_eq() {
        return k::zero();
    }

    let ln_bounds = ln_rat(x);
    let val = div_by_pos(pick(&ln_bounds, up), base_ln, up);

    k::round(&val, up)
}

pub(crate) fn log2<F: k::Binary>(bounds: Option<(F, F)>) -> Result<Option<(F, F)>, EnclosureError> {
    let Some((a, b)) = bounds else {
        return Ok(None);
    };

    if k::cmp(a, k::zero()).is_le() {
        return Err(EnclosureError::OutsideDomain);
    }

    let eval = |x: F, up: bool| {
        if k::is_finite(x) {
            let (sig, pow) = k::decode(x);

            if sig.is_power_of_two() {
                let exact = pow + sig.ilog2() as i32;
                return k::round(&k::integer(i64::from(exact)), up);
            }
        }

        log_base_point(x, &ln2(), up)
    };

    Ok(Some((eval(a, false), eval(b, true))))
}

// Positive binary floats equal an exact integer power `10^k = 5^k * 2^k` only
// for `0 <= k <= 22`, since `5^23 > 2^53` exceeds binary64 significand width.
fn exact_pow10_exponent<F: k::Binary>(x: F) -> Option<i32> {
    if !k::is_finite(x) {
        return None;
    }

    let (sig, pow) = k::decode(x);
    let tz = sig.trailing_zeros();
    let odd = sig >> tz;
    let exp2 = pow + tz as i32;

    if !(0..=22).contains(&exp2) {
        return None;
    }

    (odd == 5_u128.pow(exp2 as u32)).then_some(exp2)
}

pub(crate) fn log10<F: k::Binary>(
    bounds: Option<(F, F)>,
) -> Result<Option<(F, F)>, EnclosureError> {
    let Some((a, b)) = bounds else {
        return Ok(None);
    };

    if k::cmp(a, k::zero()).is_le() {
        return Err(EnclosureError::OutsideDomain);
    }

    let base = ln10();
    let eval = |x: F, up: bool| {
        if let Some(exact) = exact_pow10_exponent(x) {
            return k::round(&k::integer(i64::from(exact)), up);
        }

        log_base_point(x, &base, up)
    };

    Ok(Some((eval(a, false), eval(b, true))))
}

pub(crate) fn powf<F: k::Binary>(
    base: Option<(F, F)>,
    exponent: Option<(F, F)>,
) -> Result<Option<(F, F)>, EnclosureError> {
    let (Some((a, b)), Some((c, d))) = (base, exponent) else {
        return Ok(None);
    };

    if k::cmp(a, k::zero()).is_le() {
        return Err(EnclosureError::OutsideDomain);
    }

    if k::is_finite(a) && k::is_finite(b) && k::is_finite(c) && k::is_finite(d) {
        let ln_lo = ln_rat(a).0;
        let ln_hi = ln_rat(b).1;
        let rc = k::rational(c);
        let rd = k::rational(d);
        let products = [&ln_lo * &rc, &ln_lo * &rd, &ln_hi * &rc, &ln_hi * &rd];
        let p_lo = products.iter().min().unwrap();
        let p_hi = products.iter().max().unwrap();

        return Ok(Some((
            exp_rat_to_float(p_lo, false),
            exp_rat_to_float(p_hi, true),
        )));
    }

    // Unbounded inputs fall back to certified interval composition exp(ln(base) * exponent).
    let (la, lb) = (ln_point(a, false), ln_point(b, true));
    let (pa, pb) = crate::corners((la, lb), (c, d), k::multiply);

    Ok(Some((exp_point(pa, false), exp_point(pb, true))))
}

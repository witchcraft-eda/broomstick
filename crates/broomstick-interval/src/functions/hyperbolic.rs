use super::constants::ln2;
use super::exp_log::{exp_rat, ln_rat, ln_rat_rational};
use super::trig::sqrt_rat;
use super::{log2_exponent, overflow_bound, pick, round_bound};
use crate::EnclosureError;
use crate::kernel as k;

fn sinh_point<F: k::Binary>(x: F, up: bool) -> F {
    if k::is_zero(x) {
        return k::zero();
    }

    if k::negative(x) {
        return k::negate(sinh_point(k::abs_bits(x), !up));
    }

    if !k::is_finite(x) {
        return k::infinity(false);
    }

    let e_log2 = log2_exponent(x);

    if e_log2 >= 10 {
        return overflow_bound(up);
    }

    let rx = k::rational(x);

    if e_log2 < -32 {
        let val = if up {
            &rx + &rx * &rx * &rx / k::integer(4)
        } else {
            rx
        };

        return k::round(&val, up);
    }

    let e = exp_rat(&rx);
    let t = pick(&e, up);
    let val = (t - t.recip()) / k::integer(2);

    k::round(&val, up)
}

pub(crate) fn sinh<F: k::Binary>(bounds: Option<(F, F)>) -> Option<(F, F)> {
    bounds.map(|(a, b)| (sinh_point(a, false), sinh_point(b, true)))
}

fn cosh_point<F: k::Binary>(x: F, up: bool) -> F {
    let ax = k::abs_bits(x);

    if k::is_zero(ax) {
        return k::one();
    }

    if !k::is_finite(ax) {
        return k::infinity(false);
    }

    let e_log2 = log2_exponent(ax);

    if e_log2 >= 10 {
        return overflow_bound(up);
    }

    let rx = k::rational(ax);

    if e_log2 < -32 {
        let one = k::integer(1);
        let x2 = &rx * &rx;
        let val = if up {
            one + x2
        } else {
            one + x2 / k::integer(2)
        };

        return k::round(&val, up);
    }

    let (e_lo, e_hi) = exp_rat(&rx);
    let t = if up { e_hi } else { e_lo.max(k::integer(1)) };
    let val = (&t + t.recip()) / k::integer(2);

    k::round(&val, up)
}

pub(crate) fn cosh<F: k::Binary>(bounds: Option<(F, F)>) -> Option<(F, F)> {
    bounds.map(|(a, b)| {
        let zero = k::zero();
        let hi_arg = k::max(k::abs_bits(a), k::abs_bits(b));

        if k::cmp(a, zero).is_le() && k::cmp(b, zero).is_ge() {
            (k::one(), cosh_point(hi_arg, true))
        } else {
            let lo_arg = k::min(k::abs_bits(a), k::abs_bits(b));
            (cosh_point(lo_arg, false), cosh_point(hi_arg, true))
        }
    })
}

fn tanh_point<F: k::Binary>(x: F, up: bool) -> F {
    if k::is_zero(x) {
        return k::zero();
    }

    if k::negative(x) {
        return k::negate(tanh_point(k::abs_bits(x), !up));
    }

    if !k::is_finite(x) {
        return k::one();
    }

    let e_log2 = log2_exponent(x);

    if e_log2 >= 6 {
        return if up {
            k::one()
        } else {
            F::from_bits(F::encoding_bits(F::ONE_BITS) - 1)
        };
    }

    let rx = k::rational(x);

    if e_log2 < -32 {
        let val = if up {
            rx
        } else {
            &rx - &rx * &rx * &rx / k::integer(3)
        };

        return k::round(&val, up);
    }

    let two_x = &rx * k::integer(2);
    let e2 = exp_rat(&two_x);
    let t = pick(&e2, up);
    let one = k::integer(1);
    let val = (t - &one) / (t + &one);

    k::round(&val, up)
}

pub(crate) fn tanh<F: k::Binary>(bounds: Option<(F, F)>) -> Option<(F, F)> {
    bounds.map(|(a, b)| (tanh_point(a, false), tanh_point(b, true)))
}

fn asinh_point<F: k::Binary>(x: F, up: bool) -> F {
    if k::is_zero(x) {
        return k::zero();
    }

    if k::negative(x) {
        return k::negate(asinh_point(k::abs_bits(x), !up));
    }

    if !k::is_finite(x) {
        return k::infinity(false);
    }

    let e = log2_exponent(x);
    let rx = k::rational(x);

    if e < -32 {
        let val = if up {
            rx
        } else {
            &rx - &rx * &rx * &rx / k::integer(6)
        };

        return k::round(&val, up);
    }

    if e >= 60 {
        let (ln_x_lo, ln_x_hi) = ln_rat(x);
        let l2 = ln2();
        let (l2_lo, l2_hi) = &*l2;
        let val = if up {
            let inv_4x2 = (&rx * &rx * k::integer(4)).recip();
            ln_x_hi + l2_hi + inv_4x2
        } else {
            ln_x_lo + l2_lo
        };

        return k::round(&val, up);
    }

    let w = k::integer(1) + &rx * &rx;
    let s = sqrt_rat(&w);
    let arg = rx + pick(&s, up);

    round_bound(&ln_rat_rational(&arg), up)
}

pub(crate) fn asinh<F: k::Binary>(bounds: Option<(F, F)>) -> Option<(F, F)> {
    bounds.map(|(a, b)| (asinh_point(a, false), asinh_point(b, true)))
}

fn acosh_point<F: k::Binary>(x: F, up: bool) -> F {
    if k::cmp(x, k::one()).is_eq() {
        return k::zero();
    }

    if !k::is_finite(x) {
        return k::infinity(false);
    }

    let e = log2_exponent(x);
    let rx = k::rational(x);

    if e >= 60 {
        let (ln_x_lo, ln_x_hi) = ln_rat(x);
        let l2 = ln2();
        let (l2_lo, l2_hi) = &*l2;
        let val = if up {
            ln_x_hi + l2_hi
        } else {
            let inv_x2 = (&rx * &rx).recip();
            ln_x_lo + l2_lo - inv_x2
        };

        return k::round(&val, up);
    }

    let w = &rx * &rx - k::integer(1);
    let s = sqrt_rat(&w);
    let arg = rx + pick(&s, up);

    round_bound(&ln_rat_rational(&arg), up)
}

pub(crate) fn acosh<F: k::Binary>(
    bounds: Option<(F, F)>,
) -> Result<Option<(F, F)>, EnclosureError> {
    let Some((a, b)) = bounds else {
        return Ok(None);
    };

    if k::cmp(a, k::one()).is_lt() {
        return Err(EnclosureError::OutsideDomain);
    }

    Ok(Some((acosh_point(a, false), acosh_point(b, true))))
}

fn atanh_point<F: k::Binary>(x: F, up: bool) -> F {
    if k::is_zero(x) {
        return k::zero();
    }

    if k::negative(x) {
        return k::negate(atanh_point(k::abs_bits(x), !up));
    }

    let e = log2_exponent(x);
    let rx = k::rational(x);

    if e < -32 {
        let x3 = &rx * &rx * &rx;
        let val = if up {
            &rx + &x3 / k::integer(2)
        } else {
            &rx + &x3 / k::integer(3)
        };

        return k::round(&val, up);
    }

    let one = k::integer(1);
    let ratio = (&one + &rx) / (one - rx);
    let ln_bounds = ln_rat_rational(&ratio);
    let val = pick(&ln_bounds, up) / k::integer(2);

    k::round(&val, up)
}

pub(crate) fn atanh<F: k::Binary>(
    bounds: Option<(F, F)>,
) -> Result<Option<(F, F)>, EnclosureError> {
    let Some((a, b)) = bounds else {
        return Ok(None);
    };

    let neg_one = k::negate(k::one());

    if k::cmp(a, neg_one).is_le() || k::cmp(b, k::one()).is_ge() {
        return Err(EnclosureError::OutsideDomain);
    }

    Ok(Some((atanh_point(a, false), atanh_point(b, true))))
}

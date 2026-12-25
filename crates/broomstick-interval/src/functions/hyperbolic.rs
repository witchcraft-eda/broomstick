use super::exp_log::exp_rat;
use super::{log2_exponent, overflow_bound, pick};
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

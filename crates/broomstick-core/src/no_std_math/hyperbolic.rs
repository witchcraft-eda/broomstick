//! Hyperbolic and inverse hyperbolic fallbacks for `f64`.

use core::f64::consts::LN_2;

use super::exp_log::{f64_exp, f64_exp_m1, f64_exp_shift, f64_ln, f64_ln_1p, f64_sqrt};

pub(crate) fn f64_sinh(x: f64) -> f64 {
    if x == 0.0 || x.is_nan() {
        return x;
    }

    let ax = x.abs();

    if ax > 20.0 {
        x.signum() * f64_exp_shift(ax, -1)
    } else {
        let t = f64_exp_m1(ax);
        x.signum() * t.midpoint(t / (t + 1.0))
    }
}

pub(crate) fn f64_cosh(x: f64) -> f64 {
    let ax = x.abs();

    if ax > 20.0 {
        f64_exp_shift(ax, -1)
    } else {
        let e = f64_exp(ax);
        e.midpoint(1.0 / e)
    }
}

pub(crate) fn f64_tanh(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }

    let ax = x.abs();

    if ax > 20.0 {
        return 1.0_f64.copysign(x);
    }

    let e2 = f64_exp_m1(2.0 * ax);

    (e2 / (e2 + 2.0)).copysign(x)
}

pub(crate) fn f64_asinh(x: f64) -> f64 {
    if !x.is_finite() || x == 0.0 {
        return x;
    }

    let ax = x.abs();
    let r = if ax > 1e8 {
        f64_ln(ax) + LN_2
    } else if ax < 2.0 {
        f64_ln_1p(ax + ax * ax / (1.0 + f64_sqrt(1.0 + ax * ax)))
    } else {
        f64_ln(ax + f64_sqrt(ax * ax + 1.0))
    };

    r.copysign(x)
}

pub(crate) fn f64_acosh(x: f64) -> f64 {
    if x.is_nan() || x < 1.0 {
        return f64::NAN;
    }

    if x > 1e8 {
        f64_ln(x) + LN_2
    } else if x < 2.0 {
        let t = x - 1.0;
        f64_ln_1p(t + f64_sqrt(t * (x + 1.0)))
    } else {
        f64_ln(x + f64_sqrt((x - 1.0) * (x + 1.0)))
    }
}

pub(crate) fn f64_atanh(x: f64) -> f64 {
    if x.is_nan() || !(-1.0..=1.0).contains(&x) {
        return f64::NAN;
    }

    if x == 1.0 {
        return f64::INFINITY;
    }

    if x == -1.0 {
        return f64::NEG_INFINITY;
    }

    let ax = x.abs();
    let r = 0.5 * f64_ln_1p((2.0 * ax) / (1.0 - ax));

    r.copysign(x)
}

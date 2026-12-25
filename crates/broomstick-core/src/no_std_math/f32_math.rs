//! Single-precision (`f32`) pure-Rust math fallbacks.
//!
//! All finite `f32` values and signed zeros widen losslessly to `f64`, so
//! evaluating elementary functions in `f64` and rounding once to `f32` yields
//! tight accuracy across the full IEEE-754 binary32 range, including subnormals
//! and extreme arguments.

use super::exp_log::{
    f64_cbrt, f64_exp, f64_exp_m1, f64_exp2, f64_hypot, f64_ln, f64_ln_1p, f64_log, f64_log2,
    f64_log10, f64_powf, f64_powi, f64_sqrt,
};
use super::hyperbolic::{f64_acosh, f64_asinh, f64_atanh, f64_cosh, f64_sinh, f64_tanh};
use super::trig::{
    f64_acos, f64_asin, f64_atan, f64_atan2, f64_cos, f64_sin, f64_sin_cos, f64_tan,
};
use super::{f64_ceil, f64_floor, f64_round, f64_round_ties_even, f64_trunc};

#[inline]
pub(crate) fn f32_trunc(x: f32) -> f32 {
    f64_trunc(f64::from(x)) as f32
}

#[inline]
pub(crate) fn f32_floor(x: f32) -> f32 {
    f64_floor(f64::from(x)) as f32
}

#[inline]
pub(crate) fn f32_ceil(x: f32) -> f32 {
    f64_ceil(f64::from(x)) as f32
}

#[inline]
pub(crate) fn f32_round(x: f32) -> f32 {
    f64_round(f64::from(x)) as f32
}

#[inline]
pub(crate) fn f32_round_ties_even(x: f32) -> f32 {
    f64_round_ties_even(f64::from(x)) as f32
}

#[inline]
pub(crate) fn f32_rem_euclid(x: f32, rhs: f32) -> f32 {
    let r = x % rhs;
    if r < 0.0 { r + rhs.abs() } else { r }
}

#[inline]
pub(crate) fn f32_div_euclid(x: f32, rhs: f32) -> f32 {
    let q = f32_trunc(x / rhs);

    if x % rhs < 0.0 {
        if rhs > 0.0 { q - 1.0 } else { q + 1.0 }
    } else {
        q
    }
}

#[inline]
pub(crate) fn f32_sqrt(x: f32) -> f32 {
    f64_sqrt(f64::from(x)) as f32
}

#[inline]
pub(crate) fn f32_cbrt(x: f32) -> f32 {
    f64_cbrt(f64::from(x)) as f32
}

#[inline]
pub(crate) fn f32_hypot(x: f32, y: f32) -> f32 {
    f64_hypot(f64::from(x), f64::from(y)) as f32
}

#[inline]
pub(crate) fn f32_exp(x: f32) -> f32 {
    f64_exp(f64::from(x)) as f32
}

#[inline]
pub(crate) fn f32_exp2(x: f32) -> f32 {
    f64_exp2(f64::from(x)) as f32
}

#[inline]
pub(crate) fn f32_exp_m1(x: f32) -> f32 {
    f64_exp_m1(f64::from(x)) as f32
}

#[inline]
pub(crate) fn f32_ln(x: f32) -> f32 {
    f64_ln(f64::from(x)) as f32
}

#[inline]
pub(crate) fn f32_ln_1p(x: f32) -> f32 {
    f64_ln_1p(f64::from(x)) as f32
}

#[inline]
pub(crate) fn f32_log2(x: f32) -> f32 {
    f64_log2(f64::from(x)) as f32
}

#[inline]
pub(crate) fn f32_log10(x: f32) -> f32 {
    f64_log10(f64::from(x)) as f32
}

#[inline]
pub(crate) fn f32_log(x: f32, base: f32) -> f32 {
    f64_log(f64::from(x), f64::from(base)) as f32
}

#[inline]
pub(crate) fn f32_powf(x: f32, y: f32) -> f32 {
    f64_powf(f64::from(x), f64::from(y)) as f32
}

#[inline]
pub(crate) fn f32_powi(base: f32, exp: i32) -> f32 {
    f64_powi(f64::from(base), exp) as f32
}

#[inline]
pub(crate) fn f32_sin_cos(x: f32) -> (f32, f32) {
    let (s, c) = f64_sin_cos(f64::from(x));
    (s as f32, c as f32)
}

#[inline]
pub(crate) fn f32_sin(x: f32) -> f32 {
    f64_sin(f64::from(x)) as f32
}

#[inline]
pub(crate) fn f32_cos(x: f32) -> f32 {
    f64_cos(f64::from(x)) as f32
}

#[inline]
pub(crate) fn f32_tan(x: f32) -> f32 {
    f64_tan(f64::from(x)) as f32
}

#[inline]
pub(crate) fn f32_asin(x: f32) -> f32 {
    f64_asin(f64::from(x)) as f32
}

#[inline]
pub(crate) fn f32_acos(x: f32) -> f32 {
    f64_acos(f64::from(x)) as f32
}

#[inline]
pub(crate) fn f32_atan(x: f32) -> f32 {
    f64_atan(f64::from(x)) as f32
}

#[inline]
pub(crate) fn f32_atan2(y: f32, x: f32) -> f32 {
    f64_atan2(f64::from(y), f64::from(x)) as f32
}

#[inline]
pub(crate) fn f32_sinh(x: f32) -> f32 {
    f64_sinh(f64::from(x)) as f32
}

#[inline]
pub(crate) fn f32_cosh(x: f32) -> f32 {
    f64_cosh(f64::from(x)) as f32
}

#[inline]
pub(crate) fn f32_tanh(x: f32) -> f32 {
    f64_tanh(f64::from(x)) as f32
}

#[inline]
pub(crate) fn f32_asinh(x: f32) -> f32 {
    f64_asinh(f64::from(x)) as f32
}

#[inline]
pub(crate) fn f32_acosh(x: f32) -> f32 {
    f64_acosh(f64::from(x)) as f32
}

#[inline]
pub(crate) fn f32_atanh(x: f32) -> f32 {
    f64_atanh(f64::from(x)) as f32
}

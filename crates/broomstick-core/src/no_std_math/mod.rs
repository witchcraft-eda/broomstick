//! Pure-Rust IEEE-754 floating-point math used when `feature = "std"` is disabled.
//!
//! When `std` is enabled (the default), all methods forward directly to the
//! platform's standard library implementations. The module is also compiled under
//! `#[cfg(test)]` so every fallback is verified against `std` during standard
//! workspace test runs.

mod exp_log;
mod f32_math;
mod fma;
mod hyperbolic;
mod trig;

#[cfg(test)]
mod tests;

#[cfg_attr(feature = "std", allow(unused_imports))]
pub(crate) use exp_log::{
    f64_cbrt, f64_exp, f64_exp_m1, f64_exp2, f64_hypot, f64_ln, f64_ln_1p, f64_log, f64_log2,
    f64_log10, f64_powf, f64_powi, f64_sqrt,
};
#[cfg_attr(feature = "std", allow(unused_imports))]
pub(crate) use f32_math::{
    f32_acos, f32_acosh, f32_asin, f32_asinh, f32_atan, f32_atan2, f32_atanh, f32_cbrt, f32_ceil,
    f32_cos, f32_cosh, f32_div_euclid, f32_exp, f32_exp_m1, f32_exp2, f32_floor, f32_hypot, f32_ln,
    f32_ln_1p, f32_log, f32_log2, f32_log10, f32_powf, f32_powi, f32_rem_euclid, f32_round,
    f32_round_ties_even, f32_sin, f32_sin_cos, f32_sinh, f32_sqrt, f32_tan, f32_tanh, f32_trunc,
};
#[cfg(not(feature = "std"))]
pub(crate) use fma::dekker_two_prod_err;
#[cfg_attr(feature = "std", allow(unused_imports))]
pub(crate) use fma::{f32_mul_add, f64_mul_add};
#[cfg_attr(feature = "std", allow(unused_imports))]
pub(crate) use hyperbolic::{f64_acosh, f64_asinh, f64_atanh, f64_cosh, f64_sinh, f64_tanh};
#[cfg_attr(feature = "std", allow(unused_imports))]
pub(crate) use trig::{
    f64_acos, f64_asin, f64_atan, f64_atan2, f64_cos, f64_sin, f64_sin_cos, f64_tan,
};

#[inline]
pub(crate) fn f64_trunc(x: f64) -> f64 {
    let bits = x.to_bits();
    let exp = ((bits >> 52) & 0x7ff) as i32 - 1023;

    if exp < 0 {
        return f64::from_bits(bits & (1_u64 << 63));
    }

    if exp >= 52 {
        return x;
    }

    let mask = !((1_u64 << (52 - exp)) - 1);

    f64::from_bits(bits & mask)
}

#[inline]
pub(crate) fn f64_floor(x: f64) -> f64 {
    let t = f64_trunc(x);
    if x < t { t - 1.0 } else { t }
}

#[inline]
pub(crate) fn f64_ceil(x: f64) -> f64 {
    let t = f64_trunc(x);
    if x > t { t + 1.0 } else { t }
}

#[inline]
pub(crate) fn f64_round(x: f64) -> f64 {
    if !x.is_finite() || x.abs() >= 4_503_599_627_370_496.0 {
        return x;
    }

    let t = f64_trunc(x);
    let rem = x - t;

    if rem >= 0.5 {
        t + 1.0
    } else if rem <= -0.5 {
        t - 1.0
    } else {
        t
    }
}

#[inline]
pub(crate) fn f64_round_ties_even(x: f64) -> f64 {
    if !x.is_finite() || x.abs() >= 4_503_599_627_370_496.0 {
        return x;
    }

    let t = f64_trunc(x);
    let rem = x - t;
    let abs_rem = rem.abs();

    if abs_rem > 0.5 {
        if rem > 0.0 { t + 1.0 } else { t - 1.0 }
    } else if abs_rem == 0.5 {
        if (t * 0.5) == f64_trunc(t * 0.5) {
            t
        } else if rem > 0.0 {
            t + 1.0
        } else {
            t - 1.0
        }
    } else {
        t
    }
}

#[inline]
pub(crate) fn f64_rem_euclid(x: f64, rhs: f64) -> f64 {
    let r = x % rhs;
    if r < 0.0 { r + rhs.abs() } else { r }
}

#[inline]
pub(crate) fn f64_div_euclid(x: f64, rhs: f64) -> f64 {
    let q = f64_trunc(x / rhs);

    if x % rhs < 0.0 {
        if rhs > 0.0 { q - 1.0 } else { q + 1.0 }
    } else {
        q
    }
}

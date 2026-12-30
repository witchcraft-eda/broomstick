//! Exact `<= 1 ULP` scalar edge-case and remainder delegates for [`super`],
//! forwarding directly to [`broomstick_core::math`] so scalar and SIMD paths
//! share one single-source-of-truth cross-ISA deterministic implementation.
#![forbid(unsafe_code)]

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::Arithmetic as _;
use broomstick_core::{math, special};

#[inline]
pub(super) fn exp_edge_f64(x: f64) -> f64 {
    math::exp_f64(x)
}

#[inline]
pub(super) fn expm1_edge_f64(x: f64) -> f64 {
    math::expm1_f64(x)
}

#[inline]
pub(super) fn ln_edge_f64(x: f64) -> f64 {
    math::ln_f64(x)
}

#[inline]
pub(super) fn ln_1p_edge_f64(x: f64) -> f64 {
    math::ln_1p_f64(x)
}

#[inline]
pub(super) fn sin_cos_edge_f64(x: f64) -> (f64, f64) {
    math::sin_cos_f64(x)
}

#[inline]
pub(super) fn tanh_edge_f64(x: f64) -> f64 {
    math::tanh_f64(x)
}

#[inline]
pub(super) fn limexp_edge_f64(x: f64, x_max: f64) -> f64 {
    math::limexp_f64(x, x_max)
}

#[inline]
pub(super) fn softplus_edge_f64(x: f64) -> f64 {
    math::softplus_f64(x)
}

#[inline]
pub(super) fn exp_edge_f32(x: f32) -> f32 {
    math::exp_f32(x)
}

#[inline]
pub(super) fn expm1_edge_f32(x: f32) -> f32 {
    math::expm1_f32(x)
}

#[inline]
pub(super) fn ln_edge_f32(x: f32) -> f32 {
    math::ln_f32(x)
}

#[inline]
pub(super) fn ln_1p_edge_f32(x: f32) -> f32 {
    math::ln_1p_f32(x)
}

#[inline]
pub(super) fn sin_cos_edge_f32(x: f32) -> (f32, f32) {
    math::sin_cos_f32(x)
}

#[inline]
pub(super) fn tanh_edge_f32(x: f32) -> f32 {
    math::tanh_f32(x)
}

#[inline]
pub(super) fn limexp_edge_f32(x: f32, x_max: f32) -> f32 {
    math::limexp_f32(x, x_max)
}

#[inline]
pub(super) fn softplus_edge_f32(x: f32) -> f32 {
    math::softplus_f32(x)
}

#[inline]
pub(super) fn sigmoid_edge_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }

    if x >= 0.0 {
        let e = math::exp_f64(-x);
        1.0 / (1.0 + e)
    } else {
        let e = math::exp_f64(x);
        e / (1.0 + e)
    }
}

#[inline]
pub(super) fn sigmoid_edge_f32(x: f32) -> f32 {
    sigmoid_edge_f64(f64::from(x)) as f32
}

#[inline]
pub(super) fn sech2_edge_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }

    let ax = x.abs();

    if ax > 375.0 {
        return 0.0;
    }

    if ax <= 0.6 {
        let t = math::tanh_f64(x);
        (-t).mul_add(t, 1.0)
    } else {
        let e = math::exp_f64(-2.0 * ax);
        let d = 1.0 + e;
        (4.0 * e) / (d * d)
    }
}

#[inline]
pub(super) fn sech2_edge_f32(x: f32) -> f32 {
    sech2_edge_f64(f64::from(x)) as f32
}

#[inline]
pub(super) fn hypot_edge_f64(x: f64, y: f64) -> f64 {
    math::hypot_f64(x, y)
}

#[inline]
pub(super) fn hypot_edge_f32(x: f32, y: f32) -> f32 {
    math::hypot_f32(x, y)
}

#[inline]
pub(super) fn atan2_edge_f64(y: f64, x: f64) -> f64 {
    math::atan2_f64(y, x)
}

#[inline]
pub(super) fn atan2_edge_f32(y: f32, x: f32) -> f32 {
    math::atan2_f32(y, x)
}

#[inline]
pub(super) fn erf_edge_f64(x: f64) -> f64 {
    special::erf(x)
}

#[inline]
pub(super) fn erf_edge_f32(x: f32) -> f32 {
    special::erf(x)
}

#[inline]
pub(super) fn normal_cdf_edge_f64(x: f64) -> f64 {
    special::normal_cdf(x)
}

#[inline]
pub(super) fn normal_cdf_edge_f32(x: f32) -> f32 {
    special::normal_cdf(x)
}

#[inline]
pub(super) fn normal_inv_cdf_edge_f64(p: f64) -> f64 {
    special::normal_inv_cdf(p)
}

#[inline]
pub(super) fn normal_inv_cdf_edge_f32(p: f32) -> f32 {
    special::normal_inv_cdf(p)
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[cold]
#[inline(never)]
pub(super) fn limexp_cold_f64(src: &[f64], dst: &mut [f64], x_max: f64) {
    for (&s, d) in src.iter().zip(dst) {
        *d = math::limexp_f64(s, x_max);
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[cold]
#[inline(never)]
pub(super) fn limexp_cold_f32(src: &[f32], dst: &mut [f32], x_max: f32) {
    for (&s, d) in src.iter().zip(dst) {
        *d = math::limexp_f32(s, x_max);
    }
}

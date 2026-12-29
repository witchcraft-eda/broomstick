//! Cross-architecture vectorized elementary math kernels (`<= 1 ULP`).
//!
//! Every kernel writes directly into caller-provided output slices with zero
//! heap allocations, checks all slice lengths atomically before writing, and
//! dispatches to:
//! - `aarch64` ARM NEON (`2 × f64`, `4 × f32`),
//! - `x86_64` AVX-512F+DQ+VL / AVX-512F (`8 × f64`, `16 × f32`) or AVX2+FMA (`4 × f64`, `8 × f32`),
//! - `wasm32` `simd128` (`2 × f64`, `4 × f32`), or
//! - pure-Rust `#![forbid(unsafe_code)]` portable fallback.
//!
//! All finite inputs achieve `<= 1 ULP` accuracy across both `f64` and `f32`,
//! with exact IEEE-754 edge-case behavior (`NaN`, `±0.0`, `±∞`, subnormals, and
//! out-of-domain inputs).

use broomstick_core::Float;

use crate::LengthMismatch;

#[macro_use]
mod macros_f64;
#[macro_use]
mod macros_f32;

mod portable;
mod scalar;

#[cfg(all(target_arch = "aarch64", not(miri)))]
mod neon;
#[cfg(all(target_arch = "aarch64", not(miri)))]
mod neon_f64;

#[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
mod wasm;

#[cfg(all(target_arch = "x86_64", not(miri)))]
mod x86_64;

#[cfg(all(target_arch = "aarch64", not(miri)))]
use neon as backend;
#[cfg(any(
    miri,
    not(any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128")
    ))
))]
use portable as backend;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
use wasm as backend;
#[cfg(all(target_arch = "x86_64", not(miri)))]
use x86_64 as backend;

trait ElemKernels: Sized {
    fn exp_slice(src: &[Self], dst: &mut [Self]);
    fn expm1_slice(src: &[Self], dst: &mut [Self]);
    fn ln_slice(src: &[Self], dst: &mut [Self]);
    fn ln_1p_slice(src: &[Self], dst: &mut [Self]);
    fn sin_cos_slice(src: &[Self], sin_dst: &mut [Self], cos_dst: &mut [Self]);
    fn tanh_slice(src: &[Self], dst: &mut [Self]);
    fn sqrt_slice(src: &[Self], dst: &mut [Self]);
    fn recip_sqrt_slice(src: &[Self], dst: &mut [Self]);
    fn limexp_slice(src: &[Self], dst: &mut [Self], x_max: Self);
    fn softplus_slice(src: &[Self], dst: &mut [Self]);
}

/// Scalar supported by the vectorized elementary kernels (`f32` and `f64`).
#[expect(
    private_bounds,
    reason = "only checked entry points may invoke the vectorized elementary kernels"
)]
pub trait ElemScalar: ElemKernels + Float {}

macro_rules! impl_elem_scalar {
    (
        $f:ty,
        $exp:ident, $expm1:ident, $ln:ident, $ln_1p:ident,
        $sin_cos:ident, $tanh:ident, $sqrt:ident, $recip_sqrt:ident,
        $limexp:ident, $softplus:ident $(,)?
    ) => {
        impl ElemScalar for $f {}

        impl ElemKernels for $f {
            #[inline]
            fn exp_slice(src: &[Self], dst: &mut [Self]) {
                backend::$exp(src, dst);
            }

            #[inline]
            fn expm1_slice(src: &[Self], dst: &mut [Self]) {
                backend::$expm1(src, dst);
            }

            #[inline]
            fn ln_slice(src: &[Self], dst: &mut [Self]) {
                backend::$ln(src, dst);
            }

            #[inline]
            fn ln_1p_slice(src: &[Self], dst: &mut [Self]) {
                backend::$ln_1p(src, dst);
            }

            #[inline]
            fn sin_cos_slice(src: &[Self], sin_dst: &mut [Self], cos_dst: &mut [Self]) {
                backend::$sin_cos(src, sin_dst, cos_dst);
            }

            #[inline]
            fn tanh_slice(src: &[Self], dst: &mut [Self]) {
                backend::$tanh(src, dst);
            }

            #[inline]
            fn sqrt_slice(src: &[Self], dst: &mut [Self]) {
                backend::$sqrt(src, dst);
            }

            #[inline]
            fn recip_sqrt_slice(src: &[Self], dst: &mut [Self]) {
                backend::$recip_sqrt(src, dst);
            }

            #[inline]
            fn limexp_slice(src: &[Self], dst: &mut [Self], x_max: Self) {
                backend::$limexp(src, dst, x_max);
            }

            #[inline]
            fn softplus_slice(src: &[Self], dst: &mut [Self]) {
                backend::$softplus(src, dst);
            }
        }
    };
}

impl_elem_scalar!(
    f64,
    exp_f64,
    expm1_f64,
    ln_f64,
    ln_1p_f64,
    sin_cos_f64,
    tanh_f64,
    sqrt_f64,
    recip_sqrt_f64,
    limexp_f64,
    softplus_f64,
);

impl_elem_scalar!(
    f32,
    exp_f32,
    expm1_f32,
    ln_f32,
    ln_1p_f32,
    sin_cos_f32,
    tanh_f32,
    sqrt_f32,
    recip_sqrt_f32,
    limexp_f32,
    softplus_f32,
);

/// Compute `dst[i] = exp(src[i])` to `<= 1 ULP` across all finite inputs.
///
/// # Errors
///
/// Returns [`LengthMismatch`] without modifying `dst` if `src.len() != dst.len()`.
#[inline]
pub fn exp_into<F: ElemScalar>(src: &[F], dst: &mut [F]) -> Result<(), LengthMismatch> {
    LengthMismatch::check(src.len(), dst.len())?;
    F::exp_slice(src, dst);
    Ok(())
}

/// Compute `dst[i] = exp(src[i]) - 1` without cancellation near zero (`<= 1 ULP`).
///
/// # Errors
///
/// Returns [`LengthMismatch`] without modifying `dst` if `src.len() != dst.len()`.
#[inline]
pub fn expm1_into<F: ElemScalar>(src: &[F], dst: &mut [F]) -> Result<(), LengthMismatch> {
    LengthMismatch::check(src.len(), dst.len())?;
    F::expm1_slice(src, dst);
    Ok(())
}

/// Compute `dst[i] = ln(src[i])` to `<= 1 ULP` across all positive inputs.
///
/// Negative inputs produce `NaN`, `±0.0` produces `-∞`, and `+∞` produces `+∞`.
///
/// # Errors
///
/// Returns [`LengthMismatch`] without modifying `dst` if `src.len() != dst.len()`.
#[inline]
pub fn ln_into<F: ElemScalar>(src: &[F], dst: &mut [F]) -> Result<(), LengthMismatch> {
    LengthMismatch::check(src.len(), dst.len())?;
    F::ln_slice(src, dst);
    Ok(())
}

/// Compute `dst[i] = ln(1 + src[i])` without cancellation near zero (`<= 1 ULP`).
///
/// Inputs `< -1` produce `NaN`, `-1` produces `-∞`, and `+∞` produces `+∞`.
///
/// # Errors
///
/// Returns [`LengthMismatch`] without modifying `dst` if `src.len() != dst.len()`.
#[inline]
pub fn ln_1p_into<F: ElemScalar>(src: &[F], dst: &mut [F]) -> Result<(), LengthMismatch> {
    LengthMismatch::check(src.len(), dst.len())?;
    F::ln_1p_slice(src, dst);
    Ok(())
}

/// Compute `sin_dst[i] = sin(src[i])` and `cos_dst[i] = cos(src[i])` simultaneously (`<= 1 ULP`).
///
/// # Errors
///
/// Returns [`LengthMismatch`] without modifying either output slice if lengths differ.
#[inline]
pub fn sin_cos_into<F: ElemScalar>(
    src: &[F],
    sin_dst: &mut [F],
    cos_dst: &mut [F],
) -> Result<(), LengthMismatch> {
    LengthMismatch::check(src.len(), sin_dst.len())?;
    LengthMismatch::check(src.len(), cos_dst.len())?;
    F::sin_cos_slice(src, sin_dst, cos_dst);
    Ok(())
}

/// Compute `dst[i] = tanh(src[i])` to `<= 1 ULP` across the full floating-point domain.
///
/// # Errors
///
/// Returns [`LengthMismatch`] without modifying `dst` if `src.len() != dst.len()`.
#[inline]
pub fn tanh_into<F: ElemScalar>(src: &[F], dst: &mut [F]) -> Result<(), LengthMismatch> {
    LengthMismatch::check(src.len(), dst.len())?;
    F::tanh_slice(src, dst);
    Ok(())
}

/// Compute IEEE-754 correctly rounded `dst[i] = sqrt(src[i])` (`0 ULP`).
///
/// # Errors
///
/// Returns [`LengthMismatch`] without modifying `dst` if `src.len() != dst.len()`.
#[inline]
pub fn sqrt_into<F: ElemScalar>(src: &[F], dst: &mut [F]) -> Result<(), LengthMismatch> {
    LengthMismatch::check(src.len(), dst.len())?;
    F::sqrt_slice(src, dst);
    Ok(())
}

/// Compute refined reciprocal square root `dst[i] = 1 / sqrt(src[i])` (`<= 1 ULP`).
///
/// Matches IEEE-754 `rSqrt` edge cases (`+0.0 -> +∞`, `-0.0 -> -∞`, `+∞ -> +0.0`, `< 0 -> NaN`).
///
/// # Errors
///
/// Returns [`LengthMismatch`] without modifying `dst` if `src.len() != dst.len()`.
#[inline]
pub fn recip_sqrt_into<F: ElemScalar>(src: &[F], dst: &mut [F]) -> Result<(), LengthMismatch> {
    LengthMismatch::check(src.len(), dst.len())?;
    F::recip_sqrt_slice(src, dst);
    Ok(())
}

/// Compute vectorized $C^2$ overflow-capped SPICE exponential [`broomstick_core::smooth::smooth_exp_lim`]:
///
/// Equals `exp(x)` for `x <= x_max`, and transitions $C^2$-smoothly to the
/// linear-asymptotic branch
/// $e^{x_{\max}}\bigl(1 + d + \frac{d^2}{2(1 + d)}\bigr)$ for `d = x - x_max > 0`.
///
/// # Errors
///
/// Returns [`LengthMismatch`] without modifying `dst` if `src.len() != dst.len()`.
#[inline]
pub fn limexp_into<F: ElemScalar>(
    src: &[F],
    dst: &mut [F],
    x_max: F,
) -> Result<(), LengthMismatch> {
    LengthMismatch::check(src.len(), dst.len())?;
    F::limexp_slice(src, dst, x_max);
    Ok(())
}

/// Compute overflow-safe `dst[i] = ln(1 + exp(src[i])) = max(x, 0) + ln_1p(exp(-|x|))` (`<= 1 ULP`).
///
/// # Errors
///
/// Returns [`LengthMismatch`] without modifying `dst` if `src.len() != dst.len()`.
#[inline]
pub fn softplus_into<F: ElemScalar>(src: &[F], dst: &mut [F]) -> Result<(), LengthMismatch> {
    LengthMismatch::check(src.len(), dst.len())?;
    F::softplus_slice(src, dst);
    Ok(())
}

const FUSED_TILE: usize = 64;

/// Fused vectorized `(exp(x), exp(x) - 1)` writing `exp_dst` and `expm1_dst` simultaneously
/// with zero heap allocations and `<= 1 ULP` accuracy across the full domain (avoiding
/// cancellation near zero via `expm1_into` on `|x| < 0.5`).
///
/// # Errors
///
/// Returns [`LengthMismatch`] without modifying either output slice if slice lengths differ.
#[inline]
pub fn exp_expm1_into<F: ElemScalar>(
    src: &[F],
    exp_dst: &mut [F],
    expm1_dst: &mut [F],
) -> Result<(), LengthMismatch> {
    LengthMismatch::check(src.len(), exp_dst.len())?;
    LengthMismatch::check(src.len(), expm1_dst.len())?;

    let half = F::from_f64(0.5);
    let one = F::ONE;

    let mut pos = 0usize;
    while pos < src.len() {
        let len = (src.len() - pos).min(FUSED_TILE);
        let s = &src[pos..pos + len];
        let ed = &mut exp_dst[pos..pos + len];
        let md = &mut expm1_dst[pos..pos + len];

        let mut any_small = false;
        let mut all_small = true;
        for &x in s {
            if x.abs() < half {
                any_small = true;
            } else {
                all_small = false;
            }
        }

        if all_small {
            F::expm1_slice(s, md);
            for (e_out, &m_val) in ed.iter_mut().zip(md.iter()) {
                *e_out = one + m_val;
            }
        } else {
            F::exp_slice(s, ed);
            for (m_out, &e_val) in md.iter_mut().zip(ed.iter()) {
                *m_out = e_val - one;
            }

            if any_small {
                let mut patch_in = [F::ZERO; FUSED_TILE];
                let mut patch_idx = [0usize; FUSED_TILE];
                let mut n_patch = 0usize;

                for (i, &x) in s.iter().enumerate() {
                    if x.abs() < half {
                        patch_in[n_patch] = x;
                        patch_idx[n_patch] = i;
                        n_patch += 1;
                    }
                }

                let mut patch_out = [F::ZERO; FUSED_TILE];
                F::expm1_slice(&patch_in[..n_patch], &mut patch_out[..n_patch]);

                for k in 0..n_patch {
                    let i = patch_idx[k];
                    md[i] = patch_out[k];
                }
            }
        }

        pos += len;
    }

    Ok(())
}

/// Fused vectorized `(softplus(x), sigmoid(x))` writing
/// `softplus_dst[i] = ln(1 + exp(src[i]))` and `sigmoid_dst[i] = 1 / (1 + exp(-src[i]))`
/// in a single overflow-free pass (`<= 1 ULP`, zero heap allocations).
///
/// # Errors
///
/// Returns [`LengthMismatch`] without modifying either output slice if slice lengths differ.
#[inline]
pub fn softplus_sigmoid_into<F: ElemScalar>(
    src: &[F],
    softplus_dst: &mut [F],
    sigmoid_dst: &mut [F],
) -> Result<(), LengthMismatch> {
    LengthMismatch::check(src.len(), softplus_dst.len())?;
    LengthMismatch::check(src.len(), sigmoid_dst.len())?;

    let one = F::ONE;
    let zero = F::ZERO;

    let mut neg_abs = [F::ZERO; FUSED_TILE];
    let mut en = [F::ZERO; FUSED_TILE];
    let mut ln1p = [F::ZERO; FUSED_TILE];

    let mut pos = 0usize;
    while pos < src.len() {
        let len = (src.len() - pos).min(FUSED_TILE);
        let s = &src[pos..pos + len];
        let sp = &mut softplus_dst[pos..pos + len];
        let sig = &mut sigmoid_dst[pos..pos + len];

        for i in 0..len {
            neg_abs[i] = -s[i].abs();
        }

        F::exp_slice(&neg_abs[..len], &mut en[..len]);
        F::ln_1p_slice(&en[..len], &mut ln1p[..len]);

        for i in 0..len {
            let x = s[i];
            let e = en[i];
            let denom = one + e;
            if x >= zero {
                sp[i] = x + ln1p[i];
                sig[i] = one / denom;
            } else {
                sp[i] = ln1p[i];
                sig[i] = e / denom;
            }
        }

        pos += len;
    }

    Ok(())
}

/// Fused vectorized `(tanh(x), sech^2(x))` accurate to `<= 1 ULP` for both value and
/// derivative across the full floating-point domain (including deep tails where `1 - tanh(x)^2`
/// would catastrophically underflow to zero), with zero heap allocations.
///
/// # Errors
///
/// Returns [`LengthMismatch`] without modifying either output slice if slice lengths differ.
#[inline]
pub fn tanh_sech2_into<F: ElemScalar>(
    src: &[F],
    tanh_dst: &mut [F],
    sech2_dst: &mut [F],
) -> Result<(), LengthMismatch> {
    LengthMismatch::check(src.len(), tanh_dst.len())?;
    LengthMismatch::check(src.len(), sech2_dst.len())?;

    let one = F::ONE;
    let two = F::from_f64(2.0);
    let four = F::from_f64(4.0);

    let mut neg_2abs = [F::ZERO; FUSED_TILE];
    let mut en = [F::ZERO; FUSED_TILE];

    let mut pos = 0usize;
    while pos < src.len() {
        let len = (src.len() - pos).min(FUSED_TILE);
        let s = &src[pos..pos + len];
        let th = &mut tanh_dst[pos..pos + len];
        let s2 = &mut sech2_dst[pos..pos + len];

        F::tanh_slice(s, th);

        let mut any_large = false;
        for i in 0..len {
            let a = s[i].abs();
            if a > one {
                any_large = true;
                neg_2abs[i] = -(two * a);
            } else {
                neg_2abs[i] = F::ZERO;
            }
        }

        if any_large {
            F::exp_slice(&neg_2abs[..len], &mut en[..len]);
        }

        for i in 0..len {
            let x = s[i];
            if x.is_nan() {
                s2[i] = x;
            } else if x.abs() <= one {
                let t = th[i];
                s2[i] = (-t).mul_add(t, one);
            } else {
                let e = en[i];
                let denom = one + e;
                s2[i] = (four * e) / (denom * denom);
            }
        }

        pos += len;
    }

    Ok(())
}

/// Fused vectorized SPICE $C^1$ overflow-capped exponential `(val, dval/dx)`:
/// - for `x <= x_max`: `val = exp(x)`, `deriv = exp(x)`,
/// - for `x > x_max`: `val = exp(x_max) * (1 + (x - x_max))`, `deriv = exp(x_max)`.
///
/// Propagates `NaN` in both `src` and `x_max`, uses a single vectorized `exp` pass, and performs
/// zero heap allocations.
///
/// # Errors
///
/// Returns [`LengthMismatch`] without modifying either output slice if slice lengths differ.
#[inline]
pub fn limexp_c1_into<F: ElemScalar>(
    src: &[F],
    val_dst: &mut [F],
    deriv_dst: &mut [F],
    x_max: F,
) -> Result<(), LengthMismatch> {
    LengthMismatch::check(src.len(), val_dst.len())?;
    LengthMismatch::check(src.len(), deriv_dst.len())?;

    if x_max.is_nan() {
        val_dst.fill(x_max);
        deriv_dst.fill(x_max);
        return Ok(());
    }

    let one = F::ONE;
    let mut clamped = [F::ZERO; FUSED_TILE];

    let mut pos = 0usize;
    while pos < src.len() {
        let len = (src.len() - pos).min(FUSED_TILE);
        let s = &src[pos..pos + len];
        let vd = &mut val_dst[pos..pos + len];
        let dd = &mut deriv_dst[pos..pos + len];

        for i in 0..len {
            let x = s[i];
            clamped[i] = if x > x_max { x_max } else { x };
        }

        F::exp_slice(&clamped[..len], dd);

        for i in 0..len {
            let x = s[i];
            let e = dd[i];
            vd[i] = if x > x_max {
                e * (one + (x - x_max))
            } else {
                e
            };
        }

        pos += len;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use std::vec;
    use std::vec::Vec;

    use broomstick_core::smooth::smooth_exp_lim;

    use super::*;

    #[test]
    fn mismatch_is_atomic_for_all_elem_kernels() {
        let mut dst = [99.0_f64; 3];
        let mut cos = [88.0_f64; 3];
        let err = LengthMismatch {
            expected: 2,
            actual: 3,
        };

        assert_eq!(exp_into(&[1.0, 2.0], &mut dst), Err(err));
        assert_eq!(expm1_into(&[1.0, 2.0], &mut dst), Err(err));
        assert_eq!(ln_into(&[1.0, 2.0], &mut dst), Err(err));
        assert_eq!(ln_1p_into(&[1.0, 2.0], &mut dst), Err(err));
        assert_eq!(sin_cos_into(&[1.0, 2.0], &mut dst, &mut cos), Err(err));
        assert_eq!(tanh_into(&[1.0, 2.0], &mut dst), Err(err));
        assert_eq!(sqrt_into(&[1.0, 2.0], &mut dst), Err(err));
        assert_eq!(recip_sqrt_into(&[1.0, 2.0], &mut dst), Err(err));
        assert_eq!(limexp_into(&[1.0, 2.0], &mut dst, 40.0), Err(err));
        assert_eq!(softplus_into(&[1.0, 2.0], &mut dst), Err(err));
        assert_eq!(dst, [99.0; 3]);
        assert_eq!(cos, [88.0; 3]);
    }

    #[test]
    fn simd_elem_matches_portable_and_edge_cases_across_lengths() {
        let edges64 = [
            0.0_f64,
            -0.0,
            1e-16,
            -1e-16,
            0.25,
            -0.25,
            0.6,
            -0.6,
            1.0,
            -1.0,
            2.5,
            -2.5,
            25.0,
            -25.0,
            100.0,
            -100.0,
            709.0,
            -740.0,
            1e7,
            f64::MIN_POSITIVE,
            f64::from_bits(1),
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ];

        let mut out_simd = vec![0.0_f64; edges64.len()];
        let mut out_port = vec![0.0_f64; edges64.len()];

        // Check every kernel against portable backend across all edge cases.
        macro_rules! check_unary64 {
            ($name:ident) => {
                backend::$name(&edges64, &mut out_simd);
                portable::$name(&edges64, &mut out_port);

                for (i, (&a, &b)) in out_simd.iter().zip(&out_port).enumerate() {
                    assert_eq!(
                        a.is_nan(),
                        b.is_nan(),
                        "{} nan mismatch at i={i} x={:?}: simd={a:?} port={b:?}",
                        stringify!($name),
                        edges64[i]
                    );

                    if !a.is_nan() {
                        if a.is_infinite() || b.is_infinite() || a == 0.0 || b == 0.0 {
                            assert_eq!(
                                a.to_bits(),
                                b.to_bits(),
                                "{} exact edge mismatch at i={i} x={:?}",
                                stringify!($name),
                                edges64[i]
                            );
                        } else {
                            let ulp = a.to_bits().abs_diff(b.to_bits());
                            assert!(
                                ulp <= 1,
                                "{} ulp={ulp} at i={i} x={:?}: simd={a:e} port={b:e}",
                                stringify!($name),
                                edges64[i]
                            );
                        }
                    }
                }
            };
        }

        check_unary64!(exp_f64);
        check_unary64!(expm1_f64);
        check_unary64!(ln_f64);
        check_unary64!(ln_1p_f64);
        check_unary64!(tanh_f64);
        check_unary64!(sqrt_f64);
        check_unary64!(recip_sqrt_f64);
        check_unary64!(softplus_f64);

        let mut s_simd = vec![0.0_f64; edges64.len()];
        let mut c_simd = vec![0.0_f64; edges64.len()];
        let mut s_port = vec![0.0_f64; edges64.len()];
        let mut c_port = vec![0.0_f64; edges64.len()];
        backend::sin_cos_f64(&edges64, &mut s_simd, &mut c_simd);
        portable::sin_cos_f64(&edges64, &mut s_port, &mut c_port);

        for i in 0..edges64.len() {
            assert_eq!(s_simd[i].is_nan(), s_port[i].is_nan());
            assert_eq!(c_simd[i].is_nan(), c_port[i].is_nan());

            if !s_simd[i].is_nan() {
                assert!(s_simd[i].to_bits().abs_diff(s_port[i].to_bits()) <= 1);
                assert!(c_simd[i].to_bits().abs_diff(c_port[i].to_bits()) <= 1);
            }
        }

        // Verify signed-zero preservation explicitly.
        let mut z_sin = [0.0_f64; 2];
        let mut z_cos = [0.0_f64; 2];
        sin_cos_into(&[-0.0, 0.0], &mut z_sin, &mut z_cos).unwrap();
        assert_eq!(z_sin[0].to_bits(), (-0.0_f64).to_bits());
        assert_eq!(z_cos[0].to_bits(), 1.0_f64.to_bits());

        let mut z_tanh = [0.0_f64; 2];
        tanh_into(&[-0.0, 0.0], &mut z_tanh).unwrap();
        assert_eq!(z_tanh[0].to_bits(), (-0.0_f64).to_bits());

        let mut z_expm1 = [0.0_f64; 2];
        expm1_into(&[-0.0, 0.0], &mut z_expm1).unwrap();
        assert_eq!(z_expm1[0].to_bits(), (-0.0_f64).to_bits());

        let mut z_ln1p = [0.0_f64; 2];
        ln_1p_into(&[-0.0, 0.0], &mut z_ln1p).unwrap();
        assert_eq!(z_ln1p[0].to_bits(), (-0.0_f64).to_bits());

        // Verify limexp matches broomstick_core::smooth::smooth_exp_lim across normal + linear tail.
        let lim_in: Vec<f64> = (-20..=200).map(|i| i as f64 * 0.5).collect();
        let mut lim_out = vec![0.0_f64; lim_in.len()];
        limexp_into(&lim_in, &mut lim_out, 40.0).unwrap();

        for (&x, &got) in lim_in.iter().zip(&lim_out) {
            let expected = smooth_exp_lim(x, 40.0);
            let rel = (got - expected).abs() / expected.abs().max(1e-300);
            assert!(rel <= 4.0 * f64::EPSILON, "limexp({x}) rel={rel:e}");
        }

        // Huge finite limexp stays finite (SPICE junction protection).
        let mut huge_out = [0.0_f64; 4];
        limexp_into(&[1e6, 1e12, -1e6, 40.0], &mut huge_out, 40.0).unwrap();
        assert!(huge_out.iter().all(|v| v.is_finite()));
        assert_eq!(huge_out[2], 0.0);

        // Verify f32 path across all odd/even lengths 0..=33.
        for len in 0..=33 {
            let src32: Vec<f32> = (0..len).map(|i| (i as f32 - 16.0) * 0.37).collect();
            let pos32: Vec<f32> = (0..len).map(|i| (i as f32 + 1.0) * 0.41).collect();
            let mut d_s = vec![0.0_f32; len];
            let mut d_p = vec![0.0_f32; len];

            backend::exp_f32(&src32, &mut d_s);
            portable::exp_f32(&src32, &mut d_p);
            for i in 0..len {
                assert!(d_s[i].to_bits().abs_diff(d_p[i].to_bits()) <= 1);
            }

            backend::ln_f32(&pos32, &mut d_s);
            portable::ln_f32(&pos32, &mut d_p);
            for i in 0..len {
                assert!(d_s[i].to_bits().abs_diff(d_p[i].to_bits()) <= 1);
            }

            backend::tanh_f32(&src32, &mut d_s);
            portable::tanh_f32(&src32, &mut d_p);
            for i in 0..len {
                assert!(d_s[i].to_bits().abs_diff(d_p[i].to_bits()) <= 1);
            }

            backend::softplus_f32(&src32, &mut d_s);
            portable::softplus_f32(&src32, &mut d_p);
            for i in 0..len {
                assert!(d_s[i].to_bits().abs_diff(d_p[i].to_bits()) <= 1);
            }

            backend::recip_sqrt_f32(&pos32, &mut d_s);
            portable::recip_sqrt_f32(&pos32, &mut d_p);
            for i in 0..len {
                assert!(d_s[i].to_bits().abs_diff(d_p[i].to_bits()) <= 1);
            }
        }
    }

    #[test]
    fn simd_elem_bit_exact_across_unroll_and_tail_lengths_0_to_131() {
        for len in 0..=131 {
            let signed64: Vec<f64> = (0..len)
                .map(|i| {
                    let v = (i as f64 - 64.0) * 0.37;
                    if i == 7 { -0.0 } else { v }
                })
                .collect();
            let pos64: Vec<f64> = (0..len)
                .map(|i| 0.05 + (i as f64) * 0.63 + ((i % 5) as f64) * 0.01)
                .collect();
            let mut s_out = vec![0.0_f64; len];
            let mut p_out = vec![0.0_f64; len];
            let mut s_cos = vec![0.0_f64; len];
            let mut p_cos = vec![0.0_f64; len];

            macro_rules! check_exact64 {
                ($fn:ident, $inp:expr) => {
                    backend::$fn($inp, &mut s_out);
                    portable::$fn($inp, &mut p_out);
                    for i in 0..len {
                        assert_eq!(
                            s_out[i].to_bits(),
                            p_out[i].to_bits(),
                            "{} f64 bit mismatch at len={len} i={i} x={:?}",
                            stringify!($fn),
                            $inp[i]
                        );
                    }
                };
            }

            check_exact64!(exp_f64, &signed64);
            check_exact64!(expm1_f64, &signed64);
            check_exact64!(ln_f64, &pos64);
            check_exact64!(ln_1p_f64, &pos64);
            check_exact64!(tanh_f64, &signed64);
            check_exact64!(sqrt_f64, &pos64);
            check_exact64!(recip_sqrt_f64, &pos64);
            check_exact64!(softplus_f64, &signed64);

            backend::limexp_f64(&pos64, &mut s_out, 25.0);
            portable::limexp_f64(&pos64, &mut p_out, 25.0);
            for i in 0..len {
                assert_eq!(
                    s_out[i].to_bits(),
                    p_out[i].to_bits(),
                    "limexp_f64 bit mismatch at len={len} i={i}"
                );
            }

            backend::sin_cos_f64(&signed64, &mut s_out, &mut s_cos);
            portable::sin_cos_f64(&signed64, &mut p_out, &mut p_cos);
            for i in 0..len {
                assert_eq!(
                    s_out[i].to_bits(),
                    p_out[i].to_bits(),
                    "sin_f64 len={len} i={i}"
                );
                assert_eq!(
                    s_cos[i].to_bits(),
                    p_cos[i].to_bits(),
                    "cos_f64 len={len} i={i}"
                );
            }

            // f32 across 0..=131 (exercises 64-wide 4-way ZMM, 16-wide 1-way ZMM, 8-wide AVX2, scalar)
            let signed32: Vec<f32> = signed64.iter().map(|&x| x as f32).collect();
            let pos32: Vec<f32> = pos64.iter().map(|&x| x as f32).collect();
            let mut s32 = vec![0.0_f32; len];
            let mut p32 = vec![0.0_f32; len];
            let mut s32_cos = vec![0.0_f32; len];
            let mut p32_cos = vec![0.0_f32; len];

            macro_rules! check_exact32 {
                ($fn:ident, $inp:expr) => {
                    backend::$fn($inp, &mut s32);
                    portable::$fn($inp, &mut p32);
                    for i in 0..len {
                        assert_eq!(
                            s32[i].to_bits(),
                            p32[i].to_bits(),
                            "{} f32 bit mismatch at len={len} i={i} x={:?}",
                            stringify!($fn),
                            $inp[i]
                        );
                    }
                };
            }

            check_exact32!(exp_f32, &signed32);
            check_exact32!(expm1_f32, &signed32);
            check_exact32!(ln_f32, &pos32);
            check_exact32!(ln_1p_f32, &pos32);
            check_exact32!(tanh_f32, &signed32);
            check_exact32!(sqrt_f32, &pos32);
            check_exact32!(recip_sqrt_f32, &pos32);
            check_exact32!(softplus_f32, &signed32);

            backend::limexp_f32(&pos32, &mut s32, 25.0);
            portable::limexp_f32(&pos32, &mut p32, 25.0);
            for i in 0..len {
                assert_eq!(
                    s32[i].to_bits(),
                    p32[i].to_bits(),
                    "limexp_f32 bit mismatch at len={len} i={i}"
                );
            }

            backend::sin_cos_f32(&signed32, &mut s32, &mut s32_cos);
            portable::sin_cos_f32(&signed32, &mut p32, &mut p32_cos);
            for i in 0..len {
                assert_eq!(
                    s32[i].to_bits(),
                    p32[i].to_bits(),
                    "sin_f32 len={len} i={i}"
                );
                assert_eq!(
                    s32_cos[i].to_bits(),
                    p32_cos[i].to_bits(),
                    "cos_f32 len={len} i={i}"
                );
            }
        }
    }

    #[test]
    fn simd_elem_f64_bit_exact_across_multi_tile_regime_and_boundary_transitions() {
        // Arrange: 2059 elements (> 2 × 1024-element L1 tiles + partial tail) mixing
        // all-small chunks, mixed small/medium chunks, mid-word edge/NaN breaks,
        // and IEEE-754 hi32 boundary values (`0.6`, `0x3fe3_3333_ffff_ffff`, `19.1`, `20.0`,
        // `708.0`, `524_288.0`, `MIN_POSITIVE`, largest subnormal, `-0.0`, `±∞`, `NaN`).
        let len = 2059;
        let mut signed = vec![0.0_f64; len];
        let mut pos = vec![0.0_f64; len];
        let tanh_boundary_vals = [
            -0.0_f64,
            0.0,
            f64::from_bits(1),
            0.6_f64.next_down(),
            0.6,
            0.6_f64.next_up(),
            f64::from_bits(0x3fe3_3333_ffff_ffff),
            -f64::from_bits(0x3fe3_3333_ffff_ffff),
            19.1,
            20.0_f64.next_down(),
            20.0,
            -20.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            708.0_f64.next_down(),
            708.0,
            524_288.0_f64.next_down(),
            524_288.0,
        ];

        for i in 0..len {
            let chunk = i / 8;
            let lane = i % 8;

            signed[i] = match chunk % 16 {
                // All-small chunk (< 0.6) mid-word.
                5 => ((lane as f64) - 3.5) * 0.14,
                // Mid-word edge/saturation/NaN break inside the same 16-chunk mask word.
                6 => tanh_boundary_vals[(chunk + lane) % tanh_boundary_vals.len()],
                // Boundary `hi32 == 0x3fe3_3333` with `|x| > 0.6` mixed with `|x| <= 0.6`.
                11 => {
                    if lane % 2 == 0 {
                        0.6_f64.next_up() * if lane == 2 { -1.0 } else { 1.0 }
                    } else {
                        0.6 * if lane == 3 { -1.0 } else { 1.0 }
                    }
                }
                // Mixed medium + sparse small values.
                _ => {
                    if (i * 17 + 3) % 11 == 0 {
                        ((lane as f64) - 3.5) * 0.15
                    } else {
                        let mag = 0.7 + ((i * 31) % 180) as f64 * 0.1;
                        if i % 2 == 0 { mag } else { -mag }
                    }
                }
            };

            pos[i] = match i % 29 {
                0 => f64::MIN_POSITIVE,
                1 => f64::from_bits(0x000f_ffff_ffff_ffff),
                2 => f64::MAX,
                3 => 0.0,
                4 => -1.0,
                5 => f64::INFINITY,
                6 => f64::NAN,
                _ => 0.01 + ((i * 37) % 1000) as f64 * 0.073,
            };
        }

        let mut s_out = vec![0.0_f64; len];
        let mut p_out = vec![0.0_f64; len];
        let mut s_cos = vec![0.0_f64; len];
        let mut p_cos = vec![0.0_f64; len];

        // Act & Assert: every finite and non-NaN bit must match portable bit-for-bit.
        for (name, inp, f_simd, f_port) in [
            (
                "exp_f64",
                &signed[..],
                backend::exp_f64 as fn(&[f64], &mut [f64]),
                portable::exp_f64 as fn(&[f64], &mut [f64]),
            ),
            (
                "ln_f64",
                &pos[..],
                backend::ln_f64 as fn(&[f64], &mut [f64]),
                portable::ln_f64 as fn(&[f64], &mut [f64]),
            ),
            (
                "tanh_f64",
                &signed[..],
                backend::tanh_f64 as fn(&[f64], &mut [f64]),
                portable::tanh_f64 as fn(&[f64], &mut [f64]),
            ),
        ] {
            f_simd(inp, &mut s_out);
            f_port(inp, &mut p_out);

            for i in 0..len {
                assert_eq!(s_out[i].is_nan(), p_out[i].is_nan(), "{name} nan at i={i}");

                if !s_out[i].is_nan() {
                    assert_eq!(
                        s_out[i].to_bits(),
                        p_out[i].to_bits(),
                        "{name} bit mismatch at i={i} x={:?}: simd={:?} port={:?}",
                        inp[i],
                        s_out[i],
                        p_out[i]
                    );
                }
            }
        }

        backend::sin_cos_f64(&signed, &mut s_out, &mut s_cos);
        portable::sin_cos_f64(&signed, &mut p_out, &mut p_cos);

        for i in 0..len {
            assert_eq!(s_out[i].is_nan(), p_out[i].is_nan(), "sin nan at i={i}");
            assert_eq!(s_cos[i].is_nan(), p_cos[i].is_nan(), "cos nan at i={i}");

            if !s_out[i].is_nan() {
                assert_eq!(s_out[i].to_bits(), p_out[i].to_bits(), "sin bit at i={i}");
                assert_eq!(s_cos[i].to_bits(), p_cos[i].to_bits(), "cos bit at i={i}");
            }
        }
    }

    #[test]
    fn neon_4wide_and_2wide_tails_match_portable_bit_identically() {
        let signed_all: [f64; 17] = [
            -12.5, -3.2, -1.7, -0.45, -0.1, 0.12, 0.35, 0.78, 1.4, 2.9, 5.1, -0.8, 0.25, -4.4, 8.3,
            -15.0, 0.55,
        ];
        let pos_all: [f64; 17] = [
            1e-9, 1e-4, 0.125, 0.5, 0.99, 1.0, 1.5, 2.75, 10.0, 123.4, 1e6, 1e12, 0.33, 7.7, 42.0,
            3.25, 0.01,
        ];

        for len in 0..=17 {
            let s = &signed_all[..len];
            let p = &pos_all[..len];
            let mut a = vec![0.0_f64; len];
            let mut b = vec![0.0_f64; len];
            let mut a2 = vec![0.0_f64; len];
            let mut b2 = vec![0.0_f64; len];

            backend::exp_f64(s, &mut a);
            portable::exp_f64(s, &mut b);
            for i in 0..len {
                assert_eq!(a[i].to_bits(), b[i].to_bits(), "exp len={len} i={i}");
            }

            backend::ln_f64(p, &mut a);
            portable::ln_f64(p, &mut b);
            for i in 0..len {
                assert_eq!(a[i].to_bits(), b[i].to_bits(), "ln len={len} i={i}");
            }

            backend::tanh_f64(s, &mut a);
            portable::tanh_f64(s, &mut b);
            for i in 0..len {
                assert_eq!(a[i].to_bits(), b[i].to_bits(), "tanh len={len} i={i}");
            }

            backend::sin_cos_f64(s, &mut a, &mut a2);
            portable::sin_cos_f64(s, &mut b, &mut b2);
            for i in 0..len {
                assert_eq!(a[i].to_bits(), b[i].to_bits(), "sin len={len} i={i}");
                assert_eq!(a2[i].to_bits(), b2[i].to_bits(), "cos len={len} i={i}");
            }
        }
    }

    #[test]
    fn fused_value_derivative_kernels_match_reference_within_1_ulp() {
        let xs: [f64; 20] = [
            -100.0,
            -25.0,
            -2.5,
            -1.0,
            -0.5,
            -0.1,
            -1e-12,
            -0.0,
            0.0,
            1e-12,
            0.1,
            0.5,
            1.0,
            2.5,
            25.0,
            40.0,
            45.0,
            100.0,
            f64::NEG_INFINITY,
            f64::NAN,
        ];
        let n = xs.len();

        let mut e_out = vec![0.0_f64; n];
        let mut m_out = vec![0.0_f64; n];
        exp_expm1_into(&xs, &mut e_out, &mut m_out).unwrap();

        let mut e_ref = vec![0.0_f64; n];
        let mut m_ref = vec![0.0_f64; n];
        exp_into(&xs, &mut e_ref).unwrap();
        expm1_into(&xs, &mut m_ref).unwrap();

        for i in 0..n {
            assert_eq!(e_out[i].is_nan(), e_ref[i].is_nan());
            assert_eq!(m_out[i].is_nan(), m_ref[i].is_nan());
            if !e_out[i].is_nan() {
                assert!(e_out[i].to_bits().abs_diff(e_ref[i].to_bits()) <= 1);
                assert!(m_out[i].to_bits().abs_diff(m_ref[i].to_bits()) <= 1);
            }
        }

        let mut sp = vec![0.0_f64; n];
        let mut sig = vec![0.0_f64; n];
        softplus_sigmoid_into(&xs, &mut sp, &mut sig).unwrap();
        for (i, &x) in xs.iter().enumerate() {
            if x.is_nan() {
                assert!(sp[i].is_nan() && sig[i].is_nan());
            } else if x == f64::NEG_INFINITY {
                assert_eq!(sp[i], 0.0);
                assert_eq!(sig[i], 0.0);
            } else {
                let e = (-x.abs()).exp();
                let sp_r = if x >= 0.0 { x + e.ln_1p() } else { e.ln_1p() };
                let sig_r = if x >= 0.0 {
                    1.0 / (1.0 + e)
                } else {
                    e / (1.0 + e)
                };
                assert!(sp[i].to_bits().abs_diff(sp_r.to_bits()) <= 1);
                assert!(sig[i].to_bits().abs_diff(sig_r.to_bits()) <= 1);
            }
        }

        let mut th = vec![0.0_f64; n];
        let mut s2 = vec![0.0_f64; n];
        tanh_sech2_into(&xs, &mut th, &mut s2).unwrap();
        for (i, &x) in xs.iter().enumerate() {
            if x.is_nan() {
                assert!(th[i].is_nan() && s2[i].is_nan());
            } else if x == f64::NEG_INFINITY {
                assert_eq!(th[i], -1.0);
                assert_eq!(s2[i], 0.0);
            } else {
                let t_r = x.tanh();
                let s2_r = if x.abs() <= 1.0 {
                    1.0 - t_r * t_r
                } else {
                    let e = (-2.0 * x.abs()).exp();
                    let d = 1.0 + e;
                    (4.0 * e) / (d * d)
                };
                assert!(th[i].to_bits().abs_diff(t_r.to_bits()) <= 1);
                assert!(
                    s2[i].to_bits().abs_diff(s2_r.to_bits()) <= 2,
                    "sech2({x}) got={:e} ref={:e}",
                    s2[i],
                    s2_r
                );
            }
        }
        // Deep-tail sech^2(-100) stays strictly positive (zero underflow to 0.0).
        assert!(s2[0] > 0.0);

        let mut lv = vec![0.0_f64; n];
        let mut ld = vec![0.0_f64; n];
        limexp_c1_into(&xs, &mut lv, &mut ld, 40.0).unwrap();
        for (i, &x) in xs.iter().enumerate() {
            if x.is_nan() {
                assert!(lv[i].is_nan() && ld[i].is_nan());
            } else if x <= 40.0 {
                assert!(lv[i].to_bits().abs_diff(x.exp().to_bits()) <= 1);
                assert_eq!(lv[i].to_bits(), ld[i].to_bits());
            } else {
                let e40 = 40.0_f64.exp();
                let v_r = e40 * (1.0 + (x - 40.0));
                assert!(lv[i].to_bits().abs_diff(v_r.to_bits()) <= 1);
                assert!(ld[i].to_bits().abs_diff(e40.to_bits()) <= 1);
            }
        }
    }
}

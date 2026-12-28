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
}

//! `x86_64` AVX-512F (8-lane `f64` / 16-lane `f32`) and AVX2 + FMA (4-lane) vector kernels
//! matching [`super::portable`] bit-for-bit.
//!
//! Under `std` without compile-time feature flags, dispatches dynamically via
//! `is_x86_feature_detected!("avx512f")` and `is_x86_feature_detected!("avx2") &&
//! is_x86_feature_detected!("fma")` and falls back cleanly to [`super::portable`] on older CPUs.
//! Under `#![no_std]`, uses AVX-512F / AVX2 + FMA directly when enabled at compile time.
#![deny(unsafe_op_in_unsafe_fn)]

use core::arch::x86_64::*;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::Elementary as _;
use broomstick_sum::lanes::BlockedCompensated;

use super::{
    F32_EXP_MASK, F32_HI_INV_SCALE, F32_HI_SCALE, F32_HI_THRESH, F32_LO_INV_SCALE, F32_LO_SCALE,
    F32_LO_THRESH, F64_EXP_MASK, F64_HI_INV_SCALE, F64_HI_SCALE, F64_HI_THRESH, F64_LO_INV_SCALE,
    F64_LO_SCALE, F64_LO_THRESH, portable,
};

#[inline(always)]
fn has_avx512f() -> bool {
    #[cfg(all(
        target_feature = "avx512f",
        target_feature = "avx2",
        target_feature = "fma"
    ))]
    {
        true
    }

    #[cfg(all(
        feature = "std",
        not(all(
            target_feature = "avx512f",
            target_feature = "avx2",
            target_feature = "fma"
        ))
    ))]
    {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
    }

    #[cfg(all(
        not(feature = "std"),
        not(all(
            target_feature = "avx512f",
            target_feature = "avx2",
            target_feature = "fma"
        ))
    ))]
    {
        false
    }
}

#[inline(always)]
fn has_avx2_fma() -> bool {
    #[cfg(all(target_feature = "avx2", target_feature = "fma"))]
    {
        true
    }

    #[cfg(all(
        feature = "std",
        not(all(target_feature = "avx2", target_feature = "fma"))
    ))]
    {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    }

    #[cfg(all(
        not(feature = "std"),
        not(all(target_feature = "avx2", target_feature = "fma"))
    ))]
    {
        false
    }
}

macro_rules! dispatch {
    ($avx:ident($($arg:expr),*), $fallback:ident) => {
        if has_avx2_fma() {
            // SAFETY: `has_avx2_fma()` verified AVX2 and FMA support at compile time or runtime.
            unsafe { avx2::$avx($($arg),*) }
        } else {
            portable::$fallback($($arg),*)
        }
    };
}

macro_rules! dispatch_avx512 {
    ($func:ident($($arg:expr),*), $fallback:ident) => {
        if has_avx512f() {
            // SAFETY: `has_avx512f()` verified AVX-512F, AVX2, and FMA support.
            unsafe { avx512::$func($($arg),*) }
        } else if has_avx2_fma() {
            // SAFETY: `has_avx2_fma()` verified AVX2 and FMA support.
            unsafe { avx2::$func($($arg),*) }
        } else {
            portable::$fallback($($arg),*)
        }
    };
}

#[inline]
pub(crate) fn linear_scale_f64(src: &[f64], dst: &mut [f64], scale: f64, divide: bool) {
    dispatch_avx512!(linear_scale_f64(src, dst, scale, divide), linear_scale_f64)
}

#[inline]
pub(crate) fn linear_scale_f32(src: &[f32], dst: &mut [f32], scale: f64, divide: bool) {
    dispatch_avx512!(linear_scale_f32(src, dst, scale, divide), linear_scale_f32)
}

#[inline]
pub(crate) fn affine_f64(src: &[f64], dst: &mut [f64], scale: f64, offset: f64, inverse: bool) {
    dispatch_avx512!(affine_f64(src, dst, scale, offset, inverse), affine_f64)
}

#[inline]
pub(crate) fn affine_f32(src: &[f32], dst: &mut [f32], scale: f64, offset: f64, inverse: bool) {
    dispatch_avx512!(affine_f32(src, dst, scale, offset, inverse), affine_f32)
}

#[inline]
pub(crate) fn axpy_f64(a: f64, x: &[f64], y: &mut [f64]) {
    dispatch_avx512!(axpy_f64(a, x, y), axpy_f64)
}

#[inline]
pub(crate) fn axpy_f32(a: f32, x: &[f32], y: &mut [f32]) {
    dispatch_avx512!(axpy_f32(a, x, y), axpy_f32)
}

#[inline]
pub(crate) fn axpby_f64(a: f64, x: &[f64], b: f64, y: &[f64], dst: &mut [f64]) {
    dispatch_avx512!(axpby_f64(a, x, b, y, dst), axpby_f64)
}

#[inline]
pub(crate) fn axpby_f32(a: f32, x: &[f32], b: f32, y: &[f32], dst: &mut [f32]) {
    dispatch_avx512!(axpby_f32(a, x, b, y, dst), axpby_f32)
}

#[inline]
pub(crate) fn fma_f64(a: &[f64], b: &[f64], c: &[f64], dst: &mut [f64]) {
    dispatch_avx512!(fma_f64(a, b, c, dst), fma_f64)
}

#[inline]
pub(crate) fn fma_f32(a: &[f32], b: &[f32], c: &[f32], dst: &mut [f32]) {
    dispatch_avx512!(fma_f32(a, b, c, dst), fma_f32)
}

#[inline]
pub(crate) fn abs_f64(src: &[f64], dst: &mut [f64]) {
    dispatch_avx512!(abs_f64(src, dst), abs_f64)
}

#[inline]
pub(crate) fn abs_f32(src: &[f32], dst: &mut [f32]) {
    dispatch_avx512!(abs_f32(src, dst), abs_f32)
}

#[inline]
pub(crate) fn clamp_f64(src: &[f64], dst: &mut [f64], lo: f64, hi: f64) {
    dispatch!(clamp_f64(src, dst, lo, hi), clamp_f64)
}

#[inline]
pub(crate) fn clamp_f32(src: &[f32], dst: &mut [f32], lo: f32, hi: f32) {
    dispatch!(clamp_f32(src, dst, lo, hi), clamp_f32)
}

#[inline]
pub(crate) fn prefix_sum_f64(src: &[f64], dst: &mut [f64]) {
    portable::prefix_sum_f64(src, dst);
}

#[inline]
pub(crate) fn prefix_sum_f32(src: &[f32], dst: &mut [f32]) {
    portable::prefix_sum_f32(src, dst);
}

#[inline]
pub(crate) fn all_finite_f64(values: &[f64]) -> bool {
    dispatch_avx512!(all_finite_f64(values), all_finite_f64)
}

#[inline]
pub(crate) fn all_finite_f32(values: &[f32]) -> bool {
    dispatch_avx512!(all_finite_f32(values), all_finite_f32)
}

#[inline]
pub(crate) fn min_max_f64(values: &[f64]) -> Option<(f64, f64)> {
    dispatch!(min_max_f64(values), min_max_f64)
}

#[inline]
pub(crate) fn min_max_f32(values: &[f32]) -> Option<(f32, f32)> {
    dispatch!(min_max_f32(values), min_max_f32)
}

#[inline]
pub(crate) fn max_abs_f64(values: &[f64]) -> Option<f64> {
    dispatch!(max_abs_f64(values), max_abs_f64)
}

#[inline]
pub(crate) fn max_abs_f32(values: &[f32]) -> Option<f32> {
    dispatch!(max_abs_f32(values), max_abs_f32)
}

#[inline]
pub(crate) fn sum_blocked_neumaier_f64(values: &[f64]) -> f64 {
    dispatch!(sum_blocked_neumaier_f64(values), sum_blocked_neumaier_f64)
}

#[inline]
pub(crate) fn sum_blocked_neumaier_f32(values: &[f32]) -> f32 {
    dispatch!(sum_blocked_neumaier_f32(values), sum_blocked_neumaier_f32)
}

#[inline]
pub(crate) fn sum_abs_f64(values: &[f64]) -> f64 {
    dispatch!(sum_abs_f64(values), sum_abs_f64)
}

#[inline]
pub(crate) fn sum_abs_f32(values: &[f32]) -> f32 {
    dispatch!(sum_abs_f32(values), sum_abs_f32)
}

#[inline]
pub(crate) fn dot_blocked_neumaier_f64(left: &[f64], right: &[f64]) -> f64 {
    dispatch!(
        dot_blocked_neumaier_f64(left, right),
        dot_blocked_neumaier_f64
    )
}

#[inline]
pub(crate) fn dot_blocked_neumaier_f32(left: &[f32], right: &[f32]) -> f32 {
    dispatch!(
        dot_blocked_neumaier_f32(left, right),
        dot_blocked_neumaier_f32
    )
}

#[inline]
pub(crate) fn norm_l2_f64(values: &[f64]) -> f64 {
    dispatch!(norm_l2_f64(values), norm_l2_f64)
}

#[inline]
pub(crate) fn norm_l2_f32(values: &[f32]) -> f32 {
    dispatch!(norm_l2_f32(values), norm_l2_f32)
}

mod avx512 {
    use super::*;

    #[target_feature(enable = "avx512f,avx2,fma")]
    #[inline]
    unsafe fn transform_f64(
        src: &[[f64; 8]],
        dst: &mut [[f64; 8]],
        op: impl Fn(__m512d) -> __m512d,
    ) {
        for (input, output) in src.iter().zip(dst) {
            // SAFETY: Each chunk holds 8 contiguous `f64` elements for one 512-bit load/store.
            unsafe {
                let v = _mm512_loadu_pd(input.as_ptr());
                _mm512_storeu_pd(output.as_mut_ptr(), op(v));
            }
        }
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    #[inline]
    unsafe fn transform_f32_wide(
        src: &[[f32; 8]],
        dst: &mut [[f32; 8]],
        op: impl Fn(__m512d) -> __m512d,
    ) {
        for (input, output) in src.iter().zip(dst) {
            // SAFETY: Each chunk holds 8 `f32` elements widened to `f64x8` and narrowed back.
            unsafe {
                let v = _mm512_cvtps_pd(_mm256_loadu_ps(input.as_ptr()));
                _mm256_storeu_ps(output.as_mut_ptr(), _mm512_cvtpd_ps(op(v)));
            }
        }
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    pub(super) unsafe fn linear_scale_f64(src: &[f64], dst: &mut [f64], scale: f64, divide: bool) {
        assert_eq!(src.len(), dst.len());
        let (src, src_rem) = src.as_chunks::<8>();
        let (dst, dst_rem) = dst.as_chunks_mut::<8>();
        // SAFETY: caller guarantees AVX-512F + AVX2 + FMA target features.
        unsafe {
            let factor = _mm512_set1_pd(scale);
            if divide {
                transform_f64(src, dst, |x| _mm512_div_pd(x, factor));
            } else {
                transform_f64(src, dst, |x| _mm512_mul_pd(x, factor));
            }
            avx2::linear_scale_f64(src_rem, dst_rem, scale, divide);
        }
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    pub(super) unsafe fn linear_scale_f32(src: &[f32], dst: &mut [f32], scale: f64, divide: bool) {
        assert_eq!(src.len(), dst.len());
        let (src, src_rem) = src.as_chunks::<8>();
        let (dst, dst_rem) = dst.as_chunks_mut::<8>();
        // SAFETY: caller guarantees AVX-512F + AVX2 + FMA target features.
        unsafe {
            let factor = _mm512_set1_pd(scale);
            if divide {
                transform_f32_wide(src, dst, |x| _mm512_div_pd(x, factor));
            } else {
                transform_f32_wide(src, dst, |x| _mm512_mul_pd(x, factor));
            }
            avx2::linear_scale_f32(src_rem, dst_rem, scale, divide);
        }
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    pub(super) unsafe fn affine_f64(
        src: &[f64],
        dst: &mut [f64],
        scale: f64,
        offset: f64,
        inverse: bool,
    ) {
        assert_eq!(src.len(), dst.len());
        let (src, src_rem) = src.as_chunks::<8>();
        let (dst, dst_rem) = dst.as_chunks_mut::<8>();
        // SAFETY: caller guarantees AVX-512F + AVX2 + FMA target features.
        unsafe {
            let factor = _mm512_set1_pd(scale);
            let shift = _mm512_set1_pd(offset);
            if inverse {
                if scale == 1.0 {
                    transform_f64(src, dst, |x| _mm512_sub_pd(x, shift));
                } else {
                    transform_f64(src, dst, |x| _mm512_div_pd(_mm512_sub_pd(x, shift), factor));
                }
            } else if scale == 1.0 {
                transform_f64(src, dst, |x| _mm512_add_pd(x, shift));
            } else {
                transform_f64(src, dst, |x| _mm512_add_pd(_mm512_mul_pd(x, factor), shift));
            }
            avx2::affine_f64(src_rem, dst_rem, scale, offset, inverse);
        }
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    pub(super) unsafe fn affine_f32(
        src: &[f32],
        dst: &mut [f32],
        scale: f64,
        offset: f64,
        inverse: bool,
    ) {
        assert_eq!(src.len(), dst.len());
        let (src, src_rem) = src.as_chunks::<8>();
        let (dst, dst_rem) = dst.as_chunks_mut::<8>();
        // SAFETY: caller guarantees AVX-512F + AVX2 + FMA target features.
        unsafe {
            let factor = _mm512_set1_pd(scale);
            let shift = _mm512_set1_pd(offset);
            if inverse {
                if scale == 1.0 {
                    transform_f32_wide(src, dst, |x| _mm512_sub_pd(x, shift));
                } else {
                    transform_f32_wide(src, dst, |x| {
                        _mm512_div_pd(_mm512_sub_pd(x, shift), factor)
                    });
                }
            } else if scale == 1.0 {
                transform_f32_wide(src, dst, |x| _mm512_add_pd(x, shift));
            } else {
                transform_f32_wide(src, dst, |x| _mm512_add_pd(_mm512_mul_pd(x, factor), shift));
            }
            avx2::affine_f32(src_rem, dst_rem, scale, offset, inverse);
        }
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    pub(super) unsafe fn axpy_f64(a: f64, x: &[f64], y: &mut [f64]) {
        assert_eq!(x.len(), y.len());
        let (x_chunks, x_rem) = x.as_chunks::<8>();
        let (y_chunks, y_rem) = y.as_chunks_mut::<8>();
        // SAFETY: caller guarantees AVX-512F + AVX2 + FMA target features.
        unsafe {
            let va = _mm512_set1_pd(a);
            for (xc, yc) in x_chunks.iter().zip(y_chunks) {
                let vx = _mm512_loadu_pd(xc.as_ptr());
                let vy = _mm512_loadu_pd(yc.as_ptr());
                _mm512_storeu_pd(yc.as_mut_ptr(), _mm512_add_pd(_mm512_mul_pd(va, vx), vy));
            }
            avx2::axpy_f64(a, x_rem, y_rem);
        }
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    pub(super) unsafe fn axpy_f32(a: f32, x: &[f32], y: &mut [f32]) {
        assert_eq!(x.len(), y.len());
        let (x_chunks, x_rem) = x.as_chunks::<16>();
        let (y_chunks, y_rem) = y.as_chunks_mut::<16>();
        // SAFETY: caller guarantees AVX-512F + AVX2 + FMA target features.
        unsafe {
            let va = _mm512_set1_ps(a);
            for (xc, yc) in x_chunks.iter().zip(y_chunks) {
                let vx = _mm512_loadu_ps(xc.as_ptr());
                let vy = _mm512_loadu_ps(yc.as_ptr());
                _mm512_storeu_ps(yc.as_mut_ptr(), _mm512_add_ps(_mm512_mul_ps(va, vx), vy));
            }
            avx2::axpy_f32(a, x_rem, y_rem);
        }
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    pub(super) unsafe fn axpby_f64(a: f64, x: &[f64], b: f64, y: &[f64], dst: &mut [f64]) {
        assert_eq!(x.len(), y.len());
        assert_eq!(x.len(), dst.len());
        let (x_chunks, x_rem) = x.as_chunks::<8>();
        let (y_chunks, y_rem) = y.as_chunks::<8>();
        let (d_chunks, d_rem) = dst.as_chunks_mut::<8>();
        // SAFETY: caller guarantees AVX-512F + AVX2 + FMA target features.
        unsafe {
            let va = _mm512_set1_pd(a);
            let vb = _mm512_set1_pd(b);
            for ((xc, yc), dc) in x_chunks.iter().zip(y_chunks).zip(d_chunks) {
                let vx = _mm512_loadu_pd(xc.as_ptr());
                let vy = _mm512_loadu_pd(yc.as_ptr());
                _mm512_storeu_pd(
                    dc.as_mut_ptr(),
                    _mm512_add_pd(_mm512_mul_pd(va, vx), _mm512_mul_pd(vb, vy)),
                );
            }
            avx2::axpby_f64(a, x_rem, b, y_rem, d_rem);
        }
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    pub(super) unsafe fn axpby_f32(a: f32, x: &[f32], b: f32, y: &[f32], dst: &mut [f32]) {
        assert_eq!(x.len(), y.len());
        assert_eq!(x.len(), dst.len());
        let (x_chunks, x_rem) = x.as_chunks::<16>();
        let (y_chunks, y_rem) = y.as_chunks::<16>();
        let (d_chunks, d_rem) = dst.as_chunks_mut::<16>();
        // SAFETY: caller guarantees AVX-512F + AVX2 + FMA target features.
        unsafe {
            let va = _mm512_set1_ps(a);
            let vb = _mm512_set1_ps(b);
            for ((xc, yc), dc) in x_chunks.iter().zip(y_chunks).zip(d_chunks) {
                let vx = _mm512_loadu_ps(xc.as_ptr());
                let vy = _mm512_loadu_ps(yc.as_ptr());
                _mm512_storeu_ps(
                    dc.as_mut_ptr(),
                    _mm512_add_ps(_mm512_mul_ps(va, vx), _mm512_mul_ps(vb, vy)),
                );
            }
            avx2::axpby_f32(a, x_rem, b, y_rem, d_rem);
        }
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    pub(super) unsafe fn fma_f64(a: &[f64], b: &[f64], c: &[f64], dst: &mut [f64]) {
        assert_eq!(a.len(), b.len());
        assert_eq!(a.len(), c.len());
        assert_eq!(a.len(), dst.len());
        let (a_chunks, a_rem) = a.as_chunks::<8>();
        let (b_chunks, b_rem) = b.as_chunks::<8>();
        let (c_chunks, c_rem) = c.as_chunks::<8>();
        let (d_chunks, d_rem) = dst.as_chunks_mut::<8>();
        // SAFETY: caller guarantees AVX-512F + AVX2 + FMA target features.
        unsafe {
            for (((ac, bc), cc), dc) in a_chunks.iter().zip(b_chunks).zip(c_chunks).zip(d_chunks) {
                let r = _mm512_fmadd_pd(
                    _mm512_loadu_pd(ac.as_ptr()),
                    _mm512_loadu_pd(bc.as_ptr()),
                    _mm512_loadu_pd(cc.as_ptr()),
                );
                _mm512_storeu_pd(dc.as_mut_ptr(), r);
            }
            avx2::fma_f64(a_rem, b_rem, c_rem, d_rem);
        }
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    pub(super) unsafe fn fma_f32(a: &[f32], b: &[f32], c: &[f32], dst: &mut [f32]) {
        assert_eq!(a.len(), b.len());
        assert_eq!(a.len(), c.len());
        assert_eq!(a.len(), dst.len());
        let (a_chunks, a_rem) = a.as_chunks::<16>();
        let (b_chunks, b_rem) = b.as_chunks::<16>();
        let (c_chunks, c_rem) = c.as_chunks::<16>();
        let (d_chunks, d_rem) = dst.as_chunks_mut::<16>();
        // SAFETY: caller guarantees AVX-512F + AVX2 + FMA target features.
        unsafe {
            for (((ac, bc), cc), dc) in a_chunks.iter().zip(b_chunks).zip(c_chunks).zip(d_chunks) {
                let r = _mm512_fmadd_ps(
                    _mm512_loadu_ps(ac.as_ptr()),
                    _mm512_loadu_ps(bc.as_ptr()),
                    _mm512_loadu_ps(cc.as_ptr()),
                );
                _mm512_storeu_ps(dc.as_mut_ptr(), r);
            }
            avx2::fma_f32(a_rem, b_rem, c_rem, d_rem);
        }
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    pub(super) unsafe fn abs_f64(src: &[f64], dst: &mut [f64]) {
        assert_eq!(src.len(), dst.len());
        let (src_chunks, src_rem) = src.as_chunks::<8>();
        let (dst_chunks, dst_rem) = dst.as_chunks_mut::<8>();
        // SAFETY: caller guarantees AVX-512F + AVX2 + FMA target features; clearing the IEEE-754
        // sign bit via integer AND matches `portable::abs_f64` bit-for-bit including `-0.0` & NaN.
        unsafe {
            let abs_mask = _mm512_set1_epi64(0x7FFF_FFFF_FFFF_FFFF_u64 as i64);
            for (input, output) in src_chunks.iter().zip(dst_chunks) {
                let bits = _mm512_castpd_si512(_mm512_loadu_pd(input.as_ptr()));
                _mm512_storeu_pd(
                    output.as_mut_ptr(),
                    _mm512_castsi512_pd(_mm512_and_si512(bits, abs_mask)),
                );
            }
            avx2::abs_f64(src_rem, dst_rem);
        }
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    pub(super) unsafe fn abs_f32(src: &[f32], dst: &mut [f32]) {
        assert_eq!(src.len(), dst.len());
        let (src_chunks, src_rem) = src.as_chunks::<16>();
        let (dst_chunks, dst_rem) = dst.as_chunks_mut::<16>();
        // SAFETY: caller guarantees AVX-512F + AVX2 + FMA target features.
        unsafe {
            let abs_mask = _mm512_set1_epi32(0x7FFF_FFFF_u32 as i32);
            for (input, output) in src_chunks.iter().zip(dst_chunks) {
                let bits = _mm512_castps_si512(_mm512_loadu_ps(input.as_ptr()));
                _mm512_storeu_ps(
                    output.as_mut_ptr(),
                    _mm512_castsi512_ps(_mm512_and_si512(bits, abs_mask)),
                );
            }
            avx2::abs_f32(src_rem, dst_rem);
        }
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    pub(super) unsafe fn all_finite_f64(values: &[f64]) -> bool {
        let (chunks, rem) = values.as_chunks::<8>();
        // SAFETY: caller guarantees AVX-512F + AVX2 + FMA; exponent-all-ones test is exact.
        unsafe {
            let exp_mask = _mm512_set1_epi64(F64_EXP_MASK as i64);
            for chunk in chunks {
                let bits = _mm512_castpd_si512(_mm512_loadu_pd(chunk.as_ptr()));
                if _mm512_cmpeq_epi64_mask(_mm512_and_si512(bits, exp_mask), exp_mask) != 0 {
                    return false;
                }
            }
            avx2::all_finite_f64(rem)
        }
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    pub(super) unsafe fn all_finite_f32(values: &[f32]) -> bool {
        let (chunks, rem) = values.as_chunks::<16>();
        // SAFETY: caller guarantees AVX-512F + AVX2 + FMA; exponent-all-ones test is exact.
        unsafe {
            let exp_mask = _mm512_set1_epi32(F32_EXP_MASK as i32);
            for chunk in chunks {
                let bits = _mm512_castps_si512(_mm512_loadu_ps(chunk.as_ptr()));
                if _mm512_cmpeq_epi32_mask(_mm512_and_si512(bits, exp_mask), exp_mask) != 0 {
                    return false;
                }
            }
            avx2::all_finite_f32(rem)
        }
    }
}

mod avx2 {
    use super::*;

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn transform_f64(
        src: &[[f64; 4]],
        dst: &mut [[f64; 4]],
        op: impl Fn(__m256d) -> __m256d,
    ) {
        for (input, output) in src.iter().zip(dst) {
            // SAFETY: Each chunk holds 4 `f64` elements for one unaligned 256-bit load/store.
            unsafe {
                let v = _mm256_loadu_pd(input.as_ptr());
                _mm256_storeu_pd(output.as_mut_ptr(), op(v));
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn transform_f32_wide(
        src: &[[f32; 4]],
        dst: &mut [[f32; 4]],
        op: impl Fn(__m256d) -> __m256d,
    ) {
        for (input, output) in src.iter().zip(dst) {
            // SAFETY: Each chunk holds 4 `f32` elements; widen to `f64x4` and narrow back.
            unsafe {
                let v = _mm256_cvtps_pd(_mm_loadu_ps(input.as_ptr()));
                _mm_storeu_ps(output.as_mut_ptr(), _mm256_cvtpd_ps(op(v)));
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn linear_scale_f64(src: &[f64], dst: &mut [f64], scale: f64, divide: bool) {
        assert_eq!(src.len(), dst.len());

        let (src, src_rem) = src.as_chunks::<4>();
        let (dst, dst_rem) = dst.as_chunks_mut::<4>();

        // SAFETY: caller guarantees AVX2 + FMA target features.
        unsafe {
            let factor = _mm256_set1_pd(scale);

            if divide {
                transform_f64(src, dst, |x| _mm256_div_pd(x, factor));
            } else {
                transform_f64(src, dst, |x| _mm256_mul_pd(x, factor));
            }
        }

        portable::linear_scale_f64(src_rem, dst_rem, scale, divide);
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn linear_scale_f32(src: &[f32], dst: &mut [f32], scale: f64, divide: bool) {
        assert_eq!(src.len(), dst.len());

        let (src, src_rem) = src.as_chunks::<4>();
        let (dst, dst_rem) = dst.as_chunks_mut::<4>();

        // SAFETY: caller guarantees AVX2 + FMA target features.
        unsafe {
            let factor = _mm256_set1_pd(scale);

            if divide {
                transform_f32_wide(src, dst, |x| _mm256_div_pd(x, factor));
            } else {
                transform_f32_wide(src, dst, |x| _mm256_mul_pd(x, factor));
            }
        }

        portable::linear_scale_f32(src_rem, dst_rem, scale, divide);
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn affine_f64(
        src: &[f64],
        dst: &mut [f64],
        scale: f64,
        offset: f64,
        inverse: bool,
    ) {
        assert_eq!(src.len(), dst.len());

        let (src, src_rem) = src.as_chunks::<4>();
        let (dst, dst_rem) = dst.as_chunks_mut::<4>();

        // SAFETY: caller guarantees AVX2 + FMA target features.
        unsafe {
            let factor = _mm256_set1_pd(scale);
            let shift = _mm256_set1_pd(offset);

            if inverse {
                if scale == 1.0 {
                    transform_f64(src, dst, |x| _mm256_sub_pd(x, shift));
                } else {
                    transform_f64(src, dst, |x| _mm256_div_pd(_mm256_sub_pd(x, shift), factor));
                }
            } else if scale == 1.0 {
                transform_f64(src, dst, |x| _mm256_add_pd(x, shift));
            } else {
                transform_f64(src, dst, |x| _mm256_add_pd(_mm256_mul_pd(x, factor), shift));
            }
        }

        portable::affine_f64(src_rem, dst_rem, scale, offset, inverse);
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn affine_f32(
        src: &[f32],
        dst: &mut [f32],
        scale: f64,
        offset: f64,
        inverse: bool,
    ) {
        assert_eq!(src.len(), dst.len());

        let (src, src_rem) = src.as_chunks::<4>();
        let (dst, dst_rem) = dst.as_chunks_mut::<4>();

        // SAFETY: caller guarantees AVX2 + FMA target features.
        unsafe {
            let factor = _mm256_set1_pd(scale);
            let shift = _mm256_set1_pd(offset);

            if inverse {
                if scale == 1.0 {
                    transform_f32_wide(src, dst, |x| _mm256_sub_pd(x, shift));
                } else {
                    transform_f32_wide(src, dst, |x| {
                        _mm256_div_pd(_mm256_sub_pd(x, shift), factor)
                    });
                }
            } else if scale == 1.0 {
                transform_f32_wide(src, dst, |x| _mm256_add_pd(x, shift));
            } else {
                transform_f32_wide(src, dst, |x| _mm256_add_pd(_mm256_mul_pd(x, factor), shift));
            }
        }

        portable::affine_f32(src_rem, dst_rem, scale, offset, inverse);
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn axpy_f64(a: f64, x: &[f64], y: &mut [f64]) {
        assert_eq!(x.len(), y.len());

        let (x_chunks, x_rem) = x.as_chunks::<4>();
        let (y_chunks, y_rem) = y.as_chunks_mut::<4>();

        // SAFETY: caller guarantees AVX2 + FMA target features; each chunk holds 4 elements.
        unsafe {
            let va = _mm256_set1_pd(a);

            for (xc, yc) in x_chunks.iter().zip(y_chunks) {
                let vx = _mm256_loadu_pd(xc.as_ptr());
                let vy = _mm256_loadu_pd(yc.as_ptr());

                _mm256_storeu_pd(yc.as_mut_ptr(), _mm256_add_pd(_mm256_mul_pd(va, vx), vy));
            }
        }

        portable::axpy_f64(a, x_rem, y_rem);
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn axpy_f32(a: f32, x: &[f32], y: &mut [f32]) {
        assert_eq!(x.len(), y.len());

        let (x_chunks, x_rem) = x.as_chunks::<4>();
        let (y_chunks, y_rem) = y.as_chunks_mut::<4>();

        // SAFETY: caller guarantees AVX2 + FMA target features; each chunk holds 4 elements.
        unsafe {
            let va = _mm_set1_ps(a);

            for (xc, yc) in x_chunks.iter().zip(y_chunks) {
                let vx = _mm_loadu_ps(xc.as_ptr());
                let vy = _mm_loadu_ps(yc.as_ptr());

                _mm_storeu_ps(yc.as_mut_ptr(), _mm_add_ps(_mm_mul_ps(va, vx), vy));
            }
        }

        portable::axpy_f32(a, x_rem, y_rem);
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn axpby_f64(a: f64, x: &[f64], b: f64, y: &[f64], dst: &mut [f64]) {
        assert_eq!(x.len(), y.len());
        assert_eq!(x.len(), dst.len());

        let (x_chunks, x_rem) = x.as_chunks::<4>();
        let (y_chunks, y_rem) = y.as_chunks::<4>();
        let (d_chunks, d_rem) = dst.as_chunks_mut::<4>();

        // SAFETY: caller guarantees AVX2 + FMA target features; each chunk holds 4 elements.
        unsafe {
            let va = _mm256_set1_pd(a);
            let vb = _mm256_set1_pd(b);

            for ((xc, yc), dc) in x_chunks.iter().zip(y_chunks).zip(d_chunks) {
                let vx = _mm256_loadu_pd(xc.as_ptr());
                let vy = _mm256_loadu_pd(yc.as_ptr());

                _mm256_storeu_pd(
                    dc.as_mut_ptr(),
                    _mm256_add_pd(_mm256_mul_pd(va, vx), _mm256_mul_pd(vb, vy)),
                );
            }
        }

        portable::axpby_f64(a, x_rem, b, y_rem, d_rem);
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn axpby_f32(a: f32, x: &[f32], b: f32, y: &[f32], dst: &mut [f32]) {
        assert_eq!(x.len(), y.len());
        assert_eq!(x.len(), dst.len());

        let (x_chunks, x_rem) = x.as_chunks::<4>();
        let (y_chunks, y_rem) = y.as_chunks::<4>();
        let (d_chunks, d_rem) = dst.as_chunks_mut::<4>();

        // SAFETY: caller guarantees AVX2 + FMA target features; each chunk holds 4 elements.
        unsafe {
            let va = _mm_set1_ps(a);
            let vb = _mm_set1_ps(b);

            for ((xc, yc), dc) in x_chunks.iter().zip(y_chunks).zip(d_chunks) {
                let vx = _mm_loadu_ps(xc.as_ptr());
                let vy = _mm_loadu_ps(yc.as_ptr());

                _mm_storeu_ps(
                    dc.as_mut_ptr(),
                    _mm_add_ps(_mm_mul_ps(va, vx), _mm_mul_ps(vb, vy)),
                );
            }
        }

        portable::axpby_f32(a, x_rem, b, y_rem, d_rem);
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn fma_f64(a: &[f64], b: &[f64], c: &[f64], dst: &mut [f64]) {
        assert_eq!(a.len(), b.len());
        assert_eq!(a.len(), c.len());
        assert_eq!(a.len(), dst.len());

        let (a_chunks, a_rem) = a.as_chunks::<4>();
        let (b_chunks, b_rem) = b.as_chunks::<4>();
        let (c_chunks, c_rem) = c.as_chunks::<4>();
        let (d_chunks, d_rem) = dst.as_chunks_mut::<4>();

        // SAFETY: caller guarantees AVX2 + FMA target features (`_mm256_fmadd_pd`).
        unsafe {
            for (((ac, bc), cc), dc) in a_chunks.iter().zip(b_chunks).zip(c_chunks).zip(d_chunks) {
                let r = _mm256_fmadd_pd(
                    _mm256_loadu_pd(ac.as_ptr()),
                    _mm256_loadu_pd(bc.as_ptr()),
                    _mm256_loadu_pd(cc.as_ptr()),
                );

                _mm256_storeu_pd(dc.as_mut_ptr(), r);
            }
        }

        portable::fma_f64(a_rem, b_rem, c_rem, d_rem);
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn fma_f32(a: &[f32], b: &[f32], c: &[f32], dst: &mut [f32]) {
        assert_eq!(a.len(), b.len());
        assert_eq!(a.len(), c.len());
        assert_eq!(a.len(), dst.len());

        let (a_chunks, a_rem) = a.as_chunks::<4>();
        let (b_chunks, b_rem) = b.as_chunks::<4>();
        let (c_chunks, c_rem) = c.as_chunks::<4>();
        let (d_chunks, d_rem) = dst.as_chunks_mut::<4>();

        // SAFETY: caller guarantees AVX2 + FMA target features (`_mm_fmadd_ps`).
        unsafe {
            for (((ac, bc), cc), dc) in a_chunks.iter().zip(b_chunks).zip(c_chunks).zip(d_chunks) {
                let r = _mm_fmadd_ps(
                    _mm_loadu_ps(ac.as_ptr()),
                    _mm_loadu_ps(bc.as_ptr()),
                    _mm_loadu_ps(cc.as_ptr()),
                );

                _mm_storeu_ps(dc.as_mut_ptr(), r);
            }
        }

        portable::fma_f32(a_rem, b_rem, c_rem, d_rem);
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn abs_f64(src: &[f64], dst: &mut [f64]) {
        assert_eq!(src.len(), dst.len());

        let (src_chunks, src_rem) = src.as_chunks::<4>();
        let (dst_chunks, dst_rem) = dst.as_chunks_mut::<4>();

        // SAFETY: caller guarantees AVX2 + FMA target features.
        unsafe {
            let sign_mask = _mm256_set1_pd(-0.0);
            transform_f64(src_chunks, dst_chunks, |x| _mm256_andnot_pd(sign_mask, x));
        }

        portable::abs_f64(src_rem, dst_rem);
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn abs_f32(src: &[f32], dst: &mut [f32]) {
        assert_eq!(src.len(), dst.len());

        let (src_chunks, src_rem) = src.as_chunks::<4>();
        let (dst_chunks, dst_rem) = dst.as_chunks_mut::<4>();

        // SAFETY: caller guarantees AVX2 + FMA target features.
        unsafe {
            let sign_mask = _mm_set1_ps(-0.0);

            for (input, output) in src_chunks.iter().zip(dst_chunks) {
                let v = _mm_loadu_ps(input.as_ptr());
                _mm_storeu_ps(output.as_mut_ptr(), _mm_andnot_ps(sign_mask, v));
            }
        }

        portable::abs_f32(src_rem, dst_rem);
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn clamp_f64(src: &[f64], dst: &mut [f64], lo: f64, hi: f64) {
        assert_eq!(src.len(), dst.len());

        let (src_chunks, src_rem) = src.as_chunks::<4>();
        let (dst_chunks, dst_rem) = dst.as_chunks_mut::<4>();

        // SAFETY: ordered comparisons return false for NaN, matching `portable::clamp_f64`.
        unsafe {
            let vlo = _mm256_set1_pd(lo);
            let vhi = _mm256_set1_pd(hi);

            transform_f64(src_chunks, dst_chunks, |x| {
                let lt = _mm256_cmp_pd::<_CMP_LT_OQ>(x, vlo);
                let gt = _mm256_cmp_pd::<_CMP_GT_OQ>(x, vhi);
                _mm256_blendv_pd(_mm256_blendv_pd(x, vlo, lt), vhi, gt)
            });
        }

        portable::clamp_f64(src_rem, dst_rem, lo, hi);
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn clamp_f32(src: &[f32], dst: &mut [f32], lo: f32, hi: f32) {
        assert_eq!(src.len(), dst.len());

        let (src_chunks, src_rem) = src.as_chunks::<4>();
        let (dst_chunks, dst_rem) = dst.as_chunks_mut::<4>();

        // SAFETY: ordered comparisons return false for NaN, matching `portable::clamp_f32`.
        unsafe {
            let vlo = _mm_set1_ps(lo);
            let vhi = _mm_set1_ps(hi);

            for (input, output) in src_chunks.iter().zip(dst_chunks) {
                let x = _mm_loadu_ps(input.as_ptr());
                let lt = _mm_cmp_ps::<_CMP_LT_OQ>(x, vlo);
                let gt = _mm_cmp_ps::<_CMP_GT_OQ>(x, vhi);

                _mm_storeu_ps(
                    output.as_mut_ptr(),
                    _mm_blendv_ps(_mm_blendv_ps(x, vlo, lt), vhi, gt),
                );
            }
        }

        portable::clamp_f32(src_rem, dst_rem, lo, hi);
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn all_finite_f64(values: &[f64]) -> bool {
        let (chunks, rem) = values.as_chunks::<4>();

        // SAFETY: integer mask on raw 64-bit IEEE patterns avoids FP flags/FTZ.
        unsafe {
            let mask = _mm256_set1_epi64x(F64_EXP_MASK as i64);

            for chunk in chunks {
                let bits = _mm256_castpd_si256(_mm256_loadu_pd(chunk.as_ptr()));
                let bad = _mm256_cmpeq_epi64(_mm256_and_si256(bits, mask), mask);

                if _mm256_movemask_epi8(bad) != 0 {
                    return false;
                }
            }
        }

        portable::all_finite_f64(rem)
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn all_finite_f32(values: &[f32]) -> bool {
        let (chunks, rem) = values.as_chunks::<4>();

        // SAFETY: integer mask on raw 32-bit IEEE patterns avoids FP flags/FTZ.
        unsafe {
            let mask = _mm_set1_epi32(F32_EXP_MASK as i32);

            for chunk in chunks {
                let bits = _mm_castps_si128(_mm_loadu_ps(chunk.as_ptr()));
                let bad = _mm_cmpeq_epi32(_mm_and_si128(bits, mask), mask);

                if _mm_movemask_epi8(bad) != 0 {
                    return false;
                }
            }
        }

        portable::all_finite_f32(rem)
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn min_num_pd(a: __m256d, b: __m256d, zero: __m256d) -> __m256d {
        let a_nan = _mm256_cmp_pd::<_CMP_UNORD_Q>(a, a);
        let b_nan = _mm256_cmp_pd::<_CMP_UNORD_Q>(b, b);
        let a_lt_b = _mm256_cmp_pd::<_CMP_LT_OQ>(a, b);
        let both_zero = _mm256_and_pd(
            _mm256_cmp_pd::<_CMP_EQ_OQ>(a, zero),
            _mm256_cmp_pd::<_CMP_EQ_OQ>(b, zero),
        );
        let ord = _mm256_blendv_pd(b, a, a_lt_b);
        let res = _mm256_blendv_pd(ord, _mm256_or_pd(a, b), both_zero);
        let res = _mm256_blendv_pd(res, b, a_nan);

        _mm256_blendv_pd(res, a, b_nan)
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn max_num_pd(a: __m256d, b: __m256d, zero: __m256d) -> __m256d {
        let a_nan = _mm256_cmp_pd::<_CMP_UNORD_Q>(a, a);
        let b_nan = _mm256_cmp_pd::<_CMP_UNORD_Q>(b, b);
        let a_gt_b = _mm256_cmp_pd::<_CMP_GT_OQ>(a, b);
        let both_zero = _mm256_and_pd(
            _mm256_cmp_pd::<_CMP_EQ_OQ>(a, zero),
            _mm256_cmp_pd::<_CMP_EQ_OQ>(b, zero),
        );
        let ord = _mm256_blendv_pd(b, a, a_gt_b);
        let res = _mm256_blendv_pd(ord, _mm256_and_pd(a, b), both_zero);
        let res = _mm256_blendv_pd(res, b, a_nan);

        _mm256_blendv_pd(res, a, b_nan)
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn min_num_ps(a: __m128, b: __m128, zero: __m128) -> __m128 {
        let a_nan = _mm_cmp_ps::<_CMP_UNORD_Q>(a, a);
        let b_nan = _mm_cmp_ps::<_CMP_UNORD_Q>(b, b);
        let a_lt_b = _mm_cmp_ps::<_CMP_LT_OQ>(a, b);
        let both_zero = _mm_and_ps(
            _mm_cmp_ps::<_CMP_EQ_OQ>(a, zero),
            _mm_cmp_ps::<_CMP_EQ_OQ>(b, zero),
        );
        let ord = _mm_blendv_ps(b, a, a_lt_b);
        let res = _mm_blendv_ps(ord, _mm_or_ps(a, b), both_zero);
        let res = _mm_blendv_ps(res, b, a_nan);

        _mm_blendv_ps(res, a, b_nan)
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn max_num_ps(a: __m128, b: __m128, zero: __m128) -> __m128 {
        let a_nan = _mm_cmp_ps::<_CMP_UNORD_Q>(a, a);
        let b_nan = _mm_cmp_ps::<_CMP_UNORD_Q>(b, b);
        let a_gt_b = _mm_cmp_ps::<_CMP_GT_OQ>(a, b);
        let both_zero = _mm_and_ps(
            _mm_cmp_ps::<_CMP_EQ_OQ>(a, zero),
            _mm_cmp_ps::<_CMP_EQ_OQ>(b, zero),
        );
        let ord = _mm_blendv_ps(b, a, a_gt_b);
        let res = _mm_blendv_ps(ord, _mm_and_ps(a, b), both_zero);
        let res = _mm_blendv_ps(res, b, a_nan);

        _mm_blendv_ps(res, a, b_nan)
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn min_max_f64(values: &[f64]) -> Option<(f64, f64)> {
        if values.is_empty() {
            return None;
        }

        let (chunks, rem) = values.as_chunks::<4>();
        let mut mins = [f64::NAN; 4];
        let mut maxs = [f64::NAN; 4];

        // SAFETY: caller guarantees AVX2 + FMA; each chunk holds 4 `f64` values.
        unsafe {
            let zero = _mm256_setzero_pd();
            let mut vmin = _mm256_set1_pd(f64::NAN);
            let mut vmax = _mm256_set1_pd(f64::NAN);

            for chunk in chunks {
                let x = _mm256_loadu_pd(chunk.as_ptr());
                vmin = min_num_pd(vmin, x, zero);
                vmax = max_num_pd(vmax, x, zero);
            }

            _mm256_storeu_pd(mins.as_mut_ptr(), vmin);
            _mm256_storeu_pd(maxs.as_mut_ptr(), vmax);
        }

        for (lane, &val) in rem.iter().enumerate() {
            mins[lane] = portable::min_num_f64(mins[lane], val);
            maxs[lane] = portable::max_num_f64(maxs[lane], val);
        }

        let min01 = portable::min_num_f64(mins[0], mins[1]);
        let min23 = portable::min_num_f64(mins[2], mins[3]);
        let max01 = portable::max_num_f64(maxs[0], maxs[1]);
        let max23 = portable::max_num_f64(maxs[2], maxs[3]);

        Some((
            portable::min_num_f64(min01, min23),
            portable::max_num_f64(max01, max23),
        ))
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn min_max_f32(values: &[f32]) -> Option<(f32, f32)> {
        if values.is_empty() {
            return None;
        }

        let (chunks, rem) = values.as_chunks::<4>();
        let mut mins = [f32::NAN; 4];
        let mut maxs = [f32::NAN; 4];

        // SAFETY: caller guarantees AVX2 + FMA; each chunk holds 4 `f32` values.
        unsafe {
            let zero = _mm_setzero_ps();
            let mut vmin = _mm_set1_ps(f32::NAN);
            let mut vmax = _mm_set1_ps(f32::NAN);

            for chunk in chunks {
                let x = _mm_loadu_ps(chunk.as_ptr());
                vmin = min_num_ps(vmin, x, zero);
                vmax = max_num_ps(vmax, x, zero);
            }

            _mm_storeu_ps(mins.as_mut_ptr(), vmin);
            _mm_storeu_ps(maxs.as_mut_ptr(), vmax);
        }

        for (lane, &val) in rem.iter().enumerate() {
            mins[lane] = portable::min_num_f32(mins[lane], val);
            maxs[lane] = portable::max_num_f32(maxs[lane], val);
        }

        let min01 = portable::min_num_f32(mins[0], mins[1]);
        let min23 = portable::min_num_f32(mins[2], mins[3]);
        let max01 = portable::max_num_f32(maxs[0], maxs[1]);
        let max23 = portable::max_num_f32(maxs[2], maxs[3]);

        Some((
            portable::min_num_f32(min01, min23),
            portable::max_num_f32(max01, max23),
        ))
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn max_abs_f64(values: &[f64]) -> Option<f64> {
        if values.is_empty() {
            return None;
        }

        let (chunks, rem) = values.as_chunks::<4>();
        let mut maxs = [f64::NAN; 4];

        // SAFETY: caller guarantees AVX2 + FMA; each chunk holds 4 `f64` values.
        unsafe {
            let zero = _mm256_setzero_pd();
            let sign_mask = _mm256_set1_pd(-0.0);
            let mut vmax = _mm256_set1_pd(f64::NAN);

            for chunk in chunks {
                let x = _mm256_andnot_pd(sign_mask, _mm256_loadu_pd(chunk.as_ptr()));
                vmax = max_num_pd(vmax, x, zero);
            }

            _mm256_storeu_pd(maxs.as_mut_ptr(), vmax);
        }

        for (lane, &val) in rem.iter().enumerate() {
            let a = f64::from_bits(val.to_bits() & !(1_u64 << 63));
            maxs[lane] = portable::max_num_f64(maxs[lane], a);
        }

        let max01 = portable::max_num_f64(maxs[0], maxs[1]);
        let max23 = portable::max_num_f64(maxs[2], maxs[3]);

        Some(portable::max_num_f64(max01, max23))
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn max_abs_f32(values: &[f32]) -> Option<f32> {
        if values.is_empty() {
            return None;
        }

        let (chunks, rem) = values.as_chunks::<4>();
        let mut maxs = [f32::NAN; 4];

        // SAFETY: caller guarantees AVX2 + FMA; each chunk holds 4 `f32` values.
        unsafe {
            let zero = _mm_setzero_ps();
            let sign_mask = _mm_set1_ps(-0.0);
            let mut vmax = _mm_set1_ps(f32::NAN);

            for chunk in chunks {
                let x = _mm_andnot_ps(sign_mask, _mm_loadu_ps(chunk.as_ptr()));
                vmax = max_num_ps(vmax, x, zero);
            }

            _mm_storeu_ps(maxs.as_mut_ptr(), vmax);
        }

        for (lane, &val) in rem.iter().enumerate() {
            let a = f32::from_bits(val.to_bits() & !(1_u32 << 31));
            maxs[lane] = portable::max_num_f32(maxs[lane], a);
        }

        let max01 = portable::max_num_f32(maxs[0], maxs[1]);
        let max23 = portable::max_num_f32(maxs[2], maxs[3]);

        Some(portable::max_num_f32(max01, max23))
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn neumaier_step_pd(
        sum: &mut __m256d,
        corr: &mut __m256d,
        val: __m256d,
        sign_mask: __m256d,
        max_finite: __m256d,
        zero: __m256d,
    ) {
        let next = _mm256_add_pd(*sum, val);
        let abs_sum = _mm256_andnot_pd(sign_mask, *sum);
        let abs_val = _mm256_andnot_pd(sign_mask, val);
        let sum_ge_val = _mm256_cmp_pd::<_CMP_GE_OQ>(abs_sum, abs_val);
        let big = _mm256_blendv_pd(val, *sum, sum_ge_val);
        let small = _mm256_blendv_pd(*sum, val, sum_ge_val);
        let err = _mm256_add_pd(_mm256_sub_pd(big, next), small);
        let abs_next = _mm256_andnot_pd(sign_mask, next);
        let is_finite = _mm256_cmp_pd::<_CMP_LE_OQ>(abs_next, max_finite);

        *corr = _mm256_blendv_pd(zero, _mm256_add_pd(*corr, err), is_finite);
        *sum = next;
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn neumaier_step_ps(
        sum: &mut __m128,
        corr: &mut __m128,
        val: __m128,
        sign_mask: __m128,
        max_finite: __m128,
        zero: __m128,
    ) {
        let next = _mm_add_ps(*sum, val);
        let abs_sum = _mm_andnot_ps(sign_mask, *sum);
        let abs_val = _mm_andnot_ps(sign_mask, val);
        let sum_ge_val = _mm_cmp_ps::<_CMP_GE_OQ>(abs_sum, abs_val);
        let big = _mm_blendv_ps(val, *sum, sum_ge_val);
        let small = _mm_blendv_ps(*sum, val, sum_ge_val);
        let err = _mm_add_ps(_mm_sub_ps(big, next), small);
        let abs_next = _mm_andnot_ps(sign_mask, next);
        let is_finite = _mm_cmp_ps::<_CMP_LE_OQ>(abs_next, max_finite);

        *corr = _mm_blendv_ps(zero, _mm_add_ps(*corr, err), is_finite);
        *sum = next;
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn sum_blocked_neumaier_f64(values: &[f64]) -> f64 {
        let (chunks, rem) = values.as_chunks::<4>();
        let mut sums = [0.0_f64; 4];
        let mut corrs = [0.0_f64; 4];

        // SAFETY: caller guarantees AVX2 + FMA; each chunk holds 4 `f64` values.
        unsafe {
            let zero = _mm256_setzero_pd();
            let sign_mask = _mm256_set1_pd(-0.0);
            let max_fin = _mm256_set1_pd(f64::MAX);
            let mut s = zero;
            let mut c = zero;

            for chunk in chunks {
                neumaier_step_pd(
                    &mut s,
                    &mut c,
                    _mm256_loadu_pd(chunk.as_ptr()),
                    sign_mask,
                    max_fin,
                    zero,
                );
            }

            _mm256_storeu_pd(sums.as_mut_ptr(), s);
            _mm256_storeu_pd(corrs.as_mut_ptr(), c);
        }

        let mut state = BlockedCompensated::from_lanes(sums, corrs);

        for &v in rem {
            state.add(v);
        }

        state.total()
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn sum_blocked_neumaier_f32(values: &[f32]) -> f32 {
        let (chunks, rem) = values.as_chunks::<4>();
        let mut sums = [0.0_f32; 4];
        let mut corrs = [0.0_f32; 4];

        // SAFETY: caller guarantees AVX2 + FMA; each chunk holds 4 `f32` values.
        unsafe {
            let zero = _mm_setzero_ps();
            let sign_mask = _mm_set1_ps(-0.0);
            let max_fin = _mm_set1_ps(f32::MAX);
            let mut s = zero;
            let mut c = zero;

            for chunk in chunks {
                neumaier_step_ps(
                    &mut s,
                    &mut c,
                    _mm_loadu_ps(chunk.as_ptr()),
                    sign_mask,
                    max_fin,
                    zero,
                );
            }

            _mm_storeu_ps(sums.as_mut_ptr(), s);
            _mm_storeu_ps(corrs.as_mut_ptr(), c);
        }

        let mut state = BlockedCompensated::from_lanes(sums, corrs);

        for &v in rem {
            state.add(v);
        }

        state.total()
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn sum_abs_f64(values: &[f64]) -> f64 {
        let (chunks, rem) = values.as_chunks::<4>();
        let mut sums = [0.0_f64; 4];
        let mut corrs = [0.0_f64; 4];

        // SAFETY: caller guarantees AVX2 + FMA; each chunk holds 4 `f64` values.
        unsafe {
            let zero = _mm256_setzero_pd();
            let sign_mask = _mm256_set1_pd(-0.0);
            let max_fin = _mm256_set1_pd(f64::MAX);
            let mut s = zero;
            let mut c = zero;

            for chunk in chunks {
                let v = _mm256_andnot_pd(sign_mask, _mm256_loadu_pd(chunk.as_ptr()));
                neumaier_step_pd(&mut s, &mut c, v, sign_mask, max_fin, zero);
            }

            _mm256_storeu_pd(sums.as_mut_ptr(), s);
            _mm256_storeu_pd(corrs.as_mut_ptr(), c);
        }

        let mut state = BlockedCompensated::from_lanes(sums, corrs);

        for &v in rem {
            state.add(f64::from_bits(v.to_bits() & !(1_u64 << 63)));
        }

        state.total()
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn sum_abs_f32(values: &[f32]) -> f32 {
        let (chunks, rem) = values.as_chunks::<4>();
        let mut sums = [0.0_f32; 4];
        let mut corrs = [0.0_f32; 4];

        // SAFETY: caller guarantees AVX2 + FMA; each chunk holds 4 `f32` values.
        unsafe {
            let zero = _mm_setzero_ps();
            let sign_mask = _mm_set1_ps(-0.0);
            let max_fin = _mm_set1_ps(f32::MAX);
            let mut s = zero;
            let mut c = zero;

            for chunk in chunks {
                let v = _mm_andnot_ps(sign_mask, _mm_loadu_ps(chunk.as_ptr()));
                neumaier_step_ps(&mut s, &mut c, v, sign_mask, max_fin, zero);
            }

            _mm_storeu_ps(sums.as_mut_ptr(), s);
            _mm_storeu_ps(corrs.as_mut_ptr(), c);
        }

        let mut state = BlockedCompensated::from_lanes(sums, corrs);

        for &v in rem {
            state.add(f32::from_bits(v.to_bits() & !(1_u32 << 31)));
        }

        state.total()
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn dot_blocked_neumaier_f64(left: &[f64], right: &[f64]) -> f64 {
        assert_eq!(left.len(), right.len());

        let (l_chunks, l_rem) = left.as_chunks::<4>();
        let (r_chunks, r_rem) = right.as_chunks::<4>();
        let mut sums = [0.0_f64; 4];
        let mut corrs = [0.0_f64; 4];

        // SAFETY: caller guarantees AVX2 + FMA; each chunk holds 4 `f64` values.
        unsafe {
            let zero = _mm256_setzero_pd();
            let sign_mask = _mm256_set1_pd(-0.0);
            let max_fin = _mm256_set1_pd(f64::MAX);
            let mut s = zero;
            let mut c = zero;

            for (a, b) in l_chunks.iter().zip(r_chunks) {
                let prod = _mm256_mul_pd(_mm256_loadu_pd(a.as_ptr()), _mm256_loadu_pd(b.as_ptr()));
                neumaier_step_pd(&mut s, &mut c, prod, sign_mask, max_fin, zero);
            }

            _mm256_storeu_pd(sums.as_mut_ptr(), s);
            _mm256_storeu_pd(corrs.as_mut_ptr(), c);
        }

        let mut state = BlockedCompensated::from_lanes(sums, corrs);

        for (&a, &b) in l_rem.iter().zip(r_rem) {
            state.add(a * b);
        }

        state.total()
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn dot_blocked_neumaier_f32(left: &[f32], right: &[f32]) -> f32 {
        assert_eq!(left.len(), right.len());

        let (l_chunks, l_rem) = left.as_chunks::<4>();
        let (r_chunks, r_rem) = right.as_chunks::<4>();
        let mut sums = [0.0_f32; 4];
        let mut corrs = [0.0_f32; 4];

        // SAFETY: caller guarantees AVX2 + FMA; each chunk holds 4 `f32` values.
        unsafe {
            let zero = _mm_setzero_ps();
            let sign_mask = _mm_set1_ps(-0.0);
            let max_fin = _mm_set1_ps(f32::MAX);
            let mut s = zero;
            let mut c = zero;

            for (a, b) in l_chunks.iter().zip(r_chunks) {
                let prod = _mm_mul_ps(_mm_loadu_ps(a.as_ptr()), _mm_loadu_ps(b.as_ptr()));
                neumaier_step_ps(&mut s, &mut c, prod, sign_mask, max_fin, zero);
            }

            _mm_storeu_ps(sums.as_mut_ptr(), s);
            _mm_storeu_ps(corrs.as_mut_ptr(), c);
        }

        let mut state = BlockedCompensated::from_lanes(sums, corrs);

        for (&a, &b) in l_rem.iter().zip(r_rem) {
            state.add(a * b);
        }

        state.total()
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn sum_sq_scaled_f64(values: &[f64], scale: f64) -> f64 {
        let (chunks, rem) = values.as_chunks::<4>();
        let mut sums = [0.0_f64; 4];
        let mut corrs = [0.0_f64; 4];

        // SAFETY: caller guarantees AVX2 + FMA; each chunk holds 4 `f64` values.
        unsafe {
            let zero = _mm256_setzero_pd();
            let sign_mask = _mm256_set1_pd(-0.0);
            let max_fin = _mm256_set1_pd(f64::MAX);
            let mut s = zero;
            let mut c = zero;

            if scale == 1.0 {
                for chunk in chunks {
                    let v = _mm256_loadu_pd(chunk.as_ptr());
                    neumaier_step_pd(
                        &mut s,
                        &mut c,
                        _mm256_mul_pd(v, v),
                        sign_mask,
                        max_fin,
                        zero,
                    );
                }
            } else {
                let vs = _mm256_set1_pd(scale);

                for chunk in chunks {
                    let v = _mm256_mul_pd(_mm256_loadu_pd(chunk.as_ptr()), vs);
                    neumaier_step_pd(
                        &mut s,
                        &mut c,
                        _mm256_mul_pd(v, v),
                        sign_mask,
                        max_fin,
                        zero,
                    );
                }
            }

            _mm256_storeu_pd(sums.as_mut_ptr(), s);
            _mm256_storeu_pd(corrs.as_mut_ptr(), c);
        }

        let mut state = BlockedCompensated::from_lanes(sums, corrs);

        if scale == 1.0 {
            for &v in rem {
                state.add(v * v);
            }
        } else {
            for &v in rem {
                let s = v * scale;
                state.add(s * s);
            }
        }

        state.total()
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn sum_sq_scaled_f32(values: &[f32], scale: f32) -> f32 {
        let (chunks, rem) = values.as_chunks::<4>();
        let mut sums = [0.0_f32; 4];
        let mut corrs = [0.0_f32; 4];

        // SAFETY: caller guarantees AVX2 + FMA; each chunk holds 4 `f32` values.
        unsafe {
            let zero = _mm_setzero_ps();
            let sign_mask = _mm_set1_ps(-0.0);
            let max_fin = _mm_set1_ps(f32::MAX);
            let mut s = zero;
            let mut c = zero;

            if scale == 1.0 {
                for chunk in chunks {
                    let v = _mm_loadu_ps(chunk.as_ptr());
                    neumaier_step_ps(&mut s, &mut c, _mm_mul_ps(v, v), sign_mask, max_fin, zero);
                }
            } else {
                let vs = _mm_set1_ps(scale);

                for chunk in chunks {
                    let v = _mm_mul_ps(_mm_loadu_ps(chunk.as_ptr()), vs);
                    neumaier_step_ps(&mut s, &mut c, _mm_mul_ps(v, v), sign_mask, max_fin, zero);
                }
            }

            _mm_storeu_ps(sums.as_mut_ptr(), s);
            _mm_storeu_ps(corrs.as_mut_ptr(), c);
        }

        let mut state = BlockedCompensated::from_lanes(sums, corrs);

        if scale == 1.0 {
            for &v in rem {
                state.add(v * v);
            }
        } else {
            for &v in rem {
                let s = v * scale;
                state.add(s * s);
            }
        }

        state.total()
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn norm_l2_f64(values: &[f64]) -> f64 {
        if values.is_empty() {
            return 0.0;
        }

        // SAFETY: caller guarantees AVX2 + FMA.
        unsafe {
            if !all_finite_f64(values) {
                return if values.iter().any(|v| v.is_nan()) {
                    f64::NAN
                } else {
                    f64::INFINITY
                };
            }

            let peak = max_abs_f64(values).unwrap_or(0.0);

            if peak == 0.0 {
                return 0.0;
            }

            let (scale, inv_scale) = if peak > F64_HI_THRESH {
                (F64_HI_SCALE, F64_HI_INV_SCALE)
            } else if peak < F64_LO_THRESH {
                (F64_LO_SCALE, F64_LO_INV_SCALE)
            } else {
                (1.0, 1.0)
            };

            inv_scale * sum_sq_scaled_f64(values, scale).sqrt()
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn norm_l2_f32(values: &[f32]) -> f32 {
        if values.is_empty() {
            return 0.0;
        }

        // SAFETY: caller guarantees AVX2 + FMA.
        unsafe {
            if !all_finite_f32(values) {
                return if values.iter().any(|v| v.is_nan()) {
                    f32::NAN
                } else {
                    f32::INFINITY
                };
            }

            let peak = max_abs_f32(values).unwrap_or(0.0);

            if peak == 0.0 {
                return 0.0;
            }

            let (scale, inv_scale) = if peak > F32_HI_THRESH {
                (F32_HI_SCALE, F32_HI_INV_SCALE)
            } else if peak < F32_LO_THRESH {
                (F32_LO_SCALE, F32_LO_INV_SCALE)
            } else {
                (1.0, 1.0)
            };

            inv_scale * sum_sq_scaled_f32(values, scale).sqrt()
        }
    }
}

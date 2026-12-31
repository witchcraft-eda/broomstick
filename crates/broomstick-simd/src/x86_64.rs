//! `x86_64` AVX-512F (8-lane `f64` / 16-lane `f32`) and AVX2 + FMA vector kernels
//! matching [`super::portable`] bit-for-bit.
//!
//! Under `std` without compile-time `+avx512f` / `+avx2,+fma`, dispatches dynamically via
//! `avx512::has_avx512f()` and `has_avx2_fma()` and falls back to [`super::portable`] on
//! older CPUs. Under `#![no_std]`, uses AVX-512F / AVX2 + FMA directly when enabled at
//! compile time and falls back cleanly to [`super::portable`] otherwise.
#![deny(unsafe_op_in_unsafe_fn)]

use core::arch::x86_64::*;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::Elementary as _;
use broomstick_sum::lanes::BlockedCompensated;

use super::{
    F32_EXP_MASK, F32_HI_INV_SCALE, F32_HI_SCALE, F32_HI_THRESH, F32_LO_INV_SCALE, F32_LO_SCALE,
    F32_LO_THRESH, F64_EXP_MASK, F64_HI_INV_SCALE, F64_HI_SCALE, F64_HI_THRESH, F64_LO_INV_SCALE,
    F64_LO_SCALE, F64_LO_THRESH, avx512, portable,
};

#[inline(always)]
pub(crate) fn has_avx2_fma() -> bool {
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

macro_rules! dispatch_wide_dq_vl {
    ($func:ident($($arg:expr),*)) => {
        if avx512::has_avx512_dq_vl() {
            // SAFETY: `avx512::has_avx512_dq_vl()` verified AVX-512F/DQ/VL, AVX2, and FMA support.
            unsafe { avx512::dq_vl::$func($($arg),*) }
        } else if avx512::has_avx512f() {
            // SAFETY: `avx512::has_avx512f()` verified AVX-512F, AVX2, and FMA support.
            unsafe { avx512::$func($($arg),*) }
        } else if has_avx2_fma() {
            // SAFETY: `has_avx2_fma()` verified AVX2 and FMA support at compile time or runtime.
            unsafe { avx2::$func($($arg),*) }
        } else {
            portable::$func($($arg),*)
        }
    };
}

macro_rules! dispatch_wide {
    ($func:ident($($arg:expr),*)) => {
        if avx512::has_avx512f() {
            // SAFETY: `avx512::has_avx512f()` verified AVX-512F, AVX2, and FMA support.
            unsafe { avx512::$func($($arg),*) }
        } else if has_avx2_fma() {
            // SAFETY: `has_avx2_fma()` verified AVX2 and FMA support at compile time or runtime.
            unsafe { avx2::$func($($arg),*) }
        } else {
            portable::$func($($arg),*)
        }
    };
}

#[inline]
pub(crate) fn linear_scale_f64(src: &[f64], dst: &mut [f64], scale: f64, divide: bool) {
    dispatch_wide_dq_vl!(linear_scale_f64(src, dst, scale, divide))
}

#[inline]
pub(crate) fn linear_scale_f32(src: &[f32], dst: &mut [f32], scale: f64, divide: bool) {
    dispatch_wide_dq_vl!(linear_scale_f32(src, dst, scale, divide))
}

#[inline]
pub(crate) fn scale_assign_f32(dst: &mut [f32], scale: f64) {
    dispatch_wide!(scale_assign_f32(dst, scale))
}

#[inline]
pub(crate) fn affine_f64(src: &[f64], dst: &mut [f64], scale: f64, offset: f64, inverse: bool) {
    dispatch_wide_dq_vl!(affine_f64(src, dst, scale, offset, inverse))
}

#[inline]
pub(crate) fn affine_f32(src: &[f32], dst: &mut [f32], scale: f64, offset: f64, inverse: bool) {
    dispatch_wide_dq_vl!(affine_f32(src, dst, scale, offset, inverse))
}

#[inline]
pub(crate) fn axpy_f64(a: f64, x: &[f64], y: &mut [f64]) {
    dispatch_wide_dq_vl!(axpy_f64(a, x, y))
}

#[inline]
pub(crate) fn axpy_f32(a: f32, x: &[f32], y: &mut [f32]) {
    dispatch_wide_dq_vl!(axpy_f32(a, x, y))
}

#[inline]
pub(crate) fn axpby_f64(a: f64, x: &[f64], b: f64, y: &[f64], dst: &mut [f64]) {
    dispatch_wide_dq_vl!(axpby_f64(a, x, b, y, dst))
}

#[inline]
pub(crate) fn axpby_f32(a: f32, x: &[f32], b: f32, y: &[f32], dst: &mut [f32]) {
    dispatch_wide_dq_vl!(axpby_f32(a, x, b, y, dst))
}

#[inline]
pub(crate) fn fma_f64(a: &[f64], b: &[f64], c: &[f64], dst: &mut [f64]) {
    dispatch_wide_dq_vl!(fma_f64(a, b, c, dst))
}

#[inline]
pub(crate) fn fma_f32(a: &[f32], b: &[f32], c: &[f32], dst: &mut [f32]) {
    dispatch_wide_dq_vl!(fma_f32(a, b, c, dst))
}

#[inline]
pub(crate) fn abs_f64(src: &[f64], dst: &mut [f64]) {
    dispatch_wide_dq_vl!(abs_f64(src, dst))
}

#[inline]
pub(crate) fn abs_f32(src: &[f32], dst: &mut [f32]) {
    dispatch_wide_dq_vl!(abs_f32(src, dst))
}

#[inline]
pub(crate) fn clamp_f64(src: &[f64], dst: &mut [f64], lo: f64, hi: f64) {
    dispatch_wide_dq_vl!(clamp_f64(src, dst, lo, hi))
}

#[inline]
pub(crate) fn clamp_f32(src: &[f32], dst: &mut [f32], lo: f32, hi: f32) {
    dispatch_wide_dq_vl!(clamp_f32(src, dst, lo, hi))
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
    dispatch_wide_dq_vl!(all_finite_f64(values))
}

#[inline]
pub(crate) fn all_finite_f32(values: &[f32]) -> bool {
    dispatch_wide_dq_vl!(all_finite_f32(values))
}

#[inline]
pub(crate) fn min_max_f64(values: &[f64]) -> Option<(f64, f64)> {
    dispatch_wide_dq_vl!(min_max_f64(values))
}

#[inline]
pub(crate) fn min_max_f32(values: &[f32]) -> Option<(f32, f32)> {
    dispatch_wide_dq_vl!(min_max_f32(values))
}

#[inline]
pub(crate) fn max_abs_f64(values: &[f64]) -> Option<f64> {
    dispatch_wide_dq_vl!(max_abs_f64(values))
}

#[inline]
pub(crate) fn max_abs_f32(values: &[f32]) -> Option<f32> {
    dispatch_wide_dq_vl!(max_abs_f32(values))
}

#[inline]
pub(crate) fn sum_blocked_neumaier_f64(values: &[f64]) -> f64 {
    dispatch_wide!(sum_blocked_neumaier_f64(values))
}

#[inline]
pub(crate) fn sum_blocked_neumaier_f32(values: &[f32]) -> f32 {
    dispatch_wide!(sum_blocked_neumaier_f32(values))
}

#[inline]
pub(crate) fn sum_abs_f64(values: &[f64]) -> f64 {
    dispatch_wide!(sum_abs_f64(values))
}

#[inline]
pub(crate) fn sum_abs_f32(values: &[f32]) -> f32 {
    dispatch_wide!(sum_abs_f32(values))
}

#[inline]
pub(crate) fn dot_blocked_neumaier_f64(left: &[f64], right: &[f64]) -> f64 {
    dispatch_wide!(dot_blocked_neumaier_f64(left, right))
}

#[inline]
pub(crate) fn dot_blocked_neumaier_f32(left: &[f32], right: &[f32]) -> f32 {
    dispatch_wide!(dot_blocked_neumaier_f32(left, right))
}

#[inline]
pub(crate) fn norm_l2_f64(values: &[f64]) -> f64 {
    dispatch_wide!(norm_l2_f64(values))
}

#[inline]
pub(crate) fn norm_l2_f32(values: &[f32]) -> f32 {
    dispatch_wide!(norm_l2_f32(values))
}

#[inline]
pub(crate) fn dot2_f64(left: &[f64], right: &[f64]) -> f64 {
    dispatch_wide!(dot2_f64(left, right))
}

#[inline]
pub(crate) fn dot2_f32(left: &[f32], right: &[f32]) -> f32 {
    dispatch_wide!(dot2_f32(left, right))
}

pub(crate) mod avx2 {
    use super::*;

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    pub(crate) unsafe fn scale_assign_f32(dst: &mut [f32], scale: f64) {
        let factor = _mm256_set1_pd(scale);
        let (chunks8, rem8) = dst.as_chunks_mut::<8>();

        for chunk in chunks8 {
            // SAFETY: Each chunk holds 8 `f32` elements widened as two `f64x4` YMM vectors.
            unsafe {
                let p = chunk.as_mut_ptr();
                let v0 = _mm256_mul_pd(_mm256_cvtps_pd(_mm_loadu_ps(p)), factor);
                let v1 = _mm256_mul_pd(_mm256_cvtps_pd(_mm_loadu_ps(p.add(4))), factor);
                _mm_storeu_ps(p, _mm256_cvtpd_ps(v0));
                _mm_storeu_ps(p.add(4), _mm256_cvtpd_ps(v1));
            }
        }

        let (chunks4, rem) = rem8.as_chunks_mut::<4>();

        for chunk in chunks4 {
            // SAFETY: Each chunk holds 4 `f32` elements.
            unsafe {
                let p = chunk.as_mut_ptr();
                let v = _mm256_mul_pd(_mm256_cvtps_pd(_mm_loadu_ps(p)), factor);
                _mm_storeu_ps(p, _mm256_cvtpd_ps(v));
            }
        }

        portable::scale_assign_f32(rem, scale);
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn transform_f64<'a>(
        src: &'a [f64],
        dst: &'a mut [f64],
        op: impl Fn(__m256d) -> __m256d,
    ) -> (&'a [f64], &'a mut [f64]) {
        let (src8, src_rem8) = src.as_chunks::<8>();
        let (dst8, dst_rem8) = dst.as_chunks_mut::<8>();

        for (input, output) in src8.iter().zip(dst8) {
            // SAFETY: Each chunk holds 8 `f64` elements for two unaligned 256-bit accesses.
            unsafe {
                let v0 = _mm256_loadu_pd(input.as_ptr());
                let v1 = _mm256_loadu_pd(input.as_ptr().add(4));
                let r0 = op(v0);
                let r1 = op(v1);
                _mm256_storeu_pd(output.as_mut_ptr(), r0);
                _mm256_storeu_pd(output.as_mut_ptr().add(4), r1);
            }
        }

        let (src4, src_rem) = src_rem8.as_chunks::<4>();
        let (dst4, dst_rem) = dst_rem8.as_chunks_mut::<4>();

        for (input, output) in src4.iter().zip(dst4) {
            // SAFETY: Each chunk holds 4 `f64` elements for one unaligned 256-bit load/store.
            unsafe {
                let v = _mm256_loadu_pd(input.as_ptr());
                _mm256_storeu_pd(output.as_mut_ptr(), op(v));
            }
        }

        (src_rem, dst_rem)
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn transform_f32_wide<'a>(
        src: &'a [f32],
        dst: &'a mut [f32],
        op: impl Fn(__m256d) -> __m256d,
    ) -> (&'a [f32], &'a mut [f32]) {
        let (src8, src_rem8) = src.as_chunks::<8>();
        let (dst8, dst_rem8) = dst.as_chunks_mut::<8>();

        for (input, output) in src8.iter().zip(dst8) {
            // SAFETY: Each chunk holds 8 `f32` elements widened as two `f64x4` YMM vectors.
            unsafe {
                let v0 = _mm256_cvtps_pd(_mm_loadu_ps(input.as_ptr()));
                let v1 = _mm256_cvtps_pd(_mm_loadu_ps(input.as_ptr().add(4)));
                let r0 = op(v0);
                let r1 = op(v1);
                _mm_storeu_ps(output.as_mut_ptr(), _mm256_cvtpd_ps(r0));
                _mm_storeu_ps(output.as_mut_ptr().add(4), _mm256_cvtpd_ps(r1));
            }
        }

        let (src4, src_rem) = src_rem8.as_chunks::<4>();
        let (dst4, dst_rem) = dst_rem8.as_chunks_mut::<4>();

        for (input, output) in src4.iter().zip(dst4) {
            // SAFETY: Each chunk holds 4 `f32` elements; widen to `f64x4` and narrow back.
            unsafe {
                let v = _mm256_cvtps_pd(_mm_loadu_ps(input.as_ptr()));
                _mm_storeu_ps(output.as_mut_ptr(), _mm256_cvtpd_ps(op(v)));
            }
        }

        (src_rem, dst_rem)
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn linear_scale_f64(src: &[f64], dst: &mut [f64], scale: f64, divide: bool) {
        assert_eq!(src.len(), dst.len());

        // SAFETY: caller guarantees AVX2 + FMA target features.
        let (src_rem, dst_rem) = unsafe {
            let factor = _mm256_set1_pd(scale);

            if divide {
                transform_f64(src, dst, |x| _mm256_div_pd(x, factor))
            } else {
                transform_f64(src, dst, |x| _mm256_mul_pd(x, factor))
            }
        };

        if !src_rem.is_empty() {
            portable::linear_scale_f64(src_rem, dst_rem, scale, divide);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn linear_scale_f32(src: &[f32], dst: &mut [f32], scale: f64, divide: bool) {
        assert_eq!(src.len(), dst.len());

        // SAFETY: caller guarantees AVX2 + FMA target features.
        let (src_rem, dst_rem) = unsafe {
            let factor = _mm256_set1_pd(scale);

            if divide {
                transform_f32_wide(src, dst, |x| _mm256_div_pd(x, factor))
            } else {
                transform_f32_wide(src, dst, |x| _mm256_mul_pd(x, factor))
            }
        };

        if !src_rem.is_empty() {
            portable::linear_scale_f32(src_rem, dst_rem, scale, divide);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn affine_f64(
        src: &[f64],
        dst: &mut [f64],
        scale: f64,
        offset: f64,
        inverse: bool,
    ) {
        assert_eq!(src.len(), dst.len());

        // SAFETY: caller guarantees AVX2 + FMA target features.
        let (src_rem, dst_rem) = unsafe {
            let factor = _mm256_set1_pd(scale);
            let shift = _mm256_set1_pd(offset);

            if inverse {
                if scale == 1.0 {
                    transform_f64(src, dst, |x| _mm256_sub_pd(x, shift))
                } else {
                    transform_f64(src, dst, |x| _mm256_div_pd(_mm256_sub_pd(x, shift), factor))
                }
            } else if scale == 1.0 {
                transform_f64(src, dst, |x| _mm256_add_pd(x, shift))
            } else {
                transform_f64(src, dst, |x| _mm256_add_pd(_mm256_mul_pd(x, factor), shift))
            }
        };

        if !src_rem.is_empty() {
            portable::affine_f64(src_rem, dst_rem, scale, offset, inverse);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn affine_f32(
        src: &[f32],
        dst: &mut [f32],
        scale: f64,
        offset: f64,
        inverse: bool,
    ) {
        assert_eq!(src.len(), dst.len());

        // SAFETY: caller guarantees AVX2 + FMA target features.
        let (src_rem, dst_rem) = unsafe {
            let factor = _mm256_set1_pd(scale);
            let shift = _mm256_set1_pd(offset);

            if inverse {
                if scale == 1.0 {
                    transform_f32_wide(src, dst, |x| _mm256_sub_pd(x, shift))
                } else {
                    transform_f32_wide(src, dst, |x| _mm256_div_pd(_mm256_sub_pd(x, shift), factor))
                }
            } else if scale == 1.0 {
                transform_f32_wide(src, dst, |x| _mm256_add_pd(x, shift))
            } else {
                transform_f32_wide(src, dst, |x| _mm256_add_pd(_mm256_mul_pd(x, factor), shift))
            }
        };

        if !src_rem.is_empty() {
            portable::affine_f32(src_rem, dst_rem, scale, offset, inverse);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn axpy_f64(a: f64, x: &[f64], y: &mut [f64]) {
        assert_eq!(x.len(), y.len());

        let (x8, x_rem8) = x.as_chunks::<8>();
        let (y8, y_rem8) = y.as_chunks_mut::<8>();
        let (x4, x_rem) = x_rem8.as_chunks::<4>();
        let (y4, y_rem) = y_rem8.as_chunks_mut::<4>();

        // SAFETY: caller guarantees AVX2 + FMA target features; chunks hold 8 and 4 elements.
        unsafe {
            let va = _mm256_set1_pd(a);

            for (xc, yc) in x8.iter().zip(y8) {
                let vx0 = _mm256_loadu_pd(xc.as_ptr());
                let vx1 = _mm256_loadu_pd(xc.as_ptr().add(4));
                let vy0 = _mm256_loadu_pd(yc.as_ptr());
                let vy1 = _mm256_loadu_pd(yc.as_ptr().add(4));
                let r0 = _mm256_add_pd(_mm256_mul_pd(va, vx0), vy0);
                let r1 = _mm256_add_pd(_mm256_mul_pd(va, vx1), vy1);
                _mm256_storeu_pd(yc.as_mut_ptr(), r0);
                _mm256_storeu_pd(yc.as_mut_ptr().add(4), r1);
            }

            for (xc, yc) in x4.iter().zip(y4) {
                let vx = _mm256_loadu_pd(xc.as_ptr());
                let vy = _mm256_loadu_pd(yc.as_ptr());
                _mm256_storeu_pd(yc.as_mut_ptr(), _mm256_add_pd(_mm256_mul_pd(va, vx), vy));
            }
        }

        if !x_rem.is_empty() {
            portable::axpy_f64(a, x_rem, y_rem);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn axpy_f32(a: f32, x: &[f32], y: &mut [f32]) {
        assert_eq!(x.len(), y.len());

        let (x16, x_rem16) = x.as_chunks::<16>();
        let (y16, y_rem16) = y.as_chunks_mut::<16>();
        let (x8, x_rem) = x_rem16.as_chunks::<8>();
        let (y8, y_rem) = y_rem16.as_chunks_mut::<8>();

        // SAFETY: caller guarantees AVX2 + FMA target features; chunks hold 16 and 8 elements.
        unsafe {
            let va = _mm256_set1_ps(a);

            for (xc, yc) in x16.iter().zip(y16) {
                let vx0 = _mm256_loadu_ps(xc.as_ptr());
                let vx1 = _mm256_loadu_ps(xc.as_ptr().add(8));
                let vy0 = _mm256_loadu_ps(yc.as_ptr());
                let vy1 = _mm256_loadu_ps(yc.as_ptr().add(8));
                let r0 = _mm256_add_ps(_mm256_mul_ps(va, vx0), vy0);
                let r1 = _mm256_add_ps(_mm256_mul_ps(va, vx1), vy1);
                _mm256_storeu_ps(yc.as_mut_ptr(), r0);
                _mm256_storeu_ps(yc.as_mut_ptr().add(8), r1);
            }

            for (xc, yc) in x8.iter().zip(y8) {
                let vx = _mm256_loadu_ps(xc.as_ptr());
                let vy = _mm256_loadu_ps(yc.as_ptr());
                _mm256_storeu_ps(yc.as_mut_ptr(), _mm256_add_ps(_mm256_mul_ps(va, vx), vy));
            }
        }

        if !x_rem.is_empty() {
            portable::axpy_f32(a, x_rem, y_rem);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn axpby_f64(a: f64, x: &[f64], b: f64, y: &[f64], dst: &mut [f64]) {
        assert_eq!(x.len(), y.len());
        assert_eq!(x.len(), dst.len());

        let (x8, x_rem8) = x.as_chunks::<8>();
        let (y8, y_rem8) = y.as_chunks::<8>();
        let (d8, d_rem8) = dst.as_chunks_mut::<8>();
        let (x4, x_rem) = x_rem8.as_chunks::<4>();
        let (y4, y_rem) = y_rem8.as_chunks::<4>();
        let (d4, d_rem) = d_rem8.as_chunks_mut::<4>();

        // SAFETY: caller guarantees AVX2 + FMA target features; chunks hold 8 and 4 elements.
        unsafe {
            let va = _mm256_set1_pd(a);
            let vb = _mm256_set1_pd(b);

            for ((xc, yc), dc) in x8.iter().zip(y8).zip(d8) {
                let vx0 = _mm256_loadu_pd(xc.as_ptr());
                let vx1 = _mm256_loadu_pd(xc.as_ptr().add(4));
                let vy0 = _mm256_loadu_pd(yc.as_ptr());
                let vy1 = _mm256_loadu_pd(yc.as_ptr().add(4));
                let r0 = _mm256_add_pd(_mm256_mul_pd(va, vx0), _mm256_mul_pd(vb, vy0));
                let r1 = _mm256_add_pd(_mm256_mul_pd(va, vx1), _mm256_mul_pd(vb, vy1));
                _mm256_storeu_pd(dc.as_mut_ptr(), r0);
                _mm256_storeu_pd(dc.as_mut_ptr().add(4), r1);
            }

            for ((xc, yc), dc) in x4.iter().zip(y4).zip(d4) {
                let vx = _mm256_loadu_pd(xc.as_ptr());
                let vy = _mm256_loadu_pd(yc.as_ptr());
                _mm256_storeu_pd(
                    dc.as_mut_ptr(),
                    _mm256_add_pd(_mm256_mul_pd(va, vx), _mm256_mul_pd(vb, vy)),
                );
            }
        }

        if !x_rem.is_empty() {
            portable::axpby_f64(a, x_rem, b, y_rem, d_rem);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn axpby_f32(a: f32, x: &[f32], b: f32, y: &[f32], dst: &mut [f32]) {
        assert_eq!(x.len(), y.len());
        assert_eq!(x.len(), dst.len());

        let (x16, x_rem16) = x.as_chunks::<16>();
        let (y16, y_rem16) = y.as_chunks::<16>();
        let (d16, d_rem16) = dst.as_chunks_mut::<16>();
        let (x8, x_rem) = x_rem16.as_chunks::<8>();
        let (y8, y_rem) = y_rem16.as_chunks::<8>();
        let (d8, d_rem) = d_rem16.as_chunks_mut::<8>();

        // SAFETY: caller guarantees AVX2 + FMA target features; chunks hold 16 and 8 elements.
        unsafe {
            let va = _mm256_set1_ps(a);
            let vb = _mm256_set1_ps(b);

            for ((xc, yc), dc) in x16.iter().zip(y16).zip(d16) {
                let vx0 = _mm256_loadu_ps(xc.as_ptr());
                let vx1 = _mm256_loadu_ps(xc.as_ptr().add(8));
                let vy0 = _mm256_loadu_ps(yc.as_ptr());
                let vy1 = _mm256_loadu_ps(yc.as_ptr().add(8));
                let r0 = _mm256_add_ps(_mm256_mul_ps(va, vx0), _mm256_mul_ps(vb, vy0));
                let r1 = _mm256_add_ps(_mm256_mul_ps(va, vx1), _mm256_mul_ps(vb, vy1));
                _mm256_storeu_ps(dc.as_mut_ptr(), r0);
                _mm256_storeu_ps(dc.as_mut_ptr().add(8), r1);
            }

            for ((xc, yc), dc) in x8.iter().zip(y8).zip(d8) {
                let vx = _mm256_loadu_ps(xc.as_ptr());
                let vy = _mm256_loadu_ps(yc.as_ptr());
                _mm256_storeu_ps(
                    dc.as_mut_ptr(),
                    _mm256_add_ps(_mm256_mul_ps(va, vx), _mm256_mul_ps(vb, vy)),
                );
            }
        }

        if !x_rem.is_empty() {
            portable::axpby_f32(a, x_rem, b, y_rem, d_rem);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn fma_f64(a: &[f64], b: &[f64], c: &[f64], dst: &mut [f64]) {
        assert_eq!(a.len(), b.len());
        assert_eq!(a.len(), c.len());
        assert_eq!(a.len(), dst.len());

        let (a8, a_rem8) = a.as_chunks::<8>();
        let (b8, b_rem8) = b.as_chunks::<8>();
        let (c8, c_rem8) = c.as_chunks::<8>();
        let (d8, d_rem8) = dst.as_chunks_mut::<8>();
        let (a4, a_rem) = a_rem8.as_chunks::<4>();
        let (b4, b_rem) = b_rem8.as_chunks::<4>();
        let (c4, c_rem) = c_rem8.as_chunks::<4>();
        let (d4, d_rem) = d_rem8.as_chunks_mut::<4>();

        // SAFETY: caller guarantees AVX2 + FMA target features (`_mm256_fmadd_pd`).
        unsafe {
            for (((ac, bc), cc), dc) in a8.iter().zip(b8).zip(c8).zip(d8) {
                let r0 = _mm256_fmadd_pd(
                    _mm256_loadu_pd(ac.as_ptr()),
                    _mm256_loadu_pd(bc.as_ptr()),
                    _mm256_loadu_pd(cc.as_ptr()),
                );
                let r1 = _mm256_fmadd_pd(
                    _mm256_loadu_pd(ac.as_ptr().add(4)),
                    _mm256_loadu_pd(bc.as_ptr().add(4)),
                    _mm256_loadu_pd(cc.as_ptr().add(4)),
                );
                _mm256_storeu_pd(dc.as_mut_ptr(), r0);
                _mm256_storeu_pd(dc.as_mut_ptr().add(4), r1);
            }

            for (((ac, bc), cc), dc) in a4.iter().zip(b4).zip(c4).zip(d4) {
                let r = _mm256_fmadd_pd(
                    _mm256_loadu_pd(ac.as_ptr()),
                    _mm256_loadu_pd(bc.as_ptr()),
                    _mm256_loadu_pd(cc.as_ptr()),
                );
                _mm256_storeu_pd(dc.as_mut_ptr(), r);
            }
        }

        if !a_rem.is_empty() {
            portable::fma_f64(a_rem, b_rem, c_rem, d_rem);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn fma_f32(a: &[f32], b: &[f32], c: &[f32], dst: &mut [f32]) {
        assert_eq!(a.len(), b.len());
        assert_eq!(a.len(), c.len());
        assert_eq!(a.len(), dst.len());

        let (a16, a_rem16) = a.as_chunks::<16>();
        let (b16, b_rem16) = b.as_chunks::<16>();
        let (c16, c_rem16) = c.as_chunks::<16>();
        let (d16, d_rem16) = dst.as_chunks_mut::<16>();
        let (a8, a_rem) = a_rem16.as_chunks::<8>();
        let (b8, b_rem) = b_rem16.as_chunks::<8>();
        let (c8, c_rem) = c_rem16.as_chunks::<8>();
        let (d8, d_rem) = d_rem16.as_chunks_mut::<8>();

        // SAFETY: caller guarantees AVX2 + FMA target features (`_mm256_fmadd_ps`).
        unsafe {
            for (((ac, bc), cc), dc) in a16.iter().zip(b16).zip(c16).zip(d16) {
                let r0 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(ac.as_ptr()),
                    _mm256_loadu_ps(bc.as_ptr()),
                    _mm256_loadu_ps(cc.as_ptr()),
                );
                let r1 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(ac.as_ptr().add(8)),
                    _mm256_loadu_ps(bc.as_ptr().add(8)),
                    _mm256_loadu_ps(cc.as_ptr().add(8)),
                );
                _mm256_storeu_ps(dc.as_mut_ptr(), r0);
                _mm256_storeu_ps(dc.as_mut_ptr().add(8), r1);
            }

            for (((ac, bc), cc), dc) in a8.iter().zip(b8).zip(c8).zip(d8) {
                let r = _mm256_fmadd_ps(
                    _mm256_loadu_ps(ac.as_ptr()),
                    _mm256_loadu_ps(bc.as_ptr()),
                    _mm256_loadu_ps(cc.as_ptr()),
                );
                _mm256_storeu_ps(dc.as_mut_ptr(), r);
            }
        }

        if !a_rem.is_empty() {
            portable::fma_f32(a_rem, b_rem, c_rem, d_rem);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn abs_f64(src: &[f64], dst: &mut [f64]) {
        assert_eq!(src.len(), dst.len());

        // SAFETY: caller guarantees AVX2 + FMA target features.
        let (src_rem, dst_rem) = unsafe {
            let sign_mask = _mm256_set1_pd(-0.0);
            transform_f64(src, dst, |x| _mm256_andnot_pd(sign_mask, x))
        };

        if !src_rem.is_empty() {
            portable::abs_f64(src_rem, dst_rem);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn abs_f32(src: &[f32], dst: &mut [f32]) {
        assert_eq!(src.len(), dst.len());

        let (src8, src_rem) = src.as_chunks::<8>();
        let (dst8, dst_rem) = dst.as_chunks_mut::<8>();

        // SAFETY: caller guarantees AVX2 + FMA target features.
        unsafe {
            let sign_mask = _mm256_set1_ps(-0.0);

            for (input, output) in src8.iter().zip(dst8) {
                let v = _mm256_loadu_ps(input.as_ptr());
                _mm256_storeu_ps(output.as_mut_ptr(), _mm256_andnot_ps(sign_mask, v));
            }
        }

        if !src_rem.is_empty() {
            portable::abs_f32(src_rem, dst_rem);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn clamp_f64(src: &[f64], dst: &mut [f64], lo: f64, hi: f64) {
        assert_eq!(src.len(), dst.len());

        // SAFETY: ordered comparisons return false for NaN, matching `portable::clamp_f64`.
        let (src_rem, dst_rem) = unsafe {
            let vlo = _mm256_set1_pd(lo);
            let vhi = _mm256_set1_pd(hi);

            transform_f64(src, dst, |x| {
                let lt = _mm256_cmp_pd::<_CMP_LT_OQ>(x, vlo);
                let gt = _mm256_cmp_pd::<_CMP_GT_OQ>(x, vhi);
                _mm256_blendv_pd(_mm256_blendv_pd(x, vlo, lt), vhi, gt)
            })
        };

        if !src_rem.is_empty() {
            portable::clamp_f64(src_rem, dst_rem, lo, hi);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn clamp_f32(src: &[f32], dst: &mut [f32], lo: f32, hi: f32) {
        assert_eq!(src.len(), dst.len());

        let (src8, src_rem) = src.as_chunks::<8>();
        let (dst8, dst_rem) = dst.as_chunks_mut::<8>();

        // SAFETY: ordered comparisons return false for NaN, matching `portable::clamp_f32`.
        unsafe {
            let vlo = _mm256_set1_ps(lo);
            let vhi = _mm256_set1_ps(hi);

            for (input, output) in src8.iter().zip(dst8) {
                let x = _mm256_loadu_ps(input.as_ptr());
                let lt = _mm256_cmp_ps::<_CMP_LT_OQ>(x, vlo);
                let gt = _mm256_cmp_ps::<_CMP_GT_OQ>(x, vhi);

                _mm256_storeu_ps(
                    output.as_mut_ptr(),
                    _mm256_blendv_ps(_mm256_blendv_ps(x, vlo, lt), vhi, gt),
                );
            }
        }

        if !src_rem.is_empty() {
            portable::clamp_f32(src_rem, dst_rem, lo, hi);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn all_finite_f64(values: &[f64]) -> bool {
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
    pub(crate) unsafe fn all_finite_f32(values: &[f32]) -> bool {
        let (chunks, rem) = values.as_chunks::<8>();

        // SAFETY: integer mask on raw 32-bit IEEE patterns avoids FP flags/FTZ.
        unsafe {
            let mask = _mm256_set1_epi32(F32_EXP_MASK as i32);

            for chunk in chunks {
                let bits = _mm256_castps_si256(_mm256_loadu_ps(chunk.as_ptr()));
                let bad = _mm256_cmpeq_epi32(_mm256_and_si256(bits, mask), mask);

                if _mm256_movemask_epi8(bad) != 0 {
                    return false;
                }
            }
        }

        portable::all_finite_f32(rem)
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn min_max_f64(values: &[f64]) -> Option<(f64, f64)> {
        if values.is_empty() {
            return None;
        }

        let (chunks8, rem8) = values.as_chunks::<8>();
        let (chunks4, rem) = rem8.as_chunks::<4>();

        // SAFETY: caller guarantees AVX2 + FMA; `VMINPD(x, acc)` ignores NaN in `x` while
        // `mn > mx` detects all-NaN slices and signed-zero ties are resolved exactly.
        unsafe {
            let mut vmin0 = _mm256_set1_pd(f64::INFINITY);
            let mut vmax0 = _mm256_set1_pd(f64::NEG_INFINITY);
            let mut vmin1 = vmin0;
            let mut vmax1 = vmax0;

            for chunk in chunks8 {
                let x0 = _mm256_loadu_pd(chunk.as_ptr());
                let x1 = _mm256_loadu_pd(chunk.as_ptr().add(4));
                vmin0 = _mm256_min_pd(x0, vmin0);
                vmax0 = _mm256_max_pd(x0, vmax0);
                vmin1 = _mm256_min_pd(x1, vmin1);
                vmax1 = _mm256_max_pd(x1, vmax1);
            }

            for chunk in chunks4 {
                let x = _mm256_loadu_pd(chunk.as_ptr());
                vmin0 = _mm256_min_pd(x, vmin0);
                vmax0 = _mm256_max_pd(x, vmax0);
            }

            let v4min = _mm256_min_pd(vmin1, vmin0);
            let v2min = _mm_min_pd(
                _mm256_extractf128_pd::<1>(v4min),
                _mm256_castpd256_pd128(v4min),
            );
            let mut mn = _mm_cvtsd_f64(_mm_min_sd(_mm_unpackhi_pd(v2min, v2min), v2min));

            let v4max = _mm256_max_pd(vmax1, vmax0);
            let v2max = _mm_max_pd(
                _mm256_extractf128_pd::<1>(v4max),
                _mm256_castpd256_pd128(v4max),
            );
            let mut mx = _mm_cvtsd_f64(_mm_max_sd(_mm_unpackhi_pd(v2max, v2max), v2max));

            for &v in rem {
                if v < mn {
                    mn = v;
                }
                if v > mx {
                    mx = v;
                }
            }

            if mn > mx {
                return Some((f64::NAN, f64::NAN));
            }

            if mn == 0.0
                && mn.is_sign_positive()
                && values.iter().any(|v| v.to_bits() == (-0.0_f64).to_bits())
            {
                mn = -0.0;
            }
            if mx == 0.0
                && mx.is_sign_negative()
                && values.iter().any(|v| v.to_bits() == 0.0_f64.to_bits())
            {
                mx = 0.0;
            }

            Some((mn, mx))
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn min_max_f32(values: &[f32]) -> Option<(f32, f32)> {
        if values.is_empty() {
            return None;
        }

        let (chunks16, rem16) = values.as_chunks::<16>();
        let (chunks8, rem) = rem16.as_chunks::<8>();

        // SAFETY: caller guarantees AVX2 + FMA; see `min_max_f64` proof above.
        unsafe {
            let mut vmin0 = _mm256_set1_ps(f32::INFINITY);
            let mut vmax0 = _mm256_set1_ps(f32::NEG_INFINITY);
            let mut vmin1 = vmin0;
            let mut vmax1 = vmax0;

            for chunk in chunks16 {
                let x0 = _mm256_loadu_ps(chunk.as_ptr());
                let x1 = _mm256_loadu_ps(chunk.as_ptr().add(8));
                vmin0 = _mm256_min_ps(x0, vmin0);
                vmax0 = _mm256_max_ps(x0, vmax0);
                vmin1 = _mm256_min_ps(x1, vmin1);
                vmax1 = _mm256_max_ps(x1, vmax1);
            }

            for chunk in chunks8 {
                let x = _mm256_loadu_ps(chunk.as_ptr());
                vmin0 = _mm256_min_ps(x, vmin0);
                vmax0 = _mm256_max_ps(x, vmax0);
            }

            let v8min = _mm256_min_ps(vmin1, vmin0);
            let v4min = _mm_min_ps(
                _mm256_extractf128_ps::<1>(v8min),
                _mm256_castps256_ps128(v8min),
            );
            let v2min = _mm_min_ps(_mm_movehl_ps(v4min, v4min), v4min);
            let mut mn = _mm_cvtss_f32(_mm_min_ss(_mm_shuffle_ps::<0x55>(v2min, v2min), v2min));

            let v8max = _mm256_max_ps(vmax1, vmax0);
            let v4max = _mm_max_ps(
                _mm256_extractf128_ps::<1>(v8max),
                _mm256_castps256_ps128(v8max),
            );
            let v2max = _mm_max_ps(_mm_movehl_ps(v4max, v4max), v4max);
            let mut mx = _mm_cvtss_f32(_mm_max_ss(_mm_shuffle_ps::<0x55>(v2max, v2max), v2max));

            for &v in rem {
                if v < mn {
                    mn = v;
                }
                if v > mx {
                    mx = v;
                }
            }

            if mn > mx {
                return Some((f32::NAN, f32::NAN));
            }

            if mn == 0.0
                && mn.is_sign_positive()
                && values.iter().any(|v| v.to_bits() == (-0.0_f32).to_bits())
            {
                mn = -0.0;
            }
            if mx == 0.0
                && mx.is_sign_negative()
                && values.iter().any(|v| v.to_bits() == 0.0_f32.to_bits())
            {
                mx = 0.0;
            }

            Some((mn, mx))
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn max_abs_f64(values: &[f64]) -> Option<f64> {
        if values.is_empty() {
            return None;
        }

        let (chunks8, rem8) = values.as_chunks::<8>();
        let (chunks4, rem) = rem8.as_chunks::<4>();

        // SAFETY: caller guarantees AVX2 + FMA; `VMAXPD(|x|, acc)` ignores NaN and starts at -1.0.
        unsafe {
            let sign_mask = _mm256_set1_pd(-0.0);
            let mut vmax0 = _mm256_set1_pd(-1.0);
            let mut vmax1 = vmax0;

            for chunk in chunks8 {
                let a0 = _mm256_andnot_pd(sign_mask, _mm256_loadu_pd(chunk.as_ptr()));
                let a1 = _mm256_andnot_pd(sign_mask, _mm256_loadu_pd(chunk.as_ptr().add(4)));
                vmax0 = _mm256_max_pd(a0, vmax0);
                vmax1 = _mm256_max_pd(a1, vmax1);
            }

            for chunk in chunks4 {
                let a = _mm256_andnot_pd(sign_mask, _mm256_loadu_pd(chunk.as_ptr()));
                vmax0 = _mm256_max_pd(a, vmax0);
            }

            let v4 = _mm256_max_pd(vmax1, vmax0);
            let v2 = _mm_max_pd(_mm256_extractf128_pd::<1>(v4), _mm256_castpd256_pd128(v4));
            let mut mx = _mm_cvtsd_f64(_mm_max_sd(_mm_unpackhi_pd(v2, v2), v2));

            for &v in rem {
                let a = f64::from_bits(v.to_bits() & !(1_u64 << 63));
                if a > mx {
                    mx = a;
                }
            }

            if mx < 0.0 { Some(f64::NAN) } else { Some(mx) }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn max_abs_f32(values: &[f32]) -> Option<f32> {
        if values.is_empty() {
            return None;
        }

        let (chunks16, rem16) = values.as_chunks::<16>();
        let (chunks8, rem) = rem16.as_chunks::<8>();

        // SAFETY: caller guarantees AVX2 + FMA; see `max_abs_f64` proof above.
        unsafe {
            let sign_mask = _mm256_set1_ps(-0.0);
            let mut vmax0 = _mm256_set1_ps(-1.0);
            let mut vmax1 = vmax0;

            for chunk in chunks16 {
                let a0 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(chunk.as_ptr()));
                let a1 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(chunk.as_ptr().add(8)));
                vmax0 = _mm256_max_ps(a0, vmax0);
                vmax1 = _mm256_max_ps(a1, vmax1);
            }

            for chunk in chunks8 {
                let a = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(chunk.as_ptr()));
                vmax0 = _mm256_max_ps(a, vmax0);
            }

            let v8 = _mm256_max_ps(vmax1, vmax0);
            let v4 = _mm_max_ps(_mm256_extractf128_ps::<1>(v8), _mm256_castps256_ps128(v8));
            let v2 = _mm_max_ps(_mm_movehl_ps(v4, v4), v4);
            let mut mx = _mm_cvtss_f32(_mm_max_ss(_mm_shuffle_ps::<0x55>(v2, v2), v2));

            for &v in rem {
                let a = f32::from_bits(v.to_bits() & !(1_u32 << 31));
                if a > mx {
                    mx = a;
                }
            }

            if mx < 0.0 { Some(f32::NAN) } else { Some(mx) }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn neumaier_step_pd<const NONNEG: bool>(
        sum: &mut __m256d,
        corr: &mut __m256d,
        val: __m256d,
        sign_mask: __m256d,
    ) {
        let s0 = *sum;
        let next = _mm256_add_pd(s0, val);
        *sum = next;

        let sum_ge_val = if NONNEG {
            _mm256_cmp_pd::<_CMP_GE_OQ>(s0, val)
        } else {
            let abs_sum = _mm256_andnot_pd(sign_mask, s0);
            let abs_val = _mm256_andnot_pd(sign_mask, val);
            _mm256_cmp_pd::<_CMP_GE_OQ>(abs_sum, abs_val)
        };

        let big = _mm256_blendv_pd(val, s0, sum_ge_val);
        let small = _mm256_blendv_pd(s0, val, sum_ge_val);
        let err = _mm256_add_pd(_mm256_sub_pd(big, next), small);
        *corr = _mm256_add_pd(*corr, err);
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn neumaier_step_ps<const NONNEG: bool>(
        sum: &mut __m128,
        corr: &mut __m128,
        val: __m128,
        sign_mask: __m128,
    ) {
        let s0 = *sum;
        let next = _mm_add_ps(s0, val);
        *sum = next;

        let sum_ge_val = if NONNEG {
            _mm_cmp_ps::<_CMP_GE_OQ>(s0, val)
        } else {
            let abs_sum = _mm_andnot_ps(sign_mask, s0);
            let abs_val = _mm_andnot_ps(sign_mask, val);
            _mm_cmp_ps::<_CMP_GE_OQ>(abs_sum, abs_val)
        };

        let big = _mm_blendv_ps(val, s0, sum_ge_val);
        let small = _mm_blendv_ps(s0, val, sum_ge_val);
        let err = _mm_add_ps(_mm_sub_ps(big, next), small);
        *corr = _mm_add_ps(*corr, err);
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn sum_blocked_neumaier_f64(values: &[f64]) -> f64 {
        let (chunks, rem) = values.as_chunks::<4>();
        let mut sums = [0.0_f64; 4];
        let mut corrs = [0.0_f64; 4];

        // SAFETY: caller guarantees AVX2 + FMA; each chunk holds 4 `f64` values.
        unsafe {
            let sign_mask = _mm256_set1_pd(-0.0);
            let mut s = _mm256_setzero_pd();
            let mut c = _mm256_setzero_pd();

            for chunk in chunks {
                neumaier_step_pd::<false>(
                    &mut s,
                    &mut c,
                    _mm256_loadu_pd(chunk.as_ptr()),
                    sign_mask,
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
    pub(crate) unsafe fn sum_blocked_neumaier_f32(values: &[f32]) -> f32 {
        let (chunks, rem) = values.as_chunks::<4>();
        let mut sums = [0.0_f32; 4];
        let mut corrs = [0.0_f32; 4];

        // SAFETY: caller guarantees AVX2 + FMA; each chunk holds 4 `f32` values.
        unsafe {
            let sign_mask = _mm_set1_ps(-0.0);
            let mut s = _mm_setzero_ps();
            let mut c = _mm_setzero_ps();

            for chunk in chunks {
                neumaier_step_ps::<false>(&mut s, &mut c, _mm_loadu_ps(chunk.as_ptr()), sign_mask);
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
    pub(crate) unsafe fn sum_abs_f64(values: &[f64]) -> f64 {
        let (chunks, rem) = values.as_chunks::<4>();
        let mut sums = [0.0_f64; 4];
        let mut corrs = [0.0_f64; 4];

        // SAFETY: caller guarantees AVX2 + FMA; each chunk holds 4 `f64` values.
        unsafe {
            let sign_mask = _mm256_set1_pd(-0.0);
            let mut s = _mm256_setzero_pd();
            let mut c = _mm256_setzero_pd();

            for chunk in chunks {
                let v = _mm256_andnot_pd(sign_mask, _mm256_loadu_pd(chunk.as_ptr()));
                neumaier_step_pd::<true>(&mut s, &mut c, v, sign_mask);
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
    pub(crate) unsafe fn sum_abs_f32(values: &[f32]) -> f32 {
        let (chunks, rem) = values.as_chunks::<4>();
        let mut sums = [0.0_f32; 4];
        let mut corrs = [0.0_f32; 4];

        // SAFETY: caller guarantees AVX2 + FMA; each chunk holds 4 `f32` values.
        unsafe {
            let sign_mask = _mm_set1_ps(-0.0);
            let mut s = _mm_setzero_ps();
            let mut c = _mm_setzero_ps();

            for chunk in chunks {
                let v = _mm_andnot_ps(sign_mask, _mm_loadu_ps(chunk.as_ptr()));
                neumaier_step_ps::<true>(&mut s, &mut c, v, sign_mask);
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
    pub(crate) unsafe fn dot_blocked_neumaier_f64(left: &[f64], right: &[f64]) -> f64 {
        assert_eq!(left.len(), right.len());

        let (l_chunks, l_rem) = left.as_chunks::<4>();
        let (r_chunks, r_rem) = right.as_chunks::<4>();
        let mut sums = [0.0_f64; 4];
        let mut corrs = [0.0_f64; 4];

        // SAFETY: caller guarantees AVX2 + FMA; each chunk holds 4 `f64` values.
        unsafe {
            let sign_mask = _mm256_set1_pd(-0.0);
            let mut s = _mm256_setzero_pd();
            let mut c = _mm256_setzero_pd();

            for (a, b) in l_chunks.iter().zip(r_chunks) {
                let prod = _mm256_mul_pd(_mm256_loadu_pd(a.as_ptr()), _mm256_loadu_pd(b.as_ptr()));
                neumaier_step_pd::<false>(&mut s, &mut c, prod, sign_mask);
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
    pub(crate) unsafe fn dot_blocked_neumaier_f32(left: &[f32], right: &[f32]) -> f32 {
        assert_eq!(left.len(), right.len());

        let (l_chunks, l_rem) = left.as_chunks::<4>();
        let (r_chunks, r_rem) = right.as_chunks::<4>();
        let mut sums = [0.0_f32; 4];
        let mut corrs = [0.0_f32; 4];

        // SAFETY: caller guarantees AVX2 + FMA; each chunk holds 4 `f32` values.
        unsafe {
            let sign_mask = _mm_set1_ps(-0.0);
            let mut s = _mm_setzero_ps();
            let mut c = _mm_setzero_ps();

            for (a, b) in l_chunks.iter().zip(r_chunks) {
                let prod = _mm_mul_ps(_mm_loadu_ps(a.as_ptr()), _mm_loadu_ps(b.as_ptr()));
                neumaier_step_ps::<false>(&mut s, &mut c, prod, sign_mask);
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
            let sign_mask = _mm256_set1_pd(-0.0);
            let mut s = _mm256_setzero_pd();
            let mut c = _mm256_setzero_pd();

            if scale == 1.0 {
                for chunk in chunks {
                    let v = _mm256_loadu_pd(chunk.as_ptr());
                    neumaier_step_pd::<true>(&mut s, &mut c, _mm256_mul_pd(v, v), sign_mask);
                }
            } else {
                let vs = _mm256_set1_pd(scale);

                for chunk in chunks {
                    let v = _mm256_mul_pd(_mm256_loadu_pd(chunk.as_ptr()), vs);
                    neumaier_step_pd::<true>(&mut s, &mut c, _mm256_mul_pd(v, v), sign_mask);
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
            let sign_mask = _mm_set1_ps(-0.0);
            let mut s = _mm_setzero_ps();
            let mut c = _mm_setzero_ps();

            if scale == 1.0 {
                for chunk in chunks {
                    let v = _mm_loadu_ps(chunk.as_ptr());
                    neumaier_step_ps::<true>(&mut s, &mut c, _mm_mul_ps(v, v), sign_mask);
                }
            } else {
                let vs = _mm_set1_ps(scale);

                for chunk in chunks {
                    let v = _mm_mul_ps(_mm_loadu_ps(chunk.as_ptr()), vs);
                    neumaier_step_ps::<true>(&mut s, &mut c, _mm_mul_ps(v, v), sign_mask);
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
    pub(crate) unsafe fn norm_l2_f64(values: &[f64]) -> f64 {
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
    pub(crate) unsafe fn norm_l2_f32(values: &[f32]) -> f32 {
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

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn dot2_step_pd(p: &mut __m256d, s: &mut __m256d, a: __m256d, b: __m256d) {
        let h = _mm256_mul_pd(a, b);
        let r = _mm256_fmsub_pd(a, b, h);
        let np = _mm256_add_pd(*p, h);
        let v = _mm256_sub_pd(np, *p);
        let q = _mm256_add_pd(_mm256_sub_pd(*p, _mm256_sub_pd(np, v)), _mm256_sub_pd(h, v));

        *p = np;
        *s = _mm256_add_pd(*s, _mm256_add_pd(q, r));
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn dot2_step_ps(p: &mut __m256, s: &mut __m256, a: __m256, b: __m256) {
        let h = _mm256_mul_ps(a, b);
        let r = _mm256_fmsub_ps(a, b, h);
        let np = _mm256_add_ps(*p, h);
        let v = _mm256_sub_ps(np, *p);
        let q = _mm256_add_ps(_mm256_sub_ps(*p, _mm256_sub_ps(np, v)), _mm256_sub_ps(h, v));

        *p = np;
        *s = _mm256_add_ps(*s, _mm256_add_ps(q, r));
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn dot2_f64(left: &[f64], right: &[f64]) -> f64 {
        use broomstick_core::compensated::{two_prod, two_sum};

        assert_eq!(left.len(), right.len());

        if left.len() < 16 {
            return portable::dot2_f64(left, right);
        }

        let (lc, lr) = left.as_chunks::<8>();
        let (rc, rr) = right.as_chunks::<8>();
        let mut ps = [0.0_f64; 8];
        let mut ss = [0.0_f64; 8];

        // SAFETY: caller guarantees AVX2 + FMA; each chunk holds 8 `f64`s.
        unsafe {
            let a0 = _mm256_loadu_pd(lc[0].as_ptr());
            let b0 = _mm256_loadu_pd(rc[0].as_ptr());
            let a1 = _mm256_loadu_pd(lc[0].as_ptr().add(4));
            let b1 = _mm256_loadu_pd(rc[0].as_ptr().add(4));

            let mut p0 = _mm256_mul_pd(a0, b0);
            let mut s0 = _mm256_fmsub_pd(a0, b0, p0);
            let mut p1 = _mm256_mul_pd(a1, b1);
            let mut s1 = _mm256_fmsub_pd(a1, b1, p1);

            for (ac, bc) in lc[1..].iter().zip(&rc[1..]) {
                let pa = ac.as_ptr();
                let pb = bc.as_ptr();

                dot2_step_pd(&mut p0, &mut s0, _mm256_loadu_pd(pa), _mm256_loadu_pd(pb));
                dot2_step_pd(
                    &mut p1,
                    &mut s1,
                    _mm256_loadu_pd(pa.add(4)),
                    _mm256_loadu_pd(pb.add(4)),
                );
            }

            _mm256_storeu_pd(ps.as_mut_ptr(), p0);
            _mm256_storeu_pd(ps.as_mut_ptr().add(4), p1);
            _mm256_storeu_pd(ss.as_mut_ptr(), s0);
            _mm256_storeu_pd(ss.as_mut_ptr().add(4), s1);
        }

        for k in 0..8 {
            if !ps[k].is_finite() || !ss[k].is_finite() {
                return portable::dot2_f64(left, right);
            }
        }

        let mut p_acc = ps[0];
        let mut s_acc = ss[0];

        for k in 1..8 {
            let (np, q) = two_sum(p_acc, ps[k]);
            p_acc = np;
            s_acc += q + ss[k];
        }

        for (&x, &y) in lr.iter().zip(rr) {
            let (h, r) = two_prod(x, y);
            let (p_next, q) = two_sum(p_acc, h);

            if p_next.is_finite() {
                s_acc += q + r;
            } else {
                return portable::dot2_f64(left, right);
            }

            p_acc = p_next;
        }

        if !p_acc.is_finite() || !s_acc.is_finite() {
            return portable::dot2_f64(left, right);
        }

        p_acc + s_acc
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn dot2_f32(left: &[f32], right: &[f32]) -> f32 {
        use broomstick_core::compensated::{two_prod, two_sum};

        assert_eq!(left.len(), right.len());

        if left.len() < 32 {
            return portable::dot2_f32(left, right);
        }

        let (lc, lr) = left.as_chunks::<16>();
        let (rc, rr) = right.as_chunks::<16>();
        let mut ps = [0.0_f32; 16];
        let mut ss = [0.0_f32; 16];

        // SAFETY: caller guarantees AVX2 + FMA; each chunk holds 16 `f32`s.
        unsafe {
            let a0 = _mm256_loadu_ps(lc[0].as_ptr());
            let b0 = _mm256_loadu_ps(rc[0].as_ptr());
            let a1 = _mm256_loadu_ps(lc[0].as_ptr().add(8));
            let b1 = _mm256_loadu_ps(rc[0].as_ptr().add(8));

            let mut p0 = _mm256_mul_ps(a0, b0);
            let mut s0 = _mm256_fmsub_ps(a0, b0, p0);
            let mut p1 = _mm256_mul_ps(a1, b1);
            let mut s1 = _mm256_fmsub_ps(a1, b1, p1);

            for (ac, bc) in lc[1..].iter().zip(&rc[1..]) {
                let pa = ac.as_ptr();
                let pb = bc.as_ptr();

                dot2_step_ps(&mut p0, &mut s0, _mm256_loadu_ps(pa), _mm256_loadu_ps(pb));
                dot2_step_ps(
                    &mut p1,
                    &mut s1,
                    _mm256_loadu_ps(pa.add(8)),
                    _mm256_loadu_ps(pb.add(8)),
                );
            }

            _mm256_storeu_ps(ps.as_mut_ptr(), p0);
            _mm256_storeu_ps(ps.as_mut_ptr().add(8), p1);
            _mm256_storeu_ps(ss.as_mut_ptr(), s0);
            _mm256_storeu_ps(ss.as_mut_ptr().add(8), s1);
        }

        for k in 0..16 {
            if !ps[k].is_finite() || !ss[k].is_finite() {
                return portable::dot2_f32(left, right);
            }
        }

        let mut p_acc = ps[0];
        let mut s_acc = ss[0];

        for k in 1..16 {
            let (np, q) = two_sum(p_acc, ps[k]);
            p_acc = np;
            s_acc += q + ss[k];
        }

        for (&x, &y) in lr.iter().zip(rr) {
            let (h, r) = two_prod(x, y);
            let (p_next, q) = two_sum(p_acc, h);

            if p_next.is_finite() {
                s_acc += q + r;
            } else {
                return portable::dot2_f32(left, right);
            }

            p_acc = p_next;
        }

        if !p_acc.is_finite() || !s_acc.is_finite() {
            return portable::dot2_f32(left, right);
        }

        p_acc + s_acc
    }
}

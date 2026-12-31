//! `aarch64` ARM NEON 4-lane vector kernels matching [`super::portable`] bit-for-bit.
#![deny(unsafe_op_in_unsafe_fn)]

use core::arch::aarch64::*;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::Elementary as _;
use broomstick_sum::lanes::BlockedCompensated;

use super::{
    F32_EXP_MASK, F32_HI_INV_SCALE, F32_HI_SCALE, F32_HI_THRESH, F32_LO_INV_SCALE, F32_LO_SCALE,
    F32_LO_THRESH, F64_EXP_MASK, F64_HI_INV_SCALE, F64_HI_SCALE, F64_HI_THRESH, F64_LO_INV_SCALE,
    F64_LO_SCALE, F64_LO_THRESH, sve,
};

// Keep the arithmetic in binary64 for both input types. The caller chooses
// the operation once, outside the loop.
#[inline(always)]
fn transform_f64(src: &[[f64; 4]], dst: &mut [[f64; 4]], op: impl Fn(float64x2_t) -> float64x2_t) {
    for (input, output) in src.iter().zip(dst) {
        // SAFETY: Each chunk holds four elements for two unaligned NEON accesses.
        unsafe {
            let lo = op(vld1q_f64(input.as_ptr()));
            let hi = op(vld1q_f64(input.as_ptr().add(2)));

            vst1q_f64(output.as_mut_ptr(), lo);
            vst1q_f64(output.as_mut_ptr().add(2), hi);
        }
    }
}

#[inline(always)]
fn transform_f32(src: &[[f32; 4]], dst: &mut [[f32; 4]], op: impl Fn(float64x2_t) -> float64x2_t) {
    for (input, output) in src.iter().zip(dst) {
        // SAFETY: Each chunk holds four elements for one unaligned NEON access.
        unsafe {
            let values = vld1q_f32(input.as_ptr());

            let lo = op(vcvt_f64_f32(vget_low_f32(values)));
            let hi = op(vcvt_high_f64_f32(values));

            let result = vcvt_high_f32_f64(vcvt_f32_f64(lo), hi);
            vst1q_f32(output.as_mut_ptr(), result);
        }
    }
}

#[inline]
pub(crate) fn linear_scale_f64(src: &[f64], dst: &mut [f64], scale: f64, divide: bool) {
    if sve::has_sve() {
        // SAFETY: `sve::has_sve()` verified AArch64 SVE support at compile time or runtime.
        return unsafe { sve::linear_scale_f64(src, dst, scale, divide) };
    }

    assert_eq!(src.len(), dst.len());

    let (src, src_rem) = src.as_chunks::<4>();
    let (dst, dst_rem) = dst.as_chunks_mut::<4>();

    // SAFETY: NEON is mandatory on AArch64.
    unsafe {
        let factor = vdupq_n_f64(scale);

        if divide {
            transform_f64(src, dst, |x| vdivq_f64(x, factor));
        } else {
            transform_f64(src, dst, |x| vmulq_f64(x, factor));
        }
    }

    super::portable::linear_scale_f64(src_rem, dst_rem, scale, divide);
}

#[inline]
pub(crate) fn linear_scale_f32(src: &[f32], dst: &mut [f32], scale: f64, divide: bool) {
    if sve::has_sve() {
        // SAFETY: `sve::has_sve()` verified AArch64 SVE support at compile time or runtime.
        return unsafe { sve::linear_scale_f32(src, dst, scale, divide) };
    }

    assert_eq!(src.len(), dst.len());

    let (src, src_rem) = src.as_chunks::<4>();
    let (dst, dst_rem) = dst.as_chunks_mut::<4>();

    // SAFETY: NEON is mandatory on AArch64.
    unsafe {
        let factor = vdupq_n_f64(scale);

        if divide {
            transform_f32(src, dst, |x| vdivq_f64(x, factor));
        } else {
            transform_f32(src, dst, |x| vmulq_f64(x, factor));
        }
    }

    super::portable::linear_scale_f32(src_rem, dst_rem, scale, divide);
}

#[inline]
pub(crate) fn scale_assign_f32(dst: &mut [f32], scale: f64) {
    let (chunks, rem) = dst.as_chunks_mut::<4>();

    // SAFETY: NEON is mandatory on AArch64; each chunk holds 4 contiguous `f32` elements.
    unsafe {
        let factor = vdupq_n_f64(scale);

        for chunk in chunks {
            let values = vld1q_f32(chunk.as_ptr());
            let lo = vmulq_f64(vcvt_f64_f32(vget_low_f32(values)), factor);
            let hi = vmulq_f64(vcvt_high_f64_f32(values), factor);
            let result = vcvt_high_f32_f64(vcvt_f32_f64(lo), hi);

            vst1q_f32(chunk.as_mut_ptr(), result);
        }
    }

    super::portable::scale_assign_f32(rem, scale);
}

#[inline]
pub(crate) fn affine_f64(src: &[f64], dst: &mut [f64], scale: f64, offset: f64, inverse: bool) {
    if sve::has_sve() {
        // SAFETY: `sve::has_sve()` verified AArch64 SVE support at compile time or runtime.
        return unsafe { sve::affine_f64(src, dst, scale, offset, inverse) };
    }

    assert_eq!(src.len(), dst.len());

    let (src, src_rem) = src.as_chunks::<4>();
    let (dst, dst_rem) = dst.as_chunks_mut::<4>();

    // SAFETY: NEON is mandatory on AArch64.
    unsafe {
        let factor = vdupq_n_f64(scale);
        let shift = vdupq_n_f64(offset);

        if inverse {
            if scale == 1.0 {
                transform_f64(src, dst, |x| vsubq_f64(x, shift));
            } else {
                transform_f64(src, dst, |x| vdivq_f64(vsubq_f64(x, shift), factor));
            }
        } else if scale == 1.0 {
            transform_f64(src, dst, |x| vaddq_f64(x, shift));
        } else {
            transform_f64(src, dst, |x| vaddq_f64(vmulq_f64(x, factor), shift));
        }
    }

    super::portable::affine_f64(src_rem, dst_rem, scale, offset, inverse);
}

#[inline]
pub(crate) fn affine_f32(src: &[f32], dst: &mut [f32], scale: f64, offset: f64, inverse: bool) {
    if sve::has_sve() {
        // SAFETY: `sve::has_sve()` verified AArch64 SVE support at compile time or runtime.
        return unsafe { sve::affine_f32(src, dst, scale, offset, inverse) };
    }

    assert_eq!(src.len(), dst.len());

    let (src, src_rem) = src.as_chunks::<4>();
    let (dst, dst_rem) = dst.as_chunks_mut::<4>();

    // SAFETY: NEON is mandatory on AArch64.
    unsafe {
        let factor = vdupq_n_f64(scale);
        let shift = vdupq_n_f64(offset);

        if inverse {
            if scale == 1.0 {
                transform_f32(src, dst, |x| vsubq_f64(x, shift));
            } else {
                transform_f32(src, dst, |x| vdivq_f64(vsubq_f64(x, shift), factor));
            }
        } else if scale == 1.0 {
            transform_f32(src, dst, |x| vaddq_f64(x, shift));
        } else {
            transform_f32(src, dst, |x| vaddq_f64(vmulq_f64(x, factor), shift));
        }
    }

    super::portable::affine_f32(src_rem, dst_rem, scale, offset, inverse);
}

#[inline]
pub(crate) fn axpy_f64(a: f64, x: &[f64], y: &mut [f64]) {
    if sve::has_sve() {
        // SAFETY: `sve::has_sve()` verified AArch64 SVE support at compile time or runtime.
        return unsafe { sve::axpy_f64(a, x, y) };
    }

    assert_eq!(x.len(), y.len());

    let (x_chunks, x_rem) = x.as_chunks::<4>();
    let (y_chunks, y_rem) = y.as_chunks_mut::<4>();

    // SAFETY: NEON is mandatory on AArch64; each chunk holds 4 elements.
    unsafe {
        let va = vdupq_n_f64(a);

        for (xc, yc) in x_chunks.iter().zip(y_chunks) {
            let x0 = vld1q_f64(xc.as_ptr());
            let x1 = vld1q_f64(xc.as_ptr().add(2));
            let y0 = vld1q_f64(yc.as_ptr());
            let y1 = vld1q_f64(yc.as_ptr().add(2));

            vst1q_f64(yc.as_mut_ptr(), vaddq_f64(vmulq_f64(va, x0), y0));
            vst1q_f64(yc.as_mut_ptr().add(2), vaddq_f64(vmulq_f64(va, x1), y1));
        }
    }

    super::portable::axpy_f64(a, x_rem, y_rem);
}

#[inline]
pub(crate) fn axpy_f32(a: f32, x: &[f32], y: &mut [f32]) {
    if sve::has_sve() {
        // SAFETY: `sve::has_sve()` verified AArch64 SVE support at compile time or runtime.
        return unsafe { sve::axpy_f32(a, x, y) };
    }

    assert_eq!(x.len(), y.len());

    let (x_chunks, x_rem) = x.as_chunks::<4>();
    let (y_chunks, y_rem) = y.as_chunks_mut::<4>();

    // SAFETY: NEON is mandatory on AArch64; each chunk holds 4 elements.
    unsafe {
        let va = vdupq_n_f32(a);

        for (xc, yc) in x_chunks.iter().zip(y_chunks) {
            let vx = vld1q_f32(xc.as_ptr());
            let vy = vld1q_f32(yc.as_ptr());

            vst1q_f32(yc.as_mut_ptr(), vaddq_f32(vmulq_f32(va, vx), vy));
        }
    }

    super::portable::axpy_f32(a, x_rem, y_rem);
}

#[inline]
pub(crate) fn axpby_f64(a: f64, x: &[f64], b: f64, y: &[f64], dst: &mut [f64]) {
    if sve::has_sve() {
        // SAFETY: `sve::has_sve()` verified AArch64 SVE support at compile time or runtime.
        return unsafe { sve::axpby_f64(a, x, b, y, dst) };
    }

    assert_eq!(x.len(), y.len());
    assert_eq!(x.len(), dst.len());

    let (x_chunks, x_rem) = x.as_chunks::<4>();
    let (y_chunks, y_rem) = y.as_chunks::<4>();
    let (d_chunks, d_rem) = dst.as_chunks_mut::<4>();

    // SAFETY: NEON is mandatory on AArch64; each chunk holds 4 elements.
    unsafe {
        let va = vdupq_n_f64(a);
        let vb = vdupq_n_f64(b);

        for ((xc, yc), dc) in x_chunks.iter().zip(y_chunks).zip(d_chunks) {
            let x0 = vld1q_f64(xc.as_ptr());
            let x1 = vld1q_f64(xc.as_ptr().add(2));
            let y0 = vld1q_f64(yc.as_ptr());
            let y1 = vld1q_f64(yc.as_ptr().add(2));

            vst1q_f64(
                dc.as_mut_ptr(),
                vaddq_f64(vmulq_f64(va, x0), vmulq_f64(vb, y0)),
            );
            vst1q_f64(
                dc.as_mut_ptr().add(2),
                vaddq_f64(vmulq_f64(va, x1), vmulq_f64(vb, y1)),
            );
        }
    }

    super::portable::axpby_f64(a, x_rem, b, y_rem, d_rem);
}

#[inline]
pub(crate) fn axpby_f32(a: f32, x: &[f32], b: f32, y: &[f32], dst: &mut [f32]) {
    if sve::has_sve() {
        // SAFETY: `sve::has_sve()` verified AArch64 SVE support at compile time or runtime.
        return unsafe { sve::axpby_f32(a, x, b, y, dst) };
    }

    assert_eq!(x.len(), y.len());
    assert_eq!(x.len(), dst.len());

    let (x_chunks, x_rem) = x.as_chunks::<4>();
    let (y_chunks, y_rem) = y.as_chunks::<4>();
    let (d_chunks, d_rem) = dst.as_chunks_mut::<4>();

    // SAFETY: NEON is mandatory on AArch64; each chunk holds 4 elements.
    unsafe {
        let va = vdupq_n_f32(a);
        let vb = vdupq_n_f32(b);

        for ((xc, yc), dc) in x_chunks.iter().zip(y_chunks).zip(d_chunks) {
            let vx = vld1q_f32(xc.as_ptr());
            let vy = vld1q_f32(yc.as_ptr());

            vst1q_f32(
                dc.as_mut_ptr(),
                vaddq_f32(vmulq_f32(va, vx), vmulq_f32(vb, vy)),
            );
        }
    }

    super::portable::axpby_f32(a, x_rem, b, y_rem, d_rem);
}

#[inline]
pub(crate) fn fma_f64(a: &[f64], b: &[f64], c: &[f64], dst: &mut [f64]) {
    if sve::has_sve() {
        // SAFETY: `sve::has_sve()` verified AArch64 SVE support at compile time or runtime.
        return unsafe { sve::fma_f64(a, b, c, dst) };
    }

    assert_eq!(a.len(), b.len());
    assert_eq!(a.len(), c.len());
    assert_eq!(a.len(), dst.len());

    let (a_chunks, a_rem) = a.as_chunks::<4>();
    let (b_chunks, b_rem) = b.as_chunks::<4>();
    let (c_chunks, c_rem) = c.as_chunks::<4>();
    let (d_chunks, d_rem) = dst.as_chunks_mut::<4>();

    // SAFETY: NEON FMA (`vfmaq_f64`) is mandatory on AArch64; each chunk holds 4 elements.
    unsafe {
        for (((ac, bc), cc), dc) in a_chunks.iter().zip(b_chunks).zip(c_chunks).zip(d_chunks) {
            let r0 = vfmaq_f64(
                vld1q_f64(cc.as_ptr()),
                vld1q_f64(ac.as_ptr()),
                vld1q_f64(bc.as_ptr()),
            );
            let r1 = vfmaq_f64(
                vld1q_f64(cc.as_ptr().add(2)),
                vld1q_f64(ac.as_ptr().add(2)),
                vld1q_f64(bc.as_ptr().add(2)),
            );

            vst1q_f64(dc.as_mut_ptr(), r0);
            vst1q_f64(dc.as_mut_ptr().add(2), r1);
        }
    }

    super::portable::fma_f64(a_rem, b_rem, c_rem, d_rem);
}

#[inline]
pub(crate) fn fma_f32(a: &[f32], b: &[f32], c: &[f32], dst: &mut [f32]) {
    if sve::has_sve() {
        // SAFETY: `sve::has_sve()` verified AArch64 SVE support at compile time or runtime.
        return unsafe { sve::fma_f32(a, b, c, dst) };
    }

    assert_eq!(a.len(), b.len());
    assert_eq!(a.len(), c.len());
    assert_eq!(a.len(), dst.len());

    let (a_chunks, a_rem) = a.as_chunks::<4>();
    let (b_chunks, b_rem) = b.as_chunks::<4>();
    let (c_chunks, c_rem) = c.as_chunks::<4>();
    let (d_chunks, d_rem) = dst.as_chunks_mut::<4>();

    // SAFETY: NEON FMA (`vfmaq_f32`) is mandatory on AArch64; each chunk holds 4 elements.
    unsafe {
        for (((ac, bc), cc), dc) in a_chunks.iter().zip(b_chunks).zip(c_chunks).zip(d_chunks) {
            let r = vfmaq_f32(
                vld1q_f32(cc.as_ptr()),
                vld1q_f32(ac.as_ptr()),
                vld1q_f32(bc.as_ptr()),
            );

            vst1q_f32(dc.as_mut_ptr(), r);
        }
    }

    super::portable::fma_f32(a_rem, b_rem, c_rem, d_rem);
}

#[inline]
pub(crate) fn abs_f64(src: &[f64], dst: &mut [f64]) {
    if sve::has_sve() {
        // SAFETY: `sve::has_sve()` verified AArch64 SVE support at compile time or runtime.
        return unsafe { sve::abs_f64(src, dst) };
    }

    assert_eq!(src.len(), dst.len());

    let (src_chunks, src_rem) = src.as_chunks::<4>();
    let (dst_chunks, dst_rem) = dst.as_chunks_mut::<4>();

    // SAFETY: NEON `vabsq_f64` clears the sign bit without exceptions.
    unsafe {
        transform_f64(src_chunks, dst_chunks, |x| vabsq_f64(x));
    }

    super::portable::abs_f64(src_rem, dst_rem);
}

#[inline]
pub(crate) fn abs_f32(src: &[f32], dst: &mut [f32]) {
    if sve::has_sve() {
        // SAFETY: `sve::has_sve()` verified AArch64 SVE support at compile time or runtime.
        return unsafe { sve::abs_f32(src, dst) };
    }

    assert_eq!(src.len(), dst.len());

    let (src_chunks, src_rem) = src.as_chunks::<4>();
    let (dst_chunks, dst_rem) = dst.as_chunks_mut::<4>();

    // SAFETY: NEON `vabsq_f32` clears the sign bit without exceptions.
    unsafe {
        for (input, output) in src_chunks.iter().zip(dst_chunks) {
            vst1q_f32(output.as_mut_ptr(), vabsq_f32(vld1q_f32(input.as_ptr())));
        }
    }

    super::portable::abs_f32(src_rem, dst_rem);
}

#[inline]
pub(crate) fn clamp_f64(src: &[f64], dst: &mut [f64], lo: f64, hi: f64) {
    if sve::has_sve() {
        // SAFETY: `sve::has_sve()` verified AArch64 SVE support at compile time or runtime.
        return unsafe { sve::clamp_f64(src, dst, lo, hi) };
    }

    assert_eq!(src.len(), dst.len());

    let (src_chunks, src_rem) = src.as_chunks::<4>();
    let (dst_chunks, dst_rem) = dst.as_chunks_mut::<4>();

    // SAFETY: NEON comparisons return false for NaN, matching `if x < lo { lo } else if x > hi { hi } else { x }`.
    unsafe {
        let vlo = vdupq_n_f64(lo);
        let vhi = vdupq_n_f64(hi);

        transform_f64(src_chunks, dst_chunks, |x| {
            let lt = vcltq_f64(x, vlo);
            let gt = vcgtq_f64(x, vhi);
            vbslq_f64(gt, vhi, vbslq_f64(lt, vlo, x))
        });
    }

    super::portable::clamp_f64(src_rem, dst_rem, lo, hi);
}

#[inline]
pub(crate) fn clamp_f32(src: &[f32], dst: &mut [f32], lo: f32, hi: f32) {
    if sve::has_sve() {
        // SAFETY: `sve::has_sve()` verified AArch64 SVE support at compile time or runtime.
        return unsafe { sve::clamp_f32(src, dst, lo, hi) };
    }

    assert_eq!(src.len(), dst.len());

    let (src_chunks, src_rem) = src.as_chunks::<4>();
    let (dst_chunks, dst_rem) = dst.as_chunks_mut::<4>();

    // SAFETY: NEON comparisons return false for NaN, matching portable `clamp_f32`.
    unsafe {
        let vlo = vdupq_n_f32(lo);
        let vhi = vdupq_n_f32(hi);

        for (input, output) in src_chunks.iter().zip(dst_chunks) {
            let x = vld1q_f32(input.as_ptr());
            let lt = vcltq_f32(x, vlo);
            let gt = vcgtq_f32(x, vhi);

            vst1q_f32(
                output.as_mut_ptr(),
                vbslq_f32(gt, vhi, vbslq_f32(lt, vlo, x)),
            );
        }
    }

    super::portable::clamp_f32(src_rem, dst_rem, lo, hi);
}

#[inline]
pub(crate) fn prefix_sum_f64(src: &[f64], dst: &mut [f64]) {
    super::portable::prefix_sum_f64(src, dst);
}

#[inline]
pub(crate) fn prefix_sum_f32(src: &[f32], dst: &mut [f32]) {
    super::portable::prefix_sum_f32(src, dst);
}

#[inline]
pub(crate) fn all_finite_f64(values: &[f64]) -> bool {
    if sve::has_sve() {
        // SAFETY: `sve::has_sve()` verified AArch64 SVE support at compile time or runtime.
        return unsafe { sve::all_finite_f64(values) };
    }

    let (chunks, rem) = values.as_chunks::<4>();

    // SAFETY: reading 4 `f64` values as two `uint64x2_t` bitvectors performs no FP arithmetic
    // and tests exponent bits directly without FTZ/DAZ sensitivity.
    unsafe {
        let mask = vdupq_n_u64(F64_EXP_MASK);

        for chunk in chunks {
            let p = chunk.as_ptr().cast::<u64>();
            let b0 = vceqq_u64(vandq_u64(vld1q_u64(p), mask), mask);
            let b1 = vceqq_u64(vandq_u64(vld1q_u64(p.add(2)), mask), mask);
            let any_bad = vorrq_u64(b0, b1);

            if (vgetq_lane_u64::<0>(any_bad) | vgetq_lane_u64::<1>(any_bad)) != 0 {
                return false;
            }
        }
    }

    super::portable::all_finite_f64(rem)
}

#[inline]
pub(crate) fn all_finite_f32(values: &[f32]) -> bool {
    if sve::has_sve() {
        // SAFETY: `sve::has_sve()` verified AArch64 SVE support at compile time or runtime.
        return unsafe { sve::all_finite_f32(values) };
    }

    let (chunks, rem) = values.as_chunks::<4>();

    // SAFETY: reading 4 `f32` values as one `uint32x4_t` bitvector tests exponent bits directly.
    unsafe {
        let mask = vdupq_n_u32(F32_EXP_MASK);

        for chunk in chunks {
            let v = vld1q_u32(chunk.as_ptr().cast::<u32>());
            let bad = vceqq_u32(vandq_u32(v, mask), mask);

            if vmaxvq_u32(bad) != 0 {
                return false;
            }
        }
    }

    super::portable::all_finite_f32(rem)
}

#[inline]
pub(crate) fn min_max_f64(values: &[f64]) -> Option<(f64, f64)> {
    if values.is_empty() {
        return None;
    }

    let (chunks, rem) = values.as_chunks::<4>();

    // SAFETY: Each chunk (including the padded tail) contains two full pairs of f64 values.
    unsafe {
        let nan = vdupq_n_f64(f64::NAN);
        let mut min_lo = nan;
        let mut min_hi = nan;
        let mut max_lo = nan;
        let mut max_hi = nan;

        let quiet = |x| vmaxq_f64(x, x);

        let mut update = |chunk: &[f64; 4]| {
            let lo = quiet(vld1q_f64(chunk.as_ptr()));
            let hi = quiet(vld1q_f64(chunk.as_ptr().add(2)));

            min_lo = vminnmq_f64(min_lo, lo);
            min_hi = vminnmq_f64(min_hi, hi);
            max_lo = vmaxnmq_f64(max_lo, lo);
            max_hi = vmaxnmq_f64(max_hi, hi);
        };

        for chunk in chunks {
            update(chunk);
        }

        if !rem.is_empty() {
            let mut tail = [f64::NAN; 4];
            tail[..rem.len()].copy_from_slice(rem);
            update(&tail);
        }

        let mut final_min = vminnmvq_f64(vminnmq_f64(min_lo, min_hi));
        let mut final_max = vmaxnmvq_f64(vmaxnmq_f64(max_lo, max_hi));

        if final_min.is_nan() {
            final_min = f64::NAN;
        }

        if final_max.is_nan() {
            final_max = f64::NAN;
        }

        Some((final_min, final_max))
    }
}

#[inline]
pub(crate) fn min_max_f32(values: &[f32]) -> Option<(f32, f32)> {
    if values.is_empty() {
        return None;
    }

    let (chunks, rem) = values.as_chunks::<4>();

    // SAFETY: Each chunk (including the padded tail) holds four f32 values.
    unsafe {
        let nan = vdupq_n_f32(f32::NAN);
        let mut vmin = nan;
        let mut vmax = nan;

        let mut update = |chunk: &[f32; 4]| {
            let x = vld1q_f32(chunk.as_ptr());
            let x = vmaxq_f32(x, x);

            vmin = vminnmq_f32(vmin, x);
            vmax = vmaxnmq_f32(vmax, x);
        };

        for chunk in chunks {
            update(chunk);
        }

        if !rem.is_empty() {
            let mut tail = [f32::NAN; 4];
            tail[..rem.len()].copy_from_slice(rem);
            update(&tail);
        }

        let mut final_min = vminnmvq_f32(vmin);
        let mut final_max = vmaxnmvq_f32(vmax);

        if final_min.is_nan() {
            final_min = f32::NAN;
        }

        if final_max.is_nan() {
            final_max = f32::NAN;
        }

        Some((final_min, final_max))
    }
}

#[inline]
pub(crate) fn max_abs_f64(values: &[f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }

    let (chunks, rem) = values.as_chunks::<4>();

    // SAFETY: Each chunk (including the padded tail) contains two full pairs of f64 values.
    unsafe {
        let nan = vdupq_n_f64(f64::NAN);
        let mut max_lo = nan;
        let mut max_hi = nan;

        let quiet_abs = |x| vmaxq_f64(vabsq_f64(x), vabsq_f64(x));

        let mut update = |chunk: &[f64; 4]| {
            let lo = quiet_abs(vld1q_f64(chunk.as_ptr()));
            let hi = quiet_abs(vld1q_f64(chunk.as_ptr().add(2)));

            max_lo = vmaxnmq_f64(max_lo, lo);
            max_hi = vmaxnmq_f64(max_hi, hi);
        };

        for chunk in chunks {
            update(chunk);
        }

        if !rem.is_empty() {
            let mut tail = [f64::NAN; 4];
            tail[..rem.len()].copy_from_slice(rem);
            update(&tail);
        }

        let mut final_max = vmaxnmvq_f64(vmaxnmq_f64(max_lo, max_hi));

        if final_max.is_nan() {
            final_max = f64::NAN;
        }

        Some(final_max)
    }
}

#[inline]
pub(crate) fn max_abs_f32(values: &[f32]) -> Option<f32> {
    if values.is_empty() {
        return None;
    }

    let (chunks, rem) = values.as_chunks::<4>();

    // SAFETY: Each chunk (including the padded tail) holds four f32 values.
    unsafe {
        let nan = vdupq_n_f32(f32::NAN);
        let mut vmax = nan;

        let mut update = |chunk: &[f32; 4]| {
            let a = vabsq_f32(vld1q_f32(chunk.as_ptr()));
            let a = vmaxq_f32(a, a);

            vmax = vmaxnmq_f32(vmax, a);
        };

        for chunk in chunks {
            update(chunk);
        }

        if !rem.is_empty() {
            let mut tail = [f32::NAN; 4];
            tail[..rem.len()].copy_from_slice(rem);
            update(&tail);
        }

        let mut final_max = vmaxnmvq_f32(vmax);

        if final_max.is_nan() {
            final_max = f32::NAN;
        }

        Some(final_max)
    }
}

/// Perform one 2-lane `float64x2_t` Neumaier compensated update matching scalar `Compensated::add`.
#[inline(always)]
unsafe fn neumaier_step_f64x2(
    sum: &mut float64x2_t,
    corr: &mut float64x2_t,
    val: float64x2_t,
    max_finite: float64x2_t,
    zero: float64x2_t,
) {
    // SAFETY: caller guarantees `aarch64` NEON availability.
    unsafe {
        let next = vaddq_f64(*sum, val);
        let sum_ge_val = vcageq_f64(*sum, val);
        let big = vbslq_f64(sum_ge_val, *sum, val);
        let small = vbslq_f64(sum_ge_val, val, *sum);
        let err = vaddq_f64(vsubq_f64(big, next), small);
        let is_finite = vcaleq_f64(next, max_finite);

        *corr = vbslq_f64(is_finite, vaddq_f64(*corr, err), zero);
        *sum = next;
    }
}

/// Perform one 4-lane `float32x4_t` Neumaier compensated update matching scalar `Compensated::add`.
#[inline(always)]
unsafe fn neumaier_step_f32x4(
    sum: &mut float32x4_t,
    corr: &mut float32x4_t,
    val: float32x4_t,
    max_finite: float32x4_t,
    zero: float32x4_t,
) {
    // SAFETY: caller guarantees `aarch64` NEON availability.
    unsafe {
        let next = vaddq_f32(*sum, val);
        let sum_ge_val = vcageq_f32(*sum, val);
        let big = vbslq_f32(sum_ge_val, *sum, val);
        let small = vbslq_f32(sum_ge_val, val, *sum);
        let err = vaddq_f32(vsubq_f32(big, next), small);
        let is_finite = vcaleq_f32(next, max_finite);

        *corr = vbslq_f32(is_finite, vaddq_f32(*corr, err), zero);
        *sum = next;
    }
}

#[inline]
pub(crate) fn sum_blocked_neumaier_f64(values: &[f64]) -> f64 {
    let (chunks, rem) = values.as_chunks::<4>();
    let mut sums = [0.0_f64; 4];
    let mut corrs = [0.0_f64; 4];

    // SAFETY: `aarch64` NEON vector loads/stores over validated 4-element chunks.
    unsafe {
        let zero = vdupq_n_f64(0.0);
        let max_fin = vdupq_n_f64(f64::MAX);
        let mut s0 = zero;
        let mut s1 = zero;
        let mut c0 = zero;
        let mut c1 = zero;

        for chunk in chunks {
            let p = chunk.as_ptr();
            neumaier_step_f64x2(&mut s0, &mut c0, vld1q_f64(p), max_fin, zero);
            neumaier_step_f64x2(&mut s1, &mut c1, vld1q_f64(p.add(2)), max_fin, zero);
        }

        vst1q_f64(sums.as_mut_ptr(), s0);
        vst1q_f64(sums.as_mut_ptr().add(2), s1);
        vst1q_f64(corrs.as_mut_ptr(), c0);
        vst1q_f64(corrs.as_mut_ptr().add(2), c1);
    }

    let mut state = BlockedCompensated::from_lanes(sums, corrs);

    for &v in rem {
        state.add(v);
    }

    state.total()
}

#[inline]
pub(crate) fn sum_blocked_neumaier_f32(values: &[f32]) -> f32 {
    let (chunks, rem) = values.as_chunks::<4>();
    let mut sums = [0.0_f32; 4];
    let mut corrs = [0.0_f32; 4];

    // SAFETY: `aarch64` NEON vector loads/stores over validated 4-element chunks.
    unsafe {
        let zero = vdupq_n_f32(0.0);
        let max_fin = vdupq_n_f32(f32::MAX);
        let mut s = zero;
        let mut c = zero;

        for chunk in chunks {
            neumaier_step_f32x4(&mut s, &mut c, vld1q_f32(chunk.as_ptr()), max_fin, zero);
        }

        vst1q_f32(sums.as_mut_ptr(), s);
        vst1q_f32(corrs.as_mut_ptr(), c);
    }

    let mut state = BlockedCompensated::from_lanes(sums, corrs);

    for &v in rem {
        state.add(v);
    }

    state.total()
}

#[inline]
pub(crate) fn sum_abs_f64(values: &[f64]) -> f64 {
    let (chunks, rem) = values.as_chunks::<4>();
    let mut sums = [0.0_f64; 4];
    let mut corrs = [0.0_f64; 4];

    // SAFETY: `aarch64` NEON `vabsq_f64` + 4-lane Neumaier compensation.
    unsafe {
        let zero = vdupq_n_f64(0.0);
        let max_fin = vdupq_n_f64(f64::MAX);
        let mut s0 = zero;
        let mut s1 = zero;
        let mut c0 = zero;
        let mut c1 = zero;

        for chunk in chunks {
            let p = chunk.as_ptr();
            neumaier_step_f64x2(&mut s0, &mut c0, vabsq_f64(vld1q_f64(p)), max_fin, zero);
            neumaier_step_f64x2(
                &mut s1,
                &mut c1,
                vabsq_f64(vld1q_f64(p.add(2))),
                max_fin,
                zero,
            );
        }

        vst1q_f64(sums.as_mut_ptr(), s0);
        vst1q_f64(sums.as_mut_ptr().add(2), s1);
        vst1q_f64(corrs.as_mut_ptr(), c0);
        vst1q_f64(corrs.as_mut_ptr().add(2), c1);
    }

    let mut state = BlockedCompensated::from_lanes(sums, corrs);

    for &v in rem {
        state.add(f64::from_bits(v.to_bits() & !(1_u64 << 63)));
    }

    state.total()
}

#[inline]
pub(crate) fn sum_abs_f32(values: &[f32]) -> f32 {
    let (chunks, rem) = values.as_chunks::<4>();
    let mut sums = [0.0_f32; 4];
    let mut corrs = [0.0_f32; 4];

    // SAFETY: `aarch64` NEON `vabsq_f32` + 4-lane Neumaier compensation.
    unsafe {
        let zero = vdupq_n_f32(0.0);
        let max_fin = vdupq_n_f32(f32::MAX);
        let mut s = zero;
        let mut c = zero;

        for chunk in chunks {
            neumaier_step_f32x4(
                &mut s,
                &mut c,
                vabsq_f32(vld1q_f32(chunk.as_ptr())),
                max_fin,
                zero,
            );
        }

        vst1q_f32(sums.as_mut_ptr(), s);
        vst1q_f32(corrs.as_mut_ptr(), c);
    }

    let mut state = BlockedCompensated::from_lanes(sums, corrs);

    for &v in rem {
        state.add(f32::from_bits(v.to_bits() & !(1_u32 << 31)));
    }

    state.total()
}

#[inline]
pub(crate) fn dot_blocked_neumaier_f64(left: &[f64], right: &[f64]) -> f64 {
    assert_eq!(left.len(), right.len());

    let (l_chunks, l_rem) = left.as_chunks::<4>();
    let (r_chunks, r_rem) = right.as_chunks::<4>();
    let mut sums = [0.0_f64; 4];
    let mut corrs = [0.0_f64; 4];

    // SAFETY: `aarch64` NEON vector products + 4-lane Neumaier compensation.
    unsafe {
        let zero = vdupq_n_f64(0.0);
        let max_fin = vdupq_n_f64(f64::MAX);
        let mut s0 = zero;
        let mut s1 = zero;
        let mut c0 = zero;
        let mut c1 = zero;

        for (a, b) in l_chunks.iter().zip(r_chunks) {
            let pa = a.as_ptr();
            let pb = b.as_ptr();
            let p0 = vmulq_f64(vld1q_f64(pa), vld1q_f64(pb));
            let p1 = vmulq_f64(vld1q_f64(pa.add(2)), vld1q_f64(pb.add(2)));

            neumaier_step_f64x2(&mut s0, &mut c0, p0, max_fin, zero);
            neumaier_step_f64x2(&mut s1, &mut c1, p1, max_fin, zero);
        }

        vst1q_f64(sums.as_mut_ptr(), s0);
        vst1q_f64(sums.as_mut_ptr().add(2), s1);
        vst1q_f64(corrs.as_mut_ptr(), c0);
        vst1q_f64(corrs.as_mut_ptr().add(2), c1);
    }

    let mut state = BlockedCompensated::from_lanes(sums, corrs);

    for (&a, &b) in l_rem.iter().zip(r_rem) {
        state.add(a * b);
    }

    state.total()
}

#[inline]
pub(crate) fn dot_blocked_neumaier_f32(left: &[f32], right: &[f32]) -> f32 {
    assert_eq!(left.len(), right.len());

    let (l_chunks, l_rem) = left.as_chunks::<4>();
    let (r_chunks, r_rem) = right.as_chunks::<4>();
    let mut sums = [0.0_f32; 4];
    let mut corrs = [0.0_f32; 4];

    // SAFETY: `aarch64` NEON vector products + 4-lane Neumaier compensation.
    unsafe {
        let zero = vdupq_n_f32(0.0);
        let max_fin = vdupq_n_f32(f32::MAX);
        let mut s = zero;
        let mut c = zero;

        for (a, b) in l_chunks.iter().zip(r_chunks) {
            let prod = vmulq_f32(vld1q_f32(a.as_ptr()), vld1q_f32(b.as_ptr()));
            neumaier_step_f32x4(&mut s, &mut c, prod, max_fin, zero);
        }

        vst1q_f32(sums.as_mut_ptr(), s);
        vst1q_f32(corrs.as_mut_ptr(), c);
    }

    let mut state = BlockedCompensated::from_lanes(sums, corrs);

    for (&a, &b) in l_rem.iter().zip(r_rem) {
        state.add(a * b);
    }

    state.total()
}

#[inline]
fn sum_sq_scaled_f64(values: &[f64], scale: f64) -> f64 {
    let (chunks, rem) = values.as_chunks::<4>();
    let mut sums = [0.0_f64; 4];
    let mut corrs = [0.0_f64; 4];

    // SAFETY: `aarch64` NEON vector squares + 4-lane Neumaier compensation.
    unsafe {
        let zero = vdupq_n_f64(0.0);
        let max_fin = vdupq_n_f64(f64::MAX);
        let mut s0 = zero;
        let mut s1 = zero;
        let mut c0 = zero;
        let mut c1 = zero;

        if scale == 1.0 {
            for chunk in chunks {
                let p = chunk.as_ptr();
                let v0 = vld1q_f64(p);
                let v1 = vld1q_f64(p.add(2));

                neumaier_step_f64x2(&mut s0, &mut c0, vmulq_f64(v0, v0), max_fin, zero);
                neumaier_step_f64x2(&mut s1, &mut c1, vmulq_f64(v1, v1), max_fin, zero);
            }
        } else {
            let vs = vdupq_n_f64(scale);

            for chunk in chunks {
                let p = chunk.as_ptr();
                let v0 = vmulq_f64(vld1q_f64(p), vs);
                let v1 = vmulq_f64(vld1q_f64(p.add(2)), vs);

                neumaier_step_f64x2(&mut s0, &mut c0, vmulq_f64(v0, v0), max_fin, zero);
                neumaier_step_f64x2(&mut s1, &mut c1, vmulq_f64(v1, v1), max_fin, zero);
            }
        }

        vst1q_f64(sums.as_mut_ptr(), s0);
        vst1q_f64(sums.as_mut_ptr().add(2), s1);
        vst1q_f64(corrs.as_mut_ptr(), c0);
        vst1q_f64(corrs.as_mut_ptr().add(2), c1);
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

#[inline]
fn sum_sq_scaled_f32(values: &[f32], scale: f32) -> f32 {
    let (chunks, rem) = values.as_chunks::<4>();
    let mut sums = [0.0_f32; 4];
    let mut corrs = [0.0_f32; 4];

    // SAFETY: `aarch64` NEON vector squares + 4-lane Neumaier compensation.
    unsafe {
        let zero = vdupq_n_f32(0.0);
        let max_fin = vdupq_n_f32(f32::MAX);
        let mut s = zero;
        let mut c = zero;

        if scale == 1.0 {
            for chunk in chunks {
                let v = vld1q_f32(chunk.as_ptr());
                neumaier_step_f32x4(&mut s, &mut c, vmulq_f32(v, v), max_fin, zero);
            }
        } else {
            let vs = vdupq_n_f32(scale);

            for chunk in chunks {
                let v = vmulq_f32(vld1q_f32(chunk.as_ptr()), vs);
                neumaier_step_f32x4(&mut s, &mut c, vmulq_f32(v, v), max_fin, zero);
            }
        }

        vst1q_f32(sums.as_mut_ptr(), s);
        vst1q_f32(corrs.as_mut_ptr(), c);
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

#[inline]
pub(crate) fn norm_l2_f64(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }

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

#[inline]
pub(crate) fn norm_l2_f32(values: &[f32]) -> f32 {
    if values.is_empty() {
        return 0.0;
    }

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

/// Hardware-FMA branchless NEON `TwoProd` + `TwoSum` step on `float64x2_t`.
#[inline(always)]
unsafe fn dot2_step_f64x2(
    p: &mut float64x2_t,
    s: &mut float64x2_t,
    a: float64x2_t,
    b: float64x2_t,
) {
    // SAFETY: NEON FMA is mandatory on AArch64.
    unsafe {
        let h = vmulq_f64(a, b);
        let r = vfmaq_f64(vnegq_f64(h), a, b);
        let np = vaddq_f64(*p, h);
        let v = vsubq_f64(np, *p);
        let q = vaddq_f64(vsubq_f64(*p, vsubq_f64(np, v)), vsubq_f64(h, v));

        *p = np;
        *s = vaddq_f64(*s, vaddq_f64(q, r));
    }
}

/// Hardware-FMA branchless NEON `TwoProd` + `TwoSum` step on `float32x4_t`.
#[inline(always)]
unsafe fn dot2_step_f32x4(
    p: &mut float32x4_t,
    s: &mut float32x4_t,
    a: float32x4_t,
    b: float32x4_t,
) {
    // SAFETY: NEON FMA is mandatory on AArch64.
    unsafe {
        let h = vmulq_f32(a, b);
        let r = vfmaq_f32(vnegq_f32(h), a, b);
        let np = vaddq_f32(*p, h);
        let v = vsubq_f32(np, *p);
        let q = vaddq_f32(vsubq_f32(*p, vsubq_f32(np, v)), vsubq_f32(h, v));

        *p = np;
        *s = vaddq_f32(*s, vaddq_f32(q, r));
    }
}

#[inline]
pub(crate) fn dot2_f64(left: &[f64], right: &[f64]) -> f64 {
    use broomstick_core::compensated::{two_prod, two_sum};

    assert_eq!(left.len(), right.len());

    if left.len() < 16 {
        return super::portable::dot2_f64(left, right);
    }

    let (l_chunks, l_rem) = left.as_chunks::<8>();
    let (r_chunks, r_rem) = right.as_chunks::<8>();
    let mut ps = [0.0_f64; 8];
    let mut ss = [0.0_f64; 8];

    // SAFETY: NEON is mandatory on AArch64; each chunk holds 8 `f64` elements.
    unsafe {
        let a0_init = vld1q_f64(l_chunks[0].as_ptr());
        let b0_init = vld1q_f64(r_chunks[0].as_ptr());
        let a1_init = vld1q_f64(l_chunks[0].as_ptr().add(2));
        let b1_init = vld1q_f64(r_chunks[0].as_ptr().add(2));
        let a2_init = vld1q_f64(l_chunks[0].as_ptr().add(4));
        let b2_init = vld1q_f64(r_chunks[0].as_ptr().add(4));
        let a3_init = vld1q_f64(l_chunks[0].as_ptr().add(6));
        let b3_init = vld1q_f64(r_chunks[0].as_ptr().add(6));

        let mut p0 = vmulq_f64(a0_init, b0_init);
        let mut s0 = vfmaq_f64(vnegq_f64(p0), a0_init, b0_init);
        let mut p1 = vmulq_f64(a1_init, b1_init);
        let mut s1 = vfmaq_f64(vnegq_f64(p1), a1_init, b1_init);
        let mut p2 = vmulq_f64(a2_init, b2_init);
        let mut s2 = vfmaq_f64(vnegq_f64(p2), a2_init, b2_init);
        let mut p3 = vmulq_f64(a3_init, b3_init);
        let mut s3 = vfmaq_f64(vnegq_f64(p3), a3_init, b3_init);

        for (ac, bc) in l_chunks[1..].iter().zip(&r_chunks[1..]) {
            let pa = ac.as_ptr();
            let pb = bc.as_ptr();

            dot2_step_f64x2(&mut p0, &mut s0, vld1q_f64(pa), vld1q_f64(pb));
            dot2_step_f64x2(&mut p1, &mut s1, vld1q_f64(pa.add(2)), vld1q_f64(pb.add(2)));
            dot2_step_f64x2(&mut p2, &mut s2, vld1q_f64(pa.add(4)), vld1q_f64(pb.add(4)));
            dot2_step_f64x2(&mut p3, &mut s3, vld1q_f64(pa.add(6)), vld1q_f64(pb.add(6)));
        }

        vst1q_f64(ps.as_mut_ptr(), p0);
        vst1q_f64(ps.as_mut_ptr().add(2), p1);
        vst1q_f64(ps.as_mut_ptr().add(4), p2);
        vst1q_f64(ps.as_mut_ptr().add(6), p3);
        vst1q_f64(ss.as_mut_ptr(), s0);
        vst1q_f64(ss.as_mut_ptr().add(2), s1);
        vst1q_f64(ss.as_mut_ptr().add(4), s2);
        vst1q_f64(ss.as_mut_ptr().add(6), s3);
    }

    for k in 0..8 {
        if !ps[k].is_finite() || !ss[k].is_finite() {
            return super::portable::dot2_f64(left, right);
        }
    }

    let (p01, q01) = two_sum(ps[0], ps[1]);
    let (p23, q23) = two_sum(ps[2], ps[3]);
    let (p45, q45) = two_sum(ps[4], ps[5]);
    let (p67, q67) = two_sum(ps[6], ps[7]);

    let (p03, q03) = two_sum(p01, p23);
    let (p47, q47) = two_sum(p45, p67);
    let (mut p_acc, q_all) = two_sum(p03, p47);

    let s_lanes = ((ss[0] + ss[1]) + (ss[2] + ss[3])) + ((ss[4] + ss[5]) + (ss[6] + ss[7]));
    let q_lanes = ((q01 + q23) + (q45 + q67)) + ((q03 + q47) + q_all);
    let mut s_acc = s_lanes + q_lanes;

    for (&x, &y) in l_rem.iter().zip(r_rem) {
        let (h, r) = two_prod(x, y);
        let (p_next, q) = two_sum(p_acc, h);

        if p_next.is_finite() {
            s_acc += q + r;
        } else {
            return super::portable::dot2_f64(left, right);
        }

        p_acc = p_next;
    }

    if !p_acc.is_finite() || !s_acc.is_finite() {
        return super::portable::dot2_f64(left, right);
    }

    p_acc + s_acc
}

#[inline]
pub(crate) fn dot2_f32(left: &[f32], right: &[f32]) -> f32 {
    use broomstick_core::compensated::{two_prod, two_sum};

    assert_eq!(left.len(), right.len());

    if left.len() < 32 {
        return super::portable::dot2_f32(left, right);
    }

    let (l_chunks, l_rem) = left.as_chunks::<16>();
    let (r_chunks, r_rem) = right.as_chunks::<16>();
    let mut ps = [0.0_f32; 16];
    let mut ss = [0.0_f32; 16];

    // SAFETY: NEON is mandatory on AArch64; each chunk holds 16 `f32` elements.
    unsafe {
        let a0_init = vld1q_f32(l_chunks[0].as_ptr());
        let b0_init = vld1q_f32(r_chunks[0].as_ptr());
        let a1_init = vld1q_f32(l_chunks[0].as_ptr().add(4));
        let b1_init = vld1q_f32(r_chunks[0].as_ptr().add(4));
        let a2_init = vld1q_f32(l_chunks[0].as_ptr().add(8));
        let b2_init = vld1q_f32(r_chunks[0].as_ptr().add(8));
        let a3_init = vld1q_f32(l_chunks[0].as_ptr().add(12));
        let b3_init = vld1q_f32(r_chunks[0].as_ptr().add(12));

        let mut p0 = vmulq_f32(a0_init, b0_init);
        let mut s0 = vfmaq_f32(vnegq_f32(p0), a0_init, b0_init);
        let mut p1 = vmulq_f32(a1_init, b1_init);
        let mut s1 = vfmaq_f32(vnegq_f32(p1), a1_init, b1_init);
        let mut p2 = vmulq_f32(a2_init, b2_init);
        let mut s2 = vfmaq_f32(vnegq_f32(p2), a2_init, b2_init);
        let mut p3 = vmulq_f32(a3_init, b3_init);
        let mut s3 = vfmaq_f32(vnegq_f32(p3), a3_init, b3_init);

        for (ac, bc) in l_chunks[1..].iter().zip(&r_chunks[1..]) {
            let pa = ac.as_ptr();
            let pb = bc.as_ptr();

            dot2_step_f32x4(&mut p0, &mut s0, vld1q_f32(pa), vld1q_f32(pb));
            dot2_step_f32x4(&mut p1, &mut s1, vld1q_f32(pa.add(4)), vld1q_f32(pb.add(4)));
            dot2_step_f32x4(&mut p2, &mut s2, vld1q_f32(pa.add(8)), vld1q_f32(pb.add(8)));
            dot2_step_f32x4(
                &mut p3,
                &mut s3,
                vld1q_f32(pa.add(12)),
                vld1q_f32(pb.add(12)),
            );
        }

        vst1q_f32(ps.as_mut_ptr(), p0);
        vst1q_f32(ps.as_mut_ptr().add(4), p1);
        vst1q_f32(ps.as_mut_ptr().add(8), p2);
        vst1q_f32(ps.as_mut_ptr().add(12), p3);
        vst1q_f32(ss.as_mut_ptr(), s0);
        vst1q_f32(ss.as_mut_ptr().add(4), s1);
        vst1q_f32(ss.as_mut_ptr().add(8), s2);
        vst1q_f32(ss.as_mut_ptr().add(12), s3);
    }

    for k in 0..16 {
        if !ps[k].is_finite() || !ss[k].is_finite() {
            return super::portable::dot2_f32(left, right);
        }
    }

    let mut p_acc = ps[0];
    let mut s_acc = ss[0];

    for k in 1..16 {
        let (np, q) = two_sum(p_acc, ps[k]);
        p_acc = np;
        s_acc += q + ss[k];
    }

    for (&x, &y) in l_rem.iter().zip(r_rem) {
        let (h, r) = two_prod(x, y);
        let (p_next, q) = two_sum(p_acc, h);

        if p_next.is_finite() {
            s_acc += q + r;
        } else {
            return super::portable::dot2_f32(left, right);
        }

        p_acc = p_next;
    }

    if !p_acc.is_finite() || !s_acc.is_finite() {
        return super::portable::dot2_f32(left, right);
    }

    p_acc + s_acc
}

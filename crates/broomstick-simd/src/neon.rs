//! `aarch64` ARM NEON 4-lane vector kernels matching [`super::portable`] bit-for-bit.
#![deny(unsafe_op_in_unsafe_fn)]

use core::arch::aarch64::*;

use broomstick_sum::lanes::BlockedCompensated;

use super::{F32_EXP_MASK, F64_EXP_MASK};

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
    assert_eq!(src.len(), dst.len());

    let (src, src_rem) = src.as_chunks::<4>();
    let (dst, dst_rem) = dst.as_chunks_mut::<4>();

    // SAFETY: NEON is available on AArch64.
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
    assert_eq!(src.len(), dst.len());

    let (src, src_rem) = src.as_chunks::<4>();
    let (dst, dst_rem) = dst.as_chunks_mut::<4>();

    // SAFETY: NEON is available on AArch64.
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
pub(crate) fn affine_f64(src: &[f64], dst: &mut [f64], scale: f64, offset: f64, inverse: bool) {
    assert_eq!(src.len(), dst.len());

    let (src, src_rem) = src.as_chunks::<4>();
    let (dst, dst_rem) = dst.as_chunks_mut::<4>();

    // SAFETY: NEON is available on AArch64.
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
    assert_eq!(src.len(), dst.len());

    let (src, src_rem) = src.as_chunks::<4>();
    let (dst, dst_rem) = dst.as_chunks_mut::<4>();

    // SAFETY: NEON is available on AArch64.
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
pub(crate) fn all_finite_f64(values: &[f64]) -> bool {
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

    // SAFETY: Each chunk (including the padded tail) contains two full
    // pairs of f64 values. NEON is available on AArch64.
    unsafe {
        let nan = vdupq_n_f64(f64::NAN);
        let mut min_lo = nan;
        let mut min_hi = nan;
        let mut max_lo = nan;
        let mut max_hi = nan;

        // FMINNM and FMAXNM ignore quiet NaNs, but a signaling NaN
        // would replace a previously accumulated finite extremum. FMAX
        // with itself quiets a NaN and leaves all numeric lanes unchanged.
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

        // Canonicalize quiet NaN bit pattern when every element in the slice was NaN.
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

    // SAFETY: Each chunk (including the padded tail) holds four f32
    // values. NEON is available on AArch64.
    unsafe {
        let nan = vdupq_n_f32(f32::NAN);
        let mut vmin = nan;
        let mut vmax = nan;

        let mut update = |chunk: &[f32; 4]| {
            let x = vld1q_f32(chunk.as_ptr());

            // Quiet signaling NaNs before the numeric min/max operations.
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

        // `facge` (`vcageq_f64`) computes `|sum| >= |val|` in a single instruction.
        let sum_ge_val = vcageq_f64(*sum, val);
        let big = vbslq_f64(sum_ge_val, *sum, val);
        let small = vbslq_f64(sum_ge_val, val, *sum);
        let err = vaddq_f64(vsubq_f64(big, next), small);

        // `|next| <= f64::MAX` is true iff `next` is finite (false for +/-Inf and NaN).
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

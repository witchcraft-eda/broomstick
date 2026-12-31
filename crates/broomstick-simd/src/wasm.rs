//! `wasm32` `simd128` 4-lane vector kernels matching [`super::portable`] bit-for-bit.
#![deny(unsafe_op_in_unsafe_fn)]

use core::arch::wasm32::*;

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
fn transform_f64(src: &[[f64; 4]], dst: &mut [[f64; 4]], op: impl Fn(v128) -> v128) {
    for (input, output) in src.iter().zip(dst) {
        // SAFETY: Each chunk holds 4 `f64` elements for two unaligned 128-bit accesses.
        unsafe {
            let p = input.as_ptr().cast::<v128>();
            let q = output.as_mut_ptr().cast::<v128>();
            let lo = op(v128_load(p));
            let hi = op(v128_load(p.add(1)));

            v128_store(q, lo);
            v128_store(q.add(1), hi);
        }
    }
}

#[inline(always)]
fn transform_f32_wide(src: &[[f32; 4]], dst: &mut [[f32; 4]], op: impl Fn(v128) -> v128) {
    for (input, output) in src.iter().zip(dst) {
        // SAFETY: Each chunk holds 4 `f32` elements; widen pairs to `f64x2` and demote back.
        unsafe {
            let v = v128_load(input.as_ptr().cast::<v128>());
            let hi_src = u32x4_shuffle::<2, 3, 2, 3>(v, v);
            let lo = op(f64x2_promote_low_f32x4(v));
            let hi = op(f64x2_promote_low_f32x4(hi_src));
            let lo32 = f32x4_demote_f64x2_zero(lo);
            let hi32 = f32x4_demote_f64x2_zero(hi);
            let res = u64x2_shuffle::<0, 2>(lo32, hi32);

            v128_store(output.as_mut_ptr().cast::<v128>(), res);
        }
    }
}

#[inline]
pub(crate) fn linear_scale_f64(src: &[f64], dst: &mut [f64], scale: f64, divide: bool) {
    assert_eq!(src.len(), dst.len());

    let (src, src_rem) = src.as_chunks::<4>();
    let (dst, dst_rem) = dst.as_chunks_mut::<4>();
    let factor = f64x2_splat(scale);

    if divide {
        transform_f64(src, dst, |x| f64x2_div(x, factor));
    } else {
        transform_f64(src, dst, |x| f64x2_mul(x, factor));
    }

    portable::linear_scale_f64(src_rem, dst_rem, scale, divide);
}

#[inline]
pub(crate) fn linear_scale_f32(src: &[f32], dst: &mut [f32], scale: f64, divide: bool) {
    assert_eq!(src.len(), dst.len());

    let (src, src_rem) = src.as_chunks::<4>();
    let (dst, dst_rem) = dst.as_chunks_mut::<4>();
    let factor = f64x2_splat(scale);

    if divide {
        transform_f32_wide(src, dst, |x| f64x2_div(x, factor));
    } else {
        transform_f32_wide(src, dst, |x| f64x2_mul(x, factor));
    }

    portable::linear_scale_f32(src_rem, dst_rem, scale, divide);
}

#[inline]
pub(crate) fn scale_assign_f32(dst: &mut [f32], scale: f64) {
    let (chunks, rem) = dst.as_chunks_mut::<4>();
    let factor = f64x2_splat(scale);

    for chunk in chunks {
        // SAFETY: Each chunk holds 4 contiguous `f32` elements.
        unsafe {
            let p = chunk.as_mut_ptr().cast::<v128>();
            let v = v128_load(p);
            let hi_src = u32x4_shuffle::<2, 3, 2, 3>(v, v);
            let lo = f64x2_mul(f64x2_promote_low_f32x4(v), factor);
            let hi = f64x2_mul(f64x2_promote_low_f32x4(hi_src), factor);
            let lo32 = f32x4_demote_f64x2_zero(lo);
            let hi32 = f32x4_demote_f64x2_zero(hi);
            let res = u64x2_shuffle::<0, 2>(lo32, hi32);

            v128_store(p, res);
        }
    }

    portable::scale_assign_f32(rem, scale);
}

#[inline]
pub(crate) fn affine_f64(src: &[f64], dst: &mut [f64], scale: f64, offset: f64, inverse: bool) {
    assert_eq!(src.len(), dst.len());

    let (src, src_rem) = src.as_chunks::<4>();
    let (dst, dst_rem) = dst.as_chunks_mut::<4>();
    let factor = f64x2_splat(scale);
    let shift = f64x2_splat(offset);

    if inverse {
        if scale == 1.0 {
            transform_f64(src, dst, |x| f64x2_sub(x, shift));
        } else {
            transform_f64(src, dst, |x| f64x2_div(f64x2_sub(x, shift), factor));
        }
    } else if scale == 1.0 {
        transform_f64(src, dst, |x| f64x2_add(x, shift));
    } else {
        transform_f64(src, dst, |x| f64x2_add(f64x2_mul(x, factor), shift));
    }

    portable::affine_f64(src_rem, dst_rem, scale, offset, inverse);
}

#[inline]
pub(crate) fn affine_f32(src: &[f32], dst: &mut [f32], scale: f64, offset: f64, inverse: bool) {
    assert_eq!(src.len(), dst.len());

    let (src, src_rem) = src.as_chunks::<4>();
    let (dst, dst_rem) = dst.as_chunks_mut::<4>();
    let factor = f64x2_splat(scale);
    let shift = f64x2_splat(offset);

    if inverse {
        if scale == 1.0 {
            transform_f32_wide(src, dst, |x| f64x2_sub(x, shift));
        } else {
            transform_f32_wide(src, dst, |x| f64x2_div(f64x2_sub(x, shift), factor));
        }
    } else if scale == 1.0 {
        transform_f32_wide(src, dst, |x| f64x2_add(x, shift));
    } else {
        transform_f32_wide(src, dst, |x| f64x2_add(f64x2_mul(x, factor), shift));
    }

    portable::affine_f32(src_rem, dst_rem, scale, offset, inverse);
}

#[inline]
pub(crate) fn axpy_f64(a: f64, x: &[f64], y: &mut [f64]) {
    assert_eq!(x.len(), y.len());

    let (x_chunks, x_rem) = x.as_chunks::<4>();
    let (y_chunks, y_rem) = y.as_chunks_mut::<4>();
    let va = f64x2_splat(a);

    for (xc, yc) in x_chunks.iter().zip(y_chunks) {
        // SAFETY: Each chunk holds 4 `f64` elements for two unaligned 128-bit accesses.
        unsafe {
            let xp = xc.as_ptr().cast::<v128>();
            let yp = yc.as_mut_ptr().cast::<v128>();
            let r0 = f64x2_add(f64x2_mul(va, v128_load(xp)), v128_load(yp));
            let r1 = f64x2_add(f64x2_mul(va, v128_load(xp.add(1))), v128_load(yp.add(1)));

            v128_store(yp, r0);
            v128_store(yp.add(1), r1);
        }
    }

    portable::axpy_f64(a, x_rem, y_rem);
}

#[inline]
pub(crate) fn axpy_f32(a: f32, x: &[f32], y: &mut [f32]) {
    assert_eq!(x.len(), y.len());

    let (x_chunks, x_rem) = x.as_chunks::<4>();
    let (y_chunks, y_rem) = y.as_chunks_mut::<4>();
    let va = f32x4_splat(a);

    for (xc, yc) in x_chunks.iter().zip(y_chunks) {
        // SAFETY: Each chunk holds 4 `f32` elements for one unaligned 128-bit access.
        unsafe {
            let vx = v128_load(xc.as_ptr().cast::<v128>());
            let vy = v128_load(yc.as_ptr().cast::<v128>());

            v128_store(
                yc.as_mut_ptr().cast::<v128>(),
                f32x4_add(f32x4_mul(va, vx), vy),
            );
        }
    }

    portable::axpy_f32(a, x_rem, y_rem);
}

#[inline]
pub(crate) fn axpby_f64(a: f64, x: &[f64], b: f64, y: &[f64], dst: &mut [f64]) {
    assert_eq!(x.len(), y.len());
    assert_eq!(x.len(), dst.len());

    let (x_chunks, x_rem) = x.as_chunks::<4>();
    let (y_chunks, y_rem) = y.as_chunks::<4>();
    let (d_chunks, d_rem) = dst.as_chunks_mut::<4>();
    let va = f64x2_splat(a);
    let vb = f64x2_splat(b);

    for ((xc, yc), dc) in x_chunks.iter().zip(y_chunks).zip(d_chunks) {
        // SAFETY: Each chunk holds 4 `f64` elements for two unaligned 128-bit accesses.
        unsafe {
            let xp = xc.as_ptr().cast::<v128>();
            let yp = yc.as_ptr().cast::<v128>();
            let dp = dc.as_mut_ptr().cast::<v128>();

            v128_store(
                dp,
                f64x2_add(f64x2_mul(va, v128_load(xp)), f64x2_mul(vb, v128_load(yp))),
            );
            v128_store(
                dp.add(1),
                f64x2_add(
                    f64x2_mul(va, v128_load(xp.add(1))),
                    f64x2_mul(vb, v128_load(yp.add(1))),
                ),
            );
        }
    }

    portable::axpby_f64(a, x_rem, b, y_rem, d_rem);
}

#[inline]
pub(crate) fn axpby_f32(a: f32, x: &[f32], b: f32, y: &[f32], dst: &mut [f32]) {
    assert_eq!(x.len(), y.len());
    assert_eq!(x.len(), dst.len());

    let (x_chunks, x_rem) = x.as_chunks::<4>();
    let (y_chunks, y_rem) = y.as_chunks::<4>();
    let (d_chunks, d_rem) = dst.as_chunks_mut::<4>();
    let va = f32x4_splat(a);
    let vb = f32x4_splat(b);

    for ((xc, yc), dc) in x_chunks.iter().zip(y_chunks).zip(d_chunks) {
        // SAFETY: Each chunk holds 4 `f32` elements for one unaligned 128-bit access.
        unsafe {
            let vx = v128_load(xc.as_ptr().cast::<v128>());
            let vy = v128_load(yc.as_ptr().cast::<v128>());

            v128_store(
                dc.as_mut_ptr().cast::<v128>(),
                f32x4_add(f32x4_mul(va, vx), f32x4_mul(vb, vy)),
            );
        }
    }

    portable::axpby_f32(a, x_rem, b, y_rem, d_rem);
}

// WASM simd128 has no single-rounding IEEE FMA instruction; delegate to
// portable `mul_add` to preserve bit-identical single-rounding FMA semantics.
#[inline]
pub(crate) fn fma_f64(a: &[f64], b: &[f64], c: &[f64], dst: &mut [f64]) {
    portable::fma_f64(a, b, c, dst);
}

#[inline]
pub(crate) fn fma_f32(a: &[f32], b: &[f32], c: &[f32], dst: &mut [f32]) {
    portable::fma_f32(a, b, c, dst);
}

#[inline]
pub(crate) fn abs_f64(src: &[f64], dst: &mut [f64]) {
    assert_eq!(src.len(), dst.len());

    let (src_chunks, src_rem) = src.as_chunks::<4>();
    let (dst_chunks, dst_rem) = dst.as_chunks_mut::<4>();

    transform_f64(src_chunks, dst_chunks, |x| f64x2_abs(x));
    portable::abs_f64(src_rem, dst_rem);
}

#[inline]
pub(crate) fn abs_f32(src: &[f32], dst: &mut [f32]) {
    assert_eq!(src.len(), dst.len());

    let (src_chunks, src_rem) = src.as_chunks::<4>();
    let (dst_chunks, dst_rem) = dst.as_chunks_mut::<4>();

    for (input, output) in src_chunks.iter().zip(dst_chunks) {
        // SAFETY: Each chunk holds 4 `f32` elements for one unaligned 128-bit access.
        unsafe {
            let v = v128_load(input.as_ptr().cast::<v128>());
            v128_store(output.as_mut_ptr().cast::<v128>(), f32x4_abs(v));
        }
    }

    portable::abs_f32(src_rem, dst_rem);
}

#[inline]
pub(crate) fn clamp_f64(src: &[f64], dst: &mut [f64], lo: f64, hi: f64) {
    assert_eq!(src.len(), dst.len());

    let (src_chunks, src_rem) = src.as_chunks::<4>();
    let (dst_chunks, dst_rem) = dst.as_chunks_mut::<4>();
    let vlo = f64x2_splat(lo);
    let vhi = f64x2_splat(hi);

    transform_f64(src_chunks, dst_chunks, |x| {
        let lt = f64x2_lt(x, vlo);
        let gt = f64x2_gt(x, vhi);
        v128_bitselect(vhi, v128_bitselect(vlo, x, lt), gt)
    });

    portable::clamp_f64(src_rem, dst_rem, lo, hi);
}

#[inline]
pub(crate) fn clamp_f32(src: &[f32], dst: &mut [f32], lo: f32, hi: f32) {
    assert_eq!(src.len(), dst.len());

    let (src_chunks, src_rem) = src.as_chunks::<4>();
    let (dst_chunks, dst_rem) = dst.as_chunks_mut::<4>();
    let vlo = f32x4_splat(lo);
    let vhi = f32x4_splat(hi);

    for (input, output) in src_chunks.iter().zip(dst_chunks) {
        // SAFETY: Each chunk holds 4 `f32` elements for one unaligned 128-bit access.
        unsafe {
            let x = v128_load(input.as_ptr().cast::<v128>());
            let lt = f32x4_lt(x, vlo);
            let gt = f32x4_gt(x, vhi);

            v128_store(
                output.as_mut_ptr().cast::<v128>(),
                v128_bitselect(vhi, v128_bitselect(vlo, x, lt), gt),
            );
        }
    }

    portable::clamp_f32(src_rem, dst_rem, lo, hi);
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
    let (chunks, rem) = values.as_chunks::<4>();
    let mask = u64x2_splat(F64_EXP_MASK);

    for chunk in chunks {
        // SAFETY: Each chunk holds 4 `f64` elements for two unaligned 128-bit bit loads.
        unsafe {
            let p = chunk.as_ptr().cast::<v128>();
            let b0 = u64x2_eq(v128_and(v128_load(p), mask), mask);
            let b1 = u64x2_eq(v128_and(v128_load(p.add(1)), mask), mask);

            if v128_any_true(v128_or(b0, b1)) {
                return false;
            }
        }
    }

    portable::all_finite_f64(rem)
}

#[inline]
pub(crate) fn all_finite_f32(values: &[f32]) -> bool {
    let (chunks, rem) = values.as_chunks::<4>();
    let mask = u32x4_splat(F32_EXP_MASK);

    for chunk in chunks {
        // SAFETY: Each chunk holds 4 `f32` elements for one unaligned 128-bit bit load.
        unsafe {
            let v = v128_load(chunk.as_ptr().cast::<v128>());
            let bad = u32x4_eq(v128_and(v, mask), mask);

            if v128_any_true(bad) {
                return false;
            }
        }
    }

    portable::all_finite_f32(rem)
}

#[inline(always)]
fn min_num_f64x2(a: v128, b: v128, zero: v128) -> v128 {
    let a_nan = f64x2_ne(a, a);
    let b_nan = f64x2_ne(b, b);
    let a_lt_b = f64x2_lt(a, b);
    let both_zero = v128_and(f64x2_eq(a, zero), f64x2_eq(b, zero));
    let ord = v128_bitselect(a, b, a_lt_b);
    let res = v128_bitselect(v128_or(a, b), ord, both_zero);
    let res = v128_bitselect(b, res, a_nan);

    v128_bitselect(a, res, b_nan)
}

#[inline(always)]
fn max_num_f64x2(a: v128, b: v128, zero: v128) -> v128 {
    let a_nan = f64x2_ne(a, a);
    let b_nan = f64x2_ne(b, b);
    let a_gt_b = f64x2_gt(a, b);
    let both_zero = v128_and(f64x2_eq(a, zero), f64x2_eq(b, zero));
    let ord = v128_bitselect(a, b, a_gt_b);
    let res = v128_bitselect(v128_and(a, b), ord, both_zero);
    let res = v128_bitselect(b, res, a_nan);

    v128_bitselect(a, res, b_nan)
}

#[inline(always)]
fn min_num_f32x4(a: v128, b: v128, zero: v128) -> v128 {
    let a_nan = f32x4_ne(a, a);
    let b_nan = f32x4_ne(b, b);
    let a_lt_b = f32x4_lt(a, b);
    let both_zero = v128_and(f32x4_eq(a, zero), f32x4_eq(b, zero));
    let ord = v128_bitselect(a, b, a_lt_b);
    let res = v128_bitselect(v128_or(a, b), ord, both_zero);
    let res = v128_bitselect(b, res, a_nan);

    v128_bitselect(a, res, b_nan)
}

#[inline(always)]
fn max_num_f32x4(a: v128, b: v128, zero: v128) -> v128 {
    let a_nan = f32x4_ne(a, a);
    let b_nan = f32x4_ne(b, b);
    let a_gt_b = f32x4_gt(a, b);
    let both_zero = v128_and(f32x4_eq(a, zero), f32x4_eq(b, zero));
    let ord = v128_bitselect(a, b, a_gt_b);
    let res = v128_bitselect(v128_and(a, b), ord, both_zero);
    let res = v128_bitselect(b, res, a_nan);

    v128_bitselect(a, res, b_nan)
}

#[inline]
pub(crate) fn min_max_f64(values: &[f64]) -> Option<(f64, f64)> {
    if values.is_empty() {
        return None;
    }

    let (chunks, rem) = values.as_chunks::<4>();
    let zero = f64x2_splat(0.0);
    let mut min_lo = f64x2_splat(f64::NAN);
    let mut min_hi = f64x2_splat(f64::NAN);
    let mut max_lo = f64x2_splat(f64::NAN);
    let mut max_hi = f64x2_splat(f64::NAN);

    for chunk in chunks {
        // SAFETY: Each chunk holds 4 `f64` elements.
        unsafe {
            let p = chunk.as_ptr().cast::<v128>();
            let lo = v128_load(p);
            let hi = v128_load(p.add(1));

            min_lo = min_num_f64x2(min_lo, lo, zero);
            min_hi = min_num_f64x2(min_hi, hi, zero);
            max_lo = max_num_f64x2(max_lo, lo, zero);
            max_hi = max_num_f64x2(max_hi, hi, zero);
        }
    }

    let mut mins = [0.0_f64; 4];
    let mut maxs = [0.0_f64; 4];

    // SAFETY: `mins` and `maxs` each hold 4 `f64` elements.
    unsafe {
        v128_store(mins.as_mut_ptr().cast::<v128>(), min_lo);
        v128_store(mins.as_mut_ptr().add(2).cast::<v128>(), min_hi);
        v128_store(maxs.as_mut_ptr().cast::<v128>(), max_lo);
        v128_store(maxs.as_mut_ptr().add(2).cast::<v128>(), max_hi);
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

#[inline]
pub(crate) fn min_max_f32(values: &[f32]) -> Option<(f32, f32)> {
    if values.is_empty() {
        return None;
    }

    let (chunks, rem) = values.as_chunks::<4>();
    let zero = f32x4_splat(0.0);
    let mut vmin = f32x4_splat(f32::NAN);
    let mut vmax = f32x4_splat(f32::NAN);

    for chunk in chunks {
        // SAFETY: Each chunk holds 4 `f32` elements.
        unsafe {
            let x = v128_load(chunk.as_ptr().cast::<v128>());
            vmin = min_num_f32x4(vmin, x, zero);
            vmax = max_num_f32x4(vmax, x, zero);
        }
    }

    let mut mins = [0.0_f32; 4];
    let mut maxs = [0.0_f32; 4];

    // SAFETY: `mins` and `maxs` each hold 4 `f32` elements.
    unsafe {
        v128_store(mins.as_mut_ptr().cast::<v128>(), vmin);
        v128_store(maxs.as_mut_ptr().cast::<v128>(), vmax);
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

#[inline]
pub(crate) fn max_abs_f64(values: &[f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }

    let (chunks, rem) = values.as_chunks::<4>();
    let zero = f64x2_splat(0.0);
    let mut max_lo = f64x2_splat(f64::NAN);
    let mut max_hi = f64x2_splat(f64::NAN);

    for chunk in chunks {
        // SAFETY: Each chunk holds 4 `f64` elements.
        unsafe {
            let p = chunk.as_ptr().cast::<v128>();
            max_lo = max_num_f64x2(max_lo, f64x2_abs(v128_load(p)), zero);
            max_hi = max_num_f64x2(max_hi, f64x2_abs(v128_load(p.add(1))), zero);
        }
    }

    let mut maxs = [0.0_f64; 4];

    // SAFETY: `maxs` holds 4 `f64` elements.
    unsafe {
        v128_store(maxs.as_mut_ptr().cast::<v128>(), max_lo);
        v128_store(maxs.as_mut_ptr().add(2).cast::<v128>(), max_hi);
    }

    for (lane, &val) in rem.iter().enumerate() {
        let a = f64::from_bits(val.to_bits() & !(1_u64 << 63));
        maxs[lane] = portable::max_num_f64(maxs[lane], a);
    }

    let max01 = portable::max_num_f64(maxs[0], maxs[1]);
    let max23 = portable::max_num_f64(maxs[2], maxs[3]);

    Some(portable::max_num_f64(max01, max23))
}

#[inline]
pub(crate) fn max_abs_f32(values: &[f32]) -> Option<f32> {
    if values.is_empty() {
        return None;
    }

    let (chunks, rem) = values.as_chunks::<4>();
    let zero = f32x4_splat(0.0);
    let mut vmax = f32x4_splat(f32::NAN);

    for chunk in chunks {
        // SAFETY: Each chunk holds 4 `f32` elements.
        unsafe {
            let x = f32x4_abs(v128_load(chunk.as_ptr().cast::<v128>()));
            vmax = max_num_f32x4(vmax, x, zero);
        }
    }

    let mut maxs = [0.0_f32; 4];

    // SAFETY: `maxs` holds 4 `f32` elements.
    unsafe {
        v128_store(maxs.as_mut_ptr().cast::<v128>(), vmax);
    }

    for (lane, &val) in rem.iter().enumerate() {
        let a = f32::from_bits(val.to_bits() & !(1_u32 << 31));
        maxs[lane] = portable::max_num_f32(maxs[lane], a);
    }

    let max01 = portable::max_num_f32(maxs[0], maxs[1]);
    let max23 = portable::max_num_f32(maxs[2], maxs[3]);

    Some(portable::max_num_f32(max01, max23))
}

#[inline(always)]
fn neumaier_step_f64x2(sum: &mut v128, corr: &mut v128, val: v128, max_finite: v128, zero: v128) {
    let next = f64x2_add(*sum, val);
    let sum_ge_val = f64x2_ge(f64x2_abs(*sum), f64x2_abs(val));
    let big = v128_bitselect(*sum, val, sum_ge_val);
    let small = v128_bitselect(val, *sum, sum_ge_val);
    let err = f64x2_add(f64x2_sub(big, next), small);
    let is_finite = f64x2_le(f64x2_abs(next), max_finite);

    *corr = v128_bitselect(f64x2_add(*corr, err), zero, is_finite);
    *sum = next;
}

#[inline(always)]
fn neumaier_step_f32x4(sum: &mut v128, corr: &mut v128, val: v128, max_finite: v128, zero: v128) {
    let next = f32x4_add(*sum, val);
    let sum_ge_val = f32x4_ge(f32x4_abs(*sum), f32x4_abs(val));
    let big = v128_bitselect(*sum, val, sum_ge_val);
    let small = v128_bitselect(val, *sum, sum_ge_val);
    let err = f32x4_add(f32x4_sub(big, next), small);
    let is_finite = f32x4_le(f32x4_abs(next), max_finite);

    *corr = v128_bitselect(f32x4_add(*corr, err), zero, is_finite);
    *sum = next;
}

#[inline]
pub(crate) fn sum_blocked_neumaier_f64(values: &[f64]) -> f64 {
    let (chunks, rem) = values.as_chunks::<4>();
    let zero = f64x2_splat(0.0);
    let max_fin = f64x2_splat(f64::MAX);
    let mut s0 = zero;
    let mut s1 = zero;
    let mut c0 = zero;
    let mut c1 = zero;

    for chunk in chunks {
        // SAFETY: Each chunk holds 4 `f64` elements.
        unsafe {
            let p = chunk.as_ptr().cast::<v128>();
            neumaier_step_f64x2(&mut s0, &mut c0, v128_load(p), max_fin, zero);
            neumaier_step_f64x2(&mut s1, &mut c1, v128_load(p.add(1)), max_fin, zero);
        }
    }

    let mut sums = [0.0_f64; 4];
    let mut corrs = [0.0_f64; 4];

    // SAFETY: `sums` and `corrs` each hold 4 `f64` elements.
    unsafe {
        v128_store(sums.as_mut_ptr().cast::<v128>(), s0);
        v128_store(sums.as_mut_ptr().add(2).cast::<v128>(), s1);
        v128_store(corrs.as_mut_ptr().cast::<v128>(), c0);
        v128_store(corrs.as_mut_ptr().add(2).cast::<v128>(), c1);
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
    let zero = f32x4_splat(0.0);
    let max_fin = f32x4_splat(f32::MAX);
    let mut s = zero;
    let mut c = zero;

    for chunk in chunks {
        // SAFETY: Each chunk holds 4 `f32` elements.
        unsafe {
            let v = v128_load(chunk.as_ptr().cast::<v128>());
            neumaier_step_f32x4(&mut s, &mut c, v, max_fin, zero);
        }
    }

    let mut sums = [0.0_f32; 4];
    let mut corrs = [0.0_f32; 4];

    // SAFETY: `sums` and `corrs` each hold 4 `f32` elements.
    unsafe {
        v128_store(sums.as_mut_ptr().cast::<v128>(), s);
        v128_store(corrs.as_mut_ptr().cast::<v128>(), c);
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
    let zero = f64x2_splat(0.0);
    let max_fin = f64x2_splat(f64::MAX);
    let mut s0 = zero;
    let mut s1 = zero;
    let mut c0 = zero;
    let mut c1 = zero;

    for chunk in chunks {
        // SAFETY: Each chunk holds 4 `f64` elements.
        unsafe {
            let p = chunk.as_ptr().cast::<v128>();
            neumaier_step_f64x2(&mut s0, &mut c0, f64x2_abs(v128_load(p)), max_fin, zero);
            neumaier_step_f64x2(
                &mut s1,
                &mut c1,
                f64x2_abs(v128_load(p.add(1))),
                max_fin,
                zero,
            );
        }
    }

    let mut sums = [0.0_f64; 4];
    let mut corrs = [0.0_f64; 4];

    // SAFETY: `sums` and `corrs` each hold 4 `f64` elements.
    unsafe {
        v128_store(sums.as_mut_ptr().cast::<v128>(), s0);
        v128_store(sums.as_mut_ptr().add(2).cast::<v128>(), s1);
        v128_store(corrs.as_mut_ptr().cast::<v128>(), c0);
        v128_store(corrs.as_mut_ptr().add(2).cast::<v128>(), c1);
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
    let zero = f32x4_splat(0.0);
    let max_fin = f32x4_splat(f32::MAX);
    let mut s = zero;
    let mut c = zero;

    for chunk in chunks {
        // SAFETY: Each chunk holds 4 `f32` elements.
        unsafe {
            let v = f32x4_abs(v128_load(chunk.as_ptr().cast::<v128>()));
            neumaier_step_f32x4(&mut s, &mut c, v, max_fin, zero);
        }
    }

    let mut sums = [0.0_f32; 4];
    let mut corrs = [0.0_f32; 4];

    // SAFETY: `sums` and `corrs` each hold 4 `f32` elements.
    unsafe {
        v128_store(sums.as_mut_ptr().cast::<v128>(), s);
        v128_store(corrs.as_mut_ptr().cast::<v128>(), c);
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
    let zero = f64x2_splat(0.0);
    let max_fin = f64x2_splat(f64::MAX);
    let mut s0 = zero;
    let mut s1 = zero;
    let mut c0 = zero;
    let mut c1 = zero;

    for (a, b) in l_chunks.iter().zip(r_chunks) {
        // SAFETY: Each chunk holds 4 `f64` elements.
        unsafe {
            let pa = a.as_ptr().cast::<v128>();
            let pb = b.as_ptr().cast::<v128>();
            let p0 = f64x2_mul(v128_load(pa), v128_load(pb));
            let p1 = f64x2_mul(v128_load(pa.add(1)), v128_load(pb.add(1)));

            neumaier_step_f64x2(&mut s0, &mut c0, p0, max_fin, zero);
            neumaier_step_f64x2(&mut s1, &mut c1, p1, max_fin, zero);
        }
    }

    let mut sums = [0.0_f64; 4];
    let mut corrs = [0.0_f64; 4];

    // SAFETY: `sums` and `corrs` each hold 4 `f64` elements.
    unsafe {
        v128_store(sums.as_mut_ptr().cast::<v128>(), s0);
        v128_store(sums.as_mut_ptr().add(2).cast::<v128>(), s1);
        v128_store(corrs.as_mut_ptr().cast::<v128>(), c0);
        v128_store(corrs.as_mut_ptr().add(2).cast::<v128>(), c1);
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
    let zero = f32x4_splat(0.0);
    let max_fin = f32x4_splat(f32::MAX);
    let mut s = zero;
    let mut c = zero;

    for (a, b) in l_chunks.iter().zip(r_chunks) {
        // SAFETY: Each chunk holds 4 `f32` elements.
        unsafe {
            let prod = f32x4_mul(
                v128_load(a.as_ptr().cast::<v128>()),
                v128_load(b.as_ptr().cast::<v128>()),
            );

            neumaier_step_f32x4(&mut s, &mut c, prod, max_fin, zero);
        }
    }

    let mut sums = [0.0_f32; 4];
    let mut corrs = [0.0_f32; 4];

    // SAFETY: `sums` and `corrs` each hold 4 `f32` elements.
    unsafe {
        v128_store(sums.as_mut_ptr().cast::<v128>(), s);
        v128_store(corrs.as_mut_ptr().cast::<v128>(), c);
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
    let zero = f64x2_splat(0.0);
    let max_fin = f64x2_splat(f64::MAX);
    let mut s0 = zero;
    let mut s1 = zero;
    let mut c0 = zero;
    let mut c1 = zero;

    if scale == 1.0 {
        for chunk in chunks {
            // SAFETY: Each chunk holds 4 `f64` elements.
            unsafe {
                let p = chunk.as_ptr().cast::<v128>();
                let v0 = v128_load(p);
                let v1 = v128_load(p.add(1));

                neumaier_step_f64x2(&mut s0, &mut c0, f64x2_mul(v0, v0), max_fin, zero);
                neumaier_step_f64x2(&mut s1, &mut c1, f64x2_mul(v1, v1), max_fin, zero);
            }
        }
    } else {
        let vs = f64x2_splat(scale);

        for chunk in chunks {
            // SAFETY: Each chunk holds 4 `f64` elements.
            unsafe {
                let p = chunk.as_ptr().cast::<v128>();
                let v0 = f64x2_mul(v128_load(p), vs);
                let v1 = f64x2_mul(v128_load(p.add(1)), vs);

                neumaier_step_f64x2(&mut s0, &mut c0, f64x2_mul(v0, v0), max_fin, zero);
                neumaier_step_f64x2(&mut s1, &mut c1, f64x2_mul(v1, v1), max_fin, zero);
            }
        }
    }

    let mut sums = [0.0_f64; 4];
    let mut corrs = [0.0_f64; 4];

    // SAFETY: `sums` and `corrs` each hold 4 `f64` elements.
    unsafe {
        v128_store(sums.as_mut_ptr().cast::<v128>(), s0);
        v128_store(sums.as_mut_ptr().add(2).cast::<v128>(), s1);
        v128_store(corrs.as_mut_ptr().cast::<v128>(), c0);
        v128_store(corrs.as_mut_ptr().add(2).cast::<v128>(), c1);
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
    let zero = f32x4_splat(0.0);
    let max_fin = f32x4_splat(f32::MAX);
    let mut s = zero;
    let mut c = zero;

    if scale == 1.0 {
        for chunk in chunks {
            // SAFETY: Each chunk holds 4 `f32` elements.
            unsafe {
                let v = v128_load(chunk.as_ptr().cast::<v128>());
                neumaier_step_f32x4(&mut s, &mut c, f32x4_mul(v, v), max_fin, zero);
            }
        }
    } else {
        let vs = f32x4_splat(scale);

        for chunk in chunks {
            // SAFETY: Each chunk holds 4 `f32` elements.
            unsafe {
                let v = f32x4_mul(v128_load(chunk.as_ptr().cast::<v128>()), vs);
                neumaier_step_f32x4(&mut s, &mut c, f32x4_mul(v, v), max_fin, zero);
            }
        }
    }

    let mut sums = [0.0_f32; 4];
    let mut corrs = [0.0_f32; 4];

    // SAFETY: `sums` and `corrs` each hold 4 `f32` elements.
    unsafe {
        v128_store(sums.as_mut_ptr().cast::<v128>(), s);
        v128_store(corrs.as_mut_ptr().cast::<v128>(), c);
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

#[inline]
pub(crate) fn dot2_f64(left: &[f64], right: &[f64]) -> f64 {
    portable::dot2_f64(left, right)
}

#[inline]
pub(crate) fn dot2_f32(left: &[f32], right: &[f32]) -> f32 {
    portable::dot2_f32(left, right)
}

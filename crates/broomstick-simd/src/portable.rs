//! Portable 4-lane scalar kernels backing fallback targets and bit-exact parity tests.
#![forbid(unsafe_code)]
#![allow(dead_code)]

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Arithmetic as _, Elementary as _, Float as _};
use broomstick_sum::lanes::BlockedCompensated;

use super::{
    F32_EXP_MASK, F32_HI_INV_SCALE, F32_HI_SCALE, F32_HI_THRESH, F32_LO_INV_SCALE, F32_LO_SCALE,
    F32_LO_THRESH, F64_EXP_MASK, F64_HI_INV_SCALE, F64_HI_SCALE, F64_HI_THRESH, F64_LO_INV_SCALE,
    F64_LO_SCALE, F64_LO_THRESH,
};

#[inline]
fn transform<T: Copy>(src: &[T], dst: &mut [T], op: impl Fn(T) -> T) {
    assert_eq!(src.len(), dst.len());

    let (src_chunks, src_rem) = src.as_chunks::<4>();
    let (dst_chunks, dst_rem) = dst.as_chunks_mut::<4>();

    for (s, d) in src_chunks.iter().zip(dst_chunks) {
        *d = s.map(&op);
    }

    for (&s, d) in src_rem.iter().zip(dst_rem) {
        *d = op(s);
    }
}

#[inline]
pub(crate) fn linear_scale_f64(src: &[f64], dst: &mut [f64], scale: f64, divide: bool) {
    if divide {
        transform(src, dst, |s| s / scale);
    } else {
        transform(src, dst, |s| s * scale);
    }
}

#[inline]
pub(crate) fn linear_scale_f32(src: &[f32], dst: &mut [f32], scale_f64: f64, divide: bool) {
    if divide {
        transform(src, dst, |s| (s as f64 / scale_f64) as f32);
    } else {
        transform(src, dst, |s| (s as f64 * scale_f64) as f32);
    }
}

#[inline]
pub(crate) fn scale_assign_f32(dst: &mut [f32], scale_f64: f64) {
    let (chunks, rem) = dst.as_chunks_mut::<4>();

    for chunk in chunks {
        for v in chunk.iter_mut() {
            *v = (*v as f64 * scale_f64) as f32;
        }
    }

    for v in rem {
        *v = (*v as f64 * scale_f64) as f32;
    }
}

#[inline]
pub(crate) fn affine_f64(src: &[f64], dst: &mut [f64], scale: f64, offset: f64, inverse: bool) {
    if inverse {
        if scale == 1.0 {
            transform(src, dst, |s| s - offset);
        } else {
            transform(src, dst, |s| (s - offset) / scale);
        }
    } else if scale == 1.0 {
        transform(src, dst, |s| s + offset);
    } else {
        transform(src, dst, |s| s * scale + offset);
    }
}

#[inline]
pub(crate) fn affine_f32(src: &[f32], dst: &mut [f32], scale: f64, offset: f64, inverse: bool) {
    if inverse {
        if scale == 1.0 {
            transform(src, dst, |s| (s as f64 - offset) as f32);
        } else {
            transform(src, dst, |s| ((s as f64 - offset) / scale) as f32);
        }
    } else if scale == 1.0 {
        transform(src, dst, |s| (s as f64 + offset) as f32);
    } else {
        transform(src, dst, |s| (s as f64 * scale + offset) as f32);
    }
}

#[inline]
pub(crate) fn axpy_f64(a: f64, x: &[f64], y: &mut [f64]) {
    assert_eq!(x.len(), y.len());

    let (x_chunks, x_rem) = x.as_chunks::<4>();
    let (y_chunks, y_rem) = y.as_chunks_mut::<4>();

    for (xc, yc) in x_chunks.iter().zip(y_chunks) {
        for i in 0..4 {
            yc[i] += a * xc[i];
        }
    }

    for (&xi, yi) in x_rem.iter().zip(y_rem) {
        *yi += a * xi;
    }
}

#[inline]
pub(crate) fn axpy_f32(a: f32, x: &[f32], y: &mut [f32]) {
    assert_eq!(x.len(), y.len());

    let (x_chunks, x_rem) = x.as_chunks::<4>();
    let (y_chunks, y_rem) = y.as_chunks_mut::<4>();

    for (xc, yc) in x_chunks.iter().zip(y_chunks) {
        for i in 0..4 {
            yc[i] += a * xc[i];
        }
    }

    for (&xi, yi) in x_rem.iter().zip(y_rem) {
        *yi += a * xi;
    }
}

#[inline]
pub(crate) fn axpby_f64(a: f64, x: &[f64], b: f64, y: &[f64], dst: &mut [f64]) {
    assert_eq!(x.len(), y.len());
    assert_eq!(x.len(), dst.len());

    let (x_chunks, x_rem) = x.as_chunks::<4>();
    let (y_chunks, y_rem) = y.as_chunks::<4>();
    let (d_chunks, d_rem) = dst.as_chunks_mut::<4>();

    for ((xc, yc), dc) in x_chunks.iter().zip(y_chunks).zip(d_chunks) {
        for i in 0..4 {
            dc[i] = a * xc[i] + b * yc[i];
        }
    }

    for ((&xi, &yi), di) in x_rem.iter().zip(y_rem).zip(d_rem) {
        *di = a * xi + b * yi;
    }
}

#[inline]
pub(crate) fn axpby_f32(a: f32, x: &[f32], b: f32, y: &[f32], dst: &mut [f32]) {
    assert_eq!(x.len(), y.len());
    assert_eq!(x.len(), dst.len());

    let (x_chunks, x_rem) = x.as_chunks::<4>();
    let (y_chunks, y_rem) = y.as_chunks::<4>();
    let (d_chunks, d_rem) = dst.as_chunks_mut::<4>();

    for ((xc, yc), dc) in x_chunks.iter().zip(y_chunks).zip(d_chunks) {
        for i in 0..4 {
            dc[i] = a * xc[i] + b * yc[i];
        }
    }

    for ((&xi, &yi), di) in x_rem.iter().zip(y_rem).zip(d_rem) {
        *di = a * xi + b * yi;
    }
}

#[inline]
pub(crate) fn fma_f64(a: &[f64], b: &[f64], c: &[f64], dst: &mut [f64]) {
    assert_eq!(a.len(), b.len());
    assert_eq!(a.len(), c.len());
    assert_eq!(a.len(), dst.len());

    let (a_chunks, a_rem) = a.as_chunks::<4>();
    let (b_chunks, b_rem) = b.as_chunks::<4>();
    let (c_chunks, c_rem) = c.as_chunks::<4>();
    let (d_chunks, d_rem) = dst.as_chunks_mut::<4>();

    for (((ac, bc), cc), dc) in a_chunks.iter().zip(b_chunks).zip(c_chunks).zip(d_chunks) {
        for i in 0..4 {
            dc[i] = ac[i].mul_add(bc[i], cc[i]);
        }
    }

    for (((&ai, &bi), &ci), di) in a_rem.iter().zip(b_rem).zip(c_rem).zip(d_rem) {
        *di = ai.mul_add(bi, ci);
    }
}

#[inline]
pub(crate) fn fma_f32(a: &[f32], b: &[f32], c: &[f32], dst: &mut [f32]) {
    assert_eq!(a.len(), b.len());
    assert_eq!(a.len(), c.len());
    assert_eq!(a.len(), dst.len());

    let (a_chunks, a_rem) = a.as_chunks::<4>();
    let (b_chunks, b_rem) = b.as_chunks::<4>();
    let (c_chunks, c_rem) = c.as_chunks::<4>();
    let (d_chunks, d_rem) = dst.as_chunks_mut::<4>();

    for (((ac, bc), cc), dc) in a_chunks.iter().zip(b_chunks).zip(c_chunks).zip(d_chunks) {
        for i in 0..4 {
            dc[i] = ac[i].mul_add(bc[i], cc[i]);
        }
    }

    for (((&ai, &bi), &ci), di) in a_rem.iter().zip(b_rem).zip(c_rem).zip(d_rem) {
        *di = ai.mul_add(bi, ci);
    }
}

#[inline]
pub(crate) fn abs_f64(src: &[f64], dst: &mut [f64]) {
    transform(src, dst, |s| f64::from_bits(s.to_bits() & !(1_u64 << 63)));
}

#[inline]
pub(crate) fn abs_f32(src: &[f32], dst: &mut [f32]) {
    transform(src, dst, |s| f32::from_bits(s.to_bits() & !(1_u32 << 31)));
}

#[inline]
pub(crate) fn clamp_f64(src: &[f64], dst: &mut [f64], lo: f64, hi: f64) {
    transform(src, dst, |mut x| {
        if x < lo {
            x = lo;
        }
        if x > hi {
            x = hi;
        }
        x
    });
}

#[inline]
pub(crate) fn clamp_f32(src: &[f32], dst: &mut [f32], lo: f32, hi: f32) {
    transform(src, dst, |mut x| {
        if x < lo {
            x = lo;
        }
        if x > hi {
            x = hi;
        }
        x
    });
}

#[inline]
pub(crate) fn prefix_sum_f64(src: &[f64], dst: &mut [f64]) {
    assert_eq!(src.len(), dst.len());

    let mut sum = 0.0_f64;
    let mut corr = 0.0_f64;

    for (&val, out) in src.iter().zip(dst.iter_mut()) {
        let next = sum + val;

        if next.is_finite() {
            let abs_sum = f64::from_bits(sum.to_bits() & !(1_u64 << 63));
            let abs_val = f64::from_bits(val.to_bits() & !(1_u64 << 63));

            if abs_sum >= abs_val {
                corr += (sum - next) + val;
            } else {
                corr += (val - next) + sum;
            }
        } else {
            corr = 0.0;
        }

        sum = next;
        *out = sum + corr;
    }
}

#[inline]
pub(crate) fn prefix_sum_f32(src: &[f32], dst: &mut [f32]) {
    assert_eq!(src.len(), dst.len());

    let mut sum = 0.0_f32;
    let mut corr = 0.0_f32;

    for (&val, out) in src.iter().zip(dst.iter_mut()) {
        let next = sum + val;

        if next.is_finite() {
            let abs_sum = f32::from_bits(sum.to_bits() & !(1_u32 << 31));
            let abs_val = f32::from_bits(val.to_bits() & !(1_u32 << 31));

            if abs_sum >= abs_val {
                corr += (sum - next) + val;
            } else {
                corr += (val - next) + sum;
            }
        } else {
            corr = 0.0;
        }

        sum = next;
        *out = sum + corr;
    }
}

#[inline]
pub(crate) fn all_finite_f64(values: &[f64]) -> bool {
    let (chunks, rem) = values.as_chunks::<4>();

    for chunk in chunks {
        let f0 = (chunk[0].to_bits() & F64_EXP_MASK) != F64_EXP_MASK;
        let f1 = (chunk[1].to_bits() & F64_EXP_MASK) != F64_EXP_MASK;
        let f2 = (chunk[2].to_bits() & F64_EXP_MASK) != F64_EXP_MASK;
        let f3 = (chunk[3].to_bits() & F64_EXP_MASK) != F64_EXP_MASK;

        if !(f0 & f1 & f2 & f3) {
            return false;
        }
    }

    rem.iter()
        .all(|v| (v.to_bits() & F64_EXP_MASK) != F64_EXP_MASK)
}

#[inline]
pub(crate) fn all_finite_f32(values: &[f32]) -> bool {
    let (chunks, rem) = values.as_chunks::<4>();

    for chunk in chunks {
        let f0 = (chunk[0].to_bits() & F32_EXP_MASK) != F32_EXP_MASK;
        let f1 = (chunk[1].to_bits() & F32_EXP_MASK) != F32_EXP_MASK;
        let f2 = (chunk[2].to_bits() & F32_EXP_MASK) != F32_EXP_MASK;
        let f3 = (chunk[3].to_bits() & F32_EXP_MASK) != F32_EXP_MASK;

        if !(f0 & f1 & f2 & f3) {
            return false;
        }
    }

    rem.iter()
        .all(|v| (v.to_bits() & F32_EXP_MASK) != F32_EXP_MASK)
}

/// IEEE 754 minNum and maxNum ignore a single NaN, yield a quiet NaN for two
/// NaNs, and order negative zero before positive zero.
#[inline(always)]
pub(crate) fn min_num_f64(a: f64, b: f64) -> f64 {
    if a.is_nan() {
        if b.is_nan() { f64::NAN } else { b }
    } else if b.is_nan() {
        a
    } else if a == 0.0 && b == 0.0 {
        f64::from_bits(a.to_bits() | b.to_bits())
    } else if a < b {
        a
    } else {
        b
    }
}

#[inline(always)]
pub(crate) fn max_num_f64(a: f64, b: f64) -> f64 {
    if a.is_nan() {
        if b.is_nan() { f64::NAN } else { b }
    } else if b.is_nan() {
        a
    } else if a == 0.0 && b == 0.0 {
        f64::from_bits(a.to_bits() & b.to_bits())
    } else if a > b {
        a
    } else {
        b
    }
}

#[inline(always)]
pub(crate) fn min_num_f32(a: f32, b: f32) -> f32 {
    if a.is_nan() {
        if b.is_nan() { f32::NAN } else { b }
    } else if b.is_nan() {
        a
    } else if a == 0.0 && b == 0.0 {
        f32::from_bits(a.to_bits() | b.to_bits())
    } else if a < b {
        a
    } else {
        b
    }
}

#[inline(always)]
pub(crate) fn max_num_f32(a: f32, b: f32) -> f32 {
    if a.is_nan() {
        if b.is_nan() { f32::NAN } else { b }
    } else if b.is_nan() {
        a
    } else if a == 0.0 && b == 0.0 {
        f32::from_bits(a.to_bits() & b.to_bits())
    } else if a > b {
        a
    } else {
        b
    }
}

#[inline]
pub(crate) fn min_max_f64(values: &[f64]) -> Option<(f64, f64)> {
    if values.is_empty() {
        return None;
    }

    let mut mins = [f64::NAN; 4];
    let mut maxs = [f64::NAN; 4];
    let (chunks, rem) = values.as_chunks::<4>();

    for chunk in chunks {
        for lane in 0..4 {
            mins[lane] = min_num_f64(mins[lane], chunk[lane]);
            maxs[lane] = max_num_f64(maxs[lane], chunk[lane]);
        }
    }

    for (lane, &val) in rem.iter().enumerate() {
        mins[lane] = min_num_f64(mins[lane], val);
        maxs[lane] = max_num_f64(maxs[lane], val);
    }

    let min01 = min_num_f64(mins[0], mins[1]);
    let min23 = min_num_f64(mins[2], mins[3]);
    let max01 = max_num_f64(maxs[0], maxs[1]);
    let max23 = max_num_f64(maxs[2], maxs[3]);

    Some((min_num_f64(min01, min23), max_num_f64(max01, max23)))
}

#[inline]
pub(crate) fn min_max_f32(values: &[f32]) -> Option<(f32, f32)> {
    if values.is_empty() {
        return None;
    }

    let mut mins = [f32::NAN; 4];
    let mut maxs = [f32::NAN; 4];
    let (chunks, rem) = values.as_chunks::<4>();

    for chunk in chunks {
        for lane in 0..4 {
            mins[lane] = min_num_f32(mins[lane], chunk[lane]);
            maxs[lane] = max_num_f32(maxs[lane], chunk[lane]);
        }
    }

    for (lane, &val) in rem.iter().enumerate() {
        mins[lane] = min_num_f32(mins[lane], val);
        maxs[lane] = max_num_f32(maxs[lane], val);
    }

    let min01 = min_num_f32(mins[0], mins[1]);
    let min23 = min_num_f32(mins[2], mins[3]);
    let max01 = max_num_f32(maxs[0], maxs[1]);
    let max23 = max_num_f32(maxs[2], maxs[3]);

    Some((min_num_f32(min01, min23), max_num_f32(max01, max23)))
}

#[inline]
pub(crate) fn max_abs_f64(values: &[f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }

    let mut maxs = [f64::NAN; 4];
    let (chunks, rem) = values.as_chunks::<4>();

    for chunk in chunks {
        for lane in 0..4 {
            let a = f64::from_bits(chunk[lane].to_bits() & !(1_u64 << 63));
            maxs[lane] = max_num_f64(maxs[lane], a);
        }
    }

    for (lane, &val) in rem.iter().enumerate() {
        let a = f64::from_bits(val.to_bits() & !(1_u64 << 63));
        maxs[lane] = max_num_f64(maxs[lane], a);
    }

    let max01 = max_num_f64(maxs[0], maxs[1]);
    let max23 = max_num_f64(maxs[2], maxs[3]);

    Some(max_num_f64(max01, max23))
}

#[inline]
pub(crate) fn max_abs_f32(values: &[f32]) -> Option<f32> {
    if values.is_empty() {
        return None;
    }

    let mut maxs = [f32::NAN; 4];
    let (chunks, rem) = values.as_chunks::<4>();

    for chunk in chunks {
        for lane in 0..4 {
            let a = f32::from_bits(chunk[lane].to_bits() & !(1_u32 << 31));
            maxs[lane] = max_num_f32(maxs[lane], a);
        }
    }

    for (lane, &val) in rem.iter().enumerate() {
        let a = f32::from_bits(val.to_bits() & !(1_u32 << 31));
        maxs[lane] = max_num_f32(maxs[lane], a);
    }

    let max01 = max_num_f32(maxs[0], maxs[1]);
    let max23 = max_num_f32(maxs[2], maxs[3]);

    Some(max_num_f32(max01, max23))
}

#[inline]
pub(crate) fn sum_blocked_neumaier_f64(values: &[f64]) -> f64 {
    let mut state = BlockedCompensated::<f64>::new();
    let (chunks, rem) = values.as_chunks::<4>();

    for chunk in chunks {
        state.add_block(*chunk);
    }

    for &v in rem {
        state.add(v);
    }

    state.total()
}

#[inline]
pub(crate) fn sum_blocked_neumaier_f32(values: &[f32]) -> f32 {
    let mut state = BlockedCompensated::<f32>::new();
    let (chunks, rem) = values.as_chunks::<4>();

    for chunk in chunks {
        state.add_block(*chunk);
    }

    for &v in rem {
        state.add(v);
    }

    state.total()
}

#[inline]
pub(crate) fn sum_abs_f64(values: &[f64]) -> f64 {
    let mut state = BlockedCompensated::<f64>::new();
    let (chunks, rem) = values.as_chunks::<4>();

    for chunk in chunks {
        state.add_block(chunk.map(|v| f64::from_bits(v.to_bits() & !(1_u64 << 63))));
    }

    for &v in rem {
        state.add(f64::from_bits(v.to_bits() & !(1_u64 << 63)));
    }

    state.total()
}

#[inline]
pub(crate) fn sum_abs_f32(values: &[f32]) -> f32 {
    let mut state = BlockedCompensated::<f32>::new();
    let (chunks, rem) = values.as_chunks::<4>();

    for chunk in chunks {
        state.add_block(chunk.map(|v| f32::from_bits(v.to_bits() & !(1_u32 << 31))));
    }

    for &v in rem {
        state.add(f32::from_bits(v.to_bits() & !(1_u32 << 31)));
    }

    state.total()
}

#[inline]
pub(crate) fn dot_blocked_neumaier_f64(left: &[f64], right: &[f64]) -> f64 {
    assert_eq!(left.len(), right.len());

    let mut state = BlockedCompensated::<f64>::new();
    let (l_chunks, l_rem) = left.as_chunks::<4>();
    let (r_chunks, r_rem) = right.as_chunks::<4>();

    for (a, b) in l_chunks.iter().zip(r_chunks) {
        state.add_block(core::array::from_fn(|i| a[i] * b[i]));
    }

    for (&a, &b) in l_rem.iter().zip(r_rem) {
        state.add(a * b);
    }

    state.total()
}

#[inline]
pub(crate) fn dot_blocked_neumaier_f32(left: &[f32], right: &[f32]) -> f32 {
    assert_eq!(left.len(), right.len());

    let mut state = BlockedCompensated::<f32>::new();
    let (l_chunks, l_rem) = left.as_chunks::<4>();
    let (r_chunks, r_rem) = right.as_chunks::<4>();

    for (a, b) in l_chunks.iter().zip(r_chunks) {
        state.add_block(core::array::from_fn(|i| a[i] * b[i]));
    }

    for (&a, &b) in l_rem.iter().zip(r_rem) {
        state.add(a * b);
    }

    state.total()
}

#[inline]
pub(crate) fn sum_sq_scaled_f64(values: &[f64], scale: f64) -> f64 {
    let mut state = BlockedCompensated::<f64>::new();
    let (chunks, rem) = values.as_chunks::<4>();

    if scale == 1.0 {
        for chunk in chunks {
            state.add_block(chunk.map(|v| v * v));
        }

        for &v in rem {
            state.add(v * v);
        }
    } else {
        for chunk in chunks {
            state.add_block(chunk.map(|v| {
                let s = v * scale;
                s * s
            }));
        }

        for &v in rem {
            let s = v * scale;
            state.add(s * s);
        }
    }

    state.total()
}

#[inline]
pub(crate) fn sum_sq_scaled_f32(values: &[f32], scale: f32) -> f32 {
    let mut state = BlockedCompensated::<f32>::new();
    let (chunks, rem) = values.as_chunks::<4>();

    if scale == 1.0 {
        for chunk in chunks {
            state.add_block(chunk.map(|v| v * v));
        }

        for &v in rem {
            state.add(v * v);
        }
    } else {
        for chunk in chunks {
            state.add_block(chunk.map(|v| {
                let s = v * scale;
                s * s
            }));
        }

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
    broomstick_sum::dot2(left, right).unwrap_or(f64::NAN)
}

#[inline]
pub(crate) fn dot2_f32(left: &[f32], right: &[f32]) -> f32 {
    broomstick_sum::dot2(left, right).unwrap_or(f32::NAN)
}

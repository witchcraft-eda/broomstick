//! Portable 4-lane scalar kernels backing non-`aarch64` targets and bit/ULP parity tests.
#![forbid(unsafe_code)]

#[cfg(any(not(target_arch = "aarch64"), test))]
use broomstick_sum::lanes::BlockedCompensated;

use super::{F32_EXP_MASK, F64_EXP_MASK};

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
#[cfg(any(not(target_arch = "aarch64"), test))]
#[inline(always)]
fn min_num_f64(a: f64, b: f64) -> f64 {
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

#[cfg(any(not(target_arch = "aarch64"), test))]
#[inline(always)]
fn max_num_f64(a: f64, b: f64) -> f64 {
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

#[cfg(any(not(target_arch = "aarch64"), test))]
#[inline(always)]
fn min_num_f32(a: f32, b: f32) -> f32 {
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

#[cfg(any(not(target_arch = "aarch64"), test))]
#[inline(always)]
fn max_num_f32(a: f32, b: f32) -> f32 {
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

#[cfg(any(not(target_arch = "aarch64"), test))]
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

#[cfg(any(not(target_arch = "aarch64"), test))]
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

#[cfg(any(not(target_arch = "aarch64"), test))]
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

#[cfg(any(not(target_arch = "aarch64"), test))]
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

#[cfg(any(not(target_arch = "aarch64"), test))]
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

#[cfg(any(not(target_arch = "aarch64"), test))]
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

//! Pure-Rust portable streaming scan, query, and waveform-pyramid kernels (`#![forbid(unsafe_code)]`).
#![forbid(unsafe_code)]

use super::{BlockMinMax, ClassifyCounts};
use crate::portable::{max_num_f32, max_num_f64, min_num_f32, min_num_f64};

const F64_SIGN_BIT: u64 = 1_u64 << 63;
const F64_ABS_MASK: u64 = !F64_SIGN_BIT;
const F64_EXP_MASK: u64 = 0x7FF0_0000_0000_0000;
const F64_MANT_MASK: u64 = 0x000F_FFFF_FFFF_FFFF;

const F32_SIGN_BIT: u32 = 1_u32 << 31;
const F32_ABS_MASK: u32 = !F32_SIGN_BIT;
const F32_EXP_MASK: u32 = 0x7F80_0000;
const F32_MANT_MASK: u32 = 0x007F_FFFF;

/// Portable first-occurrence `argmin` for `f64`, ignoring `NaN`s (`None` if empty or all-`NaN`).
#[inline]
#[must_use]
pub fn argmin_f64(src: &[f64]) -> Option<(usize, f64)> {
    let mut iter = src.iter().copied().enumerate();
    let (mut best_idx, mut best) = iter.find(|&(_, v)| !v.is_nan())?;

    for (i, v) in iter {
        if v < best {
            best = v;
            best_idx = i;
        }
    }

    Some((best_idx, best))
}

/// Portable first-occurrence `argmax` for `f64`, ignoring `NaN`s (`None` if empty or all-`NaN`).
#[inline]
#[must_use]
pub fn argmax_f64(src: &[f64]) -> Option<(usize, f64)> {
    let mut iter = src.iter().copied().enumerate();
    let (mut best_idx, mut best) = iter.find(|&(_, v)| !v.is_nan())?;

    for (i, v) in iter {
        if v > best {
            best = v;
            best_idx = i;
        }
    }

    Some((best_idx, best))
}

/// Portable first-occurrence `argmin` for `f32`, ignoring `NaN`s (`None` if empty or all-`NaN`).
#[inline]
#[must_use]
pub fn argmin_f32(src: &[f32]) -> Option<(usize, f32)> {
    let mut iter = src.iter().copied().enumerate();
    let (mut best_idx, mut best) = iter.find(|&(_, v)| !v.is_nan())?;

    for (i, v) in iter {
        if v < best {
            best = v;
            best_idx = i;
        }
    }

    Some((best_idx, best))
}

/// Portable first-occurrence `argmax` for `f32`, ignoring `NaN`s (`None` if empty or all-`NaN`).
#[inline]
#[must_use]
pub fn argmax_f32(src: &[f32]) -> Option<(usize, f32)> {
    let mut iter = src.iter().copied().enumerate();
    let (mut best_idx, mut best) = iter.find(|&(_, v)| !v.is_nan())?;

    for (i, v) in iter {
        if v > best {
            best = v;
            best_idx = i;
        }
    }

    Some((best_idx, best))
}

/// Portable single-pass first-occurrence `(argmin, argmax)` for `f64`, ignoring `NaN`s.
#[inline]
#[must_use]
pub fn argmin_argmax_f64(src: &[f64]) -> Option<((usize, f64), (usize, f64))> {
    let mut iter = src.iter().copied().enumerate();
    let (first_idx, first_val) = iter.find(|&(_, v)| !v.is_nan())?;
    let mut min_idx = first_idx;
    let mut min_val = first_val;
    let mut max_idx = first_idx;
    let mut max_val = first_val;

    for (i, v) in iter {
        if v < min_val {
            min_val = v;
            min_idx = i;
        }

        if v > max_val {
            max_val = v;
            max_idx = i;
        }
    }

    Some(((min_idx, min_val), (max_idx, max_val)))
}

/// Portable single-pass first-occurrence `(argmin, argmax)` for `f32`, ignoring `NaN`s.
#[inline]
#[must_use]
pub fn argmin_argmax_f32(src: &[f32]) -> Option<((usize, f32), (usize, f32))> {
    let mut iter = src.iter().copied().enumerate();
    let (first_idx, first_val) = iter.find(|&(_, v)| !v.is_nan())?;
    let mut min_idx = first_idx;
    let mut min_val = first_val;
    let mut max_idx = first_idx;
    let mut max_val = first_val;

    for (i, v) in iter {
        if v < min_val {
            min_val = v;
            min_idx = i;
        }

        if v > max_val {
            max_val = v;
            max_idx = i;
        }
    }

    Some(((min_idx, min_val), (max_idx, max_val)))
}

/// Portable strictly increasing finiteness check for `f64` slices.
#[inline]
#[must_use]
pub fn is_strictly_increasing_f64(src: &[f64]) -> bool {
    if src.is_empty() {
        return true;
    }

    if !src[0].is_finite() || !src[src.len() - 1].is_finite() {
        return false;
    }

    src.windows(2).all(|w| w[0] < w[1])
}

/// Portable strictly increasing finiteness check for `f32` slices.
#[inline]
#[must_use]
pub fn is_strictly_increasing_f32(src: &[f32]) -> bool {
    if src.is_empty() {
        return true;
    }

    if !src[0].is_finite() || !src[src.len() - 1].is_finite() {
        return false;
    }

    src.windows(2).all(|w| w[0] < w[1])
}

#[inline(always)]
pub(crate) fn classify_one_f64(v: f64, counts: &mut ClassifyCounts) {
    let bits = v.to_bits();
    let exp = bits & F64_EXP_MASK;

    if exp == 0 {
        counts.finite += 1;

        if (bits & F64_ABS_MASK) == 0 {
            counts.zero += 1;
        } else {
            counts.subnormal += 1;
        }
    } else if exp == F64_EXP_MASK {
        if (bits & F64_MANT_MASK) != 0 {
            counts.nan += 1;
        } else if (bits & F64_SIGN_BIT) != 0 {
            counts.neg_inf += 1;
        } else {
            counts.pos_inf += 1;
        }
    } else {
        counts.finite += 1;
    }
}

#[inline(always)]
pub(crate) fn classify_one_f32(v: f32, counts: &mut ClassifyCounts) {
    let bits = v.to_bits();
    let exp = bits & F32_EXP_MASK;

    if exp == 0 {
        counts.finite += 1;

        if (bits & F32_ABS_MASK) == 0 {
            counts.zero += 1;
        } else {
            counts.subnormal += 1;
        }
    } else if exp == F32_EXP_MASK {
        if (bits & F32_MANT_MASK) != 0 {
            counts.nan += 1;
        } else if (bits & F32_SIGN_BIT) != 0 {
            counts.neg_inf += 1;
        } else {
            counts.pos_inf += 1;
        }
    } else {
        counts.finite += 1;
    }
}

/// Portable IEEE-754 element classification histogram for `f64` slices.
#[inline]
#[must_use]
pub fn classify_counts_f64(src: &[f64]) -> ClassifyCounts {
    let mut counts = ClassifyCounts::default();

    for &v in src {
        classify_one_f64(v, &mut counts);
    }

    counts
}

/// Portable IEEE-754 element classification histogram for `f32` slices.
#[inline]
#[must_use]
pub fn classify_counts_f32(src: &[f32]) -> ClassifyCounts {
    let mut counts = ClassifyCounts::default();

    for &v in src {
        classify_one_f32(v, &mut counts);
    }

    counts
}

#[inline]
pub(crate) fn min_max_nonempty_f64(block: &[f64]) -> (f64, f64) {
    let mut mn = f64::NAN;
    let mut mx = f64::NAN;

    for &v in block {
        mn = min_num_f64(mn, v);
        mx = max_num_f64(mx, v);
    }

    (mn, mx)
}

#[inline]
pub(crate) fn min_max_nonempty_f32(block: &[f32]) -> (f32, f32) {
    let mut mn = f32::NAN;
    let mut mx = f32::NAN;

    for &v in block {
        mn = min_num_f32(mn, v);
        mx = max_num_f32(mx, v);
    }

    (mn, mx)
}

#[inline]
pub(crate) fn summarize_block_f64(block: &[f64]) -> BlockMinMax<f64> {
    let (min, max) = min_max_nonempty_f64(block);

    BlockMinMax {
        first: block[0],
        min,
        max,
        last: block[block.len() - 1],
    }
}

#[inline]
pub(crate) fn summarize_block_f32(block: &[f32]) -> BlockMinMax<f32> {
    let (min, max) = min_max_nonempty_f32(block);

    BlockMinMax {
        first: block[0],
        min,
        max,
        last: block[block.len() - 1],
    }
}

/// Portable fixed-block 4-tuple LOD summary for `f64` slices.
#[inline]
pub fn block_min_max_f64(src: &[f64], block_size: usize, dst: &mut [BlockMinMax<f64>]) -> usize {
    let num_blocks = src.len().div_ceil(block_size);

    for (b, slot) in dst[..num_blocks].iter_mut().enumerate() {
        let start = b * block_size;
        let end = (start + block_size).min(src.len());
        *slot = summarize_block_f64(&src[start..end]);
    }

    num_blocks
}

/// Portable fixed-block 4-tuple LOD summary for `f32` slices.
#[inline]
pub fn block_min_max_f32(src: &[f32], block_size: usize, dst: &mut [BlockMinMax<f32>]) -> usize {
    let num_blocks = src.len().div_ceil(block_size);

    for (b, slot) in dst[..num_blocks].iter_mut().enumerate() {
        let start = b * block_size;
        let end = (start + block_size).min(src.len());
        *slot = summarize_block_f32(&src[start..end]);
    }

    num_blocks
}

/// Portable proportional pixel-bucket 4-tuple LOD summary for `f64` slices.
#[inline]
pub fn bucket_min_max_f64(src: &[f64], dst: &mut [BlockMinMax<f64>]) -> usize {
    let n = src.len();
    let m = dst.len();

    if n <= m {
        for (&v, slot) in src.iter().zip(&mut dst[..n]) {
            let clean = if v.is_nan() { f64::NAN } else { v };
            *slot = BlockMinMax {
                first: v,
                min: clean,
                max: clean,
                last: v,
            };
        }

        return n;
    }

    for (b, slot) in dst.iter_mut().enumerate() {
        let start = ((b as u128 * n as u128) / (m as u128)) as usize;
        let end = (((b + 1) as u128 * n as u128) / (m as u128)) as usize;
        *slot = summarize_block_f64(&src[start..end]);
    }

    m
}

/// Portable proportional pixel-bucket 4-tuple LOD summary for `f32` slices.
#[inline]
pub fn bucket_min_max_f32(src: &[f32], dst: &mut [BlockMinMax<f32>]) -> usize {
    let n = src.len();
    let m = dst.len();

    if n <= m {
        for (&v, slot) in src.iter().zip(&mut dst[..n]) {
            let clean = if v.is_nan() { f32::NAN } else { v };
            *slot = BlockMinMax {
                first: v,
                min: clean,
                max: clean,
                last: v,
            };
        }

        return n;
    }

    for (b, slot) in dst.iter_mut().enumerate() {
        let start = ((b as u128 * n as u128) / (m as u128)) as usize;
        let end = (((b + 1) as u128 * n as u128) / (m as u128)) as usize;
        *slot = summarize_block_f32(&src[start..end]);
    }

    m
}

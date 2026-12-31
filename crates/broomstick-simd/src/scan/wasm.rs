//! `wasm32` `simd128` streaming scan, classification, and waveform-pyramid kernels.
#![deny(unsafe_op_in_unsafe_fn)]

use core::arch::wasm32::*;

use super::portable::{self, classify_one_f32, classify_one_f64};
use super::{BlockMinMax, ClassifyCounts};

#[inline]
pub(super) fn argmin_f64(src: &[f64]) -> Option<(usize, f64)> {
    let first = src.iter().position(|v| !v.is_nan())?;
    let mut best_idx = first;
    let mut best = src[first];
    let rest = &src[first + 1..];
    let base_offset = first + 1;
    let (chunks4, rem) = rest.as_chunks::<4>();
    let mut vbest = f64x2_splat(best);

    for (ci, chunk) in chunks4.iter().enumerate() {
        // SAFETY: `chunk` holds 4 contiguous `f64` values.
        let (x0, x1) = unsafe {
            let p = chunk.as_ptr();
            (
                v128_load(p.cast::<v128>()),
                v128_load(p.add(2).cast::<v128>()),
            )
        };
        let m = v128_or(f64x2_lt(x0, vbest), f64x2_lt(x1, vbest));

        if v128_any_true(m) {
            let chunk_base = base_offset + ci * 4;

            for (j, &v) in chunk.iter().enumerate() {
                if v < best {
                    best = v;
                    best_idx = chunk_base + j;
                }
            }

            vbest = f64x2_splat(best);
        }
    }

    let rem_base = base_offset + chunks4.len() * 4;

    for (j, &v) in rem.iter().enumerate() {
        if v < best {
            best = v;
            best_idx = rem_base + j;
        }
    }

    Some((best_idx, best))
}

#[inline]
pub(super) fn argmax_f64(src: &[f64]) -> Option<(usize, f64)> {
    let first = src.iter().position(|v| !v.is_nan())?;
    let mut best_idx = first;
    let mut best = src[first];
    let rest = &src[first + 1..];
    let base_offset = first + 1;
    let (chunks4, rem) = rest.as_chunks::<4>();
    let mut vbest = f64x2_splat(best);

    for (ci, chunk) in chunks4.iter().enumerate() {
        // SAFETY: `chunk` holds 4 contiguous `f64` values.
        let (x0, x1) = unsafe {
            let p = chunk.as_ptr();
            (
                v128_load(p.cast::<v128>()),
                v128_load(p.add(2).cast::<v128>()),
            )
        };
        let m = v128_or(f64x2_gt(x0, vbest), f64x2_gt(x1, vbest));

        if v128_any_true(m) {
            let chunk_base = base_offset + ci * 4;

            for (j, &v) in chunk.iter().enumerate() {
                if v > best {
                    best = v;
                    best_idx = chunk_base + j;
                }
            }

            vbest = f64x2_splat(best);
        }
    }

    let rem_base = base_offset + chunks4.len() * 4;

    for (j, &v) in rem.iter().enumerate() {
        if v > best {
            best = v;
            best_idx = rem_base + j;
        }
    }

    Some((best_idx, best))
}

#[inline]
pub(super) fn argmin_f32(src: &[f32]) -> Option<(usize, f32)> {
    let first = src.iter().position(|v| !v.is_nan())?;
    let mut best_idx = first;
    let mut best = src[first];
    let rest = &src[first + 1..];
    let base_offset = first + 1;
    let (chunks8, rem) = rest.as_chunks::<8>();
    let mut vbest = f32x4_splat(best);

    for (ci, chunk) in chunks8.iter().enumerate() {
        // SAFETY: `chunk` holds 8 contiguous `f32` values.
        let (x0, x1) = unsafe {
            let p = chunk.as_ptr();
            (
                v128_load(p.cast::<v128>()),
                v128_load(p.add(4).cast::<v128>()),
            )
        };
        let m = v128_or(f32x4_lt(x0, vbest), f32x4_lt(x1, vbest));

        if v128_any_true(m) {
            let chunk_base = base_offset + ci * 8;

            for (j, &v) in chunk.iter().enumerate() {
                if v < best {
                    best = v;
                    best_idx = chunk_base + j;
                }
            }

            vbest = f32x4_splat(best);
        }
    }

    let rem_base = base_offset + chunks8.len() * 8;

    for (j, &v) in rem.iter().enumerate() {
        if v < best {
            best = v;
            best_idx = rem_base + j;
        }
    }

    Some((best_idx, best))
}

#[inline]
pub(super) fn argmax_f32(src: &[f32]) -> Option<(usize, f32)> {
    let first = src.iter().position(|v| !v.is_nan())?;
    let mut best_idx = first;
    let mut best = src[first];
    let rest = &src[first + 1..];
    let base_offset = first + 1;
    let (chunks8, rem) = rest.as_chunks::<8>();
    let mut vbest = f32x4_splat(best);

    for (ci, chunk) in chunks8.iter().enumerate() {
        // SAFETY: `chunk` holds 8 contiguous `f32` values.
        let (x0, x1) = unsafe {
            let p = chunk.as_ptr();
            (
                v128_load(p.cast::<v128>()),
                v128_load(p.add(4).cast::<v128>()),
            )
        };
        let m = v128_or(f32x4_gt(x0, vbest), f32x4_gt(x1, vbest));

        if v128_any_true(m) {
            let chunk_base = base_offset + ci * 8;

            for (j, &v) in chunk.iter().enumerate() {
                if v > best {
                    best = v;
                    best_idx = chunk_base + j;
                }
            }

            vbest = f32x4_splat(best);
        }
    }

    let rem_base = base_offset + chunks8.len() * 8;

    for (j, &v) in rem.iter().enumerate() {
        if v > best {
            best = v;
            best_idx = rem_base + j;
        }
    }

    Some((best_idx, best))
}

#[inline]
pub(super) fn argmin_argmax_f64(src: &[f64]) -> Option<((usize, f64), (usize, f64))> {
    let first = src.iter().position(|v| !v.is_nan())?;
    let mut min_idx = first;
    let mut min_val = src[first];
    let mut max_idx = first;
    let mut max_val = src[first];
    let rest = &src[first + 1..];
    let base_offset = first + 1;
    let (chunks4, rem) = rest.as_chunks::<4>();
    let mut vmin = f64x2_splat(min_val);
    let mut vmax = f64x2_splat(max_val);

    for (ci, chunk) in chunks4.iter().enumerate() {
        // SAFETY: `chunk` holds 4 contiguous `f64` values.
        let (x0, x1) = unsafe {
            let p = chunk.as_ptr();
            (
                v128_load(p.cast::<v128>()),
                v128_load(p.add(2).cast::<v128>()),
            )
        };
        let lt = v128_or(f64x2_lt(x0, vmin), f64x2_lt(x1, vmin));
        let gt = v128_or(f64x2_gt(x0, vmax), f64x2_gt(x1, vmax));

        if v128_any_true(v128_or(lt, gt)) {
            let chunk_base = base_offset + ci * 4;

            for (j, &v) in chunk.iter().enumerate() {
                if v < min_val {
                    min_val = v;
                    min_idx = chunk_base + j;
                }

                if v > max_val {
                    max_val = v;
                    max_idx = chunk_base + j;
                }
            }

            vmin = f64x2_splat(min_val);
            vmax = f64x2_splat(max_val);
        }
    }

    let rem_base = base_offset + chunks4.len() * 4;

    for (j, &v) in rem.iter().enumerate() {
        if v < min_val {
            min_val = v;
            min_idx = rem_base + j;
        }

        if v > max_val {
            max_val = v;
            max_idx = rem_base + j;
        }
    }

    Some(((min_idx, min_val), (max_idx, max_val)))
}

#[inline]
pub(super) fn argmin_argmax_f32(src: &[f32]) -> Option<((usize, f32), (usize, f32))> {
    let first = src.iter().position(|v| !v.is_nan())?;
    let mut min_idx = first;
    let mut min_val = src[first];
    let mut max_idx = first;
    let mut max_val = src[first];
    let rest = &src[first + 1..];
    let base_offset = first + 1;
    let (chunks8, rem) = rest.as_chunks::<8>();
    let mut vmin = f32x4_splat(min_val);
    let mut vmax = f32x4_splat(max_val);

    for (ci, chunk) in chunks8.iter().enumerate() {
        // SAFETY: `chunk` holds 8 contiguous `f32` values.
        let (x0, x1) = unsafe {
            let p = chunk.as_ptr();
            (
                v128_load(p.cast::<v128>()),
                v128_load(p.add(4).cast::<v128>()),
            )
        };
        let lt = v128_or(f32x4_lt(x0, vmin), f32x4_lt(x1, vmin));
        let gt = v128_or(f32x4_gt(x0, vmax), f32x4_gt(x1, vmax));

        if v128_any_true(v128_or(lt, gt)) {
            let chunk_base = base_offset + ci * 8;

            for (j, &v) in chunk.iter().enumerate() {
                if v < min_val {
                    min_val = v;
                    min_idx = chunk_base + j;
                }

                if v > max_val {
                    max_val = v;
                    max_idx = chunk_base + j;
                }
            }

            vmin = f32x4_splat(min_val);
            vmax = f32x4_splat(max_val);
        }
    }

    let rem_base = base_offset + chunks8.len() * 8;

    for (j, &v) in rem.iter().enumerate() {
        if v < min_val {
            min_val = v;
            min_idx = rem_base + j;
        }

        if v > max_val {
            max_val = v;
            max_idx = rem_base + j;
        }
    }

    Some(((min_idx, min_val), (max_idx, max_val)))
}

#[inline]
pub(super) fn classify_counts_f64(src: &[f64]) -> ClassifyCounts {
    let mut counts = ClassifyCounts::default();
    let (chunks4, rem) = src.as_chunks::<4>();
    let exp_mask = u64x2_splat(0x7FF0_0000_0000_0000);
    let zero = u64x2_splat(0);

    for chunk in chunks4 {
        // SAFETY: `chunk` holds 4 contiguous `f64` values.
        let (b0, b1) = unsafe {
            let p = chunk.as_ptr();
            (
                v128_load(p.cast::<v128>()),
                v128_load(p.add(2).cast::<v128>()),
            )
        };
        let e0 = v128_and(b0, exp_mask);
        let e1 = v128_and(b1, exp_mask);
        let bad = v128_or(
            v128_or(i64x2_eq(e0, zero), i64x2_eq(e0, exp_mask)),
            v128_or(i64x2_eq(e1, zero), i64x2_eq(e1, exp_mask)),
        );

        if !v128_any_true(bad) {
            counts.finite += 4;
            continue;
        }

        for &v in chunk {
            classify_one_f64(v, &mut counts);
        }
    }

    for &v in rem {
        classify_one_f64(v, &mut counts);
    }

    counts
}

#[inline]
pub(super) fn classify_counts_f32(src: &[f32]) -> ClassifyCounts {
    let mut counts = ClassifyCounts::default();
    let (chunks8, rem) = src.as_chunks::<8>();
    let exp_mask = u32x4_splat(0x7F80_0000);
    let zero = u32x4_splat(0);

    for chunk in chunks8 {
        // SAFETY: `chunk` holds 8 contiguous `f32` values.
        let (b0, b1) = unsafe {
            let p = chunk.as_ptr();
            (
                v128_load(p.cast::<v128>()),
                v128_load(p.add(4).cast::<v128>()),
            )
        };
        let e0 = v128_and(b0, exp_mask);
        let e1 = v128_and(b1, exp_mask);
        let bad = v128_or(
            v128_or(i32x4_eq(e0, zero), i32x4_eq(e0, exp_mask)),
            v128_or(i32x4_eq(e1, zero), i32x4_eq(e1, exp_mask)),
        );

        if !v128_any_true(bad) {
            counts.finite += 8;
            continue;
        }

        for &v in chunk {
            classify_one_f32(v, &mut counts);
        }
    }

    for &v in rem {
        classify_one_f32(v, &mut counts);
    }

    counts
}

#[inline]
pub(super) fn block_min_max_f64(
    src: &[f64],
    block_size: usize,
    dst: &mut [BlockMinMax<f64>],
) -> usize {
    let num_blocks = src.len().div_ceil(block_size);

    for (b, slot) in dst[..num_blocks].iter_mut().enumerate() {
        let start = b * block_size;
        let end = (start + block_size).min(src.len());
        let block = &src[start..end];
        let (min, max) = crate::wasm::min_max_f64(block).unwrap();

        *slot = BlockMinMax {
            first: block[0],
            min,
            max,
            last: block[block.len() - 1],
        };
    }

    num_blocks
}

#[inline]
pub(super) fn block_min_max_f32(
    src: &[f32],
    block_size: usize,
    dst: &mut [BlockMinMax<f32>],
) -> usize {
    let num_blocks = src.len().div_ceil(block_size);

    for (b, slot) in dst[..num_blocks].iter_mut().enumerate() {
        let start = b * block_size;
        let end = (start + block_size).min(src.len());
        let block = &src[start..end];
        let (min, max) = crate::wasm::min_max_f32(block).unwrap();

        *slot = BlockMinMax {
            first: block[0],
            min,
            max,
            last: block[block.len() - 1],
        };
    }

    num_blocks
}

#[inline]
pub(super) fn bucket_min_max_f64(src: &[f64], dst: &mut [BlockMinMax<f64>]) -> usize {
    let n = src.len();
    let m = dst.len();

    if n <= m {
        return portable::bucket_min_max_f64(src, dst);
    }

    for (b, slot) in dst.iter_mut().enumerate() {
        let start = ((b as u128 * n as u128) / (m as u128)) as usize;
        let end = (((b + 1) as u128 * n as u128) / (m as u128)) as usize;
        let block = &src[start..end];
        let (min, max) = crate::wasm::min_max_f64(block).unwrap();

        *slot = BlockMinMax {
            first: block[0],
            min,
            max,
            last: block[block.len() - 1],
        };
    }

    m
}

#[inline]
pub(super) fn bucket_min_max_f32(src: &[f32], dst: &mut [BlockMinMax<f32>]) -> usize {
    let n = src.len();
    let m = dst.len();

    if n <= m {
        return portable::bucket_min_max_f32(src, dst);
    }

    for (b, slot) in dst.iter_mut().enumerate() {
        let start = ((b as u128 * n as u128) / (m as u128)) as usize;
        let end = (((b + 1) as u128 * n as u128) / (m as u128)) as usize;
        let block = &src[start..end];
        let (min, max) = crate::wasm::min_max_f32(block).unwrap();

        *slot = BlockMinMax {
            first: block[0],
            min,
            max,
            last: block[block.len() - 1],
        };
    }

    m
}

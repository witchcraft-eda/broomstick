//! `aarch64` ARM NEON streaming scan, classification, waveform-pyramid, and
//! non-temporal `stnp` copy kernels.
#![deny(unsafe_op_in_unsafe_fn)]

use core::arch::aarch64::*;
use core::arch::asm;

use super::portable::{classify_one_f32, classify_one_f64};
use super::{BlockMinMax, ClassifyCounts};
use crate::portable::{max_num_f32, max_num_f64, min_num_f32, min_num_f64};

const F64_MIN_POS_HI32: u32 = 0x0010_0000;
const F64_NORMAL_SPAN_HI32: u32 = 0x7FE0_0000;
const F32_MIN_POS_BITS: u32 = 0x0080_0000;
const F32_NORMAL_SPAN_BITS: u32 = 0x7F00_0000;

#[inline(always)]
fn hi32_pair(a: uint64x2_t, b: uint64x2_t) -> uint32x4_t {
    // SAFETY: NEON is mandatory on AArch64.
    unsafe {
        let au = vreinterpretq_u32_u64(a);
        let bu = vreinterpretq_u32_u64(b);

        if cfg!(target_endian = "little") {
            vuzp2q_u32(au, bu)
        } else {
            vuzp1q_u32(au, bu)
        }
    }
}

#[inline]
pub(super) fn argmin_f64(src: &[f64]) -> Option<(usize, f64)> {
    let first = src.iter().position(|v| !v.is_nan())?;
    let mut best_idx = first;
    let mut best = src[first];
    let rest = &src[first + 1..];
    let base_offset = first + 1;

    let (chunks8, rem) = rest.as_chunks::<8>();

    // SAFETY: NEON is mandatory on AArch64; `vcltq_f64` is strictly false for NaN and ties.
    unsafe {
        let mut vbest = vdupq_n_f64(best);

        for (ci, chunk) in chunks8.iter().enumerate() {
            let p = chunk.as_ptr();
            let x0 = vld1q_f64(p);
            let x1 = vld1q_f64(p.add(2));
            let x2 = vld1q_f64(p.add(4));
            let x3 = vld1q_f64(p.add(6));

            let m01 = vorrq_u64(vcltq_f64(x0, vbest), vcltq_f64(x1, vbest));
            let m23 = vorrq_u64(vcltq_f64(x2, vbest), vcltq_f64(x3, vbest));
            let any = vorrq_u64(m01, m23);

            if vmaxvq_u32(vreinterpretq_u32_u64(any)) != 0 {
                let chunk_base = base_offset + ci * 8;

                for (j, &v) in chunk.iter().enumerate() {
                    if v < best {
                        best = v;
                        best_idx = chunk_base + j;
                    }
                }

                vbest = vdupq_n_f64(best);
            }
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
pub(super) fn argmax_f64(src: &[f64]) -> Option<(usize, f64)> {
    let first = src.iter().position(|v| !v.is_nan())?;
    let mut best_idx = first;
    let mut best = src[first];
    let rest = &src[first + 1..];
    let base_offset = first + 1;

    let (chunks8, rem) = rest.as_chunks::<8>();

    // SAFETY: NEON is mandatory on AArch64; `vcgtq_f64` is strictly false for NaN and ties.
    unsafe {
        let mut vbest = vdupq_n_f64(best);

        for (ci, chunk) in chunks8.iter().enumerate() {
            let p = chunk.as_ptr();
            let x0 = vld1q_f64(p);
            let x1 = vld1q_f64(p.add(2));
            let x2 = vld1q_f64(p.add(4));
            let x3 = vld1q_f64(p.add(6));

            let m01 = vorrq_u64(vcgtq_f64(x0, vbest), vcgtq_f64(x1, vbest));
            let m23 = vorrq_u64(vcgtq_f64(x2, vbest), vcgtq_f64(x3, vbest));
            let any = vorrq_u64(m01, m23);

            if vmaxvq_u32(vreinterpretq_u32_u64(any)) != 0 {
                let chunk_base = base_offset + ci * 8;

                for (j, &v) in chunk.iter().enumerate() {
                    if v > best {
                        best = v;
                        best_idx = chunk_base + j;
                    }
                }

                vbest = vdupq_n_f64(best);
            }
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
pub(super) fn argmin_f32(src: &[f32]) -> Option<(usize, f32)> {
    let first = src.iter().position(|v| !v.is_nan())?;
    let mut best_idx = first;
    let mut best = src[first];
    let rest = &src[first + 1..];
    let base_offset = first + 1;

    let (chunks16, rem) = rest.as_chunks::<16>();

    // SAFETY: NEON is mandatory on AArch64; `vcltq_f32` is strictly false for NaN and ties.
    unsafe {
        let mut vbest = vdupq_n_f32(best);

        for (ci, chunk) in chunks16.iter().enumerate() {
            let p = chunk.as_ptr();
            let x0 = vld1q_f32(p);
            let x1 = vld1q_f32(p.add(4));
            let x2 = vld1q_f32(p.add(8));
            let x3 = vld1q_f32(p.add(12));

            let m01 = vorrq_u32(vcltq_f32(x0, vbest), vcltq_f32(x1, vbest));
            let m23 = vorrq_u32(vcltq_f32(x2, vbest), vcltq_f32(x3, vbest));
            let any = vorrq_u32(m01, m23);

            if vmaxvq_u32(any) != 0 {
                let chunk_base = base_offset + ci * 16;

                for (j, &v) in chunk.iter().enumerate() {
                    if v < best {
                        best = v;
                        best_idx = chunk_base + j;
                    }
                }

                vbest = vdupq_n_f32(best);
            }
        }
    }

    let rem_base = base_offset + chunks16.len() * 16;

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

    let (chunks16, rem) = rest.as_chunks::<16>();

    // SAFETY: NEON is mandatory on AArch64; `vcgtq_f32` is strictly false for NaN and ties.
    unsafe {
        let mut vbest = vdupq_n_f32(best);

        for (ci, chunk) in chunks16.iter().enumerate() {
            let p = chunk.as_ptr();
            let x0 = vld1q_f32(p);
            let x1 = vld1q_f32(p.add(4));
            let x2 = vld1q_f32(p.add(8));
            let x3 = vld1q_f32(p.add(12));

            let m01 = vorrq_u32(vcgtq_f32(x0, vbest), vcgtq_f32(x1, vbest));
            let m23 = vorrq_u32(vcgtq_f32(x2, vbest), vcgtq_f32(x3, vbest));
            let any = vorrq_u32(m01, m23);

            if vmaxvq_u32(any) != 0 {
                let chunk_base = base_offset + ci * 16;

                for (j, &v) in chunk.iter().enumerate() {
                    if v > best {
                        best = v;
                        best_idx = chunk_base + j;
                    }
                }

                vbest = vdupq_n_f32(best);
            }
        }
    }

    let rem_base = base_offset + chunks16.len() * 16;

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

    let (chunks8, rem) = rest.as_chunks::<8>();

    // SAFETY: NEON is mandatory on AArch64; `vcltq_f64`/`vcgtq_f64` are false for NaN and ties.
    unsafe {
        let mut vmin = vdupq_n_f64(min_val);
        let mut vmax = vdupq_n_f64(max_val);

        for (ci, chunk) in chunks8.iter().enumerate() {
            let p = chunk.as_ptr();
            let x0 = vld1q_f64(p);
            let x1 = vld1q_f64(p.add(2));
            let x2 = vld1q_f64(p.add(4));
            let x3 = vld1q_f64(p.add(6));

            let lt01 = vorrq_u64(vcltq_f64(x0, vmin), vcltq_f64(x1, vmin));
            let lt23 = vorrq_u64(vcltq_f64(x2, vmin), vcltq_f64(x3, vmin));
            let gt01 = vorrq_u64(vcgtq_f64(x0, vmax), vcgtq_f64(x1, vmax));
            let gt23 = vorrq_u64(vcgtq_f64(x2, vmax), vcgtq_f64(x3, vmax));
            let any = vorrq_u64(vorrq_u64(lt01, lt23), vorrq_u64(gt01, gt23));

            if vmaxvq_u32(vreinterpretq_u32_u64(any)) != 0 {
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

                vmin = vdupq_n_f64(min_val);
                vmax = vdupq_n_f64(max_val);
            }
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
pub(super) fn argmin_argmax_f32(src: &[f32]) -> Option<((usize, f32), (usize, f32))> {
    let first = src.iter().position(|v| !v.is_nan())?;
    let mut min_idx = first;
    let mut min_val = src[first];
    let mut max_idx = first;
    let mut max_val = src[first];
    let rest = &src[first + 1..];
    let base_offset = first + 1;

    let (chunks16, rem) = rest.as_chunks::<16>();

    // SAFETY: NEON is mandatory on AArch64; `vcltq_f32`/`vcgtq_f32` are false for NaN and ties.
    unsafe {
        let mut vmin = vdupq_n_f32(min_val);
        let mut vmax = vdupq_n_f32(max_val);

        for (ci, chunk) in chunks16.iter().enumerate() {
            let p = chunk.as_ptr();
            let x0 = vld1q_f32(p);
            let x1 = vld1q_f32(p.add(4));
            let x2 = vld1q_f32(p.add(8));
            let x3 = vld1q_f32(p.add(12));

            let lt01 = vorrq_u32(vcltq_f32(x0, vmin), vcltq_f32(x1, vmin));
            let lt23 = vorrq_u32(vcltq_f32(x2, vmin), vcltq_f32(x3, vmin));
            let gt01 = vorrq_u32(vcgtq_f32(x0, vmax), vcgtq_f32(x1, vmax));
            let gt23 = vorrq_u32(vcgtq_f32(x2, vmax), vcgtq_f32(x3, vmax));
            let any = vorrq_u32(vorrq_u32(lt01, lt23), vorrq_u32(gt01, gt23));

            if vmaxvq_u32(any) != 0 {
                let chunk_base = base_offset + ci * 16;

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

                vmin = vdupq_n_f32(min_val);
                vmax = vdupq_n_f32(max_val);
            }
        }
    }

    let rem_base = base_offset + chunks16.len() * 16;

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
    let (chunks8, rem) = src.as_chunks::<8>();

    // SAFETY: Integer bit inspection has no FTZ/DAZ sensitivity; NEON is mandatory on AArch64.
    unsafe {
        let sign32 = vdupq_n_u32(0x8000_0000);
        let min_pos32 = vdupq_n_u32(F64_MIN_POS_HI32);
        let abs64 = vdupq_n_u64(0x7FFF_FFFF_FFFF_FFFF);

        for chunk in chunks8 {
            let p = chunk.as_ptr().cast::<u64>();
            let b0 = vld1q_u64(p);
            let b1 = vld1q_u64(p.add(2));
            let b2 = vld1q_u64(p.add(4));
            let b3 = vld1q_u64(p.add(6));

            let h01 = vsubq_u32(vbicq_u32(hi32_pair(b0, b1), sign32), min_pos32);
            let h23 = vsubq_u32(vbicq_u32(hi32_pair(b2, b3), sign32), min_pos32);

            if vmaxvq_u32(vmaxq_u32(h01, h23)) < F64_NORMAL_SPAN_HI32 {
                counts.finite += 8;
                continue;
            }

            let z01 = vorrq_u64(vandq_u64(b0, abs64), vandq_u64(b1, abs64));
            let z23 = vorrq_u64(vandq_u64(b2, abs64), vandq_u64(b3, abs64));

            if vmaxvq_u32(vreinterpretq_u32_u64(vorrq_u64(z01, z23))) == 0 {
                counts.finite += 8;
                counts.zero += 8;
                continue;
            }

            for &v in chunk {
                classify_one_f64(v, &mut counts);
            }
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
    let (chunks16, rem) = src.as_chunks::<16>();

    // SAFETY: Integer bit inspection has no FTZ/DAZ sensitivity; NEON is mandatory on AArch64.
    unsafe {
        let sign32 = vdupq_n_u32(0x8000_0000);
        let min_pos = vdupq_n_u32(F32_MIN_POS_BITS);

        for chunk in chunks16 {
            let p = chunk.as_ptr().cast::<u32>();
            let a0 = vbicq_u32(vld1q_u32(p), sign32);
            let a1 = vbicq_u32(vld1q_u32(p.add(4)), sign32);
            let a2 = vbicq_u32(vld1q_u32(p.add(8)), sign32);
            let a3 = vbicq_u32(vld1q_u32(p.add(12)), sign32);

            let s01 = vmaxq_u32(vsubq_u32(a0, min_pos), vsubq_u32(a1, min_pos));
            let s23 = vmaxq_u32(vsubq_u32(a2, min_pos), vsubq_u32(a3, min_pos));

            if vmaxvq_u32(vmaxq_u32(s01, s23)) < F32_NORMAL_SPAN_BITS {
                counts.finite += 16;
                continue;
            }

            let z = vorrq_u32(vorrq_u32(a0, a1), vorrq_u32(a2, a3));

            if vmaxvq_u32(z) == 0 {
                counts.finite += 16;
                counts.zero += 16;
                continue;
            }

            for &v in chunk {
                classify_one_f32(v, &mut counts);
            }
        }
    }

    for &v in rem {
        classify_one_f32(v, &mut counts);
    }

    counts
}

#[inline(always)]
fn min_max_block_f64(values: &[f64]) -> (f64, f64) {
    let (chunks8, rem8) = values.as_chunks::<8>();

    // SAFETY: NEON is mandatory on AArch64; 4-way unrolled `vminnmq_f64`/`vmaxnmq_f64`
    // streams 64 bytes/iter, ignores single NaNs, and orders `-0.0` before `+0.0`.
    unsafe {
        let nan = vdupq_n_f64(f64::NAN);
        let mut mn0 = nan;
        let mut mn1 = nan;
        let mut mn2 = nan;
        let mut mn3 = nan;
        let mut mx0 = nan;
        let mut mx1 = nan;
        let mut mx2 = nan;
        let mut mx3 = nan;

        for chunk in chunks8 {
            let p = chunk.as_ptr();
            let x0 = vld1q_f64(p);
            let x1 = vld1q_f64(p.add(2));
            let x2 = vld1q_f64(p.add(4));
            let x3 = vld1q_f64(p.add(6));

            mn0 = vminnmq_f64(mn0, x0);
            mx0 = vmaxnmq_f64(mx0, x0);
            mn1 = vminnmq_f64(mn1, x1);
            mx1 = vmaxnmq_f64(mx1, x1);
            mn2 = vminnmq_f64(mn2, x2);
            mx2 = vmaxnmq_f64(mx2, x2);
            mn3 = vminnmq_f64(mn3, x3);
            mx3 = vmaxnmq_f64(mx3, x3);
        }

        let (chunks2, rem) = rem8.as_chunks::<2>();

        for chunk in chunks2 {
            let x = vld1q_f64(chunk.as_ptr());
            mn0 = vminnmq_f64(mn0, x);
            mx0 = vmaxnmq_f64(mx0, x);
        }

        let mn01 = vminnmq_f64(mn0, mn1);
        let mn23 = vminnmq_f64(mn2, mn3);
        let mx01 = vmaxnmq_f64(mx0, mx1);
        let mx23 = vmaxnmq_f64(mx2, mx3);

        let mut mn = vminnmvq_f64(vminnmq_f64(mn01, mn23));
        let mut mx = vmaxnmvq_f64(vmaxnmq_f64(mx01, mx23));

        for &v in rem {
            mn = min_num_f64(mn, v);
            mx = max_num_f64(mx, v);
        }

        if mn.is_nan() {
            mn = f64::NAN;
        }

        if mx.is_nan() {
            mx = f64::NAN;
        }

        (mn, mx)
    }
}

#[inline(always)]
fn min_max_block_f32(values: &[f32]) -> (f32, f32) {
    let (chunks16, rem16) = values.as_chunks::<16>();

    // SAFETY: NEON is mandatory on AArch64; 4-way unrolled `vminnmq_f32`/`vmaxnmq_f32`
    // streams 64 bytes/iter, ignores single NaNs, and orders `-0.0` before `+0.0`.
    unsafe {
        let nan = vdupq_n_f32(f32::NAN);
        let mut mn0 = nan;
        let mut mn1 = nan;
        let mut mn2 = nan;
        let mut mn3 = nan;
        let mut mx0 = nan;
        let mut mx1 = nan;
        let mut mx2 = nan;
        let mut mx3 = nan;

        for chunk in chunks16 {
            let p = chunk.as_ptr();
            let x0 = vld1q_f32(p);
            let x1 = vld1q_f32(p.add(4));
            let x2 = vld1q_f32(p.add(8));
            let x3 = vld1q_f32(p.add(12));

            mn0 = vminnmq_f32(mn0, x0);
            mx0 = vmaxnmq_f32(mx0, x0);
            mn1 = vminnmq_f32(mn1, x1);
            mx1 = vmaxnmq_f32(mx1, x1);
            mn2 = vminnmq_f32(mn2, x2);
            mx2 = vmaxnmq_f32(mx2, x2);
            mn3 = vminnmq_f32(mn3, x3);
            mx3 = vmaxnmq_f32(mx3, x3);
        }

        let (chunks4, rem) = rem16.as_chunks::<4>();

        for chunk in chunks4 {
            let x = vld1q_f32(chunk.as_ptr());
            mn0 = vminnmq_f32(mn0, x);
            mx0 = vmaxnmq_f32(mx0, x);
        }

        let mn01 = vminnmq_f32(mn0, mn1);
        let mn23 = vminnmq_f32(mn2, mn3);
        let mx01 = vmaxnmq_f32(mx0, mx1);
        let mx23 = vmaxnmq_f32(mx2, mx3);

        let mut mn = vminnmvq_f32(vminnmq_f32(mn01, mn23));
        let mut mx = vmaxnmvq_f32(vmaxnmq_f32(mx01, mx23));

        for &v in rem {
            mn = min_num_f32(mn, v);
            mx = max_num_f32(mx, v);
        }

        if mn.is_nan() {
            mn = f32::NAN;
        }

        if mx.is_nan() {
            mx = f32::NAN;
        }

        (mn, mx)
    }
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
        let (min, max) = min_max_block_f64(block);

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
        let (min, max) = min_max_block_f32(block);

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
        return super::portable::bucket_min_max_f64(src, dst);
    }

    for (b, slot) in dst.iter_mut().enumerate() {
        let start = ((b as u128 * n as u128) / (m as u128)) as usize;
        let end = (((b + 1) as u128 * n as u128) / (m as u128)) as usize;
        let block = &src[start..end];
        let (min, max) = min_max_block_f64(block);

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
        return super::portable::bucket_min_max_f32(src, dst);
    }

    for (b, slot) in dst.iter_mut().enumerate() {
        let start = ((b as u128 * n as u128) / (m as u128)) as usize;
        let end = (((b + 1) as u128 * n as u128) / (m as u128)) as usize;
        let block = &src[start..end];
        let (min, max) = min_max_block_f32(block);

        *slot = BlockMinMax {
            first: block[0],
            min,
            max,
            last: block[block.len() - 1],
        };
    }

    m
}

/// Non-temporal streaming byte copy using AArch64 `stnp` on 32-byte aligned spans.
///
/// # Safety
///
/// `src` and `dst` must be valid, non-overlapping byte regions of length `len`.
#[inline]
pub(super) unsafe fn nt_copy_bytes(src: *const u8, dst: *mut u8, len: usize) {
    let prefix = dst.align_offset(32);

    if prefix >= len || len - prefix < 64 {
        // SAFETY: Forwarded non-overlapping validity precondition.
        unsafe { core::ptr::copy_nonoverlapping(src, dst, len) };
        return;
    }

    if prefix > 0 {
        // SAFETY: `prefix < len` and non-overlapping.
        unsafe { core::ptr::copy_nonoverlapping(src, dst, prefix) };
    }

    // SAFETY: `prefix < len`.
    let mut s = unsafe { src.add(prefix) };
    // SAFETY: `prefix < len`.
    let mut d = unsafe { dst.add(prefix) };
    let mut rem = len - prefix;
    let blocks64 = rem / 64;

    if blocks64 > 0 {
        let count = blocks64;

        // SAFETY: `d` is 32-byte aligned (valid for `stnp q0, q1`); `s` and `d` cover
        // `count * 64` valid non-overlapping bytes. `dmb ishst` fences non-temporal stores.
        unsafe {
            asm!(
                "2:",
                "ldp q0, q1, [{s}], #32",
                "ldp q2, q3, [{s}], #32",
                "stnp q0, q1, [{d}]",
                "stnp q2, q3, [{d}, #32]",
                "add {d}, {d}, #64",
                "subs {n}, {n}, #1",
                "b.ne 2b",
                "dmb ishst",
                s = inout(reg) s,
                d = inout(reg) d,
                n = inout(reg) count => _,
                out("v0") _,
                out("v1") _,
                out("v2") _,
                out("v3") _,
                options(nostack),
            );
        }

        rem -= blocks64 * 64;
    }

    if rem > 0 {
        // SAFETY: Remaining `rem` bytes are valid and non-overlapping.
        unsafe { core::ptr::copy_nonoverlapping(s, d, rem) };
    }
}

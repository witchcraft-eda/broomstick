//! `x86_64` AVX-512F and AVX2+FMA streaming scan, classification, waveform-pyramid,
//! and non-temporal streaming copy kernels.
#![deny(unsafe_op_in_unsafe_fn)]

use core::arch::x86_64::*;

use super::portable::{self, classify_one_f32, classify_one_f64};
use super::{BlockMinMax, ClassifyCounts};

#[inline]
pub(super) fn argmin_f64(src: &[f64]) -> Option<(usize, f64)> {
    if crate::avx512::has_avx512f() {
        // SAFETY: `has_avx512f()` verified AVX-512F, AVX2, and FMA support.
        unsafe { avx512::argmin_f64(src) }
    } else if crate::x86_64::has_avx2_fma() {
        // SAFETY: `has_avx2_fma()` verified AVX2 and FMA support.
        unsafe { avx2::argmin_f64(src) }
    } else {
        portable::argmin_f64(src)
    }
}

#[inline]
pub(super) fn argmax_f64(src: &[f64]) -> Option<(usize, f64)> {
    if crate::avx512::has_avx512f() {
        // SAFETY: `has_avx512f()` verified AVX-512F, AVX2, and FMA support.
        unsafe { avx512::argmax_f64(src) }
    } else if crate::x86_64::has_avx2_fma() {
        // SAFETY: `has_avx2_fma()` verified AVX2 and FMA support.
        unsafe { avx2::argmax_f64(src) }
    } else {
        portable::argmax_f64(src)
    }
}

#[inline]
pub(super) fn argmin_f32(src: &[f32]) -> Option<(usize, f32)> {
    if crate::avx512::has_avx512f() {
        // SAFETY: `has_avx512f()` verified AVX-512F, AVX2, and FMA support.
        unsafe { avx512::argmin_f32(src) }
    } else if crate::x86_64::has_avx2_fma() {
        // SAFETY: `has_avx2_fma()` verified AVX2 and FMA support.
        unsafe { avx2::argmin_f32(src) }
    } else {
        portable::argmin_f32(src)
    }
}

#[inline]
pub(super) fn argmax_f32(src: &[f32]) -> Option<(usize, f32)> {
    if crate::avx512::has_avx512f() {
        // SAFETY: `has_avx512f()` verified AVX-512F, AVX2, and FMA support.
        unsafe { avx512::argmax_f32(src) }
    } else if crate::x86_64::has_avx2_fma() {
        // SAFETY: `has_avx2_fma()` verified AVX2 and FMA support.
        unsafe { avx2::argmax_f32(src) }
    } else {
        portable::argmax_f32(src)
    }
}

#[inline]
pub(super) fn argmin_argmax_f64(src: &[f64]) -> Option<((usize, f64), (usize, f64))> {
    if crate::avx512::has_avx512f() {
        // SAFETY: `has_avx512f()` verified AVX-512F, AVX2, and FMA support.
        unsafe { avx512::argmin_argmax_f64(src) }
    } else if crate::x86_64::has_avx2_fma() {
        // SAFETY: `has_avx2_fma()` verified AVX2 and FMA support.
        unsafe { avx2::argmin_argmax_f64(src) }
    } else {
        portable::argmin_argmax_f64(src)
    }
}

#[inline]
pub(super) fn argmin_argmax_f32(src: &[f32]) -> Option<((usize, f32), (usize, f32))> {
    if crate::avx512::has_avx512f() {
        // SAFETY: `has_avx512f()` verified AVX-512F, AVX2, and FMA support.
        unsafe { avx512::argmin_argmax_f32(src) }
    } else if crate::x86_64::has_avx2_fma() {
        // SAFETY: `has_avx2_fma()` verified AVX2 and FMA support.
        unsafe { avx2::argmin_argmax_f32(src) }
    } else {
        portable::argmin_argmax_f32(src)
    }
}

#[inline]
pub(super) fn classify_counts_f64(src: &[f64]) -> ClassifyCounts {
    if crate::avx512::has_avx512f() {
        // SAFETY: `has_avx512f()` verified AVX-512F, AVX2, and FMA support.
        unsafe { avx512::classify_counts_f64(src) }
    } else if crate::x86_64::has_avx2_fma() {
        // SAFETY: `has_avx2_fma()` verified AVX2 and FMA support.
        unsafe { avx2::classify_counts_f64(src) }
    } else {
        portable::classify_counts_f64(src)
    }
}

#[inline]
pub(super) fn classify_counts_f32(src: &[f32]) -> ClassifyCounts {
    if crate::avx512::has_avx512f() {
        // SAFETY: `has_avx512f()` verified AVX-512F, AVX2, and FMA support.
        unsafe { avx512::classify_counts_f32(src) }
    } else if crate::x86_64::has_avx2_fma() {
        // SAFETY: `has_avx2_fma()` verified AVX2 and FMA support.
        unsafe { avx2::classify_counts_f32(src) }
    } else {
        portable::classify_counts_f32(src)
    }
}

#[inline]
pub(super) fn block_min_max_f64(
    src: &[f64],
    block_size: usize,
    dst: &mut [BlockMinMax<f64>],
) -> usize {
    if crate::avx512::has_avx512f() {
        // SAFETY: `has_avx512f()` verified AVX-512F, AVX2, and FMA support.
        unsafe { avx512::block_min_max_f64(src, block_size, dst) }
    } else if crate::x86_64::has_avx2_fma() {
        // SAFETY: `has_avx2_fma()` verified AVX2 and FMA support.
        unsafe { avx2::block_min_max_f64(src, block_size, dst) }
    } else {
        portable::block_min_max_f64(src, block_size, dst)
    }
}

#[inline]
pub(super) fn block_min_max_f32(
    src: &[f32],
    block_size: usize,
    dst: &mut [BlockMinMax<f32>],
) -> usize {
    if crate::avx512::has_avx512f() {
        // SAFETY: `has_avx512f()` verified AVX-512F, AVX2, and FMA support.
        unsafe { avx512::block_min_max_f32(src, block_size, dst) }
    } else if crate::x86_64::has_avx2_fma() {
        // SAFETY: `has_avx2_fma()` verified AVX2 and FMA support.
        unsafe { avx2::block_min_max_f32(src, block_size, dst) }
    } else {
        portable::block_min_max_f32(src, block_size, dst)
    }
}

#[inline]
pub(super) fn bucket_min_max_f64(src: &[f64], dst: &mut [BlockMinMax<f64>]) -> usize {
    if crate::avx512::has_avx512f() {
        // SAFETY: `has_avx512f()` verified AVX-512F, AVX2, and FMA support.
        unsafe { avx512::bucket_min_max_f64(src, dst) }
    } else if crate::x86_64::has_avx2_fma() {
        // SAFETY: `has_avx2_fma()` verified AVX2 and FMA support.
        unsafe { avx2::bucket_min_max_f64(src, dst) }
    } else {
        portable::bucket_min_max_f64(src, dst)
    }
}

#[inline]
pub(super) fn bucket_min_max_f32(src: &[f32], dst: &mut [BlockMinMax<f32>]) -> usize {
    if crate::avx512::has_avx512f() {
        // SAFETY: `has_avx512f()` verified AVX-512F, AVX2, and FMA support.
        unsafe { avx512::bucket_min_max_f32(src, dst) }
    } else if crate::x86_64::has_avx2_fma() {
        // SAFETY: `has_avx2_fma()` verified AVX2 and FMA support.
        unsafe { avx2::bucket_min_max_f32(src, dst) }
    } else {
        portable::bucket_min_max_f32(src, dst)
    }
}

/// Non-temporal streaming byte copy via `_mm512_stream_si512` or `_mm256_stream_si256`.
///
/// # Safety
///
/// `src` and `dst` must be valid, non-overlapping byte regions of length `len`.
#[inline]
pub(super) unsafe fn nt_copy_bytes(src: *const u8, dst: *mut u8, len: usize) {
    if crate::avx512::has_avx512f() {
        // SAFETY: Forwarded non-overlapping validity precondition and AVX-512F check.
        unsafe { avx512::nt_copy_bytes(src, dst, len) };
    } else if crate::x86_64::has_avx2_fma() {
        // SAFETY: Forwarded non-overlapping validity precondition and AVX2 check.
        unsafe { avx2::nt_copy_bytes(src, dst, len) };
    } else {
        // SAFETY: Forwarded non-overlapping validity precondition.
        unsafe { core::ptr::copy_nonoverlapping(src, dst, len) };
    }
}

mod avx2 {
    use super::*;

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn argmin_f64(src: &[f64]) -> Option<(usize, f64)> {
        let first = src.iter().position(|v| !v.is_nan())?;
        let mut best_idx = first;
        let mut best = src[first];
        let rest = &src[first + 1..];
        let base_offset = first + 1;
        let (chunks8, rem) = rest.as_chunks::<8>();

        // SAFETY: Caller verified AVX2+FMA; each chunk has 8 contiguous `f64`s.
        unsafe {
            let mut vbest = _mm256_set1_pd(best);

            for (ci, chunk) in chunks8.iter().enumerate() {
                let p = chunk.as_ptr();
                let x0 = _mm256_loadu_pd(p);
                let x1 = _mm256_loadu_pd(p.add(4));
                let m = _mm256_or_pd(
                    _mm256_cmp_pd::<_CMP_LT_OQ>(x0, vbest),
                    _mm256_cmp_pd::<_CMP_LT_OQ>(x1, vbest),
                );

                if _mm256_movemask_pd(m) != 0 {
                    let chunk_base = base_offset + ci * 8;

                    for (j, &v) in chunk.iter().enumerate() {
                        if v < best {
                            best = v;
                            best_idx = chunk_base + j;
                        }
                    }

                    vbest = _mm256_set1_pd(best);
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

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn argmax_f64(src: &[f64]) -> Option<(usize, f64)> {
        let first = src.iter().position(|v| !v.is_nan())?;
        let mut best_idx = first;
        let mut best = src[first];
        let rest = &src[first + 1..];
        let base_offset = first + 1;
        let (chunks8, rem) = rest.as_chunks::<8>();

        // SAFETY: Caller verified AVX2+FMA; each chunk has 8 contiguous `f64`s.
        unsafe {
            let mut vbest = _mm256_set1_pd(best);

            for (ci, chunk) in chunks8.iter().enumerate() {
                let p = chunk.as_ptr();
                let x0 = _mm256_loadu_pd(p);
                let x1 = _mm256_loadu_pd(p.add(4));
                let m = _mm256_or_pd(
                    _mm256_cmp_pd::<_CMP_GT_OQ>(x0, vbest),
                    _mm256_cmp_pd::<_CMP_GT_OQ>(x1, vbest),
                );

                if _mm256_movemask_pd(m) != 0 {
                    let chunk_base = base_offset + ci * 8;

                    for (j, &v) in chunk.iter().enumerate() {
                        if v > best {
                            best = v;
                            best_idx = chunk_base + j;
                        }
                    }

                    vbest = _mm256_set1_pd(best);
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

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn argmin_f32(src: &[f32]) -> Option<(usize, f32)> {
        let first = src.iter().position(|v| !v.is_nan())?;
        let mut best_idx = first;
        let mut best = src[first];
        let rest = &src[first + 1..];
        let base_offset = first + 1;
        let (chunks16, rem) = rest.as_chunks::<16>();

        // SAFETY: Caller verified AVX2+FMA; each chunk has 16 contiguous `f32`s.
        unsafe {
            let mut vbest = _mm256_set1_ps(best);

            for (ci, chunk) in chunks16.iter().enumerate() {
                let p = chunk.as_ptr();
                let x0 = _mm256_loadu_ps(p);
                let x1 = _mm256_loadu_ps(p.add(8));
                let m = _mm256_or_ps(
                    _mm256_cmp_ps::<_CMP_LT_OQ>(x0, vbest),
                    _mm256_cmp_ps::<_CMP_LT_OQ>(x1, vbest),
                );

                if _mm256_movemask_ps(m) != 0 {
                    let chunk_base = base_offset + ci * 16;

                    for (j, &v) in chunk.iter().enumerate() {
                        if v < best {
                            best = v;
                            best_idx = chunk_base + j;
                        }
                    }

                    vbest = _mm256_set1_ps(best);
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

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn argmax_f32(src: &[f32]) -> Option<(usize, f32)> {
        let first = src.iter().position(|v| !v.is_nan())?;
        let mut best_idx = first;
        let mut best = src[first];
        let rest = &src[first + 1..];
        let base_offset = first + 1;
        let (chunks16, rem) = rest.as_chunks::<16>();

        // SAFETY: Caller verified AVX2+FMA; each chunk has 16 contiguous `f32`s.
        unsafe {
            let mut vbest = _mm256_set1_ps(best);

            for (ci, chunk) in chunks16.iter().enumerate() {
                let p = chunk.as_ptr();
                let x0 = _mm256_loadu_ps(p);
                let x1 = _mm256_loadu_ps(p.add(8));
                let m = _mm256_or_ps(
                    _mm256_cmp_ps::<_CMP_GT_OQ>(x0, vbest),
                    _mm256_cmp_ps::<_CMP_GT_OQ>(x1, vbest),
                );

                if _mm256_movemask_ps(m) != 0 {
                    let chunk_base = base_offset + ci * 16;

                    for (j, &v) in chunk.iter().enumerate() {
                        if v > best {
                            best = v;
                            best_idx = chunk_base + j;
                        }
                    }

                    vbest = _mm256_set1_ps(best);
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

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn argmin_argmax_f64(src: &[f64]) -> Option<((usize, f64), (usize, f64))> {
        let first = src.iter().position(|v| !v.is_nan())?;
        let mut min_idx = first;
        let mut min_val = src[first];
        let mut max_idx = first;
        let mut max_val = src[first];
        let rest = &src[first + 1..];
        let base_offset = first + 1;
        let (chunks8, rem) = rest.as_chunks::<8>();

        // SAFETY: Caller verified AVX2+FMA; each chunk has 8 contiguous `f64`s.
        unsafe {
            let mut vmin = _mm256_set1_pd(min_val);
            let mut vmax = _mm256_set1_pd(max_val);

            for (ci, chunk) in chunks8.iter().enumerate() {
                let p = chunk.as_ptr();
                let x0 = _mm256_loadu_pd(p);
                let x1 = _mm256_loadu_pd(p.add(4));
                let lt = _mm256_or_pd(
                    _mm256_cmp_pd::<_CMP_LT_OQ>(x0, vmin),
                    _mm256_cmp_pd::<_CMP_LT_OQ>(x1, vmin),
                );
                let gt = _mm256_or_pd(
                    _mm256_cmp_pd::<_CMP_GT_OQ>(x0, vmax),
                    _mm256_cmp_pd::<_CMP_GT_OQ>(x1, vmax),
                );

                if _mm256_movemask_pd(_mm256_or_pd(lt, gt)) != 0 {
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

                    vmin = _mm256_set1_pd(min_val);
                    vmax = _mm256_set1_pd(max_val);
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

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn argmin_argmax_f32(src: &[f32]) -> Option<((usize, f32), (usize, f32))> {
        let first = src.iter().position(|v| !v.is_nan())?;
        let mut min_idx = first;
        let mut min_val = src[first];
        let mut max_idx = first;
        let mut max_val = src[first];
        let rest = &src[first + 1..];
        let base_offset = first + 1;
        let (chunks16, rem) = rest.as_chunks::<16>();

        // SAFETY: Caller verified AVX2+FMA; each chunk has 16 contiguous `f32`s.
        unsafe {
            let mut vmin = _mm256_set1_ps(min_val);
            let mut vmax = _mm256_set1_ps(max_val);

            for (ci, chunk) in chunks16.iter().enumerate() {
                let p = chunk.as_ptr();
                let x0 = _mm256_loadu_ps(p);
                let x1 = _mm256_loadu_ps(p.add(8));
                let lt = _mm256_or_ps(
                    _mm256_cmp_ps::<_CMP_LT_OQ>(x0, vmin),
                    _mm256_cmp_ps::<_CMP_LT_OQ>(x1, vmin),
                );
                let gt = _mm256_or_ps(
                    _mm256_cmp_ps::<_CMP_GT_OQ>(x0, vmax),
                    _mm256_cmp_ps::<_CMP_GT_OQ>(x1, vmax),
                );

                if _mm256_movemask_ps(_mm256_or_ps(lt, gt)) != 0 {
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

                    vmin = _mm256_set1_ps(min_val);
                    vmax = _mm256_set1_ps(max_val);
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

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn classify_counts_f64(src: &[f64]) -> ClassifyCounts {
        let mut counts = ClassifyCounts::default();
        let (chunks8, rem) = src.as_chunks::<8>();

        // SAFETY: Caller verified AVX2+FMA; pure integer exponent check avoids FTZ/DAZ.
        unsafe {
            let exp_mask = _mm256_set1_epi64x(0x7FF0_0000_0000_0000_u64 as i64);
            let zero = _mm256_setzero_si256();
            let abs_mask = _mm256_set1_epi64x(0x7FFF_FFFF_FFFF_FFFF_u64 as i64);

            for chunk in chunks8 {
                let p = chunk.as_ptr();
                let b0 = _mm256_castpd_si256(_mm256_loadu_pd(p));
                let b1 = _mm256_castpd_si256(_mm256_loadu_pd(p.add(4)));
                let e0 = _mm256_and_si256(b0, exp_mask);
                let e1 = _mm256_and_si256(b1, exp_mask);
                let bad0 = _mm256_or_si256(
                    _mm256_cmpeq_epi64(e0, zero),
                    _mm256_cmpeq_epi64(e0, exp_mask),
                );
                let bad1 = _mm256_or_si256(
                    _mm256_cmpeq_epi64(e1, zero),
                    _mm256_cmpeq_epi64(e1, exp_mask),
                );

                if _mm256_movemask_epi8(_mm256_or_si256(bad0, bad1)) == 0 {
                    counts.finite += 8;
                    continue;
                }

                let az = _mm256_or_si256(
                    _mm256_and_si256(b0, abs_mask),
                    _mm256_and_si256(b1, abs_mask),
                );

                if _mm256_testz_si256(az, az) != 0 {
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

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn classify_counts_f32(src: &[f32]) -> ClassifyCounts {
        let mut counts = ClassifyCounts::default();
        let (chunks16, rem) = src.as_chunks::<16>();

        // SAFETY: Caller verified AVX2+FMA; pure integer exponent check avoids FTZ/DAZ.
        unsafe {
            let exp_mask = _mm256_set1_epi32(0x7F80_0000_u32 as i32);
            let zero = _mm256_setzero_si256();
            let abs_mask = _mm256_set1_epi32(0x7FFF_FFFF_u32 as i32);

            for chunk in chunks16 {
                let p = chunk.as_ptr();
                let b0 = _mm256_castps_si256(_mm256_loadu_ps(p));
                let b1 = _mm256_castps_si256(_mm256_loadu_ps(p.add(8)));
                let e0 = _mm256_and_si256(b0, exp_mask);
                let e1 = _mm256_and_si256(b1, exp_mask);
                let bad0 = _mm256_or_si256(
                    _mm256_cmpeq_epi32(e0, zero),
                    _mm256_cmpeq_epi32(e0, exp_mask),
                );
                let bad1 = _mm256_or_si256(
                    _mm256_cmpeq_epi32(e1, zero),
                    _mm256_cmpeq_epi32(e1, exp_mask),
                );

                if _mm256_movemask_epi8(_mm256_or_si256(bad0, bad1)) == 0 {
                    counts.finite += 16;
                    continue;
                }

                let az = _mm256_or_si256(
                    _mm256_and_si256(b0, abs_mask),
                    _mm256_and_si256(b1, abs_mask),
                );

                if _mm256_testz_si256(az, az) != 0 {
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

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn block_min_max_f64(
        src: &[f64],
        block_size: usize,
        dst: &mut [BlockMinMax<f64>],
    ) -> usize {
        let num_blocks = src.len().div_ceil(block_size);

        for (b, slot) in dst[..num_blocks].iter_mut().enumerate() {
            let start = b * block_size;
            let end = (start + block_size).min(src.len());
            let block = &src[start..end];
            // SAFETY: Caller verified AVX2+FMA.
            let (min, max) = unsafe { crate::x86_64::avx2::min_max_f64(block) }.unwrap();

            *slot = BlockMinMax {
                first: block[0],
                min,
                max,
                last: block[block.len() - 1],
            };
        }

        num_blocks
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn block_min_max_f32(
        src: &[f32],
        block_size: usize,
        dst: &mut [BlockMinMax<f32>],
    ) -> usize {
        let num_blocks = src.len().div_ceil(block_size);

        for (b, slot) in dst[..num_blocks].iter_mut().enumerate() {
            let start = b * block_size;
            let end = (start + block_size).min(src.len());
            let block = &src[start..end];
            // SAFETY: Caller verified AVX2+FMA.
            let (min, max) = unsafe { crate::x86_64::avx2::min_max_f32(block) }.unwrap();

            *slot = BlockMinMax {
                first: block[0],
                min,
                max,
                last: block[block.len() - 1],
            };
        }

        num_blocks
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn bucket_min_max_f64(src: &[f64], dst: &mut [BlockMinMax<f64>]) -> usize {
        let n = src.len();
        let m = dst.len();

        if n <= m {
            return portable::bucket_min_max_f64(src, dst);
        }

        for (b, slot) in dst.iter_mut().enumerate() {
            let start = ((b as u128 * n as u128) / (m as u128)) as usize;
            let end = (((b + 1) as u128 * n as u128) / (m as u128)) as usize;
            let block = &src[start..end];
            // SAFETY: Caller verified AVX2+FMA.
            let (min, max) = unsafe { crate::x86_64::avx2::min_max_f64(block) }.unwrap();

            *slot = BlockMinMax {
                first: block[0],
                min,
                max,
                last: block[block.len() - 1],
            };
        }

        m
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn bucket_min_max_f32(src: &[f32], dst: &mut [BlockMinMax<f32>]) -> usize {
        let n = src.len();
        let m = dst.len();

        if n <= m {
            return portable::bucket_min_max_f32(src, dst);
        }

        for (b, slot) in dst.iter_mut().enumerate() {
            let start = ((b as u128 * n as u128) / (m as u128)) as usize;
            let end = (((b + 1) as u128 * n as u128) / (m as u128)) as usize;
            let block = &src[start..end];
            // SAFETY: Caller verified AVX2+FMA.
            let (min, max) = unsafe { crate::x86_64::avx2::min_max_f32(block) }.unwrap();

            *slot = BlockMinMax {
                first: block[0],
                min,
                max,
                last: block[block.len() - 1],
            };
        }

        m
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn nt_copy_bytes(src: *const u8, dst: *mut u8, len: usize) {
        let prefix = dst.align_offset(32);

        if prefix >= len || len - prefix < 64 {
            // SAFETY: Valid non-overlapping copy of `len` bytes.
            unsafe { core::ptr::copy_nonoverlapping(src, dst, len) };
            return;
        }

        if prefix > 0 {
            // SAFETY: `prefix < len` and non-overlapping.
            unsafe { core::ptr::copy_nonoverlapping(src, dst, prefix) };
        }

        // SAFETY: Caller verified AVX2+FMA and valid non-overlapping byte regions; `d` is 32-byte aligned.
        unsafe {
            let mut s = src.add(prefix);
            let mut d = dst.add(prefix);
            let mut rem = len - prefix;

            while rem >= 64 {
                let v0 = _mm256_loadu_si256(s.cast::<__m256i>());
                let v1 = _mm256_loadu_si256(s.add(32).cast::<__m256i>());
                _mm256_stream_si256(d.cast::<__m256i>(), v0);
                _mm256_stream_si256(d.add(32).cast::<__m256i>(), v1);
                s = s.add(64);
                d = d.add(64);
                rem -= 64;
            }

            if rem >= 32 {
                let v0 = _mm256_loadu_si256(s.cast::<__m256i>());
                _mm256_stream_si256(d.cast::<__m256i>(), v0);
                s = s.add(32);
                d = d.add(32);
                rem -= 32;
            }

            _mm_sfence();

            if rem > 0 {
                core::ptr::copy_nonoverlapping(s, d, rem);
            }
        }
    }
}

mod avx512 {
    use super::*;

    #[target_feature(enable = "avx512f,avx2,fma")]
    pub(super) unsafe fn argmin_f64(src: &[f64]) -> Option<(usize, f64)> {
        let first = src.iter().position(|v| !v.is_nan())?;
        let mut best_idx = first;
        let mut best = src[first];
        let rest = &src[first + 1..];
        let base_offset = first + 1;
        let (chunks16, rem) = rest.as_chunks::<16>();

        // SAFETY: Caller verified AVX-512F+AVX2+FMA; each chunk has 16 contiguous `f64`s.
        unsafe {
            let mut vbest = _mm512_set1_pd(best);

            for (ci, chunk) in chunks16.iter().enumerate() {
                let p = chunk.as_ptr();
                let x0 = _mm512_loadu_pd(p);
                let x1 = _mm512_loadu_pd(p.add(8));
                let m = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(x0, vbest)
                    | _mm512_cmp_pd_mask::<_CMP_LT_OQ>(x1, vbest);

                if m != 0 {
                    let chunk_base = base_offset + ci * 16;

                    for (j, &v) in chunk.iter().enumerate() {
                        if v < best {
                            best = v;
                            best_idx = chunk_base + j;
                        }
                    }

                    vbest = _mm512_set1_pd(best);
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

    #[target_feature(enable = "avx512f,avx2,fma")]
    pub(super) unsafe fn argmax_f64(src: &[f64]) -> Option<(usize, f64)> {
        let first = src.iter().position(|v| !v.is_nan())?;
        let mut best_idx = first;
        let mut best = src[first];
        let rest = &src[first + 1..];
        let base_offset = first + 1;
        let (chunks16, rem) = rest.as_chunks::<16>();

        // SAFETY: Caller verified AVX-512F+AVX2+FMA; each chunk has 16 contiguous `f64`s.
        unsafe {
            let mut vbest = _mm512_set1_pd(best);

            for (ci, chunk) in chunks16.iter().enumerate() {
                let p = chunk.as_ptr();
                let x0 = _mm512_loadu_pd(p);
                let x1 = _mm512_loadu_pd(p.add(8));
                let m = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(x0, vbest)
                    | _mm512_cmp_pd_mask::<_CMP_GT_OQ>(x1, vbest);

                if m != 0 {
                    let chunk_base = base_offset + ci * 16;

                    for (j, &v) in chunk.iter().enumerate() {
                        if v > best {
                            best = v;
                            best_idx = chunk_base + j;
                        }
                    }

                    vbest = _mm512_set1_pd(best);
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

    #[target_feature(enable = "avx512f,avx2,fma")]
    pub(super) unsafe fn argmin_f32(src: &[f32]) -> Option<(usize, f32)> {
        let first = src.iter().position(|v| !v.is_nan())?;
        let mut best_idx = first;
        let mut best = src[first];
        let rest = &src[first + 1..];
        let base_offset = first + 1;
        let (chunks32, rem) = rest.as_chunks::<32>();

        // SAFETY: Caller verified AVX-512F+AVX2+FMA; each chunk has 32 contiguous `f32`s.
        unsafe {
            let mut vbest = _mm512_set1_ps(best);

            for (ci, chunk) in chunks32.iter().enumerate() {
                let p = chunk.as_ptr();
                let x0 = _mm512_loadu_ps(p);
                let x1 = _mm512_loadu_ps(p.add(16));
                let m = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(x0, vbest)
                    | _mm512_cmp_ps_mask::<_CMP_LT_OQ>(x1, vbest);

                if m != 0 {
                    let chunk_base = base_offset + ci * 32;

                    for (j, &v) in chunk.iter().enumerate() {
                        if v < best {
                            best = v;
                            best_idx = chunk_base + j;
                        }
                    }

                    vbest = _mm512_set1_ps(best);
                }
            }
        }

        let rem_base = base_offset + chunks32.len() * 32;

        for (j, &v) in rem.iter().enumerate() {
            if v < best {
                best = v;
                best_idx = rem_base + j;
            }
        }

        Some((best_idx, best))
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    pub(super) unsafe fn argmax_f32(src: &[f32]) -> Option<(usize, f32)> {
        let first = src.iter().position(|v| !v.is_nan())?;
        let mut best_idx = first;
        let mut best = src[first];
        let rest = &src[first + 1..];
        let base_offset = first + 1;
        let (chunks32, rem) = rest.as_chunks::<32>();

        // SAFETY: Caller verified AVX-512F+AVX2+FMA; each chunk has 32 contiguous `f32`s.
        unsafe {
            let mut vbest = _mm512_set1_ps(best);

            for (ci, chunk) in chunks32.iter().enumerate() {
                let p = chunk.as_ptr();
                let x0 = _mm512_loadu_ps(p);
                let x1 = _mm512_loadu_ps(p.add(16));
                let m = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(x0, vbest)
                    | _mm512_cmp_ps_mask::<_CMP_GT_OQ>(x1, vbest);

                if m != 0 {
                    let chunk_base = base_offset + ci * 32;

                    for (j, &v) in chunk.iter().enumerate() {
                        if v > best {
                            best = v;
                            best_idx = chunk_base + j;
                        }
                    }

                    vbest = _mm512_set1_ps(best);
                }
            }
        }

        let rem_base = base_offset + chunks32.len() * 32;

        for (j, &v) in rem.iter().enumerate() {
            if v > best {
                best = v;
                best_idx = rem_base + j;
            }
        }

        Some((best_idx, best))
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    pub(super) unsafe fn argmin_argmax_f64(src: &[f64]) -> Option<((usize, f64), (usize, f64))> {
        let first = src.iter().position(|v| !v.is_nan())?;
        let mut min_idx = first;
        let mut min_val = src[first];
        let mut max_idx = first;
        let mut max_val = src[first];
        let rest = &src[first + 1..];
        let base_offset = first + 1;
        let (chunks16, rem) = rest.as_chunks::<16>();

        // SAFETY: Caller verified AVX-512F+AVX2+FMA; each chunk has 16 contiguous `f64`s.
        unsafe {
            let mut vmin = _mm512_set1_pd(min_val);
            let mut vmax = _mm512_set1_pd(max_val);

            for (ci, chunk) in chunks16.iter().enumerate() {
                let p = chunk.as_ptr();
                let x0 = _mm512_loadu_pd(p);
                let x1 = _mm512_loadu_pd(p.add(8));
                let m = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(x0, vmin)
                    | _mm512_cmp_pd_mask::<_CMP_LT_OQ>(x1, vmin)
                    | _mm512_cmp_pd_mask::<_CMP_GT_OQ>(x0, vmax)
                    | _mm512_cmp_pd_mask::<_CMP_GT_OQ>(x1, vmax);

                if m != 0 {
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

                    vmin = _mm512_set1_pd(min_val);
                    vmax = _mm512_set1_pd(max_val);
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

    #[target_feature(enable = "avx512f,avx2,fma")]
    pub(super) unsafe fn argmin_argmax_f32(src: &[f32]) -> Option<((usize, f32), (usize, f32))> {
        let first = src.iter().position(|v| !v.is_nan())?;
        let mut min_idx = first;
        let mut min_val = src[first];
        let mut max_idx = first;
        let mut max_val = src[first];
        let rest = &src[first + 1..];
        let base_offset = first + 1;
        let (chunks32, rem) = rest.as_chunks::<32>();

        // SAFETY: Caller verified AVX-512F+AVX2+FMA; each chunk has 32 contiguous `f32`s.
        unsafe {
            let mut vmin = _mm512_set1_ps(min_val);
            let mut vmax = _mm512_set1_ps(max_val);

            for (ci, chunk) in chunks32.iter().enumerate() {
                let p = chunk.as_ptr();
                let x0 = _mm512_loadu_ps(p);
                let x1 = _mm512_loadu_ps(p.add(16));
                let m = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(x0, vmin)
                    | _mm512_cmp_ps_mask::<_CMP_LT_OQ>(x1, vmin)
                    | _mm512_cmp_ps_mask::<_CMP_GT_OQ>(x0, vmax)
                    | _mm512_cmp_ps_mask::<_CMP_GT_OQ>(x1, vmax);

                if m != 0 {
                    let chunk_base = base_offset + ci * 32;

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

                    vmin = _mm512_set1_ps(min_val);
                    vmax = _mm512_set1_ps(max_val);
                }
            }
        }

        let rem_base = base_offset + chunks32.len() * 32;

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

    #[target_feature(enable = "avx512f,avx2,fma")]
    pub(super) unsafe fn classify_counts_f64(src: &[f64]) -> ClassifyCounts {
        let mut counts = ClassifyCounts::default();
        let (chunks16, rem) = src.as_chunks::<16>();

        // SAFETY: Caller verified AVX-512F+AVX2+FMA; pure integer exponent check avoids FTZ/DAZ.
        unsafe {
            let exp_mask = _mm512_set1_epi64(0x7FF0_0000_0000_0000_u64 as i64);
            let zero = _mm512_setzero_si512();
            let abs_mask = _mm512_set1_epi64(0x7FFF_FFFF_FFFF_FFFF_u64 as i64);

            for chunk in chunks16 {
                let p = chunk.as_ptr();
                let b0 = _mm512_castpd_si512(_mm512_loadu_pd(p));
                let b1 = _mm512_castpd_si512(_mm512_loadu_pd(p.add(8)));
                let e0 = _mm512_and_si512(b0, exp_mask);
                let e1 = _mm512_and_si512(b1, exp_mask);
                let bad = _mm512_cmpeq_epi64_mask(e0, zero)
                    | _mm512_cmpeq_epi64_mask(e0, exp_mask)
                    | _mm512_cmpeq_epi64_mask(e1, zero)
                    | _mm512_cmpeq_epi64_mask(e1, exp_mask);

                if bad == 0 {
                    counts.finite += 16;
                    continue;
                }

                let az = _mm512_or_si512(
                    _mm512_and_si512(b0, abs_mask),
                    _mm512_and_si512(b1, abs_mask),
                );

                if _mm512_test_epi64_mask(az, az) == 0 {
                    counts.finite += 16;
                    counts.zero += 16;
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

    #[target_feature(enable = "avx512f,avx2,fma")]
    pub(super) unsafe fn classify_counts_f32(src: &[f32]) -> ClassifyCounts {
        let mut counts = ClassifyCounts::default();
        let (chunks32, rem) = src.as_chunks::<32>();

        // SAFETY: Caller verified AVX-512F+AVX2+FMA; pure integer exponent check avoids FTZ/DAZ.
        unsafe {
            let exp_mask = _mm512_set1_epi32(0x7F80_0000_u32 as i32);
            let zero = _mm512_setzero_si512();
            let abs_mask = _mm512_set1_epi32(0x7FFF_FFFF_u32 as i32);

            for chunk in chunks32 {
                let p = chunk.as_ptr();
                let b0 = _mm512_castps_si512(_mm512_loadu_ps(p));
                let b1 = _mm512_castps_si512(_mm512_loadu_ps(p.add(16)));
                let e0 = _mm512_and_si512(b0, exp_mask);
                let e1 = _mm512_and_si512(b1, exp_mask);
                let bad = _mm512_cmpeq_epi32_mask(e0, zero)
                    | _mm512_cmpeq_epi32_mask(e0, exp_mask)
                    | _mm512_cmpeq_epi32_mask(e1, zero)
                    | _mm512_cmpeq_epi32_mask(e1, exp_mask);

                if bad == 0 {
                    counts.finite += 32;
                    continue;
                }

                let az = _mm512_or_si512(
                    _mm512_and_si512(b0, abs_mask),
                    _mm512_and_si512(b1, abs_mask),
                );

                if _mm512_test_epi32_mask(az, az) == 0 {
                    counts.finite += 32;
                    counts.zero += 32;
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

    #[target_feature(enable = "avx512f,avx2,fma")]
    pub(super) unsafe fn block_min_max_f64(
        src: &[f64],
        block_size: usize,
        dst: &mut [BlockMinMax<f64>],
    ) -> usize {
        let num_blocks = src.len().div_ceil(block_size);

        for (b, slot) in dst[..num_blocks].iter_mut().enumerate() {
            let start = b * block_size;
            let end = (start + block_size).min(src.len());
            let block = &src[start..end];
            // SAFETY: Caller verified AVX-512F+AVX2+FMA.
            let (min, max) = unsafe { crate::avx512::min_max_f64(block) }.unwrap();

            *slot = BlockMinMax {
                first: block[0],
                min,
                max,
                last: block[block.len() - 1],
            };
        }

        num_blocks
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    pub(super) unsafe fn block_min_max_f32(
        src: &[f32],
        block_size: usize,
        dst: &mut [BlockMinMax<f32>],
    ) -> usize {
        let num_blocks = src.len().div_ceil(block_size);

        for (b, slot) in dst[..num_blocks].iter_mut().enumerate() {
            let start = b * block_size;
            let end = (start + block_size).min(src.len());
            let block = &src[start..end];
            // SAFETY: Caller verified AVX-512F+AVX2+FMA.
            let (min, max) = unsafe { crate::avx512::min_max_f32(block) }.unwrap();

            *slot = BlockMinMax {
                first: block[0],
                min,
                max,
                last: block[block.len() - 1],
            };
        }

        num_blocks
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    pub(super) unsafe fn bucket_min_max_f64(src: &[f64], dst: &mut [BlockMinMax<f64>]) -> usize {
        let n = src.len();
        let m = dst.len();

        if n <= m {
            return portable::bucket_min_max_f64(src, dst);
        }

        for (b, slot) in dst.iter_mut().enumerate() {
            let start = ((b as u128 * n as u128) / (m as u128)) as usize;
            let end = (((b + 1) as u128 * n as u128) / (m as u128)) as usize;
            let block = &src[start..end];
            // SAFETY: Caller verified AVX-512F+AVX2+FMA.
            let (min, max) = unsafe { crate::avx512::min_max_f64(block) }.unwrap();

            *slot = BlockMinMax {
                first: block[0],
                min,
                max,
                last: block[block.len() - 1],
            };
        }

        m
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    pub(super) unsafe fn bucket_min_max_f32(src: &[f32], dst: &mut [BlockMinMax<f32>]) -> usize {
        let n = src.len();
        let m = dst.len();

        if n <= m {
            return portable::bucket_min_max_f32(src, dst);
        }

        for (b, slot) in dst.iter_mut().enumerate() {
            let start = ((b as u128 * n as u128) / (m as u128)) as usize;
            let end = (((b + 1) as u128 * n as u128) / (m as u128)) as usize;
            let block = &src[start..end];
            // SAFETY: Caller verified AVX-512F+AVX2+FMA.
            let (min, max) = unsafe { crate::avx512::min_max_f32(block) }.unwrap();

            *slot = BlockMinMax {
                first: block[0],
                min,
                max,
                last: block[block.len() - 1],
            };
        }

        m
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    pub(super) unsafe fn nt_copy_bytes(src: *const u8, dst: *mut u8, len: usize) {
        let prefix = dst.align_offset(64);

        if prefix >= len || len - prefix < 128 {
            // SAFETY: Valid non-overlapping copy of `len` bytes.
            unsafe { core::ptr::copy_nonoverlapping(src, dst, len) };
            return;
        }

        if prefix > 0 {
            // SAFETY: `prefix < len` and non-overlapping.
            unsafe { core::ptr::copy_nonoverlapping(src, dst, prefix) };
        }

        // SAFETY: Caller verified AVX-512F and valid non-overlapping byte regions; `d` is 64-byte aligned.
        unsafe {
            let mut s = src.add(prefix);
            let mut d = dst.add(prefix);
            let mut rem = len - prefix;

            while rem >= 128 {
                let v0 = _mm512_loadu_si512(s.cast::<__m512i>());
                let v1 = _mm512_loadu_si512(s.add(64).cast::<__m512i>());
                _mm512_stream_si512(d.cast::<__m512i>(), v0);
                _mm512_stream_si512(d.add(64).cast::<__m512i>(), v1);
                s = s.add(128);
                d = d.add(128);
                rem -= 128;
            }

            if rem >= 64 {
                let v0 = _mm512_loadu_si512(s.cast::<__m512i>());
                _mm512_stream_si512(d.cast::<__m512i>(), v0);
                s = s.add(64);
                d = d.add(64);
                rem -= 64;
            }

            _mm_sfence();

            if rem > 0 {
                core::ptr::copy_nonoverlapping(s, d, rem);
            }
        }
    }
}

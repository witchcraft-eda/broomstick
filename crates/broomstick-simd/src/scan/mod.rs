//! Streaming scan, IEEE classification, waveform-pyramid LOD, and non-temporal copy kernels.
//!
//! Every kernel is `#![no_std]`, performs zero heap allocations, validates slice lengths
//! atomically before mutating outputs, and produces **bit-for-bit identical** results across
//! ARM NEON, x86_64 AVX-512F / AVX2+FMA, `wasm32` `simd128`, and portable Rust.

use broomstick_core::Float;

use crate::lanes::{self, BranchlessMask as _};
use crate::{LengthMismatch, SimdScalar};

pub mod portable;

#[cfg(all(target_arch = "aarch64", not(miri)))]
mod neon;

#[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
mod wasm;

#[cfg(all(target_arch = "x86_64", not(miri)))]
mod x86_64;

#[cfg(all(target_arch = "aarch64", not(miri)))]
use neon as backend;
#[cfg(any(
    miri,
    not(any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128")
    ))
))]
use portable as backend;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
use wasm as backend;
#[cfg(all(target_arch = "x86_64", not(miri)))]
use x86_64 as backend;

/// Minimum byte span above which [`nt_copy`] uses non-temporal streaming stores (`16 MiB`),
/// avoiding cache eviction on L2/L3-hot buffers.
#[cfg(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(miri)))]
const NT_COPY_THRESHOLD_BYTES: usize = 16 * 1024 * 1024;

/// IEEE-754 floating-point category histogram returned by [`classify_counts`].
///
/// Invariant: `finite + nan + pos_inf + neg_inf == src.len()`, and
/// `subnormal + zero <= finite` (`normal = finite - subnormal - zero`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ClassifyCounts {
    /// Total finite elements (`normal + subnormal + zero`).
    pub finite: usize,
    /// Total `NaN` elements (quiet or signaling).
    pub nan: usize,
    /// Total `+∞` elements.
    pub pos_inf: usize,
    /// Total `-∞` elements.
    pub neg_inf: usize,
    /// Total nonzero subnormal elements (subset of `finite`).
    pub subnormal: usize,
    /// Total signed zero (`+0.0` or `-0.0`) elements (subset of `finite`).
    pub zero: usize,
}

/// Four-tuple level-of-detail (LOD) waveform summary for a contiguous sample block.
///
/// Preserves entry/exit continuity (`first`, `last`) alongside exact extrema (`min`, `max`),
/// enabling zero-artifact envelope rendering in waveform pyramids.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlockMinMax<F> {
    /// First sample in the block.
    pub first: F,
    /// Minimum non-`NaN` sample in the block (or `NaN` if every sample is `NaN`).
    pub min: F,
    /// Maximum non-`NaN` sample in the block (or `NaN` if every sample is `NaN`).
    pub max: F,
    /// Last sample in the block.
    pub last: F,
}

struct StrictlyIncreasingKernel<'a, S> {
    src: &'a [S],
}

impl<S: Float> lanes::SimdKernel<S> for StrictlyIncreasingKernel<'_, S> {
    type Output = bool;

    #[inline]
    fn run<V: lanes::SimdVector<Scalar = S>>(self) -> bool {
        let len = self.src.len();

        if len == 0 {
            return true;
        }

        if !self.src[0].is_finite() || !self.src[len - 1].is_finite() {
            return false;
        }

        if len == 1 {
            return true;
        }

        let pairs = len - 1;
        let width = V::lanes();
        let mut pos = 0;

        while pos + 2 * width <= pairs {
            let a0 = V::load_unaligned(&self.src[pos..]);
            let b0 = V::load_unaligned(&self.src[pos + 1..]);
            let a1 = V::load_unaligned(&self.src[pos + width..]);
            let b1 = V::load_unaligned(&self.src[pos + width + 1..]);

            if !(a0.lt(b0) & a1.lt(b1)).all() {
                return false;
            }

            pos += 2 * width;
        }

        while pos + width <= pairs {
            let a = V::load_unaligned(&self.src[pos..]);
            let b = V::load_unaligned(&self.src[pos + 1..]);

            if !a.lt(b).all() {
                return false;
            }

            pos += width;
        }

        for i in pos..pairs {
            if self.src[i].partial_cmp(&self.src[i + 1]) != Some(core::cmp::Ordering::Less) {
                return false;
            }
        }

        true
    }
}

pub(crate) trait ScanKernels: Sized {
    fn scan_argmin(src: &[Self]) -> Option<(usize, Self)>;
    fn scan_argmax(src: &[Self]) -> Option<(usize, Self)>;
    fn scan_argmin_argmax(src: &[Self]) -> Option<((usize, Self), (usize, Self))>;
    fn scan_is_strictly_increasing(src: &[Self]) -> bool;
    fn scan_classify(src: &[Self]) -> ClassifyCounts;
    fn scan_block_min_max(src: &[Self], block_size: usize, dst: &mut [BlockMinMax<Self>]) -> usize;
    fn scan_bucket_min_max(src: &[Self], dst: &mut [BlockMinMax<Self>]) -> usize;
}

impl ScanKernels for f64 {
    #[inline]
    fn scan_argmin(src: &[Self]) -> Option<(usize, Self)> {
        backend::argmin_f64(src)
    }

    #[inline]
    fn scan_argmax(src: &[Self]) -> Option<(usize, Self)> {
        backend::argmax_f64(src)
    }

    #[inline]
    fn scan_argmin_argmax(src: &[Self]) -> Option<((usize, Self), (usize, Self))> {
        backend::argmin_argmax_f64(src)
    }

    #[inline]
    fn scan_is_strictly_increasing(src: &[Self]) -> bool {
        lanes::dispatch_simd_f64(StrictlyIncreasingKernel { src })
    }

    #[inline]
    fn scan_classify(src: &[Self]) -> ClassifyCounts {
        backend::classify_counts_f64(src)
    }

    #[inline]
    fn scan_block_min_max(src: &[Self], block_size: usize, dst: &mut [BlockMinMax<Self>]) -> usize {
        backend::block_min_max_f64(src, block_size, dst)
    }

    #[inline]
    fn scan_bucket_min_max(src: &[Self], dst: &mut [BlockMinMax<Self>]) -> usize {
        backend::bucket_min_max_f64(src, dst)
    }
}

impl ScanKernels for f32 {
    #[inline]
    fn scan_argmin(src: &[Self]) -> Option<(usize, Self)> {
        backend::argmin_f32(src)
    }

    #[inline]
    fn scan_argmax(src: &[Self]) -> Option<(usize, Self)> {
        backend::argmax_f32(src)
    }

    #[inline]
    fn scan_argmin_argmax(src: &[Self]) -> Option<((usize, Self), (usize, Self))> {
        backend::argmin_argmax_f32(src)
    }

    #[inline]
    fn scan_is_strictly_increasing(src: &[Self]) -> bool {
        lanes::dispatch_simd_f32(StrictlyIncreasingKernel { src })
    }

    #[inline]
    fn scan_classify(src: &[Self]) -> ClassifyCounts {
        backend::classify_counts_f32(src)
    }

    #[inline]
    fn scan_block_min_max(src: &[Self], block_size: usize, dst: &mut [BlockMinMax<Self>]) -> usize {
        backend::block_min_max_f32(src, block_size, dst)
    }

    #[inline]
    fn scan_bucket_min_max(src: &[Self], dst: &mut [BlockMinMax<Self>]) -> usize {
        backend::bucket_min_max_f32(src, dst)
    }
}

/// Return the `(index, value)` of the first minimum non-`NaN` element in `src`.
///
/// Ties resolve to the earliest index; returns `None` if `src` is empty or contains only `NaN`.
#[inline]
#[must_use]
pub fn argmin<F: SimdScalar>(src: &[F]) -> Option<(usize, F)> {
    F::scan_argmin(src)
}

/// Return the `(index, value)` of the first maximum non-`NaN` element in `src`.
///
/// Ties resolve to the earliest index; returns `None` if `src` is empty or contains only `NaN`.
#[inline]
#[must_use]
pub fn argmax<F: SimdScalar>(src: &[F]) -> Option<(usize, F)> {
    F::scan_argmax(src)
}

/// Return `((min_idx, min_val), (max_idx, max_val))` in a single memory pass.
///
/// Both extrema ignore `NaN`s and resolve ties to the earliest index, matching
/// `(argmin(src)?, argmax(src)?)` bit-for-bit across all backends. Returns `None` if `src`
/// is empty or contains only `NaN`.
#[inline]
#[must_use]
pub fn argmin_argmax<F: SimdScalar>(src: &[F]) -> Option<((usize, F), (usize, F))> {
    F::scan_argmin_argmax(src)
}

/// Return `true` if and only if every element in `src` is finite and `src[i] < src[i + 1]`
/// for every adjacent pair `i` (vacuously `true` for empty slices; checks finiteness for
/// 1-element slices).
#[inline]
#[must_use]
pub fn is_strictly_increasing<F: SimdScalar>(src: &[F]) -> bool {
    F::scan_is_strictly_increasing(src)
}

/// Classify every element of `src` by IEEE-754 bit pattern without FTZ/DAZ sensitivity.
#[inline]
#[must_use]
pub fn classify_counts<F: SimdScalar>(src: &[F]) -> ClassifyCounts {
    F::scan_classify(src)
}

/// Summarize `src` into contiguous fixed-size blocks of `block_size` samples (the final
/// block may be shorter), writing 4-tuple [`BlockMinMax`] LOD summaries into `dst` and
/// returning the number of blocks written (`src.len().div_ceil(block_size)`).
///
/// # Errors
///
/// Returns [`LengthMismatch`] without modifying `dst` if `block_size == 0` or if
/// `dst.len() < src.len().div_ceil(block_size)`.
#[inline]
pub fn block_min_max_into<F: SimdScalar>(
    src: &[F],
    block_size: usize,
    dst: &mut [BlockMinMax<F>],
) -> Result<usize, LengthMismatch> {
    if block_size == 0 {
        return Err(LengthMismatch {
            expected: 1,
            actual: 0,
        });
    }

    if src.is_empty() {
        return Ok(0);
    }

    let num_blocks = src.len().div_ceil(block_size);

    if dst.len() < num_blocks {
        return Err(LengthMismatch {
            expected: num_blocks,
            actual: dst.len(),
        });
    }

    Ok(F::scan_block_min_max(src, block_size, dst))
}

/// Partition `src` across `dst.len()` proportional pixel buckets (`[b*n/m .. (b+1)*n/m)`),
/// writing 4-tuple [`BlockMinMax`] LOD summaries into `dst` and returning the number of
/// non-empty buckets written (`src.len().min(dst.len())`).
///
/// # Errors
///
/// Returns [`LengthMismatch`] without modifying `dst` if `src` is non-empty and `dst` is empty.
#[inline]
pub fn bucket_min_max_into<F: SimdScalar>(
    src: &[F],
    dst: &mut [BlockMinMax<F>],
) -> Result<usize, LengthMismatch> {
    if src.is_empty() {
        return Ok(0);
    }

    if dst.is_empty() {
        return Err(LengthMismatch {
            expected: 1,
            actual: 0,
        });
    }

    Ok(F::scan_bucket_min_max(src, dst))
}

/// Bit-exact zero-allocation copy using non-temporal streaming stores (`stnp` on AArch64,
/// `_mm512_stream_si512` / `_mm256_stream_si256` on x86_64) for large spans (`>= 16 MiB`)
/// and standard cached copy for smaller L2/L3-hot spans or fallback targets.
///
/// # Errors
///
/// Returns [`LengthMismatch`] without modifying `dst` if `src.len() != dst.len()`.
#[inline]
pub fn nt_copy<T: Copy>(src: &[T], dst: &mut [T]) -> Result<(), LengthMismatch> {
    LengthMismatch::check(src.len(), dst.len())?;

    let byte_len = core::mem::size_of_val(src);

    if byte_len == 0 {
        return Ok(());
    }

    #[cfg(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(miri)))]
    if byte_len >= NT_COPY_THRESHOLD_BYTES {
        // SAFETY: `src` (`&[T]`) and `dst` (`&mut [T]`) are valid, disjoint slices of `byte_len` bytes.
        unsafe {
            backend::nt_copy_bytes(
                src.as_ptr().cast::<u8>(),
                dst.as_mut_ptr().cast::<u8>(),
                byte_len,
            );
        }

        return Ok(());
    }

    dst.copy_from_slice(src);

    Ok(())
}

#[cfg(test)]
mod tests {
    use std::vec;
    use std::vec::Vec;

    use super::*;

    #[cfg(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(miri)))]
    #[test]
    fn nt_copy_bytes_handles_all_alignments_and_lengths() {
        let src: Vec<u8> = (0..4096usize)
            .map(|i| ((i.wrapping_mul(131) + 17) & 0xFF) as u8)
            .collect();

        for dst_offset in [0usize, 1, 7, 15, 16, 31, 32, 48, 63] {
            for len in [0usize, 1, 15, 31, 32, 63, 64, 65, 127, 128, 129, 255, 1025] {
                let src_offset = (dst_offset * 3) % 37;
                let mut dst = vec![0xAA_u8; dst_offset + len + 16];

                // SAFETY: `src` and `dst` subranges are disjoint and valid for `len` bytes.
                unsafe {
                    backend::nt_copy_bytes(
                        src.as_ptr().add(src_offset),
                        dst.as_mut_ptr().add(dst_offset),
                        len,
                    );
                }

                assert!(dst[..dst_offset].iter().all(|&b| b == 0xAA));
                assert_eq!(
                    &dst[dst_offset..dst_offset + len],
                    &src[src_offset..src_offset + len]
                );
                assert!(dst[dst_offset + len..].iter().all(|&b| b == 0xAA));
            }
        }
    }

    #[test]
    fn strictly_increasing_edges_and_lengths() {
        assert!(is_strictly_increasing::<f64>(&[]));
        assert!(is_strictly_increasing(&[1.0_f64]));
        assert!(!is_strictly_increasing(&[f64::NAN]));
        assert!(!is_strictly_increasing(&[f64::INFINITY]));
        assert!(!is_strictly_increasing(&[f64::NEG_INFINITY]));
        assert!(!is_strictly_increasing(&[f64::NEG_INFINITY, 0.0, 1.0]));
        assert!(!is_strictly_increasing(&[0.0, 1.0, f64::INFINITY]));
        assert!(!is_strictly_increasing(&[-0.0_f64, 0.0]));
        assert!(!is_strictly_increasing(&[1.0_f64, 1.0]));
        assert!(is_strictly_increasing(&[-f64::MAX, 0.0, f64::MAX]));

        assert!(is_strictly_increasing::<f32>(&[]));
        assert!(is_strictly_increasing(&[1.0_f32]));
        assert!(!is_strictly_increasing(&[f32::NAN]));
        assert!(!is_strictly_increasing(&[f32::NEG_INFINITY, 0.0_f32, 1.0]));
        assert!(!is_strictly_increasing(&[0.0_f32, 1.0, f32::INFINITY]));

        for len in 0..=67 {
            let inc64: Vec<f64> = (0..len).map(|i| (i as f64) * 0.25 - 10.0).collect();
            assert!(is_strictly_increasing(&inc64));

            let inc32: Vec<f32> = (0..len).map(|i| (i as f32) * 0.25 - 10.0).collect();
            assert!(is_strictly_increasing(&inc32));

            if len >= 2 {
                let mut eq64 = inc64.clone();
                eq64[len - 1] = eq64[len - 2];
                assert!(!is_strictly_increasing(&eq64));

                let mut nan64 = inc64.clone();
                nan64[len / 2] = f64::NAN;
                assert!(!is_strictly_increasing(&nan64));

                let mut eq32 = inc32.clone();
                eq32[len / 2] = eq32[len / 2 - 1];
                assert!(!is_strictly_increasing(&eq32));
            }
        }
    }
}

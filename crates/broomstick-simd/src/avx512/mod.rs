//! `x86_64` AVX-512F 8-wide `f64` / 16-wide `f32` kernels matching [`super::portable`] bit-for-bit.
//!
//! Under `std` without compile-time `+avx512f`, dispatched dynamically when
//! `avx512f`, `avx2`, and `fma` are detected at runtime. Under `#![no_std]`,
//! enabled when compiled with `-C target-feature=+avx512f`.
//!
//! Transforms are 2× unrolled (16 `f64` / 32 `f32` elements per loop iteration)
//! to saturate dual 512-bit execution pipes (e.g. AMD Zen 5). Extrema scans use
//! 2×-unrolled `VMIN`/`VMAX` with exact NaN and signed-zero resolution.
//! Compensated reductions pipeline 2×4 `f64` / 4×4 `f32` Neumaier error terms
//! in ZMM registers while preserving the exact 4-lane recurrence order of
//! [`super::portable`], and `norm_l2` fuses magnitude/non-finite tracking with
//! unscaled `sum_sq` in a single optimistic pass.
#![deny(unsafe_op_in_unsafe_fn)]

use core::arch::x86_64::*;
use core::sync::atomic::{AtomicUsize, Ordering};

use super::x86_64::avx2;
use super::{F32_EXP_MASK, F64_EXP_MASK};

pub(crate) mod dq_vl;
mod reductions;

pub(crate) use reductions::*;

pub(super) const F64_ABS_MASK: i64 = 0x7FFF_FFFF_FFFF_FFFF_u64 as i64;
pub(super) const F32_ABS_MASK: i32 = 0x7FFF_FFFF_u32 as i32;

const DEFAULT_STREAM_THRESHOLD_BYTES: usize = 48 * 1024 * 1024;
const MIN_STREAM_THRESHOLD_BYTES: usize = 4 * 1024 * 1024;
const MAX_STREAM_THRESHOLD_BYTES: usize = 256 * 1024 * 1024;
static STREAM_THRESHOLD_BYTES: AtomicUsize = AtomicUsize::new(0);

#[inline(always)]
pub(crate) fn has_avx512f() -> bool {
    #[cfg(all(
        target_feature = "avx512f",
        target_feature = "avx2",
        target_feature = "fma"
    ))]
    {
        true
    }

    #[cfg(all(
        feature = "std",
        not(all(
            target_feature = "avx512f",
            target_feature = "avx2",
            target_feature = "fma"
        ))
    ))]
    {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
    }

    #[cfg(all(
        not(feature = "std"),
        not(all(
            target_feature = "avx512f",
            target_feature = "avx2",
            target_feature = "fma"
        ))
    ))]
    {
        false
    }
}

#[inline(always)]
pub(crate) fn has_avx512_dq_vl() -> bool {
    #[cfg(all(
        target_feature = "avx512f",
        target_feature = "avx512dq",
        target_feature = "avx512vl",
        target_feature = "avx2",
        target_feature = "fma"
    ))]
    {
        true
    }

    #[cfg(all(
        feature = "std",
        not(all(
            target_feature = "avx512f",
            target_feature = "avx512dq",
            target_feature = "avx512vl",
            target_feature = "avx2",
            target_feature = "fma"
        ))
    ))]
    {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512dq")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
    }

    #[cfg(all(
        not(feature = "std"),
        not(all(
            target_feature = "avx512f",
            target_feature = "avx512dq",
            target_feature = "avx512vl",
            target_feature = "avx2",
            target_feature = "fma"
        ))
    ))]
    {
        false
    }
}

/// Detect the L3 cache size via CPUID (AMD leaf `0x8000_001D` or Intel leaf `0x4`)
/// and return `L3 / 2` clamped to `[4 MiB, 256 MiB]` as the non-temporal store threshold.
#[cold]
#[inline(never)]
fn detect_stream_threshold_bytes() -> usize {
    fn probe_leaf(leaf: u32) -> Option<usize> {
        for subleaf in 0_u32..16 {
            let res = __cpuid_count(leaf, subleaf);
            let cache_type = res.eax & 0x1F;
            if cache_type == 0 {
                break;
            }
            let level = (res.eax >> 5) & 0x7;
            if level == 3 {
                let line_size = ((res.ebx & 0xFFF) as usize) + 1;
                let partitions = (((res.ebx >> 12) & 0x3FF) as usize) + 1;
                let ways = (((res.ebx >> 22) & 0x3FF) as usize) + 1;
                let sets = (res.ecx as usize) + 1;
                let bytes = ways
                    .saturating_mul(partitions)
                    .saturating_mul(line_size)
                    .saturating_mul(sets);
                if bytes > 0 {
                    return Some(bytes);
                }
            }
        }
        None
    }

    let mut l3_bytes = None;

    let max_ext = __cpuid(0x8000_0000).eax;
    if max_ext >= 0x8000_001D {
        let ext_feat = __cpuid(0x8000_0001).ecx;
        if (ext_feat & (1_u32 << 22)) != 0 {
            l3_bytes = probe_leaf(0x8000_001D);
        }
    }

    if l3_bytes.is_none() && __cpuid(0).eax >= 4 {
        l3_bytes = probe_leaf(4);
    }

    let threshold = l3_bytes
        .map(|b| (b / 2).clamp(MIN_STREAM_THRESHOLD_BYTES, MAX_STREAM_THRESHOLD_BYTES))
        .unwrap_or(DEFAULT_STREAM_THRESHOLD_BYTES);

    STREAM_THRESHOLD_BYTES.store(threshold, Ordering::Relaxed);
    threshold
}

/// Output byte threshold (`L3 / 2`, e.g. `48 MiB` on a `96 MiB` 3D V-Cache Zen 5)
/// above which non-temporal streaming stores (`VMOVNTPD`/`VMOVNTPS`) bypass RFO.
#[inline(always)]
pub(crate) fn stream_threshold_bytes() -> usize {
    let cached = STREAM_THRESHOLD_BYTES.load(Ordering::Relaxed);
    if cached != 0 {
        cached
    } else {
        detect_stream_threshold_bytes()
    }
}

#[inline(always)]
pub(crate) fn should_stream_bytes(dst_bytes: usize) -> bool {
    dst_bytes >= stream_threshold_bytes()
}

// ---------------------------------------------------------------------------
// 2×-unrolled elementwise transforms
// ---------------------------------------------------------------------------

#[target_feature(enable = "avx512f,avx2,fma")]
#[inline]
pub(crate) unsafe fn scale_assign_f32(dst: &mut [f32], scale: f64) {
    let factor = _mm512_set1_pd(scale);
    let (chunks16, rem16) = dst.as_chunks_mut::<16>();

    for chunk in chunks16 {
        // SAFETY: Each chunk holds 16 `f32` elements widened as two `f64x8` ZMM vectors.
        unsafe {
            let p = chunk.as_mut_ptr();
            let v0 = _mm512_mul_pd(_mm512_cvtps_pd(_mm256_loadu_ps(p)), factor);
            let v1 = _mm512_mul_pd(_mm512_cvtps_pd(_mm256_loadu_ps(p.add(8))), factor);
            _mm256_storeu_ps(p, _mm512_cvtpd_ps(v0));
            _mm256_storeu_ps(p.add(8), _mm512_cvtpd_ps(v1));
        }
    }

    let (chunks8, rem) = rem16.as_chunks_mut::<8>();

    for chunk in chunks8 {
        // SAFETY: Each chunk holds 8 `f32` elements.
        unsafe {
            let p = chunk.as_mut_ptr();
            let v = _mm512_mul_pd(_mm512_cvtps_pd(_mm256_loadu_ps(p)), factor);
            _mm256_storeu_ps(p, _mm512_cvtpd_ps(v));
        }
    }

    // SAFETY: AVX-512F implies AVX2+FMA.
    unsafe { avx2::scale_assign_f32(rem, scale) };
}

#[target_feature(enable = "avx512f,avx2,fma")]
#[inline]
unsafe fn transform_f64<'a>(
    src: &'a [f64],
    dst: &'a mut [f64],
    op: impl Fn(__m512d) -> __m512d,
) -> (&'a [f64], &'a mut [f64]) {
    let (src16, src_tail) = src.as_chunks::<16>();
    let (dst16, dst_tail) = dst.as_chunks_mut::<16>();

    for (input, output) in src16.iter().zip(dst16) {
        // SAFETY: Each chunk holds 16 `f64` elements for two independent 512-bit accesses.
        unsafe {
            let v0 = _mm512_loadu_pd(input.as_ptr());
            let v1 = _mm512_loadu_pd(input.as_ptr().add(8));

            _mm512_storeu_pd(output.as_mut_ptr(), op(v0));
            _mm512_storeu_pd(output.as_mut_ptr().add(8), op(v1));
        }
    }

    let (src8, src_rem) = src_tail.as_chunks::<8>();
    let (dst8, dst_rem) = dst_tail.as_chunks_mut::<8>();

    for (input, output) in src8.iter().zip(dst8) {
        // SAFETY: Each chunk holds 8 `f64` elements for one 512-bit access.
        unsafe {
            let v = _mm512_loadu_pd(input.as_ptr());
            _mm512_storeu_pd(output.as_mut_ptr(), op(v));
        }
    }

    (src_rem, dst_rem)
}

#[target_feature(enable = "avx512f,avx2,fma")]
#[inline]
unsafe fn transform_f32_wide<'a>(
    src: &'a [f32],
    dst: &'a mut [f32],
    op: impl Fn(__m512d) -> __m512d,
) -> (&'a [f32], &'a mut [f32]) {
    let (src16, src_tail) = src.as_chunks::<16>();
    let (dst16, dst_tail) = dst.as_chunks_mut::<16>();

    for (input, output) in src16.iter().zip(dst16) {
        // SAFETY: Each chunk holds 16 `f32` elements widened as two independent `f64x8` streams.
        unsafe {
            let v0 = _mm512_cvtps_pd(_mm256_loadu_ps(input.as_ptr()));
            let v1 = _mm512_cvtps_pd(_mm256_loadu_ps(input.as_ptr().add(8)));

            _mm256_storeu_ps(output.as_mut_ptr(), _mm512_cvtpd_ps(op(v0)));
            _mm256_storeu_ps(output.as_mut_ptr().add(8), _mm512_cvtpd_ps(op(v1)));
        }
    }

    let (src8, src_rem) = src_tail.as_chunks::<8>();
    let (dst8, dst_rem) = dst_tail.as_chunks_mut::<8>();

    for (input, output) in src8.iter().zip(dst8) {
        // SAFETY: Each chunk holds 8 `f32` elements widened to `f64x8` and narrowed back.
        unsafe {
            let v = _mm512_cvtps_pd(_mm256_loadu_ps(input.as_ptr()));
            _mm256_storeu_ps(output.as_mut_ptr(), _mm512_cvtpd_ps(op(v)));
        }
    }

    (src_rem, dst_rem)
}

/// 2× unrolled 8-wide AVX-512F `f64` scale / divide.
///
/// # Safety
///
/// Caller must guarantee `avx512f`, `avx2`, and `fma` support on the executing CPU.
#[target_feature(enable = "avx512f,avx2,fma")]
pub(crate) unsafe fn linear_scale_f64(src: &[f64], dst: &mut [f64], scale: f64, divide: bool) {
    assert_eq!(src.len(), dst.len());

    let factor = _mm512_set1_pd(scale);

    // SAFETY: Caller guaranteed AVX-512F + AVX2 + FMA support.
    unsafe {
        let (src_rem, dst_rem) = if divide {
            transform_f64(src, dst, |x| _mm512_div_pd(x, factor))
        } else {
            transform_f64(src, dst, |x| _mm512_mul_pd(x, factor))
        };

        if !src_rem.is_empty() {
            avx2::linear_scale_f64(src_rem, dst_rem, scale, divide);
        }
    }
}

/// 2× unrolled 8-wide AVX-512F `f32` scale / divide widened through `f64`.
///
/// # Safety
///
/// Caller must guarantee `avx512f`, `avx2`, and `fma` support on the executing CPU.
#[target_feature(enable = "avx512f,avx2,fma")]
pub(crate) unsafe fn linear_scale_f32(src: &[f32], dst: &mut [f32], scale: f64, divide: bool) {
    assert_eq!(src.len(), dst.len());

    let factor = _mm512_set1_pd(scale);

    // SAFETY: Caller guaranteed AVX-512F + AVX2 + FMA support.
    unsafe {
        let (src_rem, dst_rem) = if divide {
            transform_f32_wide(src, dst, |x| _mm512_div_pd(x, factor))
        } else {
            transform_f32_wide(src, dst, |x| _mm512_mul_pd(x, factor))
        };

        if !src_rem.is_empty() {
            avx2::linear_scale_f32(src_rem, dst_rem, scale, divide);
        }
    }
}

/// 2× unrolled 8-wide AVX-512F `f64` affine / inverse-affine transform.
///
/// # Safety
///
/// Caller must guarantee `avx512f`, `avx2`, and `fma` support on the executing CPU.
#[target_feature(enable = "avx512f,avx2,fma")]
pub(crate) unsafe fn affine_f64(
    src: &[f64],
    dst: &mut [f64],
    scale: f64,
    offset: f64,
    inverse: bool,
) {
    assert_eq!(src.len(), dst.len());

    let factor = _mm512_set1_pd(scale);
    let shift = _mm512_set1_pd(offset);

    // SAFETY: Caller guaranteed AVX-512F + AVX2 + FMA; separate mul + add preserves portable rounding.
    unsafe {
        let (src_rem, dst_rem) = if inverse {
            if scale == 1.0 {
                transform_f64(src, dst, |x| _mm512_sub_pd(x, shift))
            } else {
                transform_f64(src, dst, |x| _mm512_div_pd(_mm512_sub_pd(x, shift), factor))
            }
        } else if scale == 1.0 {
            transform_f64(src, dst, |x| _mm512_add_pd(x, shift))
        } else {
            transform_f64(src, dst, |x| _mm512_add_pd(_mm512_mul_pd(x, factor), shift))
        };

        if !src_rem.is_empty() {
            avx2::affine_f64(src_rem, dst_rem, scale, offset, inverse);
        }
    }
}

/// 2× unrolled 8-wide AVX-512F `f32` affine / inverse-affine transform widened through `f64`.
///
/// # Safety
///
/// Caller must guarantee `avx512f`, `avx2`, and `fma` support on the executing CPU.
#[target_feature(enable = "avx512f,avx2,fma")]
pub(crate) unsafe fn affine_f32(
    src: &[f32],
    dst: &mut [f32],
    scale: f64,
    offset: f64,
    inverse: bool,
) {
    assert_eq!(src.len(), dst.len());

    let factor = _mm512_set1_pd(scale);
    let shift = _mm512_set1_pd(offset);

    // SAFETY: Caller guaranteed AVX-512F + AVX2 + FMA support.
    unsafe {
        let (src_rem, dst_rem) = if inverse {
            if scale == 1.0 {
                transform_f32_wide(src, dst, |x| _mm512_sub_pd(x, shift))
            } else {
                transform_f32_wide(src, dst, |x| _mm512_div_pd(_mm512_sub_pd(x, shift), factor))
            }
        } else if scale == 1.0 {
            transform_f32_wide(src, dst, |x| _mm512_add_pd(x, shift))
        } else {
            transform_f32_wide(src, dst, |x| _mm512_add_pd(_mm512_mul_pd(x, factor), shift))
        };

        if !src_rem.is_empty() {
            avx2::affine_f32(src_rem, dst_rem, scale, offset, inverse);
        }
    }
}

/// 2× unrolled 8-wide AVX-512F `f64` AXPY (`y[i] += a * x[i]`).
///
/// # Safety
///
/// Caller must guarantee `avx512f`, `avx2`, and `fma` support on the executing CPU.
#[target_feature(enable = "avx512f,avx2,fma")]
pub(crate) unsafe fn axpy_f64(a: f64, x: &[f64], y: &mut [f64]) {
    assert_eq!(x.len(), y.len());

    let (x16, x_tail) = x.as_chunks::<16>();
    let (y16, y_tail) = y.as_chunks_mut::<16>();
    let va = _mm512_set1_pd(a);

    for (xc, yc) in x16.iter().zip(y16) {
        // SAFETY: Each chunk holds 16 `f64` elements for two independent 512-bit streams.
        unsafe {
            let x0 = _mm512_loadu_pd(xc.as_ptr());
            let x1 = _mm512_loadu_pd(xc.as_ptr().add(8));
            let y0 = _mm512_loadu_pd(yc.as_ptr());
            let y1 = _mm512_loadu_pd(yc.as_ptr().add(8));

            _mm512_storeu_pd(yc.as_mut_ptr(), _mm512_add_pd(y0, _mm512_mul_pd(va, x0)));
            _mm512_storeu_pd(
                yc.as_mut_ptr().add(8),
                _mm512_add_pd(y1, _mm512_mul_pd(va, x1)),
            );
        }
    }

    let (x8, x_rem) = x_tail.as_chunks::<8>();
    let (y8, y_rem) = y_tail.as_chunks_mut::<8>();

    for (xc, yc) in x8.iter().zip(y8) {
        // SAFETY: Each chunk holds 8 `f64` elements.
        unsafe {
            let vx = _mm512_loadu_pd(xc.as_ptr());
            let vy = _mm512_loadu_pd(yc.as_ptr());

            _mm512_storeu_pd(yc.as_mut_ptr(), _mm512_add_pd(vy, _mm512_mul_pd(va, vx)));
        }
    }

    if !x_rem.is_empty() {
        // SAFETY: Caller guaranteed AVX2 + FMA support.
        unsafe { avx2::axpy_f64(a, x_rem, y_rem) };
    }
}

/// 2× unrolled 16-wide AVX-512F `f32` AXPY (`y[i] += a * x[i]`).
///
/// # Safety
///
/// Caller must guarantee `avx512f`, `avx2`, and `fma` support on the executing CPU.
#[target_feature(enable = "avx512f,avx2,fma")]
pub(crate) unsafe fn axpy_f32(a: f32, x: &[f32], y: &mut [f32]) {
    assert_eq!(x.len(), y.len());

    let (x32, x_tail) = x.as_chunks::<32>();
    let (y32, y_tail) = y.as_chunks_mut::<32>();
    let va = _mm512_set1_ps(a);

    for (xc, yc) in x32.iter().zip(y32) {
        // SAFETY: Each chunk holds 32 `f32` elements for two independent 512-bit streams.
        unsafe {
            let x0 = _mm512_loadu_ps(xc.as_ptr());
            let x1 = _mm512_loadu_ps(xc.as_ptr().add(16));
            let y0 = _mm512_loadu_ps(yc.as_ptr());
            let y1 = _mm512_loadu_ps(yc.as_ptr().add(16));

            _mm512_storeu_ps(yc.as_mut_ptr(), _mm512_add_ps(y0, _mm512_mul_ps(va, x0)));
            _mm512_storeu_ps(
                yc.as_mut_ptr().add(16),
                _mm512_add_ps(y1, _mm512_mul_ps(va, x1)),
            );
        }
    }

    let (x16, x_rem) = x_tail.as_chunks::<16>();
    let (y16, y_rem) = y_tail.as_chunks_mut::<16>();

    for (xc, yc) in x16.iter().zip(y16) {
        // SAFETY: Each chunk holds 16 `f32` elements.
        unsafe {
            let vx = _mm512_loadu_ps(xc.as_ptr());
            let vy = _mm512_loadu_ps(yc.as_ptr());

            _mm512_storeu_ps(yc.as_mut_ptr(), _mm512_add_ps(vy, _mm512_mul_ps(va, vx)));
        }
    }

    if !x_rem.is_empty() {
        // SAFETY: Caller guaranteed AVX2 + FMA support.
        unsafe { avx2::axpy_f32(a, x_rem, y_rem) };
    }
}

/// 2× unrolled 8-wide AVX-512F `f64` AXPBY (`dst[i] = a * x[i] + b * y[i]`).
///
/// # Safety
///
/// Caller must guarantee `avx512f`, `avx2`, and `fma` support on the executing CPU.
#[target_feature(enable = "avx512f,avx2,fma")]
pub(crate) unsafe fn axpby_f64(a: f64, x: &[f64], b: f64, y: &[f64], dst: &mut [f64]) {
    assert_eq!(x.len(), y.len());
    assert_eq!(x.len(), dst.len());

    let (x16, x_tail) = x.as_chunks::<16>();
    let (y16, y_tail) = y.as_chunks::<16>();
    let (d16, d_tail) = dst.as_chunks_mut::<16>();
    let va = _mm512_set1_pd(a);
    let vb = _mm512_set1_pd(b);

    for ((xc, yc), dc) in x16.iter().zip(y16).zip(d16) {
        // SAFETY: Each chunk holds 16 `f64` elements for two independent 512-bit streams.
        unsafe {
            let x0 = _mm512_loadu_pd(xc.as_ptr());
            let x1 = _mm512_loadu_pd(xc.as_ptr().add(8));
            let y0 = _mm512_loadu_pd(yc.as_ptr());
            let y1 = _mm512_loadu_pd(yc.as_ptr().add(8));

            _mm512_storeu_pd(
                dc.as_mut_ptr(),
                _mm512_add_pd(_mm512_mul_pd(va, x0), _mm512_mul_pd(vb, y0)),
            );
            _mm512_storeu_pd(
                dc.as_mut_ptr().add(8),
                _mm512_add_pd(_mm512_mul_pd(va, x1), _mm512_mul_pd(vb, y1)),
            );
        }
    }

    let (x8, x_rem) = x_tail.as_chunks::<8>();
    let (y8, y_rem) = y_tail.as_chunks::<8>();
    let (d8, d_rem) = d_tail.as_chunks_mut::<8>();

    for ((xc, yc), dc) in x8.iter().zip(y8).zip(d8) {
        // SAFETY: Each chunk holds 8 `f64` elements.
        unsafe {
            let vx = _mm512_loadu_pd(xc.as_ptr());
            let vy = _mm512_loadu_pd(yc.as_ptr());

            _mm512_storeu_pd(
                dc.as_mut_ptr(),
                _mm512_add_pd(_mm512_mul_pd(va, vx), _mm512_mul_pd(vb, vy)),
            );
        }
    }

    if !x_rem.is_empty() {
        // SAFETY: Caller guaranteed AVX2 + FMA support.
        unsafe { avx2::axpby_f64(a, x_rem, b, y_rem, d_rem) };
    }
}

/// 2× unrolled 16-wide AVX-512F `f32` AXPBY (`dst[i] = a * x[i] + b * y[i]`).
///
/// # Safety
///
/// Caller must guarantee `avx512f`, `avx2`, and `fma` support on the executing CPU.
#[target_feature(enable = "avx512f,avx2,fma")]
pub(crate) unsafe fn axpby_f32(a: f32, x: &[f32], b: f32, y: &[f32], dst: &mut [f32]) {
    assert_eq!(x.len(), y.len());
    assert_eq!(x.len(), dst.len());

    let (x32, x_tail) = x.as_chunks::<32>();
    let (y32, y_tail) = y.as_chunks::<32>();
    let (d32, d_tail) = dst.as_chunks_mut::<32>();
    let va = _mm512_set1_ps(a);
    let vb = _mm512_set1_ps(b);

    for ((xc, yc), dc) in x32.iter().zip(y32).zip(d32) {
        // SAFETY: Each chunk holds 32 `f32` elements for two independent 512-bit streams.
        unsafe {
            let x0 = _mm512_loadu_ps(xc.as_ptr());
            let x1 = _mm512_loadu_ps(xc.as_ptr().add(16));
            let y0 = _mm512_loadu_ps(yc.as_ptr());
            let y1 = _mm512_loadu_ps(yc.as_ptr().add(16));

            _mm512_storeu_ps(
                dc.as_mut_ptr(),
                _mm512_add_ps(_mm512_mul_ps(va, x0), _mm512_mul_ps(vb, y0)),
            );
            _mm512_storeu_ps(
                dc.as_mut_ptr().add(16),
                _mm512_add_ps(_mm512_mul_ps(va, x1), _mm512_mul_ps(vb, y1)),
            );
        }
    }

    let (x16, x_rem) = x_tail.as_chunks::<16>();
    let (y16, y_rem) = y_tail.as_chunks::<16>();
    let (d16, d_rem) = d_tail.as_chunks_mut::<16>();

    for ((xc, yc), dc) in x16.iter().zip(y16).zip(d16) {
        // SAFETY: Each chunk holds 16 `f32` elements.
        unsafe {
            let vx = _mm512_loadu_ps(xc.as_ptr());
            let vy = _mm512_loadu_ps(yc.as_ptr());

            _mm512_storeu_ps(
                dc.as_mut_ptr(),
                _mm512_add_ps(_mm512_mul_ps(va, vx), _mm512_mul_ps(vb, vy)),
            );
        }
    }

    if !x_rem.is_empty() {
        // SAFETY: Caller guaranteed AVX2 + FMA support.
        unsafe { avx2::axpby_f32(a, x_rem, b, y_rem, d_rem) };
    }
}

/// 2× unrolled 8-wide AVX-512F `f64` single-rounding FMA (`dst[i] = a[i].mul_add(b[i], c[i])`).
///
/// # Safety
///
/// Caller must guarantee `avx512f`, `avx2`, and `fma` support on the executing CPU.
#[target_feature(enable = "avx512f,avx2,fma")]
pub(crate) unsafe fn fma_f64(a: &[f64], b: &[f64], c: &[f64], dst: &mut [f64]) {
    assert_eq!(a.len(), b.len());
    assert_eq!(a.len(), c.len());
    assert_eq!(a.len(), dst.len());

    let (a16, a_tail) = a.as_chunks::<16>();
    let (b16, b_tail) = b.as_chunks::<16>();
    let (c16, c_tail) = c.as_chunks::<16>();
    let (d16, d_tail) = dst.as_chunks_mut::<16>();

    for (((ac, bc), cc), dc) in a16.iter().zip(b16).zip(c16).zip(d16) {
        // SAFETY: Each chunk holds 16 `f64` elements for two independent 512-bit FMA streams.
        unsafe {
            let a0 = _mm512_loadu_pd(ac.as_ptr());
            let a1 = _mm512_loadu_pd(ac.as_ptr().add(8));
            let b0 = _mm512_loadu_pd(bc.as_ptr());
            let b1 = _mm512_loadu_pd(bc.as_ptr().add(8));
            let c0 = _mm512_loadu_pd(cc.as_ptr());
            let c1 = _mm512_loadu_pd(cc.as_ptr().add(8));

            _mm512_storeu_pd(dc.as_mut_ptr(), _mm512_fmadd_pd(a0, b0, c0));
            _mm512_storeu_pd(dc.as_mut_ptr().add(8), _mm512_fmadd_pd(a1, b1, c1));
        }
    }

    let (a8, a_rem) = a_tail.as_chunks::<8>();
    let (b8, b_rem) = b_tail.as_chunks::<8>();
    let (c8, c_rem) = c_tail.as_chunks::<8>();
    let (d8, d_rem) = d_tail.as_chunks_mut::<8>();

    for (((ac, bc), cc), dc) in a8.iter().zip(b8).zip(c8).zip(d8) {
        // SAFETY: Each chunk holds 8 `f64` elements.
        unsafe {
            let va = _mm512_loadu_pd(ac.as_ptr());
            let vb = _mm512_loadu_pd(bc.as_ptr());
            let vc = _mm512_loadu_pd(cc.as_ptr());

            _mm512_storeu_pd(dc.as_mut_ptr(), _mm512_fmadd_pd(va, vb, vc));
        }
    }

    if !a_rem.is_empty() {
        // SAFETY: Caller guaranteed AVX2 + FMA support.
        unsafe { avx2::fma_f64(a_rem, b_rem, c_rem, d_rem) };
    }
}

/// 2× unrolled 16-wide AVX-512F `f32` single-rounding FMA (`dst[i] = a[i].mul_add(b[i], c[i])`).
///
/// # Safety
///
/// Caller must guarantee `avx512f`, `avx2`, and `fma` support on the executing CPU.
#[target_feature(enable = "avx512f,avx2,fma")]
pub(crate) unsafe fn fma_f32(a: &[f32], b: &[f32], c: &[f32], dst: &mut [f32]) {
    assert_eq!(a.len(), b.len());
    assert_eq!(a.len(), c.len());
    assert_eq!(a.len(), dst.len());

    let (a32, a_tail) = a.as_chunks::<32>();
    let (b32, b_tail) = b.as_chunks::<32>();
    let (c32, c_tail) = c.as_chunks::<32>();
    let (d32, d_tail) = dst.as_chunks_mut::<32>();

    for (((ac, bc), cc), dc) in a32.iter().zip(b32).zip(c32).zip(d32) {
        // SAFETY: Each chunk holds 32 `f32` elements for two independent 512-bit FMA streams.
        unsafe {
            let a0 = _mm512_loadu_ps(ac.as_ptr());
            let a1 = _mm512_loadu_ps(ac.as_ptr().add(16));
            let b0 = _mm512_loadu_ps(bc.as_ptr());
            let b1 = _mm512_loadu_ps(bc.as_ptr().add(16));
            let c0 = _mm512_loadu_ps(cc.as_ptr());
            let c1 = _mm512_loadu_ps(cc.as_ptr().add(16));

            _mm512_storeu_ps(dc.as_mut_ptr(), _mm512_fmadd_ps(a0, b0, c0));
            _mm512_storeu_ps(dc.as_mut_ptr().add(16), _mm512_fmadd_ps(a1, b1, c1));
        }
    }

    let (a16, a_rem) = a_tail.as_chunks::<16>();
    let (b16, b_rem) = b_tail.as_chunks::<16>();
    let (c16, c_rem) = c_tail.as_chunks::<16>();
    let (d16, d_rem) = d_tail.as_chunks_mut::<16>();

    for (((ac, bc), cc), dc) in a16.iter().zip(b16).zip(c16).zip(d16) {
        // SAFETY: Each chunk holds 16 `f32` elements.
        unsafe {
            let va = _mm512_loadu_ps(ac.as_ptr());
            let vb = _mm512_loadu_ps(bc.as_ptr());
            let vc = _mm512_loadu_ps(cc.as_ptr());

            _mm512_storeu_ps(dc.as_mut_ptr(), _mm512_fmadd_ps(va, vb, vc));
        }
    }

    if !a_rem.is_empty() {
        // SAFETY: Caller guaranteed AVX2 + FMA support.
        unsafe { avx2::fma_f32(a_rem, b_rem, c_rem, d_rem) };
    }
}

/// 2× unrolled 8-wide AVX-512F `f64` bitwise sign-bit clear (`|src[i]|`).
///
/// # Safety
///
/// Caller must guarantee `avx512f`, `avx2`, and `fma` support on the executing CPU.
#[target_feature(enable = "avx512f,avx2,fma")]
pub(crate) unsafe fn abs_f64(src: &[f64], dst: &mut [f64]) {
    assert_eq!(src.len(), dst.len());

    let mask = _mm512_set1_epi64(F64_ABS_MASK);

    // SAFETY: Caller guaranteed AVX-512F + AVX2 + FMA; bitwise clear of bit 63 matches portable identically.
    unsafe {
        let (src_rem, dst_rem) = transform_f64(src, dst, |x| {
            _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(x), mask))
        });

        if !src_rem.is_empty() {
            avx2::abs_f64(src_rem, dst_rem);
        }
    }
}

/// 2× unrolled 16-wide AVX-512F `f32` bitwise sign-bit clear (`|src[i]|`).
///
/// # Safety
///
/// Caller must guarantee `avx512f`, `avx2`, and `fma` support on the executing CPU.
#[target_feature(enable = "avx512f,avx2,fma")]
pub(crate) unsafe fn abs_f32(src: &[f32], dst: &mut [f32]) {
    assert_eq!(src.len(), dst.len());

    let (src32, src_tail) = src.as_chunks::<32>();
    let (dst32, dst_tail) = dst.as_chunks_mut::<32>();
    let mask = _mm512_set1_epi32(F32_ABS_MASK);

    for (input, output) in src32.iter().zip(dst32) {
        // SAFETY: Each chunk holds 32 `f32` elements.
        unsafe {
            let v0 = _mm512_loadu_ps(input.as_ptr());
            let v1 = _mm512_loadu_ps(input.as_ptr().add(16));
            let r0 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v0), mask));
            let r1 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v1), mask));

            _mm512_storeu_ps(output.as_mut_ptr(), r0);
            _mm512_storeu_ps(output.as_mut_ptr().add(16), r1);
        }
    }

    let (src16, src_rem) = src_tail.as_chunks::<16>();
    let (dst16, dst_rem) = dst_tail.as_chunks_mut::<16>();

    for (input, output) in src16.iter().zip(dst16) {
        // SAFETY: Each chunk holds 16 `f32` elements.
        unsafe {
            let v = _mm512_loadu_ps(input.as_ptr());
            let r = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v), mask));

            _mm512_storeu_ps(output.as_mut_ptr(), r);
        }
    }

    if !src_rem.is_empty() {
        // SAFETY: Caller guaranteed AVX2 + FMA support.
        unsafe { avx2::abs_f32(src_rem, dst_rem) };
    }
}

/// 2× unrolled 8-wide AVX-512F `f64` NaN-preserving clamp.
///
/// # Safety
///
/// Caller must guarantee `avx512f`, `avx2`, and `fma` support on the executing CPU.
#[target_feature(enable = "avx512f,avx2,fma")]
pub(crate) unsafe fn clamp_f64(src: &[f64], dst: &mut [f64], lo: f64, hi: f64) {
    assert_eq!(src.len(), dst.len());

    let vlo = _mm512_set1_pd(lo);
    let vhi = _mm512_set1_pd(hi);

    // SAFETY: Ordered quiet comparisons `_CMP_LT_OQ` / `_CMP_GT_OQ` leave NaNs and `-0.0` unchanged.
    unsafe {
        let (src_rem, dst_rem) = transform_f64(src, dst, |x| {
            let lt = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(x, vlo);
            let gt = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(x, vhi);
            _mm512_mask_mov_pd(_mm512_mask_mov_pd(x, lt, vlo), gt, vhi)
        });

        if !src_rem.is_empty() {
            avx2::clamp_f64(src_rem, dst_rem, lo, hi);
        }
    }
}

/// 2× unrolled 16-wide AVX-512F `f32` NaN-preserving clamp.
///
/// # Safety
///
/// Caller must guarantee `avx512f`, `avx2`, and `fma` support on the executing CPU.
#[target_feature(enable = "avx512f,avx2,fma")]
pub(crate) unsafe fn clamp_f32(src: &[f32], dst: &mut [f32], lo: f32, hi: f32) {
    assert_eq!(src.len(), dst.len());

    let (src32, src_tail) = src.as_chunks::<32>();
    let (dst32, dst_tail) = dst.as_chunks_mut::<32>();
    let vlo = _mm512_set1_ps(lo);
    let vhi = _mm512_set1_ps(hi);

    for (input, output) in src32.iter().zip(dst32) {
        // SAFETY: Each chunk holds 32 `f32` elements; ordered comparisons match portable.
        unsafe {
            let x0 = _mm512_loadu_ps(input.as_ptr());
            let x1 = _mm512_loadu_ps(input.as_ptr().add(16));

            let lt0 = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(x0, vlo);
            let gt0 = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(x0, vhi);
            let lt1 = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(x1, vlo);
            let gt1 = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(x1, vhi);

            _mm512_storeu_ps(
                output.as_mut_ptr(),
                _mm512_mask_mov_ps(_mm512_mask_mov_ps(x0, lt0, vlo), gt0, vhi),
            );
            _mm512_storeu_ps(
                output.as_mut_ptr().add(16),
                _mm512_mask_mov_ps(_mm512_mask_mov_ps(x1, lt1, vlo), gt1, vhi),
            );
        }
    }

    let (src16, src_rem) = src_tail.as_chunks::<16>();
    let (dst16, dst_rem) = dst_tail.as_chunks_mut::<16>();

    for (input, output) in src16.iter().zip(dst16) {
        // SAFETY: Each chunk holds 16 `f32` elements; ordered comparisons match portable.
        unsafe {
            let x = _mm512_loadu_ps(input.as_ptr());
            let lt = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(x, vlo);
            let gt = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(x, vhi);

            _mm512_storeu_ps(
                output.as_mut_ptr(),
                _mm512_mask_mov_ps(_mm512_mask_mov_ps(x, lt, vlo), gt, vhi),
            );
        }
    }

    if !src_rem.is_empty() {
        // SAFETY: Caller guaranteed AVX2 + FMA support.
        unsafe { avx2::clamp_f32(src_rem, dst_rem, lo, hi) };
    }
}

// ---------------------------------------------------------------------------
// Scans: all_finite, min_max, max_abs
// ---------------------------------------------------------------------------

/// 2× unrolled 8-wide AVX-512F bitwise exponent-mask finiteness scan over `f64` slices.
///
/// # Safety
///
/// Caller must guarantee `avx512f`, `avx2`, and `fma` support on the executing CPU.
#[target_feature(enable = "avx512f,avx2,fma")]
pub(crate) unsafe fn all_finite_f64(values: &[f64]) -> bool {
    let (chunks16, tail) = values.as_chunks::<16>();
    let mask = _mm512_set1_epi64(F64_EXP_MASK as i64);

    for chunk in chunks16 {
        // SAFETY: Each chunk holds 16 `f64` elements read as integer bits without FP arithmetic.
        unsafe {
            let b0 = _mm512_loadu_si512(chunk.as_ptr().cast::<__m512i>());
            let b1 = _mm512_loadu_si512(chunk.as_ptr().add(8).cast::<__m512i>());
            let bad0 = _mm512_cmpeq_epi64_mask(_mm512_and_si512(b0, mask), mask);
            let bad1 = _mm512_cmpeq_epi64_mask(_mm512_and_si512(b1, mask), mask);

            if (bad0 | bad1) != 0 {
                return false;
            }
        }
    }

    let (chunks8, rem) = tail.as_chunks::<8>();

    for chunk in chunks8 {
        // SAFETY: Each chunk holds 8 `f64` elements read as integer bits.
        unsafe {
            let bits = _mm512_loadu_si512(chunk.as_ptr().cast::<__m512i>());
            let bad = _mm512_cmpeq_epi64_mask(_mm512_and_si512(bits, mask), mask);

            if bad != 0 {
                return false;
            }
        }
    }

    if rem.is_empty() {
        true
    } else {
        // SAFETY: Caller guaranteed AVX2 + FMA support.
        unsafe { avx2::all_finite_f64(rem) }
    }
}

/// 2× unrolled 16-wide AVX-512F bitwise exponent-mask finiteness scan over `f32` slices.
///
/// # Safety
///
/// Caller must guarantee `avx512f`, `avx2`, and `fma` support on the executing CPU.
#[target_feature(enable = "avx512f,avx2,fma")]
pub(crate) unsafe fn all_finite_f32(values: &[f32]) -> bool {
    let (chunks32, tail) = values.as_chunks::<32>();
    let mask = _mm512_set1_epi32(F32_EXP_MASK as i32);

    for chunk in chunks32 {
        // SAFETY: Each chunk holds 32 `f32` elements read as integer bits without FP arithmetic.
        unsafe {
            let b0 = _mm512_loadu_si512(chunk.as_ptr().cast::<__m512i>());
            let b1 = _mm512_loadu_si512(chunk.as_ptr().add(16).cast::<__m512i>());
            let bad0 = _mm512_cmpeq_epi32_mask(_mm512_and_si512(b0, mask), mask);
            let bad1 = _mm512_cmpeq_epi32_mask(_mm512_and_si512(b1, mask), mask);

            if (bad0 | bad1) != 0 {
                return false;
            }
        }
    }

    let (chunks16, rem) = tail.as_chunks::<16>();

    for chunk in chunks16 {
        // SAFETY: Each chunk holds 16 `f32` elements read as integer bits.
        unsafe {
            let bits = _mm512_loadu_si512(chunk.as_ptr().cast::<__m512i>());
            let bad = _mm512_cmpeq_epi32_mask(_mm512_and_si512(bits, mask), mask);

            if bad != 0 {
                return false;
            }
        }
    }

    if rem.is_empty() {
        true
    } else {
        // SAFETY: Caller guaranteed AVX2 + FMA support.
        unsafe { avx2::all_finite_f32(rem) }
    }
}

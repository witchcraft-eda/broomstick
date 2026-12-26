//! `x86_64` AVX-512F 8-wide `f64` / 16-wide `f32` kernels matching [`super::portable`] bit-for-bit.
//!
//! Under `std` without compile-time `+avx512f`, dispatched dynamically when
//! `is_x86_feature_detected!("avx512f")` is true. Under `#![no_std]`, enabled
//! when compiled with `-C target-feature=+avx512f`. Trailing elements beyond
//! 8/16-lane chunks delegate cleanly to [`super::x86_64::avx2`] or [`super::portable`].
#![deny(unsafe_op_in_unsafe_fn)]

use core::arch::x86_64::*;

use super::{F32_EXP_MASK, F64_EXP_MASK, portable};

#[inline(always)]
pub(crate) fn has_avx512f() -> bool {
    #[cfg(target_feature = "avx512f")]
    {
        true
    }

    #[cfg(all(feature = "std", not(target_feature = "avx512f")))]
    {
        std::arch::is_x86_feature_detected!("avx512f")
    }

    #[cfg(all(not(feature = "std"), not(target_feature = "avx512f")))]
    {
        false
    }
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn transform_f64(src: &[[f64; 8]], dst: &mut [[f64; 8]], op: impl Fn(__m512d) -> __m512d) {
    for (input, output) in src.iter().zip(dst) {
        // SAFETY: Each chunk holds 8 `f64` elements for one unaligned 512-bit load/store.
        unsafe {
            let v = _mm512_loadu_pd(input.as_ptr());
            _mm512_storeu_pd(output.as_mut_ptr(), op(v));
        }
    }
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn transform_f32_wide(
    src: &[[f32; 8]],
    dst: &mut [[f32; 8]],
    op: impl Fn(__m512d) -> __m512d,
) {
    for (input, output) in src.iter().zip(dst) {
        // SAFETY: Each chunk holds 8 `f32` elements; widen to `f64x8` (`__m512d`) and narrow back.
        unsafe {
            let v = _mm512_cvtps_pd(_mm256_loadu_ps(input.as_ptr()));
            _mm256_storeu_ps(output.as_mut_ptr(), _mm512_cvtpd_ps(op(v)));
        }
    }
}

/// 8-wide AVX-512F `f64` scale / divide.
///
/// # Safety
///
/// Caller must guarantee `avx512f` support on the executing CPU.
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn linear_scale_f64(src: &[f64], dst: &mut [f64], scale: f64, divide: bool) {
    assert_eq!(src.len(), dst.len());

    let (src_chunks, src_rem) = src.as_chunks::<8>();
    let (dst_chunks, dst_rem) = dst.as_chunks_mut::<8>();
    let factor = _mm512_set1_pd(scale);

    // SAFETY: Caller guaranteed AVX-512F support.
    unsafe {
        if divide {
            transform_f64(src_chunks, dst_chunks, |x| _mm512_div_pd(x, factor));
        } else {
            transform_f64(src_chunks, dst_chunks, |x| _mm512_mul_pd(x, factor));
        }
    }

    portable::linear_scale_f64(src_rem, dst_rem, scale, divide);
}

/// 8-wide AVX-512F `f32` scale / divide widened through `f64`.
///
/// # Safety
///
/// Caller must guarantee `avx512f` support on the executing CPU.
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn linear_scale_f32(src: &[f32], dst: &mut [f32], scale: f64, divide: bool) {
    assert_eq!(src.len(), dst.len());

    let (src_chunks, src_rem) = src.as_chunks::<8>();
    let (dst_chunks, dst_rem) = dst.as_chunks_mut::<8>();
    let factor = _mm512_set1_pd(scale);

    // SAFETY: Caller guaranteed AVX-512F support.
    unsafe {
        if divide {
            transform_f32_wide(src_chunks, dst_chunks, |x| _mm512_div_pd(x, factor));
        } else {
            transform_f32_wide(src_chunks, dst_chunks, |x| _mm512_mul_pd(x, factor));
        }
    }

    portable::linear_scale_f32(src_rem, dst_rem, scale, divide);
}

/// 8-wide AVX-512F `f64` affine / inverse-affine transform.
///
/// # Safety
///
/// Caller must guarantee `avx512f` support on the executing CPU.
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn affine_f64(
    src: &[f64],
    dst: &mut [f64],
    scale: f64,
    offset: f64,
    inverse: bool,
) {
    assert_eq!(src.len(), dst.len());

    let (src_chunks, src_rem) = src.as_chunks::<8>();
    let (dst_chunks, dst_rem) = dst.as_chunks_mut::<8>();
    let factor = _mm512_set1_pd(scale);
    let shift = _mm512_set1_pd(offset);

    // SAFETY: Caller guaranteed AVX-512F support; separate mul + add preserves portable rounding.
    unsafe {
        if inverse {
            if scale == 1.0 {
                transform_f64(src_chunks, dst_chunks, |x| _mm512_sub_pd(x, shift));
            } else {
                transform_f64(src_chunks, dst_chunks, |x| {
                    _mm512_div_pd(_mm512_sub_pd(x, shift), factor)
                });
            }
        } else if scale == 1.0 {
            transform_f64(src_chunks, dst_chunks, |x| _mm512_add_pd(x, shift));
        } else {
            transform_f64(src_chunks, dst_chunks, |x| {
                _mm512_add_pd(_mm512_mul_pd(x, factor), shift)
            });
        }
    }

    portable::affine_f64(src_rem, dst_rem, scale, offset, inverse);
}

/// 8-wide AVX-512F `f32` affine / inverse-affine transform widened through `f64`.
///
/// # Safety
///
/// Caller must guarantee `avx512f` support on the executing CPU.
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn affine_f32(
    src: &[f32],
    dst: &mut [f32],
    scale: f64,
    offset: f64,
    inverse: bool,
) {
    assert_eq!(src.len(), dst.len());

    let (src_chunks, src_rem) = src.as_chunks::<8>();
    let (dst_chunks, dst_rem) = dst.as_chunks_mut::<8>();
    let factor = _mm512_set1_pd(scale);
    let shift = _mm512_set1_pd(offset);

    // SAFETY: Caller guaranteed AVX-512F support.
    unsafe {
        if inverse {
            if scale == 1.0 {
                transform_f32_wide(src_chunks, dst_chunks, |x| _mm512_sub_pd(x, shift));
            } else {
                transform_f32_wide(src_chunks, dst_chunks, |x| {
                    _mm512_div_pd(_mm512_sub_pd(x, shift), factor)
                });
            }
        } else if scale == 1.0 {
            transform_f32_wide(src_chunks, dst_chunks, |x| _mm512_add_pd(x, shift));
        } else {
            transform_f32_wide(src_chunks, dst_chunks, |x| {
                _mm512_add_pd(_mm512_mul_pd(x, factor), shift)
            });
        }
    }

    portable::affine_f32(src_rem, dst_rem, scale, offset, inverse);
}

/// 8-wide AVX-512F `f64` AXPY (`y[i] += a * x[i]`).
///
/// # Safety
///
/// Caller must guarantee `avx512f` support on the executing CPU.
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn axpy_f64(a: f64, x: &[f64], y: &mut [f64]) {
    assert_eq!(x.len(), y.len());

    let (x_chunks, x_rem) = x.as_chunks::<8>();
    let (y_chunks, y_rem) = y.as_chunks_mut::<8>();
    let va = _mm512_set1_pd(a);

    for (xc, yc) in x_chunks.iter().zip(y_chunks) {
        // SAFETY: Each chunk holds 8 `f64` elements for one 512-bit unaligned load/store.
        unsafe {
            let vx = _mm512_loadu_pd(xc.as_ptr());
            let vy = _mm512_loadu_pd(yc.as_ptr());
            _mm512_storeu_pd(yc.as_mut_ptr(), _mm512_add_pd(vy, _mm512_mul_pd(va, vx)));
        }
    }

    portable::axpy_f64(a, x_rem, y_rem);
}

/// 16-wide AVX-512F `f32` AXPY (`y[i] += a * x[i]`).
///
/// # Safety
///
/// Caller must guarantee `avx512f` support on the executing CPU.
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn axpy_f32(a: f32, x: &[f32], y: &mut [f32]) {
    assert_eq!(x.len(), y.len());

    let (x_chunks, x_rem) = x.as_chunks::<16>();
    let (y_chunks, y_rem) = y.as_chunks_mut::<16>();
    let va = _mm512_set1_ps(a);

    for (xc, yc) in x_chunks.iter().zip(y_chunks) {
        // SAFETY: Each chunk holds 16 `f32` elements for one 512-bit unaligned load/store.
        unsafe {
            let vx = _mm512_loadu_ps(xc.as_ptr());
            let vy = _mm512_loadu_ps(yc.as_ptr());
            _mm512_storeu_ps(yc.as_mut_ptr(), _mm512_add_ps(vy, _mm512_mul_ps(va, vx)));
        }
    }

    portable::axpy_f32(a, x_rem, y_rem);
}

/// 8-wide AVX-512F `f64` AXPBY (`dst[i] = a * x[i] + b * y[i]`).
///
/// # Safety
///
/// Caller must guarantee `avx512f` support on the executing CPU.
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn axpby_f64(a: f64, x: &[f64], b: f64, y: &[f64], dst: &mut [f64]) {
    assert_eq!(x.len(), y.len());
    assert_eq!(x.len(), dst.len());

    let (x_chunks, x_rem) = x.as_chunks::<8>();
    let (y_chunks, y_rem) = y.as_chunks::<8>();
    let (d_chunks, d_rem) = dst.as_chunks_mut::<8>();
    let va = _mm512_set1_pd(a);
    let vb = _mm512_set1_pd(b);

    for ((xc, yc), dc) in x_chunks.iter().zip(y_chunks).zip(d_chunks) {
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

    portable::axpby_f64(a, x_rem, b, y_rem, d_rem);
}

/// 16-wide AVX-512F `f32` AXPBY (`dst[i] = a * x[i] + b * y[i]`).
///
/// # Safety
///
/// Caller must guarantee `avx512f` support on the executing CPU.
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn axpby_f32(a: f32, x: &[f32], b: f32, y: &[f32], dst: &mut [f32]) {
    assert_eq!(x.len(), y.len());
    assert_eq!(x.len(), dst.len());

    let (x_chunks, x_rem) = x.as_chunks::<16>();
    let (y_chunks, y_rem) = y.as_chunks::<16>();
    let (d_chunks, d_rem) = dst.as_chunks_mut::<16>();
    let va = _mm512_set1_ps(a);
    let vb = _mm512_set1_ps(b);

    for ((xc, yc), dc) in x_chunks.iter().zip(y_chunks).zip(d_chunks) {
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

    portable::axpby_f32(a, x_rem, b, y_rem, d_rem);
}

/// 8-wide AVX-512F `f64` single-rounding FMA (`dst[i] = a[i].mul_add(b[i], c[i])`).
///
/// # Safety
///
/// Caller must guarantee `avx512f` support on the executing CPU.
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn fma_f64(a: &[f64], b: &[f64], c: &[f64], dst: &mut [f64]) {
    assert_eq!(a.len(), b.len());
    assert_eq!(a.len(), c.len());
    assert_eq!(a.len(), dst.len());

    let (a_chunks, a_rem) = a.as_chunks::<8>();
    let (b_chunks, b_rem) = b.as_chunks::<8>();
    let (c_chunks, c_rem) = c.as_chunks::<8>();
    let (d_chunks, d_rem) = dst.as_chunks_mut::<8>();

    for (((ac, bc), cc), dc) in a_chunks.iter().zip(b_chunks).zip(c_chunks).zip(d_chunks) {
        // SAFETY: Each chunk holds 8 `f64` elements.
        unsafe {
            let va = _mm512_loadu_pd(ac.as_ptr());
            let vb = _mm512_loadu_pd(bc.as_ptr());
            let vc = _mm512_loadu_pd(cc.as_ptr());
            _mm512_storeu_pd(dc.as_mut_ptr(), _mm512_fmadd_pd(va, vb, vc));
        }
    }

    portable::fma_f64(a_rem, b_rem, c_rem, d_rem);
}

/// 16-wide AVX-512F `f32` single-rounding FMA (`dst[i] = a[i].mul_add(b[i], c[i])`).
///
/// # Safety
///
/// Caller must guarantee `avx512f` support on the executing CPU.
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn fma_f32(a: &[f32], b: &[f32], c: &[f32], dst: &mut [f32]) {
    assert_eq!(a.len(), b.len());
    assert_eq!(a.len(), c.len());
    assert_eq!(a.len(), dst.len());

    let (a_chunks, a_rem) = a.as_chunks::<16>();
    let (b_chunks, b_rem) = b.as_chunks::<16>();
    let (c_chunks, c_rem) = c.as_chunks::<16>();
    let (d_chunks, d_rem) = dst.as_chunks_mut::<16>();

    for (((ac, bc), cc), dc) in a_chunks.iter().zip(b_chunks).zip(c_chunks).zip(d_chunks) {
        // SAFETY: Each chunk holds 16 `f32` elements.
        unsafe {
            let va = _mm512_loadu_ps(ac.as_ptr());
            let vb = _mm512_loadu_ps(bc.as_ptr());
            let vc = _mm512_loadu_ps(cc.as_ptr());
            _mm512_storeu_ps(dc.as_mut_ptr(), _mm512_fmadd_ps(va, vb, vc));
        }
    }

    portable::fma_f32(a_rem, b_rem, c_rem, d_rem);
}

/// 8-wide AVX-512F `f64` bitwise sign-bit clear (`|src[i]|`).
///
/// # Safety
///
/// Caller must guarantee `avx512f` support on the executing CPU.
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn abs_f64(src: &[f64], dst: &mut [f64]) {
    assert_eq!(src.len(), dst.len());

    let (src_chunks, src_rem) = src.as_chunks::<8>();
    let (dst_chunks, dst_rem) = dst.as_chunks_mut::<8>();
    let mask = _mm512_set1_epi64((!(1_u64 << 63)) as i64);

    // SAFETY: Caller guaranteed AVX-512F; bitwise clear of bit 63 matches portable identically.
    unsafe {
        transform_f64(src_chunks, dst_chunks, |x| {
            _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(x), mask))
        });
    }

    portable::abs_f64(src_rem, dst_rem);
}

/// 16-wide AVX-512F `f32` bitwise sign-bit clear (`|src[i]|`).
///
/// # Safety
///
/// Caller must guarantee `avx512f` support on the executing CPU.
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn abs_f32(src: &[f32], dst: &mut [f32]) {
    assert_eq!(src.len(), dst.len());

    let (src_chunks, src_rem) = src.as_chunks::<16>();
    let (dst_chunks, dst_rem) = dst.as_chunks_mut::<16>();
    let mask = _mm512_set1_epi32((!(1_u32 << 31)) as i32);

    for (input, output) in src_chunks.iter().zip(dst_chunks) {
        // SAFETY: Each chunk holds 16 `f32` elements.
        unsafe {
            let v = _mm512_loadu_ps(input.as_ptr());
            let r = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v), mask));
            _mm512_storeu_ps(output.as_mut_ptr(), r);
        }
    }

    portable::abs_f32(src_rem, dst_rem);
}

/// 8-wide AVX-512F `f64` NaN-preserving clamp.
///
/// # Safety
///
/// Caller must guarantee `avx512f` support on the executing CPU.
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn clamp_f64(src: &[f64], dst: &mut [f64], lo: f64, hi: f64) {
    assert_eq!(src.len(), dst.len());

    let (src_chunks, src_rem) = src.as_chunks::<8>();
    let (dst_chunks, dst_rem) = dst.as_chunks_mut::<8>();
    let vlo = _mm512_set1_pd(lo);
    let vhi = _mm512_set1_pd(hi);

    // SAFETY: Ordered quiet comparisons `_CMP_LT_OQ` / `_CMP_GT_OQ` leave NaNs and `-0.0` unchanged.
    unsafe {
        transform_f64(src_chunks, dst_chunks, |x| {
            let lt = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(x, vlo);
            let x = _mm512_mask_mov_pd(x, lt, vlo);
            let gt = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(x, vhi);
            _mm512_mask_mov_pd(x, gt, vhi)
        });
    }

    portable::clamp_f64(src_rem, dst_rem, lo, hi);
}

/// 16-wide AVX-512F `f32` NaN-preserving clamp.
///
/// # Safety
///
/// Caller must guarantee `avx512f` support on the executing CPU.
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn clamp_f32(src: &[f32], dst: &mut [f32], lo: f32, hi: f32) {
    assert_eq!(src.len(), dst.len());

    let (src_chunks, src_rem) = src.as_chunks::<16>();
    let (dst_chunks, dst_rem) = dst.as_chunks_mut::<16>();
    let vlo = _mm512_set1_ps(lo);
    let vhi = _mm512_set1_ps(hi);

    for (input, output) in src_chunks.iter().zip(dst_chunks) {
        // SAFETY: Each chunk holds 16 `f32` elements; ordered comparisons match portable.
        unsafe {
            let x = _mm512_loadu_ps(input.as_ptr());
            let lt = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(x, vlo);
            let x = _mm512_mask_mov_ps(x, lt, vlo);
            let gt = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(x, vhi);
            _mm512_storeu_ps(output.as_mut_ptr(), _mm512_mask_mov_ps(x, gt, vhi));
        }
    }

    portable::clamp_f32(src_rem, dst_rem, lo, hi);
}

/// 8-wide AVX-512F bitwise exponent-mask finiteness scan over `f64` slices.
///
/// # Safety
///
/// Caller must guarantee `avx512f` support on the executing CPU.
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn all_finite_f64(values: &[f64]) -> bool {
    let (chunks, rem) = values.as_chunks::<8>();
    let mask = _mm512_set1_epi64(F64_EXP_MASK as i64);

    for chunk in chunks {
        // SAFETY: Each chunk holds 8 `f64` elements read as integer bits without FP arithmetic.
        unsafe {
            let bits = _mm512_loadu_si512(chunk.as_ptr().cast::<__m512i>());
            let bad = _mm512_cmpeq_epi64_mask(_mm512_and_si512(bits, mask), mask);

            if bad != 0 {
                return false;
            }
        }
    }

    portable::all_finite_f64(rem)
}

/// 16-wide AVX-512F bitwise exponent-mask finiteness scan over `f32` slices.
///
/// # Safety
///
/// Caller must guarantee `avx512f` support on the executing CPU.
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn all_finite_f32(values: &[f32]) -> bool {
    let (chunks, rem) = values.as_chunks::<16>();
    let mask = _mm512_set1_epi32(F32_EXP_MASK as i32);

    for chunk in chunks {
        // SAFETY: Each chunk holds 16 `f32` elements read as integer bits without FP arithmetic.
        unsafe {
            let bits = _mm512_loadu_si512(chunk.as_ptr().cast::<__m512i>());
            let bad = _mm512_cmpeq_epi32_mask(_mm512_and_si512(bits, mask), mask);

            if bad != 0 {
                return false;
            }
        }
    }

    portable::all_finite_f32(rem)
}

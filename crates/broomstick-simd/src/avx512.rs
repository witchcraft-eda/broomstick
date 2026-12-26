//! `x86_64` AVX-512F 8-wide `f64` / 16-wide `f32` kernels matching [`super::portable`] bit-for-bit.
//!
//! Under `std` without compile-time `+avx512f`, dispatched dynamically when
//! `avx512f`, `avx2`, and `fma` are detected at runtime. Under `#![no_std]`,
//! enabled when compiled with `-C target-feature=+avx512f`.
//!
//! Transforms are 2× unrolled (16 `f64` / 32 `f32` elements per loop iteration)
//! to saturate dual 512-bit execution pipes (e.g. AMD Zen 5). Compensated
//! reductions widen loads, sign-bit clears, products, and squaring to 512 bits
//! and feed the 4-lane Neumaier recurrence in exact sequential 4-lane order so
//! every result matches [`super::portable`] bit-for-bit.
#![deny(unsafe_op_in_unsafe_fn)]

use core::arch::x86_64::*;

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

#[target_feature(enable = "avx512f,avx2,fma")]
#[inline]
unsafe fn transform_f64(src: &[f64], dst: &mut [f64], op: impl Fn(__m512d) -> __m512d) -> usize {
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

    let (src8, _) = src_tail.as_chunks::<8>();
    let (dst8, _) = dst_tail.as_chunks_mut::<8>();

    for (input, output) in src8.iter().zip(dst8) {
        // SAFETY: Each chunk holds 8 `f64` elements for one 512-bit access.
        unsafe {
            let v = _mm512_loadu_pd(input.as_ptr());
            _mm512_storeu_pd(output.as_mut_ptr(), op(v));
        }
    }

    src16.len() * 16 + src8.len() * 8
}

#[target_feature(enable = "avx512f,avx2,fma")]
#[inline]
unsafe fn transform_f32_wide(
    src: &[f32],
    dst: &mut [f32],
    op: impl Fn(__m512d) -> __m512d,
) -> usize {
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

    let (src8, _) = src_tail.as_chunks::<8>();
    let (dst8, _) = dst_tail.as_chunks_mut::<8>();

    for (input, output) in src8.iter().zip(dst8) {
        // SAFETY: Each chunk holds 8 `f32` elements widened to `f64x8` and narrowed back.
        unsafe {
            let v = _mm512_cvtps_pd(_mm256_loadu_ps(input.as_ptr()));
            _mm256_storeu_ps(output.as_mut_ptr(), _mm512_cvtpd_ps(op(v)));
        }
    }

    src16.len() * 16 + src8.len() * 8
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

    // SAFETY: Caller guaranteed AVX-512F support.
    let done = unsafe {
        if divide {
            transform_f64(src, dst, |x| _mm512_div_pd(x, factor))
        } else {
            transform_f64(src, dst, |x| _mm512_mul_pd(x, factor))
        }
    };

    portable::linear_scale_f64(&src[done..], &mut dst[done..], scale, divide);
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

    // SAFETY: Caller guaranteed AVX-512F support.
    let done = unsafe {
        if divide {
            transform_f32_wide(src, dst, |x| _mm512_div_pd(x, factor))
        } else {
            transform_f32_wide(src, dst, |x| _mm512_mul_pd(x, factor))
        }
    };

    portable::linear_scale_f32(&src[done..], &mut dst[done..], scale, divide);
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

    // SAFETY: Caller guaranteed AVX-512F support; separate mul + add preserves portable rounding.
    let done = unsafe {
        if inverse {
            if scale == 1.0 {
                transform_f64(src, dst, |x| _mm512_sub_pd(x, shift))
            } else {
                transform_f64(src, dst, |x| _mm512_div_pd(_mm512_sub_pd(x, shift), factor))
            }
        } else if scale == 1.0 {
            transform_f64(src, dst, |x| _mm512_add_pd(x, shift))
        } else {
            transform_f64(src, dst, |x| _mm512_add_pd(_mm512_mul_pd(x, factor), shift))
        }
    };

    portable::affine_f64(&src[done..], &mut dst[done..], scale, offset, inverse);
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

    // SAFETY: Caller guaranteed AVX-512F support.
    let done = unsafe {
        if inverse {
            if scale == 1.0 {
                transform_f32_wide(src, dst, |x| _mm512_sub_pd(x, shift))
            } else {
                transform_f32_wide(src, dst, |x| _mm512_div_pd(_mm512_sub_pd(x, shift), factor))
            }
        } else if scale == 1.0 {
            transform_f32_wide(src, dst, |x| _mm512_add_pd(x, shift))
        } else {
            transform_f32_wide(src, dst, |x| _mm512_add_pd(_mm512_mul_pd(x, factor), shift))
        }
    };

    portable::affine_f32(&src[done..], &mut dst[done..], scale, offset, inverse);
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

    portable::axpy_f64(a, x_rem, y_rem);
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

    portable::axpy_f32(a, x_rem, y_rem);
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

    portable::axpby_f64(a, x_rem, b, y_rem, d_rem);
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

    portable::axpby_f32(a, x_rem, b, y_rem, d_rem);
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

    portable::fma_f64(a_rem, b_rem, c_rem, d_rem);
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

    portable::fma_f32(a_rem, b_rem, c_rem, d_rem);
}

/// 2× unrolled 8-wide AVX-512F `f64` bitwise sign-bit clear (`|src[i]|`).
///
/// # Safety
///
/// Caller must guarantee `avx512f`, `avx2`, and `fma` support on the executing CPU.
#[target_feature(enable = "avx512f,avx2,fma")]
pub(crate) unsafe fn abs_f64(src: &[f64], dst: &mut [f64]) {
    assert_eq!(src.len(), dst.len());

    let mask = _mm512_set1_epi64((!(1_u64 << 63)) as i64);

    // SAFETY: Caller guaranteed AVX-512F; bitwise clear of bit 63 matches portable identically.
    let done = unsafe {
        transform_f64(src, dst, |x| {
            _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(x), mask))
        })
    };

    portable::abs_f64(&src[done..], &mut dst[done..]);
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
    let mask = _mm512_set1_epi32((!(1_u32 << 31)) as i32);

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

    portable::abs_f32(src_rem, dst_rem);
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
    let done = unsafe {
        transform_f64(src, dst, |x| {
            let lt = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(x, vlo);
            let x = _mm512_mask_mov_pd(x, lt, vlo);
            let gt = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(x, vhi);
            _mm512_mask_mov_pd(x, gt, vhi)
        })
    };

    portable::clamp_f64(&src[done..], &mut dst[done..], lo, hi);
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
            let lt1 = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(x1, vlo);
            let x0 = _mm512_mask_mov_ps(x0, lt0, vlo);
            let x1 = _mm512_mask_mov_ps(x1, lt1, vlo);

            let gt0 = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(x0, vhi);
            let gt1 = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(x1, vhi);

            _mm512_storeu_ps(output.as_mut_ptr(), _mm512_mask_mov_ps(x0, gt0, vhi));
            _mm512_storeu_ps(
                output.as_mut_ptr().add(16),
                _mm512_mask_mov_ps(x1, gt1, vhi),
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
            let x = _mm512_mask_mov_ps(x, lt, vlo);
            let gt = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(x, vhi);

            _mm512_storeu_ps(output.as_mut_ptr(), _mm512_mask_mov_ps(x, gt, vhi));
        }
    }

    portable::clamp_f32(src_rem, dst_rem, lo, hi);
}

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

    portable::all_finite_f64(rem)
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

    portable::all_finite_f32(rem)
}

#[target_feature(enable = "avx512f,avx2,fma")]
#[inline]
unsafe fn min_num_pd512(a: __m512d, b: __m512d, zero: __m512d) -> __m512d {
    let a_nan = _mm512_cmp_pd_mask::<_CMP_UNORD_Q>(a, a);
    let b_nan = _mm512_cmp_pd_mask::<_CMP_UNORD_Q>(b, b);
    let a_lt_b = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(a, b);
    let both_zero =
        _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(a, zero) & _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(b, zero);
    let ord = _mm512_mask_mov_pd(b, a_lt_b, a);
    let neg_zero = _mm512_castsi512_pd(_mm512_or_si512(
        _mm512_castpd_si512(a),
        _mm512_castpd_si512(b),
    ));
    let res = _mm512_mask_mov_pd(ord, both_zero, neg_zero);
    let res = _mm512_mask_mov_pd(res, a_nan, b);

    _mm512_mask_mov_pd(res, b_nan, a)
}

#[target_feature(enable = "avx512f,avx2,fma")]
#[inline]
unsafe fn max_num_pd512(a: __m512d, b: __m512d, zero: __m512d) -> __m512d {
    let a_nan = _mm512_cmp_pd_mask::<_CMP_UNORD_Q>(a, a);
    let b_nan = _mm512_cmp_pd_mask::<_CMP_UNORD_Q>(b, b);
    let a_gt_b = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(a, b);
    let both_zero =
        _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(a, zero) & _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(b, zero);
    let ord = _mm512_mask_mov_pd(b, a_gt_b, a);
    let pos_zero = _mm512_castsi512_pd(_mm512_and_si512(
        _mm512_castpd_si512(a),
        _mm512_castpd_si512(b),
    ));
    let res = _mm512_mask_mov_pd(ord, both_zero, pos_zero);
    let res = _mm512_mask_mov_pd(res, a_nan, b);

    _mm512_mask_mov_pd(res, b_nan, a)
}

#[target_feature(enable = "avx512f,avx2,fma")]
#[inline]
unsafe fn min_num_ps512(a: __m512, b: __m512, zero: __m512) -> __m512 {
    let a_nan = _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(a, a);
    let b_nan = _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(b, b);
    let a_lt_b = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(a, b);
    let both_zero =
        _mm512_cmp_ps_mask::<_CMP_EQ_OQ>(a, zero) & _mm512_cmp_ps_mask::<_CMP_EQ_OQ>(b, zero);
    let ord = _mm512_mask_mov_ps(b, a_lt_b, a);
    let neg_zero = _mm512_castsi512_ps(_mm512_or_si512(
        _mm512_castps_si512(a),
        _mm512_castps_si512(b),
    ));
    let res = _mm512_mask_mov_ps(ord, both_zero, neg_zero);
    let res = _mm512_mask_mov_ps(res, a_nan, b);

    _mm512_mask_mov_ps(res, b_nan, a)
}

#[target_feature(enable = "avx512f,avx2,fma")]
#[inline]
unsafe fn max_num_ps512(a: __m512, b: __m512, zero: __m512) -> __m512 {
    let a_nan = _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(a, a);
    let b_nan = _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(b, b);
    let a_gt_b = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(a, b);
    let both_zero =
        _mm512_cmp_ps_mask::<_CMP_EQ_OQ>(a, zero) & _mm512_cmp_ps_mask::<_CMP_EQ_OQ>(b, zero);
    let ord = _mm512_mask_mov_ps(b, a_gt_b, a);
    let pos_zero = _mm512_castsi512_ps(_mm512_and_si512(
        _mm512_castps_si512(a),
        _mm512_castps_si512(b),
    ));
    let res = _mm512_mask_mov_ps(ord, both_zero, pos_zero);
    let res = _mm512_mask_mov_ps(res, a_nan, b);

    _mm512_mask_mov_ps(res, b_nan, a)
}

/// 8-wide AVX-512F NaN-ignoring, signed-zero-exact `min_max` over `f64` slices.
///
/// # Safety
///
/// Caller must guarantee `avx512f`, `avx2`, and `fma` support on the executing CPU.
#[target_feature(enable = "avx512f,avx2,fma")]
pub(crate) unsafe fn min_max_f64(values: &[f64]) -> Option<(f64, f64)> {
    if values.is_empty() {
        return None;
    }

    let (chunks, rem) = values.as_chunks::<8>();
    let mut mins8 = [f64::NAN; 8];
    let mut maxs8 = [f64::NAN; 8];

    // SAFETY: Caller guaranteed AVX-512F; each chunk holds 8 `f64` values.
    unsafe {
        let zero = _mm512_setzero_pd();
        let mut vmin = _mm512_set1_pd(f64::NAN);
        let mut vmax = _mm512_set1_pd(f64::NAN);

        for chunk in chunks {
            let x = _mm512_loadu_pd(chunk.as_ptr());

            vmin = min_num_pd512(vmin, x, zero);
            vmax = max_num_pd512(vmax, x, zero);
        }

        _mm512_storeu_pd(mins8.as_mut_ptr(), vmin);
        _mm512_storeu_pd(maxs8.as_mut_ptr(), vmax);
    }

    let mut mins = [f64::NAN; 4];
    let mut maxs = [f64::NAN; 4];

    for lane in 0..4 {
        mins[lane] = portable::min_num_f64(mins8[lane], mins8[lane + 4]);
        maxs[lane] = portable::max_num_f64(maxs8[lane], maxs8[lane + 4]);
    }

    for (idx, &val) in rem.iter().enumerate() {
        let lane = idx & 3;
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

/// 16-wide AVX-512F NaN-ignoring, signed-zero-exact `min_max` over `f32` slices.
///
/// # Safety
///
/// Caller must guarantee `avx512f`, `avx2`, and `fma` support on the executing CPU.
#[target_feature(enable = "avx512f,avx2,fma")]
pub(crate) unsafe fn min_max_f32(values: &[f32]) -> Option<(f32, f32)> {
    if values.is_empty() {
        return None;
    }

    let (chunks, rem) = values.as_chunks::<16>();
    let mut mins16 = [f32::NAN; 16];
    let mut maxs16 = [f32::NAN; 16];

    // SAFETY: Caller guaranteed AVX-512F; each chunk holds 16 `f32` values.
    unsafe {
        let zero = _mm512_setzero_ps();
        let mut vmin = _mm512_set1_ps(f32::NAN);
        let mut vmax = _mm512_set1_ps(f32::NAN);

        for chunk in chunks {
            let x = _mm512_loadu_ps(chunk.as_ptr());

            vmin = min_num_ps512(vmin, x, zero);
            vmax = max_num_ps512(vmax, x, zero);
        }

        _mm512_storeu_ps(mins16.as_mut_ptr(), vmin);
        _mm512_storeu_ps(maxs16.as_mut_ptr(), vmax);
    }

    let mut mins = [f32::NAN; 4];
    let mut maxs = [f32::NAN; 4];

    for lane in 0..4 {
        let lo_min = portable::min_num_f32(mins16[lane], mins16[lane + 4]);
        let hi_min = portable::min_num_f32(mins16[lane + 8], mins16[lane + 12]);
        let lo_max = portable::max_num_f32(maxs16[lane], maxs16[lane + 4]);
        let hi_max = portable::max_num_f32(maxs16[lane + 8], maxs16[lane + 12]);

        mins[lane] = portable::min_num_f32(lo_min, hi_min);
        maxs[lane] = portable::max_num_f32(lo_max, hi_max);
    }

    for (idx, &val) in rem.iter().enumerate() {
        let lane = idx & 3;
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

/// 8-wide AVX-512F NaN-ignoring `max_abs` (`L∞` norm) over `f64` slices.
///
/// # Safety
///
/// Caller must guarantee `avx512f`, `avx2`, and `fma` support on the executing CPU.
#[target_feature(enable = "avx512f,avx2,fma")]
pub(crate) unsafe fn max_abs_f64(values: &[f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }

    let (chunks, rem) = values.as_chunks::<8>();
    let mut maxs8 = [f64::NAN; 8];

    // SAFETY: Caller guaranteed AVX-512F; each chunk holds 8 `f64` values.
    unsafe {
        let zero = _mm512_setzero_pd();
        let abs_mask = _mm512_set1_epi64((!(1_u64 << 63)) as i64);
        let mut vmax = _mm512_set1_pd(f64::NAN);

        for chunk in chunks {
            let x = _mm512_loadu_pd(chunk.as_ptr());
            let ax = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(x), abs_mask));

            vmax = max_num_pd512(vmax, ax, zero);
        }

        _mm512_storeu_pd(maxs8.as_mut_ptr(), vmax);
    }

    let mut maxs = [f64::NAN; 4];

    for lane in 0..4 {
        maxs[lane] = portable::max_num_f64(maxs8[lane], maxs8[lane + 4]);
    }

    for (idx, &val) in rem.iter().enumerate() {
        let a = f64::from_bits(val.to_bits() & !(1_u64 << 63));
        maxs[idx & 3] = portable::max_num_f64(maxs[idx & 3], a);
    }

    let max01 = portable::max_num_f64(maxs[0], maxs[1]);
    let max23 = portable::max_num_f64(maxs[2], maxs[3]);

    Some(portable::max_num_f64(max01, max23))
}

/// 16-wide AVX-512F NaN-ignoring `max_abs` (`L∞` norm) over `f32` slices.
///
/// # Safety
///
/// Caller must guarantee `avx512f`, `avx2`, and `fma` support on the executing CPU.
#[target_feature(enable = "avx512f,avx2,fma")]
pub(crate) unsafe fn max_abs_f32(values: &[f32]) -> Option<f32> {
    if values.is_empty() {
        return None;
    }

    let (chunks, rem) = values.as_chunks::<16>();
    let mut maxs16 = [f32::NAN; 16];

    // SAFETY: Caller guaranteed AVX-512F; each chunk holds 16 `f32` values.
    unsafe {
        let zero = _mm512_setzero_ps();
        let abs_mask = _mm512_set1_epi32((!(1_u32 << 31)) as i32);
        let mut vmax = _mm512_set1_ps(f32::NAN);

        for chunk in chunks {
            let x = _mm512_loadu_ps(chunk.as_ptr());
            let ax = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(x), abs_mask));

            vmax = max_num_ps512(vmax, ax, zero);
        }

        _mm512_storeu_ps(maxs16.as_mut_ptr(), vmax);
    }

    let mut maxs = [f32::NAN; 4];

    for lane in 0..4 {
        let lo = portable::max_num_f32(maxs16[lane], maxs16[lane + 4]);
        let hi = portable::max_num_f32(maxs16[lane + 8], maxs16[lane + 12]);
        maxs[lane] = portable::max_num_f32(lo, hi);
    }

    for (idx, &val) in rem.iter().enumerate() {
        let a = f32::from_bits(val.to_bits() & !(1_u32 << 31));
        maxs[idx & 3] = portable::max_num_f32(maxs[idx & 3], a);
    }

    let max01 = portable::max_num_f32(maxs[0], maxs[1]);
    let max23 = portable::max_num_f32(maxs[2], maxs[3]);

    Some(portable::max_num_f32(max01, max23))
}

#[target_feature(enable = "avx512f,avx2,fma")]
#[inline]
unsafe fn neumaier_step_pd(
    sum: &mut __m256d,
    corr: &mut __m256d,
    val: __m256d,
    sign_mask: __m256d,
    max_finite: __m256d,
    zero: __m256d,
) {
    let next = _mm256_add_pd(*sum, val);
    let abs_sum = _mm256_andnot_pd(sign_mask, *sum);
    let abs_val = _mm256_andnot_pd(sign_mask, val);
    let sum_ge_val = _mm256_cmp_pd::<_CMP_GE_OQ>(abs_sum, abs_val);
    let big = _mm256_blendv_pd(val, *sum, sum_ge_val);
    let small = _mm256_blendv_pd(*sum, val, sum_ge_val);
    let err = _mm256_add_pd(_mm256_sub_pd(big, next), small);
    let abs_next = _mm256_andnot_pd(sign_mask, next);
    let is_finite = _mm256_cmp_pd::<_CMP_LE_OQ>(abs_next, max_finite);

    *corr = _mm256_blendv_pd(zero, _mm256_add_pd(*corr, err), is_finite);
    *sum = next;
}

#[target_feature(enable = "avx512f,avx2,fma")]
#[inline]
unsafe fn neumaier_step_ps(
    sum: &mut __m128,
    corr: &mut __m128,
    val: __m128,
    sign_mask: __m128,
    max_finite: __m128,
    zero: __m128,
) {
    let next = _mm_add_ps(*sum, val);
    let abs_sum = _mm_andnot_ps(sign_mask, *sum);
    let abs_val = _mm_andnot_ps(sign_mask, val);
    let sum_ge_val = _mm_cmp_ps::<_CMP_GE_OQ>(abs_sum, abs_val);
    let big = _mm_blendv_ps(val, *sum, sum_ge_val);
    let small = _mm_blendv_ps(*sum, val, sum_ge_val);
    let err = _mm_add_ps(_mm_sub_ps(big, next), small);
    let abs_next = _mm_andnot_ps(sign_mask, next);
    let is_finite = _mm_cmp_ps::<_CMP_LE_OQ>(abs_next, max_finite);

    *corr = _mm_blendv_ps(zero, _mm_add_ps(*corr, err), is_finite);
    *sum = next;
}

#[target_feature(enable = "avx512f,avx2,fma")]
#[inline]
unsafe fn neumaier_step_pd_pair(
    sum: &mut __m256d,
    corr: &mut __m256d,
    wide: __m512d,
    sign_mask: __m256d,
    max_finite: __m256d,
    zero: __m256d,
) {
    let lo = _mm512_castpd512_pd256(wide);
    let hi = _mm512_extractf64x4_pd::<1>(wide);

    // SAFETY: Caller guaranteed AVX-512F + AVX2 + FMA; feed low then high 4-lane half.
    unsafe {
        neumaier_step_pd(sum, corr, lo, sign_mask, max_finite, zero);
        neumaier_step_pd(sum, corr, hi, sign_mask, max_finite, zero);
    }
}

#[target_feature(enable = "avx512f,avx2,fma")]
#[inline]
unsafe fn neumaier_step_ps_quad(
    sum: &mut __m128,
    corr: &mut __m128,
    wide: __m512,
    sign_mask: __m128,
    max_finite: __m128,
    zero: __m128,
) {
    let q0 = _mm512_castps512_ps128(wide);
    let q1 = _mm512_extractf32x4_ps::<1>(wide);
    let q2 = _mm512_extractf32x4_ps::<2>(wide);
    let q3 = _mm512_extractf32x4_ps::<3>(wide);

    // SAFETY: Caller guaranteed AVX-512F + AVX2 + FMA; feed 4-lane quarters in exact order.
    unsafe {
        neumaier_step_ps(sum, corr, q0, sign_mask, max_finite, zero);
        neumaier_step_ps(sum, corr, q1, sign_mask, max_finite, zero);
        neumaier_step_ps(sum, corr, q2, sign_mask, max_finite, zero);
        neumaier_step_ps(sum, corr, q3, sign_mask, max_finite, zero);
    }
}

/// Bit-identical 2×4-lane AVX-512F compensated Neumaier sum over `f64` slices.
///
/// # Safety
///
/// Caller must guarantee `avx512f`, `avx2`, and `fma` support on the executing CPU.
#[target_feature(enable = "avx512f,avx2,fma")]
pub(crate) unsafe fn sum_blocked_neumaier_f64(values: &[f64]) -> f64 {
    let (chunks8, tail) = values.as_chunks::<8>();
    let (chunks4, rem) = tail.as_chunks::<4>();
    let mut sums = [0.0_f64; 4];
    let mut corrs = [0.0_f64; 4];

    // SAFETY: Caller guaranteed AVX-512F + AVX2 + FMA.
    unsafe {
        let zero = _mm256_setzero_pd();
        let sign_mask = _mm256_set1_pd(-0.0);
        let max_fin = _mm256_set1_pd(f64::MAX);
        let mut s = zero;
        let mut c = zero;

        for chunk in chunks8 {
            let wide = _mm512_loadu_pd(chunk.as_ptr());
            neumaier_step_pd_pair(&mut s, &mut c, wide, sign_mask, max_fin, zero);
        }

        for chunk in chunks4 {
            neumaier_step_pd(
                &mut s,
                &mut c,
                _mm256_loadu_pd(chunk.as_ptr()),
                sign_mask,
                max_fin,
                zero,
            );
        }

        _mm256_storeu_pd(sums.as_mut_ptr(), s);
        _mm256_storeu_pd(corrs.as_mut_ptr(), c);
    }

    let mut state = BlockedCompensated::from_lanes(sums, corrs);

    for &v in rem {
        state.add(v);
    }

    state.total()
}

/// Bit-identical 4×4-lane AVX-512F compensated Neumaier sum over `f32` slices.
///
/// # Safety
///
/// Caller must guarantee `avx512f`, `avx2`, and `fma` support on the executing CPU.
#[target_feature(enable = "avx512f,avx2,fma")]
pub(crate) unsafe fn sum_blocked_neumaier_f32(values: &[f32]) -> f32 {
    let (chunks16, tail) = values.as_chunks::<16>();
    let (chunks4, rem) = tail.as_chunks::<4>();
    let mut sums = [0.0_f32; 4];
    let mut corrs = [0.0_f32; 4];

    // SAFETY: Caller guaranteed AVX-512F + AVX2 + FMA.
    unsafe {
        let zero = _mm_setzero_ps();
        let sign_mask = _mm_set1_ps(-0.0);
        let max_fin = _mm_set1_ps(f32::MAX);
        let mut s = zero;
        let mut c = zero;

        for chunk in chunks16 {
            let wide = _mm512_loadu_ps(chunk.as_ptr());
            neumaier_step_ps_quad(&mut s, &mut c, wide, sign_mask, max_fin, zero);
        }

        for chunk in chunks4 {
            neumaier_step_ps(
                &mut s,
                &mut c,
                _mm_loadu_ps(chunk.as_ptr()),
                sign_mask,
                max_fin,
                zero,
            );
        }

        _mm_storeu_ps(sums.as_mut_ptr(), s);
        _mm_storeu_ps(corrs.as_mut_ptr(), c);
    }

    let mut state = BlockedCompensated::from_lanes(sums, corrs);

    for &v in rem {
        state.add(v);
    }

    state.total()
}

/// Bit-identical 2×4-lane AVX-512F compensated `L1` norm (`sum_abs`) over `f64` slices.
///
/// # Safety
///
/// Caller must guarantee `avx512f`, `avx2`, and `fma` support on the executing CPU.
#[target_feature(enable = "avx512f,avx2,fma")]
pub(crate) unsafe fn sum_abs_f64(values: &[f64]) -> f64 {
    let (chunks8, tail) = values.as_chunks::<8>();
    let (chunks4, rem) = tail.as_chunks::<4>();
    let mut sums = [0.0_f64; 4];
    let mut corrs = [0.0_f64; 4];

    // SAFETY: Caller guaranteed AVX-512F + AVX2 + FMA.
    unsafe {
        let zero = _mm256_setzero_pd();
        let sign_mask = _mm256_set1_pd(-0.0);
        let max_fin = _mm256_set1_pd(f64::MAX);
        let abs_mask = _mm512_set1_epi64((!(1_u64 << 63)) as i64);
        let mut s = zero;
        let mut c = zero;

        for chunk in chunks8 {
            let wide = _mm512_loadu_pd(chunk.as_ptr());
            let abs_wide =
                _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(wide), abs_mask));

            neumaier_step_pd_pair(&mut s, &mut c, abs_wide, sign_mask, max_fin, zero);
        }

        for chunk in chunks4 {
            let v = _mm256_andnot_pd(sign_mask, _mm256_loadu_pd(chunk.as_ptr()));
            neumaier_step_pd(&mut s, &mut c, v, sign_mask, max_fin, zero);
        }

        _mm256_storeu_pd(sums.as_mut_ptr(), s);
        _mm256_storeu_pd(corrs.as_mut_ptr(), c);
    }

    let mut state = BlockedCompensated::from_lanes(sums, corrs);

    for &v in rem {
        state.add(f64::from_bits(v.to_bits() & !(1_u64 << 63)));
    }

    state.total()
}

/// Bit-identical 4×4-lane AVX-512F compensated `L1` norm (`sum_abs`) over `f32` slices.
///
/// # Safety
///
/// Caller must guarantee `avx512f`, `avx2`, and `fma` support on the executing CPU.
#[target_feature(enable = "avx512f,avx2,fma")]
pub(crate) unsafe fn sum_abs_f32(values: &[f32]) -> f32 {
    let (chunks16, tail) = values.as_chunks::<16>();
    let (chunks4, rem) = tail.as_chunks::<4>();
    let mut sums = [0.0_f32; 4];
    let mut corrs = [0.0_f32; 4];

    // SAFETY: Caller guaranteed AVX-512F + AVX2 + FMA.
    unsafe {
        let zero = _mm_setzero_ps();
        let sign_mask = _mm_set1_ps(-0.0);
        let max_fin = _mm_set1_ps(f32::MAX);
        let abs_mask = _mm512_set1_epi32((!(1_u32 << 31)) as i32);
        let mut s = zero;
        let mut c = zero;

        for chunk in chunks16 {
            let wide = _mm512_loadu_ps(chunk.as_ptr());
            let abs_wide =
                _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(wide), abs_mask));

            neumaier_step_ps_quad(&mut s, &mut c, abs_wide, sign_mask, max_fin, zero);
        }

        for chunk in chunks4 {
            let v = _mm_andnot_ps(sign_mask, _mm_loadu_ps(chunk.as_ptr()));
            neumaier_step_ps(&mut s, &mut c, v, sign_mask, max_fin, zero);
        }

        _mm_storeu_ps(sums.as_mut_ptr(), s);
        _mm_storeu_ps(corrs.as_mut_ptr(), c);
    }

    let mut state = BlockedCompensated::from_lanes(sums, corrs);

    for &v in rem {
        state.add(f32::from_bits(v.to_bits() & !(1_u32 << 31)));
    }

    state.total()
}

/// Bit-identical 2×4-lane AVX-512F compensated Neumaier dot product over `f64` slices.
///
/// # Safety
///
/// Caller must guarantee `avx512f`, `avx2`, and `fma` support on the executing CPU.
#[target_feature(enable = "avx512f,avx2,fma")]
pub(crate) unsafe fn dot_blocked_neumaier_f64(left: &[f64], right: &[f64]) -> f64 {
    assert_eq!(left.len(), right.len());

    let (l8, l_tail) = left.as_chunks::<8>();
    let (r8, r_tail) = right.as_chunks::<8>();
    let (l4, l_rem) = l_tail.as_chunks::<4>();
    let (r4, r_rem) = r_tail.as_chunks::<4>();
    let mut sums = [0.0_f64; 4];
    let mut corrs = [0.0_f64; 4];

    // SAFETY: Caller guaranteed AVX-512F + AVX2 + FMA.
    unsafe {
        let zero = _mm256_setzero_pd();
        let sign_mask = _mm256_set1_pd(-0.0);
        let max_fin = _mm256_set1_pd(f64::MAX);
        let mut s = zero;
        let mut c = zero;

        for (a, b) in l8.iter().zip(r8) {
            let prod = _mm512_mul_pd(_mm512_loadu_pd(a.as_ptr()), _mm512_loadu_pd(b.as_ptr()));
            neumaier_step_pd_pair(&mut s, &mut c, prod, sign_mask, max_fin, zero);
        }

        for (a, b) in l4.iter().zip(r4) {
            let prod = _mm256_mul_pd(_mm256_loadu_pd(a.as_ptr()), _mm256_loadu_pd(b.as_ptr()));
            neumaier_step_pd(&mut s, &mut c, prod, sign_mask, max_fin, zero);
        }

        _mm256_storeu_pd(sums.as_mut_ptr(), s);
        _mm256_storeu_pd(corrs.as_mut_ptr(), c);
    }

    let mut state = BlockedCompensated::from_lanes(sums, corrs);

    for (&a, &b) in l_rem.iter().zip(r_rem) {
        state.add(a * b);
    }

    state.total()
}

/// Bit-identical 4×4-lane AVX-512F compensated Neumaier dot product over `f32` slices.
///
/// # Safety
///
/// Caller must guarantee `avx512f`, `avx2`, and `fma` support on the executing CPU.
#[target_feature(enable = "avx512f,avx2,fma")]
pub(crate) unsafe fn dot_blocked_neumaier_f32(left: &[f32], right: &[f32]) -> f32 {
    assert_eq!(left.len(), right.len());

    let (l16, l_tail) = left.as_chunks::<16>();
    let (r16, r_tail) = right.as_chunks::<16>();
    let (l4, l_rem) = l_tail.as_chunks::<4>();
    let (r4, r_rem) = r_tail.as_chunks::<4>();
    let mut sums = [0.0_f32; 4];
    let mut corrs = [0.0_f32; 4];

    // SAFETY: Caller guaranteed AVX-512F + AVX2 + FMA.
    unsafe {
        let zero = _mm_setzero_ps();
        let sign_mask = _mm_set1_ps(-0.0);
        let max_fin = _mm_set1_ps(f32::MAX);
        let mut s = zero;
        let mut c = zero;

        for (a, b) in l16.iter().zip(r16) {
            let prod = _mm512_mul_ps(_mm512_loadu_ps(a.as_ptr()), _mm512_loadu_ps(b.as_ptr()));
            neumaier_step_ps_quad(&mut s, &mut c, prod, sign_mask, max_fin, zero);
        }

        for (a, b) in l4.iter().zip(r4) {
            let prod = _mm_mul_ps(_mm_loadu_ps(a.as_ptr()), _mm_loadu_ps(b.as_ptr()));
            neumaier_step_ps(&mut s, &mut c, prod, sign_mask, max_fin, zero);
        }

        _mm_storeu_ps(sums.as_mut_ptr(), s);
        _mm_storeu_ps(corrs.as_mut_ptr(), c);
    }

    let mut state = BlockedCompensated::from_lanes(sums, corrs);

    for (&a, &b) in l_rem.iter().zip(r_rem) {
        state.add(a * b);
    }

    state.total()
}

#[target_feature(enable = "avx512f,avx2,fma")]
unsafe fn sum_sq_scaled_f64(values: &[f64], scale: f64) -> f64 {
    let (chunks8, tail) = values.as_chunks::<8>();
    let (chunks4, rem) = tail.as_chunks::<4>();
    let mut sums = [0.0_f64; 4];
    let mut corrs = [0.0_f64; 4];

    // SAFETY: Caller guaranteed AVX-512F + AVX2 + FMA.
    unsafe {
        let zero = _mm256_setzero_pd();
        let sign_mask = _mm256_set1_pd(-0.0);
        let max_fin = _mm256_set1_pd(f64::MAX);
        let mut s = zero;
        let mut c = zero;

        if scale == 1.0 {
            for chunk in chunks8 {
                let v = _mm512_loadu_pd(chunk.as_ptr());
                neumaier_step_pd_pair(
                    &mut s,
                    &mut c,
                    _mm512_mul_pd(v, v),
                    sign_mask,
                    max_fin,
                    zero,
                );
            }

            for chunk in chunks4 {
                let v = _mm256_loadu_pd(chunk.as_ptr());
                neumaier_step_pd(
                    &mut s,
                    &mut c,
                    _mm256_mul_pd(v, v),
                    sign_mask,
                    max_fin,
                    zero,
                );
            }
        } else {
            let vs512 = _mm512_set1_pd(scale);
            let vs256 = _mm256_set1_pd(scale);

            for chunk in chunks8 {
                let v = _mm512_mul_pd(_mm512_loadu_pd(chunk.as_ptr()), vs512);
                neumaier_step_pd_pair(
                    &mut s,
                    &mut c,
                    _mm512_mul_pd(v, v),
                    sign_mask,
                    max_fin,
                    zero,
                );
            }

            for chunk in chunks4 {
                let v = _mm256_mul_pd(_mm256_loadu_pd(chunk.as_ptr()), vs256);
                neumaier_step_pd(
                    &mut s,
                    &mut c,
                    _mm256_mul_pd(v, v),
                    sign_mask,
                    max_fin,
                    zero,
                );
            }
        }

        _mm256_storeu_pd(sums.as_mut_ptr(), s);
        _mm256_storeu_pd(corrs.as_mut_ptr(), c);
    }

    let mut state = BlockedCompensated::from_lanes(sums, corrs);

    if scale == 1.0 {
        for &v in rem {
            state.add(v * v);
        }
    } else {
        for &v in rem {
            let scaled = v * scale;
            state.add(scaled * scaled);
        }
    }

    state.total()
}

#[target_feature(enable = "avx512f,avx2,fma")]
unsafe fn sum_sq_scaled_f32(values: &[f32], scale: f32) -> f32 {
    let (chunks16, tail) = values.as_chunks::<16>();
    let (chunks4, rem) = tail.as_chunks::<4>();
    let mut sums = [0.0_f32; 4];
    let mut corrs = [0.0_f32; 4];

    // SAFETY: Caller guaranteed AVX-512F + AVX2 + FMA.
    unsafe {
        let zero = _mm_setzero_ps();
        let sign_mask = _mm_set1_ps(-0.0);
        let max_fin = _mm_set1_ps(f32::MAX);
        let mut s = zero;
        let mut c = zero;

        if scale == 1.0 {
            for chunk in chunks16 {
                let v = _mm512_loadu_ps(chunk.as_ptr());
                neumaier_step_ps_quad(
                    &mut s,
                    &mut c,
                    _mm512_mul_ps(v, v),
                    sign_mask,
                    max_fin,
                    zero,
                );
            }

            for chunk in chunks4 {
                let v = _mm_loadu_ps(chunk.as_ptr());
                neumaier_step_ps(&mut s, &mut c, _mm_mul_ps(v, v), sign_mask, max_fin, zero);
            }
        } else {
            let vs512 = _mm512_set1_ps(scale);
            let vs128 = _mm_set1_ps(scale);

            for chunk in chunks16 {
                let v = _mm512_mul_ps(_mm512_loadu_ps(chunk.as_ptr()), vs512);
                neumaier_step_ps_quad(
                    &mut s,
                    &mut c,
                    _mm512_mul_ps(v, v),
                    sign_mask,
                    max_fin,
                    zero,
                );
            }

            for chunk in chunks4 {
                let v = _mm_mul_ps(_mm_loadu_ps(chunk.as_ptr()), vs128);
                neumaier_step_ps(&mut s, &mut c, _mm_mul_ps(v, v), sign_mask, max_fin, zero);
            }
        }

        _mm_storeu_ps(sums.as_mut_ptr(), s);
        _mm_storeu_ps(corrs.as_mut_ptr(), c);
    }

    let mut state = BlockedCompensated::from_lanes(sums, corrs);

    if scale == 1.0 {
        for &v in rem {
            state.add(v * v);
        }
    } else {
        for &v in rem {
            let scaled = v * scale;
            state.add(scaled * scaled);
        }
    }

    state.total()
}

/// Bit-identical overflow/underflow-safe AVX-512F Euclidean (`L2`) norm over `f64` slices.
///
/// # Safety
///
/// Caller must guarantee `avx512f`, `avx2`, and `fma` support on the executing CPU.
#[target_feature(enable = "avx512f,avx2,fma")]
pub(crate) unsafe fn norm_l2_f64(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }

    // SAFETY: Caller guaranteed AVX-512F + AVX2 + FMA.
    unsafe {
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
}

/// Bit-identical overflow/underflow-safe AVX-512F Euclidean (`L2`) norm over `f32` slices.
///
/// # Safety
///
/// Caller must guarantee `avx512f`, `avx2`, and `fma` support on the executing CPU.
#[target_feature(enable = "avx512f,avx2,fma")]
pub(crate) unsafe fn norm_l2_f32(values: &[f32]) -> f32 {
    if values.is_empty() {
        return 0.0;
    }

    // SAFETY: Caller guaranteed AVX-512F + AVX2 + FMA.
    unsafe {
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
}

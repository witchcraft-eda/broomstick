//! AVX-512F+DQ+VL `f32` elementwise transforms with masked tails and outlined NT streaming stores.
#![deny(unsafe_op_in_unsafe_fn)]

use core::arch::x86_64::*;

use super::{store_ps, tail_mask_f32, tail_mask_f64};
use crate::avx512::should_stream_bytes;

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[inline]
unsafe fn transform_f32_wide_cached(src: &[f32], dst: &mut [f32], op: impl Fn(__m512d) -> __m512d) {
    let (src16, src_tail) = src.as_chunks::<16>();
    let (dst16, dst_tail) = dst.as_chunks_mut::<16>();

    for (input, output) in src16.iter().zip(dst16) {
        // SAFETY: Each chunk holds 16 `f32` elements widened as two `f64x8` ZMM streams.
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
        // SAFETY: Each chunk holds 8 `f32` elements.
        unsafe {
            let v = _mm512_cvtps_pd(_mm256_loadu_ps(input.as_ptr()));
            _mm256_storeu_ps(output.as_mut_ptr(), _mm512_cvtpd_ps(op(v)));
        }
    }

    if !src_rem.is_empty() {
        let k = tail_mask_f64(src_rem.len());
        // SAFETY: AVX-512VL 256-bit `k`-masked `f32` load/store accesses only `0..src_rem.len()` lanes.
        unsafe {
            let v = _mm512_cvtps_pd(_mm256_maskz_loadu_ps(k, src_rem.as_ptr()));
            _mm256_mask_storeu_ps(dst_rem.as_mut_ptr(), k, _mm512_cvtpd_ps(op(v)));
        }
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[inline]
unsafe fn transform_f32_wide_stream(src: &[f32], dst: &mut [f32], op: impl Fn(__m512d) -> __m512d) {
    let head = dst.as_ptr().align_offset(64).min(dst.len());
    let (src_head, src_rest) = src.split_at(head);
    let (dst_head, dst_rest) = dst.split_at_mut(head);

    if !src_head.is_empty() {
        // SAFETY: Caller guaranteed AVX-512F+DQ+VL; `head <= 15`.
        unsafe { transform_f32_wide_cached(src_head, dst_head, &op) };
    }

    debug_assert!(dst_rest.is_empty() || (dst_rest.as_ptr() as usize) % 64 == 0);

    let (src32, src_tail) = src_rest.as_chunks::<32>();
    let (dst32, dst_tail) = dst_rest.as_chunks_mut::<32>();

    for (input, output) in src32.iter().zip(dst32) {
        // SAFETY: `output` is 64-byte aligned and holds 32 `f32` (two 64-byte cache lines).
        unsafe {
            let v0 = _mm512_cvtps_pd(_mm256_loadu_ps(input.as_ptr()));
            let v1 = _mm512_cvtps_pd(_mm256_loadu_ps(input.as_ptr().add(8)));
            let v2 = _mm512_cvtps_pd(_mm256_loadu_ps(input.as_ptr().add(16)));
            let v3 = _mm512_cvtps_pd(_mm256_loadu_ps(input.as_ptr().add(24)));
            let lo0 = _mm512_cvtpd_ps(op(v0));
            let hi0 = _mm512_cvtpd_ps(op(v1));
            let lo1 = _mm512_cvtpd_ps(op(v2));
            let hi1 = _mm512_cvtpd_ps(op(v3));
            let c0 = _mm512_insertf32x8::<1>(_mm512_castps256_ps512(lo0), hi0);
            let c1 = _mm512_insertf32x8::<1>(_mm512_castps256_ps512(lo1), hi1);
            _mm512_stream_ps(output.as_mut_ptr(), c0);
            _mm512_stream_ps(output.as_mut_ptr().add(16), c1);
        }
    }

    let (src16, src_rem) = src_tail.as_chunks::<16>();
    let (dst16, dst_rem) = dst_tail.as_chunks_mut::<16>();

    for (input, output) in src16.iter().zip(dst16) {
        // SAFETY: `output` is 64-byte aligned and holds 16 `f32` (one 64-byte cache line).
        unsafe {
            let v0 = _mm512_cvtps_pd(_mm256_loadu_ps(input.as_ptr()));
            let v1 = _mm512_cvtps_pd(_mm256_loadu_ps(input.as_ptr().add(8)));
            let lo = _mm512_cvtpd_ps(op(v0));
            let hi = _mm512_cvtpd_ps(op(v1));
            let combined = _mm512_insertf32x8::<1>(_mm512_castps256_ps512(lo), hi);
            _mm512_stream_ps(output.as_mut_ptr(), combined);
        }
    }

    _mm_sfence();

    if !src_rem.is_empty() {
        // SAFETY: Caller guaranteed AVX-512F+DQ+VL; `src_rem.len() <= 15`.
        unsafe { transform_f32_wide_cached(src_rem, dst_rem, op) };
    }
}

#[cold]
#[inline(never)]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
pub(crate) unsafe fn linear_scale_f32_stream(
    src: &[f32],
    dst: &mut [f32],
    scale: f64,
    divide: bool,
) {
    assert!(src.len() == dst.len(), "slice length mismatch");
    let factor = _mm512_set1_pd(scale);
    // SAFETY: Caller guaranteed AVX-512F+DQ+VL+AVX2+FMA.
    unsafe {
        if divide {
            transform_f32_wide_stream(src, dst, |x| _mm512_div_pd(x, factor));
        } else {
            transform_f32_wide_stream(src, dst, |x| _mm512_mul_pd(x, factor));
        }
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
pub(crate) unsafe fn linear_scale_f32(src: &[f32], dst: &mut [f32], scale: f64, divide: bool) {
    assert!(src.len() == dst.len(), "slice length mismatch");
    // SAFETY: Caller guaranteed AVX-512F+DQ+VL+AVX2+FMA.
    unsafe {
        if should_stream_bytes(core::mem::size_of_val(dst)) {
            linear_scale_f32_stream(src, dst, scale, divide);
        } else {
            let factor = _mm512_set1_pd(scale);
            if divide {
                transform_f32_wide_cached(src, dst, |x| _mm512_div_pd(x, factor));
            } else {
                transform_f32_wide_cached(src, dst, |x| _mm512_mul_pd(x, factor));
            }
        }
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[inline]
unsafe fn affine_f32_impl<const STREAM: bool>(
    src: &[f32],
    dst: &mut [f32],
    scale: f64,
    offset: f64,
    inverse: bool,
) {
    assert!(src.len() == dst.len(), "slice length mismatch");
    let factor = _mm512_set1_pd(scale);
    let shift = _mm512_set1_pd(offset);
    // SAFETY: Caller guaranteed AVX-512F+DQ+VL+AVX2+FMA.
    unsafe {
        macro_rules! run {
            ($op:expr) => {
                if STREAM {
                    transform_f32_wide_stream(src, dst, $op);
                } else {
                    transform_f32_wide_cached(src, dst, $op);
                }
            };
        }
        if inverse {
            if scale == 1.0 {
                run!(|x| _mm512_sub_pd(x, shift));
            } else {
                run!(|x| _mm512_div_pd(_mm512_sub_pd(x, shift), factor));
            }
        } else if scale == 1.0 {
            run!(|x| _mm512_add_pd(x, shift));
        } else {
            run!(|x| _mm512_add_pd(_mm512_mul_pd(x, factor), shift));
        }
    }
}

#[cold]
#[inline(never)]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
pub(crate) unsafe fn affine_f32_stream(
    src: &[f32],
    dst: &mut [f32],
    scale: f64,
    offset: f64,
    inverse: bool,
) {
    // SAFETY: Caller guaranteed AVX-512F+DQ+VL+AVX2+FMA.
    unsafe { affine_f32_impl::<true>(src, dst, scale, offset, inverse) };
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
pub(crate) unsafe fn affine_f32(
    src: &[f32],
    dst: &mut [f32],
    scale: f64,
    offset: f64,
    inverse: bool,
) {
    // SAFETY: Caller guaranteed AVX-512F+DQ+VL+AVX2+FMA.
    unsafe {
        if should_stream_bytes(core::mem::size_of_val(dst)) {
            affine_f32_stream(src, dst, scale, offset, inverse);
        } else {
            affine_f32_impl::<false>(src, dst, scale, offset, inverse);
        }
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[inline]
unsafe fn axpy_f32_tail(va: __m512, x: &[f32], y: &mut [f32]) {
    if x.is_empty() {
        return;
    }
    let k = tail_mask_f32(x.len());
    // SAFETY: Caller guaranteed AVX-512F+DQ+VL; `k` activates only `0..x.len()` lanes.
    unsafe {
        let vx = _mm512_maskz_loadu_ps(k, x.as_ptr());
        let vy = _mm512_maskz_loadu_ps(k, y.as_ptr());
        _mm512_mask_storeu_ps(y.as_mut_ptr(), k, _mm512_add_ps(vy, _mm512_mul_ps(va, vx)));
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[inline]
unsafe fn axpy_f32_impl<const STREAM: bool>(a: f32, x: &[f32], y: &mut [f32]) {
    assert!(x.len() == y.len(), "slice length mismatch");
    let va = _mm512_set1_ps(a);

    let (xr, yr) = if STREAM {
        let head = y.as_ptr().align_offset(64).min(y.len());
        let (xh, xr) = x.split_at(head);
        let (yh, yr) = y.split_at_mut(head);
        if !xh.is_empty() {
            // SAFETY: Caller guaranteed AVX-512F+DQ+VL; `head <= 15`.
            unsafe { axpy_f32_tail(va, xh, yh) };
        }
        (xr, yr)
    } else {
        (x, y)
    };

    let (x32, x_tail) = xr.as_chunks::<32>();
    let (y32, y_tail) = yr.as_chunks_mut::<32>();
    for (xc, yc) in x32.iter().zip(y32) {
        // SAFETY: Each chunk holds 32 `f32`; `yc` is 64-byte aligned when `STREAM`.
        unsafe {
            let x0 = _mm512_loadu_ps(xc.as_ptr());
            let x1 = _mm512_loadu_ps(xc.as_ptr().add(16));
            let y0 = _mm512_loadu_ps(yc.as_ptr());
            let y1 = _mm512_loadu_ps(yc.as_ptr().add(16));
            store_ps::<STREAM>(yc.as_mut_ptr(), _mm512_add_ps(y0, _mm512_mul_ps(va, x0)));
            store_ps::<STREAM>(
                yc.as_mut_ptr().add(16),
                _mm512_add_ps(y1, _mm512_mul_ps(va, x1)),
            );
        }
    }

    let (x16, x_rem) = x_tail.as_chunks::<16>();
    let (y16, y_rem) = y_tail.as_chunks_mut::<16>();
    for (xc, yc) in x16.iter().zip(y16) {
        // SAFETY: Each chunk holds 16 `f32`; `yc` is 64-byte aligned when `STREAM`.
        unsafe {
            let vx = _mm512_loadu_ps(xc.as_ptr());
            let vy = _mm512_loadu_ps(yc.as_ptr());
            store_ps::<STREAM>(yc.as_mut_ptr(), _mm512_add_ps(vy, _mm512_mul_ps(va, vx)));
        }
    }

    if STREAM {
        _mm_sfence();
    }

    if !x_rem.is_empty() {
        // SAFETY: Caller guaranteed AVX-512F+DQ+VL; `x_rem.len() <= 15`.
        unsafe { axpy_f32_tail(va, x_rem, y_rem) };
    }
}

#[cold]
#[inline(never)]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
pub(crate) unsafe fn axpy_f32_stream(a: f32, x: &[f32], y: &mut [f32]) {
    // SAFETY: Caller guaranteed AVX-512F+DQ+VL+AVX2+FMA.
    unsafe { axpy_f32_impl::<true>(a, x, y) };
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
pub(crate) unsafe fn axpy_f32(a: f32, x: &[f32], y: &mut [f32]) {
    // SAFETY: Caller guaranteed AVX-512F+DQ+VL+AVX2+FMA.
    unsafe {
        if should_stream_bytes(core::mem::size_of_val(y)) {
            axpy_f32_stream(a, x, y);
        } else {
            axpy_f32_impl::<false>(a, x, y);
        }
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[inline]
unsafe fn axpby_f32_tail(va: __m512, vb: __m512, x: &[f32], y: &[f32], dst: &mut [f32]) {
    if x.is_empty() {
        return;
    }
    let k = tail_mask_f32(x.len());
    // SAFETY: Caller guaranteed AVX-512F+DQ+VL; `k` activates only `0..x.len()` lanes.
    unsafe {
        let vx = _mm512_maskz_loadu_ps(k, x.as_ptr());
        let vy = _mm512_maskz_loadu_ps(k, y.as_ptr());
        _mm512_mask_storeu_ps(
            dst.as_mut_ptr(),
            k,
            _mm512_add_ps(_mm512_mul_ps(va, vx), _mm512_mul_ps(vb, vy)),
        );
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[inline]
unsafe fn axpby_f32_impl<const STREAM: bool>(
    a: f32,
    x: &[f32],
    b: f32,
    y: &[f32],
    dst: &mut [f32],
) {
    assert!(
        x.len() == y.len() && x.len() == dst.len(),
        "slice length mismatch"
    );
    let va = _mm512_set1_ps(a);
    let vb = _mm512_set1_ps(b);

    let (xr, yr, dr) = if STREAM {
        let head = dst.as_ptr().align_offset(64).min(dst.len());
        let (xh, xr) = x.split_at(head);
        let (yh, yr) = y.split_at(head);
        let (dh, dr) = dst.split_at_mut(head);
        if !xh.is_empty() {
            // SAFETY: Caller guaranteed AVX-512F+DQ+VL; `head <= 15`.
            unsafe { axpby_f32_tail(va, vb, xh, yh, dh) };
        }
        (xr, yr, dr)
    } else {
        (x, y, dst)
    };

    let (x32, x_tail) = xr.as_chunks::<32>();
    let (y32, y_tail) = yr.as_chunks::<32>();
    let (d32, d_tail) = dr.as_chunks_mut::<32>();
    for ((xc, yc), dc) in x32.iter().zip(y32).zip(d32) {
        // SAFETY: Each chunk holds 32 `f32`; `dc` is 64-byte aligned when `STREAM`.
        unsafe {
            let x0 = _mm512_loadu_ps(xc.as_ptr());
            let x1 = _mm512_loadu_ps(xc.as_ptr().add(16));
            let y0 = _mm512_loadu_ps(yc.as_ptr());
            let y1 = _mm512_loadu_ps(yc.as_ptr().add(16));
            store_ps::<STREAM>(
                dc.as_mut_ptr(),
                _mm512_add_ps(_mm512_mul_ps(va, x0), _mm512_mul_ps(vb, y0)),
            );
            store_ps::<STREAM>(
                dc.as_mut_ptr().add(16),
                _mm512_add_ps(_mm512_mul_ps(va, x1), _mm512_mul_ps(vb, y1)),
            );
        }
    }

    let (x16, x_rem) = x_tail.as_chunks::<16>();
    let (y16, y_rem) = y_tail.as_chunks::<16>();
    let (d16, d_rem) = d_tail.as_chunks_mut::<16>();
    for ((xc, yc), dc) in x16.iter().zip(y16).zip(d16) {
        // SAFETY: Each chunk holds 16 `f32`; `dc` is 64-byte aligned when `STREAM`.
        unsafe {
            let vx = _mm512_loadu_ps(xc.as_ptr());
            let vy = _mm512_loadu_ps(yc.as_ptr());
            store_ps::<STREAM>(
                dc.as_mut_ptr(),
                _mm512_add_ps(_mm512_mul_ps(va, vx), _mm512_mul_ps(vb, vy)),
            );
        }
    }

    if STREAM {
        _mm_sfence();
    }

    if !x_rem.is_empty() {
        // SAFETY: Caller guaranteed AVX-512F+DQ+VL; `x_rem.len() <= 15`.
        unsafe { axpby_f32_tail(va, vb, x_rem, y_rem, d_rem) };
    }
}

#[cold]
#[inline(never)]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
pub(crate) unsafe fn axpby_f32_stream(a: f32, x: &[f32], b: f32, y: &[f32], dst: &mut [f32]) {
    // SAFETY: Caller guaranteed AVX-512F+DQ+VL+AVX2+FMA.
    unsafe { axpby_f32_impl::<true>(a, x, b, y, dst) };
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
pub(crate) unsafe fn axpby_f32(a: f32, x: &[f32], b: f32, y: &[f32], dst: &mut [f32]) {
    // SAFETY: Caller guaranteed AVX-512F+DQ+VL+AVX2+FMA.
    unsafe {
        if should_stream_bytes(core::mem::size_of_val(dst)) {
            axpby_f32_stream(a, x, b, y, dst);
        } else {
            axpby_f32_impl::<false>(a, x, b, y, dst);
        }
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[inline]
unsafe fn fma_f32_tail(a: &[f32], b: &[f32], c: &[f32], dst: &mut [f32]) {
    if a.is_empty() {
        return;
    }
    let k = tail_mask_f32(a.len());
    // SAFETY: Caller guaranteed AVX-512F+DQ+VL; `k` activates only `0..a.len()` lanes.
    unsafe {
        let va = _mm512_maskz_loadu_ps(k, a.as_ptr());
        let vb = _mm512_maskz_loadu_ps(k, b.as_ptr());
        let vc = _mm512_maskz_loadu_ps(k, c.as_ptr());
        _mm512_mask_storeu_ps(dst.as_mut_ptr(), k, _mm512_fmadd_ps(va, vb, vc));
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[inline]
unsafe fn fma_f32_impl<const STREAM: bool>(a: &[f32], b: &[f32], c: &[f32], dst: &mut [f32]) {
    assert!(
        a.len() == b.len() && a.len() == c.len() && a.len() == dst.len(),
        "slice length mismatch"
    );

    let (ar, br, cr, dr) = if STREAM {
        let head = dst.as_ptr().align_offset(64).min(dst.len());
        let (ah, ar) = a.split_at(head);
        let (bh, br) = b.split_at(head);
        let (ch, cr) = c.split_at(head);
        let (dh, dr) = dst.split_at_mut(head);
        if !ah.is_empty() {
            // SAFETY: Caller guaranteed AVX-512F+DQ+VL; `head <= 15`.
            unsafe { fma_f32_tail(ah, bh, ch, dh) };
        }
        (ar, br, cr, dr)
    } else {
        (a, b, c, dst)
    };

    let (a32, a_tail) = ar.as_chunks::<32>();
    let (b32, b_tail) = br.as_chunks::<32>();
    let (c32, c_tail) = cr.as_chunks::<32>();
    let (d32, d_tail) = dr.as_chunks_mut::<32>();
    for (((ac, bc), cc), dc) in a32.iter().zip(b32).zip(c32).zip(d32) {
        // SAFETY: Each chunk holds 32 `f32`; `dc` is 64-byte aligned when `STREAM`.
        unsafe {
            let a0 = _mm512_loadu_ps(ac.as_ptr());
            let a1 = _mm512_loadu_ps(ac.as_ptr().add(16));
            let b0 = _mm512_loadu_ps(bc.as_ptr());
            let b1 = _mm512_loadu_ps(bc.as_ptr().add(16));
            let c0 = _mm512_loadu_ps(cc.as_ptr());
            let c1 = _mm512_loadu_ps(cc.as_ptr().add(16));
            store_ps::<STREAM>(dc.as_mut_ptr(), _mm512_fmadd_ps(a0, b0, c0));
            store_ps::<STREAM>(dc.as_mut_ptr().add(16), _mm512_fmadd_ps(a1, b1, c1));
        }
    }

    let (a16, a_rem) = a_tail.as_chunks::<16>();
    let (b16, b_rem) = b_tail.as_chunks::<16>();
    let (c16, c_rem) = c_tail.as_chunks::<16>();
    let (d16, d_rem) = d_tail.as_chunks_mut::<16>();
    for (((ac, bc), cc), dc) in a16.iter().zip(b16).zip(c16).zip(d16) {
        // SAFETY: Each chunk holds 16 `f32`; `dc` is 64-byte aligned when `STREAM`.
        unsafe {
            let va = _mm512_loadu_ps(ac.as_ptr());
            let vb = _mm512_loadu_ps(bc.as_ptr());
            let vc = _mm512_loadu_ps(cc.as_ptr());
            store_ps::<STREAM>(dc.as_mut_ptr(), _mm512_fmadd_ps(va, vb, vc));
        }
    }

    if STREAM {
        _mm_sfence();
    }

    if !a_rem.is_empty() {
        // SAFETY: Caller guaranteed AVX-512F+DQ+VL; `a_rem.len() <= 15`.
        unsafe { fma_f32_tail(a_rem, b_rem, c_rem, d_rem) };
    }
}

#[cold]
#[inline(never)]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
pub(crate) unsafe fn fma_f32_stream(a: &[f32], b: &[f32], c: &[f32], dst: &mut [f32]) {
    // SAFETY: Caller guaranteed AVX-512F+DQ+VL+AVX2+FMA.
    unsafe { fma_f32_impl::<true>(a, b, c, dst) };
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
pub(crate) unsafe fn fma_f32(a: &[f32], b: &[f32], c: &[f32], dst: &mut [f32]) {
    // SAFETY: Caller guaranteed AVX-512F+DQ+VL+AVX2+FMA.
    unsafe {
        if should_stream_bytes(core::mem::size_of_val(dst)) {
            fma_f32_stream(a, b, c, dst);
        } else {
            fma_f32_impl::<false>(a, b, c, dst);
        }
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[inline]
unsafe fn abs_f32_tail(sign_mask: __m512, src: &[f32], dst: &mut [f32]) {
    if src.is_empty() {
        return;
    }
    let k = tail_mask_f32(src.len());
    // SAFETY: Caller guaranteed AVX-512F+DQ+VL; `k` activates only `0..src.len()` lanes.
    unsafe {
        let v = _mm512_maskz_loadu_ps(k, src.as_ptr());
        _mm512_mask_storeu_ps(dst.as_mut_ptr(), k, _mm512_andnot_ps(sign_mask, v));
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[inline]
unsafe fn abs_f32_impl<const STREAM: bool>(src: &[f32], dst: &mut [f32]) {
    assert!(src.len() == dst.len(), "slice length mismatch");
    let sign_mask = _mm512_set1_ps(-0.0);

    let (sr, dr) = if STREAM {
        let head = dst.as_ptr().align_offset(64).min(dst.len());
        let (sh, sr) = src.split_at(head);
        let (dh, dr) = dst.split_at_mut(head);
        if !sh.is_empty() {
            // SAFETY: Caller guaranteed AVX-512F+DQ+VL; `head <= 15`.
            unsafe { abs_f32_tail(sign_mask, sh, dh) };
        }
        (sr, dr)
    } else {
        (src, dst)
    };

    let (src32, src_tail) = sr.as_chunks::<32>();
    let (dst32, dst_tail) = dr.as_chunks_mut::<32>();
    for (input, output) in src32.iter().zip(dst32) {
        // SAFETY: Each chunk holds 32 `f32`; `output` is 64-byte aligned when `STREAM`.
        unsafe {
            let v0 = _mm512_loadu_ps(input.as_ptr());
            let v1 = _mm512_loadu_ps(input.as_ptr().add(16));
            store_ps::<STREAM>(output.as_mut_ptr(), _mm512_andnot_ps(sign_mask, v0));
            store_ps::<STREAM>(output.as_mut_ptr().add(16), _mm512_andnot_ps(sign_mask, v1));
        }
    }

    let (src16, src_rem) = src_tail.as_chunks::<16>();
    let (dst16, dst_rem) = dst_tail.as_chunks_mut::<16>();
    for (input, output) in src16.iter().zip(dst16) {
        // SAFETY: Each chunk holds 16 `f32`; `output` is 64-byte aligned when `STREAM`.
        unsafe {
            let v = _mm512_loadu_ps(input.as_ptr());
            store_ps::<STREAM>(output.as_mut_ptr(), _mm512_andnot_ps(sign_mask, v));
        }
    }

    if STREAM {
        _mm_sfence();
    }

    if !src_rem.is_empty() {
        // SAFETY: Caller guaranteed AVX-512F+DQ+VL; `src_rem.len() <= 15`.
        unsafe { abs_f32_tail(sign_mask, src_rem, dst_rem) };
    }
}

#[cold]
#[inline(never)]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
pub(crate) unsafe fn abs_f32_stream(src: &[f32], dst: &mut [f32]) {
    // SAFETY: Caller guaranteed AVX-512F+DQ+VL+AVX2+FMA.
    unsafe { abs_f32_impl::<true>(src, dst) };
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
pub(crate) unsafe fn abs_f32(src: &[f32], dst: &mut [f32]) {
    // SAFETY: Caller guaranteed AVX-512F+DQ+VL+AVX2+FMA.
    unsafe {
        if should_stream_bytes(core::mem::size_of_val(dst)) {
            abs_f32_stream(src, dst);
        } else {
            abs_f32_impl::<false>(src, dst);
        }
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[inline]
unsafe fn clamp_f32_tail(vlo: __m512, vhi: __m512, src: &[f32], dst: &mut [f32]) {
    if src.is_empty() {
        return;
    }
    let k = tail_mask_f32(src.len());
    // SAFETY: Caller guaranteed AVX-512F+DQ+VL; `k` activates only `0..src.len()` lanes.
    unsafe {
        let x = _mm512_maskz_loadu_ps(k, src.as_ptr());
        let lt = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(x, vlo);
        let gt = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(x, vhi);
        let r = _mm512_mask_mov_ps(_mm512_mask_mov_ps(x, lt, vlo), gt, vhi);
        _mm512_mask_storeu_ps(dst.as_mut_ptr(), k, r);
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[inline]
unsafe fn clamp_f32_impl<const STREAM: bool>(src: &[f32], dst: &mut [f32], lo: f32, hi: f32) {
    assert!(src.len() == dst.len(), "slice length mismatch");
    let vlo = _mm512_set1_ps(lo);
    let vhi = _mm512_set1_ps(hi);

    let (sr, dr) = if STREAM {
        let head = dst.as_ptr().align_offset(64).min(dst.len());
        let (sh, sr) = src.split_at(head);
        let (dh, dr) = dst.split_at_mut(head);
        if !sh.is_empty() {
            // SAFETY: Caller guaranteed AVX-512F+DQ+VL; `head <= 15`.
            unsafe { clamp_f32_tail(vlo, vhi, sh, dh) };
        }
        (sr, dr)
    } else {
        (src, dst)
    };

    let (src32, src_tail) = sr.as_chunks::<32>();
    let (dst32, dst_tail) = dr.as_chunks_mut::<32>();
    for (input, output) in src32.iter().zip(dst32) {
        // SAFETY: Each chunk holds 32 `f32`; `output` is 64-byte aligned when `STREAM`.
        unsafe {
            let x0 = _mm512_loadu_ps(input.as_ptr());
            let x1 = _mm512_loadu_ps(input.as_ptr().add(16));
            let lt0 = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(x0, vlo);
            let gt0 = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(x0, vhi);
            let lt1 = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(x1, vlo);
            let gt1 = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(x1, vhi);
            store_ps::<STREAM>(
                output.as_mut_ptr(),
                _mm512_mask_mov_ps(_mm512_mask_mov_ps(x0, lt0, vlo), gt0, vhi),
            );
            store_ps::<STREAM>(
                output.as_mut_ptr().add(16),
                _mm512_mask_mov_ps(_mm512_mask_mov_ps(x1, lt1, vlo), gt1, vhi),
            );
        }
    }

    let (src16, src_rem) = src_tail.as_chunks::<16>();
    let (dst16, dst_rem) = dst_tail.as_chunks_mut::<16>();
    for (input, output) in src16.iter().zip(dst16) {
        // SAFETY: Each chunk holds 16 `f32`; `output` is 64-byte aligned when `STREAM`.
        unsafe {
            let x = _mm512_loadu_ps(input.as_ptr());
            let lt = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(x, vlo);
            let gt = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(x, vhi);
            store_ps::<STREAM>(
                output.as_mut_ptr(),
                _mm512_mask_mov_ps(_mm512_mask_mov_ps(x, lt, vlo), gt, vhi),
            );
        }
    }

    if STREAM {
        _mm_sfence();
    }

    if !src_rem.is_empty() {
        // SAFETY: Caller guaranteed AVX-512F+DQ+VL; `src_rem.len() <= 15`.
        unsafe { clamp_f32_tail(vlo, vhi, src_rem, dst_rem) };
    }
}

#[cold]
#[inline(never)]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
pub(crate) unsafe fn clamp_f32_stream(src: &[f32], dst: &mut [f32], lo: f32, hi: f32) {
    // SAFETY: Caller guaranteed AVX-512F+DQ+VL+AVX2+FMA.
    unsafe { clamp_f32_impl::<true>(src, dst, lo, hi) };
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
pub(crate) unsafe fn clamp_f32(src: &[f32], dst: &mut [f32], lo: f32, hi: f32) {
    // SAFETY: Caller guaranteed AVX-512F+DQ+VL+AVX2+FMA.
    unsafe {
        if should_stream_bytes(core::mem::size_of_val(dst)) {
            clamp_f32_stream(src, dst, lo, hi);
        } else {
            clamp_f32_impl::<false>(src, dst, lo, hi);
        }
    }
}

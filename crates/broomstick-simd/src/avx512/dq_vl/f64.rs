//! AVX-512F+DQ+VL `f64` elementwise transforms with masked tails and outlined NT streaming stores.
#![deny(unsafe_op_in_unsafe_fn)]

use core::arch::x86_64::*;

use super::{store_pd, tail_mask_f64};
use crate::avx512::should_stream_bytes;

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[inline]
unsafe fn transform_f64_tail(src: &[f64], dst: &mut [f64], op: impl Fn(__m512d) -> __m512d) {
    debug_assert_eq!(src.len(), dst.len());
    if src.is_empty() {
        return;
    }
    let k = tail_mask_f64(src.len());
    // SAFETY: Caller guaranteed AVX-512F+DQ+VL; `k` activates only `0..src.len()` lanes.
    unsafe {
        let v = _mm512_maskz_loadu_pd(k, src.as_ptr());
        _mm512_mask_storeu_pd(dst.as_mut_ptr(), k, op(v));
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[inline]
unsafe fn transform_f64_impl<const STREAM: bool>(
    src: &[f64],
    dst: &mut [f64],
    op: impl Fn(__m512d) -> __m512d,
) {
    let (src_body, dst_body) = if STREAM {
        let head = dst.as_ptr().align_offset(64).min(dst.len());
        let (sh, sr) = src.split_at(head);
        let (dh, dr) = dst.split_at_mut(head);
        if !sh.is_empty() {
            // SAFETY: Caller guaranteed AVX-512F+DQ+VL; `head <= 7`.
            unsafe { transform_f64_tail(sh, dh, &op) };
        }
        debug_assert!(dr.is_empty() || (dr.as_ptr() as usize) % 64 == 0);
        (sr, dr)
    } else {
        (src, dst)
    };

    let (src16, src_tail) = src_body.as_chunks::<16>();
    let (dst16, dst_tail) = dst_body.as_chunks_mut::<16>();

    for (input, output) in src16.iter().zip(dst16) {
        // SAFETY: Each chunk holds 16 `f64` elements; `output` is 64-byte aligned when `STREAM`.
        unsafe {
            let v0 = _mm512_loadu_pd(input.as_ptr());
            let v1 = _mm512_loadu_pd(input.as_ptr().add(8));
            store_pd::<STREAM>(output.as_mut_ptr(), op(v0));
            store_pd::<STREAM>(output.as_mut_ptr().add(8), op(v1));
        }
    }

    let (src8, src_rem) = src_tail.as_chunks::<8>();
    let (dst8, dst_rem) = dst_tail.as_chunks_mut::<8>();

    for (input, output) in src8.iter().zip(dst8) {
        // SAFETY: Each chunk holds 8 `f64` elements; `output` is 64-byte aligned when `STREAM`.
        unsafe {
            let v = _mm512_loadu_pd(input.as_ptr());
            store_pd::<STREAM>(output.as_mut_ptr(), op(v));
        }
    }

    if STREAM {
        _mm_sfence();
    }

    if !src_rem.is_empty() {
        // SAFETY: Caller guaranteed AVX-512F+DQ+VL; `1 <= src_rem.len() <= 7`.
        unsafe { transform_f64_tail(src_rem, dst_rem, op) };
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[inline]
unsafe fn linear_scale_f64_impl<const STREAM: bool>(
    src: &[f64],
    dst: &mut [f64],
    scale: f64,
    divide: bool,
) {
    assert!(src.len() == dst.len(), "slice length mismatch");
    let factor = _mm512_set1_pd(scale);
    // SAFETY: Caller guaranteed AVX-512F+DQ+VL+AVX2+FMA.
    unsafe {
        if divide {
            transform_f64_impl::<STREAM>(src, dst, |x| _mm512_div_pd(x, factor));
        } else {
            transform_f64_impl::<STREAM>(src, dst, |x| _mm512_mul_pd(x, factor));
        }
    }
}

#[cold]
#[inline(never)]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
pub(crate) unsafe fn linear_scale_f64_stream(
    src: &[f64],
    dst: &mut [f64],
    scale: f64,
    divide: bool,
) {
    // SAFETY: Caller guaranteed AVX-512F+DQ+VL+AVX2+FMA.
    unsafe { linear_scale_f64_impl::<true>(src, dst, scale, divide) };
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
pub(crate) unsafe fn linear_scale_f64(src: &[f64], dst: &mut [f64], scale: f64, divide: bool) {
    // SAFETY: Caller guaranteed AVX-512F+DQ+VL+AVX2+FMA.
    unsafe {
        if should_stream_bytes(core::mem::size_of_val(dst)) {
            linear_scale_f64_stream(src, dst, scale, divide);
        } else {
            linear_scale_f64_impl::<false>(src, dst, scale, divide);
        }
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[inline]
unsafe fn affine_f64_impl<const STREAM: bool>(
    src: &[f64],
    dst: &mut [f64],
    scale: f64,
    offset: f64,
    inverse: bool,
) {
    assert!(src.len() == dst.len(), "slice length mismatch");
    let factor = _mm512_set1_pd(scale);
    let shift = _mm512_set1_pd(offset);
    // SAFETY: Caller guaranteed AVX-512F+DQ+VL+AVX2+FMA; separate mul+add matches portable rounding.
    unsafe {
        if inverse {
            if scale == 1.0 {
                transform_f64_impl::<STREAM>(src, dst, |x| _mm512_sub_pd(x, shift));
            } else {
                transform_f64_impl::<STREAM>(src, dst, |x| {
                    _mm512_div_pd(_mm512_sub_pd(x, shift), factor)
                });
            }
        } else if scale == 1.0 {
            transform_f64_impl::<STREAM>(src, dst, |x| _mm512_add_pd(x, shift));
        } else {
            transform_f64_impl::<STREAM>(src, dst, |x| {
                _mm512_add_pd(_mm512_mul_pd(x, factor), shift)
            });
        }
    }
}

#[cold]
#[inline(never)]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
pub(crate) unsafe fn affine_f64_stream(
    src: &[f64],
    dst: &mut [f64],
    scale: f64,
    offset: f64,
    inverse: bool,
) {
    // SAFETY: Caller guaranteed AVX-512F+DQ+VL+AVX2+FMA.
    unsafe { affine_f64_impl::<true>(src, dst, scale, offset, inverse) };
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
pub(crate) unsafe fn affine_f64(
    src: &[f64],
    dst: &mut [f64],
    scale: f64,
    offset: f64,
    inverse: bool,
) {
    // SAFETY: Caller guaranteed AVX-512F+DQ+VL+AVX2+FMA.
    unsafe {
        if should_stream_bytes(core::mem::size_of_val(dst)) {
            affine_f64_stream(src, dst, scale, offset, inverse);
        } else {
            affine_f64_impl::<false>(src, dst, scale, offset, inverse);
        }
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[inline]
unsafe fn axpy_f64_tail(va: __m512d, x: &[f64], y: &mut [f64]) {
    if x.is_empty() {
        return;
    }
    let k = tail_mask_f64(x.len());
    // SAFETY: Caller guaranteed AVX-512F+DQ+VL; `k` activates only `0..x.len()` lanes.
    unsafe {
        let vx = _mm512_maskz_loadu_pd(k, x.as_ptr());
        let vy = _mm512_maskz_loadu_pd(k, y.as_ptr());
        _mm512_mask_storeu_pd(y.as_mut_ptr(), k, _mm512_add_pd(vy, _mm512_mul_pd(va, vx)));
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[inline]
unsafe fn axpy_f64_impl<const STREAM: bool>(a: f64, x: &[f64], y: &mut [f64]) {
    assert!(x.len() == y.len(), "slice length mismatch");
    let va = _mm512_set1_pd(a);

    let (xr, yr) = if STREAM {
        let head = y.as_ptr().align_offset(64).min(y.len());
        let (xh, xr) = x.split_at(head);
        let (yh, yr) = y.split_at_mut(head);
        if !xh.is_empty() {
            // SAFETY: Caller guaranteed AVX-512F+DQ+VL; `head <= 7`.
            unsafe { axpy_f64_tail(va, xh, yh) };
        }
        (xr, yr)
    } else {
        (x, y)
    };

    let (x16, x_tail) = xr.as_chunks::<16>();
    let (y16, y_tail) = yr.as_chunks_mut::<16>();
    for (xc, yc) in x16.iter().zip(y16) {
        // SAFETY: Each chunk holds 16 `f64`; `yc` is 64-byte aligned when `STREAM`.
        unsafe {
            let x0 = _mm512_loadu_pd(xc.as_ptr());
            let x1 = _mm512_loadu_pd(xc.as_ptr().add(8));
            let y0 = _mm512_loadu_pd(yc.as_ptr());
            let y1 = _mm512_loadu_pd(yc.as_ptr().add(8));
            store_pd::<STREAM>(yc.as_mut_ptr(), _mm512_add_pd(y0, _mm512_mul_pd(va, x0)));
            store_pd::<STREAM>(
                yc.as_mut_ptr().add(8),
                _mm512_add_pd(y1, _mm512_mul_pd(va, x1)),
            );
        }
    }

    let (x8, x_rem) = x_tail.as_chunks::<8>();
    let (y8, y_rem) = y_tail.as_chunks_mut::<8>();
    for (xc, yc) in x8.iter().zip(y8) {
        // SAFETY: Each chunk holds 8 `f64`; `yc` is 64-byte aligned when `STREAM`.
        unsafe {
            let vx = _mm512_loadu_pd(xc.as_ptr());
            let vy = _mm512_loadu_pd(yc.as_ptr());
            store_pd::<STREAM>(yc.as_mut_ptr(), _mm512_add_pd(vy, _mm512_mul_pd(va, vx)));
        }
    }

    if STREAM {
        _mm_sfence();
    }

    if !x_rem.is_empty() {
        // SAFETY: Caller guaranteed AVX-512F+DQ+VL; `x_rem.len() <= 7`.
        unsafe { axpy_f64_tail(va, x_rem, y_rem) };
    }
}

#[cold]
#[inline(never)]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
pub(crate) unsafe fn axpy_f64_stream(a: f64, x: &[f64], y: &mut [f64]) {
    // SAFETY: Caller guaranteed AVX-512F+DQ+VL+AVX2+FMA.
    unsafe { axpy_f64_impl::<true>(a, x, y) };
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
pub(crate) unsafe fn axpy_f64(a: f64, x: &[f64], y: &mut [f64]) {
    // SAFETY: Caller guaranteed AVX-512F+DQ+VL+AVX2+FMA.
    unsafe {
        if should_stream_bytes(core::mem::size_of_val(y)) {
            axpy_f64_stream(a, x, y);
        } else {
            axpy_f64_impl::<false>(a, x, y);
        }
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[inline]
unsafe fn axpby_f64_tail(va: __m512d, vb: __m512d, x: &[f64], y: &[f64], dst: &mut [f64]) {
    if x.is_empty() {
        return;
    }
    let k = tail_mask_f64(x.len());
    // SAFETY: Caller guaranteed AVX-512F+DQ+VL; `k` activates only `0..x.len()` lanes.
    unsafe {
        let vx = _mm512_maskz_loadu_pd(k, x.as_ptr());
        let vy = _mm512_maskz_loadu_pd(k, y.as_ptr());
        _mm512_mask_storeu_pd(
            dst.as_mut_ptr(),
            k,
            _mm512_add_pd(_mm512_mul_pd(va, vx), _mm512_mul_pd(vb, vy)),
        );
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[inline]
unsafe fn axpby_f64_impl<const STREAM: bool>(
    a: f64,
    x: &[f64],
    b: f64,
    y: &[f64],
    dst: &mut [f64],
) {
    assert!(
        x.len() == y.len() && x.len() == dst.len(),
        "slice length mismatch"
    );
    let va = _mm512_set1_pd(a);
    let vb = _mm512_set1_pd(b);

    let (xr, yr, dr) = if STREAM {
        let head = dst.as_ptr().align_offset(64).min(dst.len());
        let (xh, xr) = x.split_at(head);
        let (yh, yr) = y.split_at(head);
        let (dh, dr) = dst.split_at_mut(head);
        if !xh.is_empty() {
            // SAFETY: Caller guaranteed AVX-512F+DQ+VL; `head <= 7`.
            unsafe { axpby_f64_tail(va, vb, xh, yh, dh) };
        }
        (xr, yr, dr)
    } else {
        (x, y, dst)
    };

    let (x16, x_tail) = xr.as_chunks::<16>();
    let (y16, y_tail) = yr.as_chunks::<16>();
    let (d16, d_tail) = dr.as_chunks_mut::<16>();
    for ((xc, yc), dc) in x16.iter().zip(y16).zip(d16) {
        // SAFETY: Each chunk holds 16 `f64`; `dc` is 64-byte aligned when `STREAM`.
        unsafe {
            let x0 = _mm512_loadu_pd(xc.as_ptr());
            let x1 = _mm512_loadu_pd(xc.as_ptr().add(8));
            let y0 = _mm512_loadu_pd(yc.as_ptr());
            let y1 = _mm512_loadu_pd(yc.as_ptr().add(8));
            store_pd::<STREAM>(
                dc.as_mut_ptr(),
                _mm512_add_pd(_mm512_mul_pd(va, x0), _mm512_mul_pd(vb, y0)),
            );
            store_pd::<STREAM>(
                dc.as_mut_ptr().add(8),
                _mm512_add_pd(_mm512_mul_pd(va, x1), _mm512_mul_pd(vb, y1)),
            );
        }
    }

    let (x8, x_rem) = x_tail.as_chunks::<8>();
    let (y8, y_rem) = y_tail.as_chunks::<8>();
    let (d8, d_rem) = d_tail.as_chunks_mut::<8>();
    for ((xc, yc), dc) in x8.iter().zip(y8).zip(d8) {
        // SAFETY: Each chunk holds 8 `f64`; `dc` is 64-byte aligned when `STREAM`.
        unsafe {
            let vx = _mm512_loadu_pd(xc.as_ptr());
            let vy = _mm512_loadu_pd(yc.as_ptr());
            store_pd::<STREAM>(
                dc.as_mut_ptr(),
                _mm512_add_pd(_mm512_mul_pd(va, vx), _mm512_mul_pd(vb, vy)),
            );
        }
    }

    if STREAM {
        _mm_sfence();
    }

    if !x_rem.is_empty() {
        // SAFETY: Caller guaranteed AVX-512F+DQ+VL; `x_rem.len() <= 7`.
        unsafe { axpby_f64_tail(va, vb, x_rem, y_rem, d_rem) };
    }
}

#[cold]
#[inline(never)]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
pub(crate) unsafe fn axpby_f64_stream(a: f64, x: &[f64], b: f64, y: &[f64], dst: &mut [f64]) {
    // SAFETY: Caller guaranteed AVX-512F+DQ+VL+AVX2+FMA.
    unsafe { axpby_f64_impl::<true>(a, x, b, y, dst) };
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
pub(crate) unsafe fn axpby_f64(a: f64, x: &[f64], b: f64, y: &[f64], dst: &mut [f64]) {
    // SAFETY: Caller guaranteed AVX-512F+DQ+VL+AVX2+FMA.
    unsafe {
        if should_stream_bytes(core::mem::size_of_val(dst)) {
            axpby_f64_stream(a, x, b, y, dst);
        } else {
            axpby_f64_impl::<false>(a, x, b, y, dst);
        }
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[inline]
unsafe fn fma_f64_tail(a: &[f64], b: &[f64], c: &[f64], dst: &mut [f64]) {
    if a.is_empty() {
        return;
    }
    let k = tail_mask_f64(a.len());
    // SAFETY: Caller guaranteed AVX-512F+DQ+VL; `k` activates only `0..a.len()` lanes.
    unsafe {
        let va = _mm512_maskz_loadu_pd(k, a.as_ptr());
        let vb = _mm512_maskz_loadu_pd(k, b.as_ptr());
        let vc = _mm512_maskz_loadu_pd(k, c.as_ptr());
        _mm512_mask_storeu_pd(dst.as_mut_ptr(), k, _mm512_fmadd_pd(va, vb, vc));
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[inline]
unsafe fn fma_f64_impl<const STREAM: bool>(a: &[f64], b: &[f64], c: &[f64], dst: &mut [f64]) {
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
            // SAFETY: Caller guaranteed AVX-512F+DQ+VL; `head <= 7`.
            unsafe { fma_f64_tail(ah, bh, ch, dh) };
        }
        (ar, br, cr, dr)
    } else {
        (a, b, c, dst)
    };

    let (a16, a_tail) = ar.as_chunks::<16>();
    let (b16, b_tail) = br.as_chunks::<16>();
    let (c16, c_tail) = cr.as_chunks::<16>();
    let (d16, d_tail) = dr.as_chunks_mut::<16>();
    for (((ac, bc), cc), dc) in a16.iter().zip(b16).zip(c16).zip(d16) {
        // SAFETY: Each chunk holds 16 `f64`; `dc` is 64-byte aligned when `STREAM`.
        unsafe {
            let a0 = _mm512_loadu_pd(ac.as_ptr());
            let a1 = _mm512_loadu_pd(ac.as_ptr().add(8));
            let b0 = _mm512_loadu_pd(bc.as_ptr());
            let b1 = _mm512_loadu_pd(bc.as_ptr().add(8));
            let c0 = _mm512_loadu_pd(cc.as_ptr());
            let c1 = _mm512_loadu_pd(cc.as_ptr().add(8));
            store_pd::<STREAM>(dc.as_mut_ptr(), _mm512_fmadd_pd(a0, b0, c0));
            store_pd::<STREAM>(dc.as_mut_ptr().add(8), _mm512_fmadd_pd(a1, b1, c1));
        }
    }

    let (a8, a_rem) = a_tail.as_chunks::<8>();
    let (b8, b_rem) = b_tail.as_chunks::<8>();
    let (c8, c_rem) = c_tail.as_chunks::<8>();
    let (d8, d_rem) = d_tail.as_chunks_mut::<8>();
    for (((ac, bc), cc), dc) in a8.iter().zip(b8).zip(c8).zip(d8) {
        // SAFETY: Each chunk holds 8 `f64`; `dc` is 64-byte aligned when `STREAM`.
        unsafe {
            let va = _mm512_loadu_pd(ac.as_ptr());
            let vb = _mm512_loadu_pd(bc.as_ptr());
            let vc = _mm512_loadu_pd(cc.as_ptr());
            store_pd::<STREAM>(dc.as_mut_ptr(), _mm512_fmadd_pd(va, vb, vc));
        }
    }

    if STREAM {
        _mm_sfence();
    }

    if !a_rem.is_empty() {
        // SAFETY: Caller guaranteed AVX-512F+DQ+VL; `a_rem.len() <= 7`.
        unsafe { fma_f64_tail(a_rem, b_rem, c_rem, d_rem) };
    }
}

#[cold]
#[inline(never)]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
pub(crate) unsafe fn fma_f64_stream(a: &[f64], b: &[f64], c: &[f64], dst: &mut [f64]) {
    // SAFETY: Caller guaranteed AVX-512F+DQ+VL+AVX2+FMA.
    unsafe { fma_f64_impl::<true>(a, b, c, dst) };
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
pub(crate) unsafe fn fma_f64(a: &[f64], b: &[f64], c: &[f64], dst: &mut [f64]) {
    // SAFETY: Caller guaranteed AVX-512F+DQ+VL+AVX2+FMA.
    unsafe {
        if should_stream_bytes(core::mem::size_of_val(dst)) {
            fma_f64_stream(a, b, c, dst);
        } else {
            fma_f64_impl::<false>(a, b, c, dst);
        }
    }
}

#[cold]
#[inline(never)]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
pub(crate) unsafe fn abs_f64_stream(src: &[f64], dst: &mut [f64]) {
    assert!(src.len() == dst.len(), "slice length mismatch");
    let sign_mask = _mm512_set1_pd(-0.0);
    // SAFETY: Caller guaranteed AVX-512F+DQ+VL+AVX2+FMA; FP-domain `VANDNPD` clears bit 63.
    unsafe { transform_f64_impl::<true>(src, dst, |x| _mm512_andnot_pd(sign_mask, x)) };
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
pub(crate) unsafe fn abs_f64(src: &[f64], dst: &mut [f64]) {
    assert!(src.len() == dst.len(), "slice length mismatch");
    // SAFETY: Caller guaranteed AVX-512F+DQ+VL; FP-domain `VANDNPD` clears bit 63 identically.
    unsafe {
        if should_stream_bytes(core::mem::size_of_val(dst)) {
            abs_f64_stream(src, dst);
        } else {
            let sign_mask = _mm512_set1_pd(-0.0);
            transform_f64_impl::<false>(src, dst, |x| _mm512_andnot_pd(sign_mask, x));
        }
    }
}

#[cold]
#[inline(never)]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
pub(crate) unsafe fn clamp_f64_stream(src: &[f64], dst: &mut [f64], lo: f64, hi: f64) {
    assert!(src.len() == dst.len(), "slice length mismatch");
    let vlo = _mm512_set1_pd(lo);
    let vhi = _mm512_set1_pd(hi);
    // SAFETY: Ordered comparisons leave NaN and `-0.0` untouched, matching `portable::clamp_f64`.
    unsafe {
        transform_f64_impl::<true>(src, dst, |x| {
            let lt = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(x, vlo);
            let gt = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(x, vhi);
            _mm512_mask_mov_pd(_mm512_mask_mov_pd(x, lt, vlo), gt, vhi)
        });
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
pub(crate) unsafe fn clamp_f64(src: &[f64], dst: &mut [f64], lo: f64, hi: f64) {
    assert!(src.len() == dst.len(), "slice length mismatch");
    // SAFETY: Ordered comparisons leave NaN and `-0.0` untouched, matching `portable::clamp_f64`.
    unsafe {
        if should_stream_bytes(core::mem::size_of_val(dst)) {
            clamp_f64_stream(src, dst, lo, hi);
        } else {
            let vlo = _mm512_set1_pd(lo);
            let vhi = _mm512_set1_pd(hi);
            transform_f64_impl::<false>(src, dst, |x| {
                let lt = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(x, vlo);
                let gt = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(x, vhi);
                _mm512_mask_mov_pd(_mm512_mask_mov_pd(x, lt, vlo), gt, vhi)
            });
        }
    }
}

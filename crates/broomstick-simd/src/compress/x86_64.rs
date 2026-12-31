//! `x86_64` AVX-512F and AVX2 SIMD compression kernels (4-wide lifting transforms,
//! vectorized XOR-delta, order-preserving bit maps, and SIMD ZFP/lossless wrappers)
//! matching [`super::portable`] bit-for-bit.
#![deny(unsafe_op_in_unsafe_fn)]

use core::arch::x86_64::*;

use broomstick_core::compress::{
    CompressError, CompressWorkspace, ErrorBound, LosslessPredictor, ZfpBlockCodec,
};

use super::portable;
use crate::{avx512, x86_64};

#[inline(always)]
fn has_avx2() -> bool {
    x86_64::has_avx2_fma()
}

#[inline(always)]
fn has_avx512f() -> bool {
    avx512::has_avx512f()
}

// ============================================================================
// AVX2 4-Wide Lifting & XOR / Order-Map Kernels
// ============================================================================

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn srai1_epi64_avx2(x: __m256i, sign_mask: __m256i) -> __m256i {
    // Exact arithmetic right shift by 1 for 4 x i64 without AVX-512VL:
    // `(x >> 1_logical) | (x & (1 << 63))`.
    _mm256_or_si256(_mm256_srli_epi64(x, 1), _mm256_and_si256(x, sign_mask))
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn fwd_lift_4_i64x4_avx2(
    x: &mut __m256i,
    y: &mut __m256i,
    z: &mut __m256i,
    w: &mut __m256i,
    sign_mask: __m256i,
) {
    // SAFETY: Caller verified AVX2 target feature.
    unsafe {
        *x = srai1_epi64_avx2(_mm256_add_epi64(*x, *w), sign_mask);
        *w = _mm256_sub_epi64(*w, *x);
        *z = srai1_epi64_avx2(_mm256_add_epi64(*z, *y), sign_mask);
        *y = _mm256_sub_epi64(*y, *z);
        *x = srai1_epi64_avx2(_mm256_add_epi64(*x, *z), sign_mask);
        *z = _mm256_sub_epi64(*z, *x);
        *w = srai1_epi64_avx2(_mm256_add_epi64(*w, *y), sign_mask);
        *y = _mm256_sub_epi64(*y, *w);
        *w = _mm256_add_epi64(*w, srai1_epi64_avx2(*y, sign_mask));
        *y = _mm256_sub_epi64(*y, srai1_epi64_avx2(*w, sign_mask));
    }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn inv_lift_4_i64x4_avx2(
    x: &mut __m256i,
    y: &mut __m256i,
    z: &mut __m256i,
    w: &mut __m256i,
    sign_mask: __m256i,
) {
    // SAFETY: Caller verified AVX2 target feature.
    unsafe {
        *y = _mm256_add_epi64(*y, srai1_epi64_avx2(*w, sign_mask));
        *w = _mm256_sub_epi64(*w, srai1_epi64_avx2(*y, sign_mask));
        *y = _mm256_add_epi64(*y, *w);
        *w = _mm256_sub_epi64(_mm256_slli_epi64(*w, 1), *y);
        *z = _mm256_add_epi64(*z, *x);
        *x = _mm256_sub_epi64(_mm256_slli_epi64(*x, 1), *z);
        *y = _mm256_add_epi64(*y, *z);
        *z = _mm256_sub_epi64(_mm256_slli_epi64(*z, 1), *y);
        *w = _mm256_add_epi64(*w, *x);
        *x = _mm256_sub_epi64(_mm256_slli_epi64(*x, 1), *w);
    }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn transpose_4x4_i64_avx2(
    r0: __m256i,
    r1: __m256i,
    r2: __m256i,
    r3: __m256i,
) -> (__m256i, __m256i, __m256i, __m256i) {
    let t0 = _mm256_unpacklo_epi64(r0, r1);
    let t1 = _mm256_unpackhi_epi64(r0, r1);
    let t2 = _mm256_unpacklo_epi64(r2, r3);
    let t3 = _mm256_unpackhi_epi64(r2, r3);

    let c0 = _mm256_permute2x128_si256(t0, t2, 0x20);
    let c1 = _mm256_permute2x128_si256(t1, t3, 0x20);
    let c2 = _mm256_permute2x128_si256(t0, t2, 0x31);
    let c3 = _mm256_permute2x128_si256(t1, t3, 0x31);

    (c0, c1, c2, c3)
}

#[target_feature(enable = "avx2")]
unsafe fn fwd_lift_4x4_i64_avx2(block: &mut [i64; 16]) {
    // SAFETY: Caller verified AVX2; `block` holds 16 contiguous `i64`s.
    unsafe {
        let ptr = block.as_mut_ptr().cast::<__m256i>();
        let sign_mask = _mm256_set1_epi64x(i64::MIN);

        let r0 = _mm256_loadu_si256(ptr);
        let r1 = _mm256_loadu_si256(ptr.add(1));
        let r2 = _mm256_loadu_si256(ptr.add(2));
        let r3 = _mm256_loadu_si256(ptr.add(3));

        let (mut c0, mut c1, mut c2, mut c3) = transpose_4x4_i64_avx2(r0, r1, r2, r3);
        fwd_lift_4_i64x4_avx2(&mut c0, &mut c1, &mut c2, &mut c3, sign_mask);

        let (mut nr0, mut nr1, mut nr2, mut nr3) = transpose_4x4_i64_avx2(c0, c1, c2, c3);
        fwd_lift_4_i64x4_avx2(&mut nr0, &mut nr1, &mut nr2, &mut nr3, sign_mask);

        _mm256_storeu_si256(ptr, nr0);
        _mm256_storeu_si256(ptr.add(1), nr1);
        _mm256_storeu_si256(ptr.add(2), nr2);
        _mm256_storeu_si256(ptr.add(3), nr3);
    }
}

#[target_feature(enable = "avx2")]
unsafe fn inv_lift_4x4_i64_avx2(block: &mut [i64; 16]) {
    // SAFETY: Caller verified AVX2; `block` holds 16 contiguous `i64`s.
    unsafe {
        let ptr = block.as_mut_ptr().cast::<__m256i>();
        let sign_mask = _mm256_set1_epi64x(i64::MIN);

        let mut r0 = _mm256_loadu_si256(ptr);
        let mut r1 = _mm256_loadu_si256(ptr.add(1));
        let mut r2 = _mm256_loadu_si256(ptr.add(2));
        let mut r3 = _mm256_loadu_si256(ptr.add(3));

        inv_lift_4_i64x4_avx2(&mut r0, &mut r1, &mut r2, &mut r3, sign_mask);

        let (mut c0, mut c1, mut c2, mut c3) = transpose_4x4_i64_avx2(r0, r1, r2, r3);
        inv_lift_4_i64x4_avx2(&mut c0, &mut c1, &mut c2, &mut c3, sign_mask);

        let (nr0, nr1, nr2, nr3) = transpose_4x4_i64_avx2(c0, c1, c2, c3);

        _mm256_storeu_si256(ptr, nr0);
        _mm256_storeu_si256(ptr.add(1), nr1);
        _mm256_storeu_si256(ptr.add(2), nr2);
        _mm256_storeu_si256(ptr.add(3), nr3);
    }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn fwd_lift_4_i32x4_sse(x: &mut __m128i, y: &mut __m128i, z: &mut __m128i, w: &mut __m128i) {
    *x = _mm_srai_epi32(_mm_add_epi32(*x, *w), 1);
    *w = _mm_sub_epi32(*w, *x);
    *z = _mm_srai_epi32(_mm_add_epi32(*z, *y), 1);
    *y = _mm_sub_epi32(*y, *z);
    *x = _mm_srai_epi32(_mm_add_epi32(*x, *z), 1);
    *z = _mm_sub_epi32(*z, *x);
    *w = _mm_srai_epi32(_mm_add_epi32(*w, *y), 1);
    *y = _mm_sub_epi32(*y, *w);
    *w = _mm_add_epi32(*w, _mm_srai_epi32(*y, 1));
    *y = _mm_sub_epi32(*y, _mm_srai_epi32(*w, 1));
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn inv_lift_4_i32x4_sse(x: &mut __m128i, y: &mut __m128i, z: &mut __m128i, w: &mut __m128i) {
    *y = _mm_add_epi32(*y, _mm_srai_epi32(*w, 1));
    *w = _mm_sub_epi32(*w, _mm_srai_epi32(*y, 1));
    *y = _mm_add_epi32(*y, *w);
    *w = _mm_sub_epi32(_mm_slli_epi32(*w, 1), *y);
    *z = _mm_add_epi32(*z, *x);
    *x = _mm_sub_epi32(_mm_slli_epi32(*x, 1), *z);
    *y = _mm_add_epi32(*y, *z);
    *z = _mm_sub_epi32(_mm_slli_epi32(*z, 1), *y);
    *w = _mm_add_epi32(*w, *x);
    *x = _mm_sub_epi32(_mm_slli_epi32(*x, 1), *w);
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn transpose_4x4_i32_sse(
    r0: __m128i,
    r1: __m128i,
    r2: __m128i,
    r3: __m128i,
) -> (__m128i, __m128i, __m128i, __m128i) {
    let t0 = _mm_unpacklo_epi32(r0, r1);
    let t1 = _mm_unpackhi_epi32(r0, r1);
    let t2 = _mm_unpacklo_epi32(r2, r3);
    let t3 = _mm_unpackhi_epi32(r2, r3);

    (
        _mm_unpacklo_epi64(t0, t2),
        _mm_unpackhi_epi64(t0, t2),
        _mm_unpacklo_epi64(t1, t3),
        _mm_unpackhi_epi64(t1, t3),
    )
}

#[target_feature(enable = "avx2")]
unsafe fn fwd_lift_4x4_i32_avx2(block: &mut [i32; 16]) {
    // SAFETY: Caller verified AVX2; `block` holds 16 contiguous `i32`s.
    unsafe {
        let ptr = block.as_mut_ptr().cast::<__m128i>();
        let r0 = _mm_loadu_si128(ptr);
        let r1 = _mm_loadu_si128(ptr.add(1));
        let r2 = _mm_loadu_si128(ptr.add(2));
        let r3 = _mm_loadu_si128(ptr.add(3));

        let (mut c0, mut c1, mut c2, mut c3) = transpose_4x4_i32_sse(r0, r1, r2, r3);
        fwd_lift_4_i32x4_sse(&mut c0, &mut c1, &mut c2, &mut c3);

        let (mut nr0, mut nr1, mut nr2, mut nr3) = transpose_4x4_i32_sse(c0, c1, c2, c3);
        fwd_lift_4_i32x4_sse(&mut nr0, &mut nr1, &mut nr2, &mut nr3);

        _mm_storeu_si128(ptr, nr0);
        _mm_storeu_si128(ptr.add(1), nr1);
        _mm_storeu_si128(ptr.add(2), nr2);
        _mm_storeu_si128(ptr.add(3), nr3);
    }
}

#[target_feature(enable = "avx2")]
unsafe fn inv_lift_4x4_i32_avx2(block: &mut [i32; 16]) {
    // SAFETY: Caller verified AVX2; `block` holds 16 contiguous `i32`s.
    unsafe {
        let ptr = block.as_mut_ptr().cast::<__m128i>();
        let mut r0 = _mm_loadu_si128(ptr);
        let mut r1 = _mm_loadu_si128(ptr.add(1));
        let mut r2 = _mm_loadu_si128(ptr.add(2));
        let mut r3 = _mm_loadu_si128(ptr.add(3));

        inv_lift_4_i32x4_sse(&mut r0, &mut r1, &mut r2, &mut r3);

        let (mut c0, mut c1, mut c2, mut c3) = transpose_4x4_i32_sse(r0, r1, r2, r3);
        inv_lift_4_i32x4_sse(&mut c0, &mut c1, &mut c2, &mut c3);

        let (nr0, nr1, nr2, nr3) = transpose_4x4_i32_sse(c0, c1, c2, c3);

        _mm_storeu_si128(ptr, nr0);
        _mm_storeu_si128(ptr.add(1), nr1);
        _mm_storeu_si128(ptr.add(2), nr2);
        _mm_storeu_si128(ptr.add(3), nr3);
    }
}

#[target_feature(enable = "avx2")]
unsafe fn fwd_lift_4_i64_batch_avx2(blocks: &mut [[i64; 4]]) {
    let (quads, rem) = blocks.as_chunks_mut::<4>();

    // SAFETY: Caller verified AVX2; each quad holds 4 blocks of 4 `i64`s.
    unsafe {
        let sign_mask = _mm256_set1_epi64x(i64::MIN);

        for quad in quads {
            let p0 = quad[0].as_mut_ptr().cast::<__m256i>();
            let p1 = quad[1].as_mut_ptr().cast::<__m256i>();
            let p2 = quad[2].as_mut_ptr().cast::<__m256i>();
            let p3 = quad[3].as_mut_ptr().cast::<__m256i>();

            let (mut x, mut y, mut z, mut w) = transpose_4x4_i64_avx2(
                _mm256_loadu_si256(p0),
                _mm256_loadu_si256(p1),
                _mm256_loadu_si256(p2),
                _mm256_loadu_si256(p3),
            );
            fwd_lift_4_i64x4_avx2(&mut x, &mut y, &mut z, &mut w, sign_mask);
            let (o0, o1, o2, o3) = transpose_4x4_i64_avx2(x, y, z, w);

            _mm256_storeu_si256(p0, o0);
            _mm256_storeu_si256(p1, o1);
            _mm256_storeu_si256(p2, o2);
            _mm256_storeu_si256(p3, o3);
        }
    }

    portable::fwd_lift_4_i64_batch(rem);
}

#[target_feature(enable = "avx2")]
unsafe fn inv_lift_4_i64_batch_avx2(blocks: &mut [[i64; 4]]) {
    let (quads, rem) = blocks.as_chunks_mut::<4>();

    // SAFETY: Caller verified AVX2; each quad holds 4 blocks of 4 `i64`s.
    unsafe {
        let sign_mask = _mm256_set1_epi64x(i64::MIN);

        for quad in quads {
            let p0 = quad[0].as_mut_ptr().cast::<__m256i>();
            let p1 = quad[1].as_mut_ptr().cast::<__m256i>();
            let p2 = quad[2].as_mut_ptr().cast::<__m256i>();
            let p3 = quad[3].as_mut_ptr().cast::<__m256i>();

            let (mut x, mut y, mut z, mut w) = transpose_4x4_i64_avx2(
                _mm256_loadu_si256(p0),
                _mm256_loadu_si256(p1),
                _mm256_loadu_si256(p2),
                _mm256_loadu_si256(p3),
            );
            inv_lift_4_i64x4_avx2(&mut x, &mut y, &mut z, &mut w, sign_mask);
            let (o0, o1, o2, o3) = transpose_4x4_i64_avx2(x, y, z, w);

            _mm256_storeu_si256(p0, o0);
            _mm256_storeu_si256(p1, o1);
            _mm256_storeu_si256(p2, o2);
            _mm256_storeu_si256(p3, o3);
        }
    }

    portable::inv_lift_4_i64_batch(rem);
}

// ============================================================================
// AVX-512F 8-Wide `i64` Lifting Batch Kernel (Native `_mm512_srai_epi64`)
// ============================================================================

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn fwd_lift_4_i64x8_avx512(
    x: &mut __m512i,
    y: &mut __m512i,
    z: &mut __m512i,
    w: &mut __m512i,
) {
    *x = _mm512_srai_epi64(_mm512_add_epi64(*x, *w), 1);
    *w = _mm512_sub_epi64(*w, *x);
    *z = _mm512_srai_epi64(_mm512_add_epi64(*z, *y), 1);
    *y = _mm512_sub_epi64(*y, *z);
    *x = _mm512_srai_epi64(_mm512_add_epi64(*x, *z), 1);
    *z = _mm512_sub_epi64(*z, *x);
    *w = _mm512_srai_epi64(_mm512_add_epi64(*w, *y), 1);
    *y = _mm512_sub_epi64(*y, *w);
    *w = _mm512_add_epi64(*w, _mm512_srai_epi64(*y, 1));
    *y = _mm512_sub_epi64(*y, _mm512_srai_epi64(*w, 1));
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn inv_lift_4_i64x8_avx512(
    x: &mut __m512i,
    y: &mut __m512i,
    z: &mut __m512i,
    w: &mut __m512i,
) {
    *y = _mm512_add_epi64(*y, _mm512_srai_epi64(*w, 1));
    *w = _mm512_sub_epi64(*w, _mm512_srai_epi64(*y, 1));
    *y = _mm512_add_epi64(*y, *w);
    *w = _mm512_sub_epi64(_mm512_slli_epi64(*w, 1), *y);
    *z = _mm512_add_epi64(*z, *x);
    *x = _mm512_sub_epi64(_mm512_slli_epi64(*x, 1), *z);
    *y = _mm512_add_epi64(*y, *z);
    *z = _mm512_sub_epi64(_mm512_slli_epi64(*z, 1), *y);
    *w = _mm512_add_epi64(*w, *x);
    *x = _mm512_sub_epi64(_mm512_slli_epi64(*x, 1), *w);
}

#[target_feature(enable = "avx512f")]
unsafe fn fwd_lift_4_i64_batch_avx512(blocks: &mut [[i64; 4]]) {
    let (octs, rem) = blocks.as_chunks_mut::<8>();

    // SAFETY: Caller verified AVX-512F; each oct holds 8 blocks of 4 `i64`s.
    unsafe {
        let mut xs = [0_i64; 8];
        let mut ys = [0_i64; 8];
        let mut zs = [0_i64; 8];
        let mut ws = [0_i64; 8];

        for oct in octs {
            for k in 0..8 {
                xs[k] = oct[k][0];
                ys[k] = oct[k][1];
                zs[k] = oct[k][2];
                ws[k] = oct[k][3];
            }

            let mut vx = _mm512_loadu_si512(xs.as_ptr().cast());
            let mut vy = _mm512_loadu_si512(ys.as_ptr().cast());
            let mut vz = _mm512_loadu_si512(zs.as_ptr().cast());
            let mut vw = _mm512_loadu_si512(ws.as_ptr().cast());

            fwd_lift_4_i64x8_avx512(&mut vx, &mut vy, &mut vz, &mut vw);

            _mm512_storeu_si512(xs.as_mut_ptr().cast(), vx);
            _mm512_storeu_si512(ys.as_mut_ptr().cast(), vy);
            _mm512_storeu_si512(zs.as_mut_ptr().cast(), vz);
            _mm512_storeu_si512(ws.as_mut_ptr().cast(), vw);

            for k in 0..8 {
                oct[k] = [xs[k], ys[k], zs[k], ws[k]];
            }
        }
    }

    // SAFETY: AVX-512F dispatch implies AVX2 via `avx512::has_avx512f()`.
    unsafe { fwd_lift_4_i64_batch_avx2(rem) };
}

#[target_feature(enable = "avx512f")]
unsafe fn inv_lift_4_i64_batch_avx512(blocks: &mut [[i64; 4]]) {
    let (octs, rem) = blocks.as_chunks_mut::<8>();

    // SAFETY: Caller verified AVX-512F; each oct holds 8 blocks of 4 `i64`s.
    unsafe {
        let mut xs = [0_i64; 8];
        let mut ys = [0_i64; 8];
        let mut zs = [0_i64; 8];
        let mut ws = [0_i64; 8];

        for oct in octs {
            for k in 0..8 {
                xs[k] = oct[k][0];
                ys[k] = oct[k][1];
                zs[k] = oct[k][2];
                ws[k] = oct[k][3];
            }

            let mut vx = _mm512_loadu_si512(xs.as_ptr().cast());
            let mut vy = _mm512_loadu_si512(ys.as_ptr().cast());
            let mut vz = _mm512_loadu_si512(zs.as_ptr().cast());
            let mut vw = _mm512_loadu_si512(ws.as_ptr().cast());

            inv_lift_4_i64x8_avx512(&mut vx, &mut vy, &mut vz, &mut vw);

            _mm512_storeu_si512(xs.as_mut_ptr().cast(), vx);
            _mm512_storeu_si512(ys.as_mut_ptr().cast(), vy);
            _mm512_storeu_si512(zs.as_mut_ptr().cast(), vz);
            _mm512_storeu_si512(ws.as_mut_ptr().cast(), vw);

            for k in 0..8 {
                oct[k] = [xs[k], ys[k], zs[k], ws[k]];
            }
        }
    }

    // SAFETY: AVX-512F dispatch implies AVX2 via `avx512::has_avx512f()`.
    unsafe { inv_lift_4_i64_batch_avx2(rem) };
}

#[target_feature(enable = "avx2")]
unsafe fn xor_delta_encode_u64_avx2(src: &[u64], dst: &mut [u64], init: u64) {
    assert_eq!(src.len(), dst.len());

    let (sc, sr) = src.as_chunks::<4>();
    let (dc, dr) = dst.as_chunks_mut::<4>();
    let mut prev = init;

    // SAFETY: Caller verified AVX2; each chunk holds 4 `u64`s.
    unsafe {
        for (s, d) in sc.iter().zip(dc.iter_mut()) {
            let v = _mm256_loadu_si256(s.as_ptr().cast());
            let shifted = _mm256_set_epi64x(s[2] as i64, s[1] as i64, s[0] as i64, prev as i64);
            let out = _mm256_xor_si256(v, shifted);
            _mm256_storeu_si256(d.as_mut_ptr().cast(), out);
            prev = s[3];
        }
    }

    portable::xor_delta_encode_u64(sr, dr, prev);
}

#[target_feature(enable = "avx2")]
unsafe fn order_map_f64_slice_avx2(src: &[f64], dst: &mut [u64]) {
    assert_eq!(src.len(), dst.len());

    let (sc, sr) = src.as_chunks::<4>();
    let (dc, dr) = dst.as_chunks_mut::<4>();

    // SAFETY: Caller verified AVX2; each chunk holds 4 elements.
    unsafe {
        let sign = _mm256_set1_epi64x(i64::MIN);
        let zero = _mm256_setzero_si256();

        for (s, d) in sc.iter().zip(dc.iter_mut()) {
            let bits = _mm256_loadu_si256(s.as_ptr().cast());
            let mask = _mm256_cmpgt_epi64(zero, bits);
            let mapped = _mm256_xor_si256(bits, _mm256_or_si256(mask, sign));
            _mm256_storeu_si256(d.as_mut_ptr().cast(), mapped);
        }
    }

    portable::order_map_f64_slice(sr, dr);
}

#[target_feature(enable = "avx2")]
unsafe fn order_unmap_f64_slice_avx2(src: &[u64], dst: &mut [f64]) {
    assert_eq!(src.len(), dst.len());

    let (sc, sr) = src.as_chunks::<4>();
    let (dc, dr) = dst.as_chunks_mut::<4>();

    // SAFETY: Caller verified AVX2; each chunk holds 4 elements.
    unsafe {
        let sign = _mm256_set1_epi64x(i64::MIN);
        let zero = _mm256_setzero_si256();

        for (s, d) in sc.iter().zip(dc.iter_mut()) {
            let ord = _mm256_loadu_si256(s.as_ptr().cast());
            // Top bit == 0 iff `ord >= 0` as signed i64 -> flip all bits; else flip only sign bit.
            let neg_mask = _mm256_cmpgt_epi64(zero, ord);
            let mask = _mm256_andnot_si256(neg_mask, _mm256_set1_epi64x(-1));
            let bits = _mm256_xor_si256(ord, _mm256_or_si256(mask, sign));
            _mm256_storeu_si256(d.as_mut_ptr().cast(), bits);
        }
    }

    portable::order_unmap_f64_slice(sr, dr);
}

// ============================================================================
// Runtime-Dispatched Crate Entry Points
// ============================================================================

#[inline]
pub(crate) fn fwd_lift_4_i64_batch(blocks: &mut [[i64; 4]]) {
    if has_avx512f() {
        // SAFETY: `has_avx512f()` verified AVX-512F and AVX2 support.
        unsafe { fwd_lift_4_i64_batch_avx512(blocks) }
    } else if has_avx2() {
        // SAFETY: `has_avx2()` verified AVX2 support.
        unsafe { fwd_lift_4_i64_batch_avx2(blocks) }
    } else {
        portable::fwd_lift_4_i64_batch(blocks)
    }
}

#[inline]
pub(crate) fn inv_lift_4_i64_batch(blocks: &mut [[i64; 4]]) {
    if has_avx512f() {
        // SAFETY: `has_avx512f()` verified AVX-512F and AVX2 support.
        unsafe { inv_lift_4_i64_batch_avx512(blocks) }
    } else if has_avx2() {
        // SAFETY: `has_avx2()` verified AVX2 support.
        unsafe { inv_lift_4_i64_batch_avx2(blocks) }
    } else {
        portable::inv_lift_4_i64_batch(blocks)
    }
}

#[inline]
pub(crate) fn fwd_lift_4x4_i64(block: &mut [i64; 16]) {
    if has_avx2() {
        // SAFETY: `has_avx2()` verified AVX2 support.
        unsafe { fwd_lift_4x4_i64_avx2(block) }
    } else {
        portable::fwd_lift_4x4_i64(block)
    }
}

#[inline]
pub(crate) fn inv_lift_4x4_i64(block: &mut [i64; 16]) {
    if has_avx2() {
        // SAFETY: `has_avx2()` verified AVX2 support.
        unsafe { inv_lift_4x4_i64_avx2(block) }
    } else {
        portable::inv_lift_4x4_i64(block)
    }
}

#[inline]
pub(crate) fn fwd_lift_4x4_i64_batch(blocks: &mut [[i64; 16]]) {
    if has_avx2() {
        for b in blocks {
            // SAFETY: `has_avx2()` verified AVX2 support.
            unsafe { fwd_lift_4x4_i64_avx2(b) };
        }
    } else {
        portable::fwd_lift_4x4_i64_batch(blocks);
    }
}

#[inline]
pub(crate) fn inv_lift_4x4_i64_batch(blocks: &mut [[i64; 16]]) {
    if has_avx2() {
        for b in blocks {
            // SAFETY: `has_avx2()` verified AVX2 support.
            unsafe { inv_lift_4x4_i64_avx2(b) };
        }
    } else {
        portable::inv_lift_4x4_i64_batch(blocks);
    }
}

#[inline]
pub(crate) fn fwd_lift_4_i32_batch(blocks: &mut [[i32; 4]]) {
    portable::fwd_lift_4_i32_batch(blocks);
}

#[inline]
pub(crate) fn inv_lift_4_i32_batch(blocks: &mut [[i32; 4]]) {
    portable::inv_lift_4_i32_batch(blocks);
}

#[inline]
pub(crate) fn fwd_lift_4x4_i32(block: &mut [i32; 16]) {
    if has_avx2() {
        // SAFETY: `has_avx2()` verified AVX2 support.
        unsafe { fwd_lift_4x4_i32_avx2(block) }
    } else {
        portable::fwd_lift_4x4_i32(block)
    }
}

#[inline]
pub(crate) fn inv_lift_4x4_i32(block: &mut [i32; 16]) {
    if has_avx2() {
        // SAFETY: `has_avx2()` verified AVX2 support.
        unsafe { inv_lift_4x4_i32_avx2(block) }
    } else {
        portable::inv_lift_4x4_i32(block)
    }
}

#[inline]
pub(crate) fn fwd_lift_4x4_i32_batch(blocks: &mut [[i32; 16]]) {
    if has_avx2() {
        for b in blocks {
            // SAFETY: `has_avx2()` verified AVX2 support.
            unsafe { fwd_lift_4x4_i32_avx2(b) };
        }
    } else {
        portable::fwd_lift_4x4_i32_batch(blocks);
    }
}

#[inline]
pub(crate) fn inv_lift_4x4_i32_batch(blocks: &mut [[i32; 16]]) {
    if has_avx2() {
        for b in blocks {
            // SAFETY: `has_avx2()` verified AVX2 support.
            unsafe { inv_lift_4x4_i32_avx2(b) };
        }
    } else {
        portable::inv_lift_4x4_i32_batch(blocks);
    }
}

#[inline]
pub(crate) fn xor_delta_encode_u64(src: &[u64], dst: &mut [u64], init: u64) {
    if has_avx2() {
        // SAFETY: `has_avx2()` verified AVX2 support.
        unsafe { xor_delta_encode_u64_avx2(src, dst, init) }
    } else {
        portable::xor_delta_encode_u64(src, dst, init)
    }
}

#[inline]
pub(crate) fn xor_delta_decode_u64(src: &[u64], dst: &mut [u64], init: u64) {
    portable::xor_delta_decode_u64(src, dst, init);
}

#[inline]
pub(crate) fn xor_delta_encode_u32(src: &[u32], dst: &mut [u32], init: u32) {
    portable::xor_delta_encode_u32(src, dst, init);
}

#[inline]
pub(crate) fn xor_delta_decode_u32(src: &[u32], dst: &mut [u32], init: u32) {
    portable::xor_delta_decode_u32(src, dst, init);
}

#[inline]
pub(crate) fn order_map_f64_slice(src: &[f64], dst: &mut [u64]) {
    if has_avx2() {
        // SAFETY: `has_avx2()` verified AVX2 support.
        unsafe { order_map_f64_slice_avx2(src, dst) }
    } else {
        portable::order_map_f64_slice(src, dst)
    }
}

#[inline]
pub(crate) fn order_unmap_f64_slice(src: &[u64], dst: &mut [f64]) {
    if has_avx2() {
        // SAFETY: `has_avx2()` verified AVX2 support.
        unsafe { order_unmap_f64_slice_avx2(src, dst) }
    } else {
        portable::order_unmap_f64_slice(src, dst)
    }
}

#[inline]
pub(crate) fn order_map_f32_slice(src: &[f32], dst: &mut [u32]) {
    portable::order_map_f32_slice(src, dst);
}

#[inline]
pub(crate) fn order_unmap_f32_slice(src: &[u32], dst: &mut [f32]) {
    portable::order_unmap_f32_slice(src, dst);
}

#[inline]
pub(crate) fn zfp_compress_f64_into(
    bound: ErrorBound,
    src: &[f64],
    dst: &mut [u8],
    _ws: &mut CompressWorkspace,
) -> Result<usize, CompressError> {
    ZfpBlockCodec::new(bound)?.compress_f64_with_lift(src, dst, fwd_lift_4x4_i64)
}

#[inline]
pub(crate) fn zfp_decompress_f64_into(
    src: &[u8],
    dst: &mut [f64],
    _ws: &mut CompressWorkspace,
) -> Result<usize, CompressError> {
    ZfpBlockCodec::decompress_f64_with_lift(src, dst, inv_lift_4x4_i64)
}

#[inline]
pub(crate) fn zfp_compress_f32_into(
    bound: ErrorBound,
    src: &[f32],
    dst: &mut [u8],
    _ws: &mut CompressWorkspace,
) -> Result<usize, CompressError> {
    ZfpBlockCodec::new(bound)?.compress_f32_with_lift(src, dst, fwd_lift_4x4_i32)
}

#[inline]
pub(crate) fn zfp_decompress_f32_into(
    src: &[u8],
    dst: &mut [f32],
    _ws: &mut CompressWorkspace,
) -> Result<usize, CompressError> {
    ZfpBlockCodec::decompress_f32_with_lift(src, dst, inv_lift_4x4_i32)
}

#[inline]
pub(crate) fn zfp_compress_2d_f64_into(
    bound: ErrorBound,
    src: &[f64],
    nx: usize,
    ny: usize,
    dst: &mut [u8],
    _ws: &mut CompressWorkspace,
) -> Result<usize, CompressError> {
    ZfpBlockCodec::new(bound)?.compress_2d_f64_with_lift(src, nx, ny, dst, fwd_lift_4x4_i64)
}

#[inline]
pub(crate) fn zfp_decompress_2d_f64_into(
    src: &[u8],
    dst: &mut [f64],
    _ws: &mut CompressWorkspace,
) -> Result<(usize, usize), CompressError> {
    ZfpBlockCodec::decompress_2d_f64_with_lift(src, dst, inv_lift_4x4_i64)
}

#[inline]
pub(crate) fn lossless_compress_f64_into(
    predictor: LosslessPredictor,
    src: &[f64],
    dst: &mut [u8],
    ws: &mut CompressWorkspace,
) -> Result<usize, CompressError> {
    portable::lossless_compress_f64_into(predictor, src, dst, ws)
}

#[inline]
pub(crate) fn lossless_decompress_f64_into(
    src: &[u8],
    dst: &mut [f64],
    ws: &mut CompressWorkspace,
) -> Result<usize, CompressError> {
    portable::lossless_decompress_f64_into(src, dst, ws)
}

#[inline]
pub(crate) fn lossless_compress_f32_into(
    predictor: LosslessPredictor,
    src: &[f32],
    dst: &mut [u8],
    ws: &mut CompressWorkspace,
) -> Result<usize, CompressError> {
    portable::lossless_compress_f32_into(predictor, src, dst, ws)
}

#[inline]
pub(crate) fn lossless_decompress_f32_into(
    src: &[u8],
    dst: &mut [f32],
    ws: &mut CompressWorkspace,
) -> Result<usize, CompressError> {
    portable::lossless_decompress_f32_into(src, dst, ws)
}

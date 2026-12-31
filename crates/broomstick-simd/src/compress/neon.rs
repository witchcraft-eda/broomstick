//! `aarch64` ARM NEON SIMD compression kernels: 4-wide lifting transforms,
//! vectorized XOR-delta / order-map codecs, and fused `4 × 4` ZFP & lossless
//! floating-point block encoders/decoders matching [`super::portable`] bit-for-bit.
#![deny(unsafe_op_in_unsafe_fn)]

use core::arch::aarch64::*;

use broomstick_core::compress::wire::{
    BitReader, compute_k_min_f64, pack_16_u32, pack_16_u64, read_zfp_header, unpack_16_u32,
    unpack_16_u64, write_zfp_header,
};
use broomstick_core::compress::{
    CompressError, CompressWorkspace, ErrorBound, LOSSLESS_HEADER_1D_LEN, LOSSLESS_MAGIC,
    LosslessFloatCodec, LosslessPredictor, ZFP_HEADER_LEN, ZfpBlockCodec, decode_negabinary_u64,
    order_map_f32, order_map_f64, zigzag_decode_u32, zigzag_decode_u64,
};

use super::portable;

const NBMASK_64: u64 = 0xAAAA_AAAA_AAAA_AAAA;
const Q_F64: i32 = 59;
const MAX_K_F64: u32 = 62;

const TAG_ALL_POS_ZERO: u64 = 0;
const TAG_ZFP: u64 = 1;
const TAG_SPECIAL: u64 = 2;
const TAG_RAW: u64 = 3;
const SPECIAL_ALL_NEG_ZERO: u64 = 0;

const BANDS_2D: [(usize, usize); 6] = [(0, 1), (1, 3), (3, 6), (6, 10), (10, 13), (13, 16)];
const ORDER_2D: [usize; 16] = [0, 1, 4, 2, 5, 8, 3, 6, 9, 12, 7, 10, 13, 11, 14, 15];

const STEP_NEG_F64: f64 = f64::from_bits(((-512 + 1023) as u64) << 52);

const MODE_REPEAT: u16 = 0;
const MODE_XOR_TZ: u16 = 1;
const MODE_DELTA1_TZ: u16 = 2;
const MODE_DELTA2: u16 = 3;
const MODE_DELTA3: u16 = 4;
const MODE_RAW: u16 = 6;

// ============================================================================
// Core NEON 4-Point Vectorized Lifting Macros & Primitives
// ============================================================================

#[inline(always)]
unsafe fn fwd_lift_4_s64x2(
    x: &mut int64x2_t,
    y: &mut int64x2_t,
    z: &mut int64x2_t,
    w: &mut int64x2_t,
) {
    // SAFETY: Caller guarantees AArch64 NEON is available.
    unsafe {
        *x = vshrq_n_s64(vaddq_s64(*x, *w), 1);
        *w = vsubq_s64(*w, *x);
        *z = vshrq_n_s64(vaddq_s64(*z, *y), 1);
        *y = vsubq_s64(*y, *z);
        *x = vshrq_n_s64(vaddq_s64(*x, *z), 1);
        *z = vsubq_s64(*z, *x);
        *w = vshrq_n_s64(vaddq_s64(*w, *y), 1);
        *y = vsubq_s64(*y, *w);
        *w = vaddq_s64(*w, vshrq_n_s64(*y, 1));
        *y = vsubq_s64(*y, vshrq_n_s64(*w, 1));
    }
}

#[inline(always)]
unsafe fn inv_lift_4_s64x2(
    x: &mut int64x2_t,
    y: &mut int64x2_t,
    z: &mut int64x2_t,
    w: &mut int64x2_t,
) {
    // SAFETY: Caller guarantees AArch64 NEON is available.
    unsafe {
        *y = vaddq_s64(*y, vshrq_n_s64(*w, 1));
        *w = vsubq_s64(*w, vshrq_n_s64(*y, 1));
        *y = vaddq_s64(*y, *w);
        *w = vsubq_s64(vshlq_n_s64(*w, 1), *y);
        *z = vaddq_s64(*z, *x);
        *x = vsubq_s64(vshlq_n_s64(*x, 1), *z);
        *y = vaddq_s64(*y, *z);
        *z = vsubq_s64(vshlq_n_s64(*z, 1), *y);
        *w = vaddq_s64(*w, *x);
        *x = vsubq_s64(vshlq_n_s64(*x, 1), *w);
    }
}

#[inline(always)]
unsafe fn fwd_lift_4_s32x4(
    x: &mut int32x4_t,
    y: &mut int32x4_t,
    z: &mut int32x4_t,
    w: &mut int32x4_t,
) {
    // SAFETY: Caller guarantees AArch64 NEON is available.
    unsafe {
        *x = vshrq_n_s32(vaddq_s32(*x, *w), 1);
        *w = vsubq_s32(*w, *x);
        *z = vshrq_n_s32(vaddq_s32(*z, *y), 1);
        *y = vsubq_s32(*y, *z);
        *x = vshrq_n_s32(vaddq_s32(*x, *z), 1);
        *z = vsubq_s32(*z, *x);
        *w = vshrq_n_s32(vaddq_s32(*w, *y), 1);
        *y = vsubq_s32(*y, *w);
        *w = vaddq_s32(*w, vshrq_n_s32(*y, 1));
        *y = vsubq_s32(*y, vshrq_n_s32(*w, 1));
    }
}

#[inline(always)]
unsafe fn inv_lift_4_s32x4(
    x: &mut int32x4_t,
    y: &mut int32x4_t,
    z: &mut int32x4_t,
    w: &mut int32x4_t,
) {
    // SAFETY: Caller guarantees AArch64 NEON is available.
    unsafe {
        *y = vaddq_s32(*y, vshrq_n_s32(*w, 1));
        *w = vsubq_s32(*w, vshrq_n_s32(*y, 1));
        *y = vaddq_s32(*y, *w);
        *w = vsubq_s32(vshlq_n_s32(*w, 1), *y);
        *z = vaddq_s32(*z, *x);
        *x = vsubq_s32(vshlq_n_s32(*x, 1), *z);
        *y = vaddq_s32(*y, *z);
        *z = vsubq_s32(vshlq_n_s32(*z, 1), *y);
        *w = vaddq_s32(*w, *x);
        *x = vsubq_s32(vshlq_n_s32(*x, 1), *w);
    }
}

type Row64 = (int64x2_t, int64x2_t);

/// Transpose a 4×4 matrix of `i64` stored as 4 rows of `(lo, hi)` `int64x2_t` pairs.
#[inline(always)]
unsafe fn transpose_4x4_s64(
    r0: Row64,
    r1: Row64,
    r2: Row64,
    r3: Row64,
) -> (Row64, Row64, Row64, Row64) {
    // SAFETY: Caller guarantees AArch64 NEON is available.
    unsafe {
        let c0_lo = vtrn1q_s64(r0.0, r1.0);
        let c1_lo = vtrn2q_s64(r0.0, r1.0);
        let c0_hi = vtrn1q_s64(r2.0, r3.0);
        let c1_hi = vtrn2q_s64(r2.0, r3.0);

        let c2_lo = vtrn1q_s64(r0.1, r1.1);
        let c3_lo = vtrn2q_s64(r0.1, r1.1);
        let c2_hi = vtrn1q_s64(r2.1, r3.1);
        let c3_hi = vtrn2q_s64(r2.1, r3.1);

        (
            (c0_lo, c0_hi),
            (c1_lo, c1_hi),
            (c2_lo, c2_hi),
            (c3_lo, c3_hi),
        )
    }
}

/// Transpose a 4×4 matrix of `i32` stored as 4 `int32x4_t` rows.
#[inline(always)]
unsafe fn transpose_4x4_s32(
    r0: int32x4_t,
    r1: int32x4_t,
    r2: int32x4_t,
    r3: int32x4_t,
) -> (int32x4_t, int32x4_t, int32x4_t, int32x4_t) {
    // SAFETY: Caller guarantees AArch64 NEON is available.
    unsafe {
        let t0 = vtrn1q_s32(r0, r1);
        let t1 = vtrn2q_s32(r0, r1);
        let t2 = vtrn1q_s32(r2, r3);
        let t3 = vtrn2q_s32(r2, r3);

        let c0 = vreinterpretq_s32_s64(vtrn1q_s64(
            vreinterpretq_s64_s32(t0),
            vreinterpretq_s64_s32(t2),
        ));
        let c2 = vreinterpretq_s32_s64(vtrn2q_s64(
            vreinterpretq_s64_s32(t0),
            vreinterpretq_s64_s32(t2),
        ));
        let c1 = vreinterpretq_s32_s64(vtrn1q_s64(
            vreinterpretq_s64_s32(t1),
            vreinterpretq_s64_s32(t3),
        ));
        let c3 = vreinterpretq_s32_s64(vtrn2q_s64(
            vreinterpretq_s64_s32(t1),
            vreinterpretq_s64_s32(t3),
        ));

        (c0, c1, c2, c3)
    }
}

#[inline(always)]
pub(crate) fn fwd_lift_4x4_i64(block: &mut [i64; 16]) {
    // SAFETY: NEON is mandatory on AArch64 and `block` holds 16 contiguous `i64`s.
    unsafe {
        let ptr = block.as_mut_ptr();
        let r0 = (vld1q_s64(ptr), vld1q_s64(ptr.add(2)));
        let r1 = (vld1q_s64(ptr.add(4)), vld1q_s64(ptr.add(6)));
        let r2 = (vld1q_s64(ptr.add(8)), vld1q_s64(ptr.add(10)));
        let r3 = (vld1q_s64(ptr.add(12)), vld1q_s64(ptr.add(14)));

        let (mut c0, mut c1, mut c2, mut c3) = transpose_4x4_s64(r0, r1, r2, r3);
        fwd_lift_4_s64x2(&mut c0.0, &mut c1.0, &mut c2.0, &mut c3.0);
        fwd_lift_4_s64x2(&mut c0.1, &mut c1.1, &mut c2.1, &mut c3.1);

        let (mut nr0, mut nr1, mut nr2, mut nr3) = transpose_4x4_s64(c0, c1, c2, c3);
        fwd_lift_4_s64x2(&mut nr0.0, &mut nr1.0, &mut nr2.0, &mut nr3.0);
        fwd_lift_4_s64x2(&mut nr0.1, &mut nr1.1, &mut nr2.1, &mut nr3.1);

        vst1q_s64(ptr, nr0.0);
        vst1q_s64(ptr.add(2), nr0.1);
        vst1q_s64(ptr.add(4), nr1.0);
        vst1q_s64(ptr.add(6), nr1.1);
        vst1q_s64(ptr.add(8), nr2.0);
        vst1q_s64(ptr.add(10), nr2.1);
        vst1q_s64(ptr.add(12), nr3.0);
        vst1q_s64(ptr.add(14), nr3.1);
    }
}

#[inline(always)]
pub(crate) fn inv_lift_4x4_i64(block: &mut [i64; 16]) {
    // SAFETY: NEON is mandatory on AArch64 and `block` holds 16 contiguous `i64`s.
    unsafe {
        let ptr = block.as_mut_ptr();
        let mut r0 = (vld1q_s64(ptr), vld1q_s64(ptr.add(2)));
        let mut r1 = (vld1q_s64(ptr.add(4)), vld1q_s64(ptr.add(6)));
        let mut r2 = (vld1q_s64(ptr.add(8)), vld1q_s64(ptr.add(10)));
        let mut r3 = (vld1q_s64(ptr.add(12)), vld1q_s64(ptr.add(14)));

        inv_lift_4_s64x2(&mut r0.0, &mut r1.0, &mut r2.0, &mut r3.0);
        inv_lift_4_s64x2(&mut r0.1, &mut r1.1, &mut r2.1, &mut r3.1);

        let (mut c0, mut c1, mut c2, mut c3) = transpose_4x4_s64(r0, r1, r2, r3);
        inv_lift_4_s64x2(&mut c0.0, &mut c1.0, &mut c2.0, &mut c3.0);
        inv_lift_4_s64x2(&mut c0.1, &mut c1.1, &mut c2.1, &mut c3.1);

        let (nr0, nr1, nr2, nr3) = transpose_4x4_s64(c0, c1, c2, c3);

        vst1q_s64(ptr, nr0.0);
        vst1q_s64(ptr.add(2), nr0.1);
        vst1q_s64(ptr.add(4), nr1.0);
        vst1q_s64(ptr.add(6), nr1.1);
        vst1q_s64(ptr.add(8), nr2.0);
        vst1q_s64(ptr.add(10), nr2.1);
        vst1q_s64(ptr.add(12), nr3.0);
        vst1q_s64(ptr.add(14), nr3.1);
    }
}

#[inline(always)]
pub(crate) fn fwd_lift_4x4_i32(block: &mut [i32; 16]) {
    // SAFETY: NEON is mandatory on AArch64 and `block` holds 16 contiguous `i32`s.
    unsafe {
        let ptr = block.as_mut_ptr();
        let r0 = vld1q_s32(ptr);
        let r1 = vld1q_s32(ptr.add(4));
        let r2 = vld1q_s32(ptr.add(8));
        let r3 = vld1q_s32(ptr.add(12));

        let (mut c0, mut c1, mut c2, mut c3) = transpose_4x4_s32(r0, r1, r2, r3);
        fwd_lift_4_s32x4(&mut c0, &mut c1, &mut c2, &mut c3);

        let (mut nr0, mut nr1, mut nr2, mut nr3) = transpose_4x4_s32(c0, c1, c2, c3);
        fwd_lift_4_s32x4(&mut nr0, &mut nr1, &mut nr2, &mut nr3);

        vst1q_s32(ptr, nr0);
        vst1q_s32(ptr.add(4), nr1);
        vst1q_s32(ptr.add(8), nr2);
        vst1q_s32(ptr.add(12), nr3);
    }
}

#[inline(always)]
pub(crate) fn inv_lift_4x4_i32(block: &mut [i32; 16]) {
    // SAFETY: NEON is mandatory on AArch64 and `block` holds 16 contiguous `i32`s.
    unsafe {
        let ptr = block.as_mut_ptr();
        let mut r0 = vld1q_s32(ptr);
        let mut r1 = vld1q_s32(ptr.add(4));
        let mut r2 = vld1q_s32(ptr.add(8));
        let mut r3 = vld1q_s32(ptr.add(12));

        inv_lift_4_s32x4(&mut r0, &mut r1, &mut r2, &mut r3);

        let (mut c0, mut c1, mut c2, mut c3) = transpose_4x4_s32(r0, r1, r2, r3);
        inv_lift_4_s32x4(&mut c0, &mut c1, &mut c2, &mut c3);

        let (nr0, nr1, nr2, nr3) = transpose_4x4_s32(c0, c1, c2, c3);

        vst1q_s32(ptr, nr0);
        vst1q_s32(ptr.add(4), nr1);
        vst1q_s32(ptr.add(8), nr2);
        vst1q_s32(ptr.add(12), nr3);
    }
}

#[inline]
pub(crate) fn fwd_lift_4_i64_batch(blocks: &mut [[i64; 4]]) {
    let (pairs, rem) = blocks.as_chunks_mut::<2>();

    // SAFETY: NEON is mandatory on AArch64; each pair holds 8 contiguous `i64`s.
    unsafe {
        for pair in pairs {
            let p0 = pair[0].as_mut_ptr();
            let p1 = pair[1].as_mut_ptr();

            let a0 = vld1q_s64(p0);
            let a1 = vld1q_s64(p0.add(2));
            let b0 = vld1q_s64(p1);
            let b1 = vld1q_s64(p1.add(2));

            let mut x = vtrn1q_s64(a0, b0);
            let mut y = vtrn2q_s64(a0, b0);
            let mut z = vtrn1q_s64(a1, b1);
            let mut w = vtrn2q_s64(a1, b1);

            fwd_lift_4_s64x2(&mut x, &mut y, &mut z, &mut w);

            vst1q_s64(p0, vtrn1q_s64(x, y));
            vst1q_s64(p0.add(2), vtrn1q_s64(z, w));
            vst1q_s64(p1, vtrn2q_s64(x, y));
            vst1q_s64(p1.add(2), vtrn2q_s64(z, w));
        }
    }

    portable::fwd_lift_4_i64_batch(rem);
}

#[inline]
pub(crate) fn inv_lift_4_i64_batch(blocks: &mut [[i64; 4]]) {
    let (pairs, rem) = blocks.as_chunks_mut::<2>();

    // SAFETY: NEON is mandatory on AArch64; each pair holds 8 contiguous `i64`s.
    unsafe {
        for pair in pairs {
            let p0 = pair[0].as_mut_ptr();
            let p1 = pair[1].as_mut_ptr();

            let a0 = vld1q_s64(p0);
            let a1 = vld1q_s64(p0.add(2));
            let b0 = vld1q_s64(p1);
            let b1 = vld1q_s64(p1.add(2));

            let mut x = vtrn1q_s64(a0, b0);
            let mut y = vtrn2q_s64(a0, b0);
            let mut z = vtrn1q_s64(a1, b1);
            let mut w = vtrn2q_s64(a1, b1);

            inv_lift_4_s64x2(&mut x, &mut y, &mut z, &mut w);

            vst1q_s64(p0, vtrn1q_s64(x, y));
            vst1q_s64(p0.add(2), vtrn1q_s64(z, w));
            vst1q_s64(p1, vtrn2q_s64(x, y));
            vst1q_s64(p1.add(2), vtrn2q_s64(z, w));
        }
    }

    portable::inv_lift_4_i64_batch(rem);
}

#[inline]
pub(crate) fn fwd_lift_4_i32_batch(blocks: &mut [[i32; 4]]) {
    let (quads, rem) = blocks.as_chunks_mut::<4>();

    // SAFETY: NEON is mandatory on AArch64; each quad holds 16 contiguous `i32`s.
    unsafe {
        for quad in quads {
            let r0 = vld1q_s32(quad[0].as_ptr());
            let r1 = vld1q_s32(quad[1].as_ptr());
            let r2 = vld1q_s32(quad[2].as_ptr());
            let r3 = vld1q_s32(quad[3].as_ptr());

            let (mut x, mut y, mut z, mut w) = transpose_4x4_s32(r0, r1, r2, r3);
            fwd_lift_4_s32x4(&mut x, &mut y, &mut z, &mut w);
            let (o0, o1, o2, o3) = transpose_4x4_s32(x, y, z, w);

            vst1q_s32(quad[0].as_mut_ptr(), o0);
            vst1q_s32(quad[1].as_mut_ptr(), o1);
            vst1q_s32(quad[2].as_mut_ptr(), o2);
            vst1q_s32(quad[3].as_mut_ptr(), o3);
        }
    }

    portable::fwd_lift_4_i32_batch(rem);
}

#[inline]
pub(crate) fn inv_lift_4_i32_batch(blocks: &mut [[i32; 4]]) {
    let (quads, rem) = blocks.as_chunks_mut::<4>();

    // SAFETY: NEON is mandatory on AArch64; each quad holds 16 contiguous `i32`s.
    unsafe {
        for quad in quads {
            let r0 = vld1q_s32(quad[0].as_ptr());
            let r1 = vld1q_s32(quad[1].as_ptr());
            let r2 = vld1q_s32(quad[2].as_ptr());
            let r3 = vld1q_s32(quad[3].as_ptr());

            let (mut x, mut y, mut z, mut w) = transpose_4x4_s32(r0, r1, r2, r3);
            inv_lift_4_s32x4(&mut x, &mut y, &mut z, &mut w);
            let (o0, o1, o2, o3) = transpose_4x4_s32(x, y, z, w);

            vst1q_s32(quad[0].as_mut_ptr(), o0);
            vst1q_s32(quad[1].as_mut_ptr(), o1);
            vst1q_s32(quad[2].as_mut_ptr(), o2);
            vst1q_s32(quad[3].as_mut_ptr(), o3);
        }
    }

    portable::inv_lift_4_i32_batch(rem);
}

#[inline]
pub(crate) fn fwd_lift_4x4_i64_batch(blocks: &mut [[i64; 16]]) {
    for block in blocks {
        fwd_lift_4x4_i64(block);
    }
}

#[inline]
pub(crate) fn inv_lift_4x4_i64_batch(blocks: &mut [[i64; 16]]) {
    for block in blocks {
        inv_lift_4x4_i64(block);
    }
}

#[inline]
pub(crate) fn fwd_lift_4x4_i32_batch(blocks: &mut [[i32; 16]]) {
    for block in blocks {
        fwd_lift_4x4_i32(block);
    }
}

#[inline]
pub(crate) fn inv_lift_4x4_i32_batch(blocks: &mut [[i32; 16]]) {
    for block in blocks {
        inv_lift_4x4_i32(block);
    }
}

// ============================================================================
// Vectorized XOR-Delta & Order-Preserving Bit Map Kernels
// ============================================================================

#[inline]
pub(crate) fn xor_delta_encode_u64(src: &[u64], dst: &mut [u64], init: u64) {
    assert_eq!(src.len(), dst.len());

    let (src_chunks, src_rem) = src.as_chunks::<4>();
    let (dst_chunks, dst_rem) = dst.as_chunks_mut::<4>();
    let mut prev_scalar = init;

    // SAFETY: NEON is mandatory on AArch64; each chunk holds 4 contiguous `u64`s.
    unsafe {
        let mut prev_vec = vdupq_n_u64(init);

        for (sc, dc) in src_chunks.iter().zip(dst_chunks.iter_mut()) {
            let v0 = vld1q_u64(sc.as_ptr());
            let v1 = vld1q_u64(sc.as_ptr().add(2));

            let p0 = vextq_u64::<1>(prev_vec, v0);
            let p1 = vextq_u64::<1>(v0, v1);

            vst1q_u64(dc.as_mut_ptr(), veorq_u64(v0, p0));
            vst1q_u64(dc.as_mut_ptr().add(2), veorq_u64(v1, p1));

            prev_vec = v1;
            prev_scalar = sc[3];
        }
    }

    portable::xor_delta_encode_u64(src_rem, dst_rem, prev_scalar);
}

#[inline]
pub(crate) fn xor_delta_decode_u64(src: &[u64], dst: &mut [u64], init: u64) {
    assert_eq!(src.len(), dst.len());

    let (src_chunks, src_rem) = src.as_chunks::<4>();
    let (dst_chunks, dst_rem) = dst.as_chunks_mut::<4>();
    let mut acc = init;

    // SAFETY: NEON is mandatory on AArch64; each chunk holds 4 contiguous `u64`s.
    unsafe {
        let zero = vdupq_n_u64(0);

        for (sc, dc) in src_chunks.iter().zip(dst_chunks.iter_mut()) {
            let v0 = vld1q_u64(sc.as_ptr());
            let v1 = vld1q_u64(sc.as_ptr().add(2));

            // 2-lane prefix XOR within each vector, then propagate carry across vectors.
            let p0 = veorq_u64(v0, vextq_u64::<1>(zero, v0));
            let o0 = veorq_u64(p0, vdupq_n_u64(acc));
            let carry0 = vdupq_laneq_u64::<1>(o0);

            let p1 = veorq_u64(v1, vextq_u64::<1>(zero, v1));
            let o1 = veorq_u64(p1, carry0);

            vst1q_u64(dc.as_mut_ptr(), o0);
            vst1q_u64(dc.as_mut_ptr().add(2), o1);

            acc = vgetq_lane_u64::<1>(o1);
        }
    }

    portable::xor_delta_decode_u64(src_rem, dst_rem, acc);
}

#[inline]
pub(crate) fn xor_delta_encode_u32(src: &[u32], dst: &mut [u32], init: u32) {
    assert_eq!(src.len(), dst.len());

    let (src_chunks, src_rem) = src.as_chunks::<4>();
    let (dst_chunks, dst_rem) = dst.as_chunks_mut::<4>();
    let mut prev_scalar = init;

    // SAFETY: NEON is mandatory on AArch64; each chunk holds 4 contiguous `u32`s.
    unsafe {
        let mut prev_vec = vdupq_n_u32(init);

        for (sc, dc) in src_chunks.iter().zip(dst_chunks.iter_mut()) {
            let v = vld1q_u32(sc.as_ptr());
            let p = vextq_u32::<3>(prev_vec, v);
            vst1q_u32(dc.as_mut_ptr(), veorq_u32(v, p));
            prev_vec = v;
            prev_scalar = sc[3];
        }
    }

    portable::xor_delta_encode_u32(src_rem, dst_rem, prev_scalar);
}

#[inline]
pub(crate) fn xor_delta_decode_u32(src: &[u32], dst: &mut [u32], init: u32) {
    assert_eq!(src.len(), dst.len());

    let (src_chunks, src_rem) = src.as_chunks::<4>();
    let (dst_chunks, dst_rem) = dst.as_chunks_mut::<4>();
    let mut acc = init;

    // SAFETY: NEON is mandatory on AArch64; each chunk holds 4 contiguous `u32`s.
    unsafe {
        let zero = vdupq_n_u32(0);

        for (sc, dc) in src_chunks.iter().zip(dst_chunks.iter_mut()) {
            let v = vld1q_u32(sc.as_ptr());
            let t1 = veorq_u32(v, vextq_u32::<3>(zero, v));
            let t2 = veorq_u32(t1, vextq_u32::<2>(zero, t1));
            let o = veorq_u32(t2, vdupq_n_u32(acc));
            vst1q_u32(dc.as_mut_ptr(), o);
            acc = vgetq_lane_u32::<3>(o);
        }
    }

    portable::xor_delta_decode_u32(src_rem, dst_rem, acc);
}

#[inline(always)]
unsafe fn order_map_u64x2(bits: uint64x2_t, sign_bit: uint64x2_t) -> uint64x2_t {
    // SAFETY: Caller guarantees AArch64 NEON is available.
    unsafe {
        let mask = vreinterpretq_u64_s64(vshrq_n_s64(vreinterpretq_s64_u64(bits), 63));
        veorq_u64(bits, vorrq_u64(mask, sign_bit))
    }
}

#[inline(always)]
unsafe fn order_unmap_u64x2(ordered: uint64x2_t, sign_bit: uint64x2_t) -> uint64x2_t {
    // SAFETY: Caller guarantees AArch64 NEON is available.
    unsafe {
        let ones = vdupq_n_u64(1);
        let top = vshrq_n_u64(ordered, 63);
        let mask = vsubq_u64(top, ones);
        veorq_u64(ordered, vorrq_u64(mask, sign_bit))
    }
}

#[inline(always)]
unsafe fn order_map_u32x4(bits: uint32x4_t, sign_bit: uint32x4_t) -> uint32x4_t {
    // SAFETY: Caller guarantees AArch64 NEON is available.
    unsafe {
        let mask = vreinterpretq_u32_s32(vshrq_n_s32(vreinterpretq_s32_u32(bits), 31));
        veorq_u32(bits, vorrq_u32(mask, sign_bit))
    }
}

#[inline(always)]
unsafe fn order_unmap_u32x4(ordered: uint32x4_t, sign_bit: uint32x4_t) -> uint32x4_t {
    // SAFETY: Caller guarantees AArch64 NEON is available.
    unsafe {
        let ones = vdupq_n_u32(1);
        let top = vshrq_n_u32(ordered, 31);
        let mask = vsubq_u32(top, ones);
        veorq_u32(ordered, vorrq_u32(mask, sign_bit))
    }
}

#[inline]
pub(crate) fn order_map_f64_slice(src: &[f64], dst: &mut [u64]) {
    assert_eq!(src.len(), dst.len());

    let (sc, sr) = src.as_chunks::<4>();
    let (dc, dr) = dst.as_chunks_mut::<4>();

    // SAFETY: NEON is mandatory on AArch64; each chunk holds 4 elements.
    unsafe {
        let sign = vdupq_n_u64(1_u64 << 63);

        for (s, d) in sc.iter().zip(dc.iter_mut()) {
            let v0 = vreinterpretq_u64_f64(vld1q_f64(s.as_ptr()));
            let v1 = vreinterpretq_u64_f64(vld1q_f64(s.as_ptr().add(2)));
            vst1q_u64(d.as_mut_ptr(), order_map_u64x2(v0, sign));
            vst1q_u64(d.as_mut_ptr().add(2), order_map_u64x2(v1, sign));
        }
    }

    portable::order_map_f64_slice(sr, dr);
}

#[inline]
pub(crate) fn order_unmap_f64_slice(src: &[u64], dst: &mut [f64]) {
    assert_eq!(src.len(), dst.len());

    let (sc, sr) = src.as_chunks::<4>();
    let (dc, dr) = dst.as_chunks_mut::<4>();

    // SAFETY: NEON is mandatory on AArch64; each chunk holds 4 elements.
    unsafe {
        let sign = vdupq_n_u64(1_u64 << 63);

        for (s, d) in sc.iter().zip(dc.iter_mut()) {
            let v0 = vld1q_u64(s.as_ptr());
            let v1 = vld1q_u64(s.as_ptr().add(2));
            vst1q_f64(
                d.as_mut_ptr(),
                vreinterpretq_f64_u64(order_unmap_u64x2(v0, sign)),
            );
            vst1q_f64(
                d.as_mut_ptr().add(2),
                vreinterpretq_f64_u64(order_unmap_u64x2(v1, sign)),
            );
        }
    }

    portable::order_unmap_f64_slice(sr, dr);
}

#[inline]
pub(crate) fn order_map_f32_slice(src: &[f32], dst: &mut [u32]) {
    assert_eq!(src.len(), dst.len());

    let (sc, sr) = src.as_chunks::<4>();
    let (dc, dr) = dst.as_chunks_mut::<4>();

    // SAFETY: NEON is mandatory on AArch64; each chunk holds 4 elements.
    unsafe {
        let sign = vdupq_n_u32(1_u32 << 31);

        for (s, d) in sc.iter().zip(dc.iter_mut()) {
            let v = vreinterpretq_u32_f32(vld1q_f32(s.as_ptr()));
            vst1q_u32(d.as_mut_ptr(), order_map_u32x4(v, sign));
        }
    }

    portable::order_map_f32_slice(sr, dr);
}

#[inline]
pub(crate) fn order_unmap_f32_slice(src: &[u32], dst: &mut [f32]) {
    assert_eq!(src.len(), dst.len());

    let (sc, sr) = src.as_chunks::<4>();
    let (dc, dr) = dst.as_chunks_mut::<4>();

    // SAFETY: NEON is mandatory on AArch64; each chunk holds 4 elements.
    unsafe {
        let sign = vdupq_n_u32(1_u32 << 31);

        for (s, d) in sc.iter().zip(dc.iter_mut()) {
            let v = vld1q_u32(s.as_ptr());
            vst1q_f32(
                d.as_mut_ptr(),
                vreinterpretq_f32_u32(order_unmap_u32x4(v, sign)),
            );
        }
    }

    portable::order_unmap_f32_slice(sr, dr);
}

// ============================================================================
// High-Throughput 128-bit Buffered Bitstream Writer & Reader for Fused NEON ZFP
// ============================================================================

struct FastBitWriter<'a> {
    dst: &'a mut [u8],
    pos: usize,
    buf: u128,
    bits: u32,
}

impl<'a> FastBitWriter<'a> {
    #[inline(always)]
    fn new(dst: &'a mut [u8], start: usize) -> Self {
        Self {
            dst,
            pos: start,
            buf: 0,
            bits: 0,
        }
    }

    /// Branchless write of the lowest `n` bits (`0 <= n <= 64`) of `val`.
    ///
    /// # Safety
    ///
    /// Caller must ensure `self.pos + 16 <= self.dst.len()` before calling.
    #[inline(always)]
    unsafe fn write_bits_unchecked(&mut self, val: u64, n: u32) {
        let masked = if n < 64 {
            val & ((1_u64 << n) - 1)
        } else {
            val
        };
        self.buf |= u128::from(masked) << self.bits;
        self.bits += n;

        // Branchless conditional 8-byte flush eliminates branch mispredictions in hot ZFP bands.
        let flush = (self.bits >= 64) as usize;
        // SAFETY: Caller guarantees `self.pos + 16 <= self.dst.len()`.
        unsafe {
            core::ptr::write_unaligned(
                self.dst.as_mut_ptr().add(self.pos).cast::<u64>(),
                (self.buf as u64).to_le(),
            );
        }
        self.pos += flush * 8;
        self.buf >>= (flush as u32) * 64;
        self.bits -= (flush as u32) * 64;
    }

    #[inline(always)]
    fn flush_into_tail_writer(&mut self) -> Result<(), CompressError> {
        // Leave bits in [0..64) when finishing.
        while self.bits >= 8 {
            if self.pos >= self.dst.len() {
                return Err(CompressError::OutputBufferTooSmall {
                    required: self.pos + 1,
                    available: self.dst.len(),
                });
            }

            self.dst[self.pos] = self.buf as u8;
            self.pos += 1;
            self.buf >>= 8;
            self.bits -= 8;
        }

        Ok(())
    }

    #[inline(always)]
    fn finish(mut self) -> Result<usize, CompressError> {
        self.flush_into_tail_writer()?;

        if self.bits > 0 {
            if self.pos >= self.dst.len() {
                return Err(CompressError::OutputBufferTooSmall {
                    required: self.pos + 1,
                    available: self.dst.len(),
                });
            }

            self.dst[self.pos] = self.buf as u8;
            self.pos += 1;
        }

        Ok(self.pos)
    }
}

struct FastBitReader<'a> {
    src: &'a [u8],
    pos: usize,
    buf: u128,
    bits: u32,
}

impl<'a> FastBitReader<'a> {
    #[inline(always)]
    fn new(src: &'a [u8], start: usize) -> Self {
        Self {
            src,
            pos: start,
            buf: 0,
            bits: 0,
        }
    }

    #[inline(always)]
    fn refill(&mut self) {
        if self.bits <= 64 && self.pos + 8 <= self.src.len() {
            // SAFETY: Checked `self.pos + 8 <= self.src.len()`; unaligned read of 8 bytes.
            let word =
                unsafe { core::ptr::read_unaligned(self.src.as_ptr().add(self.pos).cast::<u64>()) };
            self.buf |= u128::from(u64::from_le(word)) << self.bits;
            self.pos += 8;
            self.bits += 64;
        } else {
            while self.bits < 64 && self.pos < self.src.len() {
                self.buf |= u128::from(self.src[self.pos]) << self.bits;
                self.pos += 1;
                self.bits += 8;
            }
        }
    }

    #[inline(always)]
    fn read_bits(&mut self, n: u32) -> Result<u64, CompressError> {
        if n == 0 {
            return Ok(0);
        }

        if self.pos + 8 <= self.src.len() {
            // Branchless conditional 64-bit refill while at least 8 bytes remain.
            // Whenever `self.bits < 64`, `self.bits & 63 == self.bits` and adding 64
            // guarantees `self.bits >= 64 >= n`.
            let need = (self.bits < 64) as usize;
            // SAFETY: Checked `self.pos + 8 <= self.src.len()`.
            let word =
                unsafe { core::ptr::read_unaligned(self.src.as_ptr().add(self.pos).cast::<u64>()) };
            let mask_need = 0_u128.wrapping_sub(need as u128);
            let loaded = u128::from(u64::from_le(word)) & mask_need;
            self.buf |= loaded << (self.bits & 63);
            self.pos += need * 8;
            self.bits += (need as u32) * 64;
        } else if self.bits < n {
            self.refill();

            if self.bits < n {
                return Err(CompressError::TruncatedInput);
            }
        }

        let mask = if n < 64 { (1_u64 << n) - 1 } else { u64::MAX };
        let val = (self.buf as u64) & mask;
        self.buf >>= n;
        self.bits -= n;
        Ok(val)
    }
}

// ============================================================================
// Fused NEON ZFP `f64` 1D / 2D Compress & Decompress (Bit-Identical Wire Format)
// ============================================================================

/// Fast NEON scan of 16 `f64` exponents; returns `Some((max_e, min_abs))` when all
/// 16 lanes are strictly normal finite non-zero values (`1 <= biased_exp <= 0x7FE`).
#[inline(always)]
unsafe fn scan_normal_16_f64_neon(
    v: &[float64x2_t; 8],
    need_min_abs: bool,
) -> Option<(i32, f64, f64)> {
    // SAFETY: Caller guarantees AArch64 NEON is available.
    unsafe {
        let abs_mask = vdupq_n_u32(0x7FFF_FFFF);

        let h0 = vuzp2q_u32(vreinterpretq_u32_f64(v[0]), vreinterpretq_u32_f64(v[1]));
        let h1 = vuzp2q_u32(vreinterpretq_u32_f64(v[2]), vreinterpretq_u32_f64(v[3]));
        let h2 = vuzp2q_u32(vreinterpretq_u32_f64(v[4]), vreinterpretq_u32_f64(v[5]));
        let h3 = vuzp2q_u32(vreinterpretq_u32_f64(v[6]), vreinterpretq_u32_f64(v[7]));

        let e0 = vshrq_n_u32(vandq_u32(h0, abs_mask), 20);
        let e1 = vshrq_n_u32(vandq_u32(h1, abs_mask), 20);
        let e2 = vshrq_n_u32(vandq_u32(h2, abs_mask), 20);
        let e3 = vshrq_n_u32(vandq_u32(h3, abs_mask), 20);

        let max_v = vmaxq_u32(vmaxq_u32(e0, e1), vmaxq_u32(e2, e3));
        let min_v = vminq_u32(vminq_u32(e0, e1), vminq_u32(e2, e3));

        let max_e = vmaxvq_u32(max_v);
        let min_e = vminvq_u32(min_v);

        if min_e == 0 || max_e == 0x7FF {
            return None;
        }

        let e_max = (max_e as i32) - 1023;
        let max_abs_upper = f64::from_bits(u64::from(max_e + 1) << 52);

        let min_abs = if need_min_abs {
            let a0 = vminq_f64(vabsq_f64(v[0]), vabsq_f64(v[1]));
            let a1 = vminq_f64(vabsq_f64(v[2]), vabsq_f64(v[3]));
            let a2 = vminq_f64(vabsq_f64(v[4]), vabsq_f64(v[5]));
            let a3 = vminq_f64(vabsq_f64(v[6]), vabsq_f64(v[7]));
            let m = vminq_f64(vminq_f64(a0, a1), vminq_f64(a2, a3));
            vminvq_f64(m)
        } else {
            0.0
        };

        Some((e_max, min_abs, max_abs_upper))
    }
}

#[cold]
#[inline(never)]
fn encode_block_16_f64_slow(
    block: &[f64; 16],
    bound: ErrorBound,
    writer: &mut FastBitWriter<'_>,
) -> Result<(), CompressError> {
    let mut tmp = [0_u8; 256];
    let mut ws = CompressWorkspace::new();
    let written = ZfpBlockCodec::new(bound)?.compress_f64_into(block, &mut tmp, &mut ws)?;
    let mut br = BitReader::new(&tmp[..written], ZFP_HEADER_LEN);
    copy_single_zfp_block_16_f64(bound, &mut br, writer)
}

#[cold]
#[inline(never)]
fn solve_fixed_rate_k_min_16(band_tops: &[u32; 6], base_hdr: u32, bpv: f64) -> u32 {
    const SIZES: [u32; 6] = [1, 2, 3, 4, 3, 3];
    let budget = ((bpv * 16.0) as u32).max(base_hdr);
    let mut lo = 0_u32;
    let mut hi = MAX_K_F64 + 1;

    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let mut act = 0_usize;

        for (b, &top) in band_tops.iter().enumerate() {
            if top > mid {
                act = b + 1;
            }
        }

        let mut tot = base_hdr + (act as u32) * 6;

        for b in 0..act {
            tot += SIZES[b] * band_tops[b].saturating_sub(mid);
        }

        if tot <= budget {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }

    lo.min(MAX_K_F64)
}

#[inline(always)]
fn encode_block_16_f64_fast_neon(
    block: &[f64; 16],
    bound: ErrorBound,
    writer: &mut FastBitWriter<'_>,
    k_cache: &mut (i32, Option<u32>),
) -> Result<(), CompressError> {
    if writer.pos + 144 > writer.dst.len() {
        return Err(CompressError::OutputBufferTooSmall {
            required: writer.pos + 144,
            available: writer.dst.len(),
        });
    }

    // SAFETY: NEON is mandatory on AArch64, `block` holds 16 contiguous `f64`s,
    // and `writer.pos + 144 <= writer.dst.len()` covers the worst-case block write (<= 136 B).
    unsafe {
        let ptr = block.as_ptr();
        let v = [
            vld1q_f64(ptr),
            vld1q_f64(ptr.add(2)),
            vld1q_f64(ptr.add(4)),
            vld1q_f64(ptr.add(6)),
            vld1q_f64(ptr.add(8)),
            vld1q_f64(ptr.add(10)),
            vld1q_f64(ptr.add(12)),
            vld1q_f64(ptr.add(14)),
        ];

        let need_min = matches!(bound, ErrorBound::Rel(_));

        if let Some((e_max, min_abs, max_abs_upper)) = scan_normal_16_f64_neon(&v, need_min) {
            // Check fast `max_abs <= eps` in Abs mode only when upper exponent bound is close.
            if let ErrorBound::Abs(eps) = bound
                && max_abs_upper <= 2.0 * eps
            {
                let a0 = vmaxq_f64(vabsq_f64(v[0]), vabsq_f64(v[1]));
                let a1 = vmaxq_f64(vabsq_f64(v[2]), vabsq_f64(v[3]));
                let a2 = vmaxq_f64(vabsq_f64(v[4]), vabsq_f64(v[5]));
                let a3 = vmaxq_f64(vabsq_f64(v[6]), vabsq_f64(v[7]));
                let max_abs = vmaxvq_f64(vmaxq_f64(vmaxq_f64(a0, a1), vmaxq_f64(a2, a3)));

                if max_abs <= eps {
                    writer.write_bits_unchecked(TAG_ALL_POS_ZERO, 2);
                    return Ok(());
                }
            }

            let exp_delta = Q_F64 - e_max;

            if (-1022..=1023).contains(&exp_delta) {
                let k_min_opt = match bound {
                    ErrorBound::Abs(eps) => {
                        if k_cache.0 == e_max {
                            k_cache.1
                        } else {
                            let computed = compute_k_min_f64(e_max, eps, 2);
                            *k_cache = (e_max, computed);
                            computed
                        }
                    }
                    ErrorBound::Rel(rel) => compute_k_min_f64(e_max, rel * min_abs, 2),
                    ErrorBound::FixedRate(_) | ErrorBound::NearLossless => Some(0),
                };

                let Some(mut k_min) = k_min_opt else {
                    writer.write_bits_unchecked(TAG_RAW, 2);

                    for &x in block {
                        writer.write_bits_unchecked(x.to_bits(), 64);
                    }

                    return Ok(());
                };

                // Fused scale + round-ties-away (`FCVTAS`) + 4x4 NEON lifting + negabinary in registers!
                let scale = vdupq_n_f64(f64::from_bits(((exp_delta + 1023) as u64) << 52));
                let r0 = (
                    vcvtaq_s64_f64(vmulq_f64(v[0], scale)),
                    vcvtaq_s64_f64(vmulq_f64(v[1], scale)),
                );
                let r1 = (
                    vcvtaq_s64_f64(vmulq_f64(v[2], scale)),
                    vcvtaq_s64_f64(vmulq_f64(v[3], scale)),
                );
                let r2 = (
                    vcvtaq_s64_f64(vmulq_f64(v[4], scale)),
                    vcvtaq_s64_f64(vmulq_f64(v[5], scale)),
                );
                let r3 = (
                    vcvtaq_s64_f64(vmulq_f64(v[6], scale)),
                    vcvtaq_s64_f64(vmulq_f64(v[7], scale)),
                );

                let (mut c0, mut c1, mut c2, mut c3) = transpose_4x4_s64(r0, r1, r2, r3);
                fwd_lift_4_s64x2(&mut c0.0, &mut c1.0, &mut c2.0, &mut c3.0);
                fwd_lift_4_s64x2(&mut c0.1, &mut c1.1, &mut c2.1, &mut c3.1);

                let (mut nr0, mut nr1, mut nr2, mut nr3) = transpose_4x4_s64(c0, c1, c2, c3);
                fwd_lift_4_s64x2(&mut nr0.0, &mut nr1.0, &mut nr2.0, &mut nr3.0);
                fwd_lift_4_s64x2(&mut nr0.1, &mut nr1.1, &mut nr2.1, &mut nr3.1);

                let nb = vdupq_n_u64(NBMASK_64);
                let u0a = veorq_u64(vaddq_u64(vreinterpretq_u64_s64(nr0.0), nb), nb);
                let u0b = veorq_u64(vaddq_u64(vreinterpretq_u64_s64(nr0.1), nb), nb);
                let u1a = veorq_u64(vaddq_u64(vreinterpretq_u64_s64(nr1.0), nb), nb);
                let u1b = veorq_u64(vaddq_u64(vreinterpretq_u64_s64(nr1.1), nb), nb);
                let u2a = veorq_u64(vaddq_u64(vreinterpretq_u64_s64(nr2.0), nb), nb);
                let u2b = veorq_u64(vaddq_u64(vreinterpretq_u64_s64(nr2.1), nb), nb);
                let u3a = veorq_u64(vaddq_u64(vreinterpretq_u64_s64(nr3.0), nb), nb);
                let u3b = veorq_u64(vaddq_u64(vreinterpretq_u64_s64(nr3.1), nb), nb);

                let ordered = [
                    vgetq_lane_u64::<0>(u0a),
                    vgetq_lane_u64::<1>(u0a),
                    vgetq_lane_u64::<0>(u1a),
                    vgetq_lane_u64::<0>(u0b),
                    vgetq_lane_u64::<1>(u1a),
                    vgetq_lane_u64::<0>(u2a),
                    vgetq_lane_u64::<1>(u0b),
                    vgetq_lane_u64::<0>(u1b),
                    vgetq_lane_u64::<1>(u2a),
                    vgetq_lane_u64::<0>(u3a),
                    vgetq_lane_u64::<1>(u1b),
                    vgetq_lane_u64::<0>(u2b),
                    vgetq_lane_u64::<1>(u3a),
                    vgetq_lane_u64::<1>(u2b),
                    vgetq_lane_u64::<0>(u3b),
                    vgetq_lane_u64::<1>(u3b),
                ];

                let band_ors = [
                    ordered[0],
                    ordered[1] | ordered[2],
                    ordered[3] | ordered[4] | ordered[5],
                    ordered[6] | ordered[7] | ordered[8] | ordered[9],
                    ordered[10] | ordered[11] | ordered[12],
                    ordered[13] | ordered[14] | ordered[15],
                ];

                let band_tops = [
                    64 - band_ors[0].leading_zeros(),
                    64 - band_ors[1].leading_zeros(),
                    64 - band_ors[2].leading_zeros(),
                    64 - band_ors[3].leading_zeros(),
                    64 - band_ors[4].leading_zeros(),
                    64 - band_ors[5].leading_zeros(),
                ];

                let store_k_min = matches!(bound, ErrorBound::Rel(_) | ErrorBound::FixedRate(_));
                let base_hdr = 2 + 12 + if store_k_min { 6 } else { 0 } + 3;

                if let ErrorBound::FixedRate(bpv) = bound {
                    k_min = solve_fixed_rate_k_min_16(&band_tops, base_hdr, bpv);
                }

                let w0 = band_tops[0].saturating_sub(k_min);
                let w1 = band_tops[1].saturating_sub(k_min);
                let w2 = band_tops[2].saturating_sub(k_min);
                let w3 = band_tops[3].saturating_sub(k_min);
                let w4 = band_tops[4].saturating_sub(k_min);
                let w5 = band_tops[5].saturating_sub(k_min);

                let active_bands = if w5 != 0 {
                    6_usize
                } else if w4 != 0 {
                    5
                } else if w3 != 0 {
                    4
                } else if w2 != 0 {
                    3
                } else if w1 != 0 {
                    2
                } else if w0 != 0 {
                    1
                } else {
                    0
                };

                let total_bits = base_hdr
                    + (active_bands as u32) * 6
                    + w0
                    + 2 * w1
                    + 3 * w2
                    + 4 * w3
                    + 3 * w4
                    + 3 * w5;

                if !matches!(bound, ErrorBound::FixedRate(_)) && total_bits >= 16 * 64 {
                    writer.write_bits_unchecked(TAG_RAW, 2);

                    for &x in block {
                        writer.write_bits_unchecked(x.to_bits(), 64);
                    }

                    return Ok(());
                }

                let biased_exp = (e_max + 1074) as u64;

                if store_k_min {
                    let hdr = TAG_ZFP
                        | (biased_exp << 2)
                        | (u64::from(k_min) << 14)
                        | ((active_bands as u64) << 20);
                    writer.write_bits_unchecked(hdr, 23);
                } else {
                    let hdr = TAG_ZFP | (biased_exp << 2) | ((active_bands as u64) << 14);
                    writer.write_bits_unchecked(hdr, 17);
                }

                if active_bands >= 1 {
                    writer.write_bits_unchecked(u64::from(w0), 6);

                    if w0 > 0 {
                        writer.write_bits_unchecked(ordered[0] >> k_min, w0);
                    }
                }

                if active_bands >= 2 {
                    writer.write_bits_unchecked(u64::from(w1), 6);

                    if w1 > 0 {
                        writer.write_bits_unchecked(ordered[1] >> k_min, w1);
                        writer.write_bits_unchecked(ordered[2] >> k_min, w1);
                    }
                }

                if active_bands >= 3 {
                    writer.write_bits_unchecked(u64::from(w2), 6);

                    if w2 > 0 {
                        writer.write_bits_unchecked(ordered[3] >> k_min, w2);
                        writer.write_bits_unchecked(ordered[4] >> k_min, w2);
                        writer.write_bits_unchecked(ordered[5] >> k_min, w2);
                    }
                }

                if active_bands >= 4 {
                    writer.write_bits_unchecked(u64::from(w3), 6);

                    if w3 > 0 {
                        writer.write_bits_unchecked(ordered[6] >> k_min, w3);
                        writer.write_bits_unchecked(ordered[7] >> k_min, w3);
                        writer.write_bits_unchecked(ordered[8] >> k_min, w3);
                        writer.write_bits_unchecked(ordered[9] >> k_min, w3);
                    }
                }

                if active_bands >= 5 {
                    writer.write_bits_unchecked(u64::from(w4), 6);

                    if w4 > 0 {
                        writer.write_bits_unchecked(ordered[10] >> k_min, w4);
                        writer.write_bits_unchecked(ordered[11] >> k_min, w4);
                        writer.write_bits_unchecked(ordered[12] >> k_min, w4);
                    }
                }

                if active_bands == 6 {
                    writer.write_bits_unchecked(u64::from(w5), 6);

                    if w5 > 0 {
                        writer.write_bits_unchecked(ordered[13] >> k_min, w5);
                        writer.write_bits_unchecked(ordered[14] >> k_min, w5);
                        writer.write_bits_unchecked(ordered[15] >> k_min, w5);
                    }
                }

                return Ok(());
            }
        }
    }

    encode_block_16_f64_slow(block, bound, writer)
}

/// Copy one already-encoded 16-element `f64` ZFP block from `BitReader` into `FastBitWriter`
/// (used strictly on rare special/extreme-exponent slow paths).
fn copy_single_zfp_block_16_f64(
    bound: ErrorBound,
    reader: &mut BitReader<'_>,
    writer: &mut FastBitWriter<'_>,
) -> Result<(), CompressError> {
    // SAFETY: Caller already verified `writer.pos + 144 <= writer.dst.len()`.
    unsafe {
        let tag = reader.read_bits(2)?;
        writer.write_bits_unchecked(tag, 2);

        if tag == TAG_ALL_POS_ZERO {
            return Ok(());
        }

        if tag == TAG_RAW {
            for _ in 0..16 {
                writer.write_bits_unchecked(reader.read_u64()?, 64);
            }

            return Ok(());
        }

        if tag == TAG_SPECIAL {
            let sub = reader.read_bits(1)?;
            writer.write_bits_unchecked(sub, 1);

            if sub == SPECIAL_ALL_NEG_ZERO {
                return Ok(());
            }

            writer.write_bits_unchecked(reader.read_bits(16)?, 16);
        }

        let biased_exp = reader.read_bits(12)?;
        writer.write_bits_unchecked(biased_exp, 12);

        if matches!(bound, ErrorBound::Rel(_) | ErrorBound::FixedRate(_)) {
            writer.write_bits_unchecked(reader.read_bits(6)?, 6);
        }

        let active = reader.read_bits(3)? as usize;
        writer.write_bits_unchecked(active as u64, 3);

        for &(start, end) in BANDS_2D.iter().take(active) {
            let w = reader.read_bits(6)? as u32;
            writer.write_bits_unchecked(u64::from(w), 6);

            if w > 0 {
                for _ in start..end {
                    writer.write_bits_unchecked(reader.read_bits(w)?, w);
                }
            }
        }
    }

    Ok(())
}

#[inline(always)]
fn decode_block_16_f64_fast_neon(
    bound: ErrorBound,
    reader: &mut FastBitReader<'_>,
    out: &mut [f64; 16],
    k_cache: &mut (i32, Option<u32>),
) -> Result<(), CompressError> {
    let tag = reader.read_bits(2)?;

    if tag == TAG_ALL_POS_ZERO {
        *out = [0.0; 16];
        return Ok(());
    }

    if tag == TAG_RAW {
        for slot in out.iter_mut() {
            *slot = f64::from_bits(reader.read_bits(64)?);
        }

        return Ok(());
    }

    let zmask = if tag == TAG_SPECIAL {
        let sub = reader.read_bits(1)?;

        if sub == SPECIAL_ALL_NEG_ZERO {
            *out = [-0.0; 16];
            return Ok(());
        }

        reader.read_bits(16)?
    } else {
        0
    };

    let store_k_min = matches!(bound, ErrorBound::Rel(_) | ErrorBound::FixedRate(_));
    let (e_max, k_min, active_bands) = if store_k_min {
        let hdr = reader.read_bits(21)?;
        let e = ((hdr & 0xFFF) as i32) - 1074;
        let k = ((hdr >> 12) & 0x3F) as u32;
        let a = ((hdr >> 18) & 0x7) as usize;
        (e, k, a)
    } else {
        let hdr = reader.read_bits(15)?;
        let e = ((hdr & 0xFFF) as i32) - 1074;
        let a = ((hdr >> 12) & 0x7) as usize;
        let k = match bound {
            ErrorBound::Abs(eps) => {
                let cached = if k_cache.0 == e {
                    k_cache.1
                } else {
                    let computed = compute_k_min_f64(e, eps, 2);
                    *k_cache = (e, computed);
                    computed
                };
                cached.ok_or(CompressError::CorruptData)?
            }
            ErrorBound::NearLossless => 0,
            _ => return Err(CompressError::CorruptData),
        };
        (e, k, a)
    };

    if !(-1074..=1023).contains(&e_max) || k_min > MAX_K_F64 || active_bands > 6 {
        return Err(CompressError::CorruptData);
    }

    let mut coeffs = [0_i64; 16];

    for &(start, end) in BANDS_2D.iter().take(active_bands) {
        let w = reader.read_bits(6)? as u32;

        if w > 64 {
            return Err(CompressError::CorruptData);
        }

        if w > 0 {
            for idx in start..end {
                let bits = reader.read_bits(w)?;
                coeffs[ORDER_2D[idx]] = decode_negabinary_u64(bits << k_min);
            }
        }
    }

    let inv_delta = e_max - Q_F64;

    // SAFETY: NEON is mandatory on AArch64; `coeffs` and `out` hold 16 contiguous elements.
    unsafe {
        let ptr = coeffs.as_ptr();
        let mut r0 = (vld1q_s64(ptr), vld1q_s64(ptr.add(2)));
        let mut r1 = (vld1q_s64(ptr.add(4)), vld1q_s64(ptr.add(6)));
        let mut r2 = (vld1q_s64(ptr.add(8)), vld1q_s64(ptr.add(10)));
        let mut r3 = (vld1q_s64(ptr.add(12)), vld1q_s64(ptr.add(14)));

        inv_lift_4_s64x2(&mut r0.0, &mut r1.0, &mut r2.0, &mut r3.0);
        inv_lift_4_s64x2(&mut r0.1, &mut r1.1, &mut r2.1, &mut r3.1);

        let (mut c0, mut c1, mut c2, mut c3) = transpose_4x4_s64(r0, r1, r2, r3);
        inv_lift_4_s64x2(&mut c0.0, &mut c1.0, &mut c2.0, &mut c3.0);
        inv_lift_4_s64x2(&mut c0.1, &mut c1.1, &mut c2.1, &mut c3.1);

        let (nr0, nr1, nr2, nr3) = transpose_4x4_s64(c0, c1, c2, c3);

        if (-1022..=1023).contains(&inv_delta) {
            let inv_scale = vdupq_n_f64(f64::from_bits(((inv_delta + 1023) as u64) << 52));
            let op = out.as_mut_ptr();

            vst1q_f64(op, vmulq_f64(vcvtq_f64_s64(nr0.0), inv_scale));
            vst1q_f64(op.add(2), vmulq_f64(vcvtq_f64_s64(nr0.1), inv_scale));
            vst1q_f64(op.add(4), vmulq_f64(vcvtq_f64_s64(nr1.0), inv_scale));
            vst1q_f64(op.add(6), vmulq_f64(vcvtq_f64_s64(nr1.1), inv_scale));
            vst1q_f64(op.add(8), vmulq_f64(vcvtq_f64_s64(nr2.0), inv_scale));
            vst1q_f64(op.add(10), vmulq_f64(vcvtq_f64_s64(nr2.1), inv_scale));
            vst1q_f64(op.add(12), vmulq_f64(vcvtq_f64_s64(nr3.0), inv_scale));
            vst1q_f64(op.add(14), vmulq_f64(vcvtq_f64_s64(nr3.1), inv_scale));
        } else {
            let mut tmp = [0_i64; 16];
            let tp = tmp.as_mut_ptr();
            vst1q_s64(tp, nr0.0);
            vst1q_s64(tp.add(2), nr0.1);
            vst1q_s64(tp.add(4), nr1.0);
            vst1q_s64(tp.add(6), nr1.1);
            vst1q_s64(tp.add(8), nr2.0);
            vst1q_s64(tp.add(10), nr2.1);
            vst1q_s64(tp.add(12), nr3.0);
            vst1q_s64(tp.add(14), nr3.1);

            for i in 0..16 {
                let mut x = tmp[i] as f64;
                let mut d = inv_delta;

                while d < -1022 {
                    x *= STEP_NEG_F64;
                    d += 512;
                }

                let factor = f64::from_bits(((d + 1023) as u64) << 52);
                out[i] = x * factor;
            }
        }
    }

    if zmask != 0 {
        for (i, slot) in out.iter_mut().enumerate() {
            if ((zmask >> i) & 1) != 0 {
                *slot = 0.0;
            }
        }
    }

    Ok(())
}

pub(crate) fn zfp_compress_f64_into(
    bound: ErrorBound,
    src: &[f64],
    dst: &mut [u8],
    ws: &mut CompressWorkspace,
) -> Result<usize, CompressError> {
    // Validate and check if destination has comfortable fast-path headroom; otherwise use exact checked path.
    if dst.len() < ZfpBlockCodec::max_compressed_len_f64(src.len()) {
        return ZfpBlockCodec::new(bound)?.compress_f64_with_lift(src, dst, fwd_lift_4x4_i64);
    }

    write_zfp_header(dst, 0, 1, bound, [src.len(), 1, 1, 1])?;

    let mut writer = FastBitWriter::new(dst, ZFP_HEADER_LEN);
    let mut k_cache = (i32::MIN, None);
    let (chunks16, rem16) = src.as_chunks::<16>();

    for block in chunks16 {
        encode_block_16_f64_fast_neon(block, bound, &mut writer, &mut k_cache)?;
    }

    if !rem16.is_empty() {
        let mut tail_tmp = [0_u8; 256];
        let written = ZfpBlockCodec::new(bound)?.compress_f64_into(rem16, &mut tail_tmp, ws)?;
        let mut br = BitReader::new(&tail_tmp[..written], ZFP_HEADER_LEN);
        let (chunks4, tail) = rem16.as_chunks::<4>();

        // SAFETY: `dst.len() >= max_compressed_len_f64(src.len())` provides ample tail headroom.
        unsafe {
            for _ in chunks4 {
                let tag = br.read_bits(2)?;
                writer.write_bits_unchecked(tag, 2);

                if tag == TAG_ALL_POS_ZERO {
                    continue;
                }

                if tag == TAG_RAW {
                    for _ in 0..4 {
                        writer.write_bits_unchecked(br.read_u64()?, 64);
                    }

                    continue;
                }

                if tag == TAG_SPECIAL {
                    let sub = br.read_bits(1)?;
                    writer.write_bits_unchecked(sub, 1);

                    if sub == SPECIAL_ALL_NEG_ZERO {
                        continue;
                    }

                    writer.write_bits_unchecked(br.read_bits(4)?, 4);
                }

                writer.write_bits_unchecked(br.read_bits(12)?, 12);

                if matches!(bound, ErrorBound::Rel(_) | ErrorBound::FixedRate(_)) {
                    writer.write_bits_unchecked(br.read_bits(6)?, 6);
                }

                let active = br.read_bits(3)? as usize;
                writer.write_bits_unchecked(active as u64, 3);

                for _ in 0..active {
                    let w = br.read_bits(6)? as u32;
                    writer.write_bits_unchecked(u64::from(w), 6);

                    if w > 0 {
                        writer.write_bits_unchecked(br.read_bits(w)?, w);
                    }
                }
            }

            for _ in tail {
                writer.write_bits_unchecked(br.read_u64()?, 64);
            }
        }
    }

    writer.finish()
}

pub(crate) fn zfp_decompress_f64_into(
    src: &[u8],
    dst: &mut [f64],
    _ws: &mut CompressWorkspace,
) -> Result<usize, CompressError> {
    let hdr = read_zfp_header(src)?;

    if hdr.dtype != 0 || hdr.ndims != 1 {
        return Err(CompressError::InvalidHeader);
    }

    let n = hdr.dims[0];

    if dst.len() < n {
        return Err(CompressError::OutputBufferTooSmall {
            required: n,
            available: dst.len(),
        });
    }

    let mut reader = FastBitReader::new(src, ZFP_HEADER_LEN);
    let mut k_cache = (i32::MIN, None);
    let (chunks16, rem16) = dst[..n].as_chunks_mut::<16>();

    for block in chunks16 {
        decode_block_16_f64_fast_neon(hdr.bound, &mut reader, block, &mut k_cache)?;
    }

    if !rem16.is_empty() {
        // Reconstruct remaining <16 elements directly from the bit stream.
        let (chunks4, tail) = rem16.as_chunks_mut::<4>();

        for block in chunks4 {
            let tag = reader.read_bits(2)?;

            if tag == TAG_ALL_POS_ZERO {
                *block = [0.0; 4];
                continue;
            }

            if tag == TAG_RAW {
                for slot in block.iter_mut() {
                    *slot = f64::from_bits(reader.read_bits(64)?);
                }

                continue;
            }

            let zmask = if tag == TAG_SPECIAL {
                let sub = reader.read_bits(1)?;

                if sub == SPECIAL_ALL_NEG_ZERO {
                    *block = [-0.0; 4];
                    continue;
                }

                reader.read_bits(4)?
            } else {
                0
            };

            let e_max = (reader.read_bits(12)? as i32) - 1074;
            let k_min = match hdr.bound {
                ErrorBound::Abs(eps) => {
                    compute_k_min_f64(e_max, eps, 1).ok_or(CompressError::CorruptData)?
                }
                ErrorBound::Rel(_) | ErrorBound::FixedRate(_) => reader.read_bits(6)? as u32,
                ErrorBound::NearLossless => 0,
            };
            let active = reader.read_bits(3)? as usize;

            if active > 4 || k_min > MAX_K_F64 {
                return Err(CompressError::CorruptData);
            }

            let mut coeffs = [0_i64; 4];

            for slot in coeffs.iter_mut().take(active) {
                let w = reader.read_bits(6)? as u32;

                if w > 0 {
                    *slot = decode_negabinary_u64(reader.read_bits(w)? << k_min);
                }
            }

            broomstick_core::compress::inv_lift_4_i64(&mut coeffs);

            let inv_delta = e_max - Q_F64;

            for i in 0..4 {
                let mut x = coeffs[i] as f64;
                let mut d = inv_delta;

                while d < -1022 {
                    x *= STEP_NEG_F64;
                    d += 512;
                }

                block[i] = x * f64::from_bits(((d + 1023) as u64) << 52);
            }

            if zmask != 0 {
                for (i, slot) in block.iter_mut().enumerate() {
                    if ((zmask >> i) & 1) != 0 {
                        *slot = 0.0;
                    }
                }
            }
        }

        for slot in tail {
            *slot = f64::from_bits(reader.read_bits(64)?);
        }
    }

    Ok(n)
}

pub(crate) fn zfp_compress_f32_into(
    bound: ErrorBound,
    src: &[f32],
    dst: &mut [u8],
    _ws: &mut CompressWorkspace,
) -> Result<usize, CompressError> {
    ZfpBlockCodec::new(bound)?.compress_f32_with_lift(src, dst, fwd_lift_4x4_i32)
}

pub(crate) fn zfp_decompress_f32_into(
    src: &[u8],
    dst: &mut [f32],
    _ws: &mut CompressWorkspace,
) -> Result<usize, CompressError> {
    ZfpBlockCodec::decompress_f32_with_lift(src, dst, inv_lift_4x4_i32)
}

pub(crate) fn zfp_compress_2d_f64_into(
    bound: ErrorBound,
    src: &[f64],
    nx: usize,
    ny: usize,
    dst: &mut [u8],
    _ws: &mut CompressWorkspace,
) -> Result<usize, CompressError> {
    let expected = nx.checked_mul(ny).ok_or(CompressError::InvalidDimensions)?;

    if src.len() != expected {
        return Err(CompressError::InvalidDimensions);
    }

    if dst.len() < ZfpBlockCodec::max_compressed_len_2d_f64(nx, ny) {
        return ZfpBlockCodec::new(bound)?.compress_2d_f64_with_lift(
            src,
            nx,
            ny,
            dst,
            fwd_lift_4x4_i64,
        );
    }

    write_zfp_header(dst, 0, 2, bound, [nx, ny, 1, 1])?;

    let mut writer = FastBitWriter::new(dst, ZFP_HEADER_LEN);
    let mut k_cache = (i32::MIN, None);
    let mut tile = [0.0_f64; 16];

    for bx in (0..nx).step_by(4) {
        let rx = (nx - bx).min(4);

        for by in (0..ny).step_by(4) {
            let ry = (ny - by).min(4);

            if rx == 4 && ry == 4 {
                for r in 0..4 {
                    let row_off = (bx + r) * ny + by;
                    tile[r * 4..r * 4 + 4].copy_from_slice(&src[row_off..row_off + 4]);
                }
            } else {
                for r in 0..4 {
                    let sr = bx + r.min(rx - 1);
                    let row_off = sr * ny;

                    for c in 0..4 {
                        let sc = by + c.min(ry - 1);
                        tile[r * 4 + c] = src[row_off + sc];
                    }
                }
            }

            encode_block_16_f64_fast_neon(&tile, bound, &mut writer, &mut k_cache)?;
        }
    }

    writer.finish()
}

pub(crate) fn zfp_decompress_2d_f64_into(
    src: &[u8],
    dst: &mut [f64],
    _ws: &mut CompressWorkspace,
) -> Result<(usize, usize), CompressError> {
    let hdr = read_zfp_header(src)?;

    if hdr.dtype != 0 || hdr.ndims != 2 {
        return Err(CompressError::InvalidHeader);
    }

    let (nx, ny) = (hdr.dims[0], hdr.dims[1]);
    let total = nx.checked_mul(ny).ok_or(CompressError::InvalidDimensions)?;

    if dst.len() < total {
        return Err(CompressError::OutputBufferTooSmall {
            required: total,
            available: dst.len(),
        });
    }

    let mut reader = FastBitReader::new(src, ZFP_HEADER_LEN);
    let mut k_cache = (i32::MIN, None);
    let mut tile = [0.0_f64; 16];

    for bx in (0..nx).step_by(4) {
        let rx = (nx - bx).min(4);

        for by in (0..ny).step_by(4) {
            let ry = (ny - by).min(4);

            decode_block_16_f64_fast_neon(hdr.bound, &mut reader, &mut tile, &mut k_cache)?;

            for r in 0..rx {
                let row_off = (bx + r) * ny + by;
                dst[row_off..row_off + ry].copy_from_slice(&tile[r * 4..r * 4 + ry]);
            }
        }
    }

    Ok((nx, ny))
}

// ============================================================================
// Fused NEON Lossless Float Codec (`f64` & `f32`, Bit-Identical Wire Format)
// ============================================================================

#[inline(always)]
unsafe fn zigzag_u64x2(v: uint64x2_t) -> uint64x2_t {
    // SAFETY: Caller guarantees AArch64 NEON is available.
    unsafe {
        let shl = vshlq_n_u64(v, 1);
        let shr = vreinterpretq_u64_s64(vshrq_n_s64(vreinterpretq_s64_u64(v), 63));
        veorq_u64(shl, shr)
    }
}

#[inline(always)]
unsafe fn horiz_or_u64x2(v: uint64x2_t) -> u64 {
    // SAFETY: Caller guarantees AArch64 NEON is available.
    unsafe { vgetq_lane_u64::<0>(v) | vgetq_lane_u64::<1>(v) }
}

pub(crate) fn lossless_compress_f64_into(
    predictor: LosslessPredictor,
    src: &[f64],
    dst: &mut [u8],
    ws: &mut CompressWorkspace,
) -> Result<usize, CompressError> {
    if predictor == LosslessPredictor::Dfcm
        || src.len() < 19
        || dst.len() < LosslessFloatCodec::max_compressed_len_f64(src.len())
    {
        return portable::lossless_compress_f64_into(predictor, src, dst, ws);
    }

    let n = src.len();
    dst[0..4].copy_from_slice(&LOSSLESS_MAGIC);
    dst[4] = 1;
    dst[5] = 0;
    dst[6] = 1;
    dst[7] = 0;
    dst[8..16].copy_from_slice(&(n as u64).to_le_bytes());

    let s0 = src[0].to_bits();
    let s1 = src[1].to_bits();
    let s2 = src[2].to_bits();
    dst[16..24].copy_from_slice(&s0.to_le_bytes());
    dst[24..32].copy_from_slice(&s1.to_le_bytes());
    dst[32..40].copy_from_slice(&s2.to_le_bytes());

    let mut pos = 40_usize;
    let m0 = order_map_f64(s0);
    let m1 = order_map_f64(s1);
    let m2 = order_map_f64(s2);

    let mut prev_raw = s2;
    let mut prev_m = m2;
    let mut prev_d1 = m2.wrapping_sub(m1);
    let mut prev_d2 = prev_d1.wrapping_sub(m1.wrapping_sub(m0));

    let (chunks, tail) = src[3..].as_chunks::<16>();

    // SAFETY: NEON is mandatory on AArch64; `dst` length validated up-front against worst case.
    unsafe {
        let sign = vdupq_n_u64(1_u64 << 63);

        for block in chunks {
            let bp = block.as_ptr();
            let raw0 = vreinterpretq_u64_f64(vld1q_f64(bp));
            let raw1 = vreinterpretq_u64_f64(vld1q_f64(bp.add(2)));
            let raw2 = vreinterpretq_u64_f64(vld1q_f64(bp.add(4)));
            let raw3 = vreinterpretq_u64_f64(vld1q_f64(bp.add(6)));
            let raw4 = vreinterpretq_u64_f64(vld1q_f64(bp.add(8)));
            let raw5 = vreinterpretq_u64_f64(vld1q_f64(bp.add(10)));
            let raw6 = vreinterpretq_u64_f64(vld1q_f64(bp.add(12)));
            let raw7 = vreinterpretq_u64_f64(vld1q_f64(bp.add(14)));

            let pr_vec = vdupq_n_u64(prev_raw);
            let x0 = veorq_u64(raw0, vextq_u64::<1>(pr_vec, raw0));
            let x1 = veorq_u64(raw1, vextq_u64::<1>(raw0, raw1));
            let x2 = veorq_u64(raw2, vextq_u64::<1>(raw1, raw2));
            let x3 = veorq_u64(raw3, vextq_u64::<1>(raw2, raw3));
            let x4 = veorq_u64(raw4, vextq_u64::<1>(raw3, raw4));
            let x5 = veorq_u64(raw5, vextq_u64::<1>(raw4, raw5));
            let x6 = veorq_u64(raw6, vextq_u64::<1>(raw5, raw6));
            let x7 = veorq_u64(raw7, vextq_u64::<1>(raw6, raw7));

            let xor_or = horiz_or_u64x2(vorrq_u64(
                vorrq_u64(vorrq_u64(x0, x1), vorrq_u64(x2, x3)),
                vorrq_u64(vorrq_u64(x4, x5), vorrq_u64(x6, x7)),
            ));

            if xor_or == 0 {
                let hdr = MODE_REPEAT.to_le_bytes();
                dst[pos..pos + 2].copy_from_slice(&hdr);
                pos += 2;
                prev_d1 = 0;
                prev_d2 = 0;
                continue;
            }

            let mv0 = order_map_u64x2(raw0, sign);
            let mv1 = order_map_u64x2(raw1, sign);
            let mv2 = order_map_u64x2(raw2, sign);
            let mv3 = order_map_u64x2(raw3, sign);
            let mv4 = order_map_u64x2(raw4, sign);
            let mv5 = order_map_u64x2(raw5, sign);
            let mv6 = order_map_u64x2(raw6, sign);
            let mv7 = order_map_u64x2(raw7, sign);

            let pm_vec = vdupq_n_u64(prev_m);
            let d1_0 = vsubq_u64(mv0, vextq_u64::<1>(pm_vec, mv0));
            let d1_1 = vsubq_u64(mv1, vextq_u64::<1>(mv0, mv1));
            let d1_2 = vsubq_u64(mv2, vextq_u64::<1>(mv1, mv2));
            let d1_3 = vsubq_u64(mv3, vextq_u64::<1>(mv2, mv3));
            let d1_4 = vsubq_u64(mv4, vextq_u64::<1>(mv3, mv4));
            let d1_5 = vsubq_u64(mv5, vextq_u64::<1>(mv4, mv5));
            let d1_6 = vsubq_u64(mv6, vextq_u64::<1>(mv5, mv6));
            let d1_7 = vsubq_u64(mv7, vextq_u64::<1>(mv6, mv7));

            let pd1_vec = vdupq_n_u64(prev_d1);
            let d2_0 = vsubq_u64(d1_0, vextq_u64::<1>(pd1_vec, d1_0));
            let d2_1 = vsubq_u64(d1_1, vextq_u64::<1>(d1_0, d1_1));
            let d2_2 = vsubq_u64(d1_2, vextq_u64::<1>(d1_1, d1_2));
            let d2_3 = vsubq_u64(d1_3, vextq_u64::<1>(d1_2, d1_3));
            let d2_4 = vsubq_u64(d1_4, vextq_u64::<1>(d1_3, d1_4));
            let d2_5 = vsubq_u64(d1_5, vextq_u64::<1>(d1_4, d1_5));
            let d2_6 = vsubq_u64(d1_6, vextq_u64::<1>(d1_5, d1_6));
            let d2_7 = vsubq_u64(d1_7, vextq_u64::<1>(d1_6, d1_7));

            let pd2_vec = vdupq_n_u64(prev_d2);
            let zz3_0 = zigzag_u64x2(vsubq_u64(d2_0, vextq_u64::<1>(pd2_vec, d2_0)));
            let zz3_1 = zigzag_u64x2(vsubq_u64(d2_1, vextq_u64::<1>(d2_0, d2_1)));
            let zz3_2 = zigzag_u64x2(vsubq_u64(d2_2, vextq_u64::<1>(d2_1, d2_2)));
            let zz3_3 = zigzag_u64x2(vsubq_u64(d2_3, vextq_u64::<1>(d2_2, d2_3)));
            let zz3_4 = zigzag_u64x2(vsubq_u64(d2_4, vextq_u64::<1>(d2_3, d2_4)));
            let zz3_5 = zigzag_u64x2(vsubq_u64(d2_5, vextq_u64::<1>(d2_4, d2_5)));
            let zz3_6 = zigzag_u64x2(vsubq_u64(d2_6, vextq_u64::<1>(d2_5, d2_6)));
            let zz3_7 = zigzag_u64x2(vsubq_u64(d2_7, vextq_u64::<1>(d2_6, d2_7)));

            let zz2_0 = zigzag_u64x2(d2_0);
            let zz2_1 = zigzag_u64x2(d2_1);
            let zz2_2 = zigzag_u64x2(d2_2);
            let zz2_3 = zigzag_u64x2(d2_3);
            let zz2_4 = zigzag_u64x2(d2_4);
            let zz2_5 = zigzag_u64x2(d2_5);
            let zz2_6 = zigzag_u64x2(d2_6);
            let zz2_7 = zigzag_u64x2(d2_7);

            let zz3_or = horiz_or_u64x2(vorrq_u64(
                vorrq_u64(vorrq_u64(zz3_0, zz3_1), vorrq_u64(zz3_2, zz3_3)),
                vorrq_u64(vorrq_u64(zz3_4, zz3_5), vorrq_u64(zz3_6, zz3_7)),
            ));
            let zz2_or = horiz_or_u64x2(vorrq_u64(
                vorrq_u64(vorrq_u64(zz2_0, zz2_1), vorrq_u64(zz2_2, zz2_3)),
                vorrq_u64(vorrq_u64(zz2_4, zz2_5), vorrq_u64(zz2_6, zz2_7)),
            ));
            let d1_or = horiz_or_u64x2(vorrq_u64(
                vorrq_u64(vorrq_u64(d1_0, d1_1), vorrq_u64(d1_2, d1_3)),
                vorrq_u64(vorrq_u64(d1_4, d1_5), vorrq_u64(d1_6, d1_7)),
            ));

            let xor_tz = xor_or.trailing_zeros().min(63);
            let xor_w = (64 - xor_or.leading_zeros()).saturating_sub(xor_tz);
            let d3_w = if zz3_or == 0 {
                0
            } else {
                64 - zz3_or.leading_zeros()
            };
            let d2_w = if zz2_or == 0 {
                0
            } else {
                64 - zz2_or.leading_zeros()
            };

            let d1_tz = d1_or.trailing_zeros().min(63);
            let d1_sh = vdupq_n_s64(-(d1_tz as i64));
            let zz1_0 = zigzag_u64x2(vreinterpretq_u64_s64(vshlq_s64(
                vreinterpretq_s64_u64(d1_0),
                d1_sh,
            )));
            let zz1_1 = zigzag_u64x2(vreinterpretq_u64_s64(vshlq_s64(
                vreinterpretq_s64_u64(d1_1),
                d1_sh,
            )));
            let zz1_2 = zigzag_u64x2(vreinterpretq_u64_s64(vshlq_s64(
                vreinterpretq_s64_u64(d1_2),
                d1_sh,
            )));
            let zz1_3 = zigzag_u64x2(vreinterpretq_u64_s64(vshlq_s64(
                vreinterpretq_s64_u64(d1_3),
                d1_sh,
            )));
            let zz1_4 = zigzag_u64x2(vreinterpretq_u64_s64(vshlq_s64(
                vreinterpretq_s64_u64(d1_4),
                d1_sh,
            )));
            let zz1_5 = zigzag_u64x2(vreinterpretq_u64_s64(vshlq_s64(
                vreinterpretq_s64_u64(d1_5),
                d1_sh,
            )));
            let zz1_6 = zigzag_u64x2(vreinterpretq_u64_s64(vshlq_s64(
                vreinterpretq_s64_u64(d1_6),
                d1_sh,
            )));
            let zz1_7 = zigzag_u64x2(vreinterpretq_u64_s64(vshlq_s64(
                vreinterpretq_s64_u64(d1_7),
                d1_sh,
            )));

            let zz1_or = horiz_or_u64x2(vorrq_u64(
                vorrq_u64(vorrq_u64(zz1_0, zz1_1), vorrq_u64(zz1_2, zz1_3)),
                vorrq_u64(vorrq_u64(zz1_4, zz1_5), vorrq_u64(zz1_6, zz1_7)),
            ));
            let d1_w = if zz1_or == 0 {
                0
            } else {
                64 - zz1_or.leading_zeros()
            };

            let (mode, w, tz) = match predictor {
                LosslessPredictor::Xor => {
                    if xor_w < 64 {
                        (MODE_XOR_TZ, xor_w, xor_tz)
                    } else {
                        (MODE_RAW, 64, 0)
                    }
                }
                LosslessPredictor::Delta1 => {
                    if d1_w < 64 {
                        (MODE_DELTA1_TZ, d1_w, d1_tz)
                    } else {
                        (MODE_RAW, 64, 0)
                    }
                }
                LosslessPredictor::Delta2 => {
                    if d2_w < 64 {
                        (MODE_DELTA2, d2_w, 0)
                    } else {
                        (MODE_RAW, 64, 0)
                    }
                }
                LosslessPredictor::Delta3 => {
                    if d3_w < 64 {
                        (MODE_DELTA3, d3_w, 0)
                    } else {
                        (MODE_RAW, 64, 0)
                    }
                }
                LosslessPredictor::Auto => {
                    let mut bm = MODE_DELTA3;
                    let mut bw = d3_w;
                    let mut btz = 0_u32;

                    if d2_w < bw {
                        bm = MODE_DELTA2;
                        bw = d2_w;
                    }

                    if d1_w < bw {
                        bm = MODE_DELTA1_TZ;
                        bw = d1_w;
                        btz = d1_tz;
                    }

                    if xor_w < bw {
                        bm = MODE_XOR_TZ;
                        bw = xor_w;
                        btz = xor_tz;
                    }

                    if bw >= 63 {
                        (MODE_RAW, 64, 0)
                    } else {
                        (bm, bw, btz)
                    }
                }
                LosslessPredictor::Dfcm => unreachable!(),
            };

            let hdr_w = if mode == MODE_RAW { 0 } else { w };
            let hdr_word =
                (mode & 0x7) | (((hdr_w as u16) & 0x3F) << 3) | (((tz as u16) & 0x3F) << 9);
            dst[pos..pos + 2].copy_from_slice(&hdr_word.to_le_bytes());
            pos += 2;

            if mode == MODE_RAW {
                for &x in block {
                    dst[pos..pos + 8].copy_from_slice(&x.to_bits().to_le_bytes());
                    pos += 8;
                }
            } else if w > 0 {
                let mut payload = [0_u64; 16];
                let pp = payload.as_mut_ptr();

                match mode {
                    MODE_DELTA3 => {
                        vst1q_u64(pp, zz3_0);
                        vst1q_u64(pp.add(2), zz3_1);
                        vst1q_u64(pp.add(4), zz3_2);
                        vst1q_u64(pp.add(6), zz3_3);
                        vst1q_u64(pp.add(8), zz3_4);
                        vst1q_u64(pp.add(10), zz3_5);
                        vst1q_u64(pp.add(12), zz3_6);
                        vst1q_u64(pp.add(14), zz3_7);
                    }
                    MODE_DELTA2 => {
                        vst1q_u64(pp, zz2_0);
                        vst1q_u64(pp.add(2), zz2_1);
                        vst1q_u64(pp.add(4), zz2_2);
                        vst1q_u64(pp.add(6), zz2_3);
                        vst1q_u64(pp.add(8), zz2_4);
                        vst1q_u64(pp.add(10), zz2_5);
                        vst1q_u64(pp.add(12), zz2_6);
                        vst1q_u64(pp.add(14), zz2_7);
                    }
                    MODE_DELTA1_TZ => {
                        vst1q_u64(pp, zz1_0);
                        vst1q_u64(pp.add(2), zz1_1);
                        vst1q_u64(pp.add(4), zz1_2);
                        vst1q_u64(pp.add(6), zz1_3);
                        vst1q_u64(pp.add(8), zz1_4);
                        vst1q_u64(pp.add(10), zz1_5);
                        vst1q_u64(pp.add(12), zz1_6);
                        vst1q_u64(pp.add(14), zz1_7);
                    }
                    _ => {
                        let sh = vdupq_n_s64(-(tz as i64));
                        vst1q_u64(pp, vshlq_u64(x0, sh));
                        vst1q_u64(pp.add(2), vshlq_u64(x1, sh));
                        vst1q_u64(pp.add(4), vshlq_u64(x2, sh));
                        vst1q_u64(pp.add(6), vshlq_u64(x3, sh));
                        vst1q_u64(pp.add(8), vshlq_u64(x4, sh));
                        vst1q_u64(pp.add(10), vshlq_u64(x5, sh));
                        vst1q_u64(pp.add(12), vshlq_u64(x6, sh));
                        vst1q_u64(pp.add(14), vshlq_u64(x7, sh));
                    }
                }

                let pbytes = (w as usize) * 2;
                pack_16_u64(&payload, w, &mut dst[pos..pos + pbytes]);
                pos += pbytes;
            }

            prev_raw = vgetq_lane_u64::<1>(raw7);
            prev_m = vgetq_lane_u64::<1>(mv7);
            prev_d1 = vgetq_lane_u64::<1>(d1_7);
            prev_d2 = vgetq_lane_u64::<1>(d2_7);
        }
    }

    for &x in tail {
        dst[pos..pos + 8].copy_from_slice(&x.to_bits().to_le_bytes());
        pos += 8;
    }

    Ok(pos)
}

pub(crate) fn lossless_decompress_f64_into(
    src: &[u8],
    dst: &mut [f64],
    ws: &mut CompressWorkspace,
) -> Result<usize, CompressError> {
    if src.len() < LOSSLESS_HEADER_1D_LEN {
        return Err(CompressError::TruncatedInput);
    }

    if src[0..4] != LOSSLESS_MAGIC || src[4] != 1 || src[5] != 0 || src[6] != 1 {
        return portable::lossless_decompress_f64_into(src, dst, ws);
    }

    let n = u64::from_le_bytes([
        src[8], src[9], src[10], src[11], src[12], src[13], src[14], src[15],
    ]) as usize;

    if n < 19 {
        return portable::lossless_decompress_f64_into(src, dst, ws);
    }

    if dst.len() < n {
        return Err(CompressError::OutputBufferTooSmall {
            required: n,
            available: dst.len(),
        });
    }

    let mut pos = LOSSLESS_HEADER_1D_LEN;

    if pos + 24 > src.len() {
        return Err(CompressError::TruncatedInput);
    }

    let s0 = u64::from_le_bytes([
        src[16], src[17], src[18], src[19], src[20], src[21], src[22], src[23],
    ]);
    let s1 = u64::from_le_bytes([
        src[24], src[25], src[26], src[27], src[28], src[29], src[30], src[31],
    ]);
    let s2 = u64::from_le_bytes([
        src[32], src[33], src[34], src[35], src[36], src[37], src[38], src[39],
    ]);
    pos += 24;

    dst[0] = f64::from_bits(s0);
    dst[1] = f64::from_bits(s1);
    dst[2] = f64::from_bits(s2);

    let m0 = order_map_f64(s0);
    let m1 = order_map_f64(s1);
    let m2 = order_map_f64(s2);

    let mut p_raw = s2;
    let mut p_m = m2;
    let mut p_d1 = m2.wrapping_sub(m1);
    let mut p_d2 = p_d1.wrapping_sub(m1.wrapping_sub(m0));

    let (chunks, tail) = dst[3..n].as_chunks_mut::<16>();

    // SAFETY: NEON is mandatory on AArch64; slice bounds are checked before every read.
    unsafe {
        let sign = vdupq_n_u64(1_u64 << 63);

        for block in chunks {
            if pos + 2 > src.len() {
                return Err(CompressError::TruncatedInput);
            }

            let word = u16::from_le_bytes([src[pos], src[pos + 1]]);
            let mode = word & 0x7;
            let width = u32::from((word >> 3) & 0x3F);
            let tz = u32::from((word >> 9) & 0x3F);
            pos += 2;

            if mode == MODE_REPEAT {
                *block = [f64::from_bits(p_raw); 16];
                p_d1 = 0;
                p_d2 = 0;
                continue;
            }

            if mode == 5 {
                // DFCM mode uses the portable state machine.
                return portable::lossless_decompress_f64_into(src, dst, ws);
            }

            if mode == MODE_RAW {
                if pos + 128 > src.len() {
                    return Err(CompressError::TruncatedInput);
                }

                for slot in block.iter_mut() {
                    let bits = u64::from_le_bytes([
                        src[pos],
                        src[pos + 1],
                        src[pos + 2],
                        src[pos + 3],
                        src[pos + 4],
                        src[pos + 5],
                        src[pos + 6],
                        src[pos + 7],
                    ]);
                    pos += 8;
                    *slot = f64::from_bits(bits);
                    let m = order_map_f64(bits);
                    let d1 = m.wrapping_sub(p_m);
                    p_d2 = d1.wrapping_sub(p_d1);
                    p_d1 = d1;
                    p_m = m;
                    p_raw = bits;
                }

                continue;
            }

            if width > 63 || tz > 63 {
                return Err(CompressError::CorruptData);
            }

            let pbytes = (width as usize) * 2;

            if pos + pbytes > src.len() {
                return Err(CompressError::TruncatedInput);
            }

            let mut unpacked = [0_u64; 16];

            if width > 0 {
                unpack_16_u64(&src[pos..pos + pbytes], width, &mut unpacked);
                pos += pbytes;
            }

            match mode {
                MODE_DELTA3 => {
                    let mut m_arr = [0_u64; 16];

                    for i in 0..16 {
                        let d3 = zigzag_decode_u64(unpacked[i]) as u64;
                        p_d2 = p_d2.wrapping_add(d3);
                        p_d1 = p_d1.wrapping_add(p_d2);
                        p_m = p_m.wrapping_add(p_d1);
                        m_arr[i] = p_m;
                    }

                    // Vectorized NEON order_unmap + store for all 16 f64s!
                    let mp = m_arr.as_ptr();
                    let op = block.as_mut_ptr();

                    for k in (0..16).step_by(2) {
                        let mv = vld1q_u64(mp.add(k));
                        vst1q_f64(
                            op.add(k),
                            vreinterpretq_f64_u64(order_unmap_u64x2(mv, sign)),
                        );
                    }

                    p_raw = block[15].to_bits();
                }
                MODE_DELTA2 => {
                    let mut m_arr = [0_u64; 16];

                    for i in 0..16 {
                        let d2 = zigzag_decode_u64(unpacked[i]) as u64;
                        p_d1 = p_d1.wrapping_add(d2);
                        p_m = p_m.wrapping_add(p_d1);
                        m_arr[i] = p_m;
                        p_d2 = d2;
                    }

                    let mp = m_arr.as_ptr();
                    let op = block.as_mut_ptr();

                    for k in (0..16).step_by(2) {
                        let mv = vld1q_u64(mp.add(k));
                        vst1q_f64(
                            op.add(k),
                            vreinterpretq_f64_u64(order_unmap_u64x2(mv, sign)),
                        );
                    }

                    p_raw = block[15].to_bits();
                }
                MODE_DELTA1_TZ => {
                    let mut m_arr = [0_u64; 16];

                    for i in 0..16 {
                        let d1 = (zigzag_decode_u64(unpacked[i]) as u64) << tz;
                        p_m = p_m.wrapping_add(d1);
                        m_arr[i] = p_m;
                        p_d2 = d1.wrapping_sub(p_d1);
                        p_d1 = d1;
                    }

                    let mp = m_arr.as_ptr();
                    let op = block.as_mut_ptr();

                    for k in (0..16).step_by(2) {
                        let mv = vld1q_u64(mp.add(k));
                        vst1q_f64(
                            op.add(k),
                            vreinterpretq_f64_u64(order_unmap_u64x2(mv, sign)),
                        );
                    }

                    p_raw = block[15].to_bits();
                }
                MODE_XOR_TZ => {
                    for i in 0..16 {
                        let bits = p_raw ^ (unpacked[i] << tz);
                        block[i] = f64::from_bits(bits);
                        p_raw = bits;
                        let m = order_map_f64(bits);
                        let d1 = m.wrapping_sub(p_m);
                        p_d2 = d1.wrapping_sub(p_d1);
                        p_d1 = d1;
                        p_m = m;
                    }
                }
                _ => return Err(CompressError::CorruptData),
            }
        }
    }

    if !tail.is_empty() {
        if pos + tail.len() * 8 > src.len() {
            return Err(CompressError::TruncatedInput);
        }

        for slot in tail {
            let bits = u64::from_le_bytes([
                src[pos],
                src[pos + 1],
                src[pos + 2],
                src[pos + 3],
                src[pos + 4],
                src[pos + 5],
                src[pos + 6],
                src[pos + 7],
            ]);
            pos += 8;
            *slot = f64::from_bits(bits);
        }
    }

    Ok(n)
}

#[inline(always)]
unsafe fn zigzag_u32x4(v: uint32x4_t) -> uint32x4_t {
    // SAFETY: Caller guarantees AArch64 NEON is available.
    unsafe {
        let shl = vshlq_n_u32(v, 1);
        let shr = vreinterpretq_u32_s32(vshrq_n_s32(vreinterpretq_s32_u32(v), 31));
        veorq_u32(shl, shr)
    }
}

#[inline(always)]
unsafe fn horiz_or_u32x4(v: uint32x4_t) -> u32 {
    // SAFETY: Caller guarantees AArch64 NEON is available.
    unsafe {
        let p = vorrq_u32(v, vextq_u32::<2>(v, v));
        vgetq_lane_u32::<0>(p) | vgetq_lane_u32::<1>(p)
    }
}

pub(crate) fn lossless_compress_f32_into(
    predictor: LosslessPredictor,
    src: &[f32],
    dst: &mut [u8],
    ws: &mut CompressWorkspace,
) -> Result<usize, CompressError> {
    if predictor == LosslessPredictor::Dfcm
        || src.len() < 19
        || dst.len() < LosslessFloatCodec::max_compressed_len_f32(src.len())
    {
        return portable::lossless_compress_f32_into(predictor, src, dst, ws);
    }

    let n = src.len();
    dst[0..4].copy_from_slice(&LOSSLESS_MAGIC);
    dst[4] = 1;
    dst[5] = 1;
    dst[6] = 1;
    dst[7] = 0;
    dst[8..16].copy_from_slice(&(n as u64).to_le_bytes());

    let s0 = src[0].to_bits();
    let s1 = src[1].to_bits();
    let s2 = src[2].to_bits();
    dst[16..20].copy_from_slice(&s0.to_le_bytes());
    dst[20..24].copy_from_slice(&s1.to_le_bytes());
    dst[24..28].copy_from_slice(&s2.to_le_bytes());

    let mut pos = 28_usize;
    let m0 = order_map_f32(s0);
    let m1 = order_map_f32(s1);
    let m2 = order_map_f32(s2);

    let mut prev_raw = s2;
    let mut prev_m = m2;
    let mut prev_d1 = m2.wrapping_sub(m1);
    let mut prev_d2 = prev_d1.wrapping_sub(m1.wrapping_sub(m0));

    let (chunks, tail) = src[3..].as_chunks::<16>();

    // SAFETY: NEON is mandatory on AArch64; `dst` length validated up-front.
    unsafe {
        let sign = vdupq_n_u32(1_u32 << 31);

        for block in chunks {
            let bp = block.as_ptr();
            let raw0 = vreinterpretq_u32_f32(vld1q_f32(bp));
            let raw1 = vreinterpretq_u32_f32(vld1q_f32(bp.add(4)));
            let raw2 = vreinterpretq_u32_f32(vld1q_f32(bp.add(8)));
            let raw3 = vreinterpretq_u32_f32(vld1q_f32(bp.add(12)));

            let pr_vec = vdupq_n_u32(prev_raw);
            let x0 = veorq_u32(raw0, vextq_u32::<3>(pr_vec, raw0));
            let x1 = veorq_u32(raw1, vextq_u32::<3>(raw0, raw1));
            let x2 = veorq_u32(raw2, vextq_u32::<3>(raw1, raw2));
            let x3 = veorq_u32(raw3, vextq_u32::<3>(raw2, raw3));

            let xor_or = horiz_or_u32x4(vorrq_u32(vorrq_u32(x0, x1), vorrq_u32(x2, x3)));

            if xor_or == 0 {
                dst[pos..pos + 2].copy_from_slice(&MODE_REPEAT.to_le_bytes());
                pos += 2;
                prev_d1 = 0;
                prev_d2 = 0;
                continue;
            }

            let mv0 = order_map_u32x4(raw0, sign);
            let mv1 = order_map_u32x4(raw1, sign);
            let mv2 = order_map_u32x4(raw2, sign);
            let mv3 = order_map_u32x4(raw3, sign);

            let pm_vec = vdupq_n_u32(prev_m);
            let d1_0 = vsubq_u32(mv0, vextq_u32::<3>(pm_vec, mv0));
            let d1_1 = vsubq_u32(mv1, vextq_u32::<3>(mv0, mv1));
            let d1_2 = vsubq_u32(mv2, vextq_u32::<3>(mv1, mv2));
            let d1_3 = vsubq_u32(mv3, vextq_u32::<3>(mv2, mv3));

            let pd1_vec = vdupq_n_u32(prev_d1);
            let d2_0 = vsubq_u32(d1_0, vextq_u32::<3>(pd1_vec, d1_0));
            let d2_1 = vsubq_u32(d1_1, vextq_u32::<3>(d1_0, d1_1));
            let d2_2 = vsubq_u32(d1_2, vextq_u32::<3>(d1_1, d1_2));
            let d2_3 = vsubq_u32(d1_3, vextq_u32::<3>(d1_2, d1_3));

            let pd2_vec = vdupq_n_u32(prev_d2);
            let zz3_0 = zigzag_u32x4(vsubq_u32(d2_0, vextq_u32::<3>(pd2_vec, d2_0)));
            let zz3_1 = zigzag_u32x4(vsubq_u32(d2_1, vextq_u32::<3>(d2_0, d2_1)));
            let zz3_2 = zigzag_u32x4(vsubq_u32(d2_2, vextq_u32::<3>(d2_1, d2_2)));
            let zz3_3 = zigzag_u32x4(vsubq_u32(d2_3, vextq_u32::<3>(d2_2, d2_3)));

            let zz2_0 = zigzag_u32x4(d2_0);
            let zz2_1 = zigzag_u32x4(d2_1);
            let zz2_2 = zigzag_u32x4(d2_2);
            let zz2_3 = zigzag_u32x4(d2_3);

            let zz3_or =
                horiz_or_u32x4(vorrq_u32(vorrq_u32(zz3_0, zz3_1), vorrq_u32(zz3_2, zz3_3)));
            let zz2_or =
                horiz_or_u32x4(vorrq_u32(vorrq_u32(zz2_0, zz2_1), vorrq_u32(zz2_2, zz2_3)));
            let d1_or = horiz_or_u32x4(vorrq_u32(vorrq_u32(d1_0, d1_1), vorrq_u32(d1_2, d1_3)));

            let xor_tz = xor_or.trailing_zeros().min(31);
            let xor_w = (32 - xor_or.leading_zeros()).saturating_sub(xor_tz);
            let d3_w = if zz3_or == 0 {
                0
            } else {
                32 - zz3_or.leading_zeros()
            };
            let d2_w = if zz2_or == 0 {
                0
            } else {
                32 - zz2_or.leading_zeros()
            };

            let d1_tz = d1_or.trailing_zeros().min(31);
            let d1_sh = vdupq_n_s32(-(d1_tz as i32));
            let zz1_0 = zigzag_u32x4(vreinterpretq_u32_s32(vshlq_s32(
                vreinterpretq_s32_u32(d1_0),
                d1_sh,
            )));
            let zz1_1 = zigzag_u32x4(vreinterpretq_u32_s32(vshlq_s32(
                vreinterpretq_s32_u32(d1_1),
                d1_sh,
            )));
            let zz1_2 = zigzag_u32x4(vreinterpretq_u32_s32(vshlq_s32(
                vreinterpretq_s32_u32(d1_2),
                d1_sh,
            )));
            let zz1_3 = zigzag_u32x4(vreinterpretq_u32_s32(vshlq_s32(
                vreinterpretq_s32_u32(d1_3),
                d1_sh,
            )));
            let zz1_or =
                horiz_or_u32x4(vorrq_u32(vorrq_u32(zz1_0, zz1_1), vorrq_u32(zz1_2, zz1_3)));
            let d1_w = if zz1_or == 0 {
                0
            } else {
                32 - zz1_or.leading_zeros()
            };

            let (mode, w, tz) = match predictor {
                LosslessPredictor::Xor => {
                    if xor_w < 32 {
                        (MODE_XOR_TZ, xor_w, xor_tz)
                    } else {
                        (MODE_RAW, 32, 0)
                    }
                }
                LosslessPredictor::Delta1 => {
                    if d1_w < 32 {
                        (MODE_DELTA1_TZ, d1_w, d1_tz)
                    } else {
                        (MODE_RAW, 32, 0)
                    }
                }
                LosslessPredictor::Delta2 => {
                    if d2_w < 32 {
                        (MODE_DELTA2, d2_w, 0)
                    } else {
                        (MODE_RAW, 32, 0)
                    }
                }
                LosslessPredictor::Delta3 => {
                    if d3_w < 32 {
                        (MODE_DELTA3, d3_w, 0)
                    } else {
                        (MODE_RAW, 32, 0)
                    }
                }
                LosslessPredictor::Auto => {
                    let mut bm = MODE_DELTA3;
                    let mut bw = d3_w;
                    let mut btz = 0_u32;

                    if d2_w < bw {
                        bm = MODE_DELTA2;
                        bw = d2_w;
                    }

                    if d1_w < bw {
                        bm = MODE_DELTA1_TZ;
                        bw = d1_w;
                        btz = d1_tz;
                    }

                    if xor_w < bw {
                        bm = MODE_XOR_TZ;
                        bw = xor_w;
                        btz = xor_tz;
                    }

                    if bw >= 31 {
                        (MODE_RAW, 32, 0)
                    } else {
                        (bm, bw, btz)
                    }
                }
                LosslessPredictor::Dfcm => unreachable!(),
            };

            let hdr_w = if mode == MODE_RAW { 0 } else { w };
            let hdr_word =
                (mode & 0x7) | (((hdr_w as u16) & 0x1F) << 3) | (((tz as u16) & 0x1F) << 8);
            dst[pos..pos + 2].copy_from_slice(&hdr_word.to_le_bytes());
            pos += 2;

            if mode == MODE_RAW {
                for &x in block {
                    dst[pos..pos + 4].copy_from_slice(&x.to_bits().to_le_bytes());
                    pos += 4;
                }
            } else if w > 0 {
                let mut payload = [0_u32; 16];
                let pp = payload.as_mut_ptr();

                match mode {
                    MODE_DELTA3 => {
                        vst1q_u32(pp, zz3_0);
                        vst1q_u32(pp.add(4), zz3_1);
                        vst1q_u32(pp.add(8), zz3_2);
                        vst1q_u32(pp.add(12), zz3_3);
                    }
                    MODE_DELTA2 => {
                        vst1q_u32(pp, zz2_0);
                        vst1q_u32(pp.add(4), zz2_1);
                        vst1q_u32(pp.add(8), zz2_2);
                        vst1q_u32(pp.add(12), zz2_3);
                    }
                    MODE_DELTA1_TZ => {
                        vst1q_u32(pp, zz1_0);
                        vst1q_u32(pp.add(4), zz1_1);
                        vst1q_u32(pp.add(8), zz1_2);
                        vst1q_u32(pp.add(12), zz1_3);
                    }
                    _ => {
                        let sh = vdupq_n_s32(-(tz as i32));
                        vst1q_u32(pp, vshlq_u32(x0, sh));
                        vst1q_u32(pp.add(4), vshlq_u32(x1, sh));
                        vst1q_u32(pp.add(8), vshlq_u32(x2, sh));
                        vst1q_u32(pp.add(12), vshlq_u32(x3, sh));
                    }
                }

                let pbytes = (w as usize) * 2;
                pack_16_u32(&payload, w, &mut dst[pos..pos + pbytes]);
                pos += pbytes;
            }

            prev_raw = vgetq_lane_u32::<3>(raw3);
            prev_m = vgetq_lane_u32::<3>(mv3);
            prev_d1 = vgetq_lane_u32::<3>(d1_3);
            prev_d2 = vgetq_lane_u32::<3>(d2_3);
        }
    }

    for &x in tail {
        dst[pos..pos + 4].copy_from_slice(&x.to_bits().to_le_bytes());
        pos += 4;
    }

    Ok(pos)
}

pub(crate) fn lossless_decompress_f32_into(
    src: &[u8],
    dst: &mut [f32],
    ws: &mut CompressWorkspace,
) -> Result<usize, CompressError> {
    if src.len() < LOSSLESS_HEADER_1D_LEN {
        return Err(CompressError::TruncatedInput);
    }

    if src[0..4] != LOSSLESS_MAGIC || src[4] != 1 || src[5] != 1 || src[6] != 1 {
        return portable::lossless_decompress_f32_into(src, dst, ws);
    }

    let n = u64::from_le_bytes([
        src[8], src[9], src[10], src[11], src[12], src[13], src[14], src[15],
    ]) as usize;

    if n < 19 {
        return portable::lossless_decompress_f32_into(src, dst, ws);
    }

    if dst.len() < n {
        return Err(CompressError::OutputBufferTooSmall {
            required: n,
            available: dst.len(),
        });
    }

    let mut pos = LOSSLESS_HEADER_1D_LEN;

    if pos + 12 > src.len() {
        return Err(CompressError::TruncatedInput);
    }

    let s0 = u32::from_le_bytes([src[16], src[17], src[18], src[19]]);
    let s1 = u32::from_le_bytes([src[20], src[21], src[22], src[23]]);
    let s2 = u32::from_le_bytes([src[24], src[25], src[26], src[27]]);
    pos += 12;

    dst[0] = f32::from_bits(s0);
    dst[1] = f32::from_bits(s1);
    dst[2] = f32::from_bits(s2);

    let m0 = order_map_f32(s0);
    let m1 = order_map_f32(s1);
    let m2 = order_map_f32(s2);

    let mut p_raw = s2;
    let mut p_m = m2;
    let mut p_d1 = m2.wrapping_sub(m1);
    let mut p_d2 = p_d1.wrapping_sub(m1.wrapping_sub(m0));

    let (chunks, tail) = dst[3..n].as_chunks_mut::<16>();

    // SAFETY: NEON is mandatory on AArch64; slice bounds are checked before every read.
    unsafe {
        let sign = vdupq_n_u32(1_u32 << 31);

        for block in chunks {
            if pos + 2 > src.len() {
                return Err(CompressError::TruncatedInput);
            }

            let word = u16::from_le_bytes([src[pos], src[pos + 1]]);
            let mode = word & 0x7;
            let width = u32::from((word >> 3) & 0x1F);
            let tz = u32::from((word >> 8) & 0x1F);
            pos += 2;

            if mode == MODE_REPEAT {
                *block = [f32::from_bits(p_raw); 16];
                p_d1 = 0;
                p_d2 = 0;
                continue;
            }

            if mode == 5 {
                return portable::lossless_decompress_f32_into(src, dst, ws);
            }

            if mode == MODE_RAW {
                if pos + 64 > src.len() {
                    return Err(CompressError::TruncatedInput);
                }

                for slot in block.iter_mut() {
                    let bits =
                        u32::from_le_bytes([src[pos], src[pos + 1], src[pos + 2], src[pos + 3]]);
                    pos += 4;
                    *slot = f32::from_bits(bits);
                    let m = order_map_f32(bits);
                    let d1 = m.wrapping_sub(p_m);
                    p_d2 = d1.wrapping_sub(p_d1);
                    p_d1 = d1;
                    p_m = m;
                    p_raw = bits;
                }

                continue;
            }

            if width > 31 || tz > 31 {
                return Err(CompressError::CorruptData);
            }

            let pbytes = (width as usize) * 2;

            if pos + pbytes > src.len() {
                return Err(CompressError::TruncatedInput);
            }

            let mut unpacked = [0_u32; 16];

            if width > 0 {
                unpack_16_u32(&src[pos..pos + pbytes], width, &mut unpacked);
                pos += pbytes;
            }

            match mode {
                MODE_DELTA3 => {
                    let mut m_arr = [0_u32; 16];

                    for i in 0..16 {
                        let d3 = zigzag_decode_u32(unpacked[i]) as u32;
                        p_d2 = p_d2.wrapping_add(d3);
                        p_d1 = p_d1.wrapping_add(p_d2);
                        p_m = p_m.wrapping_add(p_d1);
                        m_arr[i] = p_m;
                    }

                    let mp = m_arr.as_ptr();
                    let op = block.as_mut_ptr();

                    for k in (0..16).step_by(4) {
                        let mv = vld1q_u32(mp.add(k));
                        vst1q_f32(
                            op.add(k),
                            vreinterpretq_f32_u32(order_unmap_u32x4(mv, sign)),
                        );
                    }

                    p_raw = block[15].to_bits();
                }
                MODE_DELTA2 => {
                    let mut m_arr = [0_u32; 16];

                    for i in 0..16 {
                        let d2 = zigzag_decode_u32(unpacked[i]) as u32;
                        p_d1 = p_d1.wrapping_add(d2);
                        p_m = p_m.wrapping_add(p_d1);
                        m_arr[i] = p_m;
                        p_d2 = d2;
                    }

                    let mp = m_arr.as_ptr();
                    let op = block.as_mut_ptr();

                    for k in (0..16).step_by(4) {
                        let mv = vld1q_u32(mp.add(k));
                        vst1q_f32(
                            op.add(k),
                            vreinterpretq_f32_u32(order_unmap_u32x4(mv, sign)),
                        );
                    }

                    p_raw = block[15].to_bits();
                }
                MODE_DELTA1_TZ => {
                    let mut m_arr = [0_u32; 16];

                    for i in 0..16 {
                        let d1 = (zigzag_decode_u32(unpacked[i]) as u32) << tz;
                        p_m = p_m.wrapping_add(d1);
                        m_arr[i] = p_m;
                        p_d2 = d1.wrapping_sub(p_d1);
                        p_d1 = d1;
                    }

                    let mp = m_arr.as_ptr();
                    let op = block.as_mut_ptr();

                    for k in (0..16).step_by(4) {
                        let mv = vld1q_u32(mp.add(k));
                        vst1q_f32(
                            op.add(k),
                            vreinterpretq_f32_u32(order_unmap_u32x4(mv, sign)),
                        );
                    }

                    p_raw = block[15].to_bits();
                }
                MODE_XOR_TZ => {
                    for i in 0..16 {
                        let bits = p_raw ^ (unpacked[i] << tz);
                        block[i] = f32::from_bits(bits);
                        p_raw = bits;
                        let m = order_map_f32(bits);
                        let d1 = m.wrapping_sub(p_m);
                        p_d2 = d1.wrapping_sub(p_d1);
                        p_d1 = d1;
                        p_m = m;
                    }
                }
                _ => return Err(CompressError::CorruptData),
            }
        }
    }

    if !tail.is_empty() {
        if pos + tail.len() * 4 > src.len() {
            return Err(CompressError::TruncatedInput);
        }

        for slot in tail {
            let bits = u32::from_le_bytes([src[pos], src[pos + 1], src[pos + 2], src[pos + 3]]);
            pos += 4;
            *slot = f32::from_bits(bits);
        }
    }

    Ok(n)
}

//! Portable fallback kernels for `broomstick_simd::compress`.
#![forbid(unsafe_code)]
#![allow(dead_code)]

use broomstick_core::compress::{
    CompressError, CompressWorkspace, ErrorBound, LosslessFloatCodec, LosslessPredictor,
    ZfpBlockCodec, fwd_lift_4_i32 as core_fwd_4_i32, fwd_lift_4_i64 as core_fwd_4_i64,
    fwd_lift_4x4_i32 as core_fwd_4x4_i32, fwd_lift_4x4_i64 as core_fwd_4x4_i64,
    inv_lift_4_i32 as core_inv_4_i32, inv_lift_4_i64 as core_inv_4_i64,
    inv_lift_4x4_i32 as core_inv_4x4_i32, inv_lift_4x4_i64 as core_inv_4x4_i64, order_map_f32,
    order_map_f64, order_unmap_f32, order_unmap_f64,
};

#[inline]
pub(crate) fn fwd_lift_4_i64_batch(blocks: &mut [[i64; 4]]) {
    for b in blocks {
        core_fwd_4_i64(b);
    }
}

#[inline]
pub(crate) fn inv_lift_4_i64_batch(blocks: &mut [[i64; 4]]) {
    for b in blocks {
        core_inv_4_i64(b);
    }
}

#[inline]
pub(crate) fn fwd_lift_4x4_i64(block: &mut [i64; 16]) {
    core_fwd_4x4_i64(block);
}

#[inline]
pub(crate) fn inv_lift_4x4_i64(block: &mut [i64; 16]) {
    core_inv_4x4_i64(block);
}

#[inline]
pub(crate) fn fwd_lift_4x4_i64_batch(blocks: &mut [[i64; 16]]) {
    for b in blocks {
        core_fwd_4x4_i64(b);
    }
}

#[inline]
pub(crate) fn inv_lift_4x4_i64_batch(blocks: &mut [[i64; 16]]) {
    for b in blocks {
        core_inv_4x4_i64(b);
    }
}

#[inline]
pub(crate) fn fwd_lift_4_i32_batch(blocks: &mut [[i32; 4]]) {
    for b in blocks {
        core_fwd_4_i32(b);
    }
}

#[inline]
pub(crate) fn inv_lift_4_i32_batch(blocks: &mut [[i32; 4]]) {
    for b in blocks {
        core_inv_4_i32(b);
    }
}

#[inline]
pub(crate) fn fwd_lift_4x4_i32(block: &mut [i32; 16]) {
    core_fwd_4x4_i32(block);
}

#[inline]
pub(crate) fn inv_lift_4x4_i32(block: &mut [i32; 16]) {
    core_inv_4x4_i32(block);
}

#[inline]
pub(crate) fn fwd_lift_4x4_i32_batch(blocks: &mut [[i32; 16]]) {
    for b in blocks {
        core_fwd_4x4_i32(b);
    }
}

#[inline]
pub(crate) fn inv_lift_4x4_i32_batch(blocks: &mut [[i32; 16]]) {
    for b in blocks {
        core_inv_4x4_i32(b);
    }
}

#[inline]
pub(crate) fn xor_delta_encode_u64(src: &[u64], dst: &mut [u64], init: u64) {
    assert_eq!(src.len(), dst.len());

    let mut prev = init;

    for (&v, out) in src.iter().zip(dst.iter_mut()) {
        *out = v ^ prev;
        prev = v;
    }
}

#[inline]
pub(crate) fn xor_delta_decode_u64(src: &[u64], dst: &mut [u64], init: u64) {
    assert_eq!(src.len(), dst.len());

    let mut prev = init;

    for (&v, out) in src.iter().zip(dst.iter_mut()) {
        prev ^= v;
        *out = prev;
    }
}

#[inline]
pub(crate) fn xor_delta_encode_u32(src: &[u32], dst: &mut [u32], init: u32) {
    assert_eq!(src.len(), dst.len());

    let mut prev = init;

    for (&v, out) in src.iter().zip(dst.iter_mut()) {
        *out = v ^ prev;
        prev = v;
    }
}

#[inline]
pub(crate) fn xor_delta_decode_u32(src: &[u32], dst: &mut [u32], init: u32) {
    assert_eq!(src.len(), dst.len());

    let mut prev = init;

    for (&v, out) in src.iter().zip(dst.iter_mut()) {
        prev ^= v;
        *out = prev;
    }
}

#[inline]
pub(crate) fn order_map_f64_slice(src: &[f64], dst: &mut [u64]) {
    assert_eq!(src.len(), dst.len());

    for (&x, out) in src.iter().zip(dst.iter_mut()) {
        *out = order_map_f64(x.to_bits());
    }
}

#[inline]
pub(crate) fn order_unmap_f64_slice(src: &[u64], dst: &mut [f64]) {
    assert_eq!(src.len(), dst.len());

    for (&m, out) in src.iter().zip(dst.iter_mut()) {
        *out = f64::from_bits(order_unmap_f64(m));
    }
}

#[inline]
pub(crate) fn order_map_f32_slice(src: &[f32], dst: &mut [u32]) {
    assert_eq!(src.len(), dst.len());

    for (&x, out) in src.iter().zip(dst.iter_mut()) {
        *out = order_map_f32(x.to_bits());
    }
}

#[inline]
pub(crate) fn order_unmap_f32_slice(src: &[u32], dst: &mut [f32]) {
    assert_eq!(src.len(), dst.len());

    for (&m, out) in src.iter().zip(dst.iter_mut()) {
        *out = f32::from_bits(order_unmap_f32(m));
    }
}

#[inline]
pub(crate) fn zfp_compress_f64_into(
    bound: ErrorBound,
    src: &[f64],
    dst: &mut [u8],
    ws: &mut CompressWorkspace,
) -> Result<usize, CompressError> {
    ZfpBlockCodec::new(bound)?.compress_f64_into(src, dst, ws)
}

#[inline]
pub(crate) fn zfp_decompress_f64_into(
    src: &[u8],
    dst: &mut [f64],
    ws: &mut CompressWorkspace,
) -> Result<usize, CompressError> {
    ZfpBlockCodec::decompress_f64_into(src, dst, ws)
}

#[inline]
pub(crate) fn zfp_compress_f32_into(
    bound: ErrorBound,
    src: &[f32],
    dst: &mut [u8],
    ws: &mut CompressWorkspace,
) -> Result<usize, CompressError> {
    ZfpBlockCodec::new(bound)?.compress_f32_into(src, dst, ws)
}

#[inline]
pub(crate) fn zfp_decompress_f32_into(
    src: &[u8],
    dst: &mut [f32],
    ws: &mut CompressWorkspace,
) -> Result<usize, CompressError> {
    ZfpBlockCodec::decompress_f32_into(src, dst, ws)
}

#[inline]
pub(crate) fn zfp_compress_2d_f64_into(
    bound: ErrorBound,
    src: &[f64],
    nx: usize,
    ny: usize,
    dst: &mut [u8],
    ws: &mut CompressWorkspace,
) -> Result<usize, CompressError> {
    ZfpBlockCodec::new(bound)?.compress_2d_f64_into(src, nx, ny, dst, ws)
}

#[inline]
pub(crate) fn zfp_decompress_2d_f64_into(
    src: &[u8],
    dst: &mut [f64],
    ws: &mut CompressWorkspace,
) -> Result<(usize, usize), CompressError> {
    ZfpBlockCodec::decompress_2d_f64_into(src, dst, ws)
}

#[inline]
pub(crate) fn lossless_compress_f64_into(
    predictor: LosslessPredictor,
    src: &[f64],
    dst: &mut [u8],
    ws: &mut CompressWorkspace,
) -> Result<usize, CompressError> {
    LosslessFloatCodec::with_predictor(predictor).compress_f64_into(src, dst, ws)
}

#[inline]
pub(crate) fn lossless_decompress_f64_into(
    src: &[u8],
    dst: &mut [f64],
    ws: &mut CompressWorkspace,
) -> Result<usize, CompressError> {
    LosslessFloatCodec::decompress_f64_into(src, dst, ws)
}

#[inline]
pub(crate) fn lossless_compress_f32_into(
    predictor: LosslessPredictor,
    src: &[f32],
    dst: &mut [u8],
    ws: &mut CompressWorkspace,
) -> Result<usize, CompressError> {
    LosslessFloatCodec::with_predictor(predictor).compress_f32_into(src, dst, ws)
}

#[inline]
pub(crate) fn lossless_decompress_f32_into(
    src: &[u8],
    dst: &mut [f32],
    ws: &mut CompressWorkspace,
) -> Result<usize, CompressError> {
    LosslessFloatCodec::decompress_f32_into(src, dst, ws)
}

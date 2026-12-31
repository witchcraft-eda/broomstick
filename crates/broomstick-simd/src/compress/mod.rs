//! SIMD-accelerated floating-point compression kernels (`aarch64` NEON, `x86_64`
//! AVX2 / AVX-512F, and portable fallback), producing wire streams bit-for-bit
//! identical to [`broomstick_core::compress`].
//!
//! Every entry point is `#![no_std]` and performs zero heap allocations when given
//! caller-owned output buffers and a reusable [`CompressWorkspace`].

#[cfg(all(target_arch = "aarch64", not(miri)))]
mod neon;
mod portable;
#[cfg(all(target_arch = "x86_64", not(miri)))]
mod x86_64;

#[cfg(all(target_arch = "aarch64", not(miri)))]
use neon as backend;
#[cfg(any(miri, not(any(target_arch = "aarch64", target_arch = "x86_64"))))]
use portable as backend;
#[cfg(all(target_arch = "x86_64", not(miri)))]
use x86_64 as backend;

pub use broomstick_core::compress::{
    CompressError, CompressWorkspace, ErrorBound, LosslessFloatCodec, LosslessFloatStream,
    LosslessPredictor, ZfpBlockCodec, ZfpCompressor,
};

use crate::LengthMismatch;

/// Forward 4-point Lindstrom orthogonal lifting transform over a batch of 1D `i64` blocks.
#[inline]
pub fn fwd_lift_4_i64_batch(blocks: &mut [[i64; 4]]) {
    backend::fwd_lift_4_i64_batch(blocks);
}

/// Inverse 4-point Lindstrom orthogonal lifting transform over a batch of 1D `i64` blocks.
#[inline]
pub fn inv_lift_4_i64_batch(blocks: &mut [[i64; 4]]) {
    backend::inv_lift_4_i64_batch(blocks);
}

/// Forward separable 2D `4 × 4` orthogonal lifting transform on `i64` using SIMD.
#[inline]
pub fn fwd_lift_4x4_i64(block: &mut [i64; 16]) {
    backend::fwd_lift_4x4_i64(block);
}

/// Inverse separable 2D `4 × 4` orthogonal lifting transform on `i64` using SIMD.
#[inline]
pub fn inv_lift_4x4_i64(block: &mut [i64; 16]) {
    backend::inv_lift_4x4_i64(block);
}

/// Forward separable 2D `4 × 4` orthogonal lifting transform over a batch of `i64` blocks.
#[inline]
pub fn fwd_lift_4x4_i64_batch(blocks: &mut [[i64; 16]]) {
    backend::fwd_lift_4x4_i64_batch(blocks);
}

/// Inverse separable 2D `4 × 4` orthogonal lifting transform over a batch of `i64` blocks.
#[inline]
pub fn inv_lift_4x4_i64_batch(blocks: &mut [[i64; 16]]) {
    backend::inv_lift_4x4_i64_batch(blocks);
}

/// Forward 4-point Lindstrom orthogonal lifting transform over a batch of 1D `i32` blocks.
#[inline]
pub fn fwd_lift_4_i32_batch(blocks: &mut [[i32; 4]]) {
    backend::fwd_lift_4_i32_batch(blocks);
}

/// Inverse 4-point Lindstrom orthogonal lifting transform over a batch of 1D `i32` blocks.
#[inline]
pub fn inv_lift_4_i32_batch(blocks: &mut [[i32; 4]]) {
    backend::inv_lift_4_i32_batch(blocks);
}

/// Forward separable 2D `4 × 4` orthogonal lifting transform on `i32` using SIMD.
#[inline]
pub fn fwd_lift_4x4_i32(block: &mut [i32; 16]) {
    backend::fwd_lift_4x4_i32(block);
}

/// Inverse separable 2D `4 × 4` orthogonal lifting transform on `i32` using SIMD.
#[inline]
pub fn inv_lift_4x4_i32(block: &mut [i32; 16]) {
    backend::inv_lift_4x4_i32(block);
}

/// Forward separable 2D `4 × 4` orthogonal lifting transform over a batch of `i32` blocks.
#[inline]
pub fn fwd_lift_4x4_i32_batch(blocks: &mut [[i32; 16]]) {
    backend::fwd_lift_4x4_i32_batch(blocks);
}

/// Inverse separable 2D `4 × 4` orthogonal lifting transform over a batch of `i32` blocks.
#[inline]
pub fn inv_lift_4x4_i32_batch(blocks: &mut [[i32; 16]]) {
    backend::inv_lift_4x4_i32_batch(blocks);
}

/// Vectorized XOR-delta encode `dst[i] = src[i] ^ prev` (`prev = init` at `i = 0`) for `u64`.
///
/// # Errors
///
/// Returns [`LengthMismatch`] without modifying `dst` if `src.len() != dst.len()`.
#[inline]
pub fn xor_delta_encode_u64(src: &[u64], dst: &mut [u64], init: u64) -> Result<(), LengthMismatch> {
    LengthMismatch::check(src.len(), dst.len())?;
    backend::xor_delta_encode_u64(src, dst, init);
    Ok(())
}

/// Vectorized prefix-XOR decode inverse of [`xor_delta_encode_u64`].
///
/// # Errors
///
/// Returns [`LengthMismatch`] without modifying `dst` if `src.len() != dst.len()`.
#[inline]
pub fn xor_delta_decode_u64(src: &[u64], dst: &mut [u64], init: u64) -> Result<(), LengthMismatch> {
    LengthMismatch::check(src.len(), dst.len())?;
    backend::xor_delta_decode_u64(src, dst, init);
    Ok(())
}

/// Vectorized XOR-delta encode `dst[i] = src[i] ^ prev` (`prev = init` at `i = 0`) for `u32`.
///
/// # Errors
///
/// Returns [`LengthMismatch`] without modifying `dst` if `src.len() != dst.len()`.
#[inline]
pub fn xor_delta_encode_u32(src: &[u32], dst: &mut [u32], init: u32) -> Result<(), LengthMismatch> {
    LengthMismatch::check(src.len(), dst.len())?;
    backend::xor_delta_encode_u32(src, dst, init);
    Ok(())
}

/// Vectorized prefix-XOR decode inverse of [`xor_delta_encode_u32`].
///
/// # Errors
///
/// Returns [`LengthMismatch`] without modifying `dst` if `src.len() != dst.len()`.
#[inline]
pub fn xor_delta_decode_u32(src: &[u32], dst: &mut [u32], init: u32) -> Result<(), LengthMismatch> {
    LengthMismatch::check(src.len(), dst.len())?;
    backend::xor_delta_decode_u32(src, dst, init);
    Ok(())
}

/// Vectorized order-preserving IEEE-754 `f64` bit mapping into `u64`.
///
/// # Errors
///
/// Returns [`LengthMismatch`] without modifying `dst` if `src.len() != dst.len()`.
#[inline]
pub fn order_map_f64_into(src: &[f64], dst: &mut [u64]) -> Result<(), LengthMismatch> {
    LengthMismatch::check(src.len(), dst.len())?;
    backend::order_map_f64_slice(src, dst);
    Ok(())
}

/// Exact SIMD inverse of [`order_map_f64_into`].
///
/// # Errors
///
/// Returns [`LengthMismatch`] without modifying `dst` if `src.len() != dst.len()`.
#[inline]
pub fn order_unmap_f64_into(src: &[u64], dst: &mut [f64]) -> Result<(), LengthMismatch> {
    LengthMismatch::check(src.len(), dst.len())?;
    backend::order_unmap_f64_slice(src, dst);
    Ok(())
}

/// Vectorized order-preserving IEEE-754 `f32` bit mapping into `u32`.
///
/// # Errors
///
/// Returns [`LengthMismatch`] without modifying `dst` if `src.len() != dst.len()`.
#[inline]
pub fn order_map_f32_into(src: &[f32], dst: &mut [u32]) -> Result<(), LengthMismatch> {
    LengthMismatch::check(src.len(), dst.len())?;
    backend::order_map_f32_slice(src, dst);
    Ok(())
}

/// Exact SIMD inverse of [`order_map_f32_into`].
///
/// # Errors
///
/// Returns [`LengthMismatch`] without modifying `dst` if `src.len() != dst.len()`.
#[inline]
pub fn order_unmap_f32_into(src: &[u32], dst: &mut [f32]) -> Result<(), LengthMismatch> {
    LengthMismatch::check(src.len(), dst.len())?;
    backend::order_unmap_f32_slice(src, dst);
    Ok(())
}

/// SIMD-accelerated 1D `f64` ZFP compression producing a wire stream bit-identical
/// to [`ZfpBlockCodec::compress_f64_into`].
///
/// # Errors
///
/// Returns [`CompressError`] on invalid error bounds, excessive length, or undersized `dst`.
#[inline]
pub fn zfp_compress_f64_into(
    bound: ErrorBound,
    src: &[f64],
    dst: &mut [u8],
    ws: &mut CompressWorkspace,
) -> Result<usize, CompressError> {
    backend::zfp_compress_f64_into(bound, src, dst, ws)
}

/// SIMD-accelerated 1D `f64` ZFP decompression bit-identical to
/// [`ZfpBlockCodec::decompress_f64_into`].
///
/// # Errors
///
/// Returns [`CompressError`] on malformed, truncated, corrupt, or mismatched streams.
#[inline]
pub fn zfp_decompress_f64_into(
    src: &[u8],
    dst: &mut [f64],
    ws: &mut CompressWorkspace,
) -> Result<usize, CompressError> {
    backend::zfp_decompress_f64_into(src, dst, ws)
}

/// SIMD-accelerated 1D `f32` ZFP compression bit-identical to
/// [`ZfpBlockCodec::compress_f32_into`].
///
/// # Errors
///
/// Returns [`CompressError`] on invalid error bounds, excessive length, or undersized `dst`.
#[inline]
pub fn zfp_compress_f32_into(
    bound: ErrorBound,
    src: &[f32],
    dst: &mut [u8],
    ws: &mut CompressWorkspace,
) -> Result<usize, CompressError> {
    backend::zfp_compress_f32_into(bound, src, dst, ws)
}

/// SIMD-accelerated 1D `f32` ZFP decompression bit-identical to
/// [`ZfpBlockCodec::decompress_f32_into`].
///
/// # Errors
///
/// Returns [`CompressError`] on malformed, truncated, corrupt, or mismatched streams.
#[inline]
pub fn zfp_decompress_f32_into(
    src: &[u8],
    dst: &mut [f32],
    ws: &mut CompressWorkspace,
) -> Result<usize, CompressError> {
    backend::zfp_decompress_f32_into(src, dst, ws)
}

/// SIMD-accelerated 2D `nx × ny` `f64` ZFP compression bit-identical to
/// [`ZfpBlockCodec::compress_2d_f64_into`].
///
/// # Errors
///
/// Returns [`CompressError`] on invalid bounds, dimension mismatch, or undersized `dst`.
#[inline]
pub fn zfp_compress_2d_f64_into(
    bound: ErrorBound,
    src: &[f64],
    nx: usize,
    ny: usize,
    dst: &mut [u8],
    ws: &mut CompressWorkspace,
) -> Result<usize, CompressError> {
    backend::zfp_compress_2d_f64_into(bound, src, nx, ny, dst, ws)
}

/// SIMD-accelerated 2D `f64` ZFP decompression bit-identical to
/// [`ZfpBlockCodec::decompress_2d_f64_into`].
///
/// # Errors
///
/// Returns [`CompressError`] on malformed, truncated, corrupt, or mismatched streams.
#[inline]
pub fn zfp_decompress_2d_f64_into(
    src: &[u8],
    dst: &mut [f64],
    ws: &mut CompressWorkspace,
) -> Result<(usize, usize), CompressError> {
    backend::zfp_decompress_2d_f64_into(src, dst, ws)
}

/// SIMD-accelerated exact bit-for-bit lossless 1D `f64` compression matching
/// [`LosslessFloatCodec::compress_f64_into`].
///
/// # Errors
///
/// Returns [`CompressError::OutputBufferTooSmall`] if `dst` lacks capacity.
#[inline]
pub fn lossless_compress_f64_into(
    predictor: LosslessPredictor,
    src: &[f64],
    dst: &mut [u8],
    ws: &mut CompressWorkspace,
) -> Result<usize, CompressError> {
    backend::lossless_compress_f64_into(predictor, src, dst, ws)
}

/// SIMD-accelerated exact bit-for-bit lossless 1D `f64` decompression matching
/// [`LosslessFloatCodec::decompress_f64_into`].
///
/// # Errors
///
/// Returns [`CompressError`] on malformed, truncated, corrupt, or mismatched streams.
#[inline]
pub fn lossless_decompress_f64_into(
    src: &[u8],
    dst: &mut [f64],
    ws: &mut CompressWorkspace,
) -> Result<usize, CompressError> {
    backend::lossless_decompress_f64_into(src, dst, ws)
}

/// SIMD-accelerated exact bit-for-bit lossless 1D `f32` compression matching
/// [`LosslessFloatCodec::compress_f32_into`].
///
/// # Errors
///
/// Returns [`CompressError::OutputBufferTooSmall`] if `dst` lacks capacity.
#[inline]
pub fn lossless_compress_f32_into(
    predictor: LosslessPredictor,
    src: &[f32],
    dst: &mut [u8],
    ws: &mut CompressWorkspace,
) -> Result<usize, CompressError> {
    backend::lossless_compress_f32_into(predictor, src, dst, ws)
}

/// SIMD-accelerated exact bit-for-bit lossless 1D `f32` decompression matching
/// [`LosslessFloatCodec::decompress_f32_into`].
///
/// # Errors
///
/// Returns [`CompressError`] on malformed, truncated, corrupt, or mismatched streams.
#[inline]
pub fn lossless_decompress_f32_into(
    src: &[u8],
    dst: &mut [f32],
    ws: &mut CompressWorkspace,
) -> Result<usize, CompressError> {
    backend::lossless_decompress_f32_into(src, dst, ws)
}

#[cfg(test)]
mod tests {
    use std::vec;
    use std::vec::Vec;

    use super::*;

    #[test]
    fn simd_lifting_xor_and_order_map_match_portable_bit_for_bit() {
        let mut seed = 0x5EED_CAFE_BABE_1234_u64;
        let mut next_u64 = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            seed
        };

        // 1D 4-point i64 & i32 batch parity.
        let mut b4_simd: Vec<[i64; 4]> = (0..19)
            .map(|_| [0; 4].map(|_| (next_u64() as i64) >> 4))
            .collect();
        let mut b4_port = b4_simd.clone();

        fwd_lift_4_i64_batch(&mut b4_simd);
        portable::fwd_lift_4_i64_batch(&mut b4_port);
        assert_eq!(b4_simd, b4_port);

        inv_lift_4_i64_batch(&mut b4_simd);
        portable::inv_lift_4_i64_batch(&mut b4_port);
        assert_eq!(b4_simd, b4_port);

        let mut b4_32_simd: Vec<[i32; 4]> = (0..19)
            .map(|_| [0; 4].map(|_| (next_u64() as i32) >> 4))
            .collect();
        let mut b4_32_port = b4_32_simd.clone();

        fwd_lift_4_i32_batch(&mut b4_32_simd);
        portable::fwd_lift_4_i32_batch(&mut b4_32_port);
        assert_eq!(b4_32_simd, b4_32_port);

        inv_lift_4_i32_batch(&mut b4_32_simd);
        portable::inv_lift_4_i32_batch(&mut b4_32_port);
        assert_eq!(b4_32_simd, b4_32_port);

        // 2D 4x4 i64 & i32 parity.
        let mut b16_simd: Vec<[i64; 16]> = (0..11)
            .map(|_| [0; 16].map(|_| (next_u64() as i64) >> 5))
            .collect();
        let mut b16_port = b16_simd.clone();

        fwd_lift_4x4_i64_batch(&mut b16_simd);
        portable::fwd_lift_4x4_i64_batch(&mut b16_port);
        assert_eq!(b16_simd, b16_port);

        inv_lift_4x4_i64_batch(&mut b16_simd);
        portable::inv_lift_4x4_i64_batch(&mut b16_port);
        assert_eq!(b16_simd, b16_port);

        let mut b16_32_simd: Vec<[i32; 16]> = (0..11)
            .map(|_| [0; 16].map(|_| (next_u64() as i32) >> 5))
            .collect();
        let mut b16_32_port = b16_32_simd.clone();

        fwd_lift_4x4_i32_batch(&mut b16_32_simd);
        portable::fwd_lift_4x4_i32_batch(&mut b16_32_port);
        assert_eq!(b16_32_simd, b16_32_port);

        inv_lift_4x4_i32_batch(&mut b16_32_simd);
        portable::inv_lift_4x4_i32_batch(&mut b16_32_port);
        assert_eq!(b16_32_simd, b16_32_port);

        // XOR-delta u64 & u32 parity + exact inverse.
        let raw64: Vec<u64> = (0..53).map(|_| next_u64()).collect();
        let mut enc_s = vec![0_u64; 53];
        let mut enc_p = vec![0_u64; 53];
        let mut dec_s = vec![0_u64; 53];
        xor_delta_encode_u64(&raw64, &mut enc_s, 0xABCD).unwrap();
        portable::xor_delta_encode_u64(&raw64, &mut enc_p, 0xABCD);
        assert_eq!(enc_s, enc_p);
        xor_delta_decode_u64(&enc_s, &mut dec_s, 0xABCD).unwrap();
        assert_eq!(dec_s, raw64);

        let raw32: Vec<u32> = (0..53).map(|_| next_u64() as u32).collect();
        let mut enc32_s = vec![0_u32; 53];
        let mut enc32_p = vec![0_u32; 53];
        let mut dec32_s = vec![0_u32; 53];
        xor_delta_encode_u32(&raw32, &mut enc32_s, 0x1234).unwrap();
        portable::xor_delta_encode_u32(&raw32, &mut enc32_p, 0x1234);
        assert_eq!(enc32_s, enc32_p);
        xor_delta_decode_u32(&enc32_s, &mut dec32_s, 0x1234).unwrap();
        assert_eq!(dec32_s, raw32);

        // Order map/unmap exact bit roundtrip on normals, zeros, subnormals, Infs, NaNs.
        let mut floats64 = vec![
            0.0,
            -0.0,
            -1.5,
            1.5,
            f64::MIN_POSITIVE,
            -f64::MIN_POSITIVE,
            f64::from_bits(1),
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::from_bits(0x7FF8_0000_DEAD_BEEF),
            f64::from_bits(0xFFF8_0000_1234_5678),
        ];

        for i in 0..20 {
            floats64.push(((i as f64) * 0.3).sin());
        }

        let mut om_s = vec![0_u64; floats64.len()];
        let mut om_p = vec![0_u64; floats64.len()];
        let mut un_s = vec![0.0_f64; floats64.len()];
        order_map_f64_into(&floats64, &mut om_s).unwrap();
        portable::order_map_f64_slice(&floats64, &mut om_p);
        assert_eq!(om_s, om_p);
        order_unmap_f64_into(&om_s, &mut un_s).unwrap();

        for i in 0..floats64.len() {
            assert_eq!(floats64[i].to_bits(), un_s[i].to_bits());
        }
    }

    #[test]
    fn simd_zfp_and_lossless_wire_streams_match_portable_bit_for_bit() {
        let n = 4096 + 11;
        let mut ws = CompressWorkspace::new();
        let mut src = Vec::with_capacity(n);

        for i in 0..n {
            let t = (i as f64) * 0.001;
            src.push(t.sin() + 0.25 * (3.0 * t).cos() + 0.1 * (-0.2 * t).exp());
        }

        src[0] = 0.0;
        src[16] = -0.0;
        src[17] = f64::INFINITY;
        src[18] = f64::from_bits(0x7FF8_0000_0000_CAFE);
        src[32] = f64::from_bits(1);

        // ZFP 1D bit-identical wire format & output across all bounds.
        let mut bs = vec![0_u8; ZfpBlockCodec::max_compressed_len_f64(n)];
        let mut bp = vec![0_u8; ZfpBlockCodec::max_compressed_len_f64(n)];
        let mut os = vec![0.0_f64; n];
        let mut op = vec![0.0_f64; n];

        for bound in [
            ErrorBound::Abs(1e-6),
            ErrorBound::Abs(1e-9),
            ErrorBound::Rel(1e-6),
            ErrorBound::FixedRate(16.0),
            ErrorBound::NearLossless,
        ] {
            let ws_len = zfp_compress_f64_into(bound, &src, &mut bs, &mut ws).unwrap();
            let wp_len = portable::zfp_compress_f64_into(bound, &src, &mut bp, &mut ws).unwrap();
            assert_eq!(ws_len, wp_len, "ZFP len mismatch for {bound:?}");
            assert_eq!(
                bs[..ws_len],
                bp[..wp_len],
                "ZFP wire mismatch for {bound:?}"
            );

            zfp_decompress_f64_into(&bs[..ws_len], &mut os, &mut ws).unwrap();
            portable::zfp_decompress_f64_into(&bp[..wp_len], &mut op, &mut ws).unwrap();

            for i in 0..n {
                assert_eq!(
                    os[i].to_bits(),
                    op[i].to_bits(),
                    "ZFP decode mismatch at {i} for {bound:?}"
                );
            }
        }

        // Lossless f64 bit-identical wire format & exact bit roundtrip.
        let mut lbs = vec![0_u8; LosslessFloatCodec::max_compressed_len_f64(n)];
        let mut lbp = vec![0_u8; LosslessFloatCodec::max_compressed_len_f64(n)];

        for pred in [
            LosslessPredictor::Auto,
            LosslessPredictor::Xor,
            LosslessPredictor::Delta1,
            LosslessPredictor::Delta2,
            LosslessPredictor::Delta3,
            LosslessPredictor::Dfcm,
        ] {
            let ls = lossless_compress_f64_into(pred, &src, &mut lbs, &mut ws).unwrap();
            let lp = portable::lossless_compress_f64_into(pred, &src, &mut lbp, &mut ws).unwrap();
            assert_eq!(ls, lp, "Lossless len mismatch for {pred:?}");
            assert_eq!(lbs[..ls], lbp[..lp], "Lossless wire mismatch for {pred:?}");

            lossless_decompress_f64_into(&lbs[..ls], &mut os, &mut ws).unwrap();

            for i in 0..n {
                assert_eq!(
                    src[i].to_bits(),
                    os[i].to_bits(),
                    "Lossless {pred:?} at {i}"
                );
            }
        }

        // Lossless f32 bit-identical wire format & exact bit roundtrip.
        let src32: Vec<f32> = src.iter().map(|&v| v as f32).collect();
        let mut b32s = vec![0_u8; LosslessFloatCodec::max_compressed_len_f32(n)];
        let mut b32p = vec![0_u8; LosslessFloatCodec::max_compressed_len_f32(n)];
        let mut o32 = vec![0.0_f32; n];
        let l32s = lossless_compress_f32_into(LosslessPredictor::Auto, &src32, &mut b32s, &mut ws)
            .unwrap();
        let l32p = portable::lossless_compress_f32_into(
            LosslessPredictor::Auto,
            &src32,
            &mut b32p,
            &mut ws,
        )
        .unwrap();
        assert_eq!(l32s, l32p);
        assert_eq!(b32s[..l32s], b32p[..l32p]);
        lossless_decompress_f32_into(&b32s[..l32s], &mut o32, &mut ws).unwrap();

        for i in 0..n {
            assert_eq!(src32[i].to_bits(), o32[i].to_bits());
        }
    }
}

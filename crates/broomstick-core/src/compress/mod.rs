//! Pure-Rust `#![no_std]` error-bounded (`ZFP`-style) and bit-for-bit lossless
//! floating-point stream compression (`f64` and `f32`).
//!
//! - [`ZfpBlockCodec`] (alias [`ZfpCompressor`]): separable orthogonal lifting block
//!   compression for 1D, 2D (`4 × 4`), 3D (`4 × 4 × 4`), and 4D (`4 × 4 × 4 × 4`)
//!   arrays with strict `|x_hat - x| <= max_abs_err` / relative error guarantees,
//!   fixed-rate and near-lossless modes, and exact bit preservation of `NaN`, `±∞`,
//!   `+0.0`, and `-0.0`.
//! - [`LosslessFloatCodec`] (alias [`LosslessFloatStream`]): exact bit-identical
//!   IEEE-754 streaming compression combining Gorilla/Chimp-style leading/trailing-zero
//!   XOR, 1st/2nd/3rd-order order-preserving integer finite differences, DFCM hash
//!   prediction, and 2D Lorenzo prediction.
//! - [`CompressWorkspace`]: reusable scratch workspace ensuring `alloc_count == 0`
//!   across warm `*_into` encode/decode loops.

mod bitstream;
mod lossless;
mod zfp;

pub use lossless::{
    LOSSLESS_HEADER_1D_LEN, LOSSLESS_HEADER_2D_LEN, LOSSLESS_MAGIC, LosslessFloatCodec,
    order_map_f32, order_map_f64, order_unmap_f32, order_unmap_f64, zigzag_decode_u32,
    zigzag_decode_u64, zigzag_encode_i32, zigzag_encode_i64,
};
pub use zfp::{
    ZFP_HEADER_LEN, ZFP_MAGIC, ZfpBlockCodec, decode_negabinary_u32, decode_negabinary_u64,
    encode_negabinary_i32, encode_negabinary_i64, fwd_lift_4_i32, fwd_lift_4_i64, fwd_lift_4x4_i32,
    fwd_lift_4x4_i64, fwd_lift_4x4x4_i32, fwd_lift_4x4x4_i64, fwd_lift_4x4x4x4_i32,
    fwd_lift_4x4x4x4_i64, inv_lift_4_i32, inv_lift_4_i64, inv_lift_4x4_i32, inv_lift_4x4_i64,
    inv_lift_4x4x4_i32, inv_lift_4x4x4_i64, inv_lift_4x4x4x4_i32, inv_lift_4x4x4x4_i64,
};

/// Alias for [`ZfpBlockCodec`].
pub type ZfpCompressor = ZfpBlockCodec;

/// Alias for [`LosslessFloatCodec`].
pub type LosslessFloatStream = LosslessFloatCodec;

/// Internal wire-format helpers shared with `broomstick-simd::compress` so SIMD
/// and portable codecs emit bit-identical streams.
#[doc(hidden)]
pub mod wire {
    pub use super::bitstream::{
        BitReader, BitWriter, pack_8_u32, pack_8_u64, unpack_8_u32, unpack_8_u64,
    };
    pub use super::lossless::{pack_16_u32, pack_16_u64, unpack_16_u32, unpack_16_u64};
    pub use super::zfp::{
        ZfpHeader, compute_k_min_f32, compute_k_min_f64, read_zfp_header, write_zfp_header,
    };
}

/// Errors produced by compression or decompression operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum CompressError {
    /// Destination buffer lacked enough space for the encoded or decoded output.
    #[error("output buffer too small: need at least {required}, got {available}")]
    OutputBufferTooSmall {
        /// Minimum required buffer length.
        required: usize,
        /// Supplied buffer length.
        available: usize,
    },
    /// Compressed stream ended unexpectedly before all blocks were decoded.
    #[error("truncated compressed input stream")]
    TruncatedInput,
    /// Stream header magic, precision, dimensionality, or mode was invalid.
    #[error("invalid compressed stream header")]
    InvalidHeader,
    /// Stream format version is not supported by this decoder.
    #[error("unsupported compressed stream version {0}")]
    UnsupportedVersion(u8),
    /// Encoded block payload contained an out-of-range parameter or invalid tag.
    #[error("corrupt compressed block payload")]
    CorruptData,
    /// Error bound or fixed-rate bit budget was negative, zero (for fixed rate), or non-finite.
    #[error("invalid compression error bound or bit rate")]
    InvalidErrorBound,
    /// Supplied slice length did not match the declared array dimensions or overflowed limits.
    #[error("invalid array dimensions or length mismatch")]
    InvalidDimensions,
}

/// Error-bound or bit-rate control mode for [`ZfpBlockCodec`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ErrorBound {
    /// Fixed absolute error bound: strictly guarantees `|x_hat[i] - x[i]| <= eps`
    /// for every finite sample `x[i]`.
    Abs(f64),
    /// Fixed relative error bound: strictly guarantees `|x_hat[i] - x[i]| <= eps * |x[i]|`
    /// for every finite sample `x[i]`.
    Rel(f64),
    /// Fixed-rate bit budget targeting `bits_per_value` bits per floating-point sample.
    FixedRate(f64),
    /// Near-lossless mode retaining all orthogonal transform bitplanes (`k_min = 0`).
    NearLossless,
}

/// Predictor selection strategy for [`LosslessFloatCodec`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum LosslessPredictor {
    /// Automatically choose the lowest bit-width predictor per 16-sample block
    /// among Repeat, XOR+TZ, 1st-, 2nd-, and 3rd-order finite differences, and Raw.
    #[default]
    Auto,
    /// Gorilla/Chimp-style previous-value XOR with leading and trailing zero stripping.
    Xor,
    /// 1st-order order-preserving integer finite difference with trailing zero stripping.
    Delta1,
    /// 2nd-order order-preserving integer finite difference (linear predictor).
    Delta2,
    /// 3rd-order order-preserving integer finite difference (quadratic/cubic predictor).
    Delta3,
    /// Differential Finite Context Method (`DFCM`) hash-table XOR predictor.
    Dfcm,
}

/// Reusable zero-allocation scratch workspace for [`ZfpBlockCodec`] and
/// [`LosslessFloatCodec`].
///
/// Construct once outside hot loops and pass `&mut workspace` to `compress_*_into`
/// and `decompress_*_into` to guarantee zero heap allocations (`alloc_count == 0`).
#[derive(Clone, Debug)]
pub struct CompressWorkspace {
    pub(crate) i64_64: [i64; 64],
    pub(crate) u64_64: [u64; 64],
    pub(crate) i32_64: [i32; 64],
    pub(crate) u32_64: [u32; 64],
    pub(crate) i64_256: [i64; 256],
    pub(crate) u64_256: [u64; 256],
    pub(crate) i32_256: [i32; 256],
    pub(crate) u32_256: [u32; 256],
    pub(crate) dfcm_u64: [u64; 256],
    pub(crate) dfcm_u32: [u32; 256],
}

impl Default for CompressWorkspace {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl CompressWorkspace {
    /// Create a fresh zero-initialized reusable compression workspace without heap allocation.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            i64_64: [0; 64],
            u64_64: [0; 64],
            i32_64: [0; 64],
            u32_64: [0; 64],
            i64_256: [0; 256],
            u64_256: [0; 256],
            i32_256: [0; 256],
            u32_256: [0; 256],
            dfcm_u64: [0; 256],
            dfcm_u32: [0; 256],
        }
    }
}

#[cfg(test)]
mod tests {
    extern crate alloc;

    use alloc::vec;
    use alloc::vec::Vec;

    use super::*;

    fn assert_strict_abs_and_specials_f64(src: &[f64], dst: &[f64], eps: f64) {
        assert_eq!(src.len(), dst.len());

        for (i, (&x, &y)) in src.iter().zip(dst.iter()).enumerate() {
            if x.is_nan() {
                assert!(y.is_nan(), "idx {i}: expected NaN, got {y}");
                assert_eq!(x.to_bits(), y.to_bits(), "idx {i}: NaN payload mismatch");
            } else if x.is_infinite() || x == 0.0 {
                assert_eq!(
                    x.to_bits(),
                    y.to_bits(),
                    "idx {i}: special value {x} ({:#x}) != {y} ({:#x})",
                    x.to_bits(),
                    y.to_bits()
                );
            } else {
                let err = (y - x).abs();
                assert!(err <= eps, "idx {i}: |{y} - {x}| = {err:e} > eps {eps:e}");
            }
        }
    }

    fn assert_strict_rel_and_specials_f64(src: &[f64], dst: &[f64], rel: f64) {
        assert_eq!(src.len(), dst.len());

        for (i, (&x, &y)) in src.iter().zip(dst.iter()).enumerate() {
            if x.is_nan() || x.is_infinite() || x == 0.0 {
                assert_eq!(x.to_bits(), y.to_bits(), "idx {i}: special mismatch");
            } else {
                let bound = rel * x.abs();
                let err = (y - x).abs();
                assert!(
                    err <= bound,
                    "idx {i}: |{y} - {x}| = {err:e} > rel*|x| {bound:e}"
                );
            }
        }
    }

    #[test]
    fn zfp_f64_1d_strict_abs_rel_fixed_rate_and_near_lossless() {
        let n = 4096 + 7;
        let mut ws = CompressWorkspace::new();

        // Smooth sine + chirp + exponential + SPICE-like step waveform.
        let mut wave = Vec::with_capacity(n);

        for i in 0..n {
            let t = (i as f64) * 0.002;
            let step = if i > 2000 { 1.5 } else { 0.0 };
            let v = (t).sin() + 0.3 * (t * t * 0.25).cos() + 0.2 * (-0.5 * t).exp() + step;
            wave.push(v);
        }

        let mut buf = vec![0_u8; ZfpBlockCodec::max_compressed_len_f64(n)];
        let mut out = vec![0.0_f64; n];

        for &eps in &[1e-3, 1e-6, 1e-9, 1e-12] {
            let codec = ZfpBlockCodec::with_abs_error(eps).unwrap();
            let written = codec.compress_f64_into(&wave, &mut buf, &mut ws).unwrap();
            let decoded =
                ZfpBlockCodec::decompress_f64_into(&buf[..written], &mut out, &mut ws).unwrap();

            assert_eq!(decoded, n);
            assert_strict_abs_and_specials_f64(&wave, &out, eps);

            if (eps - 1e-6).abs() < 1e-15 {
                let ratio = ((n * 8) as f64) / (written as f64);
                assert!(
                    ratio >= 4.0,
                    "expected >= 4x ZFP 1D ratio at 1e-6, got {ratio:.2}x"
                );
            }
        }

        // Relative error mode.
        let rel_codec = ZfpBlockCodec::with_rel_error(1e-6).unwrap();
        let written = rel_codec
            .compress_f64_into(&wave, &mut buf, &mut ws)
            .unwrap();
        ZfpBlockCodec::decompress_f64_into(&buf[..written], &mut out, &mut ws).unwrap();
        assert_strict_rel_and_specials_f64(&wave, &out, 1e-6);

        // Fixed-rate mode (12 bits/value -> ~5.3x).
        let fr_codec = ZfpBlockCodec::with_fixed_rate(12.0).unwrap();
        let written_fr = fr_codec
            .compress_f64_into(&wave, &mut buf, &mut ws)
            .unwrap();
        ZfpBlockCodec::decompress_f64_into(&buf[..written_fr], &mut out, &mut ws).unwrap();
        let actual_bpv = ((written_fr * 8) as f64) / (n as f64);
        assert!(
            actual_bpv <= 14.0,
            "fixed-rate target 12 bpv exceeded: {actual_bpv:.2} bpv"
        );

        // Near-lossless mode.
        let nl_codec = ZfpBlockCodec::near_lossless();
        let written_nl = nl_codec
            .compress_f64_into(&wave, &mut buf, &mut ws)
            .unwrap();
        ZfpBlockCodec::decompress_f64_into(&buf[..written_nl], &mut out, &mut ws).unwrap();
        assert_strict_abs_and_specials_f64(&wave, &out, 1e-13);
    }

    #[test]
    fn zfp_preserves_extreme_exponents_subnormals_zeros_infs_and_nans() {
        let nan_payload_1 = f64::from_bits(0x7FF8_0000_0000_1234);
        let nan_payload_2 = f64::from_bits(0xFFF8_0000_DEAD_BEEF);
        let sub1 = f64::from_bits(1);
        let sub2 = f64::from_bits(0x0000_0000_0000_00FF);

        let mut data: Vec<f64> = vec![
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            -0.0,
            -0.0,
            -0.0,
            -0.0,
            -0.0,
            -0.0,
            -0.0,
            -0.0,
            -0.0,
            -0.0,
            -0.0,
            -0.0,
            -0.0,
            -0.0,
            -0.0,
            -0.0,
            1e-200,
            1.001e-200,
            1.002e-200,
            1.003e-200,
            1.004e-200,
            1.005e-200,
            1.006e-200,
            1.007e-200,
            1.008e-200,
            1.009e-200,
            1.010e-200,
            1.011e-200,
            1.012e-200,
            1.013e-200,
            1.014e-200,
            1.015e-200,
            1e200,
            1.001e200,
            1.002e200,
            1.003e200,
            1.004e200,
            1.005e200,
            1.006e200,
            1.007e200,
            1.008e200,
            1.009e200,
            1.010e200,
            1.011e200,
            1.012e200,
            1.013e200,
            1.014e200,
            1.015e200,
            sub1,
            sub2,
            sub1 * 3.0,
            sub2 * 2.0,
            sub1 * 5.0,
            sub1 * 7.0,
            sub2 * 4.0,
            sub1 * 9.0,
            sub1 * 11.0,
            sub1 * 13.0,
            sub2 * 6.0,
            sub1 * 15.0,
            sub1 * 17.0,
            sub1 * 19.0,
            sub2 * 8.0,
            sub1 * 21.0,
            0.0,
            -0.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            nan_payload_1,
            nan_payload_2,
            1.5,
            -2.5,
            f64::MAX,
            -f64::MAX,
            f64::MIN_POSITIVE,
            -f64::MIN_POSITIVE,
            0.0,
            42.0,
            -42.0,
            3.125,
            // Tail block of 4 + 3 scalars
            0.0,
            -0.0,
            f64::INFINITY,
            nan_payload_1,
            1e-305,
            -1e305,
            -0.0,
        ];

        // Also add pseudorandom noise spanning wide scales.
        let mut seed = 0x1234_5678_9ABC_DEF0_u64;

        for _ in 0..256 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let u = ((seed >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64)) - 0.5;
            data.push(u * 100.0);
        }

        let mut ws = CompressWorkspace::new();
        let mut buf = vec![0_u8; ZfpBlockCodec::max_compressed_len_f64(data.len())];
        let mut out = vec![0.0_f64; data.len()];

        for &eps in &[1e-6, 1e-12, 1e-210] {
            let codec = ZfpBlockCodec::with_abs_error(eps).unwrap();
            let written = codec.compress_f64_into(&data, &mut buf, &mut ws).unwrap();
            ZfpBlockCodec::decompress_f64_into(&buf[..written], &mut out, &mut ws).unwrap();
            assert_strict_abs_and_specials_f64(&data, &out, eps);
        }

        let rel = ZfpBlockCodec::with_rel_error(1e-6).unwrap();
        let written = rel.compress_f64_into(&data, &mut buf, &mut ws).unwrap();
        ZfpBlockCodec::decompress_f64_into(&buf[..written], &mut out, &mut ws).unwrap();
        assert_strict_rel_and_specials_f64(&data, &out, 1e-6);
    }

    #[test]
    fn zfp_2d_3d_4d_and_f32_roundtrip_and_ratios() {
        let mut ws = CompressWorkspace::new();

        // 2D 256x256 smooth PDE field with Dirichlet zero boundaries.
        let (nx, ny) = (256, 256);
        let mut field2d = Vec::with_capacity(nx * ny);

        for i in 0..nx {
            let x = (i as f64) / ((nx - 1) as f64);

            for j in 0..ny {
                let y = (j as f64) / ((ny - 1) as f64);
                let v = (core::f64::consts::PI * x).sin() * (core::f64::consts::PI * y).sin();
                field2d.push(if i == 0 || j == 0 { 0.0 } else { v });
            }
        }

        let codec = ZfpBlockCodec::with_abs_error(1e-6).unwrap();
        let mut buf = vec![0_u8; ZfpBlockCodec::max_compressed_len_2d_f64(nx, ny)];
        let mut out = vec![0.0_f64; nx * ny];
        let written = codec
            .compress_2d_f64_into(&field2d, nx, ny, &mut buf, &mut ws)
            .unwrap();
        let dims =
            ZfpBlockCodec::decompress_2d_f64_into(&buf[..written], &mut out, &mut ws).unwrap();
        assert_eq!(dims, (nx, ny));
        assert_strict_abs_and_specials_f64(&field2d, &out, 1e-6);

        let ratio2d = ((nx * ny * 8) as f64) / (written as f64);
        assert!(
            ratio2d >= 6.5,
            "expected >= 6.5x ZFP 2D PDE ratio at 1e-6, got {ratio2d:.2}x"
        );

        // 3D 10x9x7 non-multiple-of-4 smooth volume.
        let (dx, dy, dz) = (10, 9, 7);
        let mut vol3d = Vec::with_capacity(dx * dy * dz);

        for i in 0..dx {
            for j in 0..dy {
                for k in 0..dz {
                    let v = ((i as f64) * 0.15).sin()
                        + ((j as f64) * 0.12).cos()
                        + ((k as f64) * 0.1).sin();
                    vol3d.push(v);
                }
            }
        }

        let mut buf3 = vec![0_u8; ZfpBlockCodec::max_compressed_len_3d_f64(dx, dy, dz)];
        let mut out3 = vec![0.0_f64; dx * dy * dz];
        let w3 = codec
            .compress_3d_f64_into(&vol3d, dx, dy, dz, &mut buf3, &mut ws)
            .unwrap();
        let dims3 = ZfpBlockCodec::decompress_3d_f64_into(&buf3[..w3], &mut out3, &mut ws).unwrap();
        assert_eq!(dims3, (dx, dy, dz));
        assert_strict_abs_and_specials_f64(&vol3d, &out3, 1e-6);

        // 4D 5x5x5x5 smooth tensor.
        let mut t4d = Vec::with_capacity(625);

        for i in 0..5 {
            for j in 0..5 {
                for k in 0..5 {
                    for l in 0..5 {
                        t4d.push(
                            ((i as f64) * 0.2 + (j as f64) * 0.15).sin()
                                + ((k as f64) * 0.1 + (l as f64) * 0.25).cos(),
                        );
                    }
                }
            }
        }

        let mut buf4 = vec![0_u8; ZfpBlockCodec::max_compressed_len_4d_f64(5, 5, 5, 5)];
        let mut out4 = vec![0.0_f64; 625];
        let w4 = codec
            .compress_4d_f64_into(&t4d, 5, 5, 5, 5, &mut buf4, &mut ws)
            .unwrap();
        let dims4 = ZfpBlockCodec::decompress_4d_f64_into(&buf4[..w4], &mut out4, &mut ws).unwrap();
        assert_eq!(dims4, (5, 5, 5, 5));
        assert_strict_abs_and_specials_f64(&t4d, &out4, 1e-6);

        // f32 1D roundtrip with specials.
        let f32_src: Vec<f32> = (0..520)
            .map(|i| match i {
                0 => 0.0,
                1 => -0.0,
                2 => f32::INFINITY,
                3 => f32::NEG_INFINITY,
                4 => f32::from_bits(0x7FC0_1234),
                5 => f32::from_bits(1),
                _ => ((i as f32) * 0.01).sin(),
            })
            .collect();
        let c32 = ZfpBlockCodec::with_abs_error(1e-4).unwrap();
        let mut b32 = vec![0_u8; ZfpBlockCodec::max_compressed_len_f32(f32_src.len())];
        let mut o32 = vec![0.0_f32; f32_src.len()];
        let w32 = c32.compress_f32_into(&f32_src, &mut b32, &mut ws).unwrap();
        ZfpBlockCodec::decompress_f32_into(&b32[..w32], &mut o32, &mut ws).unwrap();

        for (i, (&x, &y)) in f32_src.iter().zip(o32.iter()).enumerate() {
            if x.is_nan() || x.is_infinite() || x == 0.0 {
                assert_eq!(x.to_bits(), y.to_bits(), "f32 special mismatch at {i}");
            } else {
                assert!((y - x).abs() <= 1e-4, "f32 err at {i}: |{y} - {x}| > 1e-4");
            }
        }
    }

    #[test]
    fn lossless_exact_bit_for_bit_roundtrip_and_smooth_compression_ratio() {
        let n = 8192 + 5;
        let mut ws = CompressWorkspace::new();

        // Smooth SPICE/ODE waveform.
        let wave: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64) * 0.0005;
                if i < 500 {
                    0.0
                } else {
                    1.2 * (1.0 - (-0.8 * t).exp()) + 0.4 * (2.5 * t).sin()
                }
            })
            .collect();

        let mut buf = vec![0_u8; LosslessFloatCodec::max_compressed_len_f64(n)];
        let mut out = vec![0.0_f64; n];

        for predictor in [
            LosslessPredictor::Auto,
            LosslessPredictor::Xor,
            LosslessPredictor::Delta1,
            LosslessPredictor::Delta2,
            LosslessPredictor::Delta3,
            LosslessPredictor::Dfcm,
        ] {
            let codec = LosslessFloatCodec::with_predictor(predictor);
            let written = codec.compress_f64_into(&wave, &mut buf, &mut ws).unwrap();
            let decoded =
                LosslessFloatCodec::decompress_f64_into(&buf[..written], &mut out, &mut ws)
                    .unwrap();
            assert_eq!(decoded, n);

            for i in 0..n {
                assert_eq!(
                    wave[i].to_bits(),
                    out[i].to_bits(),
                    "predictor {predictor:?} mismatch at {i}"
                );
            }

            if predictor == LosslessPredictor::Auto {
                let ratio = ((n * 8) as f64) / (written as f64);
                assert!(
                    ratio >= 2.5,
                    "expected >= 2.5x lossless ratio on smooth waveform, got {ratio:.2}x"
                );
            }
        }

        // Edge cases: -0.0, subnormals, +-Inf, distinct NaN payloads, wide exponents.
        let edge_f64 = vec![
            0.0,
            -0.0,
            f64::from_bits(1),
            f64::from_bits(0x000F_FFFF_FFFF_FFFF),
            f64::MIN_POSITIVE,
            -f64::MIN_POSITIVE,
            f64::MAX,
            -f64::MAX,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::from_bits(0x7FF8_0000_0000_0001),
            f64::from_bits(0xFFF8_CAFE_BABE_1234),
            f64::from_bits(0x7FF0_0000_0000_0001), // signaling NaN bit pattern
            1e-250,
            -1e250,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
        ];
        let mut ebuf = vec![0_u8; LosslessFloatCodec::max_compressed_len_f64(edge_f64.len())];
        let mut eout = vec![0.0_f64; edge_f64.len()];
        let codec = LosslessFloatCodec::new();
        let ew = codec
            .compress_f64_into(&edge_f64, &mut ebuf, &mut ws)
            .unwrap();
        LosslessFloatCodec::decompress_f64_into(&ebuf[..ew], &mut eout, &mut ws).unwrap();

        for i in 0..edge_f64.len() {
            assert_eq!(edge_f64[i].to_bits(), eout[i].to_bits(), "edge f64 {i}");
        }

        // f32 bit-for-bit lossless roundtrip including specials & NaN payloads.
        let mut wave32: Vec<f32> = (0..2053).map(|i| ((i as f32) * 0.002).sin()).collect();
        wave32[0] = -0.0;
        wave32[1] = f32::from_bits(1);
        wave32[2] = f32::INFINITY;
        wave32[3] = f32::NEG_INFINITY;
        wave32[4] = f32::from_bits(0x7FC0_ABCD);
        wave32[5] = f32::from_bits(0xFFC0_4321);

        let mut b32 = vec![0_u8; LosslessFloatCodec::max_compressed_len_f32(wave32.len())];
        let mut o32 = vec![0.0_f32; wave32.len()];
        let w32 = codec.compress_f32_into(&wave32, &mut b32, &mut ws).unwrap();
        LosslessFloatCodec::decompress_f32_into(&b32[..w32], &mut o32, &mut ws).unwrap();

        for i in 0..wave32.len() {
            assert_eq!(wave32[i].to_bits(), o32[i].to_bits(), "edge f32 {i}");
        }

        // 2D Lorenzo bit-exact lossless roundtrip & compression ratio.
        let (nx, ny) = (128, 128);
        let mut grid2d = Vec::with_capacity(nx * ny);

        for r in 0..nx {
            for c in 0..ny {
                grid2d.push(((r as f64) * 0.015).sin() * ((c as f64) * 0.015).cos() + 1.5);
            }
        }

        grid2d[0] = -0.0;
        grid2d[17] = f64::from_bits(0x7FF8_0000_0000_9999);
        grid2d[33] = f64::NEG_INFINITY;

        let mut b2d = vec![0_u8; LosslessFloatCodec::max_compressed_len_2d_f64(nx, ny)];
        let mut o2d = vec![0.0_f64; nx * ny];
        let w2d = codec
            .compress_2d_f64_into(&grid2d, nx, ny, &mut b2d, &mut ws)
            .unwrap();
        let dims =
            LosslessFloatCodec::decompress_2d_f64_into(&b2d[..w2d], &mut o2d, &mut ws).unwrap();
        assert_eq!(dims, (nx, ny));

        for i in 0..grid2d.len() {
            assert_eq!(grid2d[i].to_bits(), o2d[i].to_bits(), "2D Lorenzo {i}");
        }

        let ratio2d = ((nx * ny * 8) as f64) / (w2d as f64);
        assert!(
            ratio2d >= 2.0,
            "expected >= 2x lossless 2D Lorenzo ratio, got {ratio2d:.2}x"
        );
    }
}

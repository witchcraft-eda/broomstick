//! Exact bit-for-bit IEEE-754 lossless floating-point stream compression
//! (`LosslessFloatCodec` / `LosslessFloatStream`) for `f64` and `f32`.
//!
//! Combines SIMD-friendly adaptive per-block predictors (run-length repeat,
//! Gorilla/Chimp-style leading+trailing-zero XOR, 1st/2nd/3rd-order order-preserving
//! integer finite differences, DFCM hash-table XOR, and 2D Lorenzo prediction) with
//! byte-aligned dual-stream fixed-width bit-packing.
//!
//! Guarantees 100% bit-identical roundtrip (`x_hat.to_bits() == x.to_bits()`) for
//! every IEEE-754 bit pattern including `+0.0`, `-0.0`, subnormals, `±∞`, and all
//! `NaN` payloads, with zero heap allocations (`alloc_count == 0`) in warm buffers.

use super::bitstream::{pack_8_u32, pack_8_u64, unpack_8_u32, unpack_8_u64};
use super::{CompressError, CompressWorkspace, LosslessPredictor};

/// Magic bytes identifying a Broomstick lossless floating-point stream.
pub const LOSSLESS_MAGIC: [u8; 4] = *b"BLFP";

/// Fixed stream header length in bytes for 1D streams.
pub const LOSSLESS_HEADER_1D_LEN: usize = 16;

/// Fixed stream header length in bytes for 2D streams.
pub const LOSSLESS_HEADER_2D_LEN: usize = 24;

const LOSSLESS_VERSION: u8 = 1;
const DTYPE_F64: u8 = 0;
const DTYPE_F32: u8 = 1;

const MODE_REPEAT: u16 = 0;
const MODE_XOR_TZ: u16 = 1;
const MODE_DELTA1_TZ: u16 = 2;
const MODE_DELTA2: u16 = 3;
const MODE_DELTA3: u16 = 4;
const MODE_DFCM_XOR: u16 = 5;
const MODE_RAW: u16 = 6;

const DFCM_MASK: usize = 255;

// ============================================================================
// Order-Preserving IEEE-754 Bit Maps & ZigZag Encoding (100% Bijective)
// ============================================================================

/// Bijective IEEE-754 `f64` bit mapping to order-preserving unsigned integers.
///
/// Maps `-∞..=-0.0` monotonically to `0..0x8000_0000_0000_0000` and
/// `+0.0..=+∞` monotonically to `0x8000_0000_0000_0000..=0xFFFF_FFFF_FFFF_FFFF`,
/// preserving every `NaN` payload and distinguishing `-0.0` from `+0.0` by 1.
#[inline(always)]
#[must_use]
pub const fn order_map_f64(bits: u64) -> u64 {
    let mask = ((bits as i64) >> 63) as u64;
    bits ^ (mask | (1_u64 << 63))
}

/// Exact inverse of [`order_map_f64`].
#[inline(always)]
#[must_use]
pub const fn order_unmap_f64(ordered: u64) -> u64 {
    let mask = (((ordered >> 63).wrapping_sub(1)) as i64) as u64;
    ordered ^ (mask | (1_u64 << 63))
}

/// Bijective IEEE-754 `f32` bit mapping to order-preserving unsigned integers.
#[inline(always)]
#[must_use]
pub const fn order_map_f32(bits: u32) -> u32 {
    let mask = ((bits as i32) >> 31) as u32;
    bits ^ (mask | (1_u32 << 31))
}

/// Exact inverse of [`order_map_f32`].
#[inline(always)]
#[must_use]
pub const fn order_unmap_f32(ordered: u32) -> u32 {
    let mask = (((ordered >> 31).wrapping_sub(1)) as i32) as u32;
    ordered ^ (mask | (1_u32 << 31))
}

/// Reversible ZigZag mapping from signed `i64` to unsigned `u64`.
#[inline(always)]
#[must_use]
pub const fn zigzag_encode_i64(x: i64) -> u64 {
    ((x << 1) ^ (x >> 63)) as u64
}

/// Exact inverse of [`zigzag_encode_i64`].
#[inline(always)]
#[must_use]
pub const fn zigzag_decode_u64(u: u64) -> i64 {
    ((u >> 1) as i64) ^ (-((u & 1) as i64))
}

/// Reversible ZigZag mapping from signed `i32` to unsigned `u32`.
#[inline(always)]
#[must_use]
pub const fn zigzag_encode_i32(x: i32) -> u32 {
    ((x << 1) ^ (x >> 31)) as u32
}

/// Exact inverse of [`zigzag_encode_i32`].
#[inline(always)]
#[must_use]
pub const fn zigzag_decode_u32(u: u32) -> i32 {
    ((u >> 1) as i32) ^ (-((u & 1) as i32))
}

#[inline(always)]
const fn pack_block_header_f64(mode: u16, width: u32, tz: u32) -> [u8; 2] {
    let word = (mode & 0x7) | (((width as u16) & 0x3F) << 3) | (((tz as u16) & 0x3F) << 9);
    word.to_le_bytes()
}

#[inline(always)]
const fn unpack_block_header_f64(lo: u8, hi: u8) -> (u16, u32, u32) {
    let word = u16::from_le_bytes([lo, hi]);
    let mode = word & 0x7;
    let width = ((word >> 3) & 0x3F) as u32;
    let tz = ((word >> 9) & 0x3F) as u32;
    (mode, width, tz)
}

#[inline(always)]
const fn pack_block_header_f32(mode: u16, width: u32, tz: u32) -> [u8; 2] {
    let word = (mode & 0x7) | (((width as u16) & 0x1F) << 3) | (((tz as u16) & 0x1F) << 8);
    word.to_le_bytes()
}

#[inline(always)]
const fn unpack_block_header_f32(lo: u8, hi: u8) -> (u16, u32, u32) {
    let word = u16::from_le_bytes([lo, hi]);
    let mode = word & 0x7;
    let width = ((word >> 3) & 0x1F) as u32;
    let tz = ((word >> 8) & 0x1F) as u32;
    (mode, width, tz)
}

#[inline(always)]
fn dfcm_hash_u64(prev_hash: usize, delta: u64) -> usize {
    ((prev_hash << 2) ^ ((delta >> 40) as usize)) & DFCM_MASK
}

#[inline(always)]
fn dfcm_hash_u32(prev_hash: usize, delta: u32) -> usize {
    ((prev_hash << 2) ^ ((delta >> 18) as usize)) & DFCM_MASK
}

/// Pack 16 `u64` values of uniform bit-width `width` (`1 <= width <= 63`) into
/// `2 * width` bytes using two independent interleaved 8-value streams.
#[inline(always)]
pub fn pack_16_u64(vals: &[u64; 16], width: u32, dst: &mut [u8]) {
    let even = [
        vals[0], vals[2], vals[4], vals[6], vals[8], vals[10], vals[12], vals[14],
    ];
    let odd = [
        vals[1], vals[3], vals[5], vals[7], vals[9], vals[11], vals[13], vals[15],
    ];
    let w = width as usize;
    pack_8_u64(&even, width, &mut dst[..w]);
    pack_8_u64(&odd, width, &mut dst[w..2 * w]);
}

/// Unpack 16 `u64` values of uniform bit-width `width` (`1 <= width <= 63`) from
/// `2 * width` bytes.
#[inline(always)]
pub fn unpack_16_u64(src: &[u8], width: u32, out: &mut [u64; 16]) {
    let mut even = [0_u64; 8];
    let mut odd = [0_u64; 8];
    let w = width as usize;
    unpack_8_u64(&src[..w], width, &mut even);
    unpack_8_u64(&src[w..2 * w], width, &mut odd);

    for i in 0..8 {
        out[2 * i] = even[i];
        out[2 * i + 1] = odd[i];
    }
}

/// Pack 16 `u32` values of uniform bit-width `width` (`1 <= width <= 31`) into
/// `2 * width` bytes using two independent interleaved 8-value streams.
#[inline(always)]
pub fn pack_16_u32(vals: &[u32; 16], width: u32, dst: &mut [u8]) {
    let even = [
        vals[0], vals[2], vals[4], vals[6], vals[8], vals[10], vals[12], vals[14],
    ];
    let odd = [
        vals[1], vals[3], vals[5], vals[7], vals[9], vals[11], vals[13], vals[15],
    ];
    let w = width as usize;
    pack_8_u32(&even, width, &mut dst[..w]);
    pack_8_u32(&odd, width, &mut dst[w..2 * w]);
}

/// Unpack 16 `u32` values of uniform bit-width `width` (`1 <= width <= 31`) from
/// `2 * width` bytes.
#[inline(always)]
pub fn unpack_16_u32(src: &[u8], width: u32, out: &mut [u32; 16]) {
    let mut even = [0_u32; 8];
    let mut odd = [0_u32; 8];
    let w = width as usize;
    unpack_8_u32(&src[..w], width, &mut even);
    unpack_8_u32(&src[w..2 * w], width, &mut odd);

    for i in 0..8 {
        out[2 * i] = even[i];
        out[2 * i + 1] = odd[i];
    }
}

// ============================================================================
// Block Encoders & Decoders (`f64` & `f32`)
// ============================================================================

/// Rolling predictor state for 1D `f64` lossless streaming.
#[derive(Clone, Copy)]
pub(crate) struct StreamState64 {
    pub(crate) prev_raw: u64,
    pub(crate) m_prev: u64,
    pub(crate) d1_prev: u64,
    pub(crate) d2_prev: u64,
    pub(crate) dfcm_hash: usize,
}

impl StreamState64 {
    #[inline]
    pub(crate) fn from_seeds(s0: u64, s1: u64, s2: u64) -> Self {
        let m0 = order_map_f64(s0);
        let m1 = order_map_f64(s1);
        let m2 = order_map_f64(s2);
        let d1_0 = m1.wrapping_sub(m0);
        let d1_1 = m2.wrapping_sub(m1);
        let d2_1 = d1_1.wrapping_sub(d1_0);

        Self {
            prev_raw: s2,
            m_prev: m2,
            d1_prev: d1_1,
            d2_prev: d2_1,
            dfcm_hash: 0,
        }
    }
}

/// Rolling predictor state for 1D `f32` lossless streaming.
#[derive(Clone, Copy)]
pub(crate) struct StreamState32 {
    pub(crate) prev_raw: u32,
    pub(crate) m_prev: u32,
    pub(crate) d1_prev: u32,
    pub(crate) d2_prev: u32,
    pub(crate) dfcm_hash: usize,
}

impl StreamState32 {
    #[inline]
    pub(crate) fn from_seeds(s0: u32, s1: u32, s2: u32) -> Self {
        let m0 = order_map_f32(s0);
        let m1 = order_map_f32(s1);
        let m2 = order_map_f32(s2);
        let d1_0 = m1.wrapping_sub(m0);
        let d1_1 = m2.wrapping_sub(m1);
        let d2_1 = d1_1.wrapping_sub(d1_0);

        Self {
            prev_raw: s2,
            m_prev: m2,
            d1_prev: d1_1,
            d2_prev: d2_1,
            dfcm_hash: 0,
        }
    }
}

#[inline]
fn encode_lossless_block_16_f64(
    block: &[f64; 16],
    predictor: LosslessPredictor,
    state: &mut StreamState64,
    dfcm_table: &mut [u64; 256],
    dst: &mut [u8],
    pos: &mut usize,
) -> Result<(), CompressError> {
    let mut raw = [0_u64; 16];
    let mut m = [0_u64; 16];

    for i in 0..16 {
        let bits = block[i].to_bits();
        raw[i] = bits;
        m[i] = order_map_f64(bits);
    }

    // Compute XOR and finite-difference residuals in parallel-friendly loops.
    let mut xors = [0_u64; 16];
    let mut d1 = [0_u64; 16];
    let mut d2 = [0_u64; 16];
    let mut d3 = [0_u64; 16];

    let mut xor_or = 0_u64;
    let mut d1_or = 0_u64;
    let mut zz2_or = 0_u64;
    let mut zz3_or = 0_u64;

    let mut p_raw = state.prev_raw;
    let mut p_m = state.m_prev;
    let mut p_d1 = state.d1_prev;
    let mut p_d2 = state.d2_prev;

    for i in 0..16 {
        let xv = raw[i] ^ p_raw;
        xors[i] = xv;
        xor_or |= xv;
        p_raw = raw[i];

        let dv1 = m[i].wrapping_sub(p_m);
        d1[i] = dv1;
        d1_or |= dv1;
        p_m = m[i];

        let dv2 = dv1.wrapping_sub(p_d1);
        d2[i] = zigzag_encode_i64(dv2 as i64);
        zz2_or |= d2[i];
        p_d1 = dv1;

        let dv3 = dv2.wrapping_sub(p_d2);
        d3[i] = zigzag_encode_i64(dv3 as i64);
        zz3_or |= d3[i];
        p_d2 = dv2;
    }

    // Fast path: all 16 values identical to previous value!
    if xor_or == 0 {
        if *pos + 2 > dst.len() {
            return Err(CompressError::OutputBufferTooSmall {
                required: *pos + 2,
                available: dst.len(),
            });
        }

        dst[*pos..*pos + 2].copy_from_slice(&pack_block_header_f64(MODE_REPEAT, 0, 0));
        *pos += 2;
        state.prev_raw = p_raw;
        state.m_prev = p_m;
        state.d1_prev = p_d1;
        state.d2_prev = p_d2;
        return Ok(());
    }

    let xor_tz = xor_or.trailing_zeros().min(63);
    let xor_w = (64 - xor_or.leading_zeros()).saturating_sub(xor_tz);

    let d1_tz = d1_or.trailing_zeros().min(63);
    let mut zz1 = [0_u64; 16];
    let mut zz1_or = 0_u64;

    if matches!(
        predictor,
        LosslessPredictor::Auto | LosslessPredictor::Delta1
    ) {
        for i in 0..16 {
            let z = zigzag_encode_i64((d1[i] as i64) >> d1_tz);
            zz1[i] = z;
            zz1_or |= z;
        }
    }

    let d1_w = if zz1_or == 0 {
        0
    } else {
        64 - zz1_or.leading_zeros()
    };
    let d2_w = if zz2_or == 0 {
        0
    } else {
        64 - zz2_or.leading_zeros()
    };
    let d3_w = if zz3_or == 0 {
        0
    } else {
        64 - zz3_or.leading_zeros()
    };

    let (chosen_mode, chosen_w, chosen_tz, payload_vals) = match predictor {
        LosslessPredictor::Xor => {
            if xor_w < 64 {
                let mut shifted = [0_u64; 16];

                for i in 0..16 {
                    shifted[i] = xors[i] >> xor_tz;
                }

                (MODE_XOR_TZ, xor_w, xor_tz, shifted)
            } else {
                (MODE_RAW, 64, 0, raw)
            }
        }
        LosslessPredictor::Delta1 => {
            if d1_w < 64 {
                (MODE_DELTA1_TZ, d1_w, d1_tz, zz1)
            } else {
                (MODE_RAW, 64, 0, raw)
            }
        }
        LosslessPredictor::Delta2 => {
            if d2_w < 64 {
                (MODE_DELTA2, d2_w, 0, d2)
            } else {
                (MODE_RAW, 64, 0, raw)
            }
        }
        LosslessPredictor::Delta3 => {
            if d3_w < 64 {
                (MODE_DELTA3, d3_w, 0, d3)
            } else {
                (MODE_RAW, 64, 0, raw)
            }
        }
        LosslessPredictor::Dfcm => {
            let mut dfcm_xors = [0_u64; 16];
            let mut undo = [(0_usize, 0_u64); 16];
            let mut dfcm_or = 0_u64;
            let mut h = state.dfcm_hash;
            let mut last = state.prev_raw;

            for i in 0..16 {
                let pred = dfcm_table[h];
                undo[i] = (h, pred);
                let xv = raw[i] ^ pred;
                dfcm_xors[i] = xv;
                dfcm_or |= xv;
                dfcm_table[h] = raw[i];
                let diff = raw[i].wrapping_sub(last);
                h = dfcm_hash_u64(h, diff);
                last = raw[i];
            }

            if dfcm_or == 0 {
                state.dfcm_hash = h;
                (MODE_DFCM_XOR, 0, 0, dfcm_xors)
            } else {
                let tz = dfcm_or.trailing_zeros().min(63);
                let w = (64 - dfcm_or.leading_zeros()).saturating_sub(tz);

                if w < 64 {
                    state.dfcm_hash = h;

                    for v in &mut dfcm_xors {
                        *v >>= tz;
                    }

                    (MODE_DFCM_XOR, w, tz, dfcm_xors)
                } else {
                    for &(idx, old) in undo.iter().rev() {
                        dfcm_table[idx] = old;
                    }

                    (MODE_RAW, 64, 0, raw)
                }
            }
        }
        LosslessPredictor::Auto => {
            // Select the candidate achieving the minimum bit-width across XOR/D1/D2/D3.
            let mut best_mode = MODE_DELTA3;
            let mut best_w = d3_w;

            if d2_w < best_w {
                best_mode = MODE_DELTA2;
                best_w = d2_w;
            }

            if d1_w < best_w {
                best_mode = MODE_DELTA1_TZ;
                best_w = d1_w;
            }

            if xor_w < best_w {
                best_mode = MODE_XOR_TZ;
                best_w = xor_w;
            }

            if best_w >= 63 {
                (MODE_RAW, 64, 0, raw)
            } else if best_mode == MODE_DELTA3 {
                (MODE_DELTA3, d3_w, 0, d3)
            } else if best_mode == MODE_DELTA2 {
                (MODE_DELTA2, d2_w, 0, d2)
            } else if best_mode == MODE_DELTA1_TZ {
                (MODE_DELTA1_TZ, d1_w, d1_tz, zz1)
            } else {
                let mut shifted = [0_u64; 16];

                for i in 0..16 {
                    shifted[i] = xors[i] >> xor_tz;
                }

                (MODE_XOR_TZ, xor_w, xor_tz, shifted)
            }
        }
    };

    let payload_bytes = if chosen_mode == MODE_RAW {
        16 * 8
    } else {
        (chosen_w as usize) * 2
    };

    if *pos + 2 + payload_bytes > dst.len() {
        return Err(CompressError::OutputBufferTooSmall {
            required: *pos + 2 + payload_bytes,
            available: dst.len(),
        });
    }

    let hdr_w = if chosen_mode == MODE_RAW { 0 } else { chosen_w };
    dst[*pos..*pos + 2].copy_from_slice(&pack_block_header_f64(chosen_mode, hdr_w, chosen_tz));
    *pos += 2;

    if chosen_mode == MODE_RAW {
        for &bits in &raw {
            dst[*pos..*pos + 8].copy_from_slice(&bits.to_le_bytes());
            *pos += 8;
        }
    } else if chosen_w > 0 {
        pack_16_u64(
            &payload_vals,
            chosen_w,
            &mut dst[*pos..*pos + payload_bytes],
        );
        *pos += payload_bytes;
    }

    state.prev_raw = p_raw;
    state.m_prev = p_m;
    state.d1_prev = p_d1;
    state.d2_prev = p_d2;

    Ok(())
}

#[inline]
fn decode_lossless_block_16_f64(
    src: &[u8],
    pos: &mut usize,
    state: &mut StreamState64,
    dfcm_table: &mut [u64; 256],
    out: &mut [f64; 16],
) -> Result<(), CompressError> {
    if *pos + 2 > src.len() {
        return Err(CompressError::TruncatedInput);
    }

    let (mode, width, tz) = unpack_block_header_f64(src[*pos], src[*pos + 1]);
    *pos += 2;

    if mode == MODE_REPEAT {
        let val = f64::from_bits(state.prev_raw);
        *out = [val; 16];
        state.d1_prev = 0;
        state.d2_prev = 0;
        return Ok(());
    }

    if mode == MODE_RAW {
        if *pos + 128 > src.len() {
            return Err(CompressError::TruncatedInput);
        }

        let mut p_raw = state.prev_raw;
        let mut p_m = state.m_prev;
        let mut p_d1 = state.d1_prev;
        let mut p_d2 = state.d2_prev;

        for slot in out.iter_mut() {
            let bits = u64::from_le_bytes([
                src[*pos],
                src[*pos + 1],
                src[*pos + 2],
                src[*pos + 3],
                src[*pos + 4],
                src[*pos + 5],
                src[*pos + 6],
                src[*pos + 7],
            ]);
            *pos += 8;
            *slot = f64::from_bits(bits);

            let m = order_map_f64(bits);
            let d1 = m.wrapping_sub(p_m);
            let d2 = d1.wrapping_sub(p_d1);
            p_raw = bits;
            p_m = m;
            p_d1 = d1;
            p_d2 = d2;
        }

        state.prev_raw = p_raw;
        state.m_prev = p_m;
        state.d1_prev = p_d1;
        state.d2_prev = p_d2;
        return Ok(());
    }

    if width > 63 || tz > 63 {
        return Err(CompressError::CorruptData);
    }

    let payload_bytes = (width as usize) * 2;

    if *pos + payload_bytes > src.len() {
        return Err(CompressError::TruncatedInput);
    }

    let mut unpacked = [0_u64; 16];

    if width > 0 {
        unpack_16_u64(&src[*pos..*pos + payload_bytes], width, &mut unpacked);
        *pos += payload_bytes;
    }

    let mut p_raw = state.prev_raw;
    let mut p_m = state.m_prev;
    let mut p_d1 = state.d1_prev;
    let mut p_d2 = state.d2_prev;

    match mode {
        MODE_XOR_TZ => {
            for i in 0..16 {
                let bits = p_raw ^ (unpacked[i] << tz);
                out[i] = f64::from_bits(bits);
                p_raw = bits;

                let m = order_map_f64(bits);
                let d1 = m.wrapping_sub(p_m);
                let d2 = d1.wrapping_sub(p_d1);
                p_m = m;
                p_d1 = d1;
                p_d2 = d2;
            }
        }
        MODE_DELTA1_TZ => {
            for i in 0..16 {
                let d1 = (zigzag_decode_u64(unpacked[i]) as u64) << tz;
                let m = p_m.wrapping_add(d1);
                let bits = order_unmap_f64(m);
                out[i] = f64::from_bits(bits);

                let d2 = d1.wrapping_sub(p_d1);
                p_raw = bits;
                p_m = m;
                p_d1 = d1;
                p_d2 = d2;
            }
        }
        MODE_DELTA2 => {
            for i in 0..16 {
                let d2 = zigzag_decode_u64(unpacked[i]) as u64;
                let d1 = p_d1.wrapping_add(d2);
                let m = p_m.wrapping_add(d1);
                let bits = order_unmap_f64(m);
                out[i] = f64::from_bits(bits);

                p_raw = bits;
                p_m = m;
                p_d1 = d1;
                p_d2 = d2;
            }
        }
        MODE_DELTA3 => {
            for i in 0..16 {
                let d3 = zigzag_decode_u64(unpacked[i]) as u64;
                p_d2 = p_d2.wrapping_add(d3);
                p_d1 = p_d1.wrapping_add(p_d2);
                p_m = p_m.wrapping_add(p_d1);
                let bits = order_unmap_f64(p_m);
                out[i] = f64::from_bits(bits);
                p_raw = bits;
            }
        }
        MODE_DFCM_XOR => {
            let mut h = state.dfcm_hash;

            for i in 0..16 {
                let pred = dfcm_table[h];
                let bits = pred ^ (unpacked[i] << tz);
                out[i] = f64::from_bits(bits);
                dfcm_table[h] = bits;
                let diff = bits.wrapping_sub(p_raw);
                h = dfcm_hash_u64(h, diff);
                p_raw = bits;

                let m = order_map_f64(bits);
                let d1 = m.wrapping_sub(p_m);
                let d2 = d1.wrapping_sub(p_d1);
                p_m = m;
                p_d1 = d1;
                p_d2 = d2;
            }

            state.dfcm_hash = h;
        }
        _ => return Err(CompressError::CorruptData),
    }

    state.prev_raw = p_raw;
    state.m_prev = p_m;
    state.d1_prev = p_d1;
    state.d2_prev = p_d2;

    Ok(())
}

#[inline]
fn encode_lossless_block_16_f32(
    block: &[f32; 16],
    predictor: LosslessPredictor,
    state: &mut StreamState32,
    dfcm_table: &mut [u32; 256],
    dst: &mut [u8],
    pos: &mut usize,
) -> Result<(), CompressError> {
    let mut raw = [0_u32; 16];
    let mut m = [0_u32; 16];

    for i in 0..16 {
        let bits = block[i].to_bits();
        raw[i] = bits;
        m[i] = order_map_f32(bits);
    }

    let mut xors = [0_u32; 16];
    let mut d1 = [0_u32; 16];
    let mut d2 = [0_u32; 16];
    let mut d3 = [0_u32; 16];

    let mut xor_or = 0_u32;
    let mut d1_or = 0_u32;
    let mut zz2_or = 0_u32;
    let mut zz3_or = 0_u32;

    let mut p_raw = state.prev_raw;
    let mut p_m = state.m_prev;
    let mut p_d1 = state.d1_prev;
    let mut p_d2 = state.d2_prev;

    for i in 0..16 {
        let xv = raw[i] ^ p_raw;
        xors[i] = xv;
        xor_or |= xv;
        p_raw = raw[i];

        let dv1 = m[i].wrapping_sub(p_m);
        d1[i] = dv1;
        d1_or |= dv1;
        p_m = m[i];

        let dv2 = dv1.wrapping_sub(p_d1);
        d2[i] = zigzag_encode_i32(dv2 as i32);
        zz2_or |= d2[i];
        p_d1 = dv1;

        let dv3 = dv2.wrapping_sub(p_d2);
        d3[i] = zigzag_encode_i32(dv3 as i32);
        zz3_or |= d3[i];
        p_d2 = dv2;
    }

    if xor_or == 0 {
        if *pos + 2 > dst.len() {
            return Err(CompressError::OutputBufferTooSmall {
                required: *pos + 2,
                available: dst.len(),
            });
        }

        dst[*pos..*pos + 2].copy_from_slice(&pack_block_header_f32(MODE_REPEAT, 0, 0));
        *pos += 2;
        state.prev_raw = p_raw;
        state.m_prev = p_m;
        state.d1_prev = p_d1;
        state.d2_prev = p_d2;
        return Ok(());
    }

    let xor_tz = xor_or.trailing_zeros().min(31);
    let xor_w = (32 - xor_or.leading_zeros()).saturating_sub(xor_tz);

    let d1_tz = d1_or.trailing_zeros().min(31);
    let mut zz1 = [0_u32; 16];
    let mut zz1_or = 0_u32;

    if matches!(
        predictor,
        LosslessPredictor::Auto | LosslessPredictor::Delta1
    ) {
        for i in 0..16 {
            let z = zigzag_encode_i32((d1[i] as i32) >> d1_tz);
            zz1[i] = z;
            zz1_or |= z;
        }
    }

    let d1_w = if zz1_or == 0 {
        0
    } else {
        32 - zz1_or.leading_zeros()
    };
    let d2_w = if zz2_or == 0 {
        0
    } else {
        32 - zz2_or.leading_zeros()
    };
    let d3_w = if zz3_or == 0 {
        0
    } else {
        32 - zz3_or.leading_zeros()
    };

    let (chosen_mode, chosen_w, chosen_tz, payload_vals) = match predictor {
        LosslessPredictor::Xor => {
            if xor_w < 32 {
                let mut shifted = [0_u32; 16];

                for i in 0..16 {
                    shifted[i] = xors[i] >> xor_tz;
                }

                (MODE_XOR_TZ, xor_w, xor_tz, shifted)
            } else {
                (MODE_RAW, 32, 0, raw)
            }
        }
        LosslessPredictor::Delta1 => {
            if d1_w < 32 {
                (MODE_DELTA1_TZ, d1_w, d1_tz, zz1)
            } else {
                (MODE_RAW, 32, 0, raw)
            }
        }
        LosslessPredictor::Delta2 => {
            if d2_w < 32 {
                (MODE_DELTA2, d2_w, 0, d2)
            } else {
                (MODE_RAW, 32, 0, raw)
            }
        }
        LosslessPredictor::Delta3 => {
            if d3_w < 32 {
                (MODE_DELTA3, d3_w, 0, d3)
            } else {
                (MODE_RAW, 32, 0, raw)
            }
        }
        LosslessPredictor::Dfcm => {
            let mut dfcm_xors = [0_u32; 16];
            let mut undo = [(0_usize, 0_u32); 16];
            let mut dfcm_or = 0_u32;
            let mut h = state.dfcm_hash;
            let mut last = state.prev_raw;

            for i in 0..16 {
                let pred = dfcm_table[h];
                undo[i] = (h, pred);
                let xv = raw[i] ^ pred;
                dfcm_xors[i] = xv;
                dfcm_or |= xv;
                dfcm_table[h] = raw[i];
                let diff = raw[i].wrapping_sub(last);
                h = dfcm_hash_u32(h, diff);
                last = raw[i];
            }

            if dfcm_or == 0 {
                state.dfcm_hash = h;
                (MODE_DFCM_XOR, 0, 0, dfcm_xors)
            } else {
                let tz = dfcm_or.trailing_zeros().min(31);
                let w = (32 - dfcm_or.leading_zeros()).saturating_sub(tz);

                if w < 32 {
                    state.dfcm_hash = h;

                    for v in &mut dfcm_xors {
                        *v >>= tz;
                    }

                    (MODE_DFCM_XOR, w, tz, dfcm_xors)
                } else {
                    for &(idx, old) in undo.iter().rev() {
                        dfcm_table[idx] = old;
                    }

                    (MODE_RAW, 32, 0, raw)
                }
            }
        }
        LosslessPredictor::Auto => {
            let mut best_mode = MODE_DELTA3;
            let mut best_w = d3_w;

            if d2_w < best_w {
                best_mode = MODE_DELTA2;
                best_w = d2_w;
            }

            if d1_w < best_w {
                best_mode = MODE_DELTA1_TZ;
                best_w = d1_w;
            }

            if xor_w < best_w {
                best_mode = MODE_XOR_TZ;
                best_w = xor_w;
            }

            if best_w >= 31 {
                (MODE_RAW, 32, 0, raw)
            } else if best_mode == MODE_DELTA3 {
                (MODE_DELTA3, d3_w, 0, d3)
            } else if best_mode == MODE_DELTA2 {
                (MODE_DELTA2, d2_w, 0, d2)
            } else if best_mode == MODE_DELTA1_TZ {
                (MODE_DELTA1_TZ, d1_w, d1_tz, zz1)
            } else {
                let mut shifted = [0_u32; 16];

                for i in 0..16 {
                    shifted[i] = xors[i] >> xor_tz;
                }

                (MODE_XOR_TZ, xor_w, xor_tz, shifted)
            }
        }
    };

    let payload_bytes = if chosen_mode == MODE_RAW {
        16 * 4
    } else {
        (chosen_w as usize) * 2
    };

    if *pos + 2 + payload_bytes > dst.len() {
        return Err(CompressError::OutputBufferTooSmall {
            required: *pos + 2 + payload_bytes,
            available: dst.len(),
        });
    }

    let hdr_w = if chosen_mode == MODE_RAW { 0 } else { chosen_w };
    dst[*pos..*pos + 2].copy_from_slice(&pack_block_header_f32(chosen_mode, hdr_w, chosen_tz));
    *pos += 2;

    if chosen_mode == MODE_RAW {
        for &bits in &raw {
            dst[*pos..*pos + 4].copy_from_slice(&bits.to_le_bytes());
            *pos += 4;
        }
    } else if chosen_w > 0 {
        pack_16_u32(
            &payload_vals,
            chosen_w,
            &mut dst[*pos..*pos + payload_bytes],
        );
        *pos += payload_bytes;
    }

    state.prev_raw = p_raw;
    state.m_prev = p_m;
    state.d1_prev = p_d1;
    state.d2_prev = p_d2;

    Ok(())
}

#[inline]
fn decode_lossless_block_16_f32(
    src: &[u8],
    pos: &mut usize,
    state: &mut StreamState32,
    dfcm_table: &mut [u32; 256],
    out: &mut [f32; 16],
) -> Result<(), CompressError> {
    if *pos + 2 > src.len() {
        return Err(CompressError::TruncatedInput);
    }

    let (mode, width, tz) = unpack_block_header_f32(src[*pos], src[*pos + 1]);
    *pos += 2;

    if mode == MODE_REPEAT {
        let val = f32::from_bits(state.prev_raw);
        *out = [val; 16];
        state.d1_prev = 0;
        state.d2_prev = 0;
        return Ok(());
    }

    if mode == MODE_RAW {
        if *pos + 64 > src.len() {
            return Err(CompressError::TruncatedInput);
        }

        let mut p_raw = state.prev_raw;
        let mut p_m = state.m_prev;
        let mut p_d1 = state.d1_prev;
        let mut p_d2 = state.d2_prev;

        for slot in out.iter_mut() {
            let bits = u32::from_le_bytes([src[*pos], src[*pos + 1], src[*pos + 2], src[*pos + 3]]);
            *pos += 4;
            *slot = f32::from_bits(bits);

            let m = order_map_f32(bits);
            let d1 = m.wrapping_sub(p_m);
            let d2 = d1.wrapping_sub(p_d1);
            p_raw = bits;
            p_m = m;
            p_d1 = d1;
            p_d2 = d2;
        }

        state.prev_raw = p_raw;
        state.m_prev = p_m;
        state.d1_prev = p_d1;
        state.d2_prev = p_d2;
        return Ok(());
    }

    if width > 31 || tz > 31 {
        return Err(CompressError::CorruptData);
    }

    let payload_bytes = (width as usize) * 2;

    if *pos + payload_bytes > src.len() {
        return Err(CompressError::TruncatedInput);
    }

    let mut unpacked = [0_u32; 16];

    if width > 0 {
        unpack_16_u32(&src[*pos..*pos + payload_bytes], width, &mut unpacked);
        *pos += payload_bytes;
    }

    let mut p_raw = state.prev_raw;
    let mut p_m = state.m_prev;
    let mut p_d1 = state.d1_prev;
    let mut p_d2 = state.d2_prev;

    match mode {
        MODE_XOR_TZ => {
            for i in 0..16 {
                let bits = p_raw ^ (unpacked[i] << tz);
                out[i] = f32::from_bits(bits);
                p_raw = bits;

                let m = order_map_f32(bits);
                let d1 = m.wrapping_sub(p_m);
                let d2 = d1.wrapping_sub(p_d1);
                p_m = m;
                p_d1 = d1;
                p_d2 = d2;
            }
        }
        MODE_DELTA1_TZ => {
            for i in 0..16 {
                let d1 = (zigzag_decode_u32(unpacked[i]) as u32) << tz;
                let m = p_m.wrapping_add(d1);
                let bits = order_unmap_f32(m);
                out[i] = f32::from_bits(bits);

                let d2 = d1.wrapping_sub(p_d1);
                p_raw = bits;
                p_m = m;
                p_d1 = d1;
                p_d2 = d2;
            }
        }
        MODE_DELTA2 => {
            for i in 0..16 {
                let d2 = zigzag_decode_u32(unpacked[i]) as u32;
                let d1 = p_d1.wrapping_add(d2);
                let m = p_m.wrapping_add(d1);
                let bits = order_unmap_f32(m);
                out[i] = f32::from_bits(bits);

                p_raw = bits;
                p_m = m;
                p_d1 = d1;
                p_d2 = d2;
            }
        }
        MODE_DELTA3 => {
            for i in 0..16 {
                let d3 = zigzag_decode_u32(unpacked[i]) as u32;
                p_d2 = p_d2.wrapping_add(d3);
                p_d1 = p_d1.wrapping_add(p_d2);
                p_m = p_m.wrapping_add(p_d1);
                let bits = order_unmap_f32(p_m);
                out[i] = f32::from_bits(bits);
                p_raw = bits;
            }
        }
        MODE_DFCM_XOR => {
            let mut h = state.dfcm_hash;

            for i in 0..16 {
                let pred = dfcm_table[h];
                let bits = pred ^ (unpacked[i] << tz);
                out[i] = f32::from_bits(bits);
                dfcm_table[h] = bits;
                let diff = bits.wrapping_sub(p_raw);
                h = dfcm_hash_u32(h, diff);
                p_raw = bits;

                let m = order_map_f32(bits);
                let d1 = m.wrapping_sub(p_m);
                let d2 = d1.wrapping_sub(p_d1);
                p_m = m;
                p_d1 = d1;
                p_d2 = d2;
            }

            state.dfcm_hash = h;
        }
        _ => return Err(CompressError::CorruptData),
    }

    state.prev_raw = p_raw;
    state.m_prev = p_m;
    state.d1_prev = p_d1;
    state.d2_prev = p_d2;

    Ok(())
}

// ============================================================================
// Public `LosslessFloatCodec` API
// ============================================================================

/// Exact bit-for-bit lossless floating-point stream compressor for IEEE-754
/// `f64` and `f32` waveforms, ODE/SPICE checkpoints, and 2D fields.
///
/// Reconstructs every sample with identical IEEE-754 bits (`to_bits() == to_bits()`),
/// including `-0.0`, subnormals, `±∞`, and arbitrary `NaN` payloads, while achieving
/// zero warm-loop heap allocations (`alloc_count == 0`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LosslessFloatCodec {
    predictor: LosslessPredictor,
}

impl LosslessFloatCodec {
    /// Construct a lossless codec using adaptive per-block predictor selection (`Auto`).
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            predictor: LosslessPredictor::Auto,
        }
    }

    /// Construct a lossless codec with an explicit [`LosslessPredictor`] strategy.
    #[inline]
    #[must_use]
    pub const fn with_predictor(predictor: LosslessPredictor) -> Self {
        Self { predictor }
    }

    /// Return the configured [`LosslessPredictor`].
    #[inline]
    #[must_use]
    pub const fn predictor(&self) -> LosslessPredictor {
        self.predictor
    }

    /// Inspect a compressed lossless stream header (`1D` or `2D`, `f64` or `f32`)
    /// and return the total number of decoded floating-point samples.
    ///
    /// # Errors
    ///
    /// Returns [`CompressError::TruncatedInput`] if `src` is shorter than the
    /// required header length, [`CompressError::InvalidHeader`] or
    /// [`CompressError::UnsupportedVersion`] if header fields are invalid, or
    /// [`CompressError::InvalidDimensions`] if the encoded length overflows `usize`.
    #[inline]
    pub fn decoded_len(src: &[u8]) -> Result<usize, CompressError> {
        if src.len() < LOSSLESS_HEADER_1D_LEN {
            return Err(CompressError::TruncatedInput);
        }

        if src[0..4] != LOSSLESS_MAGIC {
            return Err(CompressError::InvalidHeader);
        }

        if src[4] != LOSSLESS_VERSION {
            return Err(CompressError::UnsupportedVersion(src[4]));
        }

        let dtype = src[5];
        let ndims = src[6];

        if dtype > DTYPE_F32 || src[7] != 0 {
            return Err(CompressError::InvalidHeader);
        }

        match ndims {
            1 => {
                let n = u64::from_le_bytes([
                    src[8], src[9], src[10], src[11], src[12], src[13], src[14], src[15],
                ]);

                usize::try_from(n).map_err(|_| CompressError::InvalidDimensions)
            }
            2 => {
                if src.len() < LOSSLESS_HEADER_2D_LEN {
                    return Err(CompressError::TruncatedInput);
                }

                let nx = u64::from_le_bytes([
                    src[8], src[9], src[10], src[11], src[12], src[13], src[14], src[15],
                ]);
                let ny = u64::from_le_bytes([
                    src[16], src[17], src[18], src[19], src[20], src[21], src[22], src[23],
                ]);

                let nx = usize::try_from(nx).map_err(|_| CompressError::InvalidDimensions)?;
                let ny = usize::try_from(ny).map_err(|_| CompressError::InvalidDimensions)?;

                nx.checked_mul(ny).ok_or(CompressError::InvalidDimensions)
            }
            _ => Err(CompressError::InvalidHeader),
        }
    }

    /// Worst-case compressed byte capacity needed for `len` `f64` samples.
    #[inline]
    #[must_use]
    pub const fn max_compressed_len_f64(len: usize) -> usize {
        LOSSLESS_HEADER_1D_LEN + len.saturating_mul(8) + len.div_ceil(16).saturating_mul(2) + 32
    }

    /// Worst-case compressed byte capacity needed for `len` `f32` samples.
    #[inline]
    #[must_use]
    pub const fn max_compressed_len_f32(len: usize) -> usize {
        LOSSLESS_HEADER_1D_LEN + len.saturating_mul(4) + len.div_ceil(16).saturating_mul(2) + 32
    }

    /// Worst-case compressed byte capacity needed for a 2D `nx × ny` `f64` field.
    #[inline]
    #[must_use]
    pub const fn max_compressed_len_2d_f64(nx: usize, ny: usize) -> usize {
        let n = nx.saturating_mul(ny);
        LOSSLESS_HEADER_2D_LEN + n.saturating_mul(8) + n.div_ceil(16).saturating_mul(2) + 32
    }

    /// Worst-case compressed byte capacity needed for a 2D `nx × ny` `f32` field.
    #[inline]
    #[must_use]
    pub const fn max_compressed_len_2d_f32(nx: usize, ny: usize) -> usize {
        let n = nx.saturating_mul(ny);
        LOSSLESS_HEADER_2D_LEN + n.saturating_mul(4) + n.div_ceil(16).saturating_mul(2) + 32
    }

    /// Compress a 1D `f64` slice bit-for-bit losslessly into `dst` with zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`CompressError::OutputBufferTooSmall`] if `dst` cannot hold the compressed stream.
    pub fn compress_f64_into(
        &self,
        src: &[f64],
        dst: &mut [u8],
        ws: &mut CompressWorkspace,
    ) -> Result<usize, CompressError> {
        let n = src.len();

        if dst.len() < LOSSLESS_HEADER_1D_LEN {
            return Err(CompressError::OutputBufferTooSmall {
                required: LOSSLESS_HEADER_1D_LEN,
                available: dst.len(),
            });
        }

        dst[0..4].copy_from_slice(&LOSSLESS_MAGIC);
        dst[4] = LOSSLESS_VERSION;
        dst[5] = DTYPE_F64;
        dst[6] = 1;
        dst[7] = 0;
        dst[8..16].copy_from_slice(&(n as u64).to_le_bytes());

        let mut pos = LOSSLESS_HEADER_1D_LEN;

        if n < 3 {
            let need = pos + n * 8;

            if dst.len() < need {
                return Err(CompressError::OutputBufferTooSmall {
                    required: need,
                    available: dst.len(),
                });
            }

            for &x in src {
                dst[pos..pos + 8].copy_from_slice(&x.to_bits().to_le_bytes());
                pos += 8;
            }

            return Ok(pos);
        }

        if dst.len() < pos + 24 {
            return Err(CompressError::OutputBufferTooSmall {
                required: pos + 24,
                available: dst.len(),
            });
        }

        let s0 = src[0].to_bits();
        let s1 = src[1].to_bits();
        let s2 = src[2].to_bits();
        dst[pos..pos + 8].copy_from_slice(&s0.to_le_bytes());
        dst[pos + 8..pos + 16].copy_from_slice(&s1.to_le_bytes());
        dst[pos + 16..pos + 24].copy_from_slice(&s2.to_le_bytes());
        pos += 24;

        let mut state = StreamState64::from_seeds(s0, s1, s2);

        if self.predictor == LosslessPredictor::Dfcm {
            ws.dfcm_u64.fill(0);
        }

        let (chunks, tail) = src[3..].as_chunks::<16>();

        for block in chunks {
            encode_lossless_block_16_f64(
                block,
                self.predictor,
                &mut state,
                &mut ws.dfcm_u64,
                dst,
                &mut pos,
            )?;
        }

        if !tail.is_empty() {
            let need = pos + tail.len() * 8;

            if dst.len() < need {
                return Err(CompressError::OutputBufferTooSmall {
                    required: need,
                    available: dst.len(),
                });
            }

            for &x in tail {
                dst[pos..pos + 8].copy_from_slice(&x.to_bits().to_le_bytes());
                pos += 8;
            }
        }

        Ok(pos)
    }

    /// Decompress a 1D `f64` lossless stream into `dst` with zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`CompressError`] on malformed headers, truncated data, corrupt blocks,
    /// or insufficient `dst` capacity.
    pub fn decompress_f64_into(
        src: &[u8],
        dst: &mut [f64],
        ws: &mut CompressWorkspace,
    ) -> Result<usize, CompressError> {
        if src.len() < LOSSLESS_HEADER_1D_LEN {
            return Err(CompressError::TruncatedInput);
        }

        if src[0..4] != LOSSLESS_MAGIC || src[5] != DTYPE_F64 || src[6] != 1 {
            return Err(CompressError::InvalidHeader);
        }

        if src[4] != LOSSLESS_VERSION {
            return Err(CompressError::UnsupportedVersion(src[4]));
        }

        let n = u64::from_le_bytes([
            src[8], src[9], src[10], src[11], src[12], src[13], src[14], src[15],
        ]) as usize;

        if dst.len() < n {
            return Err(CompressError::OutputBufferTooSmall {
                required: n,
                available: dst.len(),
            });
        }

        let mut pos = LOSSLESS_HEADER_1D_LEN;

        if n < 3 {
            if pos + n * 8 > src.len() {
                return Err(CompressError::TruncatedInput);
            }

            for slot in &mut dst[..n] {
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

            return Ok(n);
        }

        if pos + 24 > src.len() {
            return Err(CompressError::TruncatedInput);
        }

        let s0 = u64::from_le_bytes([
            src[pos],
            src[pos + 1],
            src[pos + 2],
            src[pos + 3],
            src[pos + 4],
            src[pos + 5],
            src[pos + 6],
            src[pos + 7],
        ]);
        let s1 = u64::from_le_bytes([
            src[pos + 8],
            src[pos + 9],
            src[pos + 10],
            src[pos + 11],
            src[pos + 12],
            src[pos + 13],
            src[pos + 14],
            src[pos + 15],
        ]);
        let s2 = u64::from_le_bytes([
            src[pos + 16],
            src[pos + 17],
            src[pos + 18],
            src[pos + 19],
            src[pos + 20],
            src[pos + 21],
            src[pos + 22],
            src[pos + 23],
        ]);
        pos += 24;

        dst[0] = f64::from_bits(s0);
        dst[1] = f64::from_bits(s1);
        dst[2] = f64::from_bits(s2);

        let mut state = StreamState64::from_seeds(s0, s1, s2);
        ws.dfcm_u64.fill(0);

        let (chunks, tail) = dst[3..n].as_chunks_mut::<16>();

        for block in chunks {
            decode_lossless_block_16_f64(src, &mut pos, &mut state, &mut ws.dfcm_u64, block)?;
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

    /// Compress a 1D `f32` slice bit-for-bit losslessly into `dst` with zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`CompressError::OutputBufferTooSmall`] if `dst` is too small.
    pub fn compress_f32_into(
        &self,
        src: &[f32],
        dst: &mut [u8],
        ws: &mut CompressWorkspace,
    ) -> Result<usize, CompressError> {
        let n = src.len();

        if dst.len() < LOSSLESS_HEADER_1D_LEN {
            return Err(CompressError::OutputBufferTooSmall {
                required: LOSSLESS_HEADER_1D_LEN,
                available: dst.len(),
            });
        }

        dst[0..4].copy_from_slice(&LOSSLESS_MAGIC);
        dst[4] = LOSSLESS_VERSION;
        dst[5] = DTYPE_F32;
        dst[6] = 1;
        dst[7] = 0;
        dst[8..16].copy_from_slice(&(n as u64).to_le_bytes());

        let mut pos = LOSSLESS_HEADER_1D_LEN;

        if n < 3 {
            let need = pos + n * 4;

            if dst.len() < need {
                return Err(CompressError::OutputBufferTooSmall {
                    required: need,
                    available: dst.len(),
                });
            }

            for &x in src {
                dst[pos..pos + 4].copy_from_slice(&x.to_bits().to_le_bytes());
                pos += 4;
            }

            return Ok(pos);
        }

        if dst.len() < pos + 12 {
            return Err(CompressError::OutputBufferTooSmall {
                required: pos + 12,
                available: dst.len(),
            });
        }

        let s0 = src[0].to_bits();
        let s1 = src[1].to_bits();
        let s2 = src[2].to_bits();
        dst[pos..pos + 4].copy_from_slice(&s0.to_le_bytes());
        dst[pos + 4..pos + 8].copy_from_slice(&s1.to_le_bytes());
        dst[pos + 8..pos + 12].copy_from_slice(&s2.to_le_bytes());
        pos += 12;

        let mut state = StreamState32::from_seeds(s0, s1, s2);

        if self.predictor == LosslessPredictor::Dfcm {
            ws.dfcm_u32.fill(0);
        }

        let (chunks, tail) = src[3..].as_chunks::<16>();

        for block in chunks {
            encode_lossless_block_16_f32(
                block,
                self.predictor,
                &mut state,
                &mut ws.dfcm_u32,
                dst,
                &mut pos,
            )?;
        }

        if !tail.is_empty() {
            let need = pos + tail.len() * 4;

            if dst.len() < need {
                return Err(CompressError::OutputBufferTooSmall {
                    required: need,
                    available: dst.len(),
                });
            }

            for &x in tail {
                dst[pos..pos + 4].copy_from_slice(&x.to_bits().to_le_bytes());
                pos += 4;
            }
        }

        Ok(pos)
    }

    /// Decompress a 1D `f32` lossless stream into `dst` with zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`CompressError`] on malformed, truncated, or mismatched streams.
    pub fn decompress_f32_into(
        src: &[u8],
        dst: &mut [f32],
        ws: &mut CompressWorkspace,
    ) -> Result<usize, CompressError> {
        if src.len() < LOSSLESS_HEADER_1D_LEN {
            return Err(CompressError::TruncatedInput);
        }

        if src[0..4] != LOSSLESS_MAGIC || src[5] != DTYPE_F32 || src[6] != 1 {
            return Err(CompressError::InvalidHeader);
        }

        if src[4] != LOSSLESS_VERSION {
            return Err(CompressError::UnsupportedVersion(src[4]));
        }

        let n = u64::from_le_bytes([
            src[8], src[9], src[10], src[11], src[12], src[13], src[14], src[15],
        ]) as usize;

        if dst.len() < n {
            return Err(CompressError::OutputBufferTooSmall {
                required: n,
                available: dst.len(),
            });
        }

        let mut pos = LOSSLESS_HEADER_1D_LEN;

        if n < 3 {
            if pos + n * 4 > src.len() {
                return Err(CompressError::TruncatedInput);
            }

            for slot in &mut dst[..n] {
                let bits = u32::from_le_bytes([src[pos], src[pos + 1], src[pos + 2], src[pos + 3]]);
                pos += 4;
                *slot = f32::from_bits(bits);
            }

            return Ok(n);
        }

        if pos + 12 > src.len() {
            return Err(CompressError::TruncatedInput);
        }

        let s0 = u32::from_le_bytes([src[pos], src[pos + 1], src[pos + 2], src[pos + 3]]);
        let s1 = u32::from_le_bytes([src[pos + 4], src[pos + 5], src[pos + 6], src[pos + 7]]);
        let s2 = u32::from_le_bytes([src[pos + 8], src[pos + 9], src[pos + 10], src[pos + 11]]);
        pos += 12;

        dst[0] = f32::from_bits(s0);
        dst[1] = f32::from_bits(s1);
        dst[2] = f32::from_bits(s2);

        let mut state = StreamState32::from_seeds(s0, s1, s2);
        ws.dfcm_u32.fill(0);

        let (chunks, tail) = dst[3..n].as_chunks_mut::<16>();

        for block in chunks {
            decode_lossless_block_16_f32(src, &mut pos, &mut state, &mut ws.dfcm_u32, block)?;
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

    /// Compress a row-major 2D `nx × ny` `f64` field bit-for-bit losslessly using
    /// the 2D Lorenzo predictor (`m[r, c] - (m[r-1, c] + m[r, c-1] - m[r-1, c-1])`)
    /// with zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`CompressError`] on dimension mismatch or insufficient output capacity.
    pub fn compress_2d_f64_into(
        &self,
        src: &[f64],
        nx: usize,
        ny: usize,
        dst: &mut [u8],
        _ws: &mut CompressWorkspace,
    ) -> Result<usize, CompressError> {
        let total = nx.checked_mul(ny).ok_or(CompressError::InvalidDimensions)?;

        if src.len() != total {
            return Err(CompressError::InvalidDimensions);
        }

        if dst.len() < LOSSLESS_HEADER_2D_LEN {
            return Err(CompressError::OutputBufferTooSmall {
                required: LOSSLESS_HEADER_2D_LEN,
                available: dst.len(),
            });
        }

        dst[0..4].copy_from_slice(&LOSSLESS_MAGIC);
        dst[4] = LOSSLESS_VERSION;
        dst[5] = DTYPE_F64;
        dst[6] = 2;
        dst[7] = 0;
        dst[8..16].copy_from_slice(&(nx as u64).to_le_bytes());
        dst[16..24].copy_from_slice(&(ny as u64).to_le_bytes());

        let mut pos = LOSSLESS_HEADER_2D_LEN;
        let mut block = [0_u64; 16];
        let mut raw_blk = [0_u64; 16];
        let mut blk_len = 0_usize;

        for r in 0..nx {
            let row_off = r * ny;

            for c in 0..ny {
                let bits = src[row_off + c].to_bits();
                let m = order_map_f64(bits);

                let pred = lorenzo2_predict_f64(src, r, c, ny);

                let res = m.wrapping_sub(pred);
                block[blk_len] = zigzag_encode_i64(res as i64);
                raw_blk[blk_len] = bits;
                blk_len += 1;

                if blk_len == 16 {
                    write_lorenzo_block_16_u64(&block, &raw_blk, dst, &mut pos)?;
                    blk_len = 0;
                }
            }
        }

        if blk_len > 0 {
            let need = pos + blk_len * 8;

            if dst.len() < need {
                return Err(CompressError::OutputBufferTooSmall {
                    required: need,
                    available: dst.len(),
                });
            }

            for &bits in &raw_blk[..blk_len] {
                dst[pos..pos + 8].copy_from_slice(&bits.to_le_bytes());
                pos += 8;
            }
        }

        Ok(pos)
    }

    /// Decompress a 2D `f64` Lorenzo lossless stream into `dst`, returning `(nx, ny)`.
    ///
    /// # Errors
    ///
    /// Returns [`CompressError`] on malformed, truncated, or mismatched streams.
    pub fn decompress_2d_f64_into(
        src: &[u8],
        dst: &mut [f64],
        _ws: &mut CompressWorkspace,
    ) -> Result<(usize, usize), CompressError> {
        if src.len() < LOSSLESS_HEADER_2D_LEN {
            return Err(CompressError::TruncatedInput);
        }

        if src[0..4] != LOSSLESS_MAGIC || src[5] != DTYPE_F64 || src[6] != 2 {
            return Err(CompressError::InvalidHeader);
        }

        if src[4] != LOSSLESS_VERSION {
            return Err(CompressError::UnsupportedVersion(src[4]));
        }

        let nx = u64::from_le_bytes([
            src[8], src[9], src[10], src[11], src[12], src[13], src[14], src[15],
        ]) as usize;
        let ny = u64::from_le_bytes([
            src[16], src[17], src[18], src[19], src[20], src[21], src[22], src[23],
        ]) as usize;
        let total = nx.checked_mul(ny).ok_or(CompressError::InvalidDimensions)?;

        if dst.len() < total {
            return Err(CompressError::OutputBufferTooSmall {
                required: total,
                available: dst.len(),
            });
        }

        let mut pos = LOSSLESS_HEADER_2D_LEN;
        let full_blocks = total / 16;
        let mut idx = 0_usize;

        for _ in 0..full_blocks {
            if pos + 2 > src.len() {
                return Err(CompressError::TruncatedInput);
            }

            let (mode, width, _tz) = unpack_block_header_f64(src[pos], src[pos + 1]);
            pos += 2;

            if mode == MODE_RAW {
                if pos + 128 > src.len() {
                    return Err(CompressError::TruncatedInput);
                }

                for _ in 0..16 {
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
                    dst[idx] = f64::from_bits(bits);
                    idx += 1;
                }

                continue;
            }

            if mode != MODE_DELTA2 || width > 63 {
                return Err(CompressError::CorruptData);
            }

            let payload_bytes = (width as usize) * 2;

            if pos + payload_bytes > src.len() {
                return Err(CompressError::TruncatedInput);
            }

            let mut unpacked = [0_u64; 16];

            if width > 0 {
                unpack_16_u64(&src[pos..pos + payload_bytes], width, &mut unpacked);
                pos += payload_bytes;
            }

            for &z in &unpacked {
                let r = idx / ny;
                let c = idx % ny;
                let pred = lorenzo2_predict_f64(dst, r, c, ny);

                let res = zigzag_decode_u64(z) as u64;
                let m = pred.wrapping_add(res);
                dst[idx] = f64::from_bits(order_unmap_f64(m));
                idx += 1;
            }
        }

        let rem = total - idx;

        if rem > 0 {
            if pos + rem * 8 > src.len() {
                return Err(CompressError::TruncatedInput);
            }

            for _ in 0..rem {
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
                dst[idx] = f64::from_bits(bits);
                idx += 1;
            }
        }

        Ok((nx, ny))
    }

    /// Compress a row-major 2D `nx × ny` `f32` field bit-for-bit losslessly using
    /// the 2D Lorenzo predictor (`m[r, c] - (m[r-1, c] + m[r, c-1] - m[r-1, c-1])`)
    /// with zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`CompressError`] on dimension mismatch or insufficient output capacity.
    pub fn compress_2d_f32_into(
        &self,
        src: &[f32],
        nx: usize,
        ny: usize,
        dst: &mut [u8],
        _ws: &mut CompressWorkspace,
    ) -> Result<usize, CompressError> {
        let total = nx.checked_mul(ny).ok_or(CompressError::InvalidDimensions)?;

        if src.len() != total {
            return Err(CompressError::InvalidDimensions);
        }

        if dst.len() < LOSSLESS_HEADER_2D_LEN {
            return Err(CompressError::OutputBufferTooSmall {
                required: LOSSLESS_HEADER_2D_LEN,
                available: dst.len(),
            });
        }

        dst[0..4].copy_from_slice(&LOSSLESS_MAGIC);
        dst[4] = LOSSLESS_VERSION;
        dst[5] = DTYPE_F32;
        dst[6] = 2;
        dst[7] = 0;
        dst[8..16].copy_from_slice(&(nx as u64).to_le_bytes());
        dst[16..24].copy_from_slice(&(ny as u64).to_le_bytes());

        let mut pos = LOSSLESS_HEADER_2D_LEN;
        let mut block = [0_u32; 16];
        let mut raw_blk = [0_u32; 16];
        let mut blk_len = 0_usize;

        for r in 0..nx {
            let row_off = r * ny;

            for c in 0..ny {
                let bits = src[row_off + c].to_bits();
                let m = order_map_f32(bits);

                let pred = lorenzo2_predict_f32(src, r, c, ny);

                let res = m.wrapping_sub(pred);
                block[blk_len] = zigzag_encode_i32(res as i32);
                raw_blk[blk_len] = bits;
                blk_len += 1;

                if blk_len == 16 {
                    write_lorenzo_block_16_u32(&block, &raw_blk, dst, &mut pos)?;
                    blk_len = 0;
                }
            }
        }

        if blk_len > 0 {
            let need = pos + blk_len * 4;

            if dst.len() < need {
                return Err(CompressError::OutputBufferTooSmall {
                    required: need,
                    available: dst.len(),
                });
            }

            for &bits in &raw_blk[..blk_len] {
                dst[pos..pos + 4].copy_from_slice(&bits.to_le_bytes());
                pos += 4;
            }
        }

        Ok(pos)
    }

    /// Decompress a 2D `f32` Lorenzo lossless stream into `dst`, returning `(nx, ny)`.
    ///
    /// # Errors
    ///
    /// Returns [`CompressError`] on malformed, truncated, or mismatched streams.
    pub fn decompress_2d_f32_into(
        src: &[u8],
        dst: &mut [f32],
        _ws: &mut CompressWorkspace,
    ) -> Result<(usize, usize), CompressError> {
        if src.len() < LOSSLESS_HEADER_2D_LEN {
            return Err(CompressError::TruncatedInput);
        }

        if src[0..4] != LOSSLESS_MAGIC || src[5] != DTYPE_F32 || src[6] != 2 || src[7] != 0 {
            return Err(CompressError::InvalidHeader);
        }

        if src[4] != LOSSLESS_VERSION {
            return Err(CompressError::UnsupportedVersion(src[4]));
        }

        let nx = u64::from_le_bytes([
            src[8], src[9], src[10], src[11], src[12], src[13], src[14], src[15],
        ]);
        let ny = u64::from_le_bytes([
            src[16], src[17], src[18], src[19], src[20], src[21], src[22], src[23],
        ]);
        let nx = usize::try_from(nx).map_err(|_| CompressError::InvalidDimensions)?;
        let ny = usize::try_from(ny).map_err(|_| CompressError::InvalidDimensions)?;
        let total = nx.checked_mul(ny).ok_or(CompressError::InvalidDimensions)?;

        if dst.len() < total {
            return Err(CompressError::OutputBufferTooSmall {
                required: total,
                available: dst.len(),
            });
        }

        let mut pos = LOSSLESS_HEADER_2D_LEN;
        let full_blocks = total / 16;
        let mut idx = 0_usize;

        for _ in 0..full_blocks {
            if pos + 2 > src.len() {
                return Err(CompressError::TruncatedInput);
            }

            let (mode, width, _tz) = unpack_block_header_f32(src[pos], src[pos + 1]);
            pos += 2;

            if mode == MODE_RAW {
                if pos + 64 > src.len() {
                    return Err(CompressError::TruncatedInput);
                }

                for _ in 0..16 {
                    let bits =
                        u32::from_le_bytes([src[pos], src[pos + 1], src[pos + 2], src[pos + 3]]);
                    pos += 4;
                    dst[idx] = f32::from_bits(bits);
                    idx += 1;
                }

                continue;
            }

            if mode != MODE_DELTA2 || width > 31 {
                return Err(CompressError::CorruptData);
            }

            let payload_bytes = (width as usize) * 2;

            if pos + payload_bytes > src.len() {
                return Err(CompressError::TruncatedInput);
            }

            let mut unpacked = [0_u32; 16];

            if width > 0 {
                unpack_16_u32(&src[pos..pos + payload_bytes], width, &mut unpacked);
                pos += payload_bytes;
            }

            for &z in &unpacked {
                let r = idx / ny;
                let c = idx % ny;
                let pred = lorenzo2_predict_f32(dst, r, c, ny);

                let res = zigzag_decode_u32(z) as u32;
                let m = pred.wrapping_add(res);
                dst[idx] = f32::from_bits(order_unmap_f32(m));
                idx += 1;
            }
        }

        let rem = total - idx;

        if rem > 0 {
            if pos + rem * 4 > src.len() {
                return Err(CompressError::TruncatedInput);
            }

            for _ in 0..rem {
                let bits = u32::from_le_bytes([src[pos], src[pos + 1], src[pos + 2], src[pos + 3]]);
                pos += 4;
                dst[idx] = f32::from_bits(bits);
                idx += 1;
            }
        }

        Ok((nx, ny))
    }

    /// Compress a 1D `f64` slice into a newly allocated `Vec<u8>`.
    ///
    /// # Errors
    ///
    /// Returns [`CompressError`] on encoding errors.
    #[cfg(feature = "alloc")]
    pub fn compress_f64(&self, src: &[f64]) -> Result<alloc::vec::Vec<u8>, CompressError> {
        let mut out = alloc::vec![0_u8; Self::max_compressed_len_f64(src.len())];
        let mut ws = CompressWorkspace::new();
        let written = self.compress_f64_into(src, &mut out, &mut ws)?;
        out.truncate(written);
        Ok(out)
    }

    /// Decompress a 1D `f64` lossless stream into a newly allocated `Vec<f64>`.
    ///
    /// # Errors
    ///
    /// Returns [`CompressError`] on malformed or truncated streams.
    #[cfg(feature = "alloc")]
    pub fn decompress_f64(src: &[u8]) -> Result<alloc::vec::Vec<f64>, CompressError> {
        if src.len() < LOSSLESS_HEADER_1D_LEN {
            return Err(CompressError::TruncatedInput);
        }

        let n = u64::from_le_bytes([
            src[8], src[9], src[10], src[11], src[12], src[13], src[14], src[15],
        ]) as usize;
        let mut out = alloc::vec![0.0_f64; n];
        let mut ws = CompressWorkspace::new();
        let _ = Self::decompress_f64_into(src, &mut out, &mut ws)?;
        Ok(out)
    }

    /// Compress a 1D `f32` slice into a newly allocated `Vec<u8>`.
    ///
    /// # Errors
    ///
    /// Returns [`CompressError`] on encoding errors.
    #[cfg(feature = "alloc")]
    pub fn compress_f32(&self, src: &[f32]) -> Result<alloc::vec::Vec<u8>, CompressError> {
        let mut out = alloc::vec![0_u8; Self::max_compressed_len_f32(src.len())];
        let mut ws = CompressWorkspace::new();
        let written = self.compress_f32_into(src, &mut out, &mut ws)?;
        out.truncate(written);
        Ok(out)
    }

    /// Decompress a 1D `f32` lossless stream into a newly allocated `Vec<f32>`.
    ///
    /// # Errors
    ///
    /// Returns [`CompressError`] on malformed or truncated streams.
    #[cfg(feature = "alloc")]
    pub fn decompress_f32(src: &[u8]) -> Result<alloc::vec::Vec<f32>, CompressError> {
        if src.len() < LOSSLESS_HEADER_1D_LEN {
            return Err(CompressError::TruncatedInput);
        }

        let n = u64::from_le_bytes([
            src[8], src[9], src[10], src[11], src[12], src[13], src[14], src[15],
        ]) as usize;
        let mut out = alloc::vec![0.0_f32; n];
        let mut ws = CompressWorkspace::new();
        let _ = Self::decompress_f32_into(src, &mut out, &mut ws)?;
        Ok(out)
    }

    /// Compress a row-major 2D `nx × ny` `f32` field into a newly allocated `Vec<u8>`.
    ///
    /// # Errors
    ///
    /// Returns [`CompressError`] on dimension mismatch or encoding errors.
    #[cfg(feature = "alloc")]
    pub fn compress_2d_f32(
        &self,
        src: &[f32],
        nx: usize,
        ny: usize,
    ) -> Result<alloc::vec::Vec<u8>, CompressError> {
        let total = nx.checked_mul(ny).ok_or(CompressError::InvalidDimensions)?;

        if src.len() != total {
            return Err(CompressError::InvalidDimensions);
        }

        let mut out = alloc::vec![0_u8; Self::max_compressed_len_2d_f32(nx, ny)];
        let mut ws = CompressWorkspace::new();
        let written = self.compress_2d_f32_into(src, nx, ny, &mut out, &mut ws)?;
        out.truncate(written);

        Ok(out)
    }

    /// Decompress a 2D `f32` Lorenzo lossless stream into a newly allocated
    /// `(Vec<f32>, nx, ny)`.
    ///
    /// # Errors
    ///
    /// Returns [`CompressError`] on malformed, truncated, or mismatched streams.
    #[cfg(feature = "alloc")]
    pub fn decompress_2d_f32(
        src: &[u8],
    ) -> Result<(alloc::vec::Vec<f32>, usize, usize), CompressError> {
        if src.len() < LOSSLESS_HEADER_2D_LEN {
            return Err(CompressError::TruncatedInput);
        }

        if src[0..4] != LOSSLESS_MAGIC || src[5] != DTYPE_F32 || src[6] != 2 || src[7] != 0 {
            return Err(CompressError::InvalidHeader);
        }

        if src[4] != LOSSLESS_VERSION {
            return Err(CompressError::UnsupportedVersion(src[4]));
        }

        let total = Self::decoded_len(src)?;
        let mut out = alloc::vec![0.0_f32; total];
        let mut ws = CompressWorkspace::new();
        let (nx, ny) = Self::decompress_2d_f32_into(src, &mut out, &mut ws)?;

        Ok((out, nx, ny))
    }
}

/// 2nd-order 2D Lorenzo predictor in order-preserving `u64` bitspace (`O(h^4)` smooth error).
#[inline(always)]
fn lorenzo2_predict_f64(grid: &[f64], r: usize, c: usize, ny: usize) -> u64 {
    let at = |rr: usize, cc: usize| order_map_f64(grid[rr * ny + cc].to_bits());

    match (r, c) {
        (0, 0) => 0,
        (0, 1) => at(0, 0),
        (0, _) => at(0, c - 1).wrapping_mul(2).wrapping_sub(at(0, c - 2)),
        (1, 0) => at(0, 0),
        (_, 0) => at(r - 1, 0).wrapping_mul(2).wrapping_sub(at(r - 2, 0)),
        (1, _) | (_, 1) => at(r - 1, c)
            .wrapping_add(at(r, c - 1))
            .wrapping_sub(at(r - 1, c - 1)),
        _ => {
            // (2 m[r-1,c] - m[r-2,c]) + (2 m[r,c-1] - m[r,c-2])
            //   - (4 m[r-1,c-1] - 2 m[r-1,c-2] - 2 m[r-2,c-1] + m[r-2,c-2])
            let p_r = at(r - 1, c).wrapping_mul(2).wrapping_sub(at(r - 2, c));
            let p_c = at(r, c - 1).wrapping_mul(2).wrapping_sub(at(r, c - 2));
            let cross = at(r - 1, c - 1)
                .wrapping_mul(4)
                .wrapping_sub(at(r - 1, c - 2).wrapping_mul(2))
                .wrapping_sub(at(r - 2, c - 1).wrapping_mul(2))
                .wrapping_add(at(r - 2, c - 2));
            p_r.wrapping_add(p_c).wrapping_sub(cross)
        }
    }
}

#[inline]
fn write_lorenzo_block_16_u64(
    zz: &[u64; 16],
    raw: &[u64; 16],
    dst: &mut [u8],
    pos: &mut usize,
) -> Result<(), CompressError> {
    let mut or_all = 0_u64;

    for &v in zz {
        or_all |= v;
    }

    let w = if or_all == 0 {
        0
    } else {
        64 - or_all.leading_zeros()
    };

    if w >= 63 {
        if *pos + 2 + 128 > dst.len() {
            return Err(CompressError::OutputBufferTooSmall {
                required: *pos + 130,
                available: dst.len(),
            });
        }

        dst[*pos..*pos + 2].copy_from_slice(&pack_block_header_f64(MODE_RAW, 0, 0));
        *pos += 2;

        for &bits in raw {
            dst[*pos..*pos + 8].copy_from_slice(&bits.to_le_bytes());
            *pos += 8;
        }

        return Ok(());
    }

    let payload_bytes = (w as usize) * 2;

    if *pos + 2 + payload_bytes > dst.len() {
        return Err(CompressError::OutputBufferTooSmall {
            required: *pos + 2 + payload_bytes,
            available: dst.len(),
        });
    }

    dst[*pos..*pos + 2].copy_from_slice(&pack_block_header_f64(MODE_DELTA2, w, 0));
    *pos += 2;

    if w > 0 {
        pack_16_u64(zz, w, &mut dst[*pos..*pos + payload_bytes]);
        *pos += payload_bytes;
    }

    Ok(())
}

/// 2nd-order 2D Lorenzo predictor in order-preserving `u32` bitspace (`O(h^4)` smooth error).
#[inline(always)]
fn lorenzo2_predict_f32(grid: &[f32], r: usize, c: usize, ny: usize) -> u32 {
    let at = |rr: usize, cc: usize| order_map_f32(grid[rr * ny + cc].to_bits());

    match (r, c) {
        (0, 0) => 0,
        (0, 1) => at(0, 0),
        (0, _) => at(0, c - 1).wrapping_mul(2).wrapping_sub(at(0, c - 2)),
        (1, 0) => at(0, 0),
        (_, 0) => at(r - 1, 0).wrapping_mul(2).wrapping_sub(at(r - 2, 0)),
        (1, _) | (_, 1) => at(r - 1, c)
            .wrapping_add(at(r, c - 1))
            .wrapping_sub(at(r - 1, c - 1)),
        _ => {
            let p_r = at(r - 1, c).wrapping_mul(2).wrapping_sub(at(r - 2, c));
            let p_c = at(r, c - 1).wrapping_mul(2).wrapping_sub(at(r, c - 2));
            let cross = at(r - 1, c - 1)
                .wrapping_mul(4)
                .wrapping_sub(at(r - 1, c - 2).wrapping_mul(2))
                .wrapping_sub(at(r - 2, c - 1).wrapping_mul(2))
                .wrapping_add(at(r - 2, c - 2));

            p_r.wrapping_add(p_c).wrapping_sub(cross)
        }
    }
}

#[inline]
fn write_lorenzo_block_16_u32(
    zz: &[u32; 16],
    raw: &[u32; 16],
    dst: &mut [u8],
    pos: &mut usize,
) -> Result<(), CompressError> {
    let mut or_all = 0_u32;

    for &v in zz {
        or_all |= v;
    }

    let w = if or_all == 0 {
        0
    } else {
        32 - or_all.leading_zeros()
    };

    if w >= 31 {
        if *pos + 2 + 64 > dst.len() {
            return Err(CompressError::OutputBufferTooSmall {
                required: *pos + 66,
                available: dst.len(),
            });
        }

        dst[*pos..*pos + 2].copy_from_slice(&pack_block_header_f32(MODE_RAW, 0, 0));
        *pos += 2;

        for &bits in raw {
            dst[*pos..*pos + 4].copy_from_slice(&bits.to_le_bytes());
            *pos += 4;
        }

        return Ok(());
    }

    let payload_bytes = (w as usize) * 2;

    if *pos + 2 + payload_bytes > dst.len() {
        return Err(CompressError::OutputBufferTooSmall {
            required: *pos + 2 + payload_bytes,
            available: dst.len(),
        });
    }

    dst[*pos..*pos + 2].copy_from_slice(&pack_block_header_f32(MODE_DELTA2, w, 0));
    *pos += 2;

    if w > 0 {
        pack_16_u32(zz, w, &mut dst[*pos..*pos + payload_bytes]);
        *pos += payload_bytes;
    }

    Ok(())
}

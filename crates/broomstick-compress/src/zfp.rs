//! ZFP-style orthogonal lifting error-bounded floating-point block compression
//! (`1D`, `2D`, `3D`, `4D` for `f64` and `f32`).
//!
//! Pure `#![no_std]` with `#![forbid(unsafe_code)]`, zero heap allocations in
//! all `*_into` encode/decode paths, strict mathematical error guarantees for
//! every finite sample, and bit-exact preservation of `NaN`, `±∞`, `+0.0`, and `-0.0`.

use super::bitstream::{BitReader, BitWriter};
use super::{CompressError, CompressWorkspace, ErrorBound};

/// Magic bytes identifying a Broomstick ZFP stream.
pub const ZFP_MAGIC: [u8; 4] = *b"BZFP";

/// Fixed stream header length in bytes.
pub const ZFP_HEADER_LEN: usize = 32;

const ZFP_VERSION: u8 = 1;
const DTYPE_F64: u8 = 0;
const DTYPE_F32: u8 = 1;

const MODE_ABS: u8 = 0;
const MODE_REL: u8 = 1;
const MODE_FIXED_RATE: u8 = 2;
const MODE_NEAR_LOSSLESS: u8 = 3;

const TAG_ALL_POS_ZERO: u64 = 0;
const TAG_ZFP: u64 = 1;
const TAG_SPECIAL: u64 = 2;
const TAG_RAW: u64 = 3;

const SPECIAL_ALL_NEG_ZERO: u64 = 0;
const SPECIAL_ZFP_ZERO_MASK: u64 = 1;

const NBMASK_64: u64 = 0xAAAA_AAAA_AAAA_AAAA;
const NBMASK_32: u32 = 0xAAAA_AAAA;

const Q_F64: i32 = 59;
const Q_F32: i32 = 28;
const MAX_K_F64: u32 = 62;
const MAX_K_F32: u32 = 30;

// Band index orders (zig-zag by total degree r + c + ...).
const BANDS_1D: [(usize, usize); 4] = [(0, 1), (1, 2), (2, 3), (3, 4)];
const ORDER_1D: [usize; 4] = [0, 1, 2, 3];

const BANDS_2D: [(usize, usize); 6] = [(0, 1), (1, 3), (3, 6), (6, 10), (10, 13), (13, 16)];
const ORDER_2D: [usize; 16] = [0, 1, 4, 2, 5, 8, 3, 6, 9, 12, 7, 10, 13, 11, 14, 15];

const BANDS_3D: [(usize, usize); 7] = [
    (0, 1),
    (1, 4),
    (4, 10),
    (10, 20),
    (20, 32),
    (32, 44),
    (44, 64),
];

const BANDS_4D: [(usize, usize); 7] = [
    (0, 1),
    (1, 5),
    (5, 15),
    (15, 35),
    (35, 66),
    (66, 106),
    (106, 256),
];

/// Compile-time 3D degree-ordered permutation of `4 × 4 × 4 = 64` coefficients.
const fn build_order_3d() -> [u8; 64] {
    let mut order = [0_u8; 64];
    let mut pos = 0_usize;
    let mut deg = 0_usize;

    while deg <= 9 {
        let mut i = 0_usize;

        while i < 4 {
            let mut j = 0_usize;

            while j < 4 {
                let mut k = 0_usize;

                while k < 4 {
                    if i + j + k == deg {
                        order[pos] = (i * 16 + j * 4 + k) as u8;
                        pos += 1;
                    }

                    k += 1;
                }

                j += 1;
            }

            i += 1;
        }

        deg += 1;
    }

    order
}

/// Compile-time 4D degree-ordered permutation of `4 × 4 × 4 × 4 = 256` coefficients.
const fn build_order_4d() -> [u8; 256] {
    let mut order = [0_u8; 256];
    let mut pos = 0_usize;
    let mut deg = 0_usize;

    while deg <= 12 {
        let mut i = 0_usize;

        while i < 4 {
            let mut j = 0_usize;

            while j < 4 {
                let mut k = 0_usize;

                while k < 4 {
                    let mut l = 0_usize;

                    while l < 4 {
                        if i + j + k + l == deg {
                            order[pos] = (((i * 4 + j) * 4 + k) * 4 + l) as u8;
                            pos += 1;
                        }

                        l += 1;
                    }

                    k += 1;
                }

                j += 1;
            }

            i += 1;
        }

        deg += 1;
    }

    order
}

const ORDER_3D: [u8; 64] = build_order_3d();
const ORDER_4D: [u8; 256] = build_order_4d();

// ============================================================================
// Portable Orthogonal Lifting & Negabinary Primitives
// ============================================================================

/// Forward 4-point Lindstrom orthogonal lifting transform on `i64`.
#[inline(always)]
pub fn fwd_lift_4_i64(b: &mut [i64; 4]) {
    let mut x = b[0];
    let mut y = b[1];
    let mut z = b[2];
    let mut w = b[3];

    x = (x + w) >> 1;
    w -= x;
    z = (z + y) >> 1;
    y -= z;
    x = (x + z) >> 1;
    z -= x;
    w = (w + y) >> 1;
    y -= w;
    w += y >> 1;
    y -= w >> 1;

    b[0] = x;
    b[1] = y;
    b[2] = z;
    b[3] = w;
}

/// Inverse 4-point Lindstrom orthogonal lifting transform on `i64`.
#[inline(always)]
pub fn inv_lift_4_i64(b: &mut [i64; 4]) {
    let mut x = b[0];
    let mut y = b[1];
    let mut z = b[2];
    let mut w = b[3];

    y += w >> 1;
    w -= y >> 1;
    y += w;
    w = (w << 1) - y;
    z += x;
    x = (x << 1) - z;
    y += z;
    z = (z << 1) - y;
    w += x;
    x = (x << 1) - w;

    b[0] = x;
    b[1] = y;
    b[2] = z;
    b[3] = w;
}

/// Forward 4-point Lindstrom orthogonal lifting transform on `i32`.
#[inline(always)]
pub fn fwd_lift_4_i32(b: &mut [i32; 4]) {
    let mut x = b[0];
    let mut y = b[1];
    let mut z = b[2];
    let mut w = b[3];

    x = (x + w) >> 1;
    w -= x;
    z = (z + y) >> 1;
    y -= z;
    x = (x + z) >> 1;
    z -= x;
    w = (w + y) >> 1;
    y -= w;
    w += y >> 1;
    y -= w >> 1;

    b[0] = x;
    b[1] = y;
    b[2] = z;
    b[3] = w;
}

/// Inverse 4-point Lindstrom orthogonal lifting transform on `i32`.
#[inline(always)]
pub fn inv_lift_4_i32(b: &mut [i32; 4]) {
    let mut x = b[0];
    let mut y = b[1];
    let mut z = b[2];
    let mut w = b[3];

    y += w >> 1;
    w -= y >> 1;
    y += w;
    w = (w << 1) - y;
    z += x;
    x = (x << 1) - z;
    y += z;
    z = (z << 1) - y;
    w += x;
    x = (x << 1) - w;

    b[0] = x;
    b[1] = y;
    b[2] = z;
    b[3] = w;
}

#[inline(always)]
fn fwd_lift_strided_i64(buf: &mut [i64], base: usize, stride: usize) {
    let mut v = [
        buf[base],
        buf[base + stride],
        buf[base + 2 * stride],
        buf[base + 3 * stride],
    ];
    fwd_lift_4_i64(&mut v);
    buf[base] = v[0];
    buf[base + stride] = v[1];
    buf[base + 2 * stride] = v[2];
    buf[base + 3 * stride] = v[3];
}

#[inline(always)]
fn inv_lift_strided_i64(buf: &mut [i64], base: usize, stride: usize) {
    let mut v = [
        buf[base],
        buf[base + stride],
        buf[base + 2 * stride],
        buf[base + 3 * stride],
    ];
    inv_lift_4_i64(&mut v);
    buf[base] = v[0];
    buf[base + stride] = v[1];
    buf[base + 2 * stride] = v[2];
    buf[base + 3 * stride] = v[3];
}

#[inline(always)]
fn fwd_lift_strided_i32(buf: &mut [i32], base: usize, stride: usize) {
    let mut v = [
        buf[base],
        buf[base + stride],
        buf[base + 2 * stride],
        buf[base + 3 * stride],
    ];
    fwd_lift_4_i32(&mut v);
    buf[base] = v[0];
    buf[base + stride] = v[1];
    buf[base + 2 * stride] = v[2];
    buf[base + 3 * stride] = v[3];
}

#[inline(always)]
fn inv_lift_strided_i32(buf: &mut [i32], base: usize, stride: usize) {
    let mut v = [
        buf[base],
        buf[base + stride],
        buf[base + 2 * stride],
        buf[base + 3 * stride],
    ];
    inv_lift_4_i32(&mut v);
    buf[base] = v[0];
    buf[base + stride] = v[1];
    buf[base + 2 * stride] = v[2];
    buf[base + 3 * stride] = v[3];
}

/// Forward separable 2D `4 × 4` orthogonal lifting transform on `i64` (row-major).
#[inline(always)]
pub fn fwd_lift_4x4_i64(block: &mut [i64; 16]) {
    for r in 0..4 {
        let base = r * 4;
        let mut row = [
            block[base],
            block[base + 1],
            block[base + 2],
            block[base + 3],
        ];
        fwd_lift_4_i64(&mut row);
        block[base] = row[0];
        block[base + 1] = row[1];
        block[base + 2] = row[2];
        block[base + 3] = row[3];
    }

    for c in 0..4 {
        let mut col = [block[c], block[c + 4], block[c + 8], block[c + 12]];
        fwd_lift_4_i64(&mut col);
        block[c] = col[0];
        block[c + 4] = col[1];
        block[c + 8] = col[2];
        block[c + 12] = col[3];
    }
}

/// Inverse separable 2D `4 × 4` orthogonal lifting transform on `i64` (row-major).
#[inline(always)]
pub fn inv_lift_4x4_i64(block: &mut [i64; 16]) {
    for c in 0..4 {
        let mut col = [block[c], block[c + 4], block[c + 8], block[c + 12]];
        inv_lift_4_i64(&mut col);
        block[c] = col[0];
        block[c + 4] = col[1];
        block[c + 8] = col[2];
        block[c + 12] = col[3];
    }

    for r in 0..4 {
        let base = r * 4;
        let mut row = [
            block[base],
            block[base + 1],
            block[base + 2],
            block[base + 3],
        ];
        inv_lift_4_i64(&mut row);
        block[base] = row[0];
        block[base + 1] = row[1];
        block[base + 2] = row[2];
        block[base + 3] = row[3];
    }
}

/// Forward separable 2D `4 × 4` orthogonal lifting transform on `i32` (row-major).
#[inline(always)]
pub fn fwd_lift_4x4_i32(block: &mut [i32; 16]) {
    for r in 0..4 {
        let base = r * 4;
        let mut row = [
            block[base],
            block[base + 1],
            block[base + 2],
            block[base + 3],
        ];
        fwd_lift_4_i32(&mut row);
        block[base] = row[0];
        block[base + 1] = row[1];
        block[base + 2] = row[2];
        block[base + 3] = row[3];
    }

    for c in 0..4 {
        let mut col = [block[c], block[c + 4], block[c + 8], block[c + 12]];
        fwd_lift_4_i32(&mut col);
        block[c] = col[0];
        block[c + 4] = col[1];
        block[c + 8] = col[2];
        block[c + 12] = col[3];
    }
}

/// Inverse separable 2D `4 × 4` orthogonal lifting transform on `i32` (row-major).
#[inline(always)]
pub fn inv_lift_4x4_i32(block: &mut [i32; 16]) {
    for c in 0..4 {
        let mut col = [block[c], block[c + 4], block[c + 8], block[c + 12]];
        inv_lift_4_i32(&mut col);
        block[c] = col[0];
        block[c + 4] = col[1];
        block[c + 8] = col[2];
        block[c + 12] = col[3];
    }

    for r in 0..4 {
        let base = r * 4;
        let mut row = [
            block[base],
            block[base + 1],
            block[base + 2],
            block[base + 3],
        ];
        inv_lift_4_i32(&mut row);
        block[base] = row[0];
        block[base + 1] = row[1];
        block[base + 2] = row[2];
        block[base + 3] = row[3];
    }
}

/// Forward separable 3D `4 × 4 × 4` orthogonal lifting transform on `i64`.
#[inline]
pub fn fwd_lift_4x4x4_i64(block: &mut [i64; 64]) {
    for i in 0..4 {
        for j in 0..4 {
            fwd_lift_strided_i64(block, i * 16 + j * 4, 1);
        }
    }

    for i in 0..4 {
        for k in 0..4 {
            fwd_lift_strided_i64(block, i * 16 + k, 4);
        }
    }

    for j in 0..4 {
        for k in 0..4 {
            fwd_lift_strided_i64(block, j * 4 + k, 16);
        }
    }
}

/// Inverse separable 3D `4 × 4 × 4` orthogonal lifting transform on `i64`.
#[inline]
pub fn inv_lift_4x4x4_i64(block: &mut [i64; 64]) {
    for j in 0..4 {
        for k in 0..4 {
            inv_lift_strided_i64(block, j * 4 + k, 16);
        }
    }

    for i in 0..4 {
        for k in 0..4 {
            inv_lift_strided_i64(block, i * 16 + k, 4);
        }
    }

    for i in 0..4 {
        for j in 0..4 {
            inv_lift_strided_i64(block, i * 16 + j * 4, 1);
        }
    }
}

/// Forward separable 3D `4 × 4 × 4` orthogonal lifting transform on `i32`.
#[inline]
pub fn fwd_lift_4x4x4_i32(block: &mut [i32; 64]) {
    for i in 0..4 {
        for j in 0..4 {
            fwd_lift_strided_i32(block, i * 16 + j * 4, 1);
        }
    }

    for i in 0..4 {
        for k in 0..4 {
            fwd_lift_strided_i32(block, i * 16 + k, 4);
        }
    }

    for j in 0..4 {
        for k in 0..4 {
            fwd_lift_strided_i32(block, j * 4 + k, 16);
        }
    }
}

/// Inverse separable 3D `4 × 4 × 4` orthogonal lifting transform on `i32`.
#[inline]
pub fn inv_lift_4x4x4_i32(block: &mut [i32; 64]) {
    for j in 0..4 {
        for k in 0..4 {
            inv_lift_strided_i32(block, j * 4 + k, 16);
        }
    }

    for i in 0..4 {
        for k in 0..4 {
            inv_lift_strided_i32(block, i * 16 + k, 4);
        }
    }

    for i in 0..4 {
        for j in 0..4 {
            inv_lift_strided_i32(block, i * 16 + j * 4, 1);
        }
    }
}

/// Forward separable 4D `4 × 4 × 4 × 4` orthogonal lifting transform on `i64`.
#[inline]
pub fn fwd_lift_4x4x4x4_i64(block: &mut [i64; 256]) {
    for base in (0..256).step_by(4) {
        fwd_lift_strided_i64(block, base, 1);
    }

    for i in 0..16 {
        for l in 0..4 {
            fwd_lift_strided_i64(block, i * 16 + l, 4);
        }
    }

    for i in 0..4 {
        for kl in 0..16 {
            fwd_lift_strided_i64(block, i * 64 + kl, 16);
        }
    }

    for jkl in 0..64 {
        fwd_lift_strided_i64(block, jkl, 64);
    }
}

/// Inverse separable 4D `4 × 4 × 4 × 4` orthogonal lifting transform on `i64`.
#[inline]
pub fn inv_lift_4x4x4x4_i64(block: &mut [i64; 256]) {
    for jkl in 0..64 {
        inv_lift_strided_i64(block, jkl, 64);
    }

    for i in 0..4 {
        for kl in 0..16 {
            inv_lift_strided_i64(block, i * 64 + kl, 16);
        }
    }

    for i in 0..16 {
        for l in 0..4 {
            inv_lift_strided_i64(block, i * 16 + l, 4);
        }
    }

    for base in (0..256).step_by(4) {
        inv_lift_strided_i64(block, base, 1);
    }
}

/// Forward separable 4D `4 × 4 × 4 × 4` orthogonal lifting transform on `i32`.
#[inline]
pub fn fwd_lift_4x4x4x4_i32(block: &mut [i32; 256]) {
    for base in (0..256).step_by(4) {
        fwd_lift_strided_i32(block, base, 1);
    }

    for i in 0..16 {
        for l in 0..4 {
            fwd_lift_strided_i32(block, i * 16 + l, 4);
        }
    }

    for i in 0..4 {
        for kl in 0..16 {
            fwd_lift_strided_i32(block, i * 64 + kl, 16);
        }
    }

    for jkl in 0..64 {
        fwd_lift_strided_i32(block, jkl, 64);
    }
}

/// Inverse separable 4D `4 × 4 × 4 × 4` orthogonal lifting transform on `i32`.
#[inline]
pub fn inv_lift_4x4x4x4_i32(block: &mut [i32; 256]) {
    for jkl in 0..64 {
        inv_lift_strided_i32(block, jkl, 64);
    }

    for i in 0..4 {
        for kl in 0..16 {
            inv_lift_strided_i32(block, i * 64 + kl, 16);
        }
    }

    for i in 0..16 {
        for l in 0..4 {
            inv_lift_strided_i32(block, i * 16 + l, 4);
        }
    }

    for base in (0..256).step_by(4) {
        inv_lift_strided_i32(block, base, 1);
    }
}

/// Reversible two's-complement `i64` to base-(-2) negabinary `u64` conversion.
#[inline(always)]
#[must_use]
pub const fn encode_negabinary_i64(x: i64) -> u64 {
    (x as u64).wrapping_add(NBMASK_64) ^ NBMASK_64
}

/// Inverse base-(-2) negabinary `u64` to two's-complement `i64` conversion.
#[inline(always)]
#[must_use]
pub const fn decode_negabinary_u64(u: u64) -> i64 {
    (u ^ NBMASK_64).wrapping_sub(NBMASK_64) as i64
}

/// Reversible two's-complement `i32` to base-(-2) negabinary `u32` conversion.
#[inline(always)]
#[must_use]
pub const fn encode_negabinary_i32(x: i32) -> u32 {
    (x as u32).wrapping_add(NBMASK_32) ^ NBMASK_32
}

/// Inverse base-(-2) negabinary `u32` to two's-complement `i32` conversion.
#[inline(always)]
#[must_use]
pub const fn decode_negabinary_u32(u: u32) -> i32 {
    (u ^ NBMASK_32).wrapping_sub(NBMASK_32) as i32
}

// ============================================================================
// Exact Exponent & Power-of-Two Scaling Helpers (`#![no_std]`)
// ============================================================================

#[inline(always)]
pub(crate) const fn unbiased_exp_f64(x: f64) -> i32 {
    let bits = x.to_bits() & 0x7FFF_FFFF_FFFF_FFFF;
    let exp = ((bits >> 52) & 0x7FF) as i32;

    if exp != 0 {
        exp - 1023
    } else if bits == 0 {
        i32::MIN
    } else {
        -1074 + (63 - bits.leading_zeros() as i32)
    }
}

const BAND_SIZES_1D: [u32; 4] = [1, 1, 1, 1];
const BAND_SIZES_2D: [u32; 6] = [1, 2, 3, 4, 3, 3];
const STEP_POS_F64: f64 = f64::from_bits(((512 + 1023) as u64) << 52);
const STEP_NEG_F64: f64 = f64::from_bits(((-512 + 1023) as u64) << 52);

/// Exact power-of-two scaling `x * 2^exp_delta` safe across all finite `f64`
/// exponents including `1e-308..1e308` and subnormals.
#[inline(always)]
pub(crate) fn scale_pow2_f64(mut x: f64, mut exp_delta: i32) -> f64 {
    if (-1022..=1023).contains(&exp_delta) {
        let factor = f64::from_bits(((exp_delta + 1023) as u64) << 52);
        return x * factor;
    }

    while exp_delta > 1023 {
        x *= STEP_POS_F64;
        exp_delta -= 512;
    }

    while exp_delta < -1022 {
        x *= STEP_NEG_F64;
        exp_delta += 512;
    }

    let factor = f64::from_bits(((exp_delta + 1023) as u64) << 52);
    x * factor
}

#[inline(always)]
fn round_to_i64(x: f64) -> i64 {
    if x >= 0.0 {
        (x + 0.5) as i64
    } else {
        (x - 0.5) as i64
    }
}

#[inline(always)]
fn round_to_i32(x: f64) -> i32 {
    if x >= 0.0 {
        (x + 0.5) as i32
    } else {
        (x - 0.5) as i32
    }
}

#[inline(always)]
const fn lift_error_bound(ndims: usize) -> f64 {
    match ndims {
        1 => 4.0,
        2 => 20.0,
        3 => 80.0,
        _ => 320.0,
    }
}

#[inline(always)]
const fn trunc_amplification(ndims: usize) -> f64 {
    // Exact (2/3) * (3.75)^d with tiny safety margin.
    match ndims {
        1 => 2.55,
        2 => 9.5,
        3 => 35.6,
        _ => 134.0,
    }
}

/// Compute largest bitplane truncation `k_min` in `0..=62` strictly guaranteeing
/// `|x_hat - x| <= eps` for a `d`-dimensional `f64` block with max exponent `e_max`.
/// Returns `None` if `eps` is tighter than the transform's precision floor (caller emits `Raw`).
#[inline]
pub fn compute_k_min_f64(e_max: i32, eps: f64, ndims: usize) -> Option<u32> {
    if eps <= 0.0 || !eps.is_finite() {
        return None;
    }

    let floor_int = lift_error_bound(ndims) + 66.0;
    let budget_int = scale_pow2_f64(eps, Q_F64 - e_max);

    if !budget_int.is_finite() || budget_int < floor_int {
        return None;
    }

    let avail = budget_int - floor_int;
    let ampl = trunc_amplification(ndims);
    let ratio = avail / ampl;

    if ratio < 1.0 {
        return Some(0);
    }

    let exp = unbiased_exp_f64(ratio);

    if exp < 0 {
        return Some(0);
    }

    let mut k = (exp as u32).min(MAX_K_F64);

    while k > 0 {
        let bound = ampl * scale_pow2_f64(1.0, k as i32) + floor_int;

        if bound <= budget_int {
            break;
        }

        k -= 1;
    }

    Some(k)
}

/// Compute largest bitplane truncation `k_min` in `0..=30` strictly guaranteeing
/// `|x_hat - x| <= eps` for a `d`-dimensional `f32` block with max exponent `e_max`.
#[inline]
pub fn compute_k_min_f32(e_max: i32, eps: f64, ndims: usize) -> Option<u32> {
    if eps <= 0.0 || !eps.is_finite() {
        return None;
    }

    let floor_int = lift_error_bound(ndims) + 18.0;
    let budget_int = scale_pow2_f64(eps, Q_F32 - e_max);

    if !budget_int.is_finite() || budget_int < floor_int {
        return None;
    }

    let avail = budget_int - floor_int;
    let ampl = trunc_amplification(ndims);
    let ratio = avail / ampl;

    if ratio < 1.0 {
        return Some(0);
    }

    let exp = unbiased_exp_f64(ratio);

    if exp < 0 {
        return Some(0);
    }

    let mut k = (exp as u32).min(MAX_K_F32);

    while k > 0 {
        let bound = ampl * scale_pow2_f64(1.0, k as i32) + floor_int;

        if bound <= budget_int {
            break;
        }

        k -= 1;
    }

    Some(k)
}

// ============================================================================
// Fixed-Rate Budget Solver (O(1) per Block)
// ============================================================================

#[inline]
fn solve_fixed_rate_k_min(
    band_tops: &[u32],
    band_sizes: &[u32],
    header_bits: u32,
    width_bits: u32,
    max_k: u32,
    budget_bits: u32,
) -> u32 {
    let mut lo = 0_u32;
    let mut hi = max_k + 1;

    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let mut active = 0_usize;

        for (b, &top) in band_tops.iter().enumerate() {
            if top > mid {
                active = b + 1;
            }
        }

        let mut total = header_bits + (active as u32) * width_bits;

        for b in 0..active {
            total += band_sizes[b] * band_tops[b].saturating_sub(mid);
        }

        if total <= budget_bits {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }

    lo.min(max_k)
}

// ============================================================================
// Block Classification & Encoding / Decoding Core (`f64` & `f32`)
// ============================================================================

#[derive(Clone, Copy, PartialEq, Eq)]
enum BlockClass {
    AllPosZero,
    AllNegZero,
    Raw,
    Normal { e_max: i32, has_pos_zero: bool },
}

#[inline]
fn classify_block_f64(vals: &[f64]) -> (BlockClass, f64, f64) {
    let mut all_pos_zero = true;
    let mut all_neg_zero = true;
    let mut has_pos_zero = false;
    let mut e_max = i32::MIN;
    let mut min_nonzero_abs = f64::INFINITY;
    let mut max_abs = 0.0_f64;

    for &x in vals {
        let bits = x.to_bits();
        let abs_bits = bits & 0x7FFF_FFFF_FFFF_FFFF;
        let exp = (abs_bits >> 52) & 0x7FF;

        if exp == 0x7FF {
            return (BlockClass::Raw, 0.0, f64::INFINITY);
        }

        if abs_bits == 0 {
            if bits == 0 {
                all_neg_zero = false;
                has_pos_zero = true;
            } else {
                all_pos_zero = false;
            }

            continue;
        }

        all_pos_zero = false;
        all_neg_zero = false;

        let ax = f64::from_bits(abs_bits);

        if ax > max_abs {
            max_abs = ax;
        }

        if ax < min_nonzero_abs {
            min_nonzero_abs = ax;
        }

        let e = if exp != 0 {
            (exp as i32) - 1023
        } else {
            -1074 + (63 - abs_bits.leading_zeros() as i32)
        };

        if e > e_max {
            e_max = e;
        }
    }

    if all_pos_zero {
        return (BlockClass::AllPosZero, 0.0, 0.0);
    }

    if all_neg_zero {
        return (BlockClass::AllNegZero, 0.0, 0.0);
    }

    // Check if any lane is `-0.0` mixed with other values -> emit Raw to keep `-0.0` bit-exact.
    for &x in vals {
        if x.to_bits() == (1_u64 << 63) {
            return (BlockClass::Raw, min_nonzero_abs, max_abs);
        }
    }

    (
        BlockClass::Normal {
            e_max,
            has_pos_zero,
        },
        min_nonzero_abs,
        max_abs,
    )
}

#[inline]
fn classify_block_f32(vals: &[f32]) -> (BlockClass, f64, f64) {
    let mut all_pos_zero = true;
    let mut all_neg_zero = true;
    let mut has_pos_zero = false;
    let mut e_max = i32::MIN;
    let mut min_nonzero_abs = f64::INFINITY;
    let mut max_abs = 0.0_f64;

    for &x in vals {
        let bits = x.to_bits();
        let abs_bits = bits & 0x7FFF_FFFF;
        let exp = (abs_bits >> 23) & 0xFF;

        if exp == 0xFF {
            return (BlockClass::Raw, 0.0, f64::INFINITY);
        }

        if abs_bits == 0 {
            if bits == 0 {
                all_neg_zero = false;
                has_pos_zero = true;
            } else {
                all_pos_zero = false;
            }

            continue;
        }

        all_pos_zero = false;
        all_neg_zero = false;

        let ax = f64::from(f32::from_bits(abs_bits));

        if ax > max_abs {
            max_abs = ax;
        }

        if ax < min_nonzero_abs {
            min_nonzero_abs = ax;
        }

        let e = if exp != 0 {
            (exp as i32) - 127
        } else {
            -149 + (31 - abs_bits.leading_zeros() as i32)
        };

        if e > e_max {
            e_max = e;
        }
    }

    if all_pos_zero {
        return (BlockClass::AllPosZero, 0.0, 0.0);
    }

    if all_neg_zero {
        return (BlockClass::AllNegZero, 0.0, 0.0);
    }

    for &x in vals {
        if x.to_bits() == (1_u32 << 31) {
            return (BlockClass::Raw, min_nonzero_abs, max_abs);
        }
    }

    (
        BlockClass::Normal {
            e_max,
            has_pos_zero,
        },
        min_nonzero_abs,
        max_abs,
    )
}

/// Encode a single 16-element (`4 × 4`) `f64` block using `fwd_lift_fn`.
#[inline]
pub(crate) fn encode_zfp_block_16_f64(
    vals: &[f64; 16],
    bound: ErrorBound,
    writer: &mut BitWriter<'_>,
    fwd_lift_fn: impl FnOnce(&mut [i64; 16]),
) -> Result<(), CompressError> {
    let (class, min_nonzero_abs, max_abs) = classify_block_f64(vals);

    match class {
        BlockClass::AllPosZero => writer.write_bits(TAG_ALL_POS_ZERO, 2),
        BlockClass::AllNegZero => {
            writer.write_bits(TAG_SPECIAL, 2)?;
            writer.write_bits(SPECIAL_ALL_NEG_ZERO, 1)
        }
        BlockClass::Raw => write_raw_f64(vals, writer),
        BlockClass::Normal {
            e_max,
            has_pos_zero,
        } => {
            if let ErrorBound::Abs(eps) = bound
                && max_abs <= eps
            {
                return writer.write_bits(TAG_ALL_POS_ZERO, 2);
            }

            let k_min_opt = match bound {
                ErrorBound::Abs(eps) => compute_k_min_f64(e_max, eps, 2),
                ErrorBound::Rel(rel) => compute_k_min_f64(e_max, rel * min_nonzero_abs, 2),
                ErrorBound::FixedRate(_) => Some(0),
                ErrorBound::NearLossless => Some(0),
            };

            let Some(mut k_min) = k_min_opt else {
                return write_raw_f64(vals, writer);
            };

            let mut coeffs = [0_i64; 16];
            let exp_delta = Q_F64 - e_max;

            if (-1022..=1023).contains(&exp_delta) {
                let scale = f64::from_bits(((exp_delta + 1023) as u64) << 52);

                for i in 0..16 {
                    coeffs[i] = round_to_i64(vals[i] * scale);
                }
            } else {
                for i in 0..16 {
                    coeffs[i] = round_to_i64(scale_pow2_f64(vals[i], exp_delta));
                }
            }

            fwd_lift_fn(&mut coeffs);

            let mut ordered = [0_u64; 16];

            for i in 0..16 {
                ordered[i] = encode_negabinary_i64(coeffs[ORDER_2D[i]]);
            }

            let band_ors = [
                ordered[0],
                ordered[1] | ordered[2],
                ordered[3] | ordered[4] | ordered[5],
                ordered[6] | ordered[7] | ordered[8] | ordered[9],
                ordered[10] | ordered[11] | ordered[12],
                ordered[13] | ordered[14] | ordered[15],
            ];

            let mut band_tops = [0_u32; 6];

            for b in 0..6 {
                band_tops[b] = if band_ors[b] == 0 {
                    0
                } else {
                    64 - band_ors[b].leading_zeros()
                };
            }

            let store_k_min = matches!(bound, ErrorBound::Rel(_) | ErrorBound::FixedRate(_));
            let base_hdr =
                2 + if has_pos_zero { 17 } else { 0 } + 12 + if store_k_min { 6 } else { 0 } + 3;

            if let ErrorBound::FixedRate(bpv) = bound {
                let budget = ((bpv * 16.0) as u32).max(base_hdr);
                k_min = solve_fixed_rate_k_min(
                    &band_tops,
                    &BAND_SIZES_2D,
                    base_hdr,
                    6,
                    MAX_K_F64,
                    budget,
                );
            }

            let mut widths = [0_u32; 6];
            let mut active_bands = 0_usize;

            for b in 0..6 {
                let w = band_tops[b].saturating_sub(k_min);
                widths[b] = w;

                if w > 0 {
                    active_bands = b + 1;
                }
            }

            // Compute exact encoded bits; emit Raw if incompressible (except FixedRate).
            let mut total_bits = base_hdr + (active_bands as u32) * 6;

            for b in 0..active_bands {
                total_bits += BAND_SIZES_2D[b] * widths[b];
            }

            if !matches!(bound, ErrorBound::FixedRate(_)) && total_bits >= 16 * 64 {
                return write_raw_f64(vals, writer);
            }

            if has_pos_zero {
                writer.write_bits(TAG_SPECIAL, 2)?;
                writer.write_bits(SPECIAL_ZFP_ZERO_MASK, 1)?;

                let mut zmask = 0_u64;

                for (i, &x) in vals.iter().enumerate() {
                    if x.to_bits() == 0 {
                        zmask |= 1_u64 << i;
                    }
                }

                writer.write_bits(zmask, 16)?;
            } else {
                writer.write_bits(TAG_ZFP, 2)?;
            }

            let biased_exp = (e_max + 1074) as u64;
            writer.write_bits(biased_exp, 12)?;

            if store_k_min {
                writer.write_bits(u64::from(k_min), 6)?;
            }

            writer.write_bits(active_bands as u64, 3)?;

            for b in 0..active_bands {
                let w = widths[b];
                writer.write_bits(u64::from(w), 6)?;

                if w > 0 {
                    let (start, end) = BANDS_2D[b];

                    for &u in &ordered[start..end] {
                        writer.write_bits(u >> k_min, w)?;
                    }
                }
            }

            Ok(())
        }
    }
}

/// Decode a single 16-element (`4 × 4`) `f64` block using `inv_lift_fn`.
#[inline]
pub(crate) fn decode_zfp_block_16_f64(
    bound: ErrorBound,
    reader: &mut BitReader<'_>,
    out: &mut [f64; 16],
    inv_lift_fn: impl FnOnce(&mut [i64; 16]),
) -> Result<(), CompressError> {
    let tag = reader.read_bits(2)?;

    if tag == TAG_ALL_POS_ZERO {
        *out = [0.0; 16];
        return Ok(());
    }

    if tag == TAG_RAW {
        for slot in out.iter_mut() {
            *slot = f64::from_bits(reader.read_u64()?);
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

    let biased_exp = reader.read_bits(12)? as i32;
    let e_max = biased_exp - 1074;

    if !(-1074..=1023).contains(&e_max) {
        return Err(CompressError::CorruptData);
    }

    let k_min = match bound {
        ErrorBound::Abs(eps) => {
            compute_k_min_f64(e_max, eps, 2).ok_or(CompressError::CorruptData)?
        }
        ErrorBound::Rel(_) | ErrorBound::FixedRate(_) => reader.read_bits(6)? as u32,
        ErrorBound::NearLossless => 0,
    };

    if k_min > MAX_K_F64 {
        return Err(CompressError::CorruptData);
    }

    let active_bands = reader.read_bits(3)? as usize;

    if active_bands > 6 {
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

    inv_lift_fn(&mut coeffs);

    let inv_delta = e_max - Q_F64;

    if (-1022..=1023).contains(&inv_delta) {
        let inv_scale = f64::from_bits(((inv_delta + 1023) as u64) << 52);

        for i in 0..16 {
            out[i] = (coeffs[i] as f64) * inv_scale;
        }
    } else {
        for i in 0..16 {
            out[i] = scale_pow2_f64(coeffs[i] as f64, inv_delta);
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

/// Encode a single 16-element (`4 × 4`) `f32` block using `fwd_lift_fn`.
#[inline]
pub(crate) fn encode_zfp_block_16_f32(
    vals: &[f32; 16],
    bound: ErrorBound,
    writer: &mut BitWriter<'_>,
    fwd_lift_fn: impl FnOnce(&mut [i32; 16]),
) -> Result<(), CompressError> {
    let (class, min_nonzero_abs, max_abs) = classify_block_f32(vals);

    match class {
        BlockClass::AllPosZero => writer.write_bits(TAG_ALL_POS_ZERO, 2),
        BlockClass::AllNegZero => {
            writer.write_bits(TAG_SPECIAL, 2)?;
            writer.write_bits(SPECIAL_ALL_NEG_ZERO, 1)
        }
        BlockClass::Raw => write_raw_f32(vals, writer),
        BlockClass::Normal {
            e_max,
            has_pos_zero,
        } => {
            if let ErrorBound::Abs(eps) = bound
                && max_abs <= eps
            {
                return writer.write_bits(TAG_ALL_POS_ZERO, 2);
            }

            let k_min_opt = match bound {
                ErrorBound::Abs(eps) => compute_k_min_f32(e_max, eps, 2),
                ErrorBound::Rel(rel) => compute_k_min_f32(e_max, rel * min_nonzero_abs, 2),
                ErrorBound::FixedRate(_) | ErrorBound::NearLossless => Some(0),
            };

            let Some(mut k_min) = k_min_opt else {
                return write_raw_f32(vals, writer);
            };

            let scale = f64::from_bits(((1023 + Q_F32 - e_max) as u64) << 52);
            let mut coeffs = [0_i32; 16];

            for i in 0..16 {
                coeffs[i] = round_to_i32(f64::from(vals[i]) * scale);
            }

            fwd_lift_fn(&mut coeffs);

            let mut ordered = [0_u32; 16];

            for i in 0..16 {
                ordered[i] = encode_negabinary_i32(coeffs[ORDER_2D[i]]);
            }

            let band_ors = [
                ordered[0],
                ordered[1] | ordered[2],
                ordered[3] | ordered[4] | ordered[5],
                ordered[6] | ordered[7] | ordered[8] | ordered[9],
                ordered[10] | ordered[11] | ordered[12],
                ordered[13] | ordered[14] | ordered[15],
            ];

            let mut band_tops = [0_u32; 6];

            for b in 0..6 {
                band_tops[b] = if band_ors[b] == 0 {
                    0
                } else {
                    32 - band_ors[b].leading_zeros()
                };
            }

            let store_k_min = matches!(bound, ErrorBound::Rel(_) | ErrorBound::FixedRate(_));
            let base_hdr =
                2 + if has_pos_zero { 17 } else { 0 } + 9 + if store_k_min { 5 } else { 0 } + 3;

            if let ErrorBound::FixedRate(bpv) = bound {
                let budget = ((bpv * 16.0) as u32).max(base_hdr);
                k_min = solve_fixed_rate_k_min(
                    &band_tops,
                    &BAND_SIZES_2D,
                    base_hdr,
                    5,
                    MAX_K_F32,
                    budget,
                );
            }

            let mut widths = [0_u32; 6];
            let mut active_bands = 0_usize;

            for b in 0..6 {
                let w = band_tops[b].saturating_sub(k_min);
                widths[b] = w;

                if w > 0 {
                    active_bands = b + 1;
                }
            }

            let mut total_bits = base_hdr + (active_bands as u32) * 5;

            for b in 0..active_bands {
                total_bits += BAND_SIZES_2D[b] * widths[b];
            }

            if !matches!(bound, ErrorBound::FixedRate(_)) && total_bits >= 16 * 32 {
                return write_raw_f32(vals, writer);
            }

            if has_pos_zero {
                writer.write_bits(TAG_SPECIAL, 2)?;
                writer.write_bits(SPECIAL_ZFP_ZERO_MASK, 1)?;

                let mut zmask = 0_u64;

                for (i, &x) in vals.iter().enumerate() {
                    if x.to_bits() == 0 {
                        zmask |= 1_u64 << i;
                    }
                }

                writer.write_bits(zmask, 16)?;
            } else {
                writer.write_bits(TAG_ZFP, 2)?;
            }

            writer.write_bits((e_max + 149) as u64, 9)?;

            if store_k_min {
                writer.write_bits(u64::from(k_min), 5)?;
            }

            writer.write_bits(active_bands as u64, 3)?;

            for b in 0..active_bands {
                let w = widths[b];
                writer.write_bits(u64::from(w), 5)?;

                if w > 0 {
                    let (start, end) = BANDS_2D[b];

                    for &u in &ordered[start..end] {
                        writer.write_bits(u64::from(u >> k_min), w)?;
                    }
                }
            }

            Ok(())
        }
    }
}

/// Decode a single 16-element (`4 × 4`) `f32` block using `inv_lift_fn`.
#[inline]
pub(crate) fn decode_zfp_block_16_f32(
    bound: ErrorBound,
    reader: &mut BitReader<'_>,
    out: &mut [f32; 16],
    inv_lift_fn: impl FnOnce(&mut [i32; 16]),
) -> Result<(), CompressError> {
    let tag = reader.read_bits(2)?;

    if tag == TAG_ALL_POS_ZERO {
        *out = [0.0; 16];
        return Ok(());
    }

    if tag == TAG_RAW {
        for slot in out.iter_mut() {
            *slot = f32::from_bits(reader.read_u32()?);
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

    let e_max = (reader.read_bits(9)? as i32) - 149;

    if !(-149..=127).contains(&e_max) {
        return Err(CompressError::CorruptData);
    }

    let k_min = match bound {
        ErrorBound::Abs(eps) => {
            compute_k_min_f32(e_max, eps, 2).ok_or(CompressError::CorruptData)?
        }
        ErrorBound::Rel(_) | ErrorBound::FixedRate(_) => reader.read_bits(5)? as u32,
        ErrorBound::NearLossless => 0,
    };

    if k_min > MAX_K_F32 {
        return Err(CompressError::CorruptData);
    }

    let active_bands = reader.read_bits(3)? as usize;

    if active_bands > 6 {
        return Err(CompressError::CorruptData);
    }

    let mut coeffs = [0_i32; 16];

    for &(start, end) in BANDS_2D.iter().take(active_bands) {
        let w = reader.read_bits(5)? as u32;

        if w > 32 {
            return Err(CompressError::CorruptData);
        }

        if w > 0 {
            for idx in start..end {
                let bits = reader.read_bits(w)? as u32;
                coeffs[ORDER_2D[idx]] = decode_negabinary_u32(bits << k_min);
            }
        }
    }

    inv_lift_fn(&mut coeffs);

    let inv_scale = f64::from_bits(((1023 + e_max - Q_F32) as u64) << 52);

    for i in 0..16 {
        out[i] = (f64::from(coeffs[i]) * inv_scale) as f32;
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

/// Encode a single 4-element (`1D`) `f64` block.
#[inline]
fn encode_zfp_block_4_f64(
    vals: &[f64; 4],
    bound: ErrorBound,
    writer: &mut BitWriter<'_>,
) -> Result<(), CompressError> {
    let (class, min_nonzero_abs, max_abs) = classify_block_f64(vals);

    match class {
        BlockClass::AllPosZero => writer.write_bits(TAG_ALL_POS_ZERO, 2),
        BlockClass::AllNegZero => {
            writer.write_bits(TAG_SPECIAL, 2)?;
            writer.write_bits(SPECIAL_ALL_NEG_ZERO, 1)
        }
        BlockClass::Raw => write_raw_f64(vals, writer),
        BlockClass::Normal {
            e_max,
            has_pos_zero,
        } => {
            if let ErrorBound::Abs(eps) = bound
                && max_abs <= eps
            {
                return writer.write_bits(TAG_ALL_POS_ZERO, 2);
            }

            let k_min_opt = match bound {
                ErrorBound::Abs(eps) => compute_k_min_f64(e_max, eps, 1),
                ErrorBound::Rel(rel) => compute_k_min_f64(e_max, rel * min_nonzero_abs, 1),
                ErrorBound::FixedRate(_) | ErrorBound::NearLossless => Some(0),
            };

            let Some(mut k_min) = k_min_opt else {
                return write_raw_f64(vals, writer);
            };

            let mut coeffs = [0_i64; 4];

            for i in 0..4 {
                coeffs[i] = round_to_i64(scale_pow2_f64(vals[i], Q_F64 - e_max));
            }

            fwd_lift_4_i64(&mut coeffs);

            let mut ordered = [0_u64; 4];
            let mut band_tops = [0_u32; 4];

            for i in 0..4 {
                let u = encode_negabinary_i64(coeffs[ORDER_1D[i]]);
                ordered[i] = u;
                band_tops[i] = if u == 0 { 0 } else { 64 - u.leading_zeros() };
            }

            let store_k_min = matches!(bound, ErrorBound::Rel(_) | ErrorBound::FixedRate(_));
            let base_hdr =
                2 + if has_pos_zero { 5 } else { 0 } + 12 + if store_k_min { 6 } else { 0 } + 3;

            if let ErrorBound::FixedRate(bpv) = bound {
                let budget = ((bpv * 4.0) as u32).max(base_hdr);
                k_min = solve_fixed_rate_k_min(
                    &band_tops,
                    &BAND_SIZES_1D,
                    base_hdr,
                    6,
                    MAX_K_F64,
                    budget,
                );
            }

            let mut widths = [0_u32; 4];
            let mut active = 0_usize;

            for b in 0..4 {
                let w = band_tops[b].saturating_sub(k_min);
                widths[b] = w;

                if w > 0 {
                    active = b + 1;
                }
            }

            let mut total_bits = base_hdr + (active as u32) * 6;

            for &w in &widths[..active] {
                total_bits += w;
            }

            if !matches!(bound, ErrorBound::FixedRate(_)) && total_bits >= 4 * 64 {
                return write_raw_f64(vals, writer);
            }

            if has_pos_zero {
                writer.write_bits(TAG_SPECIAL, 2)?;
                writer.write_bits(SPECIAL_ZFP_ZERO_MASK, 1)?;

                let mut zmask = 0_u64;

                for (i, &x) in vals.iter().enumerate() {
                    if x.to_bits() == 0 {
                        zmask |= 1_u64 << i;
                    }
                }

                writer.write_bits(zmask, 4)?;
            } else {
                writer.write_bits(TAG_ZFP, 2)?;
            }

            writer.write_bits((e_max + 1074) as u64, 12)?;

            if store_k_min {
                writer.write_bits(u64::from(k_min), 6)?;
            }

            writer.write_bits(active as u64, 3)?;

            for b in 0..active {
                let w = widths[b];
                writer.write_bits(u64::from(w), 6)?;

                if w > 0 {
                    let (start, end) = BANDS_1D[b];

                    for &u in &ordered[start..end] {
                        writer.write_bits(u >> k_min, w)?;
                    }
                }
            }

            Ok(())
        }
    }
}

#[inline]
fn decode_zfp_block_4_f64(
    bound: ErrorBound,
    reader: &mut BitReader<'_>,
    out: &mut [f64; 4],
) -> Result<(), CompressError> {
    let tag = reader.read_bits(2)?;

    if tag == TAG_ALL_POS_ZERO {
        *out = [0.0; 4];
        return Ok(());
    }

    if tag == TAG_RAW {
        for slot in out.iter_mut() {
            *slot = f64::from_bits(reader.read_u64()?);
        }

        return Ok(());
    }

    let zmask = if tag == TAG_SPECIAL {
        let sub = reader.read_bits(1)?;

        if sub == SPECIAL_ALL_NEG_ZERO {
            *out = [-0.0; 4];
            return Ok(());
        }

        reader.read_bits(4)?
    } else {
        0
    };

    let e_max = (reader.read_bits(12)? as i32) - 1074;

    if !(-1074..=1023).contains(&e_max) {
        return Err(CompressError::CorruptData);
    }

    let k_min = match bound {
        ErrorBound::Abs(eps) => {
            compute_k_min_f64(e_max, eps, 1).ok_or(CompressError::CorruptData)?
        }
        ErrorBound::Rel(_) | ErrorBound::FixedRate(_) => reader.read_bits(6)? as u32,
        ErrorBound::NearLossless => 0,
    };

    if k_min > MAX_K_F64 {
        return Err(CompressError::CorruptData);
    }

    let active = reader.read_bits(3)? as usize;

    if active > 4 {
        return Err(CompressError::CorruptData);
    }

    let mut coeffs = [0_i64; 4];

    for b in 0..active {
        let w = reader.read_bits(6)? as u32;

        if w > 64 {
            return Err(CompressError::CorruptData);
        }

        if w > 0 {
            let bits = reader.read_bits(w)?;
            coeffs[ORDER_1D[b]] = decode_negabinary_u64(bits << k_min);
        }
    }

    inv_lift_4_i64(&mut coeffs);

    for i in 0..4 {
        out[i] = scale_pow2_f64(coeffs[i] as f64, e_max - Q_F64);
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

#[inline]
fn encode_zfp_block_4_f32(
    vals: &[f32; 4],
    bound: ErrorBound,
    writer: &mut BitWriter<'_>,
) -> Result<(), CompressError> {
    let (class, min_nonzero_abs, max_abs) = classify_block_f32(vals);

    match class {
        BlockClass::AllPosZero => writer.write_bits(TAG_ALL_POS_ZERO, 2),
        BlockClass::AllNegZero => {
            writer.write_bits(TAG_SPECIAL, 2)?;
            writer.write_bits(SPECIAL_ALL_NEG_ZERO, 1)
        }
        BlockClass::Raw => write_raw_f32(vals, writer),
        BlockClass::Normal {
            e_max,
            has_pos_zero,
        } => {
            if let ErrorBound::Abs(eps) = bound
                && max_abs <= eps
            {
                return writer.write_bits(TAG_ALL_POS_ZERO, 2);
            }

            let k_min_opt = match bound {
                ErrorBound::Abs(eps) => compute_k_min_f32(e_max, eps, 1),
                ErrorBound::Rel(rel) => compute_k_min_f32(e_max, rel * min_nonzero_abs, 1),
                ErrorBound::FixedRate(_) | ErrorBound::NearLossless => Some(0),
            };

            let Some(mut k_min) = k_min_opt else {
                return write_raw_f32(vals, writer);
            };

            let scale = f64::from_bits(((1023 + Q_F32 - e_max) as u64) << 52);
            let mut coeffs = [0_i32; 4];

            for i in 0..4 {
                coeffs[i] = round_to_i32(f64::from(vals[i]) * scale);
            }

            fwd_lift_4_i32(&mut coeffs);

            let mut ordered = [0_u32; 4];
            let mut band_tops = [0_u32; 4];

            for i in 0..4 {
                let u = encode_negabinary_i32(coeffs[ORDER_1D[i]]);
                ordered[i] = u;
                band_tops[i] = if u == 0 { 0 } else { 32 - u.leading_zeros() };
            }

            let store_k_min = matches!(bound, ErrorBound::Rel(_) | ErrorBound::FixedRate(_));
            let base_hdr =
                2 + if has_pos_zero { 5 } else { 0 } + 9 + if store_k_min { 5 } else { 0 } + 3;

            if let ErrorBound::FixedRate(bpv) = bound {
                let budget = ((bpv * 4.0) as u32).max(base_hdr);
                k_min = solve_fixed_rate_k_min(
                    &band_tops,
                    &BAND_SIZES_1D,
                    base_hdr,
                    5,
                    MAX_K_F32,
                    budget,
                );
            }

            let mut widths = [0_u32; 4];
            let mut active = 0_usize;

            for b in 0..4 {
                let w = band_tops[b].saturating_sub(k_min);
                widths[b] = w;

                if w > 0 {
                    active = b + 1;
                }
            }

            let mut total_bits = base_hdr + (active as u32) * 5;

            for &w in &widths[..active] {
                total_bits += w;
            }

            if !matches!(bound, ErrorBound::FixedRate(_)) && total_bits >= 4 * 32 {
                return write_raw_f32(vals, writer);
            }

            if has_pos_zero {
                writer.write_bits(TAG_SPECIAL, 2)?;
                writer.write_bits(SPECIAL_ZFP_ZERO_MASK, 1)?;

                let mut zmask = 0_u64;

                for (i, &x) in vals.iter().enumerate() {
                    if x.to_bits() == 0 {
                        zmask |= 1_u64 << i;
                    }
                }

                writer.write_bits(zmask, 4)?;
            } else {
                writer.write_bits(TAG_ZFP, 2)?;
            }

            writer.write_bits((e_max + 149) as u64, 9)?;

            if store_k_min {
                writer.write_bits(u64::from(k_min), 5)?;
            }

            writer.write_bits(active as u64, 3)?;

            for b in 0..active {
                let w = widths[b];
                writer.write_bits(u64::from(w), 5)?;

                if w > 0 {
                    writer.write_bits(u64::from(ordered[b] >> k_min), w)?;
                }
            }

            Ok(())
        }
    }
}

#[inline]
fn decode_zfp_block_4_f32(
    bound: ErrorBound,
    reader: &mut BitReader<'_>,
    out: &mut [f32; 4],
) -> Result<(), CompressError> {
    let tag = reader.read_bits(2)?;

    if tag == TAG_ALL_POS_ZERO {
        *out = [0.0; 4];
        return Ok(());
    }

    if tag == TAG_RAW {
        for slot in out.iter_mut() {
            *slot = f32::from_bits(reader.read_u32()?);
        }

        return Ok(());
    }

    let zmask = if tag == TAG_SPECIAL {
        let sub = reader.read_bits(1)?;

        if sub == SPECIAL_ALL_NEG_ZERO {
            *out = [-0.0; 4];
            return Ok(());
        }

        reader.read_bits(4)?
    } else {
        0
    };

    let e_max = (reader.read_bits(9)? as i32) - 149;

    if !(-149..=127).contains(&e_max) {
        return Err(CompressError::CorruptData);
    }

    let k_min = match bound {
        ErrorBound::Abs(eps) => {
            compute_k_min_f32(e_max, eps, 1).ok_or(CompressError::CorruptData)?
        }
        ErrorBound::Rel(_) | ErrorBound::FixedRate(_) => reader.read_bits(5)? as u32,
        ErrorBound::NearLossless => 0,
    };

    if k_min > MAX_K_F32 {
        return Err(CompressError::CorruptData);
    }

    let active = reader.read_bits(3)? as usize;

    if active > 4 {
        return Err(CompressError::CorruptData);
    }

    let mut coeffs = [0_i32; 4];

    for b in 0..active {
        let w = reader.read_bits(5)? as u32;

        if w > 32 {
            return Err(CompressError::CorruptData);
        }

        if w > 0 {
            let bits = reader.read_bits(w)? as u32;
            coeffs[ORDER_1D[b]] = decode_negabinary_u32(bits << k_min);
        }
    }

    inv_lift_4_i32(&mut coeffs);

    let inv_scale = f64::from_bits(((1023 + e_max - Q_F32) as u64) << 52);

    for i in 0..4 {
        out[i] = (f64::from(coeffs[i]) * inv_scale) as f32;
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

// ============================================================================
// Generic 3D (64) & 4D (256) Block Encoders / Decoders
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn encode_zfp_block_nd_f64<const N: usize>(
    vals: &[f64; N],
    ndims: usize,
    order: &[u8; N],
    bands: &[(usize, usize); 7],
    bound: ErrorBound,
    coeffs: &mut [i64; N],
    ordered: &mut [u64; N],
    writer: &mut BitWriter<'_>,
    fwd_lift: impl FnOnce(&mut [i64; N]),
) -> Result<(), CompressError> {
    let (class, min_nonzero_abs, max_abs) = classify_block_f64(vals);

    match class {
        BlockClass::AllPosZero => writer.write_bits(TAG_ALL_POS_ZERO, 2),
        BlockClass::AllNegZero => {
            writer.write_bits(TAG_SPECIAL, 2)?;
            writer.write_bits(SPECIAL_ALL_NEG_ZERO, 1)
        }
        BlockClass::Raw => write_raw_f64(vals, writer),
        BlockClass::Normal {
            e_max,
            has_pos_zero,
        } => {
            if let ErrorBound::Abs(eps) = bound
                && max_abs <= eps
            {
                return writer.write_bits(TAG_ALL_POS_ZERO, 2);
            }

            let k_min_opt = match bound {
                ErrorBound::Abs(eps) => compute_k_min_f64(e_max, eps, ndims),
                ErrorBound::Rel(rel) => compute_k_min_f64(e_max, rel * min_nonzero_abs, ndims),
                ErrorBound::FixedRate(_) | ErrorBound::NearLossless => Some(0),
            };

            let Some(mut k_min) = k_min_opt else {
                return write_raw_f64(vals, writer);
            };

            for i in 0..N {
                coeffs[i] = round_to_i64(scale_pow2_f64(vals[i], Q_F64 - e_max));
            }

            fwd_lift(coeffs);

            for i in 0..N {
                ordered[i] = encode_negabinary_i64(coeffs[usize::from(order[i])]);
            }

            let mut band_sizes = [0_u32; 7];
            let mut band_tops = [0_u32; 7];

            for b in 0..7 {
                let (start, end) = bands[b];
                band_sizes[b] = (end - start) as u32;
                let mut or_acc = 0_u64;

                for &u in &ordered[start..end] {
                    or_acc |= u;
                }

                band_tops[b] = if or_acc == 0 {
                    0
                } else {
                    64 - or_acc.leading_zeros()
                };
            }

            let store_k_min = matches!(bound, ErrorBound::Rel(_) | ErrorBound::FixedRate(_));
            let base_hdr = 2
                + if has_pos_zero { 1 + (N as u32) } else { 0 }
                + 12
                + if store_k_min { 6 } else { 0 }
                + 3;

            if let ErrorBound::FixedRate(bpv) = bound {
                let budget = ((bpv * (N as f64)) as u32).max(base_hdr);
                k_min =
                    solve_fixed_rate_k_min(&band_tops, &band_sizes, base_hdr, 6, MAX_K_F64, budget);
            }

            let mut widths = [0_u32; 7];
            let mut active = 0_usize;

            for b in 0..7 {
                let w = band_tops[b].saturating_sub(k_min);
                widths[b] = w;

                if w > 0 {
                    active = b + 1;
                }
            }

            let mut total_bits = base_hdr + (active as u32) * 6;

            for b in 0..active {
                total_bits += band_sizes[b] * widths[b];
            }

            if !matches!(bound, ErrorBound::FixedRate(_)) && total_bits >= (N as u32) * 64 {
                return write_raw_f64(vals, writer);
            }

            if has_pos_zero {
                writer.write_bits(TAG_SPECIAL, 2)?;
                writer.write_bits(SPECIAL_ZFP_ZERO_MASK, 1)?;

                for chunk in vals.chunks(64) {
                    let mut mask = 0_u64;

                    for (bit, &x) in chunk.iter().enumerate() {
                        if x.to_bits() == 0 {
                            mask |= 1_u64 << bit;
                        }
                    }

                    writer.write_bits(mask, chunk.len() as u32)?;
                }
            } else {
                writer.write_bits(TAG_ZFP, 2)?;
            }

            writer.write_bits((e_max + 1074) as u64, 12)?;

            if store_k_min {
                writer.write_bits(u64::from(k_min), 6)?;
            }

            writer.write_bits(active as u64, 3)?;

            for b in 0..active {
                let w = widths[b];
                writer.write_bits(u64::from(w), 6)?;

                if w > 0 {
                    let (start, end) = bands[b];

                    for &u in &ordered[start..end] {
                        writer.write_bits(u >> k_min, w)?;
                    }
                }
            }

            Ok(())
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_zfp_block_nd_f64<const N: usize>(
    ndims: usize,
    order: &[u8; N],
    bands: &[(usize, usize); 7],
    bound: ErrorBound,
    coeffs: &mut [i64; N],
    reader: &mut BitReader<'_>,
    out: &mut [f64; N],
    inv_lift: impl FnOnce(&mut [i64; N]),
) -> Result<(), CompressError> {
    let tag = reader.read_bits(2)?;

    if tag == TAG_ALL_POS_ZERO {
        out.fill(0.0);
        return Ok(());
    }

    if tag == TAG_RAW {
        for slot in out.iter_mut() {
            *slot = f64::from_bits(reader.read_u64()?);
        }

        return Ok(());
    }

    let mut zmasks = [0_u64; 4];
    let mut has_zmask = false;

    if tag == TAG_SPECIAL {
        let sub = reader.read_bits(1)?;

        if sub == SPECIAL_ALL_NEG_ZERO {
            out.fill(-0.0);
            return Ok(());
        }

        has_zmask = true;

        for (c_idx, chunk) in out.chunks(64).enumerate() {
            zmasks[c_idx] = reader.read_bits(chunk.len() as u32)?;
        }
    }

    let e_max = (reader.read_bits(12)? as i32) - 1074;

    if !(-1074..=1023).contains(&e_max) {
        return Err(CompressError::CorruptData);
    }

    let k_min = match bound {
        ErrorBound::Abs(eps) => {
            compute_k_min_f64(e_max, eps, ndims).ok_or(CompressError::CorruptData)?
        }
        ErrorBound::Rel(_) | ErrorBound::FixedRate(_) => reader.read_bits(6)? as u32,
        ErrorBound::NearLossless => 0,
    };

    if k_min > MAX_K_F64 {
        return Err(CompressError::CorruptData);
    }

    let active = reader.read_bits(3)? as usize;

    if active > 7 {
        return Err(CompressError::CorruptData);
    }

    coeffs.fill(0);

    for &(start, end) in bands.iter().take(active) {
        let w = reader.read_bits(6)? as u32;

        if w > 64 {
            return Err(CompressError::CorruptData);
        }

        if w > 0 {
            for idx in start..end {
                let bits = reader.read_bits(w)?;
                coeffs[usize::from(order[idx])] = decode_negabinary_u64(bits << k_min);
            }
        }
    }

    inv_lift(coeffs);

    for i in 0..N {
        out[i] = scale_pow2_f64(coeffs[i] as f64, e_max - Q_F64);
    }

    if has_zmask {
        for (c_idx, chunk) in out.chunks_mut(64).enumerate() {
            let mask = zmasks[c_idx];

            if mask != 0 {
                for (bit, slot) in chunk.iter_mut().enumerate() {
                    if ((mask >> bit) & 1) != 0 {
                        *slot = 0.0;
                    }
                }
            }
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn encode_zfp_block_nd_f32<const N: usize>(
    vals: &[f32; N],
    ndims: usize,
    order: &[u8; N],
    bands: &[(usize, usize); 7],
    bound: ErrorBound,
    coeffs: &mut [i32; N],
    ordered: &mut [u32; N],
    writer: &mut BitWriter<'_>,
    fwd_lift: impl FnOnce(&mut [i32; N]),
) -> Result<(), CompressError> {
    let (class, min_nonzero_abs, max_abs) = classify_block_f32(vals);

    match class {
        BlockClass::AllPosZero => writer.write_bits(TAG_ALL_POS_ZERO, 2),
        BlockClass::AllNegZero => {
            writer.write_bits(TAG_SPECIAL, 2)?;
            writer.write_bits(SPECIAL_ALL_NEG_ZERO, 1)
        }
        BlockClass::Raw => write_raw_f32(vals, writer),
        BlockClass::Normal {
            e_max,
            has_pos_zero,
        } => {
            if let ErrorBound::Abs(eps) = bound
                && max_abs <= eps
            {
                return writer.write_bits(TAG_ALL_POS_ZERO, 2);
            }

            let k_min_opt = match bound {
                ErrorBound::Abs(eps) => compute_k_min_f32(e_max, eps, ndims),
                ErrorBound::Rel(rel) => compute_k_min_f32(e_max, rel * min_nonzero_abs, ndims),
                ErrorBound::FixedRate(_) | ErrorBound::NearLossless => Some(0),
            };

            let Some(mut k_min) = k_min_opt else {
                return write_raw_f32(vals, writer);
            };

            let scale = f64::from_bits(((1023 + Q_F32 - e_max) as u64) << 52);

            for i in 0..N {
                coeffs[i] = round_to_i32(f64::from(vals[i]) * scale);
            }

            fwd_lift(coeffs);

            for i in 0..N {
                ordered[i] = encode_negabinary_i32(coeffs[usize::from(order[i])]);
            }

            let mut band_sizes = [0_u32; 7];
            let mut band_tops = [0_u32; 7];

            for b in 0..7 {
                let (start, end) = bands[b];
                band_sizes[b] = (end - start) as u32;
                let mut or_acc = 0_u32;

                for &u in &ordered[start..end] {
                    or_acc |= u;
                }

                band_tops[b] = if or_acc == 0 {
                    0
                } else {
                    32 - or_acc.leading_zeros()
                };
            }

            let store_k_min = matches!(bound, ErrorBound::Rel(_) | ErrorBound::FixedRate(_));
            let base_hdr = 2
                + if has_pos_zero { 1 + (N as u32) } else { 0 }
                + 9
                + if store_k_min { 5 } else { 0 }
                + 3;

            if let ErrorBound::FixedRate(bpv) = bound {
                let budget = ((bpv * (N as f64)) as u32).max(base_hdr);
                k_min =
                    solve_fixed_rate_k_min(&band_tops, &band_sizes, base_hdr, 5, MAX_K_F32, budget);
            }

            let mut widths = [0_u32; 7];
            let mut active = 0_usize;

            for b in 0..7 {
                let w = band_tops[b].saturating_sub(k_min);
                widths[b] = w;

                if w > 0 {
                    active = b + 1;
                }
            }

            let mut total_bits = base_hdr + (active as u32) * 5;

            for b in 0..active {
                total_bits += band_sizes[b] * widths[b];
            }

            if !matches!(bound, ErrorBound::FixedRate(_)) && total_bits >= (N as u32) * 32 {
                return write_raw_f32(vals, writer);
            }

            if has_pos_zero {
                writer.write_bits(TAG_SPECIAL, 2)?;
                writer.write_bits(SPECIAL_ZFP_ZERO_MASK, 1)?;

                for chunk in vals.chunks(64) {
                    let mut mask = 0_u64;

                    for (bit, &x) in chunk.iter().enumerate() {
                        if x.to_bits() == 0 {
                            mask |= 1_u64 << bit;
                        }
                    }

                    writer.write_bits(mask, chunk.len() as u32)?;
                }
            } else {
                writer.write_bits(TAG_ZFP, 2)?;
            }

            writer.write_bits((e_max + 149) as u64, 9)?;

            if store_k_min {
                writer.write_bits(u64::from(k_min), 5)?;
            }

            writer.write_bits(active as u64, 3)?;

            for b in 0..active {
                let w = widths[b];
                writer.write_bits(u64::from(w), 5)?;

                if w > 0 {
                    let (start, end) = bands[b];

                    for &u in &ordered[start..end] {
                        writer.write_bits(u64::from(u >> k_min), w)?;
                    }
                }
            }

            Ok(())
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_zfp_block_nd_f32<const N: usize>(
    ndims: usize,
    order: &[u8; N],
    bands: &[(usize, usize); 7],
    bound: ErrorBound,
    coeffs: &mut [i32; N],
    reader: &mut BitReader<'_>,
    out: &mut [f32; N],
    inv_lift: impl FnOnce(&mut [i32; N]),
) -> Result<(), CompressError> {
    let tag = reader.read_bits(2)?;

    if tag == TAG_ALL_POS_ZERO {
        out.fill(0.0);
        return Ok(());
    }

    if tag == TAG_RAW {
        for slot in out.iter_mut() {
            *slot = f32::from_bits(reader.read_u32()?);
        }

        return Ok(());
    }

    let mut zmasks = [0_u64; 4];
    let mut has_zmask = false;

    if tag == TAG_SPECIAL {
        let sub = reader.read_bits(1)?;

        if sub == SPECIAL_ALL_NEG_ZERO {
            out.fill(-0.0);
            return Ok(());
        }

        has_zmask = true;

        for (c_idx, chunk) in out.chunks(64).enumerate() {
            zmasks[c_idx] = reader.read_bits(chunk.len() as u32)?;
        }
    }

    let e_max = (reader.read_bits(9)? as i32) - 149;

    if !(-149..=127).contains(&e_max) {
        return Err(CompressError::CorruptData);
    }

    let k_min = match bound {
        ErrorBound::Abs(eps) => {
            compute_k_min_f32(e_max, eps, ndims).ok_or(CompressError::CorruptData)?
        }
        ErrorBound::Rel(_) | ErrorBound::FixedRate(_) => reader.read_bits(5)? as u32,
        ErrorBound::NearLossless => 0,
    };

    if k_min > MAX_K_F32 {
        return Err(CompressError::CorruptData);
    }

    let active = reader.read_bits(3)? as usize;

    if active > 7 {
        return Err(CompressError::CorruptData);
    }

    coeffs.fill(0);

    for &(start, end) in bands.iter().take(active) {
        let w = reader.read_bits(5)? as u32;

        if w > 32 {
            return Err(CompressError::CorruptData);
        }

        if w > 0 {
            for idx in start..end {
                let bits = reader.read_bits(w)? as u32;
                coeffs[usize::from(order[idx])] = decode_negabinary_u32(bits << k_min);
            }
        }
    }

    inv_lift(coeffs);

    let inv_scale = f64::from_bits(((1023 + e_max - Q_F32) as u64) << 52);

    for i in 0..N {
        out[i] = (f64::from(coeffs[i]) * inv_scale) as f32;
    }

    if has_zmask {
        for (c_idx, chunk) in out.chunks_mut(64).enumerate() {
            let mask = zmasks[c_idx];

            if mask != 0 {
                for (bit, slot) in chunk.iter_mut().enumerate() {
                    if ((mask >> bit) & 1) != 0 {
                        *slot = 0.0;
                    }
                }
            }
        }
    }

    Ok(())
}

#[inline(always)]
fn write_raw_f64(vals: &[f64], writer: &mut BitWriter<'_>) -> Result<(), CompressError> {
    writer.write_bits(TAG_RAW, 2)?;

    for &x in vals {
        writer.write_u64(x.to_bits())?;
    }

    Ok(())
}

#[inline(always)]
fn write_raw_f32(vals: &[f32], writer: &mut BitWriter<'_>) -> Result<(), CompressError> {
    writer.write_bits(TAG_RAW, 2)?;

    for &x in vals {
        writer.write_u32(x.to_bits())?;
    }

    Ok(())
}

// ============================================================================
// Header Read/Write & Stream Validation
// ============================================================================

#[inline]
fn validate_bound(bound: ErrorBound) -> Result<(u8, u64), CompressError> {
    match bound {
        ErrorBound::Abs(eps) => {
            if !eps.is_finite() || eps < 0.0 {
                return Err(CompressError::InvalidErrorBound);
            }

            Ok((MODE_ABS, eps.to_bits()))
        }
        ErrorBound::Rel(eps) => {
            if !eps.is_finite() || eps < 0.0 {
                return Err(CompressError::InvalidErrorBound);
            }

            Ok((MODE_REL, eps.to_bits()))
        }
        ErrorBound::FixedRate(bpv) => {
            if !bpv.is_finite() || bpv <= 0.0 {
                return Err(CompressError::InvalidErrorBound);
            }

            Ok((MODE_FIXED_RATE, bpv.to_bits()))
        }
        ErrorBound::NearLossless => Ok((MODE_NEAR_LOSSLESS, 0)),
    }
}

/// Write the 32-byte ZFP stream header.
///
/// # Errors
///
/// Returns [`CompressError`] if the buffer is too small, bound is invalid, or dimensions overflow `u32`.
#[inline]
pub fn write_zfp_header(
    dst: &mut [u8],
    dtype: u8,
    ndims: u8,
    bound: ErrorBound,
    dims: [usize; 4],
) -> Result<(), CompressError> {
    if dst.len() < ZFP_HEADER_LEN {
        return Err(CompressError::OutputBufferTooSmall {
            required: ZFP_HEADER_LEN,
            available: dst.len(),
        });
    }

    let (mode, param_bits) = validate_bound(bound)?;

    for &dim in &dims {
        if u32::try_from(dim).is_err() {
            return Err(CompressError::InvalidDimensions);
        }
    }

    dst[0..4].copy_from_slice(&ZFP_MAGIC);
    dst[4] = ZFP_VERSION;
    dst[5] = dtype;
    dst[6] = ndims;
    dst[7] = mode;
    dst[8..16].copy_from_slice(&param_bits.to_le_bytes());

    for (i, &dim) in dims.iter().enumerate() {
        let off = 16 + i * 4;
        dst[off..off + 4].copy_from_slice(&(dim as u32).to_le_bytes());
    }

    Ok(())
}

/// Parsed ZFP stream header.
#[derive(Clone, Copy, Debug, PartialEq)]
#[doc(hidden)]
pub struct ZfpHeader {
    /// Element precision (`0 = f64`, `1 = f32`).
    pub dtype: u8,
    /// Dimensionality (`1..=4`).
    pub ndims: u8,
    /// Compression error bound / mode.
    pub bound: ErrorBound,
    /// Logical dimensions `[nx, ny, nz, nw]`.
    pub dims: [usize; 4],
}

#[doc(hidden)]
pub fn read_zfp_header(src: &[u8]) -> Result<ZfpHeader, CompressError> {
    if src.len() < ZFP_HEADER_LEN {
        return Err(CompressError::TruncatedInput);
    }

    if src[0..4] != ZFP_MAGIC {
        return Err(CompressError::InvalidHeader);
    }

    if src[4] != ZFP_VERSION {
        return Err(CompressError::UnsupportedVersion(src[4]));
    }

    let dtype = src[5];
    let ndims = src[6];
    let mode = src[7];

    if dtype > DTYPE_F32 || !(1..=4).contains(&ndims) {
        return Err(CompressError::InvalidHeader);
    }

    let param_bits = u64::from_le_bytes([
        src[8], src[9], src[10], src[11], src[12], src[13], src[14], src[15],
    ]);

    let bound = match mode {
        MODE_ABS => ErrorBound::Abs(f64::from_bits(param_bits)),
        MODE_REL => ErrorBound::Rel(f64::from_bits(param_bits)),
        MODE_FIXED_RATE => ErrorBound::FixedRate(f64::from_bits(param_bits)),
        MODE_NEAR_LOSSLESS => ErrorBound::NearLossless,
        _ => return Err(CompressError::InvalidHeader),
    };

    let _ = validate_bound(bound)?;

    let mut dims = [0_usize; 4];

    for (i, slot) in dims.iter_mut().enumerate() {
        let off = 16 + i * 4;
        *slot = u32::from_le_bytes([src[off], src[off + 1], src[off + 2], src[off + 3]]) as usize;
    }

    Ok(ZfpHeader {
        dtype,
        ndims,
        bound,
        dims,
    })
}

// ============================================================================
// Public `ZfpBlockCodec` API
// ============================================================================

/// Pure-Rust error-bounded ZFP-style block floating-point compressor supporting
/// `1D`, `2D`, `3D`, and `4D` arrays of `f64` and `f32`.
///
/// Uses Lindstrom's separable 4-point orthogonal lifting transform, block-floating-point
/// exponent alignment, reversible negabinary conversion, and degree-banded zero-run
/// bitplane truncation. Strictly guarantees `|x_hat[i] - x[i]| <= eps` (in `Abs` mode)
/// or `|x_hat[i] - x[i]| <= rel * |x[i]|` (in `Rel` mode) for every finite sample, while
/// preserving `NaN`, `±∞`, `+0.0`, and `-0.0` bit-for-bit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ZfpBlockCodec {
    bound: ErrorBound,
}

impl ZfpBlockCodec {
    /// Construct a new ZFP codec with the specified [`ErrorBound`].
    ///
    /// # Errors
    ///
    /// Returns [`CompressError::InvalidErrorBound`] if the tolerance or bit rate is
    /// negative, zero (for `FixedRate`), or non-finite.
    #[inline]
    pub fn new(bound: ErrorBound) -> Result<Self, CompressError> {
        let _ = validate_bound(bound)?;
        Ok(Self { bound })
    }

    /// Construct an absolute-error-bounded codec (`|x_hat - x| <= max_abs_err`).
    ///
    /// # Errors
    ///
    /// Returns [`CompressError::InvalidErrorBound`] if `max_abs_err` is negative or non-finite.
    #[inline]
    pub fn with_abs_error(max_abs_err: f64) -> Result<Self, CompressError> {
        Self::new(ErrorBound::Abs(max_abs_err))
    }

    /// Construct a relative-error-bounded codec (`|x_hat - x| <= max_rel_err * |x|`).
    ///
    /// # Errors
    ///
    /// Returns [`CompressError::InvalidErrorBound`] if `max_rel_err` is negative or non-finite.
    #[inline]
    pub fn with_rel_error(max_rel_err: f64) -> Result<Self, CompressError> {
        Self::new(ErrorBound::Rel(max_rel_err))
    }

    /// Construct a fixed-rate codec targeting `bits_per_value` bits per floating-point sample.
    ///
    /// # Errors
    ///
    /// Returns [`CompressError::InvalidErrorBound`] if `bits_per_value` is `<= 0` or non-finite.
    #[inline]
    pub fn with_fixed_rate(bits_per_value: f64) -> Result<Self, CompressError> {
        Self::new(ErrorBound::FixedRate(bits_per_value))
    }

    /// Construct a near-lossless codec retaining all transform bitplanes.
    #[inline]
    #[must_use]
    pub const fn near_lossless() -> Self {
        Self {
            bound: ErrorBound::NearLossless,
        }
    }

    /// Return the configured [`ErrorBound`].
    #[inline]
    #[must_use]
    pub const fn bound(&self) -> ErrorBound {
        self.bound
    }

    /// Inspect a compressed ZFP stream header (`1D`–`4D`, `f64` or `f32`) and
    /// return the total decoded element count.
    ///
    /// # Errors
    ///
    /// Returns [`CompressError::TruncatedInput`] if `src` is shorter than
    /// [`ZFP_HEADER_LEN`], [`CompressError::InvalidHeader`] or
    /// [`CompressError::UnsupportedVersion`] if header fields are invalid, or
    /// [`CompressError::InvalidDimensions`] if the dimension product overflows `usize`.
    #[inline]
    pub fn decoded_len(src: &[u8]) -> Result<usize, CompressError> {
        let hdr = read_zfp_header(src)?;
        let mut total = 1_usize;

        for &dim in &hdr.dims[..usize::from(hdr.ndims)] {
            total = total
                .checked_mul(dim)
                .ok_or(CompressError::InvalidDimensions)?;
        }

        Ok(total)
    }

    /// Tight worst-case compressed byte buffer capacity needed for `len` `f64` samples.
    #[inline]
    #[must_use]
    pub const fn max_compressed_len_f64(len: usize) -> usize {
        // Header + raw data + at most 1 overhead byte per 4 samples + alignment pad.
        ZFP_HEADER_LEN + len.saturating_mul(8) + len.div_ceil(4) + 32
    }

    /// Tight worst-case compressed byte buffer capacity needed for `len` `f32` samples.
    #[inline]
    #[must_use]
    pub const fn max_compressed_len_f32(len: usize) -> usize {
        ZFP_HEADER_LEN + len.saturating_mul(4) + len.div_ceil(4) + 32
    }

    /// Tight worst-case compressed byte buffer capacity needed for a 2D `nx × ny` `f64` grid.
    #[inline]
    #[must_use]
    pub const fn max_compressed_len_2d_f64(nx: usize, ny: usize) -> usize {
        let bx = nx.div_ceil(4);
        let by = ny.div_ceil(4);
        let blocks = bx.saturating_mul(by);
        ZFP_HEADER_LEN + blocks.saturating_mul(16 * 8 + 4) + 32
    }

    /// Tight worst-case compressed byte buffer capacity needed for a 2D `nx × ny` `f32` grid.
    #[inline]
    #[must_use]
    pub const fn max_compressed_len_2d_f32(nx: usize, ny: usize) -> usize {
        let bx = nx.div_ceil(4);
        let by = ny.div_ceil(4);
        let blocks = bx.saturating_mul(by);
        ZFP_HEADER_LEN + blocks.saturating_mul(16 * 4 + 4) + 32
    }

    /// Tight worst-case compressed byte buffer capacity needed for a 3D `nx × ny × nz` `f64` volume.
    #[inline]
    #[must_use]
    pub const fn max_compressed_len_3d_f64(nx: usize, ny: usize, nz: usize) -> usize {
        let blocks = nx
            .div_ceil(4)
            .saturating_mul(ny.div_ceil(4))
            .saturating_mul(nz.div_ceil(4));
        ZFP_HEADER_LEN + blocks.saturating_mul(64 * 8 + 16) + 32
    }

    /// Tight worst-case compressed byte buffer capacity needed for a 3D `nx × ny × nz` `f32` volume.
    #[inline]
    #[must_use]
    pub const fn max_compressed_len_3d_f32(nx: usize, ny: usize, nz: usize) -> usize {
        let blocks = nx
            .div_ceil(4)
            .saturating_mul(ny.div_ceil(4))
            .saturating_mul(nz.div_ceil(4));
        ZFP_HEADER_LEN + blocks.saturating_mul(64 * 4 + 16) + 32
    }

    /// Tight worst-case compressed byte buffer capacity needed for a 4D `f64` tensor.
    #[inline]
    #[must_use]
    pub const fn max_compressed_len_4d_f64(nx: usize, ny: usize, nz: usize, nw: usize) -> usize {
        let blocks = nx
            .div_ceil(4)
            .saturating_mul(ny.div_ceil(4))
            .saturating_mul(nz.div_ceil(4))
            .saturating_mul(nw.div_ceil(4));
        ZFP_HEADER_LEN + blocks.saturating_mul(256 * 8 + 40) + 32
    }

    /// Tight worst-case compressed byte buffer capacity needed for a 4D `f32` tensor.
    #[inline]
    #[must_use]
    pub const fn max_compressed_len_4d_f32(nx: usize, ny: usize, nz: usize, nw: usize) -> usize {
        let blocks = nx
            .div_ceil(4)
            .saturating_mul(ny.div_ceil(4))
            .saturating_mul(nz.div_ceil(4))
            .saturating_mul(nw.div_ceil(4));
        ZFP_HEADER_LEN + blocks.saturating_mul(256 * 4 + 40) + 32
    }

    /// Compress a 1D `f64` slice into caller-provided `dst` with zero heap allocations.
    ///
    /// Returns the number of compressed bytes written to `dst[..written]`.
    ///
    /// # Errors
    ///
    /// Returns [`CompressError::OutputBufferTooSmall`] if `dst` cannot hold the compressed stream,
    /// or [`CompressError::InvalidDimensions`] if `src.len() > u32::MAX`.
    pub fn compress_f64_into(
        &self,
        src: &[f64],
        dst: &mut [u8],
        _ws: &mut CompressWorkspace,
    ) -> Result<usize, CompressError> {
        self.compress_f64_with_lift(src, dst, fwd_lift_4x4_i64)
    }

    /// Internal/SIMD-extensible 1D `f64` compression hook allowing custom `4 × 4` lifting kernels.
    ///
    /// # Errors
    ///
    /// Returns [`CompressError::OutputBufferTooSmall`] or [`CompressError::InvalidDimensions`].
    #[doc(hidden)]
    pub fn compress_f64_with_lift(
        &self,
        src: &[f64],
        dst: &mut [u8],
        mut fwd_lift_4x4: impl FnMut(&mut [i64; 16]),
    ) -> Result<usize, CompressError> {
        write_zfp_header(dst, DTYPE_F64, 1, self.bound, [src.len(), 1, 1, 1])?;

        let mut writer = BitWriter::new(dst, ZFP_HEADER_LEN);
        let (chunks16, rem16) = src.as_chunks::<16>();

        for block in chunks16 {
            encode_zfp_block_16_f64(block, self.bound, &mut writer, &mut fwd_lift_4x4)?;
        }

        let (chunks4, tail) = rem16.as_chunks::<4>();

        for block in chunks4 {
            encode_zfp_block_4_f64(block, self.bound, &mut writer)?;
        }

        for &x in tail {
            writer.write_u64(x.to_bits())?;
        }

        writer.finish()
    }

    /// Decompress a 1D `f64` ZFP stream into caller-provided `dst` with zero heap allocations.
    ///
    /// Returns the number of `f64` samples written into `dst[..count]`.
    ///
    /// # Errors
    ///
    /// Returns [`CompressError`] if the stream header is invalid, truncated, corrupt,
    /// wrong precision/dimensionality, or if `dst.len()` is smaller than the stream length.
    pub fn decompress_f64_into(
        src: &[u8],
        dst: &mut [f64],
        _ws: &mut CompressWorkspace,
    ) -> Result<usize, CompressError> {
        Self::decompress_f64_with_lift(src, dst, inv_lift_4x4_i64)
    }

    /// Internal/SIMD-extensible 1D `f64` decompression hook allowing custom `4 × 4` inverse lifting.
    ///
    /// # Errors
    ///
    /// Returns [`CompressError`] on malformed, truncated, or mismatched streams.
    #[doc(hidden)]
    pub fn decompress_f64_with_lift(
        src: &[u8],
        dst: &mut [f64],
        mut inv_lift_4x4: impl FnMut(&mut [i64; 16]),
    ) -> Result<usize, CompressError> {
        let hdr = read_zfp_header(src)?;

        if hdr.dtype != DTYPE_F64 || hdr.ndims != 1 {
            return Err(CompressError::InvalidHeader);
        }

        let n = hdr.dims[0];

        if dst.len() < n {
            return Err(CompressError::OutputBufferTooSmall {
                required: n,
                available: dst.len(),
            });
        }

        let mut reader = BitReader::new(src, ZFP_HEADER_LEN);
        let (chunks16, rem16) = dst[..n].as_chunks_mut::<16>();

        for block in chunks16 {
            decode_zfp_block_16_f64(hdr.bound, &mut reader, block, &mut inv_lift_4x4)?;
        }

        let (chunks4, tail) = rem16.as_chunks_mut::<4>();

        for block in chunks4 {
            decode_zfp_block_4_f64(hdr.bound, &mut reader, block)?;
        }

        for slot in tail {
            *slot = f64::from_bits(reader.read_u64()?);
        }

        Ok(n)
    }

    /// Compress a 1D `f32` slice into caller-provided `dst` with zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`CompressError::OutputBufferTooSmall`] or [`CompressError::InvalidDimensions`].
    pub fn compress_f32_into(
        &self,
        src: &[f32],
        dst: &mut [u8],
        _ws: &mut CompressWorkspace,
    ) -> Result<usize, CompressError> {
        self.compress_f32_with_lift(src, dst, fwd_lift_4x4_i32)
    }

    /// Internal/SIMD-extensible 1D `f32` compression hook.
    ///
    /// # Errors
    ///
    /// Returns [`CompressError::OutputBufferTooSmall`] or [`CompressError::InvalidDimensions`].
    #[doc(hidden)]
    pub fn compress_f32_with_lift(
        &self,
        src: &[f32],
        dst: &mut [u8],
        mut fwd_lift_4x4: impl FnMut(&mut [i32; 16]),
    ) -> Result<usize, CompressError> {
        write_zfp_header(dst, DTYPE_F32, 1, self.bound, [src.len(), 1, 1, 1])?;

        let mut writer = BitWriter::new(dst, ZFP_HEADER_LEN);
        let (chunks16, rem16) = src.as_chunks::<16>();

        for block in chunks16 {
            encode_zfp_block_16_f32(block, self.bound, &mut writer, &mut fwd_lift_4x4)?;
        }

        let (chunks4, tail) = rem16.as_chunks::<4>();

        for block in chunks4 {
            encode_zfp_block_4_f32(block, self.bound, &mut writer)?;
        }

        for &x in tail {
            writer.write_u32(x.to_bits())?;
        }

        writer.finish()
    }

    /// Decompress a 1D `f32` ZFP stream into caller-provided `dst` with zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`CompressError`] on malformed, truncated, or mismatched streams.
    pub fn decompress_f32_into(
        src: &[u8],
        dst: &mut [f32],
        _ws: &mut CompressWorkspace,
    ) -> Result<usize, CompressError> {
        Self::decompress_f32_with_lift(src, dst, inv_lift_4x4_i32)
    }

    /// Internal/SIMD-extensible 1D `f32` decompression hook.
    ///
    /// # Errors
    ///
    /// Returns [`CompressError`] on malformed, truncated, or mismatched streams.
    #[doc(hidden)]
    pub fn decompress_f32_with_lift(
        src: &[u8],
        dst: &mut [f32],
        mut inv_lift_4x4: impl FnMut(&mut [i32; 16]),
    ) -> Result<usize, CompressError> {
        let hdr = read_zfp_header(src)?;

        if hdr.dtype != DTYPE_F32 || hdr.ndims != 1 {
            return Err(CompressError::InvalidHeader);
        }

        let n = hdr.dims[0];

        if dst.len() < n {
            return Err(CompressError::OutputBufferTooSmall {
                required: n,
                available: dst.len(),
            });
        }

        let mut reader = BitReader::new(src, ZFP_HEADER_LEN);
        let (chunks16, rem16) = dst[..n].as_chunks_mut::<16>();

        for block in chunks16 {
            decode_zfp_block_16_f32(hdr.bound, &mut reader, block, &mut inv_lift_4x4)?;
        }

        let (chunks4, tail) = rem16.as_chunks_mut::<4>();

        for block in chunks4 {
            decode_zfp_block_4_f32(hdr.bound, &mut reader, block)?;
        }

        for slot in tail {
            *slot = f32::from_bits(reader.read_u32()?);
        }

        Ok(n)
    }

    /// Compress a row-major 2D `nx × ny` (`nx` rows, `ny` columns) `f64` field into `dst`
    /// using separable `4 × 4` blocks with zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`CompressError`] if `src.len() != nx * ny` or `dst` is too small.
    pub fn compress_2d_f64_into(
        &self,
        src: &[f64],
        nx: usize,
        ny: usize,
        dst: &mut [u8],
        _ws: &mut CompressWorkspace,
    ) -> Result<usize, CompressError> {
        self.compress_2d_f64_with_lift(src, nx, ny, dst, fwd_lift_4x4_i64)
    }

    /// Internal/SIMD-extensible 2D `f64` compression hook.
    ///
    /// # Errors
    ///
    /// Returns [`CompressError`] on dimension or buffer errors.
    #[doc(hidden)]
    pub fn compress_2d_f64_with_lift(
        &self,
        src: &[f64],
        nx: usize,
        ny: usize,
        dst: &mut [u8],
        mut fwd_lift_4x4: impl FnMut(&mut [i64; 16]),
    ) -> Result<usize, CompressError> {
        let expected = nx.checked_mul(ny).ok_or(CompressError::InvalidDimensions)?;

        if src.len() != expected {
            return Err(CompressError::InvalidDimensions);
        }

        write_zfp_header(dst, DTYPE_F64, 2, self.bound, [nx, ny, 1, 1])?;

        let mut writer = BitWriter::new(dst, ZFP_HEADER_LEN);
        let mut tile = [0.0_f64; 16];

        for bx in (0..nx).step_by(4) {
            let rx = (nx - bx).min(4);

            for by in (0..ny).step_by(4) {
                let ry = (ny - by).min(4);

                for r in 0..4 {
                    let sr = bx + r.min(rx - 1);
                    let row_off = sr * ny;

                    for c in 0..4 {
                        let sc = by + c.min(ry - 1);
                        tile[r * 4 + c] = src[row_off + sc];
                    }
                }

                encode_zfp_block_16_f64(&tile, self.bound, &mut writer, &mut fwd_lift_4x4)?;
            }
        }

        writer.finish()
    }

    /// Decompress a 2D `f64` ZFP stream into row-major `dst`, returning `(nx, ny)`.
    ///
    /// # Errors
    ///
    /// Returns [`CompressError`] on malformed streams or insufficient output capacity.
    pub fn decompress_2d_f64_into(
        src: &[u8],
        dst: &mut [f64],
        _ws: &mut CompressWorkspace,
    ) -> Result<(usize, usize), CompressError> {
        Self::decompress_2d_f64_with_lift(src, dst, inv_lift_4x4_i64)
    }

    /// Internal/SIMD-extensible 2D `f64` decompression hook.
    ///
    /// # Errors
    ///
    /// Returns [`CompressError`] on malformed streams or insufficient output capacity.
    #[doc(hidden)]
    pub fn decompress_2d_f64_with_lift(
        src: &[u8],
        dst: &mut [f64],
        mut inv_lift_4x4: impl FnMut(&mut [i64; 16]),
    ) -> Result<(usize, usize), CompressError> {
        let hdr = read_zfp_header(src)?;

        if hdr.dtype != DTYPE_F64 || hdr.ndims != 2 {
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

        let mut reader = BitReader::new(src, ZFP_HEADER_LEN);
        let mut tile = [0.0_f64; 16];

        for bx in (0..nx).step_by(4) {
            let rx = (nx - bx).min(4);

            for by in (0..ny).step_by(4) {
                let ry = (ny - by).min(4);

                decode_zfp_block_16_f64(hdr.bound, &mut reader, &mut tile, &mut inv_lift_4x4)?;

                for r in 0..rx {
                    let row_off = (bx + r) * ny + by;
                    dst[row_off..row_off + ry].copy_from_slice(&tile[r * 4..r * 4 + ry]);
                }
            }
        }

        Ok((nx, ny))
    }

    /// Compress a row-major 2D `nx × ny` `f32` field into `dst` with zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`CompressError`] on dimension or buffer errors.
    pub fn compress_2d_f32_into(
        &self,
        src: &[f32],
        nx: usize,
        ny: usize,
        dst: &mut [u8],
        _ws: &mut CompressWorkspace,
    ) -> Result<usize, CompressError> {
        self.compress_2d_f32_with_lift(src, nx, ny, dst, fwd_lift_4x4_i32)
    }

    /// Internal/SIMD-extensible 2D `f32` compression hook.
    ///
    /// # Errors
    ///
    /// Returns [`CompressError`] on dimension or buffer errors.
    #[doc(hidden)]
    pub fn compress_2d_f32_with_lift(
        &self,
        src: &[f32],
        nx: usize,
        ny: usize,
        dst: &mut [u8],
        mut fwd_lift_4x4: impl FnMut(&mut [i32; 16]),
    ) -> Result<usize, CompressError> {
        let expected = nx.checked_mul(ny).ok_or(CompressError::InvalidDimensions)?;

        if src.len() != expected {
            return Err(CompressError::InvalidDimensions);
        }

        write_zfp_header(dst, DTYPE_F32, 2, self.bound, [nx, ny, 1, 1])?;

        let mut writer = BitWriter::new(dst, ZFP_HEADER_LEN);
        let mut tile = [0.0_f32; 16];

        for bx in (0..nx).step_by(4) {
            let rx = (nx - bx).min(4);

            for by in (0..ny).step_by(4) {
                let ry = (ny - by).min(4);

                for r in 0..4 {
                    let sr = bx + r.min(rx - 1);
                    let row_off = sr * ny;

                    for c in 0..4 {
                        let sc = by + c.min(ry - 1);
                        tile[r * 4 + c] = src[row_off + sc];
                    }
                }

                encode_zfp_block_16_f32(&tile, self.bound, &mut writer, &mut fwd_lift_4x4)?;
            }
        }

        writer.finish()
    }

    /// Decompress a 2D `f32` ZFP stream into row-major `dst`, returning `(nx, ny)`.
    ///
    /// # Errors
    ///
    /// Returns [`CompressError`] on malformed streams or insufficient output capacity.
    pub fn decompress_2d_f32_into(
        src: &[u8],
        dst: &mut [f32],
        _ws: &mut CompressWorkspace,
    ) -> Result<(usize, usize), CompressError> {
        Self::decompress_2d_f32_with_lift(src, dst, inv_lift_4x4_i32)
    }

    /// Internal/SIMD-extensible 2D `f32` decompression hook.
    ///
    /// # Errors
    ///
    /// Returns [`CompressError`] on malformed streams or insufficient output capacity.
    #[doc(hidden)]
    pub fn decompress_2d_f32_with_lift(
        src: &[u8],
        dst: &mut [f32],
        mut inv_lift_4x4: impl FnMut(&mut [i32; 16]),
    ) -> Result<(usize, usize), CompressError> {
        let hdr = read_zfp_header(src)?;

        if hdr.dtype != DTYPE_F32 || hdr.ndims != 2 {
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

        let mut reader = BitReader::new(src, ZFP_HEADER_LEN);
        let mut tile = [0.0_f32; 16];

        for bx in (0..nx).step_by(4) {
            let rx = (nx - bx).min(4);

            for by in (0..ny).step_by(4) {
                let ry = (ny - by).min(4);

                decode_zfp_block_16_f32(hdr.bound, &mut reader, &mut tile, &mut inv_lift_4x4)?;

                for r in 0..rx {
                    let row_off = (bx + r) * ny + by;
                    dst[row_off..row_off + ry].copy_from_slice(&tile[r * 4..r * 4 + ry]);
                }
            }
        }

        Ok((nx, ny))
    }

    /// Compress a row-major 3D `nx × ny × nz` `f64` volume into `dst` using separable
    /// `4 × 4 × 4` bricks with zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`CompressError`] on dimension or buffer errors.
    pub fn compress_3d_f64_into(
        &self,
        src: &[f64],
        nx: usize,
        ny: usize,
        nz: usize,
        dst: &mut [u8],
        ws: &mut CompressWorkspace,
    ) -> Result<usize, CompressError> {
        let expected = nx
            .checked_mul(ny)
            .and_then(|v| v.checked_mul(nz))
            .ok_or(CompressError::InvalidDimensions)?;

        if src.len() != expected {
            return Err(CompressError::InvalidDimensions);
        }

        write_zfp_header(dst, DTYPE_F64, 3, self.bound, [nx, ny, nz, 1])?;

        let mut writer = BitWriter::new(dst, ZFP_HEADER_LEN);
        let mut brick = [0.0_f64; 64];

        for bx in (0..nx).step_by(4) {
            let rx = (nx - bx).min(4);

            for by in (0..ny).step_by(4) {
                let ry = (ny - by).min(4);

                for bz in (0..nz).step_by(4) {
                    let rz = (nz - bz).min(4);

                    for i in 0..4 {
                        let sx = bx + i.min(rx - 1);

                        for j in 0..4 {
                            let sy = by + j.min(ry - 1);
                            let base = (sx * ny + sy) * nz;

                            for k in 0..4 {
                                let sz = bz + k.min(rz - 1);
                                brick[i * 16 + j * 4 + k] = src[base + sz];
                            }
                        }
                    }

                    encode_zfp_block_nd_f64(
                        &brick,
                        3,
                        &ORDER_3D,
                        &BANDS_3D,
                        self.bound,
                        &mut ws.i64_64,
                        &mut ws.u64_64,
                        &mut writer,
                        fwd_lift_4x4x4_i64,
                    )?;
                }
            }
        }

        writer.finish()
    }

    /// Decompress a 3D `f64` ZFP stream into `dst`, returning `(nx, ny, nz)`.
    ///
    /// # Errors
    ///
    /// Returns [`CompressError`] on malformed streams or insufficient output capacity.
    pub fn decompress_3d_f64_into(
        src: &[u8],
        dst: &mut [f64],
        ws: &mut CompressWorkspace,
    ) -> Result<(usize, usize, usize), CompressError> {
        let hdr = read_zfp_header(src)?;

        if hdr.dtype != DTYPE_F64 || hdr.ndims != 3 {
            return Err(CompressError::InvalidHeader);
        }

        let (nx, ny, nz) = (hdr.dims[0], hdr.dims[1], hdr.dims[2]);
        let total = nx
            .checked_mul(ny)
            .and_then(|v| v.checked_mul(nz))
            .ok_or(CompressError::InvalidDimensions)?;

        if dst.len() < total {
            return Err(CompressError::OutputBufferTooSmall {
                required: total,
                available: dst.len(),
            });
        }

        let mut reader = BitReader::new(src, ZFP_HEADER_LEN);
        let mut brick = [0.0_f64; 64];

        for bx in (0..nx).step_by(4) {
            let rx = (nx - bx).min(4);

            for by in (0..ny).step_by(4) {
                let ry = (ny - by).min(4);

                for bz in (0..nz).step_by(4) {
                    let rz = (nz - bz).min(4);

                    decode_zfp_block_nd_f64(
                        3,
                        &ORDER_3D,
                        &BANDS_3D,
                        hdr.bound,
                        &mut ws.i64_64,
                        &mut reader,
                        &mut brick,
                        inv_lift_4x4x4_i64,
                    )?;

                    for i in 0..rx {
                        for j in 0..ry {
                            let base = ((bx + i) * ny + (by + j)) * nz + bz;
                            let off = i * 16 + j * 4;
                            dst[base..base + rz].copy_from_slice(&brick[off..off + rz]);
                        }
                    }
                }
            }
        }

        Ok((nx, ny, nz))
    }

    /// Compress a row-major 3D `nx × ny × nz` `f32` volume into `dst` with zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`CompressError`] on dimension or buffer errors.
    pub fn compress_3d_f32_into(
        &self,
        src: &[f32],
        nx: usize,
        ny: usize,
        nz: usize,
        dst: &mut [u8],
        ws: &mut CompressWorkspace,
    ) -> Result<usize, CompressError> {
        let expected = nx
            .checked_mul(ny)
            .and_then(|v| v.checked_mul(nz))
            .ok_or(CompressError::InvalidDimensions)?;

        if src.len() != expected {
            return Err(CompressError::InvalidDimensions);
        }

        write_zfp_header(dst, DTYPE_F32, 3, self.bound, [nx, ny, nz, 1])?;

        let mut writer = BitWriter::new(dst, ZFP_HEADER_LEN);
        let mut brick = [0.0_f32; 64];

        for bx in (0..nx).step_by(4) {
            let rx = (nx - bx).min(4);

            for by in (0..ny).step_by(4) {
                let ry = (ny - by).min(4);

                for bz in (0..nz).step_by(4) {
                    let rz = (nz - bz).min(4);

                    for i in 0..4 {
                        let sx = bx + i.min(rx - 1);

                        for j in 0..4 {
                            let sy = by + j.min(ry - 1);
                            let base = (sx * ny + sy) * nz;

                            for k in 0..4 {
                                let sz = bz + k.min(rz - 1);
                                brick[i * 16 + j * 4 + k] = src[base + sz];
                            }
                        }
                    }

                    encode_zfp_block_nd_f32(
                        &brick,
                        3,
                        &ORDER_3D,
                        &BANDS_3D,
                        self.bound,
                        &mut ws.i32_64,
                        &mut ws.u32_64,
                        &mut writer,
                        fwd_lift_4x4x4_i32,
                    )?;
                }
            }
        }

        writer.finish()
    }

    /// Decompress a 3D `f32` ZFP stream into `dst`, returning `(nx, ny, nz)`.
    ///
    /// # Errors
    ///
    /// Returns [`CompressError`] on malformed streams or insufficient output capacity.
    pub fn decompress_3d_f32_into(
        src: &[u8],
        dst: &mut [f32],
        ws: &mut CompressWorkspace,
    ) -> Result<(usize, usize, usize), CompressError> {
        let hdr = read_zfp_header(src)?;

        if hdr.dtype != DTYPE_F32 || hdr.ndims != 3 {
            return Err(CompressError::InvalidHeader);
        }

        let (nx, ny, nz) = (hdr.dims[0], hdr.dims[1], hdr.dims[2]);
        let total = nx
            .checked_mul(ny)
            .and_then(|v| v.checked_mul(nz))
            .ok_or(CompressError::InvalidDimensions)?;

        if dst.len() < total {
            return Err(CompressError::OutputBufferTooSmall {
                required: total,
                available: dst.len(),
            });
        }

        let mut reader = BitReader::new(src, ZFP_HEADER_LEN);
        let mut brick = [0.0_f32; 64];

        for bx in (0..nx).step_by(4) {
            let rx = (nx - bx).min(4);

            for by in (0..ny).step_by(4) {
                let ry = (ny - by).min(4);

                for bz in (0..nz).step_by(4) {
                    let rz = (nz - bz).min(4);

                    decode_zfp_block_nd_f32(
                        3,
                        &ORDER_3D,
                        &BANDS_3D,
                        hdr.bound,
                        &mut ws.i32_64,
                        &mut reader,
                        &mut brick,
                        inv_lift_4x4x4_i32,
                    )?;

                    for i in 0..rx {
                        for j in 0..ry {
                            let base = ((bx + i) * ny + (by + j)) * nz + bz;
                            let off = i * 16 + j * 4;
                            dst[base..base + rz].copy_from_slice(&brick[off..off + rz]);
                        }
                    }
                }
            }
        }

        Ok((nx, ny, nz))
    }

    /// Compress a row-major 4D `nx × ny × nz × nw` `f64` tensor into `dst` using separable
    /// `4 × 4 × 4 × 4` hyperbricks with zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`CompressError`] on dimension or buffer errors.
    #[allow(clippy::too_many_arguments)]
    pub fn compress_4d_f64_into(
        &self,
        src: &[f64],
        nx: usize,
        ny: usize,
        nz: usize,
        nw: usize,
        dst: &mut [u8],
        ws: &mut CompressWorkspace,
    ) -> Result<usize, CompressError> {
        let expected = nx
            .checked_mul(ny)
            .and_then(|v| v.checked_mul(nz))
            .and_then(|v| v.checked_mul(nw))
            .ok_or(CompressError::InvalidDimensions)?;

        if src.len() != expected {
            return Err(CompressError::InvalidDimensions);
        }

        write_zfp_header(dst, DTYPE_F64, 4, self.bound, [nx, ny, nz, nw])?;

        let mut writer = BitWriter::new(dst, ZFP_HEADER_LEN);
        let mut hbrick = [0.0_f64; 256];

        for bx in (0..nx).step_by(4) {
            let rx = (nx - bx).min(4);

            for by in (0..ny).step_by(4) {
                let ry = (ny - by).min(4);

                for bz in (0..nz).step_by(4) {
                    let rz = (nz - bz).min(4);

                    for bw in (0..nw).step_by(4) {
                        let rw = (nw - bw).min(4);

                        for i in 0..4 {
                            let sx = bx + i.min(rx - 1);

                            for j in 0..4 {
                                let sy = by + j.min(ry - 1);

                                for k in 0..4 {
                                    let sz = bz + k.min(rz - 1);
                                    let base = ((sx * ny + sy) * nz + sz) * nw;

                                    for l in 0..4 {
                                        let sw = bw + l.min(rw - 1);
                                        hbrick[((i * 4 + j) * 4 + k) * 4 + l] = src[base + sw];
                                    }
                                }
                            }
                        }

                        encode_zfp_block_nd_f64(
                            &hbrick,
                            4,
                            &ORDER_4D,
                            &BANDS_4D,
                            self.bound,
                            &mut ws.i64_256,
                            &mut ws.u64_256,
                            &mut writer,
                            fwd_lift_4x4x4x4_i64,
                        )?;
                    }
                }
            }
        }

        writer.finish()
    }

    /// Decompress a 4D `f64` ZFP stream into `dst`, returning `(nx, ny, nz, nw)`.
    ///
    /// # Errors
    ///
    /// Returns [`CompressError`] on malformed streams or insufficient output capacity.
    pub fn decompress_4d_f64_into(
        src: &[u8],
        dst: &mut [f64],
        ws: &mut CompressWorkspace,
    ) -> Result<(usize, usize, usize, usize), CompressError> {
        let hdr = read_zfp_header(src)?;

        if hdr.dtype != DTYPE_F64 || hdr.ndims != 4 {
            return Err(CompressError::InvalidHeader);
        }

        let (nx, ny, nz, nw) = (hdr.dims[0], hdr.dims[1], hdr.dims[2], hdr.dims[3]);
        let total = nx
            .checked_mul(ny)
            .and_then(|v| v.checked_mul(nz))
            .and_then(|v| v.checked_mul(nw))
            .ok_or(CompressError::InvalidDimensions)?;

        if dst.len() < total {
            return Err(CompressError::OutputBufferTooSmall {
                required: total,
                available: dst.len(),
            });
        }

        let mut reader = BitReader::new(src, ZFP_HEADER_LEN);
        let mut hbrick = [0.0_f64; 256];

        for bx in (0..nx).step_by(4) {
            let rx = (nx - bx).min(4);

            for by in (0..ny).step_by(4) {
                let ry = (ny - by).min(4);

                for bz in (0..nz).step_by(4) {
                    let rz = (nz - bz).min(4);

                    for bw in (0..nw).step_by(4) {
                        let rw = (nw - bw).min(4);

                        decode_zfp_block_nd_f64(
                            4,
                            &ORDER_4D,
                            &BANDS_4D,
                            hdr.bound,
                            &mut ws.i64_256,
                            &mut reader,
                            &mut hbrick,
                            inv_lift_4x4x4x4_i64,
                        )?;

                        for i in 0..rx {
                            for j in 0..ry {
                                for k in 0..rz {
                                    let base =
                                        (((bx + i) * ny + (by + j)) * nz + (bz + k)) * nw + bw;
                                    let off = ((i * 4 + j) * 4 + k) * 4;
                                    dst[base..base + rw].copy_from_slice(&hbrick[off..off + rw]);
                                }
                            }
                        }
                    }
                }
            }
        }

        Ok((nx, ny, nz, nw))
    }

    /// Compress a row-major 4D `nx × ny × nz × nw` `f32` tensor into `dst` with zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`CompressError`] on dimension or buffer errors.
    #[allow(clippy::too_many_arguments)]
    pub fn compress_4d_f32_into(
        &self,
        src: &[f32],
        nx: usize,
        ny: usize,
        nz: usize,
        nw: usize,
        dst: &mut [u8],
        ws: &mut CompressWorkspace,
    ) -> Result<usize, CompressError> {
        let expected = nx
            .checked_mul(ny)
            .and_then(|v| v.checked_mul(nz))
            .and_then(|v| v.checked_mul(nw))
            .ok_or(CompressError::InvalidDimensions)?;

        if src.len() != expected {
            return Err(CompressError::InvalidDimensions);
        }

        write_zfp_header(dst, DTYPE_F32, 4, self.bound, [nx, ny, nz, nw])?;

        let mut writer = BitWriter::new(dst, ZFP_HEADER_LEN);
        let mut hbrick = [0.0_f32; 256];

        for bx in (0..nx).step_by(4) {
            let rx = (nx - bx).min(4);

            for by in (0..ny).step_by(4) {
                let ry = (ny - by).min(4);

                for bz in (0..nz).step_by(4) {
                    let rz = (nz - bz).min(4);

                    for bw in (0..nw).step_by(4) {
                        let rw = (nw - bw).min(4);

                        for i in 0..4 {
                            let sx = bx + i.min(rx - 1);

                            for j in 0..4 {
                                let sy = by + j.min(ry - 1);

                                for k in 0..4 {
                                    let sz = bz + k.min(rz - 1);
                                    let base = ((sx * ny + sy) * nz + sz) * nw;

                                    for l in 0..4 {
                                        let sw = bw + l.min(rw - 1);
                                        hbrick[((i * 4 + j) * 4 + k) * 4 + l] = src[base + sw];
                                    }
                                }
                            }
                        }

                        encode_zfp_block_nd_f32(
                            &hbrick,
                            4,
                            &ORDER_4D,
                            &BANDS_4D,
                            self.bound,
                            &mut ws.i32_256,
                            &mut ws.u32_256,
                            &mut writer,
                            fwd_lift_4x4x4x4_i32,
                        )?;
                    }
                }
            }
        }

        writer.finish()
    }

    /// Decompress a 4D `f32` ZFP stream into `dst`, returning `(nx, ny, nz, nw)`.
    ///
    /// # Errors
    ///
    /// Returns [`CompressError`] on malformed streams or insufficient output capacity.
    pub fn decompress_4d_f32_into(
        src: &[u8],
        dst: &mut [f32],
        ws: &mut CompressWorkspace,
    ) -> Result<(usize, usize, usize, usize), CompressError> {
        let hdr = read_zfp_header(src)?;

        if hdr.dtype != DTYPE_F32 || hdr.ndims != 4 {
            return Err(CompressError::InvalidHeader);
        }

        let (nx, ny, nz, nw) = (hdr.dims[0], hdr.dims[1], hdr.dims[2], hdr.dims[3]);
        let total = nx
            .checked_mul(ny)
            .and_then(|v| v.checked_mul(nz))
            .and_then(|v| v.checked_mul(nw))
            .ok_or(CompressError::InvalidDimensions)?;

        if dst.len() < total {
            return Err(CompressError::OutputBufferTooSmall {
                required: total,
                available: dst.len(),
            });
        }

        let mut reader = BitReader::new(src, ZFP_HEADER_LEN);
        let mut hbrick = [0.0_f32; 256];

        for bx in (0..nx).step_by(4) {
            let rx = (nx - bx).min(4);

            for by in (0..ny).step_by(4) {
                let ry = (ny - by).min(4);

                for bz in (0..nz).step_by(4) {
                    let rz = (nz - bz).min(4);

                    for bw in (0..nw).step_by(4) {
                        let rw = (nw - bw).min(4);

                        decode_zfp_block_nd_f32(
                            4,
                            &ORDER_4D,
                            &BANDS_4D,
                            hdr.bound,
                            &mut ws.i32_256,
                            &mut reader,
                            &mut hbrick,
                            inv_lift_4x4x4x4_i32,
                        )?;

                        for i in 0..rx {
                            for j in 0..ry {
                                for k in 0..rz {
                                    let base =
                                        (((bx + i) * ny + (by + j)) * nz + (bz + k)) * nw + bw;
                                    let off = ((i * 4 + j) * 4 + k) * 4;
                                    dst[base..base + rw].copy_from_slice(&hbrick[off..off + rw]);
                                }
                            }
                        }
                    }
                }
            }
        }

        Ok((nx, ny, nz, nw))
    }

    /// Compress a 1D `f64` slice into a newly allocated `Vec<u8>`.
    ///
    /// # Errors
    ///
    /// Returns [`CompressError`] if `src.len() > u32::MAX`.
    #[cfg(feature = "alloc")]
    pub fn compress_f64(&self, src: &[f64]) -> Result<alloc::vec::Vec<u8>, CompressError> {
        let mut out = alloc::vec![0_u8; Self::max_compressed_len_f64(src.len())];
        let mut ws = CompressWorkspace::new();
        let written = self.compress_f64_into(src, &mut out, &mut ws)?;
        out.truncate(written);
        Ok(out)
    }

    /// Decompress a 1D `f64` ZFP stream into a newly allocated `Vec<f64>`.
    ///
    /// # Errors
    ///
    /// Returns [`CompressError`] on malformed or truncated streams.
    #[cfg(feature = "alloc")]
    pub fn decompress_f64(src: &[u8]) -> Result<alloc::vec::Vec<f64>, CompressError> {
        let hdr = read_zfp_header(src)?;

        if hdr.dtype != DTYPE_F64 || hdr.ndims != 1 {
            return Err(CompressError::InvalidHeader);
        }

        let mut out = alloc::vec![0.0_f64; hdr.dims[0]];
        let mut ws = CompressWorkspace::new();
        let _ = Self::decompress_f64_into(src, &mut out, &mut ws)?;
        Ok(out)
    }

    /// Compress a 1D `f32` slice into a newly allocated `Vec<u8>`.
    ///
    /// # Errors
    ///
    /// Returns [`CompressError`] if `src.len() > u32::MAX`.
    #[cfg(feature = "alloc")]
    pub fn compress_f32(&self, src: &[f32]) -> Result<alloc::vec::Vec<u8>, CompressError> {
        let mut out = alloc::vec![0_u8; Self::max_compressed_len_f32(src.len())];
        let mut ws = CompressWorkspace::new();
        let written = self.compress_f32_into(src, &mut out, &mut ws)?;
        out.truncate(written);
        Ok(out)
    }

    /// Decompress a 1D `f32` ZFP stream into a newly allocated `Vec<f32>`.
    ///
    /// # Errors
    ///
    /// Returns [`CompressError`] on malformed or truncated streams.
    #[cfg(feature = "alloc")]
    pub fn decompress_f32(src: &[u8]) -> Result<alloc::vec::Vec<f32>, CompressError> {
        let hdr = read_zfp_header(src)?;

        if hdr.dtype != DTYPE_F32 || hdr.ndims != 1 {
            return Err(CompressError::InvalidHeader);
        }

        let mut out = alloc::vec![0.0_f32; hdr.dims[0]];
        let mut ws = CompressWorkspace::new();
        let _ = Self::decompress_f32_into(src, &mut out, &mut ws)?;
        Ok(out)
    }
}

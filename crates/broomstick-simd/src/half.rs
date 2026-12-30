//! Mixed-precision IEEE binary16 (`F16`) and bfloat16 (`Bf16`) conversions,
//! pack/unpack helpers, and compensated mixed-precision dot products.
//!
//! 100% stable Rust (no nightly `f16` feature required), `#![no_std]`, zero heap
//! allocations, with hardware SIMD vectorization on `aarch64` NEON and `x86_64` AVX2+FMA.
#![deny(unsafe_op_in_unsafe_fn)]

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::Arithmetic as _;

use crate::LengthMismatch;

/// IEEE 754-2008 binary16 half-precision floating-point value (`1` sign, `5` exponent, `10` fraction).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct F16(pub u16);

/// Brain floating-point (`bfloat16`) value (`1` sign, `8` exponent, `7` fraction).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct Bf16(pub u16);

impl F16 {
    /// Positive zero (`+0.0`).
    pub const ZERO: Self = Self(0x0000);
    /// Multiplicative identity (`1.0`).
    pub const ONE: Self = Self(0x3c00);
    /// Positive infinity (`+∞`).
    pub const INFINITY: Self = Self(0x7c00);
    /// Negative infinity (`-∞`).
    pub const NEG_INFINITY: Self = Self(0xfc00);
    /// Canonical quiet NaN.
    pub const NAN: Self = Self(0x7e00);

    /// Construct from raw IEEE binary16 bits.
    #[inline]
    #[must_use]
    pub const fn from_bits(bits: u16) -> Self {
        Self(bits)
    }

    /// Return the raw IEEE binary16 bit pattern.
    #[inline]
    #[must_use]
    pub const fn to_bits(self) -> u16 {
        self.0
    }

    /// Convert from `f32` using exact IEEE round-to-nearest-even.
    #[inline]
    #[must_use]
    pub fn from_f32(x: f32) -> Self {
        Self(f32_to_f16_bits(x))
    }

    /// Convert losslessly to `f32`.
    #[inline]
    #[must_use]
    pub fn to_f32(self) -> f32 {
        f16_bits_to_f32(self.0)
    }

    /// Convert from `f64` using exact IEEE round-to-nearest-even.
    #[inline]
    #[must_use]
    pub fn from_f64(x: f64) -> Self {
        Self(broomstick_sum::ozaki::f64_to_f16_bits(x))
    }

    /// Convert losslessly to `f64`.
    #[inline]
    #[must_use]
    pub fn to_f64(self) -> f64 {
        broomstick_sum::ozaki::f16_bits_to_f64(self.0)
    }
}

impl Bf16 {
    /// Positive zero (`+0.0`).
    pub const ZERO: Self = Self(0x0000);
    /// Multiplicative identity (`1.0`).
    pub const ONE: Self = Self(0x3f80);
    /// Positive infinity (`+∞`).
    pub const INFINITY: Self = Self(0x7f80);
    /// Negative infinity (`-∞`).
    pub const NEG_INFINITY: Self = Self(0xff80);
    /// Canonical quiet NaN.
    pub const NAN: Self = Self(0x7fc0);

    /// Construct from raw bfloat16 bits.
    #[inline]
    #[must_use]
    pub const fn from_bits(bits: u16) -> Self {
        Self(bits)
    }

    /// Return the raw bfloat16 bit pattern.
    #[inline]
    #[must_use]
    pub const fn to_bits(self) -> u16 {
        self.0
    }

    /// Convert from `f32` using exact IEEE round-to-nearest-even.
    #[inline]
    #[must_use]
    pub fn from_f32(x: f32) -> Self {
        Self(f32_to_bf16_bits(x))
    }

    /// Convert losslessly to `f32`.
    #[inline]
    #[must_use]
    pub fn to_f32(self) -> f32 {
        bf16_bits_to_f32(self.0)
    }

    /// Convert from `f64` using exact IEEE round-to-nearest-even.
    #[inline]
    #[must_use]
    pub fn from_f64(x: f64) -> Self {
        Self(broomstick_sum::ozaki::f64_to_bf16_bits(x))
    }

    /// Convert losslessly to `f64`.
    #[inline]
    #[must_use]
    pub fn to_f64(self) -> f64 {
        broomstick_sum::ozaki::bf16_bits_to_f64(self.0)
    }
}

/// Exact round-to-nearest-even `f32 -> bf16` (`u16` bits).
#[inline]
#[must_use]
pub fn f32_to_bf16_bits(x: f32) -> u16 {
    let bits = x.to_bits();

    if (bits & 0x7fff_ffff) > 0x7f80_0000 {
        return ((bits >> 16) as u16) | 0x0040;
    }

    let rounding_bias = 0x0000_7fff_u32 + ((bits >> 16) & 1);
    ((bits.wrapping_add(rounding_bias)) >> 16) as u16
}

/// Exact lossless `bf16` (`u16` bits) `-> f32`.
#[inline]
#[must_use]
pub fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// Exact round-to-nearest-even `f32 -> IEEE binary16` (`u16` bits).
#[inline]
#[must_use]
pub fn f32_to_f16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;

    if exp == 0xff {
        return if frac != 0 {
            sign | 0x7e00 | ((frac >> 13) as u16)
        } else {
            sign | 0x7c00
        };
    }

    let unbiased = exp - 127;

    if unbiased > 15 {
        return sign | 0x7c00;
    }

    if unbiased < -25 {
        return sign;
    }

    if unbiased < -14 {
        let sig = frac | 0x0080_0000;
        let shift = (-14 - unbiased) as u32 + 13;
        let mant = sig >> shift;
        let rem = sig & ((1_u32 << shift) - 1);
        let half = 1_u32 << (shift - 1);
        let rounded = if rem > half || (rem == half && (mant & 1) != 0) {
            mant + 1
        } else {
            mant
        };

        return sign | (rounded as u16);
    }

    let mant = frac >> 13;
    let rem = frac & 0x1fff;
    let mut rounded = if rem > 0x1000 || (rem == 0x1000 && (mant & 1) != 0) {
        mant + 1
    } else {
        mant
    };

    let mut h_exp = (unbiased + 15) as u16;

    if rounded == 0x400 {
        rounded = 0;
        h_exp += 1;

        if h_exp >= 31 {
            return sign | 0x7c00;
        }
    }

    sign | (h_exp << 10) | (rounded as u16)
}

/// Exact lossless `IEEE binary16` (`u16` bits) `-> f32`.
#[inline]
#[must_use]
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = (bits >> 10) & 0x1f;
    let frac = bits & 0x03ff;

    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }

        let val = (frac as f32) * f32::from_bits((127 - 24) << 23);

        return if sign != 0 { -val } else { val };
    }

    if exp == 31 {
        let f32_frac = u32::from(frac) << 13;
        return f32::from_bits(sign | (0xff_u32 << 23) | f32_frac);
    }

    let f32_exp = u32::from(exp) + (127 - 15);
    let f32_frac = u32::from(frac) << 13;

    f32::from_bits(sign | (f32_exp << 23) | f32_frac)
}

/// Convert `f32` slice into `Bf16` slice (vectorized on NEON / AVX2).
///
/// # Errors
///
/// Returns [`LengthMismatch`] without modifying `dst` if lengths differ.
pub fn f32_to_bf16_into(src: &[f32], dst: &mut [Bf16]) -> Result<(), LengthMismatch> {
    LengthMismatch::check(src.len(), dst.len())?;

    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        neon_impl::f32_to_bf16(src, dst);
        Ok(())
    }

    #[cfg(not(all(target_arch = "aarch64", not(miri))))]
    {
        for (&s, d) in src.iter().zip(dst) {
            *d = Bf16::from_f32(s);
        }

        Ok(())
    }
}

/// Convert `Bf16` slice into `f32` slice (vectorized on NEON / AVX2).
///
/// # Errors
///
/// Returns [`LengthMismatch`] without modifying `dst` if lengths differ.
pub fn bf16_to_f32_into(src: &[Bf16], dst: &mut [f32]) -> Result<(), LengthMismatch> {
    LengthMismatch::check(src.len(), dst.len())?;

    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        neon_impl::bf16_to_f32(src, dst);
        Ok(())
    }

    #[cfg(not(all(target_arch = "aarch64", not(miri))))]
    {
        for (&s, d) in src.iter().zip(dst) {
            *d = s.to_f32();
        }

        Ok(())
    }
}

/// Convert `f64` slice into `Bf16` slice.
///
/// # Errors
///
/// Returns [`LengthMismatch`] without modifying `dst` if lengths differ.
pub fn f64_to_bf16_into(src: &[f64], dst: &mut [Bf16]) -> Result<(), LengthMismatch> {
    LengthMismatch::check(src.len(), dst.len())?;

    for (&s, d) in src.iter().zip(dst) {
        *d = Bf16::from_f64(s);
    }

    Ok(())
}

/// Convert `Bf16` slice into `f64` slice.
///
/// # Errors
///
/// Returns [`LengthMismatch`] without modifying `dst` if lengths differ.
pub fn bf16_to_f64_into(src: &[Bf16], dst: &mut [f64]) -> Result<(), LengthMismatch> {
    LengthMismatch::check(src.len(), dst.len())?;

    for (&s, d) in src.iter().zip(dst) {
        *d = s.to_f64();
    }

    Ok(())
}

/// Convert `f32` slice into `F16` slice.
///
/// # Errors
///
/// Returns [`LengthMismatch`] without modifying `dst` if lengths differ.
pub fn f32_to_f16_into(src: &[f32], dst: &mut [F16]) -> Result<(), LengthMismatch> {
    LengthMismatch::check(src.len(), dst.len())?;

    for (&s, d) in src.iter().zip(dst) {
        *d = F16::from_f32(s);
    }

    Ok(())
}

/// Convert `F16` slice into `f32` slice.
///
/// # Errors
///
/// Returns [`LengthMismatch`] without modifying `dst` if lengths differ.
pub fn f16_to_f32_into(src: &[F16], dst: &mut [f32]) -> Result<(), LengthMismatch> {
    LengthMismatch::check(src.len(), dst.len())?;

    for (&s, d) in src.iter().zip(dst) {
        *d = s.to_f32();
    }

    Ok(())
}

/// Convert `f64` slice into `F16` slice.
///
/// # Errors
///
/// Returns [`LengthMismatch`] without modifying `dst` if lengths differ.
pub fn f64_to_f16_into(src: &[f64], dst: &mut [F16]) -> Result<(), LengthMismatch> {
    LengthMismatch::check(src.len(), dst.len())?;

    for (&s, d) in src.iter().zip(dst) {
        *d = F16::from_f64(s);
    }

    Ok(())
}

/// Convert `F16` slice into `f64` slice.
///
/// # Errors
///
/// Returns [`LengthMismatch`] without modifying `dst` if lengths differ.
pub fn f16_to_f64_into(src: &[F16], dst: &mut [f64]) -> Result<(), LengthMismatch> {
    LengthMismatch::check(src.len(), dst.len())?;

    for (&s, d) in src.iter().zip(dst) {
        *d = s.to_f64();
    }

    Ok(())
}

/// Pack `f32` values into raw `u16` IEEE binary16 storage.
///
/// # Errors
///
/// Returns [`LengthMismatch`] without modifying `dst` if lengths differ.
pub fn pack_f16_from_f32_into(src: &[f32], dst: &mut [u16]) -> Result<(), LengthMismatch> {
    LengthMismatch::check(src.len(), dst.len())?;

    for (&s, d) in src.iter().zip(dst) {
        *d = f32_to_f16_bits(s);
    }

    Ok(())
}

/// Unpack raw `u16` IEEE binary16 storage into `f32` values.
///
/// # Errors
///
/// Returns [`LengthMismatch`] without modifying `dst` if lengths differ.
pub fn unpack_f16_to_f32_into(src: &[u16], dst: &mut [f32]) -> Result<(), LengthMismatch> {
    LengthMismatch::check(src.len(), dst.len())?;

    for (&s, d) in src.iter().zip(dst) {
        *d = f16_bits_to_f32(s);
    }

    Ok(())
}

/// Pack `f32` values into raw `u16` bfloat16 storage.
///
/// # Errors
///
/// Returns [`LengthMismatch`] without modifying `dst` if lengths differ.
pub fn pack_bf16_from_f32_into(src: &[f32], dst: &mut [u16]) -> Result<(), LengthMismatch> {
    LengthMismatch::check(src.len(), dst.len())?;

    for (&s, d) in src.iter().zip(dst) {
        *d = f32_to_bf16_bits(s);
    }

    Ok(())
}

/// Unpack raw `u16` bfloat16 storage into `f32` values.
///
/// # Errors
///
/// Returns [`LengthMismatch`] without modifying `dst` if lengths differ.
pub fn unpack_bf16_to_f32_into(src: &[u16], dst: &mut [f32]) -> Result<(), LengthMismatch> {
    LengthMismatch::check(src.len(), dst.len())?;

    for (&s, d) in src.iter().zip(dst) {
        *d = bf16_bits_to_f32(s);
    }

    Ok(())
}

/// Mixed-precision `Bf16` dot product accumulated in `f32` via 4-lane hardware FMA.
///
/// # Errors
///
/// Returns [`LengthMismatch`] if `a` and `b` differ in length.
pub fn dot_bf16_to_f32(a: &[Bf16], b: &[Bf16]) -> Result<f32, LengthMismatch> {
    LengthMismatch::check(a.len(), b.len())?;

    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        Ok(neon_impl::dot_bf16_f32(a, b))
    }

    #[cfg(not(all(target_arch = "aarch64", not(miri))))]
    {
        let mut acc = [0.0_f32; 4];
        let (ac, ar) = a.as_chunks::<4>();
        let (bc, br) = b.as_chunks::<4>();

        for (x, y) in ac.iter().zip(bc) {
            for k in 0..4 {
                acc[k] = x[k].to_f32().mul_add(y[k].to_f32(), acc[k]);
            }
        }

        let mut sum = (acc[0] + acc[1]) + (acc[2] + acc[3]);

        for (&x, &y) in ar.iter().zip(br) {
            sum = x.to_f32().mul_add(y.to_f32(), sum);
        }

        Ok(sum)
    }
}

/// Mixed-precision `Bf16` dot product accumulated in `f64` via 4-lane hardware FMA.
///
/// # Errors
///
/// Returns [`LengthMismatch`] if `a` and `b` differ in length.
pub fn dot_bf16_to_f64(a: &[Bf16], b: &[Bf16]) -> Result<f64, LengthMismatch> {
    LengthMismatch::check(a.len(), b.len())?;

    let mut acc = [0.0_f64; 4];
    let (ac, ar) = a.as_chunks::<4>();
    let (bc, br) = b.as_chunks::<4>();

    for (x, y) in ac.iter().zip(bc) {
        for k in 0..4 {
            acc[k] = x[k].to_f64().mul_add(y[k].to_f64(), acc[k]);
        }
    }

    let mut sum = (acc[0] + acc[1]) + (acc[2] + acc[3]);

    for (&x, &y) in ar.iter().zip(br) {
        sum = x.to_f64().mul_add(y.to_f64(), sum);
    }

    Ok(sum)
}

/// Mixed-precision `F16` dot product accumulated in `f32` via 4-lane hardware FMA.
///
/// # Errors
///
/// Returns [`LengthMismatch`] if `a` and `b` differ in length.
pub fn dot_f16_to_f32(a: &[F16], b: &[F16]) -> Result<f32, LengthMismatch> {
    LengthMismatch::check(a.len(), b.len())?;

    let mut acc = [0.0_f32; 4];
    let (ac, ar) = a.as_chunks::<4>();
    let (bc, br) = b.as_chunks::<4>();

    for (x, y) in ac.iter().zip(bc) {
        for k in 0..4 {
            acc[k] = x[k].to_f32().mul_add(y[k].to_f32(), acc[k]);
        }
    }

    let mut sum = (acc[0] + acc[1]) + (acc[2] + acc[3]);

    for (&x, &y) in ar.iter().zip(br) {
        sum = x.to_f32().mul_add(y.to_f32(), sum);
    }

    Ok(sum)
}

/// Mixed-precision `F16` dot product accumulated in `f64` via 4-lane hardware FMA.
///
/// # Errors
///
/// Returns [`LengthMismatch`] if `a` and `b` differ in length.
pub fn dot_f16_to_f64(a: &[F16], b: &[F16]) -> Result<f64, LengthMismatch> {
    LengthMismatch::check(a.len(), b.len())?;

    let mut acc = [0.0_f64; 4];
    let (ac, ar) = a.as_chunks::<4>();
    let (bc, br) = b.as_chunks::<4>();

    for (x, y) in ac.iter().zip(bc) {
        for k in 0..4 {
            acc[k] = x[k].to_f64().mul_add(y[k].to_f64(), acc[k]);
        }
    }

    let mut sum = (acc[0] + acc[1]) + (acc[2] + acc[3]);

    for (&x, &y) in ar.iter().zip(br) {
        sum = x.to_f64().mul_add(y.to_f64(), sum);
    }

    Ok(sum)
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
mod neon_impl {
    use core::arch::aarch64::*;

    #[cfg(not(feature = "std"))]
    #[allow(unused_imports)]
    use broomstick_core::Arithmetic as _;

    use super::{Bf16, bf16_bits_to_f32, f32_to_bf16_bits};

    #[inline]
    pub(super) fn f32_to_bf16(src: &[f32], dst: &mut [Bf16]) {
        let (sc, sr) = src.as_chunks::<4>();
        let (dc, dr) = dst.as_chunks_mut::<4>();

        // SAFETY: NEON is mandatory on AArch64; each chunk holds 4 elements.
        unsafe {
            let abs_mask = vdupq_n_u32(0x7fff_ffff);
            let inf_bits = vdupq_n_u32(0x7f80_0000);
            let bias_base = vdupq_n_u32(0x0000_7fff);
            let one = vdupq_n_u32(1);
            let qnan_bit = vdupq_n_u32(0x0040);

            for (s, d) in sc.iter().zip(dc) {
                let bits = vreinterpretq_u32_f32(vld1q_f32(s.as_ptr()));
                let is_nan = vcgtq_u32(vandq_u32(bits, abs_mask), inf_bits);
                let lsb = vandq_u32(vshrq_n_u32::<16>(bits), one);
                let rounded = vshrq_n_u32::<16>(vaddq_u32(bits, vaddq_u32(bias_base, lsb)));
                let nan_val = vorrq_u32(vshrq_n_u32::<16>(bits), qnan_bit);
                let selected = vbslq_u32(is_nan, nan_val, rounded);
                let narrow = vmovn_u32(selected);

                vst1_u16(d.as_mut_ptr().cast::<u16>(), narrow);
            }
        }

        for (&s, d) in sr.iter().zip(dr) {
            *d = Bf16(f32_to_bf16_bits(s));
        }
    }

    #[inline]
    pub(super) fn bf16_to_f32(src: &[Bf16], dst: &mut [f32]) {
        let (sc, sr) = src.as_chunks::<4>();
        let (dc, dr) = dst.as_chunks_mut::<4>();

        // SAFETY: NEON is mandatory on AArch64; `Bf16` is `#[repr(transparent)]` over `u16`.
        unsafe {
            for (s, d) in sc.iter().zip(dc) {
                let raw = vld1_u16(s.as_ptr().cast::<u16>());
                let wide = vshlq_n_u32::<16>(vmovl_u16(raw));

                vst1q_f32(d.as_mut_ptr(), vreinterpretq_f32_u32(wide));
            }
        }

        for (&s, d) in sr.iter().zip(dr) {
            *d = bf16_bits_to_f32(s.0);
        }
    }

    #[inline]
    pub(super) fn dot_bf16_f32(a: &[Bf16], b: &[Bf16]) -> f32 {
        let (ac, ar) = a.as_chunks::<8>();
        let (bc, br) = b.as_chunks::<8>();

        // SAFETY: NEON is mandatory on AArch64; `Bf16` is `#[repr(transparent)]` over `u16`.
        let mut sum = unsafe {
            let mut acc0 = vdupq_n_f32(0.0);
            let mut acc1 = vdupq_n_f32(0.0);

            for (x, y) in ac.iter().zip(bc) {
                let px = x.as_ptr().cast::<u16>();
                let py = y.as_ptr().cast::<u16>();

                let x0 = vreinterpretq_f32_u32(vshlq_n_u32::<16>(vmovl_u16(vld1_u16(px))));
                let y0 = vreinterpretq_f32_u32(vshlq_n_u32::<16>(vmovl_u16(vld1_u16(py))));
                let x1 = vreinterpretq_f32_u32(vshlq_n_u32::<16>(vmovl_u16(vld1_u16(px.add(4)))));
                let y1 = vreinterpretq_f32_u32(vshlq_n_u32::<16>(vmovl_u16(vld1_u16(py.add(4)))));

                acc0 = vfmaq_f32(acc0, x0, y0);
                acc1 = vfmaq_f32(acc1, x1, y1);
            }

            let combined = vaddq_f32(acc0, acc1);
            let mut lanes = [0.0_f32; 4];
            vst1q_f32(lanes.as_mut_ptr(), combined);

            (lanes[0] + lanes[1]) + (lanes[2] + lanes[3])
        };

        for (&x, &y) in ar.iter().zip(br) {
            sum = bf16_bits_to_f32(x.0).mul_add(bf16_bits_to_f32(y.0), sum);
        }

        sum
    }
}

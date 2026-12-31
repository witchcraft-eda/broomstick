//! `aarch64` ARM NEON register-lane vectors (`F64x2/4/8`, `F32x4/8/16`) and masks.
#![deny(unsafe_op_in_unsafe_fn)]

use core::arch::aarch64::*;
use core::fmt;
use core::ops::{Add, BitAnd, BitOr, BitXor, Div, Mul, Neg, Not, Sub};

use broomstick_core::{BranchlessMask, BranchlessReal};

use crate::lanes::{FixedWidthSimd, SimdVector};

/// 2-lane `f64` SIMD mask backed by a NEON `uint64x2_t` register.
#[derive(Clone, Copy)]
pub struct Mask64x2(pub(crate) uint64x2_t);

impl Mask64x2 {
    /// Construct a lane mask from a boolean array.
    #[inline(always)]
    #[must_use]
    pub fn from_array(lanes: [bool; 2]) -> Self {
        let raw = [
            if lanes[0] { u64::MAX } else { 0 },
            if lanes[1] { u64::MAX } else { 0 },
        ];

        // SAFETY: `raw` holds 2 `u64` words; NEON is mandatory on AArch64.
        unsafe { Self(vld1q_u64(raw.as_ptr())) }
    }

    /// Extract lane booleans into a fixed-size array.
    #[inline(always)]
    #[must_use]
    pub fn to_array(self) -> [bool; 2] {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe {
            [
                vgetq_lane_u64::<0>(self.0) != 0,
                vgetq_lane_u64::<1>(self.0) != 0,
            ]
        }
    }
}

impl fmt::Debug for Mask64x2 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Mask64x2").field(&self.to_array()).finish()
    }
}

impl PartialEq for Mask64x2 {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.to_array() == other.to_array()
    }
}

impl Eq for Mask64x2 {}

impl BitAnd for Mask64x2 {
    type Output = Self;

    #[inline(always)]
    fn bitand(self, rhs: Self) -> Self {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { Self(vandq_u64(self.0, rhs.0)) }
    }
}

impl BitOr for Mask64x2 {
    type Output = Self;

    #[inline(always)]
    fn bitor(self, rhs: Self) -> Self {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { Self(vorrq_u64(self.0, rhs.0)) }
    }
}

impl BitXor for Mask64x2 {
    type Output = Self;

    #[inline(always)]
    fn bitxor(self, rhs: Self) -> Self {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { Self(veorq_u64(self.0, rhs.0)) }
    }
}

impl Not for Mask64x2 {
    type Output = Self;

    #[inline(always)]
    fn not(self) -> Self {
        // SAFETY: Bitwise NOT at 32-bit granularity is identical to 64-bit bitwise NOT.
        unsafe {
            Self(vreinterpretq_u64_u32(vmvnq_u32(vreinterpretq_u32_u64(
                self.0,
            ))))
        }
    }
}

impl BranchlessMask for Mask64x2 {
    #[inline(always)]
    fn all(self) -> bool {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { vminvq_u32(vreinterpretq_u32_u64(self.0)) == u32::MAX }
    }

    #[inline(always)]
    fn any(self) -> bool {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { vmaxvq_u32(vreinterpretq_u32_u64(self.0)) != 0 }
    }
}

/// 2-lane `f64` SIMD vector backed by a single ARM NEON `float64x2_t` register.
#[derive(Clone, Copy)]
pub struct F64x2(pub(crate) float64x2_t);

impl F64x2 {
    /// Compile-time lane count (`2`).
    pub const LANES: usize = 2;

    const RAW_LANES: usize = 2;

    /// Broadcast `value` across both lanes.
    #[inline(always)]
    #[must_use]
    pub fn splat(value: f64) -> Self {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { Self(vdupq_n_f64(value)) }
    }

    /// Construct from a 2-element array.
    #[inline(always)]
    #[must_use]
    pub fn from_array(array: [f64; 2]) -> Self {
        // SAFETY: `array` holds 2 contiguous `f64` values.
        unsafe { Self(vld1q_f64(array.as_ptr())) }
    }

    /// Extract both lanes into an array.
    #[inline(always)]
    #[must_use]
    pub fn to_array(self) -> [f64; 2] {
        let mut out = [0.0_f64; 2];

        // SAFETY: `out` holds 2 contiguous `f64` slots.
        unsafe { vst1q_f64(out.as_mut_ptr(), self.0) };

        out
    }

    #[inline(always)]
    fn raw_splat(v: f64) -> Self {
        Self::splat(v)
    }

    #[inline(always)]
    fn raw_from_array(a: [f64; 2]) -> Self {
        Self::from_array(a)
    }

    #[inline(always)]
    fn raw_to_array(self) -> [f64; 2] {
        self.to_array()
    }

    #[inline(always)]
    fn raw_add(self, rhs: Self) -> Self {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { Self(vaddq_f64(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn raw_sub(self, rhs: Self) -> Self {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { Self(vsubq_f64(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn raw_mul(self, rhs: Self) -> Self {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { Self(vmulq_f64(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn raw_div(self, rhs: Self) -> Self {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { Self(vdivq_f64(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn raw_fmadd(self, b: Self, c: Self) -> Self {
        // SAFETY: NEON `vfmaq_f64(acc, a, b)` computes `acc + a * b` with single rounding.
        unsafe { Self(vfmaq_f64(c.0, self.0, b.0)) }
    }

    #[inline(always)]
    fn raw_sqrt(self) -> Self {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { Self(vsqrtq_f64(self.0)) }
    }

    #[inline(always)]
    fn raw_neg(self) -> Self {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { Self(vnegq_f64(self.0)) }
    }

    #[inline(always)]
    fn raw_abs(self) -> Self {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { Self(vabsq_f64(self.0)) }
    }

    #[inline(always)]
    fn raw_copysign(self, sign: Self) -> Self {
        // SAFETY: NEON bitwise select of bit 63 from `sign`.
        unsafe { Self(vbslq_f64(vdupq_n_u64(1_u64 << 63), sign.0, self.0)) }
    }

    #[inline(always)]
    fn raw_round_nearest(self) -> Self {
        // SAFETY: NEON round-to-nearest-even instruction.
        unsafe { Self(vrndnq_f64(self.0)) }
    }

    #[inline(always)]
    fn raw_exp2_int(k: Self) -> Self {
        // SAFETY: For integer `k ∈ [-1021, 1021]`, `(k + 2^52 + 1023) << 52` constructs exact `2^k`.
        unsafe {
            let shifted = vaddq_f64(k.0, vdupq_n_f64(4_503_599_627_371_519.0));
            let bits = vshlq_n_u64::<52>(vreinterpretq_u64_f64(shifted));

            Self(vreinterpretq_f64_u64(bits))
        }
    }

    #[inline(always)]
    fn raw_frexp_sqrt2(self) -> (Self, Self) {
        // SAFETY: NEON bitwise IEEE-754 exponent/mantissa split matching `broomstick_core::math`.
        unsafe {
            let bits = vreinterpretq_u64_f64(self.0);
            let e_bits = vorrq_u64(vshrq_n_u64::<52>(bits), vdupq_n_u64(0x4330_0000_0000_0000));
            let mut ef = vsubq_f64(
                vreinterpretq_f64_u64(e_bits),
                vdupq_n_f64(4_503_599_627_371_519.0),
            );
            let m_bits = vorrq_u64(
                vandq_u64(bits, vdupq_n_u64(0x000f_ffff_ffff_ffff)),
                vdupq_n_u64(0x3ff0_0000_0000_0000),
            );
            let mut m = vreinterpretq_f64_u64(m_bits);
            let gt = vcgtq_f64(m, vdupq_n_f64(core::f64::consts::SQRT_2));

            m = vbslq_f64(gt, vmulq_f64(m, vdupq_n_f64(0.5)), m);
            ef = vbslq_f64(gt, vaddq_f64(ef, vdupq_n_f64(1.0)), ef);

            (Self(ef), Self(m))
        }
    }

    #[inline(always)]
    fn raw_sin_cos_quadrant(k: Self, s: Self, c: Self) -> (Self, Self) {
        // SAFETY: NEON quadrant reconstruction matching `elem::neon_f64`.
        unsafe {
            let sign_mask = vdupq_n_u64(1_u64 << 63);
            let ku = vreinterpretq_u64_s64(vcvtq_s64_f64(k.0));
            let b0 = vshlq_n_u64::<63>(ku);
            let swap = vreinterpretq_u64_s64(vshrq_n_s64::<63>(vreinterpretq_s64_u64(b0)));
            let sin_sign = vandq_u64(vshlq_n_u64::<62>(ku), sign_mask);
            let cos_sign = veorq_u64(sin_sign, b0);

            let sin_base = vbslq_f64(swap, c.0, s.0);
            let cos_base = vbslq_f64(swap, s.0, c.0);

            (
                Self(vreinterpretq_f64_u64(veorq_u64(
                    vreinterpretq_u64_f64(sin_base),
                    sin_sign,
                ))),
                Self(vreinterpretq_f64_u64(veorq_u64(
                    vreinterpretq_u64_f64(cos_base),
                    cos_sign,
                ))),
            )
        }
    }

    #[inline(always)]
    fn raw_cmple(self, rhs: Self) -> uint64x2_t {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { vcleq_f64(self.0, rhs.0) }
    }

    #[inline(always)]
    fn raw_cmpgt(self, rhs: Self) -> uint64x2_t {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { vcgtq_f64(self.0, rhs.0) }
    }

    #[inline(always)]
    fn raw_cmpge(self, rhs: Self) -> uint64x2_t {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { vcgeq_f64(self.0, rhs.0) }
    }

    #[inline(always)]
    fn raw_cmpeq(self, rhs: Self) -> uint64x2_t {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { vceqq_f64(self.0, rhs.0) }
    }

    #[inline(always)]
    fn raw_mask_and(a: uint64x2_t, b: uint64x2_t) -> uint64x2_t {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { vandq_u64(a, b) }
    }

    #[inline(always)]
    fn raw_mask_all(m: uint64x2_t) -> bool {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { vminvq_u32(vreinterpretq_u32_u64(m)) == u32::MAX }
    }

    #[inline(always)]
    fn raw_select(m: uint64x2_t, if_true: Self, if_false: Self) -> Self {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { Self(vbslq_f64(m, if_true.0, if_false.0)) }
    }
}

impl_lane_elem_f64!(F64x2);

impl Default for F64x2 {
    #[inline(always)]
    fn default() -> Self {
        Self::splat(0.0)
    }
}

impl fmt::Debug for F64x2 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("F64x2").field(&self.to_array()).finish()
    }
}

impl PartialEq for F64x2 {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.to_array() == other.to_array()
    }
}

impl Add for F64x2 {
    type Output = Self;

    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        self.raw_add(rhs)
    }
}

impl Sub for F64x2 {
    type Output = Self;

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        self.raw_sub(rhs)
    }
}

impl Mul for F64x2 {
    type Output = Self;

    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        self.raw_mul(rhs)
    }
}

impl Div for F64x2 {
    type Output = Self;

    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        self.raw_div(rhs)
    }
}

impl Neg for F64x2 {
    type Output = Self;

    #[inline(always)]
    fn neg(self) -> Self {
        self.raw_neg()
    }
}

impl BranchlessReal for F64x2 {
    type Mask = Mask64x2;

    #[inline(always)]
    fn constant_like(self, x: f64) -> Self {
        Self::splat(x)
    }

    #[inline(always)]
    fn mul_add(self, a: Self, b: Self) -> Self {
        self.raw_fmadd(a, b)
    }

    #[inline(always)]
    fn lt(self, rhs: Self) -> Mask64x2 {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { Mask64x2(vcltq_f64(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn le(self, rhs: Self) -> Mask64x2 {
        Mask64x2(self.raw_cmple(rhs))
    }

    #[inline(always)]
    fn gt(self, rhs: Self) -> Mask64x2 {
        Mask64x2(self.raw_cmpgt(rhs))
    }

    #[inline(always)]
    fn ge(self, rhs: Self) -> Mask64x2 {
        Mask64x2(self.raw_cmpge(rhs))
    }

    #[inline(always)]
    fn select(mask: Mask64x2, if_true: Self, if_false: Self) -> Self {
        Self::raw_select(mask.0, if_true, if_false)
    }

    #[inline(always)]
    fn abs(self) -> Self {
        self.raw_abs()
    }

    #[inline(always)]
    fn min(self, rhs: Self) -> Self {
        // SAFETY: NEON `vminnmq_f64` implements IEEE `minNum` (ignores single NaN, prefers -0.0).
        unsafe { Self(vminnmq_f64(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn max(self, rhs: Self) -> Self {
        // SAFETY: NEON `vmaxnmq_f64` implements IEEE `maxNum` (ignores single NaN, prefers +0.0).
        unsafe { Self(vmaxnmq_f64(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn sqrt(self) -> Self {
        self.raw_sqrt()
    }

    #[inline(always)]
    fn recip(self) -> Self {
        Self::splat(1.0).raw_div(self)
    }

    #[inline]
    fn exp(self) -> Self {
        self.lane_exp()
    }

    #[inline]
    fn exp_m1(self) -> Self {
        self.lane_exp_m1()
    }

    #[inline]
    fn exp_expm1(self) -> (Self, Self) {
        self.lane_exp_expm1()
    }

    #[inline]
    fn ln(self) -> Self {
        self.lane_ln()
    }

    #[inline]
    fn ln_1p(self) -> Self {
        self.lane_ln_1p()
    }

    #[inline]
    fn tanh(self) -> Self {
        self.lane_tanh()
    }

    #[inline]
    fn tanh_sech2(self) -> (Self, Self) {
        self.lane_tanh_sech2()
    }

    #[inline]
    fn sin_cos(self) -> (Self, Self) {
        self.lane_sin_cos()
    }

    #[inline]
    fn limexp(self, x_max: f64) -> Self {
        self.lane_limexp_with_deriv(x_max).0
    }

    #[inline]
    fn limexp_with_deriv(self, x_max: f64) -> (Self, Self) {
        self.lane_limexp_with_deriv(x_max)
    }

    #[inline]
    fn va_limexp_with_deriv(self, x_max: f64) -> (Self, Self) {
        self.lane_va_limexp_with_deriv(x_max)
    }

    #[inline]
    fn softplus(self) -> Self {
        self.lane_softplus_sigmoid().0
    }

    #[inline]
    fn sigmoid(self) -> Self {
        self.lane_softplus_sigmoid().1
    }

    #[inline]
    fn softplus_sigmoid(self) -> (Self, Self) {
        self.lane_softplus_sigmoid()
    }

    #[inline]
    fn smooth_abs(self, eps: f64) -> Self {
        self.lane_smooth_abs(eps)
    }

    #[inline]
    fn smooth_abs_vec(self, eps: Self) -> Self {
        self.lane_smooth_abs_vec(eps)
    }
}

impl FixedWidthSimd for F64x2 {
    const LANES: usize = 2;
    type Scalar = f64;
    type Array = [f64; 2];

    #[inline(always)]
    fn from_array(array: [f64; 2]) -> Self {
        Self::from_array(array)
    }

    #[inline(always)]
    fn to_array(self) -> [f64; 2] {
        Self::to_array(self)
    }
}

impl SimdVector for F64x2 {
    type Scalar = f64;

    #[inline(always)]
    fn lanes() -> usize {
        2
    }

    #[inline(always)]
    fn splat(value: f64) -> Self {
        Self::splat(value)
    }

    #[inline(always)]
    fn load_unaligned(src: &[f64]) -> Self {
        assert!(
            src.len() >= 2,
            "load_unaligned requires at least 2 elements, got {}",
            src.len()
        );

        // SAFETY: Checked `src.len() >= 2`.
        unsafe { Self(vld1q_f64(src.as_ptr())) }
    }

    #[inline(always)]
    fn store_unaligned(self, dst: &mut [f64]) {
        assert!(
            dst.len() >= 2,
            "store_unaligned requires at least 2 elements, got {}",
            dst.len()
        );

        // SAFETY: Checked `dst.len() >= 2`.
        unsafe { vst1q_f64(dst.as_mut_ptr(), self.0) }
    }

    #[inline]
    fn load_masked(src: &[f64], active_lanes: usize, fill: f64) -> Self {
        let n = active_lanes.min(2).min(src.len());
        let mut buf = [fill; 2];
        buf[..n].copy_from_slice(&src[..n]);

        Self::from_array(buf)
    }

    #[inline]
    fn store_masked(self, dst: &mut [f64], active_lanes: usize) {
        let n = active_lanes.min(2).min(dst.len());
        let arr = self.to_array();
        dst[..n].copy_from_slice(&arr[..n]);
    }

    #[inline(always)]
    fn reduce_sum(self) -> f64 {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { vaddvq_f64(self.0) }
    }

    #[inline(always)]
    fn reduce_min(self) -> f64 {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { vminnmvq_f64(self.0) }
    }

    #[inline(always)]
    fn reduce_max(self) -> f64 {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { vmaxnmvq_f64(self.0) }
    }
}

/// 4-lane `f32` SIMD mask backed by a NEON `uint32x4_t` register.
#[derive(Clone, Copy)]
pub struct Mask32x4(pub(crate) uint32x4_t);

impl Mask32x4 {
    /// Construct a lane mask from a boolean array.
    #[inline(always)]
    #[must_use]
    pub fn from_array(lanes: [bool; 4]) -> Self {
        let raw = lanes.map(|b| if b { u32::MAX } else { 0 });

        // SAFETY: `raw` holds 4 `u32` words; NEON is mandatory on AArch64.
        unsafe { Self(vld1q_u32(raw.as_ptr())) }
    }

    /// Extract lane booleans into a fixed-size array.
    #[inline(always)]
    #[must_use]
    pub fn to_array(self) -> [bool; 4] {
        let mut raw = [0_u32; 4];

        // SAFETY: `raw` holds 4 `u32` slots.
        unsafe { vst1q_u32(raw.as_mut_ptr(), self.0) };

        raw.map(|v| v != 0)
    }
}

impl fmt::Debug for Mask32x4 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Mask32x4").field(&self.to_array()).finish()
    }
}

impl PartialEq for Mask32x4 {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.to_array() == other.to_array()
    }
}

impl Eq for Mask32x4 {}

impl BitAnd for Mask32x4 {
    type Output = Self;

    #[inline(always)]
    fn bitand(self, rhs: Self) -> Self {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { Self(vandq_u32(self.0, rhs.0)) }
    }
}

impl BitOr for Mask32x4 {
    type Output = Self;

    #[inline(always)]
    fn bitor(self, rhs: Self) -> Self {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { Self(vorrq_u32(self.0, rhs.0)) }
    }
}

impl BitXor for Mask32x4 {
    type Output = Self;

    #[inline(always)]
    fn bitxor(self, rhs: Self) -> Self {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { Self(veorq_u32(self.0, rhs.0)) }
    }
}

impl Not for Mask32x4 {
    type Output = Self;

    #[inline(always)]
    fn not(self) -> Self {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { Self(vmvnq_u32(self.0)) }
    }
}

impl BranchlessMask for Mask32x4 {
    #[inline(always)]
    fn all(self) -> bool {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { vminvq_u32(self.0) == u32::MAX }
    }

    #[inline(always)]
    fn any(self) -> bool {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { vmaxvq_u32(self.0) != 0 }
    }
}

/// 4-lane `f32` SIMD vector backed by a single ARM NEON `float32x4_t` register.
#[derive(Clone, Copy)]
pub struct F32x4(pub(crate) float32x4_t);

impl F32x4 {
    /// Compile-time lane count (`4`).
    pub const LANES: usize = 4;

    const RAW_LANES: usize = 4;

    /// Broadcast `value` across all four lanes.
    #[inline(always)]
    #[must_use]
    pub fn splat(value: f32) -> Self {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { Self(vdupq_n_f32(value)) }
    }

    /// Construct from a 4-element array.
    #[inline(always)]
    #[must_use]
    pub fn from_array(array: [f32; 4]) -> Self {
        // SAFETY: `array` holds 4 contiguous `f32` values.
        unsafe { Self(vld1q_f32(array.as_ptr())) }
    }

    /// Extract all four lanes into an array.
    #[inline(always)]
    #[must_use]
    pub fn to_array(self) -> [f32; 4] {
        let mut out = [0.0_f32; 4];

        // SAFETY: `out` holds 4 contiguous `f32` slots.
        unsafe { vst1q_f32(out.as_mut_ptr(), self.0) };

        out
    }

    #[inline(always)]
    fn raw_splat(v: f32) -> Self {
        Self::splat(v)
    }

    #[inline(always)]
    fn raw_from_array(a: [f32; 4]) -> Self {
        Self::from_array(a)
    }

    #[inline(always)]
    fn raw_to_array(self) -> [f32; 4] {
        self.to_array()
    }

    #[inline(always)]
    fn raw_add(self, rhs: Self) -> Self {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { Self(vaddq_f32(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn raw_sub(self, rhs: Self) -> Self {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { Self(vsubq_f32(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn raw_mul(self, rhs: Self) -> Self {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { Self(vmulq_f32(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn raw_div(self, rhs: Self) -> Self {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { Self(vdivq_f32(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn raw_fmadd(self, b: Self, c: Self) -> Self {
        // SAFETY: NEON `vfmaq_f32(acc, a, b)` computes `acc + a * b` with single rounding.
        unsafe { Self(vfmaq_f32(c.0, self.0, b.0)) }
    }

    #[inline(always)]
    fn raw_sqrt(self) -> Self {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { Self(vsqrtq_f32(self.0)) }
    }

    #[inline(always)]
    fn raw_neg(self) -> Self {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { Self(vnegq_f32(self.0)) }
    }

    #[inline(always)]
    fn raw_abs(self) -> Self {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { Self(vabsq_f32(self.0)) }
    }

    #[inline(always)]
    fn raw_copysign(self, sign: Self) -> Self {
        // SAFETY: NEON bitwise select of bit 31 from `sign`.
        unsafe { Self(vbslq_f32(vdupq_n_u32(1_u32 << 31), sign.0, self.0)) }
    }

    #[inline(always)]
    fn raw_round_nearest(self) -> Self {
        // SAFETY: NEON round-to-nearest-even instruction.
        unsafe { Self(vrndnq_f32(self.0)) }
    }

    #[inline(always)]
    fn raw_exp2_int(k: Self) -> Self {
        // SAFETY: For integer `k ∈ [-126, 126]`, `(k + 2^23 + 127) << 23` constructs exact `2^k`.
        unsafe {
            let shifted = vaddq_f32(k.0, vdupq_n_f32(8_388_735.0));
            let bits = vshlq_n_u32::<23>(vreinterpretq_u32_f32(shifted));

            Self(vreinterpretq_f32_u32(bits))
        }
    }

    #[inline(always)]
    fn raw_frexp_sqrt2(self) -> (Self, Self) {
        // SAFETY: NEON bitwise IEEE-754 exponent and mantissa decomposition.
        unsafe {
            let bits = vreinterpretq_u32_f32(self.0);
            let e_bits = vorrq_u32(vshrq_n_u32::<23>(bits), vdupq_n_u32(0x4b00_0000));
            let mut ef = vsubq_f32(vreinterpretq_f32_u32(e_bits), vdupq_n_f32(8_388_735.0));
            let m_bits = vorrq_u32(
                vandq_u32(bits, vdupq_n_u32(0x007f_ffff)),
                vdupq_n_u32(0x3f80_0000),
            );
            let mut m = vreinterpretq_f32_u32(m_bits);
            let gt = vcgtq_f32(m, vdupq_n_f32(core::f32::consts::SQRT_2));

            m = vbslq_f32(gt, vmulq_f32(m, vdupq_n_f32(0.5)), m);
            ef = vbslq_f32(gt, vaddq_f32(ef, vdupq_n_f32(1.0)), ef);

            (Self(ef), Self(m))
        }
    }

    #[inline(always)]
    fn raw_sin_cos_quadrant(k: Self, s: Self, c: Self) -> (Self, Self) {
        // SAFETY: Extract `q = k mod 4` from `k + 1.5 * 2^23` and apply swap/sign flips.
        unsafe {
            let q = vandq_u32(
                vreinterpretq_u32_f32(vaddq_f32(k.0, vdupq_n_f32(12_582_912.0))),
                vdupq_n_u32(3),
            );
            let swap = vtstq_u32(q, vdupq_n_u32(1));
            let sin_base = vbslq_f32(swap, c.0, s.0);
            let cos_base = vbslq_f32(swap, s.0, c.0);
            let sin_sign = vshlq_n_u32::<30>(vandq_u32(q, vdupq_n_u32(2)));
            let cos_sign =
                vshlq_n_u32::<30>(vandq_u32(vaddq_u32(q, vdupq_n_u32(1)), vdupq_n_u32(2)));

            (
                Self(vreinterpretq_f32_u32(veorq_u32(
                    vreinterpretq_u32_f32(sin_base),
                    sin_sign,
                ))),
                Self(vreinterpretq_f32_u32(veorq_u32(
                    vreinterpretq_u32_f32(cos_base),
                    cos_sign,
                ))),
            )
        }
    }

    #[inline(always)]
    fn raw_cmple(self, rhs: Self) -> uint32x4_t {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { vcleq_f32(self.0, rhs.0) }
    }

    #[inline(always)]
    fn raw_cmpgt(self, rhs: Self) -> uint32x4_t {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { vcgtq_f32(self.0, rhs.0) }
    }

    #[inline(always)]
    fn raw_cmpge(self, rhs: Self) -> uint32x4_t {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { vcgeq_f32(self.0, rhs.0) }
    }

    #[inline(always)]
    fn raw_cmpeq(self, rhs: Self) -> uint32x4_t {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { vceqq_f32(self.0, rhs.0) }
    }

    #[inline(always)]
    fn raw_mask_and(a: uint32x4_t, b: uint32x4_t) -> uint32x4_t {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { vandq_u32(a, b) }
    }

    #[inline(always)]
    fn raw_mask_all(m: uint32x4_t) -> bool {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { vminvq_u32(m) == u32::MAX }
    }

    #[inline(always)]
    fn raw_select(m: uint32x4_t, if_true: Self, if_false: Self) -> Self {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { Self(vbslq_f32(m, if_true.0, if_false.0)) }
    }
}

impl_lane_elem_f32!(F32x4);

impl Default for F32x4 {
    #[inline(always)]
    fn default() -> Self {
        Self::splat(0.0)
    }
}

impl fmt::Debug for F32x4 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("F32x4").field(&self.to_array()).finish()
    }
}

impl PartialEq for F32x4 {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.to_array() == other.to_array()
    }
}

impl Add for F32x4 {
    type Output = Self;

    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        self.raw_add(rhs)
    }
}

impl Sub for F32x4 {
    type Output = Self;

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        self.raw_sub(rhs)
    }
}

impl Mul for F32x4 {
    type Output = Self;

    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        self.raw_mul(rhs)
    }
}

impl Div for F32x4 {
    type Output = Self;

    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        self.raw_div(rhs)
    }
}

impl Neg for F32x4 {
    type Output = Self;

    #[inline(always)]
    fn neg(self) -> Self {
        self.raw_neg()
    }
}

impl BranchlessReal for F32x4 {
    type Mask = Mask32x4;

    #[inline(always)]
    fn constant_like(self, x: f64) -> Self {
        Self::splat(x as f32)
    }

    #[inline(always)]
    fn mul_add(self, a: Self, b: Self) -> Self {
        self.raw_fmadd(a, b)
    }

    #[inline(always)]
    fn lt(self, rhs: Self) -> Mask32x4 {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { Mask32x4(vcltq_f32(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn le(self, rhs: Self) -> Mask32x4 {
        Mask32x4(self.raw_cmple(rhs))
    }

    #[inline(always)]
    fn gt(self, rhs: Self) -> Mask32x4 {
        Mask32x4(self.raw_cmpgt(rhs))
    }

    #[inline(always)]
    fn ge(self, rhs: Self) -> Mask32x4 {
        Mask32x4(self.raw_cmpge(rhs))
    }

    #[inline(always)]
    fn select(mask: Mask32x4, if_true: Self, if_false: Self) -> Self {
        Self::raw_select(mask.0, if_true, if_false)
    }

    #[inline(always)]
    fn abs(self) -> Self {
        self.raw_abs()
    }

    #[inline(always)]
    fn min(self, rhs: Self) -> Self {
        // SAFETY: NEON `vminnmq_f32` implements IEEE `minNum`.
        unsafe { Self(vminnmq_f32(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn max(self, rhs: Self) -> Self {
        // SAFETY: NEON `vmaxnmq_f32` implements IEEE `maxNum`.
        unsafe { Self(vmaxnmq_f32(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn sqrt(self) -> Self {
        self.raw_sqrt()
    }

    #[inline(always)]
    fn recip(self) -> Self {
        Self::splat(1.0).raw_div(self)
    }

    #[inline]
    fn exp(self) -> Self {
        self.lane_exp()
    }

    #[inline]
    fn exp_m1(self) -> Self {
        self.lane_exp_m1()
    }

    #[inline]
    fn exp_expm1(self) -> (Self, Self) {
        self.lane_exp_expm1()
    }

    #[inline]
    fn ln(self) -> Self {
        self.lane_ln()
    }

    #[inline]
    fn ln_1p(self) -> Self {
        self.lane_ln_1p()
    }

    #[inline]
    fn tanh(self) -> Self {
        self.lane_tanh()
    }

    #[inline]
    fn tanh_sech2(self) -> (Self, Self) {
        self.lane_tanh_sech2()
    }

    #[inline]
    fn sin_cos(self) -> (Self, Self) {
        self.lane_sin_cos()
    }

    #[inline]
    fn limexp(self, x_max: f64) -> Self {
        self.lane_limexp_with_deriv(x_max).0
    }

    #[inline]
    fn limexp_with_deriv(self, x_max: f64) -> (Self, Self) {
        self.lane_limexp_with_deriv(x_max)
    }

    #[inline]
    fn va_limexp_with_deriv(self, x_max: f64) -> (Self, Self) {
        self.lane_va_limexp_with_deriv(x_max)
    }

    #[inline]
    fn softplus(self) -> Self {
        self.lane_softplus_sigmoid().0
    }

    #[inline]
    fn sigmoid(self) -> Self {
        self.lane_softplus_sigmoid().1
    }

    #[inline]
    fn softplus_sigmoid(self) -> (Self, Self) {
        self.lane_softplus_sigmoid()
    }

    #[inline]
    fn smooth_abs(self, eps: f64) -> Self {
        self.lane_smooth_abs(eps)
    }

    #[inline]
    fn smooth_abs_vec(self, eps: Self) -> Self {
        self.lane_smooth_abs_vec(eps)
    }
}

impl FixedWidthSimd for F32x4 {
    const LANES: usize = 4;
    type Scalar = f32;
    type Array = [f32; 4];

    #[inline(always)]
    fn from_array(array: [f32; 4]) -> Self {
        Self::from_array(array)
    }

    #[inline(always)]
    fn to_array(self) -> [f32; 4] {
        Self::to_array(self)
    }
}

impl SimdVector for F32x4 {
    type Scalar = f32;

    #[inline(always)]
    fn lanes() -> usize {
        4
    }

    #[inline(always)]
    fn splat(value: f32) -> Self {
        Self::splat(value)
    }

    #[inline(always)]
    fn load_unaligned(src: &[f32]) -> Self {
        assert!(
            src.len() >= 4,
            "load_unaligned requires at least 4 elements, got {}",
            src.len()
        );

        // SAFETY: Checked `src.len() >= 4`.
        unsafe { Self(vld1q_f32(src.as_ptr())) }
    }

    #[inline(always)]
    fn store_unaligned(self, dst: &mut [f32]) {
        assert!(
            dst.len() >= 4,
            "store_unaligned requires at least 4 elements, got {}",
            dst.len()
        );

        // SAFETY: Checked `dst.len() >= 4`.
        unsafe { vst1q_f32(dst.as_mut_ptr(), self.0) }
    }

    #[inline]
    fn load_masked(src: &[f32], active_lanes: usize, fill: f32) -> Self {
        let n = active_lanes.min(4).min(src.len());
        let mut buf = [fill; 4];
        buf[..n].copy_from_slice(&src[..n]);

        Self::from_array(buf)
    }

    #[inline]
    fn store_masked(self, dst: &mut [f32], active_lanes: usize) {
        let n = active_lanes.min(4).min(dst.len());
        let arr = self.to_array();
        dst[..n].copy_from_slice(&arr[..n]);
    }

    #[inline(always)]
    fn reduce_sum(self) -> f32 {
        // SAFETY: Pairwise `vpaddq_f32` enforces exact `(a0 + a1) + (a2 + a3)` tree order.
        unsafe {
            let pair = vpaddq_f32(self.0, self.0);
            vgetq_lane_f32::<0>(pair) + vgetq_lane_f32::<1>(pair)
        }
    }

    #[inline(always)]
    fn reduce_min(self) -> f32 {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { vminnmvq_f32(self.0) }
    }

    #[inline(always)]
    fn reduce_max(self) -> f32 {
        // SAFETY: NEON is mandatory on AArch64.
        unsafe { vmaxnmvq_f32(self.0) }
    }
}

impl_composite_lanes!(
    vec = F64x4,
    mask = Mask64x4,
    base = F64x2,
    base_mask = Mask64x2,
    scalar = f64,
    base_lanes = 2,
    parts = 2,
    total_lanes = 4,
    doc_vec = "4-lane `f64` SIMD vector backed by 2× ARM NEON `float64x2_t` registers.",
    doc_mask = "4-lane `f64` SIMD mask backed by 2× ARM NEON `uint64x2_t` registers.",
);

impl_composite_lanes!(
    vec = F64x8,
    mask = Mask64x8,
    base = F64x2,
    base_mask = Mask64x2,
    scalar = f64,
    base_lanes = 2,
    parts = 4,
    total_lanes = 8,
    doc_vec = "8-lane `f64` SIMD vector backed by 4× ARM NEON `float64x2_t` registers.",
    doc_mask = "8-lane `f64` SIMD mask backed by 4× ARM NEON `uint64x2_t` registers.",
);

impl_composite_lanes!(
    vec = F32x8,
    mask = Mask32x8,
    base = F32x4,
    base_mask = Mask32x4,
    scalar = f32,
    base_lanes = 4,
    parts = 2,
    total_lanes = 8,
    doc_vec = "8-lane `f32` SIMD vector backed by 2× ARM NEON `float32x4_t` registers.",
    doc_mask = "8-lane `f32` SIMD mask backed by 2× ARM NEON `uint32x4_t` registers.",
);

impl_composite_lanes!(
    vec = F32x16,
    mask = Mask32x16,
    base = F32x4,
    base_mask = Mask32x4,
    scalar = f32,
    base_lanes = 4,
    parts = 4,
    total_lanes = 16,
    doc_vec = "16-lane `f32` SIMD vector backed by 4× ARM NEON `float32x4_t` registers.",
    doc_mask = "16-lane `f32` SIMD mask backed by 4× ARM NEON `uint32x4_t` registers.",
);

impl F64x4 {
    /// Construct a 4-lane `f64` vector from four scalar lanes.
    #[inline(always)]
    #[must_use]
    pub fn new(a: f64, b: f64, c: f64, d: f64) -> Self {
        Self([F64x2::from_array([a, b]), F64x2::from_array([c, d])])
    }
}

impl F64x8 {
    /// Combine two 4-lane `f64` halves into an 8-lane vector `[lo[0..4], hi[0..4]]`.
    #[inline(always)]
    #[must_use]
    pub fn from_halves(lo: F64x4, hi: F64x4) -> Self {
        Self([lo.0[0], lo.0[1], hi.0[0], hi.0[1]])
    }

    /// Split an 8-lane `f64` vector into its low and high 4-lane halves.
    #[inline(always)]
    #[must_use]
    pub fn split(self) -> (F64x4, F64x4) {
        (F64x4([self.0[0], self.0[1]]), F64x4([self.0[2], self.0[3]]))
    }
}

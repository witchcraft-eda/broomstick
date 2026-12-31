//! `wasm32` `simd128` register-lane vectors (`F64x2/4/8`, `F32x4/8/16`) and masks.
#![deny(unsafe_op_in_unsafe_fn)]

use core::arch::wasm32::*;
use core::fmt;
use core::ops::{Add, BitAnd, BitOr, BitXor, Div, Mul, Neg, Not, Sub};

use broomstick_core::{BranchlessMask, BranchlessReal};

use crate::lanes::{FixedWidthSimd, SimdVector};
use crate::portable::{max_num_f32, max_num_f64, min_num_f32, min_num_f64};

/// 2-lane `f64` SIMD mask backed by a `wasm32` `v128` register.
#[derive(Clone, Copy)]
pub struct Mask64x2(pub(crate) v128);

impl Mask64x2 {
    /// Construct a lane mask from a boolean array.
    #[inline(always)]
    #[must_use]
    pub fn from_array(lanes: [bool; 2]) -> Self {
        Self(u64x2(
            if lanes[0] { u64::MAX } else { 0 },
            if lanes[1] { u64::MAX } else { 0 },
        ))
    }

    /// Extract lane booleans into a fixed-size array.
    #[inline(always)]
    #[must_use]
    pub fn to_array(self) -> [bool; 2] {
        [
            u64x2_extract_lane::<0>(self.0) != 0,
            u64x2_extract_lane::<1>(self.0) != 0,
        ]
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
        Self(v128_and(self.0, rhs.0))
    }
}

impl BitOr for Mask64x2 {
    type Output = Self;

    #[inline(always)]
    fn bitor(self, rhs: Self) -> Self {
        Self(v128_or(self.0, rhs.0))
    }
}

impl BitXor for Mask64x2 {
    type Output = Self;

    #[inline(always)]
    fn bitxor(self, rhs: Self) -> Self {
        Self(v128_xor(self.0, rhs.0))
    }
}

impl Not for Mask64x2 {
    type Output = Self;

    #[inline(always)]
    fn not(self) -> Self {
        Self(v128_not(self.0))
    }
}

impl BranchlessMask for Mask64x2 {
    #[inline(always)]
    fn all(self) -> bool {
        i64x2_all_true(self.0)
    }

    #[inline(always)]
    fn any(self) -> bool {
        v128_any_true(self.0)
    }
}

/// 2-lane `f64` SIMD vector backed by a `wasm32` `simd128` `v128` register.
#[derive(Clone, Copy)]
pub struct F64x2(pub(crate) v128);

impl F64x2 {
    /// Compile-time lane count (`2`).
    pub const LANES: usize = 2;

    const RAW_LANES: usize = 2;

    /// Broadcast `value` across both lanes.
    #[inline(always)]
    #[must_use]
    pub fn splat(value: f64) -> Self {
        Self(f64x2_splat(value))
    }

    /// Construct from a 2-element array.
    #[inline(always)]
    #[must_use]
    pub fn from_array(array: [f64; 2]) -> Self {
        Self(f64x2(array[0], array[1]))
    }

    /// Extract both lanes into an array.
    #[inline(always)]
    #[must_use]
    pub fn to_array(self) -> [f64; 2] {
        [
            f64x2_extract_lane::<0>(self.0),
            f64x2_extract_lane::<1>(self.0),
        ]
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
        Self(f64x2_add(self.0, rhs.0))
    }

    #[inline(always)]
    fn raw_sub(self, rhs: Self) -> Self {
        Self(f64x2_sub(self.0, rhs.0))
    }

    #[inline(always)]
    fn raw_mul(self, rhs: Self) -> Self {
        Self(f64x2_mul(self.0, rhs.0))
    }

    #[inline(always)]
    fn raw_div(self, rhs: Self) -> Self {
        Self(f64x2_div(self.0, rhs.0))
    }

    #[inline(always)]
    fn raw_fmadd(self, b: Self, c: Self) -> Self {
        // Exact single-rounding FMA per lane preserves cross-ISA bit identity on WASM.
        let a = self.to_array();
        let bv = b.to_array();
        let cv = c.to_array();

        Self::from_array([
            <f64 as BranchlessReal>::mul_add(a[0], bv[0], cv[0]),
            <f64 as BranchlessReal>::mul_add(a[1], bv[1], cv[1]),
        ])
    }

    #[inline(always)]
    fn raw_sqrt(self) -> Self {
        Self(f64x2_sqrt(self.0))
    }

    #[inline(always)]
    fn raw_neg(self) -> Self {
        Self(f64x2_neg(self.0))
    }

    #[inline(always)]
    fn raw_abs(self) -> Self {
        Self(f64x2_abs(self.0))
    }

    #[inline(always)]
    fn raw_copysign(self, sign: Self) -> Self {
        Self(v128_bitselect(sign.0, self.0, u64x2_splat(1_u64 << 63)))
    }

    #[inline(always)]
    fn raw_round_nearest(self) -> Self {
        Self(f64x2_nearest(self.0))
    }

    #[inline(always)]
    fn raw_exp2_int(k: Self) -> Self {
        let shifted = f64x2_add(k.0, f64x2_splat(4_503_599_627_371_519.0));
        Self(i64x2_shl(shifted, 52))
    }

    #[inline(always)]
    fn raw_frexp_sqrt2(self) -> (Self, Self) {
        let e_bits = v128_or(u64x2_shr(self.0, 52), u64x2_splat(0x4330_0000_0000_0000));
        let mut ef = f64x2_sub(e_bits, f64x2_splat(4_503_599_627_371_519.0));
        let mut m = v128_or(
            v128_and(self.0, u64x2_splat(0x000f_ffff_ffff_ffff)),
            u64x2_splat(0x3ff0_0000_0000_0000),
        );
        let gt = f64x2_gt(m, f64x2_splat(core::f64::consts::SQRT_2));

        m = v128_bitselect(f64x2_mul(m, f64x2_splat(0.5)), m, gt);
        ef = v128_bitselect(f64x2_add(ef, f64x2_splat(1.0)), ef, gt);

        (Self(ef), Self(m))
    }

    #[inline(always)]
    fn raw_sin_cos_quadrant(k: Self, s: Self, c: Self) -> (Self, Self) {
        let q = v128_and(
            f64x2_add(k.0, f64x2_splat(6_755_399_441_055_744.0)),
            u64x2_splat(3),
        );
        let swap = i64x2_eq(v128_and(q, u64x2_splat(1)), u64x2_splat(1));
        let sin_base = v128_bitselect(c.0, s.0, swap);
        let cos_base = v128_bitselect(s.0, c.0, swap);
        let sin_sign = i64x2_shl(v128_and(q, u64x2_splat(2)), 62);
        let cos_sign = i64x2_shl(v128_and(i64x2_add(q, u64x2_splat(1)), u64x2_splat(2)), 62);

        (
            Self(v128_xor(sin_base, sin_sign)),
            Self(v128_xor(cos_base, cos_sign)),
        )
    }

    #[inline(always)]
    fn raw_cmple(self, rhs: Self) -> v128 {
        f64x2_le(self.0, rhs.0)
    }

    #[inline(always)]
    fn raw_cmpgt(self, rhs: Self) -> v128 {
        f64x2_gt(self.0, rhs.0)
    }

    #[inline(always)]
    fn raw_cmpge(self, rhs: Self) -> v128 {
        f64x2_ge(self.0, rhs.0)
    }

    #[inline(always)]
    fn raw_cmpeq(self, rhs: Self) -> v128 {
        f64x2_eq(self.0, rhs.0)
    }

    #[inline(always)]
    fn raw_mask_and(a: v128, b: v128) -> v128 {
        v128_and(a, b)
    }

    #[inline(always)]
    fn raw_mask_all(m: v128) -> bool {
        i64x2_all_true(m)
    }

    #[inline(always)]
    fn raw_select(m: v128, if_true: Self, if_false: Self) -> Self {
        Self(v128_bitselect(if_true.0, if_false.0, m))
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
        Mask64x2(f64x2_lt(self.0, rhs.0))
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
        let a = self.to_array();
        let b = rhs.to_array();

        Self::from_array([min_num_f64(a[0], b[0]), min_num_f64(a[1], b[1])])
    }

    #[inline(always)]
    fn max(self, rhs: Self) -> Self {
        let a = self.to_array();
        let b = rhs.to_array();

        Self::from_array([max_num_f64(a[0], b[0]), max_num_f64(a[1], b[1])])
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
        unsafe { Self(v128_load(src.as_ptr().cast::<v128>())) }
    }

    #[inline(always)]
    fn store_unaligned(self, dst: &mut [f64]) {
        assert!(
            dst.len() >= 2,
            "store_unaligned requires at least 2 elements, got {}",
            dst.len()
        );

        // SAFETY: Checked `dst.len() >= 2`.
        unsafe { v128_store(dst.as_mut_ptr().cast::<v128>(), self.0) }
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
        let a = self.to_array();
        a[0] + a[1]
    }

    #[inline(always)]
    fn reduce_min(self) -> f64 {
        let a = self.to_array();
        min_num_f64(a[0], a[1])
    }

    #[inline(always)]
    fn reduce_max(self) -> f64 {
        let a = self.to_array();
        max_num_f64(a[0], a[1])
    }
}

/// 4-lane `f32` SIMD mask backed by a `wasm32` `v128` register.
#[derive(Clone, Copy)]
pub struct Mask32x4(pub(crate) v128);

impl Mask32x4 {
    /// Construct a lane mask from a boolean array.
    #[inline(always)]
    #[must_use]
    pub fn from_array(lanes: [bool; 4]) -> Self {
        Self(u32x4(
            if lanes[0] { u32::MAX } else { 0 },
            if lanes[1] { u32::MAX } else { 0 },
            if lanes[2] { u32::MAX } else { 0 },
            if lanes[3] { u32::MAX } else { 0 },
        ))
    }

    /// Extract lane booleans into a fixed-size array.
    #[inline(always)]
    #[must_use]
    pub fn to_array(self) -> [bool; 4] {
        [
            u32x4_extract_lane::<0>(self.0) != 0,
            u32x4_extract_lane::<1>(self.0) != 0,
            u32x4_extract_lane::<2>(self.0) != 0,
            u32x4_extract_lane::<3>(self.0) != 0,
        ]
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
        Self(v128_and(self.0, rhs.0))
    }
}

impl BitOr for Mask32x4 {
    type Output = Self;

    #[inline(always)]
    fn bitor(self, rhs: Self) -> Self {
        Self(v128_or(self.0, rhs.0))
    }
}

impl BitXor for Mask32x4 {
    type Output = Self;

    #[inline(always)]
    fn bitxor(self, rhs: Self) -> Self {
        Self(v128_xor(self.0, rhs.0))
    }
}

impl Not for Mask32x4 {
    type Output = Self;

    #[inline(always)]
    fn not(self) -> Self {
        Self(v128_not(self.0))
    }
}

impl BranchlessMask for Mask32x4 {
    #[inline(always)]
    fn all(self) -> bool {
        i32x4_all_true(self.0)
    }

    #[inline(always)]
    fn any(self) -> bool {
        v128_any_true(self.0)
    }
}

/// 4-lane `f32` SIMD vector backed by a `wasm32` `simd128` `v128` register.
#[derive(Clone, Copy)]
pub struct F32x4(pub(crate) v128);

impl F32x4 {
    /// Compile-time lane count (`4`).
    pub const LANES: usize = 4;

    const RAW_LANES: usize = 4;

    /// Broadcast `value` across all four lanes.
    #[inline(always)]
    #[must_use]
    pub fn splat(value: f32) -> Self {
        Self(f32x4_splat(value))
    }

    /// Construct from a 4-element array.
    #[inline(always)]
    #[must_use]
    pub fn from_array(array: [f32; 4]) -> Self {
        Self(f32x4(array[0], array[1], array[2], array[3]))
    }

    /// Extract all four lanes into an array.
    #[inline(always)]
    #[must_use]
    pub fn to_array(self) -> [f32; 4] {
        [
            f32x4_extract_lane::<0>(self.0),
            f32x4_extract_lane::<1>(self.0),
            f32x4_extract_lane::<2>(self.0),
            f32x4_extract_lane::<3>(self.0),
        ]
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
        Self(f32x4_add(self.0, rhs.0))
    }

    #[inline(always)]
    fn raw_sub(self, rhs: Self) -> Self {
        Self(f32x4_sub(self.0, rhs.0))
    }

    #[inline(always)]
    fn raw_mul(self, rhs: Self) -> Self {
        Self(f32x4_mul(self.0, rhs.0))
    }

    #[inline(always)]
    fn raw_div(self, rhs: Self) -> Self {
        Self(f32x4_div(self.0, rhs.0))
    }

    #[inline(always)]
    fn raw_fmadd(self, b: Self, c: Self) -> Self {
        let a = self.to_array();
        let bv = b.to_array();
        let cv = c.to_array();

        Self::from_array(core::array::from_fn(|i| {
            <f32 as BranchlessReal>::mul_add(a[i], bv[i], cv[i])
        }))
    }

    #[inline(always)]
    fn raw_sqrt(self) -> Self {
        Self(f32x4_sqrt(self.0))
    }

    #[inline(always)]
    fn raw_neg(self) -> Self {
        Self(f32x4_neg(self.0))
    }

    #[inline(always)]
    fn raw_abs(self) -> Self {
        Self(f32x4_abs(self.0))
    }

    #[inline(always)]
    fn raw_copysign(self, sign: Self) -> Self {
        Self(v128_bitselect(sign.0, self.0, u32x4_splat(1_u32 << 31)))
    }

    #[inline(always)]
    fn raw_round_nearest(self) -> Self {
        Self(f32x4_nearest(self.0))
    }

    #[inline(always)]
    fn raw_exp2_int(k: Self) -> Self {
        let shifted = f32x4_add(k.0, f32x4_splat(8_388_735.0));
        Self(i32x4_shl(shifted, 23))
    }

    #[inline(always)]
    fn raw_frexp_sqrt2(self) -> (Self, Self) {
        let e_bits = v128_or(u32x4_shr(self.0, 23), u32x4_splat(0x4b00_0000));
        let mut ef = f32x4_sub(e_bits, f32x4_splat(8_388_735.0));
        let mut m = v128_or(
            v128_and(self.0, u32x4_splat(0x007f_ffff)),
            u32x4_splat(0x3f80_0000),
        );
        let gt = f32x4_gt(m, f32x4_splat(core::f32::consts::SQRT_2));

        m = v128_bitselect(f32x4_mul(m, f32x4_splat(0.5)), m, gt);
        ef = v128_bitselect(f32x4_add(ef, f32x4_splat(1.0)), ef, gt);

        (Self(ef), Self(m))
    }

    #[inline(always)]
    fn raw_sin_cos_quadrant(k: Self, s: Self, c: Self) -> (Self, Self) {
        let q = v128_and(f32x4_add(k.0, f32x4_splat(12_582_912.0)), u32x4_splat(3));
        let swap = i32x4_eq(v128_and(q, u32x4_splat(1)), u32x4_splat(1));
        let sin_base = v128_bitselect(c.0, s.0, swap);
        let cos_base = v128_bitselect(s.0, c.0, swap);
        let sin_sign = i32x4_shl(v128_and(q, u32x4_splat(2)), 30);
        let cos_sign = i32x4_shl(v128_and(i32x4_add(q, u32x4_splat(1)), u32x4_splat(2)), 30);

        (
            Self(v128_xor(sin_base, sin_sign)),
            Self(v128_xor(cos_base, cos_sign)),
        )
    }

    #[inline(always)]
    fn raw_cmple(self, rhs: Self) -> v128 {
        f32x4_le(self.0, rhs.0)
    }

    #[inline(always)]
    fn raw_cmpgt(self, rhs: Self) -> v128 {
        f32x4_gt(self.0, rhs.0)
    }

    #[inline(always)]
    fn raw_cmpge(self, rhs: Self) -> v128 {
        f32x4_ge(self.0, rhs.0)
    }

    #[inline(always)]
    fn raw_cmpeq(self, rhs: Self) -> v128 {
        f32x4_eq(self.0, rhs.0)
    }

    #[inline(always)]
    fn raw_mask_and(a: v128, b: v128) -> v128 {
        v128_and(a, b)
    }

    #[inline(always)]
    fn raw_mask_all(m: v128) -> bool {
        i32x4_all_true(m)
    }

    #[inline(always)]
    fn raw_select(m: v128, if_true: Self, if_false: Self) -> Self {
        Self(v128_bitselect(if_true.0, if_false.0, m))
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
        Mask32x4(f32x4_lt(self.0, rhs.0))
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
        let a = self.to_array();
        let b = rhs.to_array();

        Self::from_array(core::array::from_fn(|i| min_num_f32(a[i], b[i])))
    }

    #[inline(always)]
    fn max(self, rhs: Self) -> Self {
        let a = self.to_array();
        let b = rhs.to_array();

        Self::from_array(core::array::from_fn(|i| max_num_f32(a[i], b[i])))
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
        unsafe { Self(v128_load(src.as_ptr().cast::<v128>())) }
    }

    #[inline(always)]
    fn store_unaligned(self, dst: &mut [f32]) {
        assert!(
            dst.len() >= 4,
            "store_unaligned requires at least 4 elements, got {}",
            dst.len()
        );

        // SAFETY: Checked `dst.len() >= 4`.
        unsafe { v128_store(dst.as_mut_ptr().cast::<v128>(), self.0) }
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
        let a = self.to_array();
        (a[0] + a[1]) + (a[2] + a[3])
    }

    #[inline(always)]
    fn reduce_min(self) -> f32 {
        let a = self.to_array();
        min_num_f32(min_num_f32(a[0], a[1]), min_num_f32(a[2], a[3]))
    }

    #[inline(always)]
    fn reduce_max(self) -> f32 {
        let a = self.to_array();
        max_num_f32(max_num_f32(a[0], a[1]), max_num_f32(a[2], a[3]))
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
    doc_vec = "4-lane `f64` SIMD vector backed by 2× `wasm32` `simd128` `v128` registers.",
    doc_mask = "4-lane `f64` SIMD mask backed by 2× `wasm32` `simd128` `v128` registers.",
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
    doc_vec = "8-lane `f64` SIMD vector backed by 4× `wasm32` `simd128` `v128` registers.",
    doc_mask = "8-lane `f64` SIMD mask backed by 4× `wasm32` `simd128` `v128` registers.",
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
    doc_vec = "8-lane `f32` SIMD vector backed by 2× `wasm32` `simd128` `v128` registers.",
    doc_mask = "8-lane `f32` SIMD mask backed by 2× `wasm32` `simd128` `v128` registers.",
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
    doc_vec = "16-lane `f32` SIMD vector backed by 4× `wasm32` `simd128` `v128` registers.",
    doc_mask = "16-lane `f32` SIMD mask backed by 4× `wasm32` `simd128` `v128` registers.",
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

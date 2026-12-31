//! `x86_64` AVX2+FMA (`4 × f64`, `8 × f32`) and AVX-512F (`8 × f64`, `16 × f32`)
//! register-lane vectors and runtime/compile-time ISA dispatchers.
#![deny(unsafe_op_in_unsafe_fn)]

use core::arch::x86_64::*;
use core::fmt;
use core::ops::{Add, BitAnd, BitOr, BitXor, Div, Mul, Neg, Not, Sub};

use broomstick_core::{BranchlessMask, BranchlessReal};

use crate::lanes::{FixedWidthSimd, SimdKernel, SimdVector};
use crate::portable::{max_num_f32, max_num_f64, min_num_f32, min_num_f64};

// ============================================================================
// AVX2 + FMA 256-bit Vectors (4 × f64, 8 × f32)
// ============================================================================

/// 4-lane `f64` mask backed by an AVX2 `__m256d` vector.
#[derive(Clone, Copy)]
pub struct Avx2Mask64x4(pub(crate) __m256d);

impl Avx2Mask64x4 {
    #[allow(dead_code)]
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn from_array_avx2(lanes: [bool; 4]) -> Self {
        let raw = lanes.map(|b| if b { -1_i64 } else { 0_i64 });

        // SAFETY: `raw` holds 4 `i64` words.
        unsafe {
            Self(_mm256_castsi256_pd(_mm256_loadu_si256(
                raw.as_ptr().cast::<__m256i>(),
            )))
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn to_array_avx2(self) -> [bool; 4] {
        let bits = _mm256_movemask_pd(self.0);

        [
            (bits & 1) != 0,
            (bits & 2) != 0,
            (bits & 4) != 0,
            (bits & 8) != 0,
        ]
    }

    /// Construct a lane mask from a boolean array.
    #[allow(dead_code)]
    #[inline]
    #[must_use]
    pub fn from_array(lanes: [bool; 4]) -> Self {
        // SAFETY: `Avx2Mask64x4` is only exposed publicly under `+avx2,+fma` or via runtime dispatch.
        unsafe { Self::from_array_avx2(lanes) }
    }

    /// Extract lane booleans into a fixed-size array.
    #[inline]
    #[must_use]
    pub fn to_array(self) -> [bool; 4] {
        // SAFETY: `Avx2Mask64x4` requires AVX2+FMA.
        unsafe { self.to_array_avx2() }
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn bitand_avx2(self, rhs: Self) -> Self {
        Self(_mm256_and_pd(self.0, rhs.0))
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn bitor_avx2(self, rhs: Self) -> Self {
        Self(_mm256_or_pd(self.0, rhs.0))
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn bitxor_avx2(self, rhs: Self) -> Self {
        Self(_mm256_xor_pd(self.0, rhs.0))
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn not_avx2(self) -> Self {
        let all_ones = _mm256_castsi256_pd(_mm256_set1_epi64x(-1));
        Self(_mm256_xor_pd(self.0, all_ones))
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn all_avx2(self) -> bool {
        _mm256_movemask_pd(self.0) == 0b1111
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn any_avx2(self) -> bool {
        _mm256_movemask_pd(self.0) != 0
    }
}

impl fmt::Debug for Avx2Mask64x4 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Mask64x4").field(&self.to_array()).finish()
    }
}

impl PartialEq for Avx2Mask64x4 {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.to_array() == other.to_array()
    }
}

impl Eq for Avx2Mask64x4 {}

impl BitAnd for Avx2Mask64x4 {
    type Output = Self;

    #[inline(always)]
    fn bitand(self, rhs: Self) -> Self {
        // SAFETY: `Avx2Mask64x4` requires AVX2+FMA.
        unsafe { self.bitand_avx2(rhs) }
    }
}

impl BitOr for Avx2Mask64x4 {
    type Output = Self;

    #[inline(always)]
    fn bitor(self, rhs: Self) -> Self {
        // SAFETY: `Avx2Mask64x4` requires AVX2+FMA.
        unsafe { self.bitor_avx2(rhs) }
    }
}

impl BitXor for Avx2Mask64x4 {
    type Output = Self;

    #[inline(always)]
    fn bitxor(self, rhs: Self) -> Self {
        // SAFETY: `Avx2Mask64x4` requires AVX2+FMA.
        unsafe { self.bitxor_avx2(rhs) }
    }
}

impl Not for Avx2Mask64x4 {
    type Output = Self;

    #[inline(always)]
    fn not(self) -> Self {
        // SAFETY: `Avx2Mask64x4` requires AVX2+FMA.
        unsafe { self.not_avx2() }
    }
}

impl BranchlessMask for Avx2Mask64x4 {
    #[inline(always)]
    fn all(self) -> bool {
        // SAFETY: `Avx2Mask64x4` requires AVX2+FMA.
        unsafe { self.all_avx2() }
    }

    #[inline(always)]
    fn any(self) -> bool {
        // SAFETY: `Avx2Mask64x4` requires AVX2+FMA.
        unsafe { self.any_avx2() }
    }
}

/// 4-lane `f64` vector backed by an AVX2+FMA `__m256d` register.
#[derive(Clone, Copy)]
pub struct Avx2F64x4(pub(crate) __m256d);

impl Avx2F64x4 {
    /// Compile-time lane count (`4`).
    #[allow(dead_code)]
    pub const LANES: usize = 4;

    const RAW_LANES: usize = 4;

    /// Broadcast `value` across all four lanes.
    #[inline(always)]
    #[must_use]
    pub fn splat(value: f64) -> Self {
        // SAFETY: `Avx2F64x4` requires AVX2+FMA.
        unsafe { Self::raw_splat(value) }
    }

    /// Construct a 4-lane `f64` vector from four scalar lanes.
    #[allow(dead_code)]
    #[inline(always)]
    #[must_use]
    pub fn new(a: f64, b: f64, c: f64, d: f64) -> Self {
        // SAFETY: `Avx2F64x4` requires AVX2+FMA.
        unsafe { Self::raw_new(a, b, c, d) }
    }

    /// Construct from a 4-element array.
    #[inline(always)]
    #[must_use]
    pub fn from_array(array: [f64; 4]) -> Self {
        // SAFETY: `Avx2F64x4` requires AVX2+FMA.
        unsafe { Self::raw_from_array(array) }
    }

    /// Extract all four lanes into an array.
    #[inline(always)]
    #[must_use]
    pub fn to_array(self) -> [f64; 4] {
        // SAFETY: `Avx2F64x4` requires AVX2+FMA.
        unsafe { self.raw_to_array() }
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn raw_splat(v: f64) -> Self {
        Self(_mm256_set1_pd(v))
    }

    #[allow(dead_code)]
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn raw_new(a: f64, b: f64, c: f64, d: f64) -> Self {
        Self(_mm256_set_pd(d, c, b, a))
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn raw_from_array(a: [f64; 4]) -> Self {
        // SAFETY: `a` holds 4 contiguous `f64` values.
        unsafe { Self(_mm256_loadu_pd(a.as_ptr())) }
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn raw_to_array(self) -> [f64; 4] {
        let mut out = [0.0_f64; 4];

        // SAFETY: `out` holds 4 contiguous `f64` slots.
        unsafe { _mm256_storeu_pd(out.as_mut_ptr(), self.0) };

        out
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn raw_add(self, rhs: Self) -> Self {
        Self(_mm256_add_pd(self.0, rhs.0))
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn raw_sub(self, rhs: Self) -> Self {
        Self(_mm256_sub_pd(self.0, rhs.0))
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn raw_mul(self, rhs: Self) -> Self {
        Self(_mm256_mul_pd(self.0, rhs.0))
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn raw_div(self, rhs: Self) -> Self {
        Self(_mm256_div_pd(self.0, rhs.0))
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn raw_fmadd(self, b: Self, c: Self) -> Self {
        Self(_mm256_fmadd_pd(self.0, b.0, c.0))
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn raw_sqrt(self) -> Self {
        Self(_mm256_sqrt_pd(self.0))
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn raw_neg(self) -> Self {
        Self(_mm256_xor_pd(self.0, _mm256_set1_pd(-0.0)))
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn raw_abs(self) -> Self {
        Self(_mm256_andnot_pd(_mm256_set1_pd(-0.0), self.0))
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn raw_copysign(self, sign: Self) -> Self {
        let sm = _mm256_set1_pd(-0.0);
        Self(_mm256_or_pd(
            _mm256_andnot_pd(sm, self.0),
            _mm256_and_pd(sm, sign.0),
        ))
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn raw_round_nearest(self) -> Self {
        Self(_mm256_round_pd::<
            { _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC },
        >(self.0))
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn raw_exp2_int(k: Self) -> Self {
        let shifted = _mm256_add_pd(k.0, _mm256_set1_pd(4_503_599_627_371_519.0));
        let bits = _mm256_slli_epi64::<52>(_mm256_castpd_si256(shifted));

        Self(_mm256_castsi256_pd(bits))
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn raw_frexp_sqrt2(self) -> (Self, Self) {
        let bits = _mm256_castpd_si256(self.0);
        let e_bits = _mm256_or_si256(
            _mm256_srli_epi64::<52>(bits),
            _mm256_set1_epi64x(0x4330_0000_0000_0000_u64 as i64),
        );
        let mut ef = _mm256_sub_pd(
            _mm256_castsi256_pd(e_bits),
            _mm256_set1_pd(4_503_599_627_371_519.0),
        );
        let m_bits = _mm256_or_si256(
            _mm256_and_si256(bits, _mm256_set1_epi64x(0x000f_ffff_ffff_ffff)),
            _mm256_set1_epi64x(0x3ff0_0000_0000_0000),
        );
        let mut m = _mm256_castsi256_pd(m_bits);
        let gt = _mm256_cmp_pd::<_CMP_GT_OQ>(m, _mm256_set1_pd(core::f64::consts::SQRT_2));

        m = _mm256_blendv_pd(m, _mm256_mul_pd(m, _mm256_set1_pd(0.5)), gt);
        ef = _mm256_blendv_pd(ef, _mm256_add_pd(ef, _mm256_set1_pd(1.0)), gt);

        (Self(ef), Self(m))
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn raw_sin_cos_quadrant(k: Self, s: Self, c: Self) -> (Self, Self) {
        let q = _mm256_and_si256(
            _mm256_castpd_si256(_mm256_add_pd(k.0, _mm256_set1_pd(6_755_399_441_055_744.0))),
            _mm256_set1_epi64x(3),
        );
        let one = _mm256_set1_epi64x(1);
        let two = _mm256_set1_epi64x(2);
        let swap = _mm256_castsi256_pd(_mm256_cmpeq_epi64(_mm256_and_si256(q, one), one));
        let sin_base = _mm256_blendv_pd(s.0, c.0, swap);
        let cos_base = _mm256_blendv_pd(c.0, s.0, swap);
        let sin_sign = _mm256_castsi256_pd(_mm256_slli_epi64::<62>(_mm256_and_si256(q, two)));
        let cos_sign = _mm256_castsi256_pd(_mm256_slli_epi64::<62>(_mm256_and_si256(
            _mm256_add_epi64(q, one),
            two,
        )));

        (
            Self(_mm256_xor_pd(sin_base, sin_sign)),
            Self(_mm256_xor_pd(cos_base, cos_sign)),
        )
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn raw_cmplt(self, rhs: Self) -> __m256d {
        _mm256_cmp_pd::<_CMP_LT_OQ>(self.0, rhs.0)
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn raw_cmple(self, rhs: Self) -> __m256d {
        _mm256_cmp_pd::<_CMP_LE_OQ>(self.0, rhs.0)
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn raw_cmpgt(self, rhs: Self) -> __m256d {
        _mm256_cmp_pd::<_CMP_GT_OQ>(self.0, rhs.0)
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn raw_cmpge(self, rhs: Self) -> __m256d {
        _mm256_cmp_pd::<_CMP_GE_OQ>(self.0, rhs.0)
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn raw_cmpeq(self, rhs: Self) -> __m256d {
        _mm256_cmp_pd::<_CMP_EQ_OQ>(self.0, rhs.0)
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn raw_mask_and(a: __m256d, b: __m256d) -> __m256d {
        _mm256_and_pd(a, b)
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn raw_mask_all(m: __m256d) -> bool {
        _mm256_movemask_pd(m) == 0b1111
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn raw_select(m: __m256d, if_true: Self, if_false: Self) -> Self {
        Self(_mm256_blendv_pd(if_false.0, if_true.0, m))
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn raw_min(self, rhs: Self) -> Self {
        let zero = _mm256_setzero_pd();
        let a_lt_b = _mm256_cmp_pd::<_CMP_LT_OQ>(self.0, rhs.0);
        let b_nan = _mm256_cmp_pd::<_CMP_UNORD_Q>(rhs.0, rhs.0);
        let both_zero = _mm256_and_pd(
            _mm256_cmp_pd::<_CMP_EQ_OQ>(self.0, zero),
            _mm256_cmp_pd::<_CMP_EQ_OQ>(rhs.0, zero),
        );
        let res = _mm256_blendv_pd(rhs.0, self.0, _mm256_or_pd(a_lt_b, b_nan));

        Self(_mm256_blendv_pd(
            res,
            _mm256_or_pd(self.0, rhs.0),
            both_zero,
        ))
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn raw_max(self, rhs: Self) -> Self {
        let zero = _mm256_setzero_pd();
        let a_gt_b = _mm256_cmp_pd::<_CMP_GT_OQ>(self.0, rhs.0);
        let b_nan = _mm256_cmp_pd::<_CMP_UNORD_Q>(rhs.0, rhs.0);
        let both_zero = _mm256_and_pd(
            _mm256_cmp_pd::<_CMP_EQ_OQ>(self.0, zero),
            _mm256_cmp_pd::<_CMP_EQ_OQ>(rhs.0, zero),
        );
        let res = _mm256_blendv_pd(rhs.0, self.0, _mm256_or_pd(a_gt_b, b_nan));

        Self(_mm256_blendv_pd(
            res,
            _mm256_and_pd(self.0, rhs.0),
            both_zero,
        ))
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn raw_reduce_sum(self) -> f64 {
        let a = self.raw_to_array();
        (a[0] + a[1]) + (a[2] + a[3])
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn raw_reduce_min(self) -> f64 {
        let a = self.raw_to_array();
        min_num_f64(min_num_f64(a[0], a[1]), min_num_f64(a[2], a[3]))
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn raw_reduce_max(self) -> f64 {
        let a = self.raw_to_array();
        max_num_f64(max_num_f64(a[0], a[1]), max_num_f64(a[2], a[3]))
    }
}

impl_lane_elem_f64!(Avx2F64x4, #[target_feature(enable = "avx2,fma")]);

impl Default for Avx2F64x4 {
    #[inline(always)]
    fn default() -> Self {
        Self::splat(0.0)
    }
}

impl fmt::Debug for Avx2F64x4 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("F64x4").field(&self.to_array()).finish()
    }
}

impl PartialEq for Avx2F64x4 {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.to_array() == other.to_array()
    }
}

impl Add for Avx2F64x4 {
    type Output = Self;

    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        // SAFETY: `Avx2F64x4` requires AVX2+FMA.
        unsafe { self.raw_add(rhs) }
    }
}

impl Sub for Avx2F64x4 {
    type Output = Self;

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        // SAFETY: `Avx2F64x4` requires AVX2+FMA.
        unsafe { self.raw_sub(rhs) }
    }
}

impl Mul for Avx2F64x4 {
    type Output = Self;

    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        // SAFETY: `Avx2F64x4` requires AVX2+FMA.
        unsafe { self.raw_mul(rhs) }
    }
}

impl Div for Avx2F64x4 {
    type Output = Self;

    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        // SAFETY: `Avx2F64x4` requires AVX2+FMA.
        unsafe { self.raw_div(rhs) }
    }
}

impl Neg for Avx2F64x4 {
    type Output = Self;

    #[inline(always)]
    fn neg(self) -> Self {
        // SAFETY: `Avx2F64x4` requires AVX2+FMA.
        unsafe { self.raw_neg() }
    }
}

impl BranchlessReal for Avx2F64x4 {
    type Mask = Avx2Mask64x4;

    #[inline(always)]
    fn constant_like(self, x: f64) -> Self {
        Self::splat(x)
    }

    #[inline(always)]
    fn mul_add(self, a: Self, b: Self) -> Self {
        // SAFETY: `Avx2F64x4` requires AVX2+FMA.
        unsafe { self.raw_fmadd(a, b) }
    }

    #[inline(always)]
    fn lt(self, rhs: Self) -> Avx2Mask64x4 {
        // SAFETY: `Avx2F64x4` requires AVX2+FMA.
        unsafe { Avx2Mask64x4(self.raw_cmplt(rhs)) }
    }

    #[inline(always)]
    fn le(self, rhs: Self) -> Avx2Mask64x4 {
        // SAFETY: `Avx2F64x4` requires AVX2+FMA.
        unsafe { Avx2Mask64x4(self.raw_cmple(rhs)) }
    }

    #[inline(always)]
    fn gt(self, rhs: Self) -> Avx2Mask64x4 {
        // SAFETY: `Avx2F64x4` requires AVX2+FMA.
        unsafe { Avx2Mask64x4(self.raw_cmpgt(rhs)) }
    }

    #[inline(always)]
    fn ge(self, rhs: Self) -> Avx2Mask64x4 {
        // SAFETY: `Avx2F64x4` requires AVX2+FMA.
        unsafe { Avx2Mask64x4(self.raw_cmpge(rhs)) }
    }

    #[inline(always)]
    fn select(mask: Avx2Mask64x4, if_true: Self, if_false: Self) -> Self {
        // SAFETY: `Avx2F64x4` requires AVX2+FMA.
        unsafe { Self::raw_select(mask.0, if_true, if_false) }
    }

    #[inline(always)]
    fn abs(self) -> Self {
        // SAFETY: `Avx2F64x4` requires AVX2+FMA.
        unsafe { self.raw_abs() }
    }

    #[inline(always)]
    fn min(self, rhs: Self) -> Self {
        // SAFETY: `Avx2F64x4` requires AVX2+FMA.
        unsafe { self.raw_min(rhs) }
    }

    #[inline(always)]
    fn max(self, rhs: Self) -> Self {
        // SAFETY: `Avx2F64x4` requires AVX2+FMA.
        unsafe { self.raw_max(rhs) }
    }

    #[inline(always)]
    fn sqrt(self) -> Self {
        // SAFETY: `Avx2F64x4` requires AVX2+FMA.
        unsafe { self.raw_sqrt() }
    }

    #[inline(always)]
    fn recip(self) -> Self {
        // SAFETY: `Avx2F64x4` requires AVX2+FMA.
        unsafe { Self::raw_splat(1.0).raw_div(self) }
    }

    #[inline]
    fn exp(self) -> Self {
        // SAFETY: `Avx2F64x4` requires AVX2+FMA.
        unsafe { self.lane_exp() }
    }

    #[inline]
    fn exp_m1(self) -> Self {
        // SAFETY: `Avx2F64x4` requires AVX2+FMA.
        unsafe { self.lane_exp_m1() }
    }

    #[inline]
    fn exp_expm1(self) -> (Self, Self) {
        // SAFETY: `Avx2F64x4` requires AVX2+FMA.
        unsafe { self.lane_exp_expm1() }
    }

    #[inline]
    fn ln(self) -> Self {
        // SAFETY: `Avx2F64x4` requires AVX2+FMA.
        unsafe { self.lane_ln() }
    }

    #[inline]
    fn ln_1p(self) -> Self {
        // SAFETY: `Avx2F64x4` requires AVX2+FMA.
        unsafe { self.lane_ln_1p() }
    }

    #[inline]
    fn tanh(self) -> Self {
        // SAFETY: `Avx2F64x4` requires AVX2+FMA.
        unsafe { self.lane_tanh() }
    }

    #[inline]
    fn tanh_sech2(self) -> (Self, Self) {
        // SAFETY: `Avx2F64x4` requires AVX2+FMA.
        unsafe { self.lane_tanh_sech2() }
    }

    #[inline]
    fn sin_cos(self) -> (Self, Self) {
        // SAFETY: `Avx2F64x4` requires AVX2+FMA.
        unsafe { self.lane_sin_cos() }
    }

    #[inline]
    fn limexp(self, x_max: f64) -> Self {
        // SAFETY: `Avx2F64x4` requires AVX2+FMA.
        unsafe { self.lane_limexp_with_deriv(x_max).0 }
    }

    #[inline]
    fn limexp_with_deriv(self, x_max: f64) -> (Self, Self) {
        // SAFETY: `Avx2F64x4` requires AVX2+FMA.
        unsafe { self.lane_limexp_with_deriv(x_max) }
    }

    #[inline]
    fn va_limexp_with_deriv(self, x_max: f64) -> (Self, Self) {
        // SAFETY: `Avx2F64x4` requires AVX2+FMA.
        unsafe { self.lane_va_limexp_with_deriv(x_max) }
    }

    #[inline]
    fn softplus(self) -> Self {
        // SAFETY: `Avx2F64x4` requires AVX2+FMA.
        unsafe { self.lane_softplus_sigmoid().0 }
    }

    #[inline]
    fn sigmoid(self) -> Self {
        // SAFETY: `Avx2F64x4` requires AVX2+FMA.
        unsafe { self.lane_softplus_sigmoid().1 }
    }

    #[inline]
    fn softplus_sigmoid(self) -> (Self, Self) {
        // SAFETY: `Avx2F64x4` requires AVX2+FMA.
        unsafe { self.lane_softplus_sigmoid() }
    }

    #[inline]
    fn smooth_abs(self, eps: f64) -> Self {
        // SAFETY: `Avx2F64x4` requires AVX2+FMA.
        unsafe { self.lane_smooth_abs(eps) }
    }

    #[inline]
    fn smooth_abs_vec(self, eps: Self) -> Self {
        // SAFETY: `Avx2F64x4` requires AVX2+FMA.
        unsafe { self.lane_smooth_abs_vec(eps) }
    }
}

impl FixedWidthSimd for Avx2F64x4 {
    const LANES: usize = 4;
    type Scalar = f64;
    type Array = [f64; 4];

    #[inline(always)]
    fn from_array(array: [f64; 4]) -> Self {
        Self::from_array(array)
    }

    #[inline(always)]
    fn to_array(self) -> [f64; 4] {
        Self::to_array(self)
    }
}

impl SimdVector for Avx2F64x4 {
    type Scalar = f64;

    #[inline(always)]
    fn lanes() -> usize {
        4
    }

    #[inline(always)]
    fn splat(value: f64) -> Self {
        Self::splat(value)
    }

    #[inline(always)]
    fn load_unaligned(src: &[f64]) -> Self {
        assert!(
            src.len() >= 4,
            "load_unaligned requires at least 4 elements, got {}",
            src.len()
        );

        // SAFETY: Checked `src.len() >= 4`; `Avx2F64x4` requires AVX2+FMA.
        unsafe { Self(_mm256_loadu_pd(src.as_ptr())) }
    }

    #[inline(always)]
    fn store_unaligned(self, dst: &mut [f64]) {
        assert!(
            dst.len() >= 4,
            "store_unaligned requires at least 4 elements, got {}",
            dst.len()
        );

        // SAFETY: Checked `dst.len() >= 4`; `Avx2F64x4` requires AVX2+FMA.
        unsafe { _mm256_storeu_pd(dst.as_mut_ptr(), self.0) }
    }

    #[inline]
    fn load_masked(src: &[f64], active_lanes: usize, fill: f64) -> Self {
        let n = active_lanes.min(4).min(src.len());
        let mut buf = [fill; 4];
        buf[..n].copy_from_slice(&src[..n]);

        Self::from_array(buf)
    }

    #[inline]
    fn store_masked(self, dst: &mut [f64], active_lanes: usize) {
        let n = active_lanes.min(4).min(dst.len());
        let arr = self.to_array();
        dst[..n].copy_from_slice(&arr[..n]);
    }

    #[inline]
    fn reduce_sum(self) -> f64 {
        // SAFETY: `Avx2F64x4` requires AVX2+FMA.
        unsafe { self.raw_reduce_sum() }
    }

    #[inline]
    fn reduce_min(self) -> f64 {
        // SAFETY: `Avx2F64x4` requires AVX2+FMA.
        unsafe { self.raw_reduce_min() }
    }

    #[inline]
    fn reduce_max(self) -> f64 {
        // SAFETY: `Avx2F64x4` requires AVX2+FMA.
        unsafe { self.raw_reduce_max() }
    }
}

/// 8-lane `f32` mask backed by an AVX2 `__m256` vector.
#[derive(Clone, Copy)]
pub struct Avx2Mask32x8(pub(crate) __m256);

impl Avx2Mask32x8 {
    #[allow(dead_code)]
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn from_array_avx2(lanes: [bool; 8]) -> Self {
        let raw = lanes.map(|b| if b { -1_i32 } else { 0_i32 });

        // SAFETY: `raw` holds 8 `i32` words.
        unsafe {
            Self(_mm256_castsi256_ps(_mm256_loadu_si256(
                raw.as_ptr().cast::<__m256i>(),
            )))
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn to_array_avx2(self) -> [bool; 8] {
        let bits = _mm256_movemask_ps(self.0);
        core::array::from_fn(|i| ((bits >> i) & 1) != 0)
    }

    /// Construct a lane mask from a boolean array.
    #[allow(dead_code)]
    #[inline]
    #[must_use]
    pub fn from_array(lanes: [bool; 8]) -> Self {
        // SAFETY: `Avx2Mask32x8` requires AVX2+FMA.
        unsafe { Self::from_array_avx2(lanes) }
    }

    /// Extract lane booleans into a fixed-size array.
    #[inline]
    #[must_use]
    pub fn to_array(self) -> [bool; 8] {
        // SAFETY: `Avx2Mask32x8` requires AVX2+FMA.
        unsafe { self.to_array_avx2() }
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn bitand_avx2(self, rhs: Self) -> Self {
        Self(_mm256_and_ps(self.0, rhs.0))
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn bitor_avx2(self, rhs: Self) -> Self {
        Self(_mm256_or_ps(self.0, rhs.0))
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn bitxor_avx2(self, rhs: Self) -> Self {
        Self(_mm256_xor_ps(self.0, rhs.0))
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn not_avx2(self) -> Self {
        let all_ones = _mm256_castsi256_ps(_mm256_set1_epi32(-1));
        Self(_mm256_xor_ps(self.0, all_ones))
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn all_avx2(self) -> bool {
        _mm256_movemask_ps(self.0) == 0xFF
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn any_avx2(self) -> bool {
        _mm256_movemask_ps(self.0) != 0
    }
}

impl fmt::Debug for Avx2Mask32x8 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Mask32x8").field(&self.to_array()).finish()
    }
}

impl PartialEq for Avx2Mask32x8 {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.to_array() == other.to_array()
    }
}

impl Eq for Avx2Mask32x8 {}

impl BitAnd for Avx2Mask32x8 {
    type Output = Self;

    #[inline(always)]
    fn bitand(self, rhs: Self) -> Self {
        // SAFETY: `Avx2Mask32x8` requires AVX2+FMA.
        unsafe { self.bitand_avx2(rhs) }
    }
}

impl BitOr for Avx2Mask32x8 {
    type Output = Self;

    #[inline(always)]
    fn bitor(self, rhs: Self) -> Self {
        // SAFETY: `Avx2Mask32x8` requires AVX2+FMA.
        unsafe { self.bitor_avx2(rhs) }
    }
}

impl BitXor for Avx2Mask32x8 {
    type Output = Self;

    #[inline(always)]
    fn bitxor(self, rhs: Self) -> Self {
        // SAFETY: `Avx2Mask32x8` requires AVX2+FMA.
        unsafe { self.bitxor_avx2(rhs) }
    }
}

impl Not for Avx2Mask32x8 {
    type Output = Self;

    #[inline(always)]
    fn not(self) -> Self {
        // SAFETY: `Avx2Mask32x8` requires AVX2+FMA.
        unsafe { self.not_avx2() }
    }
}

impl BranchlessMask for Avx2Mask32x8 {
    #[inline(always)]
    fn all(self) -> bool {
        // SAFETY: `Avx2Mask32x8` requires AVX2+FMA.
        unsafe { self.all_avx2() }
    }

    #[inline(always)]
    fn any(self) -> bool {
        // SAFETY: `Avx2Mask32x8` requires AVX2+FMA.
        unsafe { self.any_avx2() }
    }
}

/// 8-lane `f32` vector backed by an AVX2+FMA `__m256` register.
#[derive(Clone, Copy)]
pub struct Avx2F32x8(pub(crate) __m256);

impl Avx2F32x8 {
    /// Compile-time lane count (`8`).
    #[allow(dead_code)]
    pub const LANES: usize = 8;

    const RAW_LANES: usize = 8;

    /// Broadcast `value` across all eight lanes.
    #[inline(always)]
    #[must_use]
    pub fn splat(value: f32) -> Self {
        // SAFETY: `Avx2F32x8` requires AVX2+FMA.
        unsafe { Self::raw_splat(value) }
    }

    /// Construct from an 8-element array.
    #[inline(always)]
    #[must_use]
    pub fn from_array(array: [f32; 8]) -> Self {
        // SAFETY: `Avx2F32x8` requires AVX2+FMA.
        unsafe { Self::raw_from_array(array) }
    }

    /// Extract all eight lanes into an array.
    #[inline(always)]
    #[must_use]
    pub fn to_array(self) -> [f32; 8] {
        // SAFETY: `Avx2F32x8` requires AVX2+FMA.
        unsafe { self.raw_to_array() }
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn raw_splat(v: f32) -> Self {
        Self(_mm256_set1_ps(v))
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn raw_from_array(a: [f32; 8]) -> Self {
        // SAFETY: `a` holds 8 contiguous `f32` values.
        unsafe { Self(_mm256_loadu_ps(a.as_ptr())) }
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn raw_to_array(self) -> [f32; 8] {
        let mut out = [0.0_f32; 8];

        // SAFETY: `out` holds 8 contiguous `f32` slots.
        unsafe { _mm256_storeu_ps(out.as_mut_ptr(), self.0) };

        out
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn raw_add(self, rhs: Self) -> Self {
        Self(_mm256_add_ps(self.0, rhs.0))
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn raw_sub(self, rhs: Self) -> Self {
        Self(_mm256_sub_ps(self.0, rhs.0))
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn raw_mul(self, rhs: Self) -> Self {
        Self(_mm256_mul_ps(self.0, rhs.0))
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn raw_div(self, rhs: Self) -> Self {
        Self(_mm256_div_ps(self.0, rhs.0))
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn raw_fmadd(self, b: Self, c: Self) -> Self {
        Self(_mm256_fmadd_ps(self.0, b.0, c.0))
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn raw_sqrt(self) -> Self {
        Self(_mm256_sqrt_ps(self.0))
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn raw_neg(self) -> Self {
        Self(_mm256_xor_ps(self.0, _mm256_set1_ps(-0.0)))
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn raw_abs(self) -> Self {
        Self(_mm256_andnot_ps(_mm256_set1_ps(-0.0), self.0))
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn raw_copysign(self, sign: Self) -> Self {
        let sm = _mm256_set1_ps(-0.0);
        Self(_mm256_or_ps(
            _mm256_andnot_ps(sm, self.0),
            _mm256_and_ps(sm, sign.0),
        ))
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn raw_round_nearest(self) -> Self {
        Self(_mm256_round_ps::<
            { _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC },
        >(self.0))
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn raw_exp2_int(k: Self) -> Self {
        let shifted = _mm256_add_ps(k.0, _mm256_set1_ps(8_388_735.0));
        let bits = _mm256_slli_epi32::<23>(_mm256_castps_si256(shifted));

        Self(_mm256_castsi256_ps(bits))
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn raw_frexp_sqrt2(self) -> (Self, Self) {
        let bits = _mm256_castps_si256(self.0);
        let e_bits = _mm256_or_si256(
            _mm256_srli_epi32::<23>(bits),
            _mm256_set1_epi32(0x4b00_0000),
        );
        let mut ef = _mm256_sub_ps(_mm256_castsi256_ps(e_bits), _mm256_set1_ps(8_388_735.0));
        let m_bits = _mm256_or_si256(
            _mm256_and_si256(bits, _mm256_set1_epi32(0x007f_ffff)),
            _mm256_set1_epi32(0x3f80_0000),
        );
        let mut m = _mm256_castsi256_ps(m_bits);
        let gt = _mm256_cmp_ps::<_CMP_GT_OQ>(m, _mm256_set1_ps(core::f32::consts::SQRT_2));

        m = _mm256_blendv_ps(m, _mm256_mul_ps(m, _mm256_set1_ps(0.5)), gt);
        ef = _mm256_blendv_ps(ef, _mm256_add_ps(ef, _mm256_set1_ps(1.0)), gt);

        (Self(ef), Self(m))
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn raw_sin_cos_quadrant(k: Self, s: Self, c: Self) -> (Self, Self) {
        let q = _mm256_and_si256(
            _mm256_castps_si256(_mm256_add_ps(k.0, _mm256_set1_ps(12_582_912.0))),
            _mm256_set1_epi32(3),
        );
        let one = _mm256_set1_epi32(1);
        let two = _mm256_set1_epi32(2);
        let swap = _mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(q, one), one));
        let sin_base = _mm256_blendv_ps(s.0, c.0, swap);
        let cos_base = _mm256_blendv_ps(c.0, s.0, swap);
        let sin_sign = _mm256_castsi256_ps(_mm256_slli_epi32::<30>(_mm256_and_si256(q, two)));
        let cos_sign = _mm256_castsi256_ps(_mm256_slli_epi32::<30>(_mm256_and_si256(
            _mm256_add_epi32(q, one),
            two,
        )));

        (
            Self(_mm256_xor_ps(sin_base, sin_sign)),
            Self(_mm256_xor_ps(cos_base, cos_sign)),
        )
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn raw_cmplt(self, rhs: Self) -> __m256 {
        _mm256_cmp_ps::<_CMP_LT_OQ>(self.0, rhs.0)
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn raw_cmple(self, rhs: Self) -> __m256 {
        _mm256_cmp_ps::<_CMP_LE_OQ>(self.0, rhs.0)
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn raw_cmpgt(self, rhs: Self) -> __m256 {
        _mm256_cmp_ps::<_CMP_GT_OQ>(self.0, rhs.0)
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn raw_cmpge(self, rhs: Self) -> __m256 {
        _mm256_cmp_ps::<_CMP_GE_OQ>(self.0, rhs.0)
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn raw_cmpeq(self, rhs: Self) -> __m256 {
        _mm256_cmp_ps::<_CMP_EQ_OQ>(self.0, rhs.0)
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn raw_mask_and(a: __m256, b: __m256) -> __m256 {
        _mm256_and_ps(a, b)
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn raw_mask_all(m: __m256) -> bool {
        _mm256_movemask_ps(m) == 0xFF
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn raw_select(m: __m256, if_true: Self, if_false: Self) -> Self {
        Self(_mm256_blendv_ps(if_false.0, if_true.0, m))
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn raw_min(self, rhs: Self) -> Self {
        let zero = _mm256_setzero_ps();
        let a_lt_b = _mm256_cmp_ps::<_CMP_LT_OQ>(self.0, rhs.0);
        let b_nan = _mm256_cmp_ps::<_CMP_UNORD_Q>(rhs.0, rhs.0);
        let both_zero = _mm256_and_ps(
            _mm256_cmp_ps::<_CMP_EQ_OQ>(self.0, zero),
            _mm256_cmp_ps::<_CMP_EQ_OQ>(rhs.0, zero),
        );
        let res = _mm256_blendv_ps(rhs.0, self.0, _mm256_or_ps(a_lt_b, b_nan));

        Self(_mm256_blendv_ps(
            res,
            _mm256_or_ps(self.0, rhs.0),
            both_zero,
        ))
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn raw_max(self, rhs: Self) -> Self {
        let zero = _mm256_setzero_ps();
        let a_gt_b = _mm256_cmp_ps::<_CMP_GT_OQ>(self.0, rhs.0);
        let b_nan = _mm256_cmp_ps::<_CMP_UNORD_Q>(rhs.0, rhs.0);
        let both_zero = _mm256_and_ps(
            _mm256_cmp_ps::<_CMP_EQ_OQ>(self.0, zero),
            _mm256_cmp_ps::<_CMP_EQ_OQ>(rhs.0, zero),
        );
        let res = _mm256_blendv_ps(rhs.0, self.0, _mm256_or_ps(a_gt_b, b_nan));

        Self(_mm256_blendv_ps(
            res,
            _mm256_and_ps(self.0, rhs.0),
            both_zero,
        ))
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn raw_reduce_sum(self) -> f32 {
        let a = self.raw_to_array();
        ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]))
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn raw_reduce_min(self) -> f32 {
        let a = self.raw_to_array();
        let lo = min_num_f32(min_num_f32(a[0], a[1]), min_num_f32(a[2], a[3]));
        let hi = min_num_f32(min_num_f32(a[4], a[5]), min_num_f32(a[6], a[7]));

        min_num_f32(lo, hi)
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn raw_reduce_max(self) -> f32 {
        let a = self.raw_to_array();
        let lo = max_num_f32(max_num_f32(a[0], a[1]), max_num_f32(a[2], a[3]));
        let hi = max_num_f32(max_num_f32(a[4], a[5]), max_num_f32(a[6], a[7]));

        max_num_f32(lo, hi)
    }
}

impl_lane_elem_f32!(Avx2F32x8, #[target_feature(enable = "avx2,fma")]);

impl Default for Avx2F32x8 {
    #[inline(always)]
    fn default() -> Self {
        Self::splat(0.0)
    }
}

impl fmt::Debug for Avx2F32x8 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("F32x8").field(&self.to_array()).finish()
    }
}

impl PartialEq for Avx2F32x8 {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.to_array() == other.to_array()
    }
}

impl Add for Avx2F32x8 {
    type Output = Self;

    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        // SAFETY: `Avx2F32x8` requires AVX2+FMA.
        unsafe { self.raw_add(rhs) }
    }
}

impl Sub for Avx2F32x8 {
    type Output = Self;

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        // SAFETY: `Avx2F32x8` requires AVX2+FMA.
        unsafe { self.raw_sub(rhs) }
    }
}

impl Mul for Avx2F32x8 {
    type Output = Self;

    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        // SAFETY: `Avx2F32x8` requires AVX2+FMA.
        unsafe { self.raw_mul(rhs) }
    }
}

impl Div for Avx2F32x8 {
    type Output = Self;

    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        // SAFETY: `Avx2F32x8` requires AVX2+FMA.
        unsafe { self.raw_div(rhs) }
    }
}

impl Neg for Avx2F32x8 {
    type Output = Self;

    #[inline(always)]
    fn neg(self) -> Self {
        // SAFETY: `Avx2F32x8` requires AVX2+FMA.
        unsafe { self.raw_neg() }
    }
}

impl BranchlessReal for Avx2F32x8 {
    type Mask = Avx2Mask32x8;

    #[inline(always)]
    fn constant_like(self, x: f64) -> Self {
        Self::splat(x as f32)
    }

    #[inline(always)]
    fn mul_add(self, a: Self, b: Self) -> Self {
        // SAFETY: `Avx2F32x8` requires AVX2+FMA.
        unsafe { self.raw_fmadd(a, b) }
    }

    #[inline(always)]
    fn lt(self, rhs: Self) -> Avx2Mask32x8 {
        // SAFETY: `Avx2F32x8` requires AVX2+FMA.
        unsafe { Avx2Mask32x8(self.raw_cmplt(rhs)) }
    }

    #[inline(always)]
    fn le(self, rhs: Self) -> Avx2Mask32x8 {
        // SAFETY: `Avx2F32x8` requires AVX2+FMA.
        unsafe { Avx2Mask32x8(self.raw_cmple(rhs)) }
    }

    #[inline(always)]
    fn gt(self, rhs: Self) -> Avx2Mask32x8 {
        // SAFETY: `Avx2F32x8` requires AVX2+FMA.
        unsafe { Avx2Mask32x8(self.raw_cmpgt(rhs)) }
    }

    #[inline(always)]
    fn ge(self, rhs: Self) -> Avx2Mask32x8 {
        // SAFETY: `Avx2F32x8` requires AVX2+FMA.
        unsafe { Avx2Mask32x8(self.raw_cmpge(rhs)) }
    }

    #[inline(always)]
    fn select(mask: Avx2Mask32x8, if_true: Self, if_false: Self) -> Self {
        // SAFETY: `Avx2F32x8` requires AVX2+FMA.
        unsafe { Self::raw_select(mask.0, if_true, if_false) }
    }

    #[inline(always)]
    fn abs(self) -> Self {
        // SAFETY: `Avx2F32x8` requires AVX2+FMA.
        unsafe { self.raw_abs() }
    }

    #[inline(always)]
    fn min(self, rhs: Self) -> Self {
        // SAFETY: `Avx2F32x8` requires AVX2+FMA.
        unsafe { self.raw_min(rhs) }
    }

    #[inline(always)]
    fn max(self, rhs: Self) -> Self {
        // SAFETY: `Avx2F32x8` requires AVX2+FMA.
        unsafe { self.raw_max(rhs) }
    }

    #[inline(always)]
    fn sqrt(self) -> Self {
        // SAFETY: `Avx2F32x8` requires AVX2+FMA.
        unsafe { self.raw_sqrt() }
    }

    #[inline(always)]
    fn recip(self) -> Self {
        // SAFETY: `Avx2F32x8` requires AVX2+FMA.
        unsafe { Self::raw_splat(1.0).raw_div(self) }
    }

    #[inline]
    fn exp(self) -> Self {
        // SAFETY: `Avx2F32x8` requires AVX2+FMA.
        unsafe { self.lane_exp() }
    }

    #[inline]
    fn exp_m1(self) -> Self {
        // SAFETY: `Avx2F32x8` requires AVX2+FMA.
        unsafe { self.lane_exp_m1() }
    }

    #[inline]
    fn exp_expm1(self) -> (Self, Self) {
        // SAFETY: `Avx2F32x8` requires AVX2+FMA.
        unsafe { self.lane_exp_expm1() }
    }

    #[inline]
    fn ln(self) -> Self {
        // SAFETY: `Avx2F32x8` requires AVX2+FMA.
        unsafe { self.lane_ln() }
    }

    #[inline]
    fn ln_1p(self) -> Self {
        // SAFETY: `Avx2F32x8` requires AVX2+FMA.
        unsafe { self.lane_ln_1p() }
    }

    #[inline]
    fn tanh(self) -> Self {
        // SAFETY: `Avx2F32x8` requires AVX2+FMA.
        unsafe { self.lane_tanh() }
    }

    #[inline]
    fn tanh_sech2(self) -> (Self, Self) {
        // SAFETY: `Avx2F32x8` requires AVX2+FMA.
        unsafe { self.lane_tanh_sech2() }
    }

    #[inline]
    fn sin_cos(self) -> (Self, Self) {
        // SAFETY: `Avx2F32x8` requires AVX2+FMA.
        unsafe { self.lane_sin_cos() }
    }

    #[inline]
    fn limexp(self, x_max: f64) -> Self {
        // SAFETY: `Avx2F32x8` requires AVX2+FMA.
        unsafe { self.lane_limexp_with_deriv(x_max).0 }
    }

    #[inline]
    fn limexp_with_deriv(self, x_max: f64) -> (Self, Self) {
        // SAFETY: `Avx2F32x8` requires AVX2+FMA.
        unsafe { self.lane_limexp_with_deriv(x_max) }
    }

    #[inline]
    fn va_limexp_with_deriv(self, x_max: f64) -> (Self, Self) {
        // SAFETY: `Avx2F32x8` requires AVX2+FMA.
        unsafe { self.lane_va_limexp_with_deriv(x_max) }
    }

    #[inline]
    fn softplus(self) -> Self {
        // SAFETY: `Avx2F32x8` requires AVX2+FMA.
        unsafe { self.lane_softplus_sigmoid().0 }
    }

    #[inline]
    fn sigmoid(self) -> Self {
        // SAFETY: `Avx2F32x8` requires AVX2+FMA.
        unsafe { self.lane_softplus_sigmoid().1 }
    }

    #[inline]
    fn softplus_sigmoid(self) -> (Self, Self) {
        // SAFETY: `Avx2F32x8` requires AVX2+FMA.
        unsafe { self.lane_softplus_sigmoid() }
    }

    #[inline]
    fn smooth_abs(self, eps: f64) -> Self {
        // SAFETY: `Avx2F32x8` requires AVX2+FMA.
        unsafe { self.lane_smooth_abs(eps) }
    }

    #[inline]
    fn smooth_abs_vec(self, eps: Self) -> Self {
        // SAFETY: `Avx2F32x8` requires AVX2+FMA.
        unsafe { self.lane_smooth_abs_vec(eps) }
    }
}

impl FixedWidthSimd for Avx2F32x8 {
    const LANES: usize = 8;
    type Scalar = f32;
    type Array = [f32; 8];

    #[inline(always)]
    fn from_array(array: [f32; 8]) -> Self {
        Self::from_array(array)
    }

    #[inline(always)]
    fn to_array(self) -> [f32; 8] {
        Self::to_array(self)
    }
}

impl SimdVector for Avx2F32x8 {
    type Scalar = f32;

    #[inline(always)]
    fn lanes() -> usize {
        8
    }

    #[inline(always)]
    fn splat(value: f32) -> Self {
        Self::splat(value)
    }

    #[inline(always)]
    fn load_unaligned(src: &[f32]) -> Self {
        assert!(
            src.len() >= 8,
            "load_unaligned requires at least 8 elements, got {}",
            src.len()
        );

        // SAFETY: Checked `src.len() >= 8`; `Avx2F32x8` requires AVX2+FMA.
        unsafe { Self(_mm256_loadu_ps(src.as_ptr())) }
    }

    #[inline(always)]
    fn store_unaligned(self, dst: &mut [f32]) {
        assert!(
            dst.len() >= 8,
            "store_unaligned requires at least 8 elements, got {}",
            dst.len()
        );

        // SAFETY: Checked `dst.len() >= 8`; `Avx2F32x8` requires AVX2+FMA.
        unsafe { _mm256_storeu_ps(dst.as_mut_ptr(), self.0) }
    }

    #[inline]
    fn load_masked(src: &[f32], active_lanes: usize, fill: f32) -> Self {
        let n = active_lanes.min(8).min(src.len());
        let mut buf = [fill; 8];
        buf[..n].copy_from_slice(&src[..n]);

        Self::from_array(buf)
    }

    #[inline]
    fn store_masked(self, dst: &mut [f32], active_lanes: usize) {
        let n = active_lanes.min(8).min(dst.len());
        let arr = self.to_array();
        dst[..n].copy_from_slice(&arr[..n]);
    }

    #[inline]
    fn reduce_sum(self) -> f32 {
        // SAFETY: `Avx2F32x8` requires AVX2+FMA.
        unsafe { self.raw_reduce_sum() }
    }

    #[inline]
    fn reduce_min(self) -> f32 {
        // SAFETY: `Avx2F32x8` requires AVX2+FMA.
        unsafe { self.raw_reduce_min() }
    }

    #[inline]
    fn reduce_max(self) -> f32 {
        // SAFETY: `Avx2F32x8` requires AVX2+FMA.
        unsafe { self.raw_reduce_max() }
    }
}

// ============================================================================
// AVX-512F 512-bit Vectors (8 × f64, 16 × f32)
// ============================================================================

/// 8-lane `f64` mask backed by an AVX-512F `__mmask8` (`u8`).
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Avx512Mask64x8(pub(crate) __mmask8);

impl Avx512Mask64x8 {
    /// Construct a lane mask from a boolean array.
    #[allow(dead_code)]
    #[inline(always)]
    #[must_use]
    pub fn from_array(lanes: [bool; 8]) -> Self {
        let mut bits = 0_u8;

        for (i, &b) in lanes.iter().enumerate() {
            if b {
                bits |= 1_u8 << i;
            }
        }

        Self(bits)
    }

    /// Extract lane booleans into a fixed-size array.
    #[inline(always)]
    #[must_use]
    pub fn to_array(self) -> [bool; 8] {
        core::array::from_fn(|i| ((self.0 >> i) & 1) != 0)
    }
}

impl fmt::Debug for Avx512Mask64x8 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Mask64x8").field(&self.to_array()).finish()
    }
}

impl BitAnd for Avx512Mask64x8 {
    type Output = Self;

    #[inline(always)]
    fn bitand(self, rhs: Self) -> Self {
        Self(self.0 & rhs.0)
    }
}

impl BitOr for Avx512Mask64x8 {
    type Output = Self;

    #[inline(always)]
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

impl BitXor for Avx512Mask64x8 {
    type Output = Self;

    #[inline(always)]
    fn bitxor(self, rhs: Self) -> Self {
        Self(self.0 ^ rhs.0)
    }
}

impl Not for Avx512Mask64x8 {
    type Output = Self;

    #[inline(always)]
    fn not(self) -> Self {
        Self(!self.0)
    }
}

impl BranchlessMask for Avx512Mask64x8 {
    #[inline(always)]
    fn all(self) -> bool {
        self.0 == 0xFF
    }

    #[inline(always)]
    fn any(self) -> bool {
        self.0 != 0
    }
}

/// 8-lane `f64` vector backed by an AVX-512F `__m512d` register.
#[derive(Clone, Copy)]
pub struct Avx512F64x8(pub(crate) __m512d);

impl Avx512F64x8 {
    /// Compile-time lane count (`8`).
    #[allow(dead_code)]
    pub const LANES: usize = 8;

    const RAW_LANES: usize = 8;

    /// Broadcast `value` across all eight lanes.
    #[inline(always)]
    #[must_use]
    pub fn splat(value: f64) -> Self {
        // SAFETY: `Avx512F64x8` requires AVX-512F+AVX2+FMA.
        unsafe { Self::raw_splat(value) }
    }

    /// Combine two 4-lane `f64` halves into an 8-lane vector `[lo[0..4], hi[0..4]]`.
    #[allow(dead_code)]
    #[inline(always)]
    #[must_use]
    pub fn from_halves(lo: Avx2F64x4, hi: Avx2F64x4) -> Self {
        // SAFETY: `Avx512F64x8` requires AVX-512F+AVX2+FMA.
        unsafe { Self::raw_from_halves(lo, hi) }
    }

    /// Split an 8-lane `f64` vector into its low and high 4-lane halves.
    #[allow(dead_code)]
    #[inline(always)]
    #[must_use]
    pub fn split(self) -> (Avx2F64x4, Avx2F64x4) {
        // SAFETY: `Avx512F64x8` requires AVX-512F+AVX2+FMA.
        unsafe { self.raw_split() }
    }

    /// Construct from an 8-element array.
    #[inline(always)]
    #[must_use]
    pub fn from_array(array: [f64; 8]) -> Self {
        // SAFETY: `Avx512F64x8` requires AVX-512F+AVX2+FMA.
        unsafe { Self::raw_from_array(array) }
    }

    /// Extract all eight lanes into an array.
    #[inline(always)]
    #[must_use]
    pub fn to_array(self) -> [f64; 8] {
        // SAFETY: `Avx512F64x8` requires AVX-512F+AVX2+FMA.
        unsafe { self.raw_to_array() }
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    #[inline]
    fn raw_splat(v: f64) -> Self {
        Self(_mm512_set1_pd(v))
    }

    #[allow(dead_code)]
    #[target_feature(enable = "avx512f,avx2,fma")]
    #[inline]
    fn raw_from_halves(lo: Avx2F64x4, hi: Avx2F64x4) -> Self {
        let base = _mm512_castpd256_pd512(lo.0);
        Self(_mm512_insertf64x4::<1>(base, hi.0))
    }

    #[allow(dead_code)]
    #[target_feature(enable = "avx512f,avx2,fma")]
    #[inline]
    fn raw_split(self) -> (Avx2F64x4, Avx2F64x4) {
        (
            Avx2F64x4(_mm512_castpd512_pd256(self.0)),
            Avx2F64x4(_mm512_extractf64x4_pd::<1>(self.0)),
        )
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    #[inline]
    fn raw_from_array(a: [f64; 8]) -> Self {
        // SAFETY: `a` holds 8 contiguous `f64` values.
        unsafe { Self(_mm512_loadu_pd(a.as_ptr())) }
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    #[inline]
    fn raw_to_array(self) -> [f64; 8] {
        let mut out = [0.0_f64; 8];

        // SAFETY: `out` holds 8 contiguous `f64` slots.
        unsafe { _mm512_storeu_pd(out.as_mut_ptr(), self.0) };

        out
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    #[inline]
    fn raw_add(self, rhs: Self) -> Self {
        Self(_mm512_add_pd(self.0, rhs.0))
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    #[inline]
    fn raw_sub(self, rhs: Self) -> Self {
        Self(_mm512_sub_pd(self.0, rhs.0))
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    #[inline]
    fn raw_mul(self, rhs: Self) -> Self {
        Self(_mm512_mul_pd(self.0, rhs.0))
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    #[inline]
    fn raw_div(self, rhs: Self) -> Self {
        Self(_mm512_div_pd(self.0, rhs.0))
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    #[inline]
    fn raw_fmadd(self, b: Self, c: Self) -> Self {
        Self(_mm512_fmadd_pd(self.0, b.0, c.0))
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    #[inline]
    fn raw_sqrt(self) -> Self {
        Self(_mm512_sqrt_pd(self.0))
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    #[inline]
    fn raw_neg(self) -> Self {
        let sign = _mm512_set1_epi64((1_u64 << 63) as i64);
        Self(_mm512_castsi512_pd(_mm512_xor_si512(
            _mm512_castpd_si512(self.0),
            sign,
        )))
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    #[inline]
    fn raw_abs(self) -> Self {
        let mask = _mm512_set1_epi64((!(1_u64 << 63)) as i64);
        Self(_mm512_castsi512_pd(_mm512_and_si512(
            _mm512_castpd_si512(self.0),
            mask,
        )))
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    #[inline]
    fn raw_copysign(self, sign: Self) -> Self {
        let sm = _mm512_set1_epi64((1_u64 << 63) as i64);
        Self(_mm512_castsi512_pd(_mm512_ternarylogic_epi64::<0xD8>(
            _mm512_castpd_si512(self.0),
            _mm512_castpd_si512(sign.0),
            sm,
        )))
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    #[inline]
    fn raw_round_nearest(self) -> Self {
        Self(_mm512_roundscale_pd::<0x08>(self.0))
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    #[inline]
    fn raw_exp2_int(k: Self) -> Self {
        Self(_mm512_scalef_pd(_mm512_set1_pd(1.0), k.0))
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    #[inline]
    fn raw_frexp_sqrt2(self) -> (Self, Self) {
        let mut ef = _mm512_getexp_pd(self.0);
        let mut m = _mm512_getmant_pd::<_MM_MANT_NORM_1_2, _MM_MANT_SIGN_ZERO>(self.0);
        let gt = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(m, _mm512_set1_pd(core::f64::consts::SQRT_2));

        m = _mm512_mask_mul_pd(m, gt, m, _mm512_set1_pd(0.5));
        ef = _mm512_mask_add_pd(ef, gt, ef, _mm512_set1_pd(1.0));

        (Self(ef), Self(m))
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    #[inline]
    fn raw_sin_cos_quadrant(k: Self, s: Self, c: Self) -> (Self, Self) {
        let q = _mm512_and_si512(
            _mm512_castpd_si512(_mm512_add_pd(k.0, _mm512_set1_pd(6_755_399_441_055_744.0))),
            _mm512_set1_epi64(3),
        );
        let one = _mm512_set1_epi64(1);
        let two = _mm512_set1_epi64(2);
        let swap = _mm512_cmpeq_epi64_mask(_mm512_and_si512(q, one), one);
        let sin_base = _mm512_mask_mov_pd(s.0, swap, c.0);
        let cos_base = _mm512_mask_mov_pd(c.0, swap, s.0);
        let sin_sign = _mm512_slli_epi64::<62>(_mm512_and_si512(q, two));
        let cos_sign = _mm512_slli_epi64::<62>(_mm512_and_si512(_mm512_add_epi64(q, one), two));

        (
            Self(_mm512_castsi512_pd(_mm512_xor_si512(
                _mm512_castpd_si512(sin_base),
                sin_sign,
            ))),
            Self(_mm512_castsi512_pd(_mm512_xor_si512(
                _mm512_castpd_si512(cos_base),
                cos_sign,
            ))),
        )
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    #[inline]
    fn raw_cmplt(self, rhs: Self) -> __mmask8 {
        _mm512_cmp_pd_mask::<_CMP_LT_OQ>(self.0, rhs.0)
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    #[inline]
    fn raw_cmple(self, rhs: Self) -> __mmask8 {
        _mm512_cmp_pd_mask::<_CMP_LE_OQ>(self.0, rhs.0)
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    #[inline]
    fn raw_cmpgt(self, rhs: Self) -> __mmask8 {
        _mm512_cmp_pd_mask::<_CMP_GT_OQ>(self.0, rhs.0)
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    #[inline]
    fn raw_cmpge(self, rhs: Self) -> __mmask8 {
        _mm512_cmp_pd_mask::<_CMP_GE_OQ>(self.0, rhs.0)
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    #[inline]
    fn raw_cmpeq(self, rhs: Self) -> __mmask8 {
        _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(self.0, rhs.0)
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    #[inline]
    fn raw_mask_and(a: __mmask8, b: __mmask8) -> __mmask8 {
        a & b
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    #[inline]
    fn raw_mask_all(m: __mmask8) -> bool {
        m == 0xFF
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    #[inline]
    fn raw_select(m: __mmask8, if_true: Self, if_false: Self) -> Self {
        Self(_mm512_mask_blend_pd(m, if_false.0, if_true.0))
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    #[inline]
    fn raw_min(self, rhs: Self) -> Self {
        let zero = _mm512_setzero_pd();
        let a_lt_b = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(self.0, rhs.0);
        let b_nan = _mm512_cmp_pd_mask::<_CMP_UNORD_Q>(rhs.0, rhs.0);
        let both_zero = _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(self.0, zero)
            & _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(rhs.0, zero);
        let res = _mm512_mask_blend_pd(a_lt_b | b_nan, rhs.0, self.0);
        let neg_zero_or = _mm512_castsi512_pd(_mm512_or_si512(
            _mm512_castpd_si512(self.0),
            _mm512_castpd_si512(rhs.0),
        ));

        Self(_mm512_mask_blend_pd(both_zero, res, neg_zero_or))
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    #[inline]
    fn raw_max(self, rhs: Self) -> Self {
        let zero = _mm512_setzero_pd();
        let a_gt_b = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(self.0, rhs.0);
        let b_nan = _mm512_cmp_pd_mask::<_CMP_UNORD_Q>(rhs.0, rhs.0);
        let both_zero = _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(self.0, zero)
            & _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(rhs.0, zero);
        let res = _mm512_mask_blend_pd(a_gt_b | b_nan, rhs.0, self.0);
        let pos_zero_and = _mm512_castsi512_pd(_mm512_and_si512(
            _mm512_castpd_si512(self.0),
            _mm512_castpd_si512(rhs.0),
        ));

        Self(_mm512_mask_blend_pd(both_zero, res, pos_zero_and))
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    #[inline]
    fn raw_reduce_sum(self) -> f64 {
        let a = self.raw_to_array();
        ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]))
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    #[inline]
    fn raw_reduce_min(self) -> f64 {
        let a = self.raw_to_array();
        let lo = min_num_f64(min_num_f64(a[0], a[1]), min_num_f64(a[2], a[3]));
        let hi = min_num_f64(min_num_f64(a[4], a[5]), min_num_f64(a[6], a[7]));

        min_num_f64(lo, hi)
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    #[inline]
    fn raw_reduce_max(self) -> f64 {
        let a = self.raw_to_array();
        let lo = max_num_f64(max_num_f64(a[0], a[1]), max_num_f64(a[2], a[3]));
        let hi = max_num_f64(max_num_f64(a[4], a[5]), max_num_f64(a[6], a[7]));

        max_num_f64(lo, hi)
    }
}

impl_lane_elem_f64!(Avx512F64x8, #[target_feature(enable = "avx512f,avx2,fma")]);

impl Default for Avx512F64x8 {
    #[inline(always)]
    fn default() -> Self {
        Self::splat(0.0)
    }
}

impl fmt::Debug for Avx512F64x8 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("F64x8").field(&self.to_array()).finish()
    }
}

impl PartialEq for Avx512F64x8 {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.to_array() == other.to_array()
    }
}

impl Add for Avx512F64x8 {
    type Output = Self;

    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        // SAFETY: `Avx512F64x8` requires AVX-512F+AVX2+FMA.
        unsafe { self.raw_add(rhs) }
    }
}

impl Sub for Avx512F64x8 {
    type Output = Self;

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        // SAFETY: `Avx512F64x8` requires AVX-512F+AVX2+FMA.
        unsafe { self.raw_sub(rhs) }
    }
}

impl Mul for Avx512F64x8 {
    type Output = Self;

    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        // SAFETY: `Avx512F64x8` requires AVX-512F+AVX2+FMA.
        unsafe { self.raw_mul(rhs) }
    }
}

impl Div for Avx512F64x8 {
    type Output = Self;

    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        // SAFETY: `Avx512F64x8` requires AVX-512F+AVX2+FMA.
        unsafe { self.raw_div(rhs) }
    }
}

impl Neg for Avx512F64x8 {
    type Output = Self;

    #[inline(always)]
    fn neg(self) -> Self {
        // SAFETY: `Avx512F64x8` requires AVX-512F+AVX2+FMA.
        unsafe { self.raw_neg() }
    }
}

impl BranchlessReal for Avx512F64x8 {
    type Mask = Avx512Mask64x8;

    #[inline(always)]
    fn constant_like(self, x: f64) -> Self {
        Self::splat(x)
    }

    #[inline(always)]
    fn mul_add(self, a: Self, b: Self) -> Self {
        // SAFETY: `Avx512F64x8` requires AVX-512F+AVX2+FMA.
        unsafe { self.raw_fmadd(a, b) }
    }

    #[inline(always)]
    fn lt(self, rhs: Self) -> Avx512Mask64x8 {
        // SAFETY: `Avx512F64x8` requires AVX-512F+AVX2+FMA.
        unsafe { Avx512Mask64x8(self.raw_cmplt(rhs)) }
    }

    #[inline(always)]
    fn le(self, rhs: Self) -> Avx512Mask64x8 {
        // SAFETY: `Avx512F64x8` requires AVX-512F+AVX2+FMA.
        unsafe { Avx512Mask64x8(self.raw_cmple(rhs)) }
    }

    #[inline(always)]
    fn gt(self, rhs: Self) -> Avx512Mask64x8 {
        // SAFETY: `Avx512F64x8` requires AVX-512F+AVX2+FMA.
        unsafe { Avx512Mask64x8(self.raw_cmpgt(rhs)) }
    }

    #[inline(always)]
    fn ge(self, rhs: Self) -> Avx512Mask64x8 {
        // SAFETY: `Avx512F64x8` requires AVX-512F+AVX2+FMA.
        unsafe { Avx512Mask64x8(self.raw_cmpge(rhs)) }
    }

    #[inline(always)]
    fn select(mask: Avx512Mask64x8, if_true: Self, if_false: Self) -> Self {
        // SAFETY: `Avx512F64x8` requires AVX-512F+AVX2+FMA.
        unsafe { Self::raw_select(mask.0, if_true, if_false) }
    }

    #[inline(always)]
    fn abs(self) -> Self {
        // SAFETY: `Avx512F64x8` requires AVX-512F+AVX2+FMA.
        unsafe { self.raw_abs() }
    }

    #[inline(always)]
    fn min(self, rhs: Self) -> Self {
        // SAFETY: `Avx512F64x8` requires AVX-512F+AVX2+FMA.
        unsafe { self.raw_min(rhs) }
    }

    #[inline(always)]
    fn max(self, rhs: Self) -> Self {
        // SAFETY: `Avx512F64x8` requires AVX-512F+AVX2+FMA.
        unsafe { self.raw_max(rhs) }
    }

    #[inline(always)]
    fn sqrt(self) -> Self {
        // SAFETY: `Avx512F64x8` requires AVX-512F+AVX2+FMA.
        unsafe { self.raw_sqrt() }
    }

    #[inline(always)]
    fn recip(self) -> Self {
        // SAFETY: `Avx512F64x8` requires AVX-512F+AVX2+FMA.
        unsafe { Self::raw_splat(1.0).raw_div(self) }
    }

    #[inline]
    fn exp(self) -> Self {
        // SAFETY: `Avx512F64x8` requires AVX-512F+AVX2+FMA.
        unsafe { self.lane_exp() }
    }

    #[inline]
    fn exp_m1(self) -> Self {
        // SAFETY: `Avx512F64x8` requires AVX-512F+AVX2+FMA.
        unsafe { self.lane_exp_m1() }
    }

    #[inline]
    fn exp_expm1(self) -> (Self, Self) {
        // SAFETY: `Avx512F64x8` requires AVX-512F+AVX2+FMA.
        unsafe { self.lane_exp_expm1() }
    }

    #[inline]
    fn ln(self) -> Self {
        // SAFETY: `Avx512F64x8` requires AVX-512F+AVX2+FMA.
        unsafe { self.lane_ln() }
    }

    #[inline]
    fn ln_1p(self) -> Self {
        // SAFETY: `Avx512F64x8` requires AVX-512F+AVX2+FMA.
        unsafe { self.lane_ln_1p() }
    }

    #[inline]
    fn tanh(self) -> Self {
        // SAFETY: `Avx512F64x8` requires AVX-512F+AVX2+FMA.
        unsafe { self.lane_tanh() }
    }

    #[inline]
    fn tanh_sech2(self) -> (Self, Self) {
        // SAFETY: `Avx512F64x8` requires AVX-512F+AVX2+FMA.
        unsafe { self.lane_tanh_sech2() }
    }

    #[inline]
    fn sin_cos(self) -> (Self, Self) {
        // SAFETY: `Avx512F64x8` requires AVX-512F+AVX2+FMA.
        unsafe { self.lane_sin_cos() }
    }

    #[inline]
    fn limexp(self, x_max: f64) -> Self {
        // SAFETY: `Avx512F64x8` requires AVX-512F+AVX2+FMA.
        unsafe { self.lane_limexp_with_deriv(x_max).0 }
    }

    #[inline]
    fn limexp_with_deriv(self, x_max: f64) -> (Self, Self) {
        // SAFETY: `Avx512F64x8` requires AVX-512F+AVX2+FMA.
        unsafe { self.lane_limexp_with_deriv(x_max) }
    }

    #[inline]
    fn va_limexp_with_deriv(self, x_max: f64) -> (Self, Self) {
        // SAFETY: `Avx512F64x8` requires AVX-512F+AVX2+FMA.
        unsafe { self.lane_va_limexp_with_deriv(x_max) }
    }

    #[inline]
    fn softplus(self) -> Self {
        // SAFETY: `Avx512F64x8` requires AVX-512F+AVX2+FMA.
        unsafe { self.lane_softplus_sigmoid().0 }
    }

    #[inline]
    fn sigmoid(self) -> Self {
        // SAFETY: `Avx512F64x8` requires AVX-512F+AVX2+FMA.
        unsafe { self.lane_softplus_sigmoid().1 }
    }

    #[inline]
    fn softplus_sigmoid(self) -> (Self, Self) {
        // SAFETY: `Avx512F64x8` requires AVX-512F+AVX2+FMA.
        unsafe { self.lane_softplus_sigmoid() }
    }

    #[inline]
    fn smooth_abs(self, eps: f64) -> Self {
        // SAFETY: `Avx512F64x8` requires AVX-512F+AVX2+FMA.
        unsafe { self.lane_smooth_abs(eps) }
    }

    #[inline]
    fn smooth_abs_vec(self, eps: Self) -> Self {
        // SAFETY: `Avx512F64x8` requires AVX-512F+AVX2+FMA.
        unsafe { self.lane_smooth_abs_vec(eps) }
    }
}

impl FixedWidthSimd for Avx512F64x8 {
    const LANES: usize = 8;
    type Scalar = f64;
    type Array = [f64; 8];

    #[inline(always)]
    fn from_array(array: [f64; 8]) -> Self {
        Self::from_array(array)
    }

    #[inline(always)]
    fn to_array(self) -> [f64; 8] {
        Self::to_array(self)
    }
}

impl SimdVector for Avx512F64x8 {
    type Scalar = f64;

    #[inline(always)]
    fn lanes() -> usize {
        8
    }

    #[inline(always)]
    fn splat(value: f64) -> Self {
        Self::splat(value)
    }

    #[inline(always)]
    fn load_unaligned(src: &[f64]) -> Self {
        assert!(
            src.len() >= 8,
            "load_unaligned requires at least 8 elements, got {}",
            src.len()
        );

        // SAFETY: Checked `src.len() >= 8`; `Avx512F64x8` requires AVX-512F+AVX2+FMA.
        unsafe { Self(_mm512_loadu_pd(src.as_ptr())) }
    }

    #[inline(always)]
    fn store_unaligned(self, dst: &mut [f64]) {
        assert!(
            dst.len() >= 8,
            "store_unaligned requires at least 8 elements, got {}",
            dst.len()
        );

        // SAFETY: Checked `dst.len() >= 8`; `Avx512F64x8` requires AVX-512F+AVX2+FMA.
        unsafe { _mm512_storeu_pd(dst.as_mut_ptr(), self.0) }
    }

    #[inline]
    fn load_masked(src: &[f64], active_lanes: usize, fill: f64) -> Self {
        let n = active_lanes.min(8).min(src.len());
        let mut buf = [fill; 8];
        buf[..n].copy_from_slice(&src[..n]);

        Self::from_array(buf)
    }

    #[inline]
    fn store_masked(self, dst: &mut [f64], active_lanes: usize) {
        let n = active_lanes.min(8).min(dst.len());
        let arr = self.to_array();
        dst[..n].copy_from_slice(&arr[..n]);
    }

    #[inline]
    fn reduce_sum(self) -> f64 {
        // SAFETY: `Avx512F64x8` requires AVX-512F+AVX2+FMA.
        unsafe { self.raw_reduce_sum() }
    }

    #[inline]
    fn reduce_min(self) -> f64 {
        // SAFETY: `Avx512F64x8` requires AVX-512F+AVX2+FMA.
        unsafe { self.raw_reduce_min() }
    }

    #[inline]
    fn reduce_max(self) -> f64 {
        // SAFETY: `Avx512F64x8` requires AVX-512F+AVX2+FMA.
        unsafe { self.raw_reduce_max() }
    }
}

/// 16-lane `f32` mask backed by an AVX-512F `__mmask16` (`u16`).
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Avx512Mask32x16(pub(crate) __mmask16);

impl Avx512Mask32x16 {
    /// Construct a lane mask from a boolean array.
    #[allow(dead_code)]
    #[inline(always)]
    #[must_use]
    pub fn from_array(lanes: [bool; 16]) -> Self {
        let mut bits = 0_u16;

        for (i, &b) in lanes.iter().enumerate() {
            if b {
                bits |= 1_u16 << i;
            }
        }

        Self(bits)
    }

    /// Extract lane booleans into a fixed-size array.
    #[inline(always)]
    #[must_use]
    pub fn to_array(self) -> [bool; 16] {
        core::array::from_fn(|i| ((self.0 >> i) & 1) != 0)
    }
}

impl fmt::Debug for Avx512Mask32x16 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Mask32x16").field(&self.to_array()).finish()
    }
}

impl BitAnd for Avx512Mask32x16 {
    type Output = Self;

    #[inline(always)]
    fn bitand(self, rhs: Self) -> Self {
        Self(self.0 & rhs.0)
    }
}

impl BitOr for Avx512Mask32x16 {
    type Output = Self;

    #[inline(always)]
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

impl BitXor for Avx512Mask32x16 {
    type Output = Self;

    #[inline(always)]
    fn bitxor(self, rhs: Self) -> Self {
        Self(self.0 ^ rhs.0)
    }
}

impl Not for Avx512Mask32x16 {
    type Output = Self;

    #[inline(always)]
    fn not(self) -> Self {
        Self(!self.0)
    }
}

impl BranchlessMask for Avx512Mask32x16 {
    #[inline(always)]
    fn all(self) -> bool {
        self.0 == 0xFFFF
    }

    #[inline(always)]
    fn any(self) -> bool {
        self.0 != 0
    }
}

/// 16-lane `f32` vector backed by an AVX-512F `__m512` register.
#[derive(Clone, Copy)]
pub struct Avx512F32x16(pub(crate) __m512);

impl Avx512F32x16 {
    /// Compile-time lane count (`16`).
    #[allow(dead_code)]
    pub const LANES: usize = 16;

    const RAW_LANES: usize = 16;

    /// Broadcast `value` across all sixteen lanes.
    #[inline(always)]
    #[must_use]
    pub fn splat(value: f32) -> Self {
        // SAFETY: `Avx512F32x16` requires AVX-512F+AVX2+FMA.
        unsafe { Self::raw_splat(value) }
    }

    /// Construct from a 16-element array.
    #[inline(always)]
    #[must_use]
    pub fn from_array(array: [f32; 16]) -> Self {
        // SAFETY: `Avx512F32x16` requires AVX-512F+AVX2+FMA.
        unsafe { Self::raw_from_array(array) }
    }

    /// Extract all sixteen lanes into an array.
    #[inline(always)]
    #[must_use]
    pub fn to_array(self) -> [f32; 16] {
        // SAFETY: `Avx512F32x16` requires AVX-512F+AVX2+FMA.
        unsafe { self.raw_to_array() }
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    #[inline]
    fn raw_splat(v: f32) -> Self {
        Self(_mm512_set1_ps(v))
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    #[inline]
    fn raw_from_array(a: [f32; 16]) -> Self {
        // SAFETY: `a` holds 16 contiguous `f32` values.
        unsafe { Self(_mm512_loadu_ps(a.as_ptr())) }
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    #[inline]
    fn raw_to_array(self) -> [f32; 16] {
        let mut out = [0.0_f32; 16];

        // SAFETY: `out` holds 16 contiguous `f32` slots.
        unsafe { _mm512_storeu_ps(out.as_mut_ptr(), self.0) };

        out
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    #[inline]
    fn raw_add(self, rhs: Self) -> Self {
        Self(_mm512_add_ps(self.0, rhs.0))
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    #[inline]
    fn raw_sub(self, rhs: Self) -> Self {
        Self(_mm512_sub_ps(self.0, rhs.0))
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    #[inline]
    fn raw_mul(self, rhs: Self) -> Self {
        Self(_mm512_mul_ps(self.0, rhs.0))
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    #[inline]
    fn raw_div(self, rhs: Self) -> Self {
        Self(_mm512_div_ps(self.0, rhs.0))
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    #[inline]
    fn raw_fmadd(self, b: Self, c: Self) -> Self {
        Self(_mm512_fmadd_ps(self.0, b.0, c.0))
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    #[inline]
    fn raw_sqrt(self) -> Self {
        Self(_mm512_sqrt_ps(self.0))
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    #[inline]
    fn raw_neg(self) -> Self {
        let sign = _mm512_set1_epi32((1_u32 << 31) as i32);
        Self(_mm512_castsi512_ps(_mm512_xor_si512(
            _mm512_castps_si512(self.0),
            sign,
        )))
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    #[inline]
    fn raw_abs(self) -> Self {
        let mask = _mm512_set1_epi32((!(1_u32 << 31)) as i32);
        Self(_mm512_castsi512_ps(_mm512_and_si512(
            _mm512_castps_si512(self.0),
            mask,
        )))
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    #[inline]
    fn raw_copysign(self, sign: Self) -> Self {
        let sm = _mm512_set1_epi32((1_u32 << 31) as i32);
        Self(_mm512_castsi512_ps(_mm512_ternarylogic_epi32::<0xD8>(
            _mm512_castps_si512(self.0),
            _mm512_castps_si512(sign.0),
            sm,
        )))
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    #[inline]
    fn raw_round_nearest(self) -> Self {
        Self(_mm512_roundscale_ps::<0x08>(self.0))
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    #[inline]
    fn raw_exp2_int(k: Self) -> Self {
        Self(_mm512_scalef_ps(_mm512_set1_ps(1.0), k.0))
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    #[inline]
    fn raw_frexp_sqrt2(self) -> (Self, Self) {
        let mut ef = _mm512_getexp_ps(self.0);
        let mut m = _mm512_getmant_ps::<_MM_MANT_NORM_1_2, _MM_MANT_SIGN_ZERO>(self.0);
        let gt = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(m, _mm512_set1_ps(core::f32::consts::SQRT_2));

        m = _mm512_mask_mul_ps(m, gt, m, _mm512_set1_ps(0.5));
        ef = _mm512_mask_add_ps(ef, gt, ef, _mm512_set1_ps(1.0));

        (Self(ef), Self(m))
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    #[inline]
    fn raw_sin_cos_quadrant(k: Self, s: Self, c: Self) -> (Self, Self) {
        let q = _mm512_and_si512(
            _mm512_castps_si512(_mm512_add_ps(k.0, _mm512_set1_ps(12_582_912.0))),
            _mm512_set1_epi32(3),
        );
        let one = _mm512_set1_epi32(1);
        let two = _mm512_set1_epi32(2);
        let swap = _mm512_cmpeq_epi32_mask(_mm512_and_si512(q, one), one);
        let sin_base = _mm512_mask_mov_ps(s.0, swap, c.0);
        let cos_base = _mm512_mask_mov_ps(c.0, swap, s.0);
        let sin_sign = _mm512_slli_epi32::<30>(_mm512_and_si512(q, two));
        let cos_sign = _mm512_slli_epi32::<30>(_mm512_and_si512(_mm512_add_epi32(q, one), two));

        (
            Self(_mm512_castsi512_ps(_mm512_xor_si512(
                _mm512_castps_si512(sin_base),
                sin_sign,
            ))),
            Self(_mm512_castsi512_ps(_mm512_xor_si512(
                _mm512_castps_si512(cos_base),
                cos_sign,
            ))),
        )
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    #[inline]
    fn raw_cmplt(self, rhs: Self) -> __mmask16 {
        _mm512_cmp_ps_mask::<_CMP_LT_OQ>(self.0, rhs.0)
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    #[inline]
    fn raw_cmple(self, rhs: Self) -> __mmask16 {
        _mm512_cmp_ps_mask::<_CMP_LE_OQ>(self.0, rhs.0)
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    #[inline]
    fn raw_cmpgt(self, rhs: Self) -> __mmask16 {
        _mm512_cmp_ps_mask::<_CMP_GT_OQ>(self.0, rhs.0)
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    #[inline]
    fn raw_cmpge(self, rhs: Self) -> __mmask16 {
        _mm512_cmp_ps_mask::<_CMP_GE_OQ>(self.0, rhs.0)
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    #[inline]
    fn raw_cmpeq(self, rhs: Self) -> __mmask16 {
        _mm512_cmp_ps_mask::<_CMP_EQ_OQ>(self.0, rhs.0)
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    #[inline]
    fn raw_mask_and(a: __mmask16, b: __mmask16) -> __mmask16 {
        a & b
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    #[inline]
    fn raw_mask_all(m: __mmask16) -> bool {
        m == 0xFFFF
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    #[inline]
    fn raw_select(m: __mmask16, if_true: Self, if_false: Self) -> Self {
        Self(_mm512_mask_blend_ps(m, if_false.0, if_true.0))
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    #[inline]
    fn raw_min(self, rhs: Self) -> Self {
        let zero = _mm512_setzero_ps();
        let a_lt_b = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(self.0, rhs.0);
        let b_nan = _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(rhs.0, rhs.0);
        let both_zero = _mm512_cmp_ps_mask::<_CMP_EQ_OQ>(self.0, zero)
            & _mm512_cmp_ps_mask::<_CMP_EQ_OQ>(rhs.0, zero);
        let res = _mm512_mask_blend_ps(a_lt_b | b_nan, rhs.0, self.0);
        let neg_zero_or = _mm512_castsi512_ps(_mm512_or_si512(
            _mm512_castps_si512(self.0),
            _mm512_castps_si512(rhs.0),
        ));

        Self(_mm512_mask_blend_ps(both_zero, res, neg_zero_or))
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    #[inline]
    fn raw_max(self, rhs: Self) -> Self {
        let zero = _mm512_setzero_ps();
        let a_gt_b = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(self.0, rhs.0);
        let b_nan = _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(rhs.0, rhs.0);
        let both_zero = _mm512_cmp_ps_mask::<_CMP_EQ_OQ>(self.0, zero)
            & _mm512_cmp_ps_mask::<_CMP_EQ_OQ>(rhs.0, zero);
        let res = _mm512_mask_blend_ps(a_gt_b | b_nan, rhs.0, self.0);
        let pos_zero_and = _mm512_castsi512_ps(_mm512_and_si512(
            _mm512_castps_si512(self.0),
            _mm512_castps_si512(rhs.0),
        ));

        Self(_mm512_mask_blend_ps(both_zero, res, pos_zero_and))
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    #[inline]
    fn raw_reduce_sum(self) -> f32 {
        let a = self.raw_to_array();
        let lo = ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]));
        let hi = ((a[8] + a[9]) + (a[10] + a[11])) + ((a[12] + a[13]) + (a[14] + a[15]));

        lo + hi
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    #[inline]
    fn raw_reduce_min(self) -> f32 {
        let a = self.raw_to_array();
        let mut acc = a[0];

        for &v in &a[1..] {
            acc = min_num_f32(acc, v);
        }

        acc
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    #[inline]
    fn raw_reduce_max(self) -> f32 {
        let a = self.raw_to_array();
        let mut acc = a[0];

        for &v in &a[1..] {
            acc = max_num_f32(acc, v);
        }

        acc
    }
}

impl_lane_elem_f32!(Avx512F32x16, #[target_feature(enable = "avx512f,avx2,fma")]);

impl Default for Avx512F32x16 {
    #[inline(always)]
    fn default() -> Self {
        Self::splat(0.0)
    }
}

impl fmt::Debug for Avx512F32x16 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("F32x16").field(&self.to_array()).finish()
    }
}

impl PartialEq for Avx512F32x16 {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.to_array() == other.to_array()
    }
}

impl Add for Avx512F32x16 {
    type Output = Self;

    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        // SAFETY: `Avx512F32x16` requires AVX-512F+AVX2+FMA.
        unsafe { self.raw_add(rhs) }
    }
}

impl Sub for Avx512F32x16 {
    type Output = Self;

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        // SAFETY: `Avx512F32x16` requires AVX-512F+AVX2+FMA.
        unsafe { self.raw_sub(rhs) }
    }
}

impl Mul for Avx512F32x16 {
    type Output = Self;

    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        // SAFETY: `Avx512F32x16` requires AVX-512F+AVX2+FMA.
        unsafe { self.raw_mul(rhs) }
    }
}

impl Div for Avx512F32x16 {
    type Output = Self;

    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        // SAFETY: `Avx512F32x16` requires AVX-512F+AVX2+FMA.
        unsafe { self.raw_div(rhs) }
    }
}

impl Neg for Avx512F32x16 {
    type Output = Self;

    #[inline(always)]
    fn neg(self) -> Self {
        // SAFETY: `Avx512F32x16` requires AVX-512F+AVX2+FMA.
        unsafe { self.raw_neg() }
    }
}

impl BranchlessReal for Avx512F32x16 {
    type Mask = Avx512Mask32x16;

    #[inline(always)]
    fn constant_like(self, x: f64) -> Self {
        Self::splat(x as f32)
    }

    #[inline(always)]
    fn mul_add(self, a: Self, b: Self) -> Self {
        // SAFETY: `Avx512F32x16` requires AVX-512F+AVX2+FMA.
        unsafe { self.raw_fmadd(a, b) }
    }

    #[inline(always)]
    fn lt(self, rhs: Self) -> Avx512Mask32x16 {
        // SAFETY: `Avx512F32x16` requires AVX-512F+AVX2+FMA.
        unsafe { Avx512Mask32x16(self.raw_cmplt(rhs)) }
    }

    #[inline(always)]
    fn le(self, rhs: Self) -> Avx512Mask32x16 {
        // SAFETY: `Avx512F32x16` requires AVX-512F+AVX2+FMA.
        unsafe { Avx512Mask32x16(self.raw_cmple(rhs)) }
    }

    #[inline(always)]
    fn gt(self, rhs: Self) -> Avx512Mask32x16 {
        // SAFETY: `Avx512F32x16` requires AVX-512F+AVX2+FMA.
        unsafe { Avx512Mask32x16(self.raw_cmpgt(rhs)) }
    }

    #[inline(always)]
    fn ge(self, rhs: Self) -> Avx512Mask32x16 {
        // SAFETY: `Avx512F32x16` requires AVX-512F+AVX2+FMA.
        unsafe { Avx512Mask32x16(self.raw_cmpge(rhs)) }
    }

    #[inline(always)]
    fn select(mask: Avx512Mask32x16, if_true: Self, if_false: Self) -> Self {
        // SAFETY: `Avx512F32x16` requires AVX-512F+AVX2+FMA.
        unsafe { Self::raw_select(mask.0, if_true, if_false) }
    }

    #[inline(always)]
    fn abs(self) -> Self {
        // SAFETY: `Avx512F32x16` requires AVX-512F+AVX2+FMA.
        unsafe { self.raw_abs() }
    }

    #[inline(always)]
    fn min(self, rhs: Self) -> Self {
        // SAFETY: `Avx512F32x16` requires AVX-512F+AVX2+FMA.
        unsafe { self.raw_min(rhs) }
    }

    #[inline(always)]
    fn max(self, rhs: Self) -> Self {
        // SAFETY: `Avx512F32x16` requires AVX-512F+AVX2+FMA.
        unsafe { self.raw_max(rhs) }
    }

    #[inline(always)]
    fn sqrt(self) -> Self {
        // SAFETY: `Avx512F32x16` requires AVX-512F+AVX2+FMA.
        unsafe { self.raw_sqrt() }
    }

    #[inline(always)]
    fn recip(self) -> Self {
        // SAFETY: `Avx512F32x16` requires AVX-512F+AVX2+FMA.
        unsafe { Self::raw_splat(1.0).raw_div(self) }
    }

    #[inline]
    fn exp(self) -> Self {
        // SAFETY: `Avx512F32x16` requires AVX-512F+AVX2+FMA.
        unsafe { self.lane_exp() }
    }

    #[inline]
    fn exp_m1(self) -> Self {
        // SAFETY: `Avx512F32x16` requires AVX-512F+AVX2+FMA.
        unsafe { self.lane_exp_m1() }
    }

    #[inline]
    fn exp_expm1(self) -> (Self, Self) {
        // SAFETY: `Avx512F32x16` requires AVX-512F+AVX2+FMA.
        unsafe { self.lane_exp_expm1() }
    }

    #[inline]
    fn ln(self) -> Self {
        // SAFETY: `Avx512F32x16` requires AVX-512F+AVX2+FMA.
        unsafe { self.lane_ln() }
    }

    #[inline]
    fn ln_1p(self) -> Self {
        // SAFETY: `Avx512F32x16` requires AVX-512F+AVX2+FMA.
        unsafe { self.lane_ln_1p() }
    }

    #[inline]
    fn tanh(self) -> Self {
        // SAFETY: `Avx512F32x16` requires AVX-512F+AVX2+FMA.
        unsafe { self.lane_tanh() }
    }

    #[inline]
    fn tanh_sech2(self) -> (Self, Self) {
        // SAFETY: `Avx512F32x16` requires AVX-512F+AVX2+FMA.
        unsafe { self.lane_tanh_sech2() }
    }

    #[inline]
    fn sin_cos(self) -> (Self, Self) {
        // SAFETY: `Avx512F32x16` requires AVX-512F+AVX2+FMA.
        unsafe { self.lane_sin_cos() }
    }

    #[inline]
    fn limexp(self, x_max: f64) -> Self {
        // SAFETY: `Avx512F32x16` requires AVX-512F+AVX2+FMA.
        unsafe { self.lane_limexp_with_deriv(x_max).0 }
    }

    #[inline]
    fn limexp_with_deriv(self, x_max: f64) -> (Self, Self) {
        // SAFETY: `Avx512F32x16` requires AVX-512F+AVX2+FMA.
        unsafe { self.lane_limexp_with_deriv(x_max) }
    }

    #[inline]
    fn va_limexp_with_deriv(self, x_max: f64) -> (Self, Self) {
        // SAFETY: `Avx512F32x16` requires AVX-512F+AVX2+FMA.
        unsafe { self.lane_va_limexp_with_deriv(x_max) }
    }

    #[inline]
    fn softplus(self) -> Self {
        // SAFETY: `Avx512F32x16` requires AVX-512F+AVX2+FMA.
        unsafe { self.lane_softplus_sigmoid().0 }
    }

    #[inline]
    fn sigmoid(self) -> Self {
        // SAFETY: `Avx512F32x16` requires AVX-512F+AVX2+FMA.
        unsafe { self.lane_softplus_sigmoid().1 }
    }

    #[inline]
    fn softplus_sigmoid(self) -> (Self, Self) {
        // SAFETY: `Avx512F32x16` requires AVX-512F+AVX2+FMA.
        unsafe { self.lane_softplus_sigmoid() }
    }

    #[inline]
    fn smooth_abs(self, eps: f64) -> Self {
        // SAFETY: `Avx512F32x16` requires AVX-512F+AVX2+FMA.
        unsafe { self.lane_smooth_abs(eps) }
    }

    #[inline]
    fn smooth_abs_vec(self, eps: Self) -> Self {
        // SAFETY: `Avx512F32x16` requires AVX-512F+AVX2+FMA.
        unsafe { self.lane_smooth_abs_vec(eps) }
    }
}

impl FixedWidthSimd for Avx512F32x16 {
    const LANES: usize = 16;
    type Scalar = f32;
    type Array = [f32; 16];

    #[inline(always)]
    fn from_array(array: [f32; 16]) -> Self {
        Self::from_array(array)
    }

    #[inline(always)]
    fn to_array(self) -> [f32; 16] {
        Self::to_array(self)
    }
}

impl SimdVector for Avx512F32x16 {
    type Scalar = f32;

    #[inline(always)]
    fn lanes() -> usize {
        16
    }

    #[inline(always)]
    fn splat(value: f32) -> Self {
        Self::splat(value)
    }

    #[inline(always)]
    fn load_unaligned(src: &[f32]) -> Self {
        assert!(
            src.len() >= 16,
            "load_unaligned requires at least 16 elements, got {}",
            src.len()
        );

        // SAFETY: Checked `src.len() >= 16`; `Avx512F32x16` requires AVX-512F+AVX2+FMA.
        unsafe { Self(_mm512_loadu_ps(src.as_ptr())) }
    }

    #[inline(always)]
    fn store_unaligned(self, dst: &mut [f32]) {
        assert!(
            dst.len() >= 16,
            "store_unaligned requires at least 16 elements, got {}",
            dst.len()
        );

        // SAFETY: Checked `dst.len() >= 16`; `Avx512F32x16` requires AVX-512F+AVX2+FMA.
        unsafe { _mm512_storeu_ps(dst.as_mut_ptr(), self.0) }
    }

    #[inline]
    fn load_masked(src: &[f32], active_lanes: usize, fill: f32) -> Self {
        let n = active_lanes.min(16).min(src.len());
        let mut buf = [fill; 16];
        buf[..n].copy_from_slice(&src[..n]);

        Self::from_array(buf)
    }

    #[inline]
    fn store_masked(self, dst: &mut [f32], active_lanes: usize) {
        let n = active_lanes.min(16).min(dst.len());
        let arr = self.to_array();
        dst[..n].copy_from_slice(&arr[..n]);
    }

    #[inline]
    fn reduce_sum(self) -> f32 {
        // SAFETY: `Avx512F32x16` requires AVX-512F+AVX2+FMA.
        unsafe { self.raw_reduce_sum() }
    }

    #[inline]
    fn reduce_min(self) -> f32 {
        // SAFETY: `Avx512F32x16` requires AVX-512F+AVX2+FMA.
        unsafe { self.raw_reduce_min() }
    }

    #[inline]
    fn reduce_max(self) -> f32 {
        // SAFETY: `Avx512F32x16` requires AVX-512F+AVX2+FMA.
        unsafe { self.raw_reduce_max() }
    }
}

// ============================================================================
// Public Type Aliases & Runtime Dispatchers for x86_64
// ============================================================================

pub use super::portable::{
    PortableF32x4 as F32x4, PortableF64x2 as F64x2, PortableMask32x4 as Mask32x4,
    PortableMask64x2 as Mask64x2,
};

#[cfg(all(target_feature = "avx2", target_feature = "fma"))]
pub use Avx2F32x8 as F32x8;
#[cfg(all(target_feature = "avx2", target_feature = "fma"))]
pub use Avx2F64x4 as F64x4;
#[cfg(all(target_feature = "avx2", target_feature = "fma"))]
pub use Avx2Mask32x8 as Mask32x8;
#[cfg(all(target_feature = "avx2", target_feature = "fma"))]
pub use Avx2Mask64x4 as Mask64x4;

#[cfg(not(all(target_feature = "avx2", target_feature = "fma")))]
pub use super::portable::{
    PortableF32x8 as F32x8, PortableF32x16 as F32x16, PortableF64x4 as F64x4,
    PortableF64x8 as F64x8, PortableMask32x8 as Mask32x8, PortableMask32x16 as Mask32x16,
    PortableMask64x4 as Mask64x4, PortableMask64x8 as Mask64x8,
};

#[cfg(all(
    target_feature = "avx512f",
    target_feature = "avx2",
    target_feature = "fma"
))]
pub use Avx512F32x16 as F32x16;
#[cfg(all(
    target_feature = "avx512f",
    target_feature = "avx2",
    target_feature = "fma"
))]
pub use Avx512F64x8 as F64x8;
#[cfg(all(
    target_feature = "avx512f",
    target_feature = "avx2",
    target_feature = "fma"
))]
pub use Avx512Mask32x16 as Mask32x16;
#[cfg(all(
    target_feature = "avx512f",
    target_feature = "avx2",
    target_feature = "fma"
))]
pub use Avx512Mask64x8 as Mask64x8;

#[cfg(all(
    target_feature = "avx2",
    target_feature = "fma",
    not(target_feature = "avx512f")
))]
impl_composite_lanes!(
    vec = F64x8,
    mask = Mask64x8,
    base = Avx2F64x4,
    base_mask = Avx2Mask64x4,
    scalar = f64,
    base_lanes = 4,
    parts = 2,
    total_lanes = 8,
    doc_vec = "8-lane `f64` SIMD vector backed by 2× AVX2+FMA `__m256d` registers.",
    doc_mask = "8-lane `f64` SIMD mask backed by 2× AVX2 `__m256d` registers.",
);

#[cfg(all(
    target_feature = "avx2",
    target_feature = "fma",
    not(target_feature = "avx512f")
))]
impl F64x8 {
    /// Combine two 4-lane `f64` halves into an 8-lane vector `[lo[0..4], hi[0..4]]`.
    #[inline(always)]
    #[must_use]
    pub fn from_halves(lo: F64x4, hi: F64x4) -> Self {
        Self([lo, hi])
    }

    /// Split an 8-lane `f64` vector into its low and high 4-lane halves.
    #[inline(always)]
    #[must_use]
    pub fn split(self) -> (F64x4, F64x4) {
        (self.0[0], self.0[1])
    }
}

#[cfg(all(
    target_feature = "avx2",
    target_feature = "fma",
    not(target_feature = "avx512f")
))]
impl_composite_lanes!(
    vec = F32x16,
    mask = Mask32x16,
    base = Avx2F32x8,
    base_mask = Avx2Mask32x8,
    scalar = f32,
    base_lanes = 8,
    parts = 2,
    total_lanes = 16,
    doc_vec = "16-lane `f32` SIMD vector backed by 2× AVX2+FMA `__m256` registers.",
    doc_mask = "16-lane `f32` SIMD mask backed by 2× AVX2 `__m256` registers.",
);

#[target_feature(enable = "avx512f,avx2,fma")]
unsafe fn run_avx512_f64<K: SimdKernel<f64>>(kernel: K) -> K::Output {
    kernel.run::<Avx512F64x8>()
}

#[target_feature(enable = "avx2,fma")]
unsafe fn run_avx2_f64<K: SimdKernel<f64>>(kernel: K) -> K::Output {
    kernel.run::<Avx2F64x4>()
}

#[target_feature(enable = "avx512f,avx2,fma")]
unsafe fn run_avx512_f32<K: SimdKernel<f32>>(kernel: K) -> K::Output {
    kernel.run::<Avx512F32x16>()
}

#[target_feature(enable = "avx2,fma")]
unsafe fn run_avx2_f32<K: SimdKernel<f32>>(kernel: K) -> K::Output {
    kernel.run::<Avx2F32x8>()
}

#[inline]
pub(super) fn dispatch_f64<K: SimdKernel<f64>>(kernel: K) -> K::Output {
    if crate::avx512::has_avx512f() {
        // SAFETY: `has_avx512f()` verified AVX-512F, AVX2, and FMA support.
        unsafe { run_avx512_f64(kernel) }
    } else if crate::x86_64::has_avx2_fma() {
        // SAFETY: `has_avx2_fma()` verified AVX2 and FMA support.
        unsafe { run_avx2_f64(kernel) }
    } else {
        kernel.run::<super::portable::PortableF64x4>()
    }
}

#[inline]
pub(super) fn dispatch_f32<K: SimdKernel<f32>>(kernel: K) -> K::Output {
    if crate::avx512::has_avx512f() {
        // SAFETY: `has_avx512f()` verified AVX-512F, AVX2, and FMA support.
        unsafe { run_avx512_f32(kernel) }
    } else if crate::x86_64::has_avx2_fma() {
        // SAFETY: `has_avx2_fma()` verified AVX2 and FMA support.
        unsafe { run_avx2_f32(kernel) }
    } else {
        kernel.run::<super::portable::PortableF32x8>()
    }
}

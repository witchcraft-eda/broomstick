//! `x86_64` AVX-512F + AVX-512DQ + AVX-512VL `f32` vectorized elementary kernels.
//!
//! Mirrors [`super::avx512_dq_vl_f64`] at 16 lanes per ZMM (64 lanes per 4-way loop),
//! using `_mm512_fpclass_ps_mask`, `_mm512_cvt_roundps_epi32` (`sin_cos` quadrant),
//! single-instruction `VSCALEFPS` (`exp`/`expm1`), FP-domain `VANDNPS`/`VXORPS`,
//! single-instruction `VPTERNLOGD` `copysign`, branchless `k`-masked ZMM tails (`1..=15`),
//! and outlined `#[cold]` 64-byte-aligned `_mm512_stream_ps` + `_mm_sfence()` when output
//! size exceeds `L3 / 2`.
#![deny(unsafe_op_in_unsafe_fn)]

use core::arch::x86_64::*;

mod kernels;
mod tails;

pub(in crate::elem::x86_64) use super::avx512f_f32::{
    atan2_f32, erf_f32, exp_expm1_f32, hypot_f32, normal_cdf_f32, normal_inv_cdf_f32,
    softplus_sigmoid_f32, tanh_sech2_f32,
};
pub(in crate::elem::x86_64) use kernels::{
    exp_f32, expm1_f32, limexp_f32, ln_1p_f32, ln_f32, recip_sqrt_f32, sin_cos_f32, softplus_f32,
    sqrt_f32, tanh_f32,
};
#[cfg(test)]
pub(in crate::elem::x86_64) use kernels::{
    exp_f32_stream, expm1_f32_stream, limexp_f32_stream, ln_1p_f32_stream, ln_f32_stream,
    recip_sqrt_f32_stream, sin_cos_f32_stream, softplus_f32_stream, sqrt_f32_stream,
    tanh_f32_stream,
};

const RN_SAE: i32 = _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC;

#[inline(always)]
pub(super) fn tail_mask_f32(rem_len: usize) -> __mmask16 {
    debug_assert!((1..16).contains(&rem_len));
    (1_u16 << rem_len) - 1
}

#[derive(Clone, Copy)]
pub(super) struct Avx512DqVlF32(pub(super) __m512);

impl Avx512DqVlF32 {
    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    pub(super) fn splat(v: f32) -> Self {
        Self(_mm512_set1_ps(v))
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    pub(super) fn load_chunk(c: &[f32; 16]) -> Self {
        // SAFETY: `c` holds 16 `f32` elements for one unaligned 512-bit load.
        unsafe { Self(_mm512_loadu_ps(c.as_ptr())) }
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    pub(super) fn store_chunk(self, c: &mut [f32; 16]) {
        // SAFETY: `c` holds 16 `f32` elements for one unaligned 512-bit store.
        unsafe { _mm512_storeu_ps(c.as_mut_ptr(), self.0) }
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    pub(super) fn mask_load_fill(k: __mmask16, rem: &[f32]) -> Self {
        debug_assert!(!rem.is_empty() && rem.len() < 16);
        let fill = _mm512_set1_ps(rem[0]);
        // SAFETY: `k` activates only `0..rem.len()` lanes.
        unsafe { Self(_mm512_mask_loadu_ps(fill, k, rem.as_ptr())) }
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    pub(super) fn mask_store(self, k: __mmask16, dst: &mut [f32]) {
        debug_assert!(!dst.is_empty() && dst.len() < 16);
        // SAFETY: `k` activates only `0..dst.len()` lanes.
        unsafe { _mm512_mask_storeu_ps(dst.as_mut_ptr(), k, self.0) };
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    pub(super) fn load4(c: &[f32; 64]) -> [Self; 4] {
        let p = c.as_ptr();
        // SAFETY: `c` holds 64 `f32` elements for four independent 512-bit loads.
        unsafe {
            [
                Self(_mm512_loadu_ps(p)),
                Self(_mm512_loadu_ps(p.add(16))),
                Self(_mm512_loadu_ps(p.add(32))),
                Self(_mm512_loadu_ps(p.add(48))),
            ]
        }
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    pub(super) fn store4<const STREAM: bool>(v: [Self; 4], c: &mut [f32; 64]) {
        let p = c.as_mut_ptr();
        // SAFETY: `c` holds 64 `f32` elements; `p` is 64-byte aligned when `STREAM` is true.
        unsafe {
            if STREAM {
                _mm512_stream_ps(p, v[0].0);
                _mm512_stream_ps(p.add(16), v[1].0);
                _mm512_stream_ps(p.add(32), v[2].0);
                _mm512_stream_ps(p.add(48), v[3].0);
            } else {
                _mm512_storeu_ps(p, v[0].0);
                _mm512_storeu_ps(p.add(16), v[1].0);
                _mm512_storeu_ps(p.add(32), v[2].0);
                _mm512_storeu_ps(p.add(48), v[3].0);
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    pub(super) fn add(self, rhs: Self) -> Self {
        Self(_mm512_add_ps(self.0, rhs.0))
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    pub(super) fn sub(self, rhs: Self) -> Self {
        Self(_mm512_sub_ps(self.0, rhs.0))
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    pub(super) fn mul(self, rhs: Self) -> Self {
        Self(_mm512_mul_ps(self.0, rhs.0))
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    pub(super) fn div(self, rhs: Self) -> Self {
        Self(_mm512_div_ps(self.0, rhs.0))
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    pub(super) fn fmadd(self, b: Self, c: Self) -> Self {
        Self(_mm512_fmadd_ps(self.0, b.0, c.0))
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    pub(super) fn fnmadd(self, b: Self, c: Self) -> Self {
        Self(_mm512_fnmadd_ps(self.0, b.0, c.0))
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    pub(super) fn sqrt(self) -> Self {
        Self(_mm512_sqrt_ps(self.0))
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    pub(super) fn max_zero(self) -> Self {
        Self(_mm512_max_ps(self.0, _mm512_setzero_ps()))
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    pub(super) fn neg(self) -> Self {
        Self(_mm512_xor_ps(self.0, _mm512_set1_ps(-0.0)))
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    pub(super) fn abs(self) -> Self {
        Self(_mm512_andnot_ps(_mm512_set1_ps(-0.0), self.0))
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    pub(super) fn copysign(self, sign: Self) -> Self {
        let sign_mask = _mm512_castps_si512(_mm512_set1_ps(-0.0));
        Self(_mm512_castsi512_ps(_mm512_ternarylogic_epi32::<0xD8>(
            _mm512_castps_si512(self.0),
            _mm512_castps_si512(sign.0),
            sign_mask,
        )))
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    pub(super) fn round_nearest(self) -> Self {
        Self(_mm512_roundscale_ps::<0x08>(self.0))
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    pub(super) fn scalef(self, k: Self) -> Self {
        Self(_mm512_scalef_ps(self.0, k.0))
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    pub(super) fn exp2_int(k: Self) -> Self {
        Self(_mm512_scalef_ps(_mm512_set1_ps(1.0), k.0))
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    pub(super) fn cvt_epi32(self) -> __m512i {
        _mm512_cvt_roundps_epi32::<RN_SAE>(self.0)
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    pub(super) fn frexp_sqrt2(self) -> (Self, Self) {
        let mut ef = _mm512_getexp_ps(self.0);
        let mut m = _mm512_getmant_ps::<_MM_MANT_NORM_1_2, _MM_MANT_SIGN_ZERO>(self.0);
        let gt = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(m, _mm512_set1_ps(core::f32::consts::SQRT_2));

        m = _mm512_mask_mul_ps(m, gt, m, _mm512_set1_ps(0.5));
        ef = _mm512_mask_add_ps(ef, gt, ef, _mm512_set1_ps(1.0));

        (Self(ef), Self(m))
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    pub(super) fn sin_cos_quadrant_i32(ki: __m512i, s: Self, c: Self) -> (Self, Self) {
        let one = _mm512_set1_epi32(1);
        let two = _mm512_set1_epi32(2);
        let neg_zero = _mm512_set1_ps(-0.0);
        let swap = _mm512_test_epi32_mask(ki, one);
        let sin_neg = _mm512_test_epi32_mask(ki, two);
        let cos_neg = sin_neg ^ swap;
        let sin_base = _mm512_mask_mov_ps(s.0, swap, c.0);
        let cos_base = _mm512_mask_mov_ps(c.0, swap, s.0);

        (
            Self(_mm512_mask_xor_ps(sin_base, sin_neg, sin_base, neg_zero)),
            Self(_mm512_mask_xor_ps(cos_base, cos_neg, cos_base, neg_zero)),
        )
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    pub(super) fn is_neg_zero(self) -> __mmask16 {
        _mm512_fpclass_ps_mask::<0x04>(self.0)
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    pub(super) fn not_pos_normal(self) -> __mmask16 {
        _mm512_fpclass_ps_mask::<0xFF>(self.0)
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    pub(super) fn is_nan(self) -> __mmask16 {
        _mm512_fpclass_ps_mask::<0x81>(self.0)
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    pub(super) fn is_pos_inf(self) -> __mmask16 {
        _mm512_fpclass_ps_mask::<0x08>(self.0)
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    pub(super) fn cmplt(self, rhs: Self) -> __mmask16 {
        _mm512_cmp_ps_mask::<_CMP_LT_OQ>(self.0, rhs.0)
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    pub(super) fn cmple(self, rhs: Self) -> __mmask16 {
        _mm512_cmp_ps_mask::<_CMP_LE_OQ>(self.0, rhs.0)
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    pub(super) fn cmpgt(self, rhs: Self) -> __mmask16 {
        _mm512_cmp_ps_mask::<_CMP_GT_OQ>(self.0, rhs.0)
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    pub(super) fn cmpge(self, rhs: Self) -> __mmask16 {
        _mm512_cmp_ps_mask::<_CMP_GE_OQ>(self.0, rhs.0)
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    pub(super) fn cmpeq(self, rhs: Self) -> __mmask16 {
        _mm512_cmp_ps_mask::<_CMP_EQ_OQ>(self.0, rhs.0)
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    pub(super) fn select(m: __mmask16, if_true: Self, if_false: Self) -> Self {
        Self(_mm512_mask_mov_ps(if_false.0, m, if_true.0))
    }
}

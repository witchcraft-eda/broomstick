//! `x86_64` AVX-512F + AVX-512DQ + AVX-512VL `f64` vectorized elementary kernels.
//!
//! Leverages Zen 5 / modern AVX-512 capabilities while preserving 100% `to_bits()`
//! bit-identity with [`crate::elem::portable`] and [`broomstick_core::math`]:
//! - Single-instruction `_mm512_fpclass_pd_mask` (`VFPCLASSPD`) for positive-normal (`ln`),
//!   negative-zero (`expm1`, `ln_1p`, `sin_cos`), `+Inf` (`limexp`), and NaN (`tanh`) masks,
//! - Native 64-bit `_mm512_cvt_roundpd_epi64` (`VCVTPD2QQ`) for `sin_cos` quadrant reduction,
//! - Single-instruction `VSCALEFPD` for `exp` / `expm1` power-of-two scaling,
//! - FP-domain `VANDNPD`/`VXORPD` and single-instruction `VPTERNLOGQ` `copysign`,
//! - Branchless `k`-masked ZMM tails (`1..=7` `f64` lanes) eliminating scalar cleanup loops,
//! - Outlined `#[cold]` 64-byte-aligned `_mm512_stream_pd` + `_mm_sfence()` when output size
//!   exceeds `L3 / 2`.
#![deny(unsafe_op_in_unsafe_fn)]

use core::arch::x86_64::*;

mod kernels;
mod tails;

pub(in crate::elem::x86_64) use super::avx512f_f64::{
    atan2_f64, erf_f64, exp_expm1_f64, hypot_f64, normal_cdf_f64, normal_inv_cdf_f64,
    softplus_sigmoid_f64, tanh_sech2_f64,
};
pub(in crate::elem::x86_64) use kernels::{
    exp_f64, expm1_f64, limexp_f64, ln_1p_f64, ln_f64, recip_sqrt_f64, sin_cos_f64, softplus_f64,
    sqrt_f64, tanh_f64,
};
#[cfg(test)]
pub(in crate::elem::x86_64) use kernels::{
    exp_f64_stream, expm1_f64_stream, limexp_f64_stream, ln_1p_f64_stream, ln_f64_stream,
    recip_sqrt_f64_stream, sin_cos_f64_stream, softplus_f64_stream, sqrt_f64_stream,
    tanh_f64_stream,
};

const RN_SAE: i32 = _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC;

#[inline(always)]
pub(super) fn tail_mask_f64(rem_len: usize) -> __mmask8 {
    debug_assert!((1..8).contains(&rem_len));
    (1_u8 << rem_len) - 1
}

#[derive(Clone, Copy)]
pub(super) struct Avx512DqVlF64(pub(super) __m512d);

impl Avx512DqVlF64 {
    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    pub(super) fn splat(v: f64) -> Self {
        Self(_mm512_set1_pd(v))
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    pub(super) fn load_chunk(c: &[f64; 8]) -> Self {
        // SAFETY: `c` holds 8 `f64` elements for one unaligned 512-bit load.
        unsafe { Self(_mm512_loadu_pd(c.as_ptr())) }
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    pub(super) fn store_chunk(self, c: &mut [f64; 8]) {
        // SAFETY: `c` holds 8 `f64` elements for one unaligned 512-bit store.
        unsafe { _mm512_storeu_pd(c.as_mut_ptr(), self.0) }
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    pub(super) fn mask_load_fill(k: __mmask8, rem: &[f64]) -> Self {
        debug_assert!(!rem.is_empty() && rem.len() < 8);
        // Filling inactive lanes with `rem[0]` ensures every domain/regime predicate
        // over all 8 lanes matches the active lanes exactly.
        let fill = _mm512_set1_pd(rem[0]);
        // SAFETY: `k` activates only `0..rem.len()` lanes.
        unsafe { Self(_mm512_mask_loadu_pd(fill, k, rem.as_ptr())) }
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    pub(super) fn mask_store(self, k: __mmask8, dst: &mut [f64]) {
        debug_assert!(!dst.is_empty() && dst.len() < 8);
        // SAFETY: `k` activates only `0..dst.len()` lanes.
        unsafe { _mm512_mask_storeu_pd(dst.as_mut_ptr(), k, self.0) };
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    pub(super) fn load4(c: &[f64; 32]) -> [Self; 4] {
        let p = c.as_ptr();
        // SAFETY: `c` holds 32 `f64` elements for four independent 512-bit loads.
        unsafe {
            [
                Self(_mm512_loadu_pd(p)),
                Self(_mm512_loadu_pd(p.add(8))),
                Self(_mm512_loadu_pd(p.add(16))),
                Self(_mm512_loadu_pd(p.add(24))),
            ]
        }
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    pub(super) fn store4<const STREAM: bool>(v: [Self; 4], c: &mut [f64; 32]) {
        let p = c.as_mut_ptr();
        // SAFETY: `c` holds 32 `f64` elements; `p` is 64-byte aligned when `STREAM` is true.
        unsafe {
            if STREAM {
                _mm512_stream_pd(p, v[0].0);
                _mm512_stream_pd(p.add(8), v[1].0);
                _mm512_stream_pd(p.add(16), v[2].0);
                _mm512_stream_pd(p.add(24), v[3].0);
            } else {
                _mm512_storeu_pd(p, v[0].0);
                _mm512_storeu_pd(p.add(8), v[1].0);
                _mm512_storeu_pd(p.add(16), v[2].0);
                _mm512_storeu_pd(p.add(24), v[3].0);
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    pub(super) fn add(self, rhs: Self) -> Self {
        Self(_mm512_add_pd(self.0, rhs.0))
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    pub(super) fn sub(self, rhs: Self) -> Self {
        Self(_mm512_sub_pd(self.0, rhs.0))
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    pub(super) fn mul(self, rhs: Self) -> Self {
        Self(_mm512_mul_pd(self.0, rhs.0))
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    pub(super) fn div(self, rhs: Self) -> Self {
        Self(_mm512_div_pd(self.0, rhs.0))
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    pub(super) fn fmadd(self, b: Self, c: Self) -> Self {
        Self(_mm512_fmadd_pd(self.0, b.0, c.0))
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    pub(super) fn fnmadd(self, b: Self, c: Self) -> Self {
        Self(_mm512_fnmadd_pd(self.0, b.0, c.0))
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    pub(super) fn sqrt(self) -> Self {
        Self(_mm512_sqrt_pd(self.0))
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    pub(super) fn max_zero(self) -> Self {
        Self(_mm512_max_pd(self.0, _mm512_setzero_pd()))
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    pub(super) fn neg(self) -> Self {
        Self(_mm512_xor_pd(self.0, _mm512_set1_pd(-0.0)))
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    pub(super) fn abs(self) -> Self {
        Self(_mm512_andnot_pd(_mm512_set1_pd(-0.0), self.0))
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    pub(super) fn copysign(self, sign: Self) -> Self {
        let sign_mask = _mm512_castpd_si512(_mm512_set1_pd(-0.0));
        Self(_mm512_castsi512_pd(_mm512_ternarylogic_epi64::<0xD8>(
            _mm512_castpd_si512(self.0),
            _mm512_castpd_si512(sign.0),
            sign_mask,
        )))
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    pub(super) fn round_nearest(self) -> Self {
        Self(_mm512_roundscale_pd::<0x08>(self.0))
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    pub(super) fn scalef(self, k: Self) -> Self {
        Self(_mm512_scalef_pd(self.0, k.0))
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    pub(super) fn exp2_int(k: Self) -> Self {
        Self(_mm512_scalef_pd(_mm512_set1_pd(1.0), k.0))
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    pub(super) fn cvt_epi64(self) -> __m512i {
        _mm512_cvt_roundpd_epi64::<RN_SAE>(self.0)
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    pub(super) fn frexp_sqrt2(self) -> (Self, Self) {
        let mut ef = _mm512_getexp_pd(self.0);
        let mut m = _mm512_getmant_pd::<_MM_MANT_NORM_1_2, _MM_MANT_SIGN_ZERO>(self.0);
        let gt = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(m, _mm512_set1_pd(core::f64::consts::SQRT_2));

        m = _mm512_mask_mul_pd(m, gt, m, _mm512_set1_pd(0.5));
        ef = _mm512_mask_add_pd(ef, gt, ef, _mm512_set1_pd(1.0));

        (Self(ef), Self(m))
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    pub(super) fn sin_cos_quadrant_i64(ki: __m512i, s: Self, c: Self) -> (Self, Self) {
        let one = _mm512_set1_epi64(1);
        let two = _mm512_set1_epi64(2);
        let neg_zero = _mm512_set1_pd(-0.0);
        let swap = _mm512_test_epi64_mask(ki, one);
        let sin_neg = _mm512_test_epi64_mask(ki, two);
        let cos_neg = sin_neg ^ swap;
        let sin_base = _mm512_mask_mov_pd(s.0, swap, c.0);
        let cos_base = _mm512_mask_mov_pd(c.0, swap, s.0);

        (
            Self(_mm512_mask_xor_pd(sin_base, sin_neg, sin_base, neg_zero)),
            Self(_mm512_mask_xor_pd(cos_base, cos_neg, cos_base, neg_zero)),
        )
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    pub(super) fn is_neg_zero(self) -> __mmask8 {
        _mm512_fpclass_pd_mask::<0x04>(self.0)
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    pub(super) fn not_pos_normal(self) -> __mmask8 {
        _mm512_fpclass_pd_mask::<0xFF>(self.0)
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    pub(super) fn is_nan(self) -> __mmask8 {
        _mm512_fpclass_pd_mask::<0x81>(self.0)
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    pub(super) fn is_pos_inf(self) -> __mmask8 {
        _mm512_fpclass_pd_mask::<0x08>(self.0)
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    pub(super) fn cmplt(self, rhs: Self) -> __mmask8 {
        _mm512_cmp_pd_mask::<_CMP_LT_OQ>(self.0, rhs.0)
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    pub(super) fn cmple(self, rhs: Self) -> __mmask8 {
        _mm512_cmp_pd_mask::<_CMP_LE_OQ>(self.0, rhs.0)
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    pub(super) fn cmpgt(self, rhs: Self) -> __mmask8 {
        _mm512_cmp_pd_mask::<_CMP_GT_OQ>(self.0, rhs.0)
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    pub(super) fn cmpge(self, rhs: Self) -> __mmask8 {
        _mm512_cmp_pd_mask::<_CMP_GE_OQ>(self.0, rhs.0)
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    pub(super) fn cmpeq(self, rhs: Self) -> __mmask8 {
        _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(self.0, rhs.0)
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    pub(super) fn select(m: __mmask8, if_true: Self, if_false: Self) -> Self {
        Self(_mm512_mask_mov_pd(if_false.0, m, if_true.0))
    }
}

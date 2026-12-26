//! `x86_64` AVX-512F (`8 × f64`, `16 × f32`) and AVX2+FMA (`4 × f64`, `8 × f32`)
//! vectorized elementary math backends with runtime/compile-time dispatch.
#![deny(unsafe_op_in_unsafe_fn)]

use core::arch::x86_64::*;

use super::portable;

#[inline(always)]
fn has_avx2_fma() -> bool {
    #[cfg(all(target_feature = "avx2", target_feature = "fma"))]
    {
        true
    }

    #[cfg(all(
        feature = "std",
        not(all(target_feature = "avx2", target_feature = "fma"))
    ))]
    {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    }

    #[cfg(all(
        not(feature = "std"),
        not(all(target_feature = "avx2", target_feature = "fma"))
    ))]
    {
        false
    }
}

macro_rules! dispatch_elem {
    ($func:ident($($arg:expr),*)) => {
        if crate::avx512::has_avx512f() {
            // SAFETY: `crate::avx512::has_avx512f()` verified AVX-512F, AVX2, and FMA support.
            unsafe { avx512::$func($($arg),*) }
        } else if has_avx2_fma() {
            // SAFETY: `has_avx2_fma()` verified AVX2 and FMA support.
            unsafe { avx2::$func($($arg),*) }
        } else {
            portable::$func($($arg),*)
        }
    };
}

#[inline]
pub(super) fn exp_f64(src: &[f64], dst: &mut [f64]) {
    dispatch_elem!(exp_f64(src, dst))
}

#[inline]
pub(super) fn expm1_f64(src: &[f64], dst: &mut [f64]) {
    dispatch_elem!(expm1_f64(src, dst))
}

#[inline]
pub(super) fn ln_f64(src: &[f64], dst: &mut [f64]) {
    dispatch_elem!(ln_f64(src, dst))
}

#[inline]
pub(super) fn ln_1p_f64(src: &[f64], dst: &mut [f64]) {
    dispatch_elem!(ln_1p_f64(src, dst))
}

#[inline]
pub(super) fn sin_cos_f64(src: &[f64], sin_dst: &mut [f64], cos_dst: &mut [f64]) {
    dispatch_elem!(sin_cos_f64(src, sin_dst, cos_dst))
}

#[inline]
pub(super) fn tanh_f64(src: &[f64], dst: &mut [f64]) {
    dispatch_elem!(tanh_f64(src, dst))
}

#[inline]
pub(super) fn sqrt_f64(src: &[f64], dst: &mut [f64]) {
    dispatch_elem!(sqrt_f64(src, dst))
}

#[inline]
pub(super) fn recip_sqrt_f64(src: &[f64], dst: &mut [f64]) {
    dispatch_elem!(recip_sqrt_f64(src, dst))
}

#[inline]
pub(super) fn limexp_f64(src: &[f64], dst: &mut [f64], x_max: f64) {
    dispatch_elem!(limexp_f64(src, dst, x_max))
}

#[inline]
pub(super) fn softplus_f64(src: &[f64], dst: &mut [f64]) {
    dispatch_elem!(softplus_f64(src, dst))
}

#[inline]
pub(super) fn exp_f32(src: &[f32], dst: &mut [f32]) {
    dispatch_elem!(exp_f32(src, dst))
}

#[inline]
pub(super) fn expm1_f32(src: &[f32], dst: &mut [f32]) {
    dispatch_elem!(expm1_f32(src, dst))
}

#[inline]
pub(super) fn ln_f32(src: &[f32], dst: &mut [f32]) {
    dispatch_elem!(ln_f32(src, dst))
}

#[inline]
pub(super) fn ln_1p_f32(src: &[f32], dst: &mut [f32]) {
    dispatch_elem!(ln_1p_f32(src, dst))
}

#[inline]
pub(super) fn sin_cos_f32(src: &[f32], sin_dst: &mut [f32], cos_dst: &mut [f32]) {
    dispatch_elem!(sin_cos_f32(src, sin_dst, cos_dst))
}

#[inline]
pub(super) fn tanh_f32(src: &[f32], dst: &mut [f32]) {
    dispatch_elem!(tanh_f32(src, dst))
}

#[inline]
pub(super) fn sqrt_f32(src: &[f32], dst: &mut [f32]) {
    dispatch_elem!(sqrt_f32(src, dst))
}

#[inline]
pub(super) fn recip_sqrt_f32(src: &[f32], dst: &mut [f32]) {
    dispatch_elem!(recip_sqrt_f32(src, dst))
}

#[inline]
pub(super) fn limexp_f32(src: &[f32], dst: &mut [f32], x_max: f32) {
    dispatch_elem!(limexp_f32(src, dst, x_max))
}

#[inline]
pub(super) fn softplus_f32(src: &[f32], dst: &mut [f32]) {
    dispatch_elem!(softplus_f32(src, dst))
}

mod avx2 {
    use super::*;

    #[derive(Clone, Copy)]
    struct Avx2F64(__m256d);

    impl Avx2F64 {
        const LANES: usize = 4;

        #[target_feature(enable = "avx2,fma")]
        #[inline]
        fn splat(v: f64) -> Self {
            Self(_mm256_set1_pd(v))
        }

        #[target_feature(enable = "avx2,fma")]
        #[inline]
        fn load_chunk(c: &[f64; 4]) -> Self {
            // SAFETY: `c` holds 4 `f64` elements for one unaligned 256-bit load.
            unsafe { Self(_mm256_loadu_pd(c.as_ptr())) }
        }

        #[target_feature(enable = "avx2,fma")]
        #[inline]
        fn store_chunk(self, c: &mut [f64; 4]) {
            // SAFETY: `c` holds 4 `f64` elements for one unaligned 256-bit store.
            unsafe { _mm256_storeu_pd(c.as_mut_ptr(), self.0) }
        }

        #[target_feature(enable = "avx2,fma")]
        #[inline]
        fn add(self, rhs: Self) -> Self {
            Self(_mm256_add_pd(self.0, rhs.0))
        }

        #[target_feature(enable = "avx2,fma")]
        #[inline]
        fn sub(self, rhs: Self) -> Self {
            Self(_mm256_sub_pd(self.0, rhs.0))
        }

        #[target_feature(enable = "avx2,fma")]
        #[inline]
        fn mul(self, rhs: Self) -> Self {
            Self(_mm256_mul_pd(self.0, rhs.0))
        }

        #[target_feature(enable = "avx2,fma")]
        #[inline]
        fn div(self, rhs: Self) -> Self {
            Self(_mm256_div_pd(self.0, rhs.0))
        }

        #[target_feature(enable = "avx2,fma")]
        #[inline]
        fn fmadd(self, b: Self, c: Self) -> Self {
            Self(_mm256_fmadd_pd(self.0, b.0, c.0))
        }

        #[target_feature(enable = "avx2,fma")]
        #[inline]
        fn sqrt(self) -> Self {
            Self(_mm256_sqrt_pd(self.0))
        }

        #[target_feature(enable = "avx2,fma")]
        #[inline]
        fn neg(self) -> Self {
            Self(_mm256_xor_pd(self.0, _mm256_set1_pd(-0.0)))
        }

        #[target_feature(enable = "avx2,fma")]
        #[inline]
        fn abs(self) -> Self {
            Self(_mm256_andnot_pd(_mm256_set1_pd(-0.0), self.0))
        }

        #[target_feature(enable = "avx2,fma")]
        #[inline]
        fn copysign(self, sign: Self) -> Self {
            let sm = _mm256_set1_pd(-0.0);
            Self(_mm256_or_pd(
                _mm256_andnot_pd(sm, self.0),
                _mm256_and_pd(sm, sign.0),
            ))
        }

        #[target_feature(enable = "avx2,fma")]
        #[inline]
        fn round_nearest(self) -> Self {
            Self(_mm256_round_pd::<
                { _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC },
            >(self.0))
        }

        #[target_feature(enable = "avx2,fma")]
        #[inline]
        fn exp2_int(k: Self) -> Self {
            let shifted = _mm256_add_pd(k.0, _mm256_set1_pd(4_503_599_627_371_519.0));
            let bits = _mm256_slli_epi64::<52>(_mm256_castpd_si256(shifted));

            Self(_mm256_castsi256_pd(bits))
        }

        #[target_feature(enable = "avx2,fma")]
        #[inline]
        fn frexp_sqrt2(self) -> (Self, Self) {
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
        fn sin_cos_quadrant(k: Self, s: Self, c: Self) -> (Self, Self) {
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
        fn cmplt(self, rhs: Self) -> __m256d {
            _mm256_cmp_pd::<_CMP_LT_OQ>(self.0, rhs.0)
        }

        #[target_feature(enable = "avx2,fma")]
        #[inline]
        fn cmple(self, rhs: Self) -> __m256d {
            _mm256_cmp_pd::<_CMP_LE_OQ>(self.0, rhs.0)
        }

        #[target_feature(enable = "avx2,fma")]
        #[inline]
        fn cmpgt(self, rhs: Self) -> __m256d {
            _mm256_cmp_pd::<_CMP_GT_OQ>(self.0, rhs.0)
        }

        #[target_feature(enable = "avx2,fma")]
        #[inline]
        fn cmpge(self, rhs: Self) -> __m256d {
            _mm256_cmp_pd::<_CMP_GE_OQ>(self.0, rhs.0)
        }

        #[target_feature(enable = "avx2,fma")]
        #[inline]
        fn cmpeq(self, rhs: Self) -> __m256d {
            _mm256_cmp_pd::<_CMP_EQ_OQ>(self.0, rhs.0)
        }

        #[target_feature(enable = "avx2,fma")]
        #[inline]
        fn mask_and(a: __m256d, b: __m256d) -> __m256d {
            _mm256_and_pd(a, b)
        }

        #[target_feature(enable = "avx2,fma")]
        #[inline]
        fn mask_all_true(m: __m256d) -> bool {
            _mm256_movemask_pd(m) == 0b1111
        }

        #[target_feature(enable = "avx2,fma")]
        #[inline]
        fn select(m: __m256d, if_true: Self, if_false: Self) -> Self {
            Self(_mm256_blendv_pd(if_false.0, if_true.0, m))
        }
    }

    #[derive(Clone, Copy)]
    struct Avx2F32(__m256);

    impl Avx2F32 {
        const LANES: usize = 8;

        #[target_feature(enable = "avx2,fma")]
        #[inline]
        fn splat(v: f32) -> Self {
            Self(_mm256_set1_ps(v))
        }

        #[target_feature(enable = "avx2,fma")]
        #[inline]
        fn load_chunk(c: &[f32; 8]) -> Self {
            // SAFETY: `c` holds 8 `f32` elements for one unaligned 256-bit load.
            unsafe { Self(_mm256_loadu_ps(c.as_ptr())) }
        }

        #[target_feature(enable = "avx2,fma")]
        #[inline]
        fn store_chunk(self, c: &mut [f32; 8]) {
            // SAFETY: `c` holds 8 `f32` elements for one unaligned 256-bit store.
            unsafe { _mm256_storeu_ps(c.as_mut_ptr(), self.0) }
        }

        #[target_feature(enable = "avx2,fma")]
        #[inline]
        fn add(self, rhs: Self) -> Self {
            Self(_mm256_add_ps(self.0, rhs.0))
        }

        #[target_feature(enable = "avx2,fma")]
        #[inline]
        fn sub(self, rhs: Self) -> Self {
            Self(_mm256_sub_ps(self.0, rhs.0))
        }

        #[target_feature(enable = "avx2,fma")]
        #[inline]
        fn mul(self, rhs: Self) -> Self {
            Self(_mm256_mul_ps(self.0, rhs.0))
        }

        #[target_feature(enable = "avx2,fma")]
        #[inline]
        fn div(self, rhs: Self) -> Self {
            Self(_mm256_div_ps(self.0, rhs.0))
        }

        #[target_feature(enable = "avx2,fma")]
        #[inline]
        fn fmadd(self, b: Self, c: Self) -> Self {
            Self(_mm256_fmadd_ps(self.0, b.0, c.0))
        }

        #[target_feature(enable = "avx2,fma")]
        #[inline]
        fn sqrt(self) -> Self {
            Self(_mm256_sqrt_ps(self.0))
        }

        #[target_feature(enable = "avx2,fma")]
        #[inline]
        fn neg(self) -> Self {
            Self(_mm256_xor_ps(self.0, _mm256_set1_ps(-0.0)))
        }

        #[target_feature(enable = "avx2,fma")]
        #[inline]
        fn abs(self) -> Self {
            Self(_mm256_andnot_ps(_mm256_set1_ps(-0.0), self.0))
        }

        #[target_feature(enable = "avx2,fma")]
        #[inline]
        fn copysign(self, sign: Self) -> Self {
            let sm = _mm256_set1_ps(-0.0);
            Self(_mm256_or_ps(
                _mm256_andnot_ps(sm, self.0),
                _mm256_and_ps(sm, sign.0),
            ))
        }

        #[target_feature(enable = "avx2,fma")]
        #[inline]
        fn round_nearest(self) -> Self {
            Self(_mm256_round_ps::<
                { _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC },
            >(self.0))
        }

        #[target_feature(enable = "avx2,fma")]
        #[inline]
        fn exp2_int(k: Self) -> Self {
            let shifted = _mm256_add_ps(k.0, _mm256_set1_ps(8_388_735.0));
            let bits = _mm256_slli_epi32::<23>(_mm256_castps_si256(shifted));

            Self(_mm256_castsi256_ps(bits))
        }

        #[target_feature(enable = "avx2,fma")]
        #[inline]
        fn frexp_sqrt2(self) -> (Self, Self) {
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
        fn sin_cos_quadrant(k: Self, s: Self, c: Self) -> (Self, Self) {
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
        fn cmplt(self, rhs: Self) -> __m256 {
            _mm256_cmp_ps::<_CMP_LT_OQ>(self.0, rhs.0)
        }

        #[target_feature(enable = "avx2,fma")]
        #[inline]
        fn cmple(self, rhs: Self) -> __m256 {
            _mm256_cmp_ps::<_CMP_LE_OQ>(self.0, rhs.0)
        }

        #[target_feature(enable = "avx2,fma")]
        #[inline]
        fn cmpgt(self, rhs: Self) -> __m256 {
            _mm256_cmp_ps::<_CMP_GT_OQ>(self.0, rhs.0)
        }

        #[target_feature(enable = "avx2,fma")]
        #[inline]
        fn cmpge(self, rhs: Self) -> __m256 {
            _mm256_cmp_ps::<_CMP_GE_OQ>(self.0, rhs.0)
        }

        #[target_feature(enable = "avx2,fma")]
        #[inline]
        fn cmpeq(self, rhs: Self) -> __m256 {
            _mm256_cmp_ps::<_CMP_EQ_OQ>(self.0, rhs.0)
        }

        #[target_feature(enable = "avx2,fma")]
        #[inline]
        fn mask_and(a: __m256, b: __m256) -> __m256 {
            _mm256_and_ps(a, b)
        }

        #[target_feature(enable = "avx2,fma")]
        #[inline]
        fn mask_all_true(m: __m256) -> bool {
            _mm256_movemask_ps(m) == 0xFF
        }

        #[target_feature(enable = "avx2,fma")]
        #[inline]
        fn select(m: __m256, if_true: Self, if_false: Self) -> Self {
            Self(_mm256_blendv_ps(if_false.0, if_true.0, m))
        }
    }

    impl_elem_f64_kernels!(Avx2F64, pub(super), #[target_feature(enable = "avx2,fma")]);
    impl_elem_f32_kernels!(Avx2F32, pub(super), #[target_feature(enable = "avx2,fma")]);
}

mod avx512 {
    use super::*;

    #[derive(Clone, Copy)]
    struct Avx512F64(__m512d);

    impl Avx512F64 {
        const LANES: usize = 8;

        #[target_feature(enable = "avx512f,avx2,fma")]
        #[inline]
        fn splat(v: f64) -> Self {
            Self(_mm512_set1_pd(v))
        }

        #[target_feature(enable = "avx512f,avx2,fma")]
        #[inline]
        fn load_chunk(c: &[f64; 8]) -> Self {
            // SAFETY: `c` holds 8 `f64` elements for one unaligned 512-bit load.
            unsafe { Self(_mm512_loadu_pd(c.as_ptr())) }
        }

        #[target_feature(enable = "avx512f,avx2,fma")]
        #[inline]
        fn store_chunk(self, c: &mut [f64; 8]) {
            // SAFETY: `c` holds 8 `f64` elements for one unaligned 512-bit store.
            unsafe { _mm512_storeu_pd(c.as_mut_ptr(), self.0) }
        }

        #[target_feature(enable = "avx512f,avx2,fma")]
        #[inline]
        fn add(self, rhs: Self) -> Self {
            Self(_mm512_add_pd(self.0, rhs.0))
        }

        #[target_feature(enable = "avx512f,avx2,fma")]
        #[inline]
        fn sub(self, rhs: Self) -> Self {
            Self(_mm512_sub_pd(self.0, rhs.0))
        }

        #[target_feature(enable = "avx512f,avx2,fma")]
        #[inline]
        fn mul(self, rhs: Self) -> Self {
            Self(_mm512_mul_pd(self.0, rhs.0))
        }

        #[target_feature(enable = "avx512f,avx2,fma")]
        #[inline]
        fn div(self, rhs: Self) -> Self {
            Self(_mm512_div_pd(self.0, rhs.0))
        }

        #[target_feature(enable = "avx512f,avx2,fma")]
        #[inline]
        fn fmadd(self, b: Self, c: Self) -> Self {
            Self(_mm512_fmadd_pd(self.0, b.0, c.0))
        }

        #[target_feature(enable = "avx512f,avx2,fma")]
        #[inline]
        fn sqrt(self) -> Self {
            Self(_mm512_sqrt_pd(self.0))
        }

        #[target_feature(enable = "avx512f,avx2,fma")]
        #[inline]
        fn neg(self) -> Self {
            let sign_bit = _mm512_set1_epi64((1_u64 << 63) as i64);
            Self(_mm512_castsi512_pd(_mm512_xor_si512(
                _mm512_castpd_si512(self.0),
                sign_bit,
            )))
        }

        #[target_feature(enable = "avx512f,avx2,fma")]
        #[inline]
        fn abs(self) -> Self {
            let mask = _mm512_set1_epi64((!(1_u64 << 63)) as i64);
            Self(_mm512_castsi512_pd(_mm512_and_si512(
                _mm512_castpd_si512(self.0),
                mask,
            )))
        }

        #[target_feature(enable = "avx512f,avx2,fma")]
        #[inline]
        fn copysign(self, sign: Self) -> Self {
            let mag_mask = _mm512_set1_epi64((!(1_u64 << 63)) as i64);
            let sign_mask = _mm512_set1_epi64((1_u64 << 63) as i64);
            let mag = _mm512_and_si512(_mm512_castpd_si512(self.0), mag_mask);
            let sgn = _mm512_and_si512(_mm512_castpd_si512(sign.0), sign_mask);

            Self(_mm512_castsi512_pd(_mm512_or_si512(mag, sgn)))
        }

        #[target_feature(enable = "avx512f,avx2,fma")]
        #[inline]
        fn round_nearest(self) -> Self {
            Self(_mm512_roundscale_pd::<0x08>(self.0))
        }

        #[target_feature(enable = "avx512f,avx2,fma")]
        #[inline]
        fn exp2_int(k: Self) -> Self {
            let shifted = _mm512_add_pd(k.0, _mm512_set1_pd(4_503_599_627_371_519.0));
            let bits = _mm512_slli_epi64::<52>(_mm512_castpd_si512(shifted));

            Self(_mm512_castsi512_pd(bits))
        }

        #[target_feature(enable = "avx512f,avx2,fma")]
        #[inline]
        fn frexp_sqrt2(self) -> (Self, Self) {
            let bits = _mm512_castpd_si512(self.0);
            let e_bits = _mm512_or_si512(
                _mm512_srli_epi64::<52>(bits),
                _mm512_set1_epi64(0x4330_0000_0000_0000_u64 as i64),
            );
            let mut ef = _mm512_sub_pd(
                _mm512_castsi512_pd(e_bits),
                _mm512_set1_pd(4_503_599_627_371_519.0),
            );
            let m_bits = _mm512_or_si512(
                _mm512_and_si512(bits, _mm512_set1_epi64(0x000f_ffff_ffff_ffff)),
                _mm512_set1_epi64(0x3ff0_0000_0000_0000),
            );
            let mut m = _mm512_castsi512_pd(m_bits);
            let gt = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(m, _mm512_set1_pd(core::f64::consts::SQRT_2));

            m = _mm512_mask_mul_pd(m, gt, m, _mm512_set1_pd(0.5));
            ef = _mm512_mask_add_pd(ef, gt, ef, _mm512_set1_pd(1.0));

            (Self(ef), Self(m))
        }

        #[target_feature(enable = "avx512f,avx2,fma")]
        #[inline]
        fn sin_cos_quadrant(k: Self, s: Self, c: Self) -> (Self, Self) {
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
        fn cmplt(self, rhs: Self) -> __mmask8 {
            _mm512_cmp_pd_mask::<_CMP_LT_OQ>(self.0, rhs.0)
        }

        #[target_feature(enable = "avx512f,avx2,fma")]
        #[inline]
        fn cmple(self, rhs: Self) -> __mmask8 {
            _mm512_cmp_pd_mask::<_CMP_LE_OQ>(self.0, rhs.0)
        }

        #[target_feature(enable = "avx512f,avx2,fma")]
        #[inline]
        fn cmpgt(self, rhs: Self) -> __mmask8 {
            _mm512_cmp_pd_mask::<_CMP_GT_OQ>(self.0, rhs.0)
        }

        #[target_feature(enable = "avx512f,avx2,fma")]
        #[inline]
        fn cmpge(self, rhs: Self) -> __mmask8 {
            _mm512_cmp_pd_mask::<_CMP_GE_OQ>(self.0, rhs.0)
        }

        #[target_feature(enable = "avx512f,avx2,fma")]
        #[inline]
        fn cmpeq(self, rhs: Self) -> __mmask8 {
            _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(self.0, rhs.0)
        }

        #[target_feature(enable = "avx512f,avx2,fma")]
        #[inline]
        fn mask_and(a: __mmask8, b: __mmask8) -> __mmask8 {
            a & b
        }

        #[target_feature(enable = "avx512f,avx2,fma")]
        #[inline]
        fn mask_all_true(m: __mmask8) -> bool {
            m == 0xFF
        }

        #[target_feature(enable = "avx512f,avx2,fma")]
        #[inline]
        fn select(m: __mmask8, if_true: Self, if_false: Self) -> Self {
            Self(_mm512_mask_mov_pd(if_false.0, m, if_true.0))
        }
    }

    #[derive(Clone, Copy)]
    struct Avx512F32(__m512);

    impl Avx512F32 {
        const LANES: usize = 16;

        #[target_feature(enable = "avx512f,avx2,fma")]
        #[inline]
        fn splat(v: f32) -> Self {
            Self(_mm512_set1_ps(v))
        }

        #[target_feature(enable = "avx512f,avx2,fma")]
        #[inline]
        fn load_chunk(c: &[f32; 16]) -> Self {
            // SAFETY: `c` holds 16 `f32` elements for one unaligned 512-bit load.
            unsafe { Self(_mm512_loadu_ps(c.as_ptr())) }
        }

        #[target_feature(enable = "avx512f,avx2,fma")]
        #[inline]
        fn store_chunk(self, c: &mut [f32; 16]) {
            // SAFETY: `c` holds 16 `f32` elements for one unaligned 512-bit store.
            unsafe { _mm512_storeu_ps(c.as_mut_ptr(), self.0) }
        }

        #[target_feature(enable = "avx512f,avx2,fma")]
        #[inline]
        fn add(self, rhs: Self) -> Self {
            Self(_mm512_add_ps(self.0, rhs.0))
        }

        #[target_feature(enable = "avx512f,avx2,fma")]
        #[inline]
        fn sub(self, rhs: Self) -> Self {
            Self(_mm512_sub_ps(self.0, rhs.0))
        }

        #[target_feature(enable = "avx512f,avx2,fma")]
        #[inline]
        fn mul(self, rhs: Self) -> Self {
            Self(_mm512_mul_ps(self.0, rhs.0))
        }

        #[target_feature(enable = "avx512f,avx2,fma")]
        #[inline]
        fn div(self, rhs: Self) -> Self {
            Self(_mm512_div_ps(self.0, rhs.0))
        }

        #[target_feature(enable = "avx512f,avx2,fma")]
        #[inline]
        fn fmadd(self, b: Self, c: Self) -> Self {
            Self(_mm512_fmadd_ps(self.0, b.0, c.0))
        }

        #[target_feature(enable = "avx512f,avx2,fma")]
        #[inline]
        fn sqrt(self) -> Self {
            Self(_mm512_sqrt_ps(self.0))
        }

        #[target_feature(enable = "avx512f,avx2,fma")]
        #[inline]
        fn neg(self) -> Self {
            let sign_bit = _mm512_set1_epi32((1_u32 << 31) as i32);
            Self(_mm512_castsi512_ps(_mm512_xor_si512(
                _mm512_castps_si512(self.0),
                sign_bit,
            )))
        }

        #[target_feature(enable = "avx512f,avx2,fma")]
        #[inline]
        fn abs(self) -> Self {
            let mask = _mm512_set1_epi32((!(1_u32 << 31)) as i32);
            Self(_mm512_castsi512_ps(_mm512_and_si512(
                _mm512_castps_si512(self.0),
                mask,
            )))
        }

        #[target_feature(enable = "avx512f,avx2,fma")]
        #[inline]
        fn copysign(self, sign: Self) -> Self {
            let mag_mask = _mm512_set1_epi32((!(1_u32 << 31)) as i32);
            let sign_mask = _mm512_set1_epi32((1_u32 << 31) as i32);
            let mag = _mm512_and_si512(_mm512_castps_si512(self.0), mag_mask);
            let sgn = _mm512_and_si512(_mm512_castps_si512(sign.0), sign_mask);

            Self(_mm512_castsi512_ps(_mm512_or_si512(mag, sgn)))
        }

        #[target_feature(enable = "avx512f,avx2,fma")]
        #[inline]
        fn round_nearest(self) -> Self {
            Self(_mm512_roundscale_ps::<0x08>(self.0))
        }

        #[target_feature(enable = "avx512f,avx2,fma")]
        #[inline]
        fn exp2_int(k: Self) -> Self {
            let shifted = _mm512_add_ps(k.0, _mm512_set1_ps(8_388_735.0));
            let bits = _mm512_slli_epi32::<23>(_mm512_castps_si512(shifted));

            Self(_mm512_castsi512_ps(bits))
        }

        #[target_feature(enable = "avx512f,avx2,fma")]
        #[inline]
        fn frexp_sqrt2(self) -> (Self, Self) {
            let bits = _mm512_castps_si512(self.0);
            let e_bits = _mm512_or_si512(
                _mm512_srli_epi32::<23>(bits),
                _mm512_set1_epi32(0x4b00_0000),
            );
            let mut ef = _mm512_sub_ps(_mm512_castsi512_ps(e_bits), _mm512_set1_ps(8_388_735.0));
            let m_bits = _mm512_or_si512(
                _mm512_and_si512(bits, _mm512_set1_epi32(0x007f_ffff)),
                _mm512_set1_epi32(0x3f80_0000),
            );
            let mut m = _mm512_castsi512_ps(m_bits);
            let gt = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(m, _mm512_set1_ps(core::f32::consts::SQRT_2));

            m = _mm512_mask_mul_ps(m, gt, m, _mm512_set1_ps(0.5));
            ef = _mm512_mask_add_ps(ef, gt, ef, _mm512_set1_ps(1.0));

            (Self(ef), Self(m))
        }

        #[target_feature(enable = "avx512f,avx2,fma")]
        #[inline]
        fn sin_cos_quadrant(k: Self, s: Self, c: Self) -> (Self, Self) {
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
        fn cmplt(self, rhs: Self) -> __mmask16 {
            _mm512_cmp_ps_mask::<_CMP_LT_OQ>(self.0, rhs.0)
        }

        #[target_feature(enable = "avx512f,avx2,fma")]
        #[inline]
        fn cmple(self, rhs: Self) -> __mmask16 {
            _mm512_cmp_ps_mask::<_CMP_LE_OQ>(self.0, rhs.0)
        }

        #[target_feature(enable = "avx512f,avx2,fma")]
        #[inline]
        fn cmpgt(self, rhs: Self) -> __mmask16 {
            _mm512_cmp_ps_mask::<_CMP_GT_OQ>(self.0, rhs.0)
        }

        #[target_feature(enable = "avx512f,avx2,fma")]
        #[inline]
        fn cmpge(self, rhs: Self) -> __mmask16 {
            _mm512_cmp_ps_mask::<_CMP_GE_OQ>(self.0, rhs.0)
        }

        #[target_feature(enable = "avx512f,avx2,fma")]
        #[inline]
        fn cmpeq(self, rhs: Self) -> __mmask16 {
            _mm512_cmp_ps_mask::<_CMP_EQ_OQ>(self.0, rhs.0)
        }

        #[target_feature(enable = "avx512f,avx2,fma")]
        #[inline]
        fn mask_and(a: __mmask16, b: __mmask16) -> __mmask16 {
            a & b
        }

        #[target_feature(enable = "avx512f,avx2,fma")]
        #[inline]
        fn mask_all_true(m: __mmask16) -> bool {
            m == 0xFFFF
        }

        #[target_feature(enable = "avx512f,avx2,fma")]
        #[inline]
        fn select(m: __mmask16, if_true: Self, if_false: Self) -> Self {
            Self(_mm512_mask_mov_ps(if_false.0, m, if_true.0))
        }
    }

    impl_elem_f64_kernels!(Avx512F64, pub(super), #[target_feature(enable = "avx512f,avx2,fma")]);
    impl_elem_f32_kernels!(Avx512F32, pub(super), #[target_feature(enable = "avx512f,avx2,fma")]);
}

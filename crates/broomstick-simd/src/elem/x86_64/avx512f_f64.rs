//! Baseline `x86_64` AVX-512F + AVX2 + FMA `f64` vectorized elementary kernels (4-way ZMM ILP).
#![deny(unsafe_op_in_unsafe_fn)]

use core::arch::x86_64::*;

use super::avx2;
use super::avx512_common::{
    EXP_LIMIT_F64, FRAC_2_PI_F64, LN2_HI_F64, LN2_LO_F64, LOG2_E_F64, PIO2_1_F64, PIO2_2_F64,
    PIO2_3_F64, TRIG_LIMIT_F64,
};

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
    fn load4(c: &[f64; 32]) -> [Self; 4] {
        let p = c.as_ptr();
        // SAFETY: `c` holds 32 `f64` elements for four independent unaligned 512-bit loads.
        unsafe {
            [
                Self(_mm512_loadu_pd(p)),
                Self(_mm512_loadu_pd(p.add(8))),
                Self(_mm512_loadu_pd(p.add(16))),
                Self(_mm512_loadu_pd(p.add(24))),
            ]
        }
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    #[inline]
    fn store4(v: [Self; 4], c: &mut [f64; 32]) {
        let p = c.as_mut_ptr();
        // SAFETY: `c` holds 32 `f64` elements for four independent unaligned 512-bit stores.
        unsafe {
            _mm512_storeu_pd(p, v[0].0);
            _mm512_storeu_pd(p.add(8), v[1].0);
            _mm512_storeu_pd(p.add(16), v[2].0);
            _mm512_storeu_pd(p.add(24), v[3].0);
        }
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
    fn fnmadd(self, b: Self, c: Self) -> Self {
        Self(_mm512_fnmadd_pd(self.0, b.0, c.0))
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    #[inline]
    fn sqrt(self) -> Self {
        Self(_mm512_sqrt_pd(self.0))
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    #[inline]
    fn max_zero(self) -> Self {
        Self(_mm512_max_pd(self.0, _mm512_setzero_pd()))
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
        let sign_mask = _mm512_set1_epi64((1_u64 << 63) as i64);
        Self(_mm512_castsi512_pd(_mm512_ternarylogic_epi64::<0xD8>(
            _mm512_castpd_si512(self.0),
            _mm512_castpd_si512(sign.0),
            sign_mask,
        )))
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    #[inline]
    fn round_nearest(self) -> Self {
        Self(_mm512_roundscale_pd::<0x08>(self.0))
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    #[inline]
    fn scalef(self, k: Self) -> Self {
        Self(_mm512_scalef_pd(self.0, k.0))
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    #[inline]
    fn exp2_int(k: Self) -> Self {
        Self(_mm512_scalef_pd(_mm512_set1_pd(1.0), k.0))
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    #[inline]
    fn frexp_sqrt2(self) -> (Self, Self) {
        let mut ef = _mm512_getexp_pd(self.0);
        let mut m = _mm512_getmant_pd::<_MM_MANT_NORM_1_2, _MM_MANT_SIGN_ZERO>(self.0);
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
    fn is_neg_zero(self) -> __mmask8 {
        _mm512_cmpeq_epi64_mask(
            _mm512_castpd_si512(self.0),
            _mm512_set1_epi64((1_u64 << 63) as i64),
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

mod single {
    use super::Avx512F64;

    impl_elem_f64_kernels!(Avx512F64, pub(in crate::elem::x86_64), #[target_feature(enable = "avx512f,avx2,fma")]);
}

pub(in crate::elem::x86_64) use single::{
    atan2_f64, erf_f64, exp_expm1_f64, hypot_f64, normal_cdf_f64, normal_inv_cdf_f64,
    softplus_sigmoid_f64, tanh_sech2_f64,
};

macro_rules! impl_avx512f_tail_unary {
    ($tail_fn:ident, $cold_fn:ident, $single_fn:ident, $avx2_fn:ident) => {
        #[inline(never)]
        #[target_feature(enable = "avx512f,avx2,fma")]
        fn $tail_fn(src: &[f64], dst: &mut [f64]) {
            let n_vec = (src.len() / 8) * 8;
            if n_vec > 0 {
                single::$single_fn(&src[..n_vec], &mut dst[..n_vec]);
            }
            if n_vec < src.len() {
                avx2::$avx2_fn(&src[n_vec..], &mut dst[n_vec..]);
            }
        }

        #[cold]
        #[inline(never)]
        #[target_feature(enable = "avx512f,avx2,fma")]
        fn $cold_fn(src: &[f64], dst: &mut [f64]) {
            single::$single_fn(src, dst);
        }
    };
}

impl_avx512f_tail_unary!(exp_tail_f64, exp_cold_f64, exp_f64, exp_f64);
impl_avx512f_tail_unary!(expm1_tail_f64, expm1_cold_f64, expm1_f64, expm1_f64);
impl_avx512f_tail_unary!(ln_tail_f64, ln_cold_f64, ln_f64, ln_f64);
impl_avx512f_tail_unary!(ln_1p_tail_f64, ln_1p_cold_f64, ln_1p_f64, ln_1p_f64);
impl_avx512f_tail_unary!(
    softplus_tail_f64,
    softplus_cold_f64,
    softplus_f64,
    softplus_f64
);

#[inline(never)]
#[target_feature(enable = "avx512f,avx2,fma")]
fn tanh_tail_f64(src: &[f64], dst: &mut [f64]) {
    let n_vec = (src.len() / 8) * 8;
    if n_vec > 0 {
        single::tanh_f64(&src[..n_vec], &mut dst[..n_vec]);
    }
    if n_vec < src.len() {
        avx2::tanh_f64(&src[n_vec..], &mut dst[n_vec..]);
    }
}

#[inline(never)]
#[target_feature(enable = "avx512f,avx2,fma")]
fn sqrt_tail_f64(src: &[f64], dst: &mut [f64]) {
    let n_vec = (src.len() / 8) * 8;
    if n_vec > 0 {
        single::sqrt_f64(&src[..n_vec], &mut dst[..n_vec]);
    }
    if n_vec < src.len() {
        avx2::sqrt_f64(&src[n_vec..], &mut dst[n_vec..]);
    }
}

#[inline(never)]
#[target_feature(enable = "avx512f,avx2,fma")]
fn recip_sqrt_tail_f64(src: &[f64], dst: &mut [f64]) {
    let n_vec = (src.len() / 8) * 8;
    if n_vec > 0 {
        single::recip_sqrt_f64(&src[..n_vec], &mut dst[..n_vec]);
    }
    if n_vec < src.len() {
        avx2::recip_sqrt_f64(&src[n_vec..], &mut dst[n_vec..]);
    }
}

#[inline(never)]
#[target_feature(enable = "avx512f,avx2,fma")]
fn sin_cos_tail_f64(src: &[f64], sin_dst: &mut [f64], cos_dst: &mut [f64]) {
    let n_vec = (src.len() / 8) * 8;
    if n_vec > 0 {
        single::sin_cos_f64(&src[..n_vec], &mut sin_dst[..n_vec], &mut cos_dst[..n_vec]);
    }
    if n_vec < src.len() {
        avx2::sin_cos_f64(&src[n_vec..], &mut sin_dst[n_vec..], &mut cos_dst[n_vec..]);
    }
}

#[cold]
#[inline(never)]
#[target_feature(enable = "avx512f,avx2,fma")]
fn sin_cos_cold_f64(src: &[f64], sin_dst: &mut [f64], cos_dst: &mut [f64]) {
    single::sin_cos_f64(src, sin_dst, cos_dst);
}

#[inline(never)]
#[target_feature(enable = "avx512f,avx2,fma")]
fn limexp_tail_f64(src: &[f64], dst: &mut [f64], x_max: f64) {
    let n_vec = (src.len() / 8) * 8;
    if n_vec > 0 {
        single::limexp_f64(&src[..n_vec], &mut dst[..n_vec], x_max);
    }
    if n_vec < src.len() {
        avx2::limexp_f64(&src[n_vec..], &mut dst[n_vec..], x_max);
    }
}

#[cold]
#[inline(never)]
#[target_feature(enable = "avx512f,avx2,fma")]
fn limexp_cold_f64(src: &[f64], dst: &mut [f64], x_max: f64) {
    single::limexp_f64(src, dst, x_max);
}

#[target_feature(enable = "avx512f,avx2,fma")]
#[inline]
fn exp_m1_poly_f64_x4(r: [Avx512F64; 4]) -> [Avx512F64; 4] {
    let r2 = bin4!(r, mul, r);
    let r4 = bin4!(r2, mul, r2);

    let p01 = fma4ss!(r, Avx512F64::splat(1.0 / 6.0), Avx512F64::splat(0.5));
    let p23 = fma4ss!(
        r,
        Avx512F64::splat(1.0 / 120.0),
        Avx512F64::splat(1.0 / 24.0)
    );
    let q0 = fma4!(r2, p23, p01);

    let p45 = fma4ss!(
        r,
        Avx512F64::splat(1.0 / 5_040.0),
        Avx512F64::splat(1.0 / 720.0)
    );
    let p67 = fma4ss!(
        r,
        Avx512F64::splat(1.0 / 362_880.0),
        Avx512F64::splat(1.0 / 40_320.0)
    );
    let q1 = fma4!(r2, p67, p45);
    let q_lo = fma4!(r4, q1, q0);

    let p89 = fma4ss!(
        r,
        Avx512F64::splat(1.0 / 39_916_800.0),
        Avx512F64::splat(1.0 / 3_628_800.0)
    );
    let pab = fma4ss!(
        r,
        Avx512F64::splat(1.0 / 6_227_020_800.0),
        Avx512F64::splat(1.0 / 479_001_600.0)
    );
    let q2 = fma4!(r2, pab, p89);

    let pcd = fma4ss!(
        r,
        Avx512F64::splat(1.0 / 1_307_674_368_000.0),
        Avx512F64::splat(1.0 / 87_178_291_200.0)
    );
    let q_hi = fma4!(r4, pcd, q2);

    let r8 = bin4!(r4, mul, r4);
    let q = fma4!(r8, q_hi, q_lo);

    fma4!(r2, q, r)
}

#[target_feature(enable = "avx512f,avx2,fma")]
#[inline]
fn exp_core_f64_x4(x: [Avx512F64; 4]) -> [Avx512F64; 4] {
    let log2_e = Avx512F64::splat(LOG2_E_F64);
    let k = [
        x[0].mul(log2_e).round_nearest(),
        x[1].mul(log2_e).round_nearest(),
        x[2].mul(log2_e).round_nearest(),
        x[3].mul(log2_e).round_nearest(),
    ];
    let ln2_hi = Avx512F64::splat(LN2_HI_F64);
    let ln2_lo = Avx512F64::splat(LN2_LO_F64);
    let r = [
        k[0].fnmadd(ln2_lo, k[0].fnmadd(ln2_hi, x[0])),
        k[1].fnmadd(ln2_lo, k[1].fnmadd(ln2_hi, x[1])),
        k[2].fnmadd(ln2_lo, k[2].fnmadd(ln2_hi, x[2])),
        k[3].fnmadd(ln2_lo, k[3].fnmadd(ln2_hi, x[3])),
    ];
    let poly = bin4s!(exp_m1_poly_f64_x4(r), add, Avx512F64::splat(1.0));

    bin4!(poly, scalef, k)
}

#[target_feature(enable = "avx512f,avx2,fma")]
#[inline]
fn ln_m_poly_f64_x4(z: [Avx512F64; 4]) -> [Avx512F64; 4] {
    let z2 = bin4!(z, mul, z);

    let c5 = Avx512F64::splat(1.0 / 5.0);
    let c3 = Avx512F64::splat(1.0 / 3.0);
    let c9 = Avx512F64::splat(1.0 / 9.0);
    let c7 = Avx512F64::splat(1.0 / 7.0);
    let q0 = [
        z2[0].fmadd(z[0].fmadd(c9, c7), z[0].fmadd(c5, c3)),
        z2[1].fmadd(z[1].fmadd(c9, c7), z[1].fmadd(c5, c3)),
        z2[2].fmadd(z[2].fmadd(c9, c7), z[2].fmadd(c5, c3)),
        z2[3].fmadd(z[3].fmadd(c9, c7), z[3].fmadd(c5, c3)),
    ];

    let c13 = Avx512F64::splat(1.0 / 13.0);
    let c11 = Avx512F64::splat(1.0 / 11.0);
    let c17 = Avx512F64::splat(1.0 / 17.0);
    let c15 = Avx512F64::splat(1.0 / 15.0);
    let q1 = [
        z2[0].fmadd(z[0].fmadd(c17, c15), z[0].fmadd(c13, c11)),
        z2[1].fmadd(z[1].fmadd(c17, c15), z[1].fmadd(c13, c11)),
        z2[2].fmadd(z[2].fmadd(c17, c15), z[2].fmadd(c13, c11)),
        z2[3].fmadd(z[3].fmadd(c17, c15), z[3].fmadd(c13, c11)),
    ];

    let p89 = fma4ss!(
        z,
        Avx512F64::splat(1.0 / 21.0),
        Avx512F64::splat(1.0 / 19.0)
    );
    let z4 = bin4!(z2, mul, z2);
    let acc = fma4!(z4, fma4!(z4, p89, q1), q0);
    let two_z = bin4s!(z, mul, Avx512F64::splat(2.0));

    bin4!(two_z, mul, acc)
}

#[target_feature(enable = "avx512f,avx2,fma")]
#[inline]
fn ln_core_f64_x4(x: [Avx512F64; 4]) -> [Avx512F64; 4] {
    let (ef0, m0) = x[0].frexp_sqrt2();
    let (ef1, m1) = x[1].frexp_sqrt2();
    let (ef2, m2) = x[2].frexp_sqrt2();
    let (ef3, m3) = x[3].frexp_sqrt2();
    let ef = [ef0, ef1, ef2, ef3];
    let m = [m0, m1, m2, m3];

    let f = bin4s!(m, sub, Avx512F64::splat(1.0));
    let den = bin4s!(f, add, Avx512F64::splat(2.0));
    let s = bin4!(f, div, den);
    let z = bin4!(s, mul, s);
    let poly = ln_m_poly_f64_x4(z);

    let hfsq = bin4!(bin4s!(f, mul, Avx512F64::splat(0.5)), mul, f);
    let s_term = bin4!(s, mul, bin4!(hfsq, add, poly));
    let corr = fma4sc!(ef, Avx512F64::splat(LN2_LO_F64), s_term);
    let body = bin4!(f, sub, bin4!(hfsq, sub, corr));

    fma4sc!(ef, Avx512F64::splat(LN2_HI_F64), body)
}

#[target_feature(enable = "avx512f,avx2,fma")]
#[inline]
fn ln_1p_core_f64_x4(x: [Avx512F64; 4]) -> [Avx512F64; 4] {
    let neg_zero_mask = map4!(x, is_neg_zero);
    let ax = map4!(x, abs);
    let is_small = bin4s!(ax, cmple, Avx512F64::splat(0.29));
    let one = Avx512F64::splat(1.0);
    let zero = Avx512F64::splat(0.0);

    let u_raw = bin4s!(x, add, one);
    let u = sel4ts!(Avx512F64, is_small, one, u_raw);

    let (ef0, m0) = u[0].frexp_sqrt2();
    let (ef1, m1) = u[1].frexp_sqrt2();
    let (ef2, m2) = u[2].frexp_sqrt2();
    let (ef3, m3) = u[3].frexp_sqrt2();
    let ef = sel4ts!(Avx512F64, is_small, zero, [ef0, ef1, ef2, ef3]);
    let m_sub = bin4s!([m0, m1, m2, m3], sub, one);
    let f = sel4!(Avx512F64, is_small, x, m_sub);

    let big = bin4s!(ax, cmpge, one);
    let c_big = bin4s!(bin4!(x, sub, u_raw), add, one);
    let c_sm = [
        one.sub(u_raw[0]).add(x[0]),
        one.sub(u_raw[1]).add(x[1]),
        one.sub(u_raw[2]).add(x[2]),
        one.sub(u_raw[3]).add(x[3]),
    ];
    let c = sel4!(Avx512F64, big, c_big, c_sm);
    let c_over_u = sel4ts!(Avx512F64, is_small, zero, bin4!(c, div, u));

    let s = bin4!(f, div, bin4s!(f, add, Avx512F64::splat(2.0)));
    let poly = ln_m_poly_f64_x4(bin4!(s, mul, s));
    let hfsq = bin4!(bin4s!(f, mul, Avx512F64::splat(0.5)), mul, f);
    let s_term = bin4!(s, mul, bin4!(hfsq, add, poly));
    let corr = bin4!(
        fma4sc!(ef, Avx512F64::splat(LN2_LO_F64), s_term),
        add,
        c_over_u
    );
    let body = bin4!(f, sub, bin4!(hfsq, sub, corr));
    let res = fma4sc!(ef, Avx512F64::splat(LN2_HI_F64), body);

    sel4ts!(Avx512F64, neg_zero_mask, Avx512F64::splat(-0.0), res)
}

#[target_feature(enable = "avx512f,avx2,fma")]
#[inline]
fn ln_1p_unit_f64_x4(e: [Avx512F64; 4]) -> [Avx512F64; 4] {
    let is_small = bin4s!(e, cmple, Avx512F64::splat(0.29));

    if (is_small[0] & is_small[1] & is_small[2] & is_small[3]) == 0xFF {
        let s = bin4!(e, div, bin4s!(e, add, Avx512F64::splat(2.0)));
        let poly = ln_m_poly_f64_x4(bin4!(s, mul, s));
        let hfsq = bin4!(bin4s!(e, mul, Avx512F64::splat(0.5)), mul, e);
        let corr = bin4!(s, mul, bin4!(hfsq, add, poly));

        return bin4!(e, sub, bin4!(hfsq, sub, corr));
    }

    let one = Avx512F64::splat(1.0);
    let zero = Avx512F64::splat(0.0);
    let u_raw = bin4s!(e, add, one);
    let u = sel4ts!(Avx512F64, is_small, one, u_raw);

    let gt = bin4s!(u, cmpgt, Avx512F64::splat(core::f64::consts::SQRT_2));
    let ef = [
        Avx512F64::select(gt[0], one, zero),
        Avx512F64::select(gt[1], one, zero),
        Avx512F64::select(gt[2], one, zero),
        Avx512F64::select(gt[3], one, zero),
    ];
    let m_half = bin4s!(u, mul, Avx512F64::splat(0.5));
    let m = sel4!(Avx512F64, gt, m_half, u);
    let f = sel4!(Avx512F64, is_small, e, bin4s!(m, sub, one));

    let c = [
        one.sub(u_raw[0]).add(e[0]),
        one.sub(u_raw[1]).add(e[1]),
        one.sub(u_raw[2]).add(e[2]),
        one.sub(u_raw[3]).add(e[3]),
    ];
    let c_over_u = sel4ts!(Avx512F64, is_small, zero, bin4!(c, div, u));

    let s = bin4!(f, div, bin4s!(f, add, Avx512F64::splat(2.0)));
    let poly = ln_m_poly_f64_x4(bin4!(s, mul, s));
    let hfsq = bin4!(bin4s!(f, mul, Avx512F64::splat(0.5)), mul, f);
    let s_term = bin4!(s, mul, bin4!(hfsq, add, poly));
    let corr = bin4!(
        fma4sc!(ef, Avx512F64::splat(LN2_LO_F64), s_term),
        add,
        c_over_u
    );
    let body = bin4!(f, sub, bin4!(hfsq, sub, corr));

    fma4sc!(ef, Avx512F64::splat(LN2_HI_F64), body)
}

#[target_feature(enable = "avx512f,avx2,fma")]
#[inline]
pub(super) fn exp_f64(src: &[f64], dst: &mut [f64]) {
    assert_eq!(src.len(), dst.len());

    let (src32, src_rem) = src.as_chunks::<32>();
    let (dst32, dst_rem) = dst.as_chunks_mut::<32>();
    let limit = Avx512F64::splat(EXP_LIMIT_F64);

    for (sc, dc) in src32.iter().zip(dst32) {
        let x = Avx512F64::load4(sc);
        let ax = map4!(x, abs);
        let fast = bin4s!(ax, cmple, limit);

        if (fast[0] & fast[1] & fast[2] & fast[3]) == 0xFF {
            Avx512F64::store4(exp_core_f64_x4(x), dc);
        } else {
            exp_cold_f64(sc, dc);
        }
    }

    if !src_rem.is_empty() {
        exp_tail_f64(src_rem, dst_rem);
    }
}

#[target_feature(enable = "avx512f,avx2,fma")]
#[inline]
pub(super) fn expm1_f64(src: &[f64], dst: &mut [f64]) {
    assert_eq!(src.len(), dst.len());

    let (src32, src_rem) = src.as_chunks::<32>();
    let (dst32, dst_rem) = dst.as_chunks_mut::<32>();
    let limit = Avx512F64::splat(EXP_LIMIT_F64);
    let small_bound = Avx512F64::splat(0.55);
    let zero = Avx512F64::splat(0.0);
    let one = Avx512F64::splat(1.0);
    let neg_one = Avx512F64::splat(-1.0);
    let k_lo = Avx512F64::splat(-54.0);
    let k_hi = Avx512F64::splat(54.0);
    let log2_e = Avx512F64::splat(LOG2_E_F64);
    let ln2_hi = Avx512F64::splat(LN2_HI_F64);
    let ln2_lo = Avx512F64::splat(LN2_LO_F64);

    for (sc, dc) in src32.iter().zip(dst32) {
        let x = Avx512F64::load4(sc);
        let ax = map4!(x, abs);
        let fast = bin4s!(ax, cmple, limit);

        if (fast[0] & fast[1] & fast[2] & fast[3]) == 0xFF {
            let neg_zero_mask = map4!(x, is_neg_zero);
            let is_small = bin4s!(ax, cmple, small_bound);
            let k_raw = [
                x[0].mul(log2_e).round_nearest(),
                x[1].mul(log2_e).round_nearest(),
                x[2].mul(log2_e).round_nearest(),
                x[3].mul(log2_e).round_nearest(),
            ];
            let k = sel4ts!(Avx512F64, is_small, zero, k_raw);
            let r_red = [
                k[0].fnmadd(ln2_lo, k[0].fnmadd(ln2_hi, x[0])),
                k[1].fnmadd(ln2_lo, k[1].fnmadd(ln2_hi, x[1])),
                k[2].fnmadd(ln2_lo, k[2].fnmadd(ln2_hi, x[2])),
                k[3].fnmadd(ln2_lo, k[3].fnmadd(ln2_hi, x[3])),
            ];
            let r = sel4!(Avx512F64, is_small, x, r_red);
            let p = exp_m1_poly_f64_x4(r);
            let s = [
                Avx512F64::exp2_int(k[0]),
                Avx512F64::exp2_int(k[1]),
                Avx512F64::exp2_int(k[2]),
                Avx512F64::exp2_int(k[3]),
            ];

            let mid = fma4!(s, p, bin4s!(s, sub, one));
            let hi = fma4!(s, p, s);
            let ge_hi = bin4s!(k, cmpge, k_hi);
            let le_lo = bin4s!(k, cmple, k_lo);
            let big = sel4ts!(Avx512F64, le_lo, neg_one, sel4!(Avx512F64, ge_hi, hi, mid));
            let val = sel4!(Avx512F64, is_small, p, big);
            let res = sel4ts!(Avx512F64, neg_zero_mask, Avx512F64::splat(-0.0), val);

            Avx512F64::store4(res, dc);
        } else {
            expm1_cold_f64(sc, dc);
        }
    }

    if !src_rem.is_empty() {
        expm1_tail_f64(src_rem, dst_rem);
    }
}

#[target_feature(enable = "avx512f,avx2,fma")]
#[inline]
pub(super) fn ln_f64(src: &[f64], dst: &mut [f64]) {
    assert_eq!(src.len(), dst.len());

    let (src32, src_rem) = src.as_chunks::<32>();
    let (dst32, dst_rem) = dst.as_chunks_mut::<32>();
    let lo = Avx512F64::splat(f64::MIN_POSITIVE);
    let hi = Avx512F64::splat(f64::MAX);

    for (sc, dc) in src32.iter().zip(dst32) {
        let x = Avx512F64::load4(sc);
        let fast0 = x[0].cmpge(lo) & x[0].cmple(hi);
        let fast1 = x[1].cmpge(lo) & x[1].cmple(hi);
        let fast2 = x[2].cmpge(lo) & x[2].cmple(hi);
        let fast3 = x[3].cmpge(lo) & x[3].cmple(hi);

        if (fast0 & fast1 & fast2 & fast3) == 0xFF {
            Avx512F64::store4(ln_core_f64_x4(x), dc);
        } else {
            ln_cold_f64(sc, dc);
        }
    }

    if !src_rem.is_empty() {
        ln_tail_f64(src_rem, dst_rem);
    }
}

#[target_feature(enable = "avx512f,avx2,fma")]
#[inline]
pub(super) fn ln_1p_f64(src: &[f64], dst: &mut [f64]) {
    assert_eq!(src.len(), dst.len());

    let (src32, src_rem) = src.as_chunks::<32>();
    let (dst32, dst_rem) = dst.as_chunks_mut::<32>();
    let lo = Avx512F64::splat(-1.0);
    let hi = Avx512F64::splat(1.0e300);

    for (sc, dc) in src32.iter().zip(dst32) {
        let x = Avx512F64::load4(sc);
        let fast0 = x[0].cmpgt(lo) & x[0].cmple(hi);
        let fast1 = x[1].cmpgt(lo) & x[1].cmple(hi);
        let fast2 = x[2].cmpgt(lo) & x[2].cmple(hi);
        let fast3 = x[3].cmpgt(lo) & x[3].cmple(hi);

        if (fast0 & fast1 & fast2 & fast3) == 0xFF {
            Avx512F64::store4(ln_1p_core_f64_x4(x), dc);
        } else {
            ln_1p_cold_f64(sc, dc);
        }
    }

    if !src_rem.is_empty() {
        ln_1p_tail_f64(src_rem, dst_rem);
    }
}

#[target_feature(enable = "avx512f,avx2,fma")]
#[inline]
pub(super) fn sin_cos_f64(src: &[f64], sin_dst: &mut [f64], cos_dst: &mut [f64]) {
    assert_eq!(src.len(), sin_dst.len());
    assert_eq!(src.len(), cos_dst.len());

    let (src32, src_rem) = src.as_chunks::<32>();
    let (sin32, sin_rem) = sin_dst.as_chunks_mut::<32>();
    let (cos32, cos_rem) = cos_dst.as_chunks_mut::<32>();
    let limit = Avx512F64::splat(TRIG_LIMIT_F64);
    let zero = Avx512F64::splat(0.0);
    let inv_pio2 = Avx512F64::splat(FRAC_2_PI_F64);
    let pio2_1 = Avx512F64::splat(PIO2_1_F64);
    let pio2_2 = Avx512F64::splat(PIO2_2_F64);
    let pio2_3 = Avx512F64::splat(PIO2_3_F64);

    for ((sc, sdc), cdc) in src32.iter().zip(sin32).zip(cos32) {
        let x = Avx512F64::load4(sc);
        let ax = map4!(x, abs);
        let fast = bin4s!(ax, cmple, limit);

        if (fast[0] & fast[1] & fast[2] & fast[3]) == 0xFF {
            let neg_zero_mask = map4!(x, is_neg_zero);
            let k = [
                x[0].mul(inv_pio2).round_nearest(),
                x[1].mul(inv_pio2).round_nearest(),
                x[2].mul(inv_pio2).round_nearest(),
                x[3].mul(inv_pio2).round_nearest(),
            ];
            let r_red = [
                k[0].fnmadd(pio2_3, k[0].fnmadd(pio2_2, k[0].fnmadd(pio2_1, x[0]))),
                k[1].fnmadd(pio2_3, k[1].fnmadd(pio2_2, k[1].fnmadd(pio2_1, x[1]))),
                k[2].fnmadd(pio2_3, k[2].fnmadd(pio2_2, k[2].fnmadd(pio2_1, x[2]))),
                k[3].fnmadd(pio2_3, k[3].fnmadd(pio2_2, k[3].fnmadd(pio2_1, x[3]))),
            ];
            let k_eq_zero = bin4s!(k, cmpeq, zero);
            let r = sel4!(Avx512F64, k_eq_zero, x, r_red);

            let r2 = bin4!(r, mul, r);
            let r4 = bin4!(r2, mul, r2);

            let s01 = fma4ss!(
                r2,
                Avx512F64::splat(1.0 / 120.0),
                Avx512F64::splat(-1.0 / 6.0)
            );
            let s23 = fma4ss!(
                r2,
                Avx512F64::splat(1.0 / 362_880.0),
                Avx512F64::splat(-1.0 / 5_040.0)
            );
            let qs_lo = fma4!(r4, s23, s01);

            let s45 = fma4ss!(
                r2,
                Avx512F64::splat(1.0 / 6_227_020_800.0),
                Avx512F64::splat(-1.0 / 39_916_800.0)
            );
            let s67 = fma4ss!(
                r2,
                Avx512F64::splat(1.0 / 355_687_428_096_000.0),
                Avx512F64::splat(-1.0 / 1_307_674_368_000.0)
            );
            let qs_hi = fma4!(r4, s67, s45);

            let r8 = bin4!(r4, mul, r4);
            let ps = fma4!(r8, qs_hi, qs_lo);
            let s = fma4!(bin4!(r, mul, r2), ps, r);

            let c01 = fma4ss!(
                r2,
                Avx512F64::splat(-1.0 / 720.0),
                Avx512F64::splat(1.0 / 24.0)
            );
            let c23 = fma4ss!(
                r2,
                Avx512F64::splat(-1.0 / 3_628_800.0),
                Avx512F64::splat(1.0 / 40_320.0)
            );
            let qc_lo = fma4!(r4, c23, c01);

            let c45 = fma4ss!(
                r2,
                Avx512F64::splat(-1.0 / 87_178_291_200.0),
                Avx512F64::splat(1.0 / 479_001_600.0)
            );
            let c6 = Avx512F64::splat(1.0 / 20_922_789_888_000.0);
            let qc_hi = [
                r4[0].fmadd(c6, c45[0]),
                r4[1].fmadd(c6, c45[1]),
                r4[2].fmadd(c6, c45[2]),
                r4[3].fmadd(c6, c45[3]),
            ];

            let pc = fma4!(r8, qc_hi, qc_lo);
            let c_lead = fma4ss!(r2, Avx512F64::splat(-0.5), Avx512F64::splat(1.0));
            let c = fma4!(r4, pc, c_lead);

            let (sr0, cv0) = Avx512F64::sin_cos_quadrant(k[0], s[0], c[0]);
            let (sr1, cv1) = Avx512F64::sin_cos_quadrant(k[1], s[1], c[1]);
            let (sr2, cv2) = Avx512F64::sin_cos_quadrant(k[2], s[2], c[2]);
            let (sr3, cv3) = Avx512F64::sin_cos_quadrant(k[3], s[3], c[3]);

            let sin_v = sel4ts!(
                Avx512F64,
                neg_zero_mask,
                Avx512F64::splat(-0.0),
                [sr0, sr1, sr2, sr3]
            );
            Avx512F64::store4(sin_v, sdc);
            Avx512F64::store4([cv0, cv1, cv2, cv3], cdc);
        } else {
            sin_cos_cold_f64(sc, sdc, cdc);
        }
    }

    if !src_rem.is_empty() {
        sin_cos_tail_f64(src_rem, sin_rem, cos_rem);
    }
}

#[target_feature(enable = "avx512f,avx2,fma")]
#[inline]
pub(super) fn tanh_f64(src: &[f64], dst: &mut [f64]) {
    assert_eq!(src.len(), dst.len());

    let (src32, src_rem) = src.as_chunks::<32>();
    let (dst32, dst_rem) = dst.as_chunks_mut::<32>();
    let zero = Avx512F64::splat(0.0);
    let one = Avx512F64::splat(1.0);
    let two = Avx512F64::splat(2.0);
    let small_bound = Avx512F64::splat(0.6);
    let sat_bound = Avx512F64::splat(20.0);

    for (sc, dc) in src32.iter().zip(dst32) {
        let x = Avx512F64::load4(sc);
        let ax = map4!(x, abs);
        let is_small = bin4s!(ax, cmple, small_bound);
        let is_sat = bin4s!(ax, cmpge, sat_bound);

        if (is_small[0] & is_small[1] & is_small[2] & is_small[3]) == 0xFF {
            let z = bin4!(ax, mul, ax);
            let p = fma4ss!(
                z,
                Avx512F64::splat(-4.933_338_266_671_6e-7),
                Avx512F64::splat(-0.000_293_040_293_040_293_04)
            );
            let p = fma4!(z, p, [Avx512F64::splat(-0.022_222_222_222_222_223); 4]);
            let p = fma4!(z, p, [Avx512F64::splat(-1.0 / 3.0); 4]);

            let q = fma4ss!(
                z,
                Avx512F64::splat(4.933_338_266_671_6e-7),
                Avx512F64::splat(0.000_310_800_310_800_310_8)
            );
            let q = fma4!(z, q, [Avx512F64::splat(0.025_641_025_641_025_64); 4]);
            let q = fma4!(z, q, [Avx512F64::splat(0.466_666_666_666_666_7); 4]);
            let q = fma4!(z, q, [one; 4]);

            let quot = bin4!(p, div, q);
            let mag = fma4!(bin4!(ax, mul, z), quot, ax);
            let res = bin4!(mag, copysign, x);
            Avx512F64::store4(res, dc);
            continue;
        }

        if (is_small[0] | is_small[1] | is_small[2] | is_small[3]) == 0 {
            let u = sel4ts!(Avx512F64, is_sat, zero, bin4s!(ax, mul, two));
            let e = exp_core_f64_x4(u);
            let den = bin4s!(e, add, one);
            let quot = [
                two.div(den[0]),
                two.div(den[1]),
                two.div(den[2]),
                two.div(den[3]),
            ];
            let med_mag = [
                one.sub(quot[0]),
                one.sub(quot[1]),
                one.sub(quot[2]),
                one.sub(quot[3]),
            ];
            let mag = sel4ts!(Avx512F64, is_sat, one, med_mag);
            let signed = bin4!(mag, copysign, x);
            let not_nan = bin4!(x, cmpeq, x);
            let res = sel4!(Avx512F64, not_nan, signed, x);
            Avx512F64::store4(res, dc);
            continue;
        }

        let axs = sel4fs!(Avx512F64, is_small, ax, zero);
        let z = bin4!(axs, mul, axs);
        let p = fma4ss!(
            z,
            Avx512F64::splat(-4.933_338_266_671_6e-7),
            Avx512F64::splat(-0.000_293_040_293_040_293_04)
        );
        let p = fma4!(z, p, [Avx512F64::splat(-0.022_222_222_222_222_223); 4]);
        let p = fma4!(z, p, [Avx512F64::splat(-1.0 / 3.0); 4]);

        let q = fma4ss!(
            z,
            Avx512F64::splat(4.933_338_266_671_6e-7),
            Avx512F64::splat(0.000_310_800_310_800_310_8)
        );
        let q = fma4!(z, q, [Avx512F64::splat(0.025_641_025_641_025_64); 4]);
        let q = fma4!(z, q, [Avx512F64::splat(0.466_666_666_666_666_7); 4]);
        let q = fma4!(z, q, [one; 4]);

        let u = sel4ts!(Avx512F64, is_sat, zero, bin4s!(ax, mul, two));
        let e = exp_core_f64_x4(u);
        let num = sel4fs!(Avx512F64, is_small, p, two);
        let den = sel4!(Avx512F64, is_small, q, bin4s!(e, add, one));
        let quot = bin4!(num, div, den);

        let small_mag = fma4!(bin4!(axs, mul, z), quot, axs);
        let med_mag = [
            one.sub(quot[0]),
            one.sub(quot[1]),
            one.sub(quot[2]),
            one.sub(quot[3]),
        ];
        let mag = sel4!(
            Avx512F64,
            is_small,
            small_mag,
            sel4ts!(Avx512F64, is_sat, one, med_mag)
        );
        let signed = bin4!(mag, copysign, x);
        let not_nan = bin4!(x, cmpeq, x);
        let res = sel4!(Avx512F64, not_nan, signed, x);

        Avx512F64::store4(res, dc);
    }

    if !src_rem.is_empty() {
        tanh_tail_f64(src_rem, dst_rem);
    }
}

#[target_feature(enable = "avx512f,avx2,fma")]
#[inline]
pub(super) fn sqrt_f64(src: &[f64], dst: &mut [f64]) {
    assert_eq!(src.len(), dst.len());

    let (src32, src_rem) = src.as_chunks::<32>();
    let (dst32, dst_rem) = dst.as_chunks_mut::<32>();

    for (sc, dc) in src32.iter().zip(dst32) {
        let x = Avx512F64::load4(sc);
        Avx512F64::store4(map4!(x, sqrt), dc);
    }

    if !src_rem.is_empty() {
        sqrt_tail_f64(src_rem, dst_rem);
    }
}

#[target_feature(enable = "avx512f,avx2,fma")]
#[inline]
pub(super) fn recip_sqrt_f64(src: &[f64], dst: &mut [f64]) {
    assert_eq!(src.len(), dst.len());

    let (src32, src_rem) = src.as_chunks::<32>();
    let (dst32, dst_rem) = dst.as_chunks_mut::<32>();
    let zero = Avx512F64::splat(0.0);
    let one = Avx512F64::splat(1.0);
    let neg_half = Avx512F64::splat(-0.5);
    let hi = Avx512F64::splat(1.0e300);

    for (sc, dc) in src32.iter().zip(dst32) {
        let x = Avx512F64::load4(sc);
        let s = map4!(x, sqrt);
        let r = [one.div(s[0]), one.div(s[1]), one.div(s[2]), one.div(s[3])];
        let err_div = [
            s[0].fnmadd(r[0], one),
            s[1].fnmadd(r[1], one),
            s[2].fnmadd(r[2], one),
            s[3].fnmadd(r[3], one),
        ];
        let err_sq = [
            s[0].fnmadd(s[0], x[0]),
            s[1].fnmadd(s[1], x[1]),
            s[2].fnmadd(s[2], x[2]),
            s[3].fnmadd(s[3], x[3]),
        ];
        let corr = fma4!(bin4s!(r, mul, neg_half), bin4!(err_sq, mul, r), err_div);
        let refined = fma4!(r, corr, r);
        let refinable = [
            x[0].cmpgt(zero) & x[0].cmplt(hi),
            x[1].cmpgt(zero) & x[1].cmplt(hi),
            x[2].cmpgt(zero) & x[2].cmplt(hi),
            x[3].cmpgt(zero) & x[3].cmplt(hi),
        ];

        Avx512F64::store4(sel4!(Avx512F64, refinable, refined, r), dc);
    }

    if !src_rem.is_empty() {
        recip_sqrt_tail_f64(src_rem, dst_rem);
    }
}

#[target_feature(enable = "avx512f,avx2,fma")]
#[inline]
pub(super) fn limexp_f64(src: &[f64], dst: &mut [f64], x_max: f64) {
    assert_eq!(src.len(), dst.len());

    if !x_max.is_finite() || x_max.abs() > EXP_LIMIT_F64 {
        crate::elem::scalar::limexp_cold_f64(src, dst, x_max);
        return;
    }

    let em_dd = broomstick_core::compensated::DoubleDouble::from(x_max).exp();
    let (src32, src_rem) = src.as_chunks::<32>();
    let (dst32, dst_rem) = dst.as_chunks_mut::<32>();
    let v_xmax = Avx512F64::splat(x_max);
    let v_em_hi = Avx512F64::splat(em_dd.rounded());
    let v_em_lo = Avx512F64::splat(em_dd.lo());
    let lo = Avx512F64::splat(-EXP_LIMIT_F64);
    let hi = Avx512F64::splat(f64::MAX);
    let zero = Avx512F64::splat(0.0);
    let half = Avx512F64::splat(0.5);
    let one = Avx512F64::splat(1.0);

    for (sc, dc) in src32.iter().zip(dst32) {
        let x = Avx512F64::load4(sc);
        let fast0 = x[0].cmpge(lo) & x[0].cmple(hi);
        let fast1 = x[1].cmpge(lo) & x[1].cmple(hi);
        let fast2 = x[2].cmpge(lo) & x[2].cmple(hi);
        let fast3 = x[3].cmpge(lo) & x[3].cmple(hi);

        if (fast0 & fast1 & fast2 & fast3) == 0xFF {
            let in_exp = bin4s!(x, cmple, v_xmax);

            if (in_exp[0] & in_exp[1] & in_exp[2] & in_exp[3]) == 0xFF {
                Avx512F64::store4(exp_core_f64_x4(x), dc);
            } else if (in_exp[0] | in_exp[1] | in_exp[2] | in_exp[3]) == 0 {
                let d = bin4s!(x, sub, v_xmax);
                let one_p_d = bin4s!(d, add, one);
                let frac = bin4!(d, div, one_p_d);
                let poly_tail = fma4!(bin4s!(d, mul, half), frac, one_p_d);
                let tail = fma4sc!(poly_tail, v_em_hi, bin4s!(poly_tail, mul, v_em_lo));
                Avx512F64::store4(tail, dc);
            } else {
                let x_exp = sel4fs!(Avx512F64, in_exp, x, zero);
                let exp_val = exp_core_f64_x4(x_exp);
                let d = sel4ts!(Avx512F64, in_exp, zero, bin4s!(x, sub, v_xmax));
                let one_p_d = bin4s!(d, add, one);
                let frac = bin4!(d, div, one_p_d);
                let poly_tail = fma4!(bin4s!(d, mul, half), frac, one_p_d);
                let tail = fma4sc!(poly_tail, v_em_hi, bin4s!(poly_tail, mul, v_em_lo));
                Avx512F64::store4(sel4!(Avx512F64, in_exp, exp_val, tail), dc);
            }
        } else {
            limexp_cold_f64(sc, dc, x_max);
        }
    }

    if !src_rem.is_empty() {
        limexp_tail_f64(src_rem, dst_rem, x_max);
    }
}

#[target_feature(enable = "avx512f,avx2,fma")]
#[inline]
pub(super) fn softplus_f64(src: &[f64], dst: &mut [f64]) {
    assert_eq!(src.len(), dst.len());

    let (src32, src_rem) = src.as_chunks::<32>();
    let (dst32, dst_rem) = dst.as_chunks_mut::<32>();
    let limit = Avx512F64::splat(EXP_LIMIT_F64);

    for (sc, dc) in src32.iter().zip(dst32) {
        let x = Avx512F64::load4(sc);
        let ax = map4!(x, abs);
        let fast = bin4s!(ax, cmple, limit);

        if (fast[0] & fast[1] & fast[2] & fast[3]) == 0xFF {
            let max_x_0 = map4!(x, max_zero);
            let e = exp_core_f64_x4(map4!(ax, neg));
            let ln_term = ln_1p_unit_f64_x4(e);
            Avx512F64::store4(bin4!(max_x_0, add, ln_term), dc);
        } else {
            softplus_cold_f64(sc, dc);
        }
    }

    if !src_rem.is_empty() {
        softplus_tail_f64(src_rem, dst_rem);
    }
}

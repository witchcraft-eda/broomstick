//! 1-way ZMM + branchless `k`-masked tails (`1..=15` `f32`) and `#[cold]` edge fallbacks.
#![deny(unsafe_op_in_unsafe_fn)]

use super::super::avx512_common::{
    EXP_LIMIT_F32, FRAC_2_PI_F32, LN2_HI_F32, LN2_LO_F32, LN2_LO2_F32, LOG2_E_F32, PIO2_1_F32,
    PIO2_2_F32, PIO2_3_F32, TRIG_LIMIT_F32,
};
use super::{Avx512DqVlF32, tail_mask_f32};

macro_rules! def_scalar_cold_unary {
    ($fn_name:ident, $edge_fn:ident) => {
        #[cold]
        #[inline(never)]
        fn $fn_name(src: &[f32], dst: &mut [f32]) {
            for (&s, d) in src.iter().zip(dst) {
                *d = crate::elem::scalar::$edge_fn(s);
            }
        }
    };
}

def_scalar_cold_unary!(exp_scalar_f32, exp_edge_f32);
def_scalar_cold_unary!(expm1_scalar_f32, expm1_edge_f32);
def_scalar_cold_unary!(ln_scalar_f32, ln_edge_f32);
def_scalar_cold_unary!(ln_1p_scalar_f32, ln_1p_edge_f32);
def_scalar_cold_unary!(softplus_scalar_f32, softplus_edge_f32);

#[cold]
#[inline(never)]
fn sin_cos_scalar_f32(src: &[f32], sin_dst: &mut [f32], cos_dst: &mut [f32]) {
    for ((&s, sd), cd) in src.iter().zip(sin_dst).zip(cos_dst) {
        (*sd, *cd) = crate::elem::scalar::sin_cos_edge_f32(s);
    }
}

#[cold]
#[inline(never)]
fn limexp_scalar_f32(src: &[f32], dst: &mut [f32], x_max: f32) {
    for (&s, d) in src.iter().zip(dst) {
        *d = crate::elem::scalar::limexp_edge_f32(s, x_max);
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[inline]
fn exp_m1_poly_x1(r: Avx512DqVlF32) -> Avx512DqVlF32 {
    let r2 = r.mul(r);
    let r4 = r2.mul(r2);

    let p01 = r.fmadd(Avx512DqVlF32::splat(1.0 / 6.0), Avx512DqVlF32::splat(0.5));
    let p23 = r.fmadd(
        Avx512DqVlF32::splat(1.0 / 120.0),
        Avx512DqVlF32::splat(1.0 / 24.0),
    );
    let p45 = r.fmadd(
        Avx512DqVlF32::splat(1.0 / 5_040.0),
        Avx512DqVlF32::splat(1.0 / 720.0),
    );
    let p67 = r.fmadd(
        Avx512DqVlF32::splat(1.0 / 362_880.0),
        Avx512DqVlF32::splat(1.0 / 40_320.0),
    );

    let q = r4.fmadd(r2.fmadd(p67, p45), r2.fmadd(p23, p01));
    r2.fmadd(q, r)
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[inline]
fn exp_core_x1(x: Avx512DqVlF32) -> Avx512DqVlF32 {
    let k = x.mul(Avx512DqVlF32::splat(LOG2_E_F32)).round_nearest();
    let r = k.fnmadd(
        Avx512DqVlF32::splat(LN2_LO2_F32),
        k.fnmadd(
            Avx512DqVlF32::splat(LN2_LO_F32),
            k.fnmadd(Avx512DqVlF32::splat(LN2_HI_F32), x),
        ),
    );
    let poly = Avx512DqVlF32::splat(1.0).add(exp_m1_poly_x1(r));
    poly.scalef(k)
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[inline]
fn expm1_core_x1(x: Avx512DqVlF32, ax: Avx512DqVlF32) -> Avx512DqVlF32 {
    let neg_zero_mask = x.is_neg_zero();
    let is_small = ax.cmple(Avx512DqVlF32::splat(0.55));
    let zero = Avx512DqVlF32::splat(0.0);
    let one = Avx512DqVlF32::splat(1.0);
    let neg_one = Avx512DqVlF32::splat(-1.0);

    let k_raw = x.mul(Avx512DqVlF32::splat(LOG2_E_F32)).round_nearest();
    let k = Avx512DqVlF32::select(is_small, zero, k_raw);
    let r_red = k.fnmadd(
        Avx512DqVlF32::splat(LN2_LO2_F32),
        k.fnmadd(
            Avx512DqVlF32::splat(LN2_LO_F32),
            k.fnmadd(Avx512DqVlF32::splat(LN2_HI_F32), x),
        ),
    );
    let r = Avx512DqVlF32::select(is_small, x, r_red);
    let p = exp_m1_poly_x1(r);
    let s = Avx512DqVlF32::exp2_int(k);

    let mid = s.fmadd(p, s.sub(one));
    let hi = s.fmadd(p, s);
    let le_lo = k.cmple(Avx512DqVlF32::splat(-25.0));
    let ge_hi = k.cmpge(Avx512DqVlF32::splat(25.0));
    let big = Avx512DqVlF32::select(le_lo, neg_one, Avx512DqVlF32::select(ge_hi, hi, mid));
    let val = Avx512DqVlF32::select(is_small, p, big);

    Avx512DqVlF32::select(neg_zero_mask, Avx512DqVlF32::splat(-0.0), val)
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[inline]
fn ln_m_poly_x1(z: Avx512DqVlF32) -> Avx512DqVlF32 {
    let z2 = z.mul(z);
    let p01 = z.fmadd(
        Avx512DqVlF32::splat(1.0 / 5.0),
        Avx512DqVlF32::splat(1.0 / 3.0),
    );
    let p23 = z.fmadd(
        Avx512DqVlF32::splat(1.0 / 9.0),
        Avx512DqVlF32::splat(1.0 / 7.0),
    );
    Avx512DqVlF32::splat(2.0).mul(z).mul(z2.fmadd(p23, p01))
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[inline]
fn ln_core_x1(x: Avx512DqVlF32) -> Avx512DqVlF32 {
    let (ef, m) = x.frexp_sqrt2();
    let f = m.sub(Avx512DqVlF32::splat(1.0));
    let s = f.div(Avx512DqVlF32::splat(2.0).add(f));
    let poly = ln_m_poly_x1(s.mul(s));
    let hfsq = Avx512DqVlF32::splat(0.5).mul(f).mul(f);
    let corr = ef.fmadd(Avx512DqVlF32::splat(LN2_LO_F32), s.mul(hfsq.add(poly)));

    ef.fmadd(Avx512DqVlF32::splat(LN2_HI_F32), f.sub(hfsq.sub(corr)))
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[inline]
fn ln_1p_core_x1(x: Avx512DqVlF32) -> Avx512DqVlF32 {
    let neg_zero_mask = x.is_neg_zero();
    let ax = x.abs();
    let is_small = ax.cmple(Avx512DqVlF32::splat(0.29));
    let one = Avx512DqVlF32::splat(1.0);
    let zero = Avx512DqVlF32::splat(0.0);

    let u_raw = one.add(x);
    let u = Avx512DqVlF32::select(is_small, one, u_raw);
    let (ef_gen, m_gen) = u.frexp_sqrt2();
    let ef = Avx512DqVlF32::select(is_small, zero, ef_gen);
    let f = Avx512DqVlF32::select(is_small, x, m_gen.sub(one));

    let big = ax.cmpge(one);
    let c = Avx512DqVlF32::select(big, x.sub(u_raw).add(one), one.sub(u_raw).add(x));
    let c_over_u = Avx512DqVlF32::select(is_small, zero, c.div(u));

    let s = f.div(Avx512DqVlF32::splat(2.0).add(f));
    let poly = ln_m_poly_x1(s.mul(s));
    let hfsq = Avx512DqVlF32::splat(0.5).mul(f).mul(f);
    let corr = ef
        .fmadd(Avx512DqVlF32::splat(LN2_LO_F32), s.mul(hfsq.add(poly)))
        .add(c_over_u);
    let res = ef.fmadd(Avx512DqVlF32::splat(LN2_HI_F32), f.sub(hfsq.sub(corr)));

    Avx512DqVlF32::select(neg_zero_mask, Avx512DqVlF32::splat(-0.0), res)
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[inline]
fn sin_cos_core_x1(x: Avx512DqVlF32) -> (Avx512DqVlF32, Avx512DqVlF32) {
    let neg_zero_mask = x.is_neg_zero();
    let zero = Avx512DqVlF32::splat(0.0);
    let k = x.mul(Avx512DqVlF32::splat(FRAC_2_PI_F32)).round_nearest();
    let ki = k.cvt_epi32();
    let r_red = k.fnmadd(
        Avx512DqVlF32::splat(PIO2_3_F32),
        k.fnmadd(
            Avx512DqVlF32::splat(PIO2_2_F32),
            k.fnmadd(Avx512DqVlF32::splat(PIO2_1_F32), x),
        ),
    );
    let r = Avx512DqVlF32::select(k.cmpeq(zero), x, r_red);

    let r2 = r.mul(r);
    let r4 = r2.mul(r2);

    let s01 = r2.fmadd(
        Avx512DqVlF32::splat(1.0 / 120.0),
        Avx512DqVlF32::splat(-1.0 / 6.0),
    );
    let s23 = r2.fmadd(
        Avx512DqVlF32::splat(1.0 / 362_880.0),
        Avx512DqVlF32::splat(-1.0 / 5_040.0),
    );
    let s = r.mul(r2).fmadd(r4.fmadd(s23, s01), r);

    let c01 = r2.fmadd(
        Avx512DqVlF32::splat(-1.0 / 720.0),
        Avx512DqVlF32::splat(1.0 / 24.0),
    );
    let c2 = Avx512DqVlF32::splat(1.0 / 40_320.0);
    let c = r4.fmadd(
        r4.fmadd(c2, c01),
        r2.fmadd(Avx512DqVlF32::splat(-0.5), Avx512DqVlF32::splat(1.0)),
    );

    let (sin_raw, cos_v) = Avx512DqVlF32::sin_cos_quadrant_i32(ki, s, c);
    let sin_v = Avx512DqVlF32::select(neg_zero_mask, Avx512DqVlF32::splat(-0.0), sin_raw);

    (sin_v, cos_v)
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[inline]
fn tanh_small_x1(axs: Avx512DqVlF32) -> Avx512DqVlF32 {
    let one = Avx512DqVlF32::splat(1.0);
    let z = axs.mul(axs);
    let p = z.fmadd(
        Avx512DqVlF32::splat(-2.0 / 135.0),
        Avx512DqVlF32::splat(-1.0 / 3.0),
    );
    let q = z.fmadd(
        z.fmadd(
            Avx512DqVlF32::splat(1.0 / 63.0),
            Avx512DqVlF32::splat(4.0 / 9.0),
        ),
        one,
    );
    axs.mul(z).fmadd(p.div(q), axs)
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[inline]
fn tanh_core_x1(x: Avx512DqVlF32) -> Avx512DqVlF32 {
    let zero = Avx512DqVlF32::splat(0.0);
    let one = Avx512DqVlF32::splat(1.0);
    let two = Avx512DqVlF32::splat(2.0);
    let small_bound = Avx512DqVlF32::splat(0.6);
    let sat_bound = Avx512DqVlF32::splat(10.0);

    let ax = x.abs();
    let is_small = ax.cmple(small_bound);
    if is_small == 0xFFFF {
        return tanh_small_x1(ax).copysign(x);
    }

    let is_sat = ax.cmpge(sat_bound);
    if is_small == 0 {
        let u = Avx512DqVlF32::select(is_sat, zero, two.mul(ax));
        let e = exp_core_x1(u);
        let med_mag = one.sub(two.div(e.add(one)));
        let mag = Avx512DqVlF32::select(is_sat, one, med_mag);
        let signed = mag.copysign(x);
        return Avx512DqVlF32::select(x.is_nan(), x, signed);
    }

    let axs = Avx512DqVlF32::select(is_small, ax, zero);
    let small_mag = tanh_small_x1(axs);
    let u = Avx512DqVlF32::select(is_sat, zero, two.mul(ax));
    let e = exp_core_x1(u);
    let med_mag = one.sub(two.div(e.add(one)));
    let mag = Avx512DqVlF32::select(
        is_small,
        small_mag,
        Avx512DqVlF32::select(is_sat, one, med_mag),
    );
    let signed = mag.copysign(x);
    Avx512DqVlF32::select(x.is_nan(), x, signed)
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[inline]
fn recip_sqrt_core_x1(x: Avx512DqVlF32) -> Avx512DqVlF32 {
    let zero = Avx512DqVlF32::splat(0.0);
    let one = Avx512DqVlF32::splat(1.0);
    let neg_half = Avx512DqVlF32::splat(-0.5);
    let hi = Avx512DqVlF32::splat(1.0e37);

    let s = x.sqrt();
    let r = one.div(s);
    let err_div = s.fnmadd(r, one);
    let err_sq = s.fnmadd(s, x);
    let corr = neg_half.mul(r).fmadd(err_sq.mul(r), err_div);
    let refined = r.fmadd(corr, r);
    let refinable = x.cmpgt(zero) & x.cmplt(hi);

    Avx512DqVlF32::select(refinable, refined, r)
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[inline]
fn limexp_core_x1(x: Avx512DqVlF32, v_xmax: Avx512DqVlF32, v_em: Avx512DqVlF32) -> Avx512DqVlF32 {
    let in_exp = x.cmple(v_xmax);
    if in_exp == 0xFFFF {
        return exp_core_x1(x);
    }

    let zero = Avx512DqVlF32::splat(0.0);
    let half = Avx512DqVlF32::splat(0.5);
    let one = Avx512DqVlF32::splat(1.0);

    if in_exp == 0 {
        let d = x.sub(v_xmax);
        let one_p_d = d.add(one);
        return v_em.mul(half.mul(d).fmadd(d.div(one_p_d), one_p_d));
    }

    let exp_val = exp_core_x1(Avx512DqVlF32::select(in_exp, x, zero));
    let d = Avx512DqVlF32::select(in_exp, zero, x.sub(v_xmax));
    let one_p_d = d.add(one);
    let tail = v_em.mul(half.mul(d).fmadd(d.div(one_p_d), one_p_d));
    Avx512DqVlF32::select(in_exp, exp_val, tail)
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[inline]
fn softplus_core_x1(x: Avx512DqVlF32, ax: Avx512DqVlF32) -> Avx512DqVlF32 {
    let e = exp_core_x1(ax.neg());
    x.max_zero().add(ln_1p_core_x1(e))
}

#[inline(never)]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
pub(super) fn exp_tail_f32(src: &[f32], dst: &mut [f32]) {
    let (src16, src_rem) = src.as_chunks::<16>();
    let (dst16, dst_rem) = dst.as_chunks_mut::<16>();
    let limit = Avx512DqVlF32::splat(EXP_LIMIT_F32);

    for (sc, dc) in src16.iter().zip(dst16) {
        let x = Avx512DqVlF32::load_chunk(sc);
        if x.abs().cmple(limit) == 0xFFFF {
            exp_core_x1(x).store_chunk(dc);
        } else {
            exp_scalar_f32(sc, dc);
        }
    }

    if !src_rem.is_empty() {
        let k = tail_mask_f32(src_rem.len());
        let x = Avx512DqVlF32::mask_load_fill(k, src_rem);
        if x.abs().cmple(limit) == 0xFFFF {
            exp_core_x1(x).mask_store(k, dst_rem);
        } else {
            exp_scalar_f32(src_rem, dst_rem);
        }
    }
}

#[cold]
#[inline(never)]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
pub(super) fn exp_cold_f32(src: &[f32], dst: &mut [f32]) {
    exp_tail_f32(src, dst);
}

#[inline(never)]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
pub(super) fn expm1_tail_f32(src: &[f32], dst: &mut [f32]) {
    let (src16, src_rem) = src.as_chunks::<16>();
    let (dst16, dst_rem) = dst.as_chunks_mut::<16>();
    let limit = Avx512DqVlF32::splat(EXP_LIMIT_F32);

    for (sc, dc) in src16.iter().zip(dst16) {
        let x = Avx512DqVlF32::load_chunk(sc);
        let ax = x.abs();
        if ax.cmple(limit) == 0xFFFF {
            expm1_core_x1(x, ax).store_chunk(dc);
        } else {
            expm1_scalar_f32(sc, dc);
        }
    }

    if !src_rem.is_empty() {
        let k = tail_mask_f32(src_rem.len());
        let x = Avx512DqVlF32::mask_load_fill(k, src_rem);
        let ax = x.abs();
        if ax.cmple(limit) == 0xFFFF {
            expm1_core_x1(x, ax).mask_store(k, dst_rem);
        } else {
            expm1_scalar_f32(src_rem, dst_rem);
        }
    }
}

#[cold]
#[inline(never)]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
pub(super) fn expm1_cold_f32(src: &[f32], dst: &mut [f32]) {
    expm1_tail_f32(src, dst);
}

#[inline(never)]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
pub(super) fn ln_tail_f32(src: &[f32], dst: &mut [f32]) {
    let (src16, src_rem) = src.as_chunks::<16>();
    let (dst16, dst_rem) = dst.as_chunks_mut::<16>();

    for (sc, dc) in src16.iter().zip(dst16) {
        let x = Avx512DqVlF32::load_chunk(sc);
        if x.not_pos_normal() == 0 {
            ln_core_x1(x).store_chunk(dc);
        } else {
            ln_scalar_f32(sc, dc);
        }
    }

    if !src_rem.is_empty() {
        let k = tail_mask_f32(src_rem.len());
        let x = Avx512DqVlF32::mask_load_fill(k, src_rem);
        if x.not_pos_normal() == 0 {
            ln_core_x1(x).mask_store(k, dst_rem);
        } else {
            ln_scalar_f32(src_rem, dst_rem);
        }
    }
}

#[cold]
#[inline(never)]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
pub(super) fn ln_cold_f32(src: &[f32], dst: &mut [f32]) {
    ln_tail_f32(src, dst);
}

#[inline(never)]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
pub(super) fn ln_1p_tail_f32(src: &[f32], dst: &mut [f32]) {
    let (src16, src_rem) = src.as_chunks::<16>();
    let (dst16, dst_rem) = dst.as_chunks_mut::<16>();
    let lo = Avx512DqVlF32::splat(-1.0);
    let hi = Avx512DqVlF32::splat(1.0e37);

    for (sc, dc) in src16.iter().zip(dst16) {
        let x = Avx512DqVlF32::load_chunk(sc);
        if (x.cmpgt(lo) & x.cmple(hi)) == 0xFFFF {
            ln_1p_core_x1(x).store_chunk(dc);
        } else {
            ln_1p_scalar_f32(sc, dc);
        }
    }

    if !src_rem.is_empty() {
        let k = tail_mask_f32(src_rem.len());
        let x = Avx512DqVlF32::mask_load_fill(k, src_rem);
        if (x.cmpgt(lo) & x.cmple(hi)) == 0xFFFF {
            ln_1p_core_x1(x).mask_store(k, dst_rem);
        } else {
            ln_1p_scalar_f32(src_rem, dst_rem);
        }
    }
}

#[cold]
#[inline(never)]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
pub(super) fn ln_1p_cold_f32(src: &[f32], dst: &mut [f32]) {
    ln_1p_tail_f32(src, dst);
}

#[inline(never)]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
pub(super) fn sin_cos_tail_f32(src: &[f32], sin_dst: &mut [f32], cos_dst: &mut [f32]) {
    let (src16, src_rem) = src.as_chunks::<16>();
    let (sin16, sin_rem) = sin_dst.as_chunks_mut::<16>();
    let (cos16, cos_rem) = cos_dst.as_chunks_mut::<16>();
    let limit = Avx512DqVlF32::splat(TRIG_LIMIT_F32);

    for ((sc, sdc), cdc) in src16.iter().zip(sin16).zip(cos16) {
        let x = Avx512DqVlF32::load_chunk(sc);
        if x.abs().cmple(limit) == 0xFFFF {
            let (sv, cv) = sin_cos_core_x1(x);
            sv.store_chunk(sdc);
            cv.store_chunk(cdc);
        } else {
            sin_cos_scalar_f32(sc, sdc, cdc);
        }
    }

    if !src_rem.is_empty() {
        let k = tail_mask_f32(src_rem.len());
        let x = Avx512DqVlF32::mask_load_fill(k, src_rem);
        if x.abs().cmple(limit) == 0xFFFF {
            let (sv, cv) = sin_cos_core_x1(x);
            sv.mask_store(k, sin_rem);
            cv.mask_store(k, cos_rem);
        } else {
            sin_cos_scalar_f32(src_rem, sin_rem, cos_rem);
        }
    }
}

#[cold]
#[inline(never)]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
pub(super) fn sin_cos_cold_f32(src: &[f32], sin_dst: &mut [f32], cos_dst: &mut [f32]) {
    sin_cos_tail_f32(src, sin_dst, cos_dst);
}

#[inline(never)]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
pub(super) fn tanh_tail_f32(src: &[f32], dst: &mut [f32]) {
    let (src16, src_rem) = src.as_chunks::<16>();
    let (dst16, dst_rem) = dst.as_chunks_mut::<16>();

    for (sc, dc) in src16.iter().zip(dst16) {
        tanh_core_x1(Avx512DqVlF32::load_chunk(sc)).store_chunk(dc);
    }

    if !src_rem.is_empty() {
        let k = tail_mask_f32(src_rem.len());
        let x = Avx512DqVlF32::mask_load_fill(k, src_rem);
        tanh_core_x1(x).mask_store(k, dst_rem);
    }
}

#[inline(never)]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
pub(super) fn sqrt_tail_f32(src: &[f32], dst: &mut [f32]) {
    let (src16, src_rem) = src.as_chunks::<16>();
    let (dst16, dst_rem) = dst.as_chunks_mut::<16>();

    for (sc, dc) in src16.iter().zip(dst16) {
        Avx512DqVlF32::load_chunk(sc).sqrt().store_chunk(dc);
    }

    if !src_rem.is_empty() {
        let k = tail_mask_f32(src_rem.len());
        let x = Avx512DqVlF32::mask_load_fill(k, src_rem);
        x.sqrt().mask_store(k, dst_rem);
    }
}

#[inline(never)]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
pub(super) fn recip_sqrt_tail_f32(src: &[f32], dst: &mut [f32]) {
    let (src16, src_rem) = src.as_chunks::<16>();
    let (dst16, dst_rem) = dst.as_chunks_mut::<16>();

    for (sc, dc) in src16.iter().zip(dst16) {
        recip_sqrt_core_x1(Avx512DqVlF32::load_chunk(sc)).store_chunk(dc);
    }

    if !src_rem.is_empty() {
        let k = tail_mask_f32(src_rem.len());
        let x = Avx512DqVlF32::mask_load_fill(k, src_rem);
        recip_sqrt_core_x1(x).mask_store(k, dst_rem);
    }
}

#[inline(never)]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
pub(super) fn limexp_tail_f32(src: &[f32], dst: &mut [f32], x_max: f32, v_em: Avx512DqVlF32) {
    let (src16, src_rem) = src.as_chunks::<16>();
    let (dst16, dst_rem) = dst.as_chunks_mut::<16>();
    let v_xmax = Avx512DqVlF32::splat(x_max);
    let lo = Avx512DqVlF32::splat(-EXP_LIMIT_F32);

    for (sc, dc) in src16.iter().zip(dst16) {
        let x = Avx512DqVlF32::load_chunk(sc);
        if (x.cmpge(lo) & !x.is_pos_inf()) == 0xFFFF {
            limexp_core_x1(x, v_xmax, v_em).store_chunk(dc);
        } else {
            limexp_scalar_f32(sc, dc, x_max);
        }
    }

    if !src_rem.is_empty() {
        let k = tail_mask_f32(src_rem.len());
        let x = Avx512DqVlF32::mask_load_fill(k, src_rem);
        if (x.cmpge(lo) & !x.is_pos_inf()) == 0xFFFF {
            limexp_core_x1(x, v_xmax, v_em).mask_store(k, dst_rem);
        } else {
            limexp_scalar_f32(src_rem, dst_rem, x_max);
        }
    }
}

#[cold]
#[inline(never)]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
pub(super) fn limexp_cold_f32(src: &[f32], dst: &mut [f32], x_max: f32, v_em: Avx512DqVlF32) {
    limexp_tail_f32(src, dst, x_max, v_em);
}

#[inline(never)]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
pub(super) fn softplus_tail_f32(src: &[f32], dst: &mut [f32]) {
    let (src16, src_rem) = src.as_chunks::<16>();
    let (dst16, dst_rem) = dst.as_chunks_mut::<16>();
    let limit = Avx512DqVlF32::splat(EXP_LIMIT_F32);

    for (sc, dc) in src16.iter().zip(dst16) {
        let x = Avx512DqVlF32::load_chunk(sc);
        let ax = x.abs();
        if ax.cmple(limit) == 0xFFFF {
            softplus_core_x1(x, ax).store_chunk(dc);
        } else {
            softplus_scalar_f32(sc, dc);
        }
    }

    if !src_rem.is_empty() {
        let k = tail_mask_f32(src_rem.len());
        let x = Avx512DqVlF32::mask_load_fill(k, src_rem);
        let ax = x.abs();
        if ax.cmple(limit) == 0xFFFF {
            softplus_core_x1(x, ax).mask_store(k, dst_rem);
        } else {
            softplus_scalar_f32(src_rem, dst_rem);
        }
    }
}

#[cold]
#[inline(never)]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
pub(super) fn softplus_cold_f32(src: &[f32], dst: &mut [f32]) {
    softplus_tail_f32(src, dst);
}

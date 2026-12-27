//! 1-way ZMM + branchless `k`-masked tails (`1..=7` `f64`) and `#[cold]` edge fallbacks.
#![deny(unsafe_op_in_unsafe_fn)]

use super::super::avx512_common::{
    EXP_LIMIT_F64, FRAC_2_PI_F64, LN2_HI_F64, LN2_LO_F64, LOG2_E_F64, PIO2_1_F64, PIO2_2_F64,
    PIO2_3_F64, TRIG_LIMIT_F64,
};
use super::{Avx512DqVlF64, tail_mask_f64};

macro_rules! def_scalar_cold_unary {
    ($fn_name:ident, $edge_fn:ident) => {
        #[cold]
        #[inline(never)]
        fn $fn_name(src: &[f64], dst: &mut [f64]) {
            for (&s, d) in src.iter().zip(dst) {
                *d = crate::elem::scalar::$edge_fn(s);
            }
        }
    };
}

def_scalar_cold_unary!(exp_scalar_f64, exp_edge_f64);
def_scalar_cold_unary!(expm1_scalar_f64, expm1_edge_f64);
def_scalar_cold_unary!(ln_scalar_f64, ln_edge_f64);
def_scalar_cold_unary!(ln_1p_scalar_f64, ln_1p_edge_f64);
def_scalar_cold_unary!(softplus_scalar_f64, softplus_edge_f64);

#[cold]
#[inline(never)]
fn sin_cos_scalar_f64(src: &[f64], sin_dst: &mut [f64], cos_dst: &mut [f64]) {
    for ((&s, sd), cd) in src.iter().zip(sin_dst).zip(cos_dst) {
        (*sd, *cd) = crate::elem::scalar::sin_cos_edge_f64(s);
    }
}

#[cold]
#[inline(never)]
fn limexp_scalar_f64(src: &[f64], dst: &mut [f64], x_max: f64) {
    for (&s, d) in src.iter().zip(dst) {
        *d = crate::elem::scalar::limexp_edge_f64(s, x_max);
    }
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[inline]
fn exp_m1_poly_x1(r: Avx512DqVlF64) -> Avx512DqVlF64 {
    let r2 = r.mul(r);
    let r4 = r2.mul(r2);
    let r8 = r4.mul(r4);

    let p01 = r.fmadd(Avx512DqVlF64::splat(1.0 / 6.0), Avx512DqVlF64::splat(0.5));
    let p23 = r.fmadd(
        Avx512DqVlF64::splat(1.0 / 120.0),
        Avx512DqVlF64::splat(1.0 / 24.0),
    );
    let p45 = r.fmadd(
        Avx512DqVlF64::splat(1.0 / 5_040.0),
        Avx512DqVlF64::splat(1.0 / 720.0),
    );
    let p67 = r.fmadd(
        Avx512DqVlF64::splat(1.0 / 362_880.0),
        Avx512DqVlF64::splat(1.0 / 40_320.0),
    );
    let p89 = r.fmadd(
        Avx512DqVlF64::splat(1.0 / 39_916_800.0),
        Avx512DqVlF64::splat(1.0 / 3_628_800.0),
    );
    let pab = r.fmadd(
        Avx512DqVlF64::splat(1.0 / 6_227_020_800.0),
        Avx512DqVlF64::splat(1.0 / 479_001_600.0),
    );
    let pcd = r.fmadd(
        Avx512DqVlF64::splat(1.0 / 1_307_674_368_000.0),
        Avx512DqVlF64::splat(1.0 / 87_178_291_200.0),
    );

    let q0 = r2.fmadd(p23, p01);
    let q1 = r2.fmadd(p67, p45);
    let q2 = r2.fmadd(pab, p89);
    let q = r8.fmadd(r4.fmadd(pcd, q2), r4.fmadd(q1, q0));

    r2.fmadd(q, r)
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[inline]
fn exp_core_x1(x: Avx512DqVlF64) -> Avx512DqVlF64 {
    let k = x.mul(Avx512DqVlF64::splat(LOG2_E_F64)).round_nearest();
    let r = k.fnmadd(
        Avx512DqVlF64::splat(LN2_LO_F64),
        k.fnmadd(Avx512DqVlF64::splat(LN2_HI_F64), x),
    );
    let poly = Avx512DqVlF64::splat(1.0).add(exp_m1_poly_x1(r));
    poly.scalef(k)
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[inline]
fn expm1_core_x1(x: Avx512DqVlF64, ax: Avx512DqVlF64) -> Avx512DqVlF64 {
    let neg_zero_mask = x.is_neg_zero();
    let is_small = ax.cmple(Avx512DqVlF64::splat(0.55));
    let zero = Avx512DqVlF64::splat(0.0);
    let one = Avx512DqVlF64::splat(1.0);
    let neg_one = Avx512DqVlF64::splat(-1.0);

    let k_raw = x.mul(Avx512DqVlF64::splat(LOG2_E_F64)).round_nearest();
    let k = Avx512DqVlF64::select(is_small, zero, k_raw);
    let r_red = k.fnmadd(
        Avx512DqVlF64::splat(LN2_LO_F64),
        k.fnmadd(Avx512DqVlF64::splat(LN2_HI_F64), x),
    );
    let r = Avx512DqVlF64::select(is_small, x, r_red);
    let p = exp_m1_poly_x1(r);
    let s = Avx512DqVlF64::exp2_int(k);

    let mid = s.fmadd(p, s.sub(one));
    let hi = s.fmadd(p, s);
    let le_lo = k.cmple(Avx512DqVlF64::splat(-54.0));
    let ge_hi = k.cmpge(Avx512DqVlF64::splat(54.0));
    let big = Avx512DqVlF64::select(le_lo, neg_one, Avx512DqVlF64::select(ge_hi, hi, mid));
    let val = Avx512DqVlF64::select(is_small, p, big);

    Avx512DqVlF64::select(neg_zero_mask, Avx512DqVlF64::splat(-0.0), val)
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[inline]
fn ln_m_poly_x1(z: Avx512DqVlF64) -> Avx512DqVlF64 {
    let z2 = z.mul(z);
    let z4 = z2.mul(z2);
    let p01 = z.fmadd(
        Avx512DqVlF64::splat(1.0 / 5.0),
        Avx512DqVlF64::splat(1.0 / 3.0),
    );
    let p23 = z.fmadd(
        Avx512DqVlF64::splat(1.0 / 9.0),
        Avx512DqVlF64::splat(1.0 / 7.0),
    );
    let p45 = z.fmadd(
        Avx512DqVlF64::splat(1.0 / 13.0),
        Avx512DqVlF64::splat(1.0 / 11.0),
    );
    let p67 = z.fmadd(
        Avx512DqVlF64::splat(1.0 / 17.0),
        Avx512DqVlF64::splat(1.0 / 15.0),
    );
    let p89 = z.fmadd(
        Avx512DqVlF64::splat(1.0 / 21.0),
        Avx512DqVlF64::splat(1.0 / 19.0),
    );

    let q0 = z2.fmadd(p23, p01);
    let q1 = z2.fmadd(p67, p45);
    Avx512DqVlF64::splat(2.0)
        .mul(z)
        .mul(z4.fmadd(z4.fmadd(p89, q1), q0))
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[inline]
fn ln_core_x1(x: Avx512DqVlF64) -> Avx512DqVlF64 {
    let (ef, m) = x.frexp_sqrt2();
    let f = m.sub(Avx512DqVlF64::splat(1.0));
    let s = f.div(Avx512DqVlF64::splat(2.0).add(f));
    let poly = ln_m_poly_x1(s.mul(s));
    let hfsq = Avx512DqVlF64::splat(0.5).mul(f).mul(f);
    let corr = ef.fmadd(Avx512DqVlF64::splat(LN2_LO_F64), s.mul(hfsq.add(poly)));

    ef.fmadd(Avx512DqVlF64::splat(LN2_HI_F64), f.sub(hfsq.sub(corr)))
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[inline]
fn ln_1p_core_x1(x: Avx512DqVlF64) -> Avx512DqVlF64 {
    let neg_zero_mask = x.is_neg_zero();
    let ax = x.abs();
    let is_small = ax.cmple(Avx512DqVlF64::splat(0.29));
    let one = Avx512DqVlF64::splat(1.0);
    let zero = Avx512DqVlF64::splat(0.0);

    let u_raw = one.add(x);
    let u = Avx512DqVlF64::select(is_small, one, u_raw);
    let (ef_gen, m_gen) = u.frexp_sqrt2();
    let ef = Avx512DqVlF64::select(is_small, zero, ef_gen);
    let f = Avx512DqVlF64::select(is_small, x, m_gen.sub(one));

    let big = ax.cmpge(one);
    let c = Avx512DqVlF64::select(big, x.sub(u_raw).add(one), one.sub(u_raw).add(x));
    let c_over_u = Avx512DqVlF64::select(is_small, zero, c.div(u));

    let s = f.div(Avx512DqVlF64::splat(2.0).add(f));
    let poly = ln_m_poly_x1(s.mul(s));
    let hfsq = Avx512DqVlF64::splat(0.5).mul(f).mul(f);
    let corr = ef
        .fmadd(Avx512DqVlF64::splat(LN2_LO_F64), s.mul(hfsq.add(poly)))
        .add(c_over_u);
    let res = ef.fmadd(Avx512DqVlF64::splat(LN2_HI_F64), f.sub(hfsq.sub(corr)));

    Avx512DqVlF64::select(neg_zero_mask, Avx512DqVlF64::splat(-0.0), res)
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[inline]
fn sin_cos_core_x1(x: Avx512DqVlF64) -> (Avx512DqVlF64, Avx512DqVlF64) {
    let neg_zero_mask = x.is_neg_zero();
    let zero = Avx512DqVlF64::splat(0.0);
    let k = x.mul(Avx512DqVlF64::splat(FRAC_2_PI_F64)).round_nearest();
    let ki = k.cvt_epi64();
    let r_red = k.fnmadd(
        Avx512DqVlF64::splat(PIO2_3_F64),
        k.fnmadd(
            Avx512DqVlF64::splat(PIO2_2_F64),
            k.fnmadd(Avx512DqVlF64::splat(PIO2_1_F64), x),
        ),
    );
    let r = Avx512DqVlF64::select(k.cmpeq(zero), x, r_red);

    let r2 = r.mul(r);
    let r4 = r2.mul(r2);
    let r8 = r4.mul(r4);

    let s01 = r2.fmadd(
        Avx512DqVlF64::splat(1.0 / 120.0),
        Avx512DqVlF64::splat(-1.0 / 6.0),
    );
    let s23 = r2.fmadd(
        Avx512DqVlF64::splat(1.0 / 362_880.0),
        Avx512DqVlF64::splat(-1.0 / 5_040.0),
    );
    let s45 = r2.fmadd(
        Avx512DqVlF64::splat(1.0 / 6_227_020_800.0),
        Avx512DqVlF64::splat(-1.0 / 39_916_800.0),
    );
    let s67 = r2.fmadd(
        Avx512DqVlF64::splat(1.0 / 355_687_428_096_000.0),
        Avx512DqVlF64::splat(-1.0 / 1_307_674_368_000.0),
    );
    let ps = r8.fmadd(r4.fmadd(s67, s45), r4.fmadd(s23, s01));
    let s = r.mul(r2).fmadd(ps, r);

    let c01 = r2.fmadd(
        Avx512DqVlF64::splat(-1.0 / 720.0),
        Avx512DqVlF64::splat(1.0 / 24.0),
    );
    let c23 = r2.fmadd(
        Avx512DqVlF64::splat(-1.0 / 3_628_800.0),
        Avx512DqVlF64::splat(1.0 / 40_320.0),
    );
    let c45 = r2.fmadd(
        Avx512DqVlF64::splat(-1.0 / 87_178_291_200.0),
        Avx512DqVlF64::splat(1.0 / 479_001_600.0),
    );
    let c6 = Avx512DqVlF64::splat(1.0 / 20_922_789_888_000.0);
    let pc = r8.fmadd(r4.fmadd(c6, c45), r4.fmadd(c23, c01));
    let c = r4.fmadd(
        pc,
        r2.fmadd(Avx512DqVlF64::splat(-0.5), Avx512DqVlF64::splat(1.0)),
    );

    let (sin_raw, cos_v) = Avx512DqVlF64::sin_cos_quadrant_i64(ki, s, c);
    let sin_v = Avx512DqVlF64::select(neg_zero_mask, Avx512DqVlF64::splat(-0.0), sin_raw);

    (sin_v, cos_v)
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[inline]
fn tanh_small_x1(axs: Avx512DqVlF64) -> Avx512DqVlF64 {
    let one = Avx512DqVlF64::splat(1.0);
    let z = axs.mul(axs);
    let p = z.fmadd(
        z.fmadd(
            z.fmadd(
                Avx512DqVlF64::splat(-4.933_338_266_671_6e-7),
                Avx512DqVlF64::splat(-0.000_293_040_293_040_293_04),
            ),
            Avx512DqVlF64::splat(-0.022_222_222_222_222_223),
        ),
        Avx512DqVlF64::splat(-1.0 / 3.0),
    );
    let q = z.fmadd(
        z.fmadd(
            z.fmadd(
                z.fmadd(
                    Avx512DqVlF64::splat(4.933_338_266_671_6e-7),
                    Avx512DqVlF64::splat(0.000_310_800_310_800_310_8),
                ),
                Avx512DqVlF64::splat(0.025_641_025_641_025_64),
            ),
            Avx512DqVlF64::splat(0.466_666_666_666_666_7),
        ),
        one,
    );
    axs.mul(z).fmadd(p.div(q), axs)
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[inline]
fn tanh_core_x1(x: Avx512DqVlF64) -> Avx512DqVlF64 {
    let zero = Avx512DqVlF64::splat(0.0);
    let one = Avx512DqVlF64::splat(1.0);
    let two = Avx512DqVlF64::splat(2.0);
    let small_bound = Avx512DqVlF64::splat(0.6);
    let sat_bound = Avx512DqVlF64::splat(20.0);

    let ax = x.abs();
    let is_small = ax.cmple(small_bound);
    if is_small == 0xFF {
        return tanh_small_x1(ax).copysign(x);
    }

    let is_sat = ax.cmpge(sat_bound);
    if is_small == 0 {
        let u = Avx512DqVlF64::select(is_sat, zero, two.mul(ax));
        let e = exp_core_x1(u);
        let med_mag = one.sub(two.div(e.add(one)));
        let mag = Avx512DqVlF64::select(is_sat, one, med_mag);
        let signed = mag.copysign(x);
        return Avx512DqVlF64::select(x.is_nan(), x, signed);
    }

    let axs = Avx512DqVlF64::select(is_small, ax, zero);
    let small_mag = tanh_small_x1(axs);
    let u = Avx512DqVlF64::select(is_sat, zero, two.mul(ax));
    let e = exp_core_x1(u);
    let med_mag = one.sub(two.div(e.add(one)));
    let mag = Avx512DqVlF64::select(
        is_small,
        small_mag,
        Avx512DqVlF64::select(is_sat, one, med_mag),
    );
    let signed = mag.copysign(x);
    Avx512DqVlF64::select(x.is_nan(), x, signed)
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[inline]
fn recip_sqrt_core_x1(x: Avx512DqVlF64) -> Avx512DqVlF64 {
    let zero = Avx512DqVlF64::splat(0.0);
    let one = Avx512DqVlF64::splat(1.0);
    let neg_half = Avx512DqVlF64::splat(-0.5);
    let hi = Avx512DqVlF64::splat(1.0e300);

    let s = x.sqrt();
    let r = one.div(s);
    let err_div = s.fnmadd(r, one);
    let err_sq = s.fnmadd(s, x);
    let corr = neg_half.mul(r).fmadd(err_sq.mul(r), err_div);
    let refined = r.fmadd(corr, r);
    let refinable = x.cmpgt(zero) & x.cmplt(hi);

    Avx512DqVlF64::select(refinable, refined, r)
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[inline]
fn limexp_core_x1(
    x: Avx512DqVlF64,
    v_xmax: Avx512DqVlF64,
    v_em_hi: Avx512DqVlF64,
    v_em_lo: Avx512DqVlF64,
) -> Avx512DqVlF64 {
    let in_exp = x.cmple(v_xmax);
    if in_exp == 0xFF {
        return exp_core_x1(x);
    }

    let zero = Avx512DqVlF64::splat(0.0);
    let half = Avx512DqVlF64::splat(0.5);
    let one = Avx512DqVlF64::splat(1.0);

    if in_exp == 0 {
        let d = x.sub(v_xmax);
        let one_p_d = d.add(one);
        let poly_tail = half.mul(d).fmadd(d.div(one_p_d), one_p_d);
        return poly_tail.fmadd(v_em_hi, poly_tail.mul(v_em_lo));
    }

    let exp_val = exp_core_x1(Avx512DqVlF64::select(in_exp, x, zero));
    let d = Avx512DqVlF64::select(in_exp, zero, x.sub(v_xmax));
    let one_p_d = d.add(one);
    let poly_tail = half.mul(d).fmadd(d.div(one_p_d), one_p_d);
    let tail = poly_tail.fmadd(v_em_hi, poly_tail.mul(v_em_lo));
    Avx512DqVlF64::select(in_exp, exp_val, tail)
}

#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[inline]
fn softplus_core_x1(x: Avx512DqVlF64, ax: Avx512DqVlF64) -> Avx512DqVlF64 {
    let e = exp_core_x1(ax.neg());
    x.max_zero().add(ln_1p_core_x1(e))
}

#[inline(never)]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
pub(super) fn exp_tail_f64(src: &[f64], dst: &mut [f64]) {
    let (src8, src_rem) = src.as_chunks::<8>();
    let (dst8, dst_rem) = dst.as_chunks_mut::<8>();
    let limit = Avx512DqVlF64::splat(EXP_LIMIT_F64);

    for (sc, dc) in src8.iter().zip(dst8) {
        let x = Avx512DqVlF64::load_chunk(sc);
        if x.abs().cmple(limit) == 0xFF {
            exp_core_x1(x).store_chunk(dc);
        } else {
            exp_scalar_f64(sc, dc);
        }
    }

    if !src_rem.is_empty() {
        let k = tail_mask_f64(src_rem.len());
        let x = Avx512DqVlF64::mask_load_fill(k, src_rem);
        if x.abs().cmple(limit) == 0xFF {
            exp_core_x1(x).mask_store(k, dst_rem);
        } else {
            exp_scalar_f64(src_rem, dst_rem);
        }
    }
}

#[cold]
#[inline(never)]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
pub(super) fn exp_cold_f64(src: &[f64], dst: &mut [f64]) {
    exp_tail_f64(src, dst);
}

#[inline(never)]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
pub(super) fn expm1_tail_f64(src: &[f64], dst: &mut [f64]) {
    let (src8, src_rem) = src.as_chunks::<8>();
    let (dst8, dst_rem) = dst.as_chunks_mut::<8>();
    let limit = Avx512DqVlF64::splat(EXP_LIMIT_F64);

    for (sc, dc) in src8.iter().zip(dst8) {
        let x = Avx512DqVlF64::load_chunk(sc);
        let ax = x.abs();
        if ax.cmple(limit) == 0xFF {
            expm1_core_x1(x, ax).store_chunk(dc);
        } else {
            expm1_scalar_f64(sc, dc);
        }
    }

    if !src_rem.is_empty() {
        let k = tail_mask_f64(src_rem.len());
        let x = Avx512DqVlF64::mask_load_fill(k, src_rem);
        let ax = x.abs();
        if ax.cmple(limit) == 0xFF {
            expm1_core_x1(x, ax).mask_store(k, dst_rem);
        } else {
            expm1_scalar_f64(src_rem, dst_rem);
        }
    }
}

#[cold]
#[inline(never)]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
pub(super) fn expm1_cold_f64(src: &[f64], dst: &mut [f64]) {
    expm1_tail_f64(src, dst);
}

#[inline(never)]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
pub(super) fn ln_tail_f64(src: &[f64], dst: &mut [f64]) {
    let (src8, src_rem) = src.as_chunks::<8>();
    let (dst8, dst_rem) = dst.as_chunks_mut::<8>();

    for (sc, dc) in src8.iter().zip(dst8) {
        let x = Avx512DqVlF64::load_chunk(sc);
        if x.not_pos_normal() == 0 {
            ln_core_x1(x).store_chunk(dc);
        } else {
            ln_scalar_f64(sc, dc);
        }
    }

    if !src_rem.is_empty() {
        let k = tail_mask_f64(src_rem.len());
        let x = Avx512DqVlF64::mask_load_fill(k, src_rem);
        if x.not_pos_normal() == 0 {
            ln_core_x1(x).mask_store(k, dst_rem);
        } else {
            ln_scalar_f64(src_rem, dst_rem);
        }
    }
}

#[cold]
#[inline(never)]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
pub(super) fn ln_cold_f64(src: &[f64], dst: &mut [f64]) {
    ln_tail_f64(src, dst);
}

#[inline(never)]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
pub(super) fn ln_1p_tail_f64(src: &[f64], dst: &mut [f64]) {
    let (src8, src_rem) = src.as_chunks::<8>();
    let (dst8, dst_rem) = dst.as_chunks_mut::<8>();
    let lo = Avx512DqVlF64::splat(-1.0);
    let hi = Avx512DqVlF64::splat(1.0e300);

    for (sc, dc) in src8.iter().zip(dst8) {
        let x = Avx512DqVlF64::load_chunk(sc);
        if (x.cmpgt(lo) & x.cmple(hi)) == 0xFF {
            ln_1p_core_x1(x).store_chunk(dc);
        } else {
            ln_1p_scalar_f64(sc, dc);
        }
    }

    if !src_rem.is_empty() {
        let k = tail_mask_f64(src_rem.len());
        let x = Avx512DqVlF64::mask_load_fill(k, src_rem);
        if (x.cmpgt(lo) & x.cmple(hi)) == 0xFF {
            ln_1p_core_x1(x).mask_store(k, dst_rem);
        } else {
            ln_1p_scalar_f64(src_rem, dst_rem);
        }
    }
}

#[cold]
#[inline(never)]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
pub(super) fn ln_1p_cold_f64(src: &[f64], dst: &mut [f64]) {
    ln_1p_tail_f64(src, dst);
}

#[inline(never)]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
pub(super) fn sin_cos_tail_f64(src: &[f64], sin_dst: &mut [f64], cos_dst: &mut [f64]) {
    let (src8, src_rem) = src.as_chunks::<8>();
    let (sin8, sin_rem) = sin_dst.as_chunks_mut::<8>();
    let (cos8, cos_rem) = cos_dst.as_chunks_mut::<8>();
    let limit = Avx512DqVlF64::splat(TRIG_LIMIT_F64);

    for ((sc, sdc), cdc) in src8.iter().zip(sin8).zip(cos8) {
        let x = Avx512DqVlF64::load_chunk(sc);
        if x.abs().cmple(limit) == 0xFF {
            let (sv, cv) = sin_cos_core_x1(x);
            sv.store_chunk(sdc);
            cv.store_chunk(cdc);
        } else {
            sin_cos_scalar_f64(sc, sdc, cdc);
        }
    }

    if !src_rem.is_empty() {
        let k = tail_mask_f64(src_rem.len());
        let x = Avx512DqVlF64::mask_load_fill(k, src_rem);
        if x.abs().cmple(limit) == 0xFF {
            let (sv, cv) = sin_cos_core_x1(x);
            sv.mask_store(k, sin_rem);
            cv.mask_store(k, cos_rem);
        } else {
            sin_cos_scalar_f64(src_rem, sin_rem, cos_rem);
        }
    }
}

#[cold]
#[inline(never)]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
pub(super) fn sin_cos_cold_f64(src: &[f64], sin_dst: &mut [f64], cos_dst: &mut [f64]) {
    sin_cos_tail_f64(src, sin_dst, cos_dst);
}

#[inline(never)]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
pub(super) fn tanh_tail_f64(src: &[f64], dst: &mut [f64]) {
    let (src8, src_rem) = src.as_chunks::<8>();
    let (dst8, dst_rem) = dst.as_chunks_mut::<8>();

    for (sc, dc) in src8.iter().zip(dst8) {
        tanh_core_x1(Avx512DqVlF64::load_chunk(sc)).store_chunk(dc);
    }

    if !src_rem.is_empty() {
        let k = tail_mask_f64(src_rem.len());
        let x = Avx512DqVlF64::mask_load_fill(k, src_rem);
        tanh_core_x1(x).mask_store(k, dst_rem);
    }
}

#[inline(never)]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
pub(super) fn sqrt_tail_f64(src: &[f64], dst: &mut [f64]) {
    let (src8, src_rem) = src.as_chunks::<8>();
    let (dst8, dst_rem) = dst.as_chunks_mut::<8>();

    for (sc, dc) in src8.iter().zip(dst8) {
        Avx512DqVlF64::load_chunk(sc).sqrt().store_chunk(dc);
    }

    if !src_rem.is_empty() {
        let k = tail_mask_f64(src_rem.len());
        let x = Avx512DqVlF64::mask_load_fill(k, src_rem);
        x.sqrt().mask_store(k, dst_rem);
    }
}

#[inline(never)]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
pub(super) fn recip_sqrt_tail_f64(src: &[f64], dst: &mut [f64]) {
    let (src8, src_rem) = src.as_chunks::<8>();
    let (dst8, dst_rem) = dst.as_chunks_mut::<8>();

    for (sc, dc) in src8.iter().zip(dst8) {
        recip_sqrt_core_x1(Avx512DqVlF64::load_chunk(sc)).store_chunk(dc);
    }

    if !src_rem.is_empty() {
        let k = tail_mask_f64(src_rem.len());
        let x = Avx512DqVlF64::mask_load_fill(k, src_rem);
        recip_sqrt_core_x1(x).mask_store(k, dst_rem);
    }
}

#[inline(never)]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
pub(super) fn limexp_tail_f64(
    src: &[f64],
    dst: &mut [f64],
    x_max: f64,
    v_em_hi: Avx512DqVlF64,
    v_em_lo: Avx512DqVlF64,
) {
    let (src8, src_rem) = src.as_chunks::<8>();
    let (dst8, dst_rem) = dst.as_chunks_mut::<8>();
    let v_xmax = Avx512DqVlF64::splat(x_max);
    let lo = Avx512DqVlF64::splat(-EXP_LIMIT_F64);

    for (sc, dc) in src8.iter().zip(dst8) {
        let x = Avx512DqVlF64::load_chunk(sc);
        if (x.cmpge(lo) & !x.is_pos_inf()) == 0xFF {
            limexp_core_x1(x, v_xmax, v_em_hi, v_em_lo).store_chunk(dc);
        } else {
            limexp_scalar_f64(sc, dc, x_max);
        }
    }

    if !src_rem.is_empty() {
        let k = tail_mask_f64(src_rem.len());
        let x = Avx512DqVlF64::mask_load_fill(k, src_rem);
        if (x.cmpge(lo) & !x.is_pos_inf()) == 0xFF {
            limexp_core_x1(x, v_xmax, v_em_hi, v_em_lo).mask_store(k, dst_rem);
        } else {
            limexp_scalar_f64(src_rem, dst_rem, x_max);
        }
    }
}

#[cold]
#[inline(never)]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
pub(super) fn limexp_cold_f64(
    src: &[f64],
    dst: &mut [f64],
    x_max: f64,
    v_em_hi: Avx512DqVlF64,
    v_em_lo: Avx512DqVlF64,
) {
    limexp_tail_f64(src, dst, x_max, v_em_hi, v_em_lo);
}

#[inline(never)]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
pub(super) fn softplus_tail_f64(src: &[f64], dst: &mut [f64]) {
    let (src8, src_rem) = src.as_chunks::<8>();
    let (dst8, dst_rem) = dst.as_chunks_mut::<8>();
    let limit = Avx512DqVlF64::splat(EXP_LIMIT_F64);

    for (sc, dc) in src8.iter().zip(dst8) {
        let x = Avx512DqVlF64::load_chunk(sc);
        let ax = x.abs();
        if ax.cmple(limit) == 0xFF {
            softplus_core_x1(x, ax).store_chunk(dc);
        } else {
            softplus_scalar_f64(sc, dc);
        }
    }

    if !src_rem.is_empty() {
        let k = tail_mask_f64(src_rem.len());
        let x = Avx512DqVlF64::mask_load_fill(k, src_rem);
        let ax = x.abs();
        if ax.cmple(limit) == 0xFF {
            softplus_core_x1(x, ax).mask_store(k, dst_rem);
        } else {
            softplus_scalar_f64(src_rem, dst_rem);
        }
    }
}

#[cold]
#[inline(never)]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
pub(super) fn softplus_cold_f64(src: &[f64], dst: &mut [f64]) {
    softplus_tail_f64(src, dst);
}

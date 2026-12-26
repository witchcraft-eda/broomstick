//! Unit tests for [`super::MultiTaylorModel`] and its compile-time monomial tables.
#![forbid(unsafe_code)]

use super::table::{MonomialTable, monomial_index};
use super::*;

#[test]
fn multi_taylor_monomial_index_is_exact_bijection_across_dimensions() {
    fn check_table<const D: usize, const ORD: usize>() {
        let table = MonomialTable::for_shape::<D, ORD>();
        let count = monomial_count(D, ORD);
        assert_eq!(table.count(), count);

        let flat = table.exponents_flat();
        assert_eq!(flat.len(), count * D);

        for idx in 0..count {
            let mut exp = [0_u8; D];
            exp.copy_from_slice(&flat[idx * D..(idx + 1) * D]);
            assert_eq!(monomial_index(&exp), idx);
        }

        // Verify multiplication target schedule matches exact exponent addition.
        let deg_offsets = table.deg_offsets();

        for d_i in 0..=ORD {
            let i_start = deg_offsets[d_i];
            let i_end = deg_offsets[d_i + 1];
            let j_end = deg_offsets[ORD - d_i + 1];

            for i in i_start..i_end {
                let row = table.mul_row_start(i);

                for j in 0..j_end {
                    let mut sum = [0_u8; D];

                    for axis in 0..D {
                        sum[axis] = flat[i * D + axis] + flat[j * D + axis];
                    }

                    assert_eq!(table.mul_target(row + j), monomial_index(&sum));
                }
            }
        }
    }

    check_table::<1, 4>();
    check_table::<2, 4>();
    check_table::<3, 3>();
    check_table::<4, 4>();
    check_table::<6, 3>();
    check_table::<8, 3>();
    // Exercise dynamic OwnedMonomialTable fallback (D > MAX_FAST_D).
    check_table::<17, 1>();
}

#[test]
fn multi_taylor_eliminates_multivariate_dependency_and_encloses_algebraic_identities() {
    let dom_x = Interval::from_bounds(-1.0_f64, 2.0).unwrap();
    let dom_y = Interval::from_bounds(0.5_f64, 3.0).unwrap();
    let [x, y] = MultiTaylorModel::<f64, 2, 3>::variables([dom_x, dom_y]).unwrap();

    // Exact cancellation: (x + y) * (x - y) - (x^2 - y^2) == 0!
    let lhs = (&x + &y) * (&x - &y);
    let rhs = x.square() - y.square();
    let diff = (lhs - rhs).enclosure();

    assert!(diff.contains(0.0));
    assert!(diff.width().unwrap() <= 1e-13, "diff={diff:?}");

    // Separable quadratic x*(1 - x) + y*(3 - y): exact vertex enclosure!
    let one = MultiTaylorModel::<f64, 2, 3>::constant(1.0).unwrap();
    let three = MultiTaylorModel::<f64, 2, 3>::constant(3.0).unwrap();
    let quad = &(&x * &(&one - &x)) + &(&y * &(&three - &y));
    let enc = quad.enclosure();

    // x(1 - x) on [-1, 2] has range [-2, 0.25]; y(3 - y) on [0.5, 3] has range [0, 2.25].
    // Exact sum range: [-2, 2.5].
    assert!(enc.contains(-2.0) && enc.contains(2.5));
    assert!(enc.width().unwrap() <= 4.5 + 1e-12, "enc={enc:?}");
}

#[test]
fn multi_taylor_into_methods_and_constant_fast_path_match_operators() {
    let dom_x = Interval::from_bounds(-0.5_f64, 1.5).unwrap();
    let dom_y = Interval::from_bounds(0.25_f64, 1.25).unwrap();
    let [x, y] = MultiTaylorModel::<f64, 2, 4>::variables([dom_x, dom_y]).unwrap();
    let a = &(&x * &x) + &(&y * &MultiTaylorModel::constant(2.5).unwrap());
    let b = (&x - &y).add_remainder(Interval::from_bounds(-1e-4, 2e-4).unwrap());
    let c = MultiTaylorModel::<f64, 2, 4>::from_interval(Interval::from_bounds(1.1, 1.3).unwrap());
    let mut out = MultiTaylorModel::<f64, 2, 4>::constant(0.0).unwrap();

    a.add_into(&b, &mut out);
    assert_eq!(out, &a + &b);

    a.sub_into(&b, &mut out);
    assert_eq!(out, &a - &b);

    a.mul_into(&b, &mut out);
    assert_eq!(out, &a * &b);

    a.scale_into(Interval::from_bounds(-2.0, 3.0).unwrap(), &mut out);
    assert_eq!(out, a.scale(Interval::from_bounds(-2.0, 3.0).unwrap()));

    a.neg_into(&mut out);
    assert_eq!(out, -&a);

    // Constant * polynomial and constant * constant enclose all sampled values.
    let ca = &c * &a;
    let ac = &a * &c;
    assert_eq!(ca, ac);

    let pt_vars = MultiTaylorModel::<f64, 2, 4>::variables([
        Interval::point(0.75).unwrap(),
        Interval::point(0.8).unwrap(),
    ])
    .unwrap();
    let pt_val = (&(&pt_vars[0] * &pt_vars[0])
        + &(&pt_vars[1] * &MultiTaylorModel::constant(2.5).unwrap()))
        .enclosure();
    assert!(pt_val.contains(0.75 * 0.75 + 2.5 * 0.8));
    assert!(pt_val.width().unwrap() <= 1e-14);
}

#[cfg(feature = "exact")]
#[test]
fn multi_taylor_4d_pvt_worst_case_corner_analysis_beats_naive_interval_and_encloses_all_corners() {
    // Rigorous 4D PVT Worst-Case Corner Analysis (WCA) for CMOS gate delay:
    //   t_pd(Vdd, T, dVth, dL) = Vdd / (Vdd - (0.35 + dVth - 0.0008 * T))^1.5 * (1 + dL) * exp(0.002 * T)
    // Over correlated box:
    //   Vdd  in [0.85, 0.95] V
    //   T    in [-20.0, 100.0] C  (normalized in model via scaled T)
    //   dVth in [-0.03, +0.03] V
    //   dL   in [-0.08, +0.08] (relative gate-length variation)
    let b_vdd = Interval::from_bounds(0.85_f64, 0.95).unwrap();
    let b_t = Interval::from_bounds(-20.0_f64, 100.0).unwrap();
    let b_dvth = Interval::from_bounds(-0.03_f64, 0.03).unwrap();
    let b_dl = Interval::from_bounds(-0.08_f64, 0.08).unwrap();

    let eval_exact = |vdd: f64, temp: f64, dvth: f64, dl: f64| -> f64 {
        let vov = vdd - (0.35 + dvth - 0.0008 * temp);
        let inv_vov15 = 1.0 / (vov * vov.sqrt());
        vdd * inv_vov15 * (1.0 + dl) * (0.002 * temp).exp()
    };

    // 1. Naive multivariate interval arithmetic (suffers severe Vdd dependency blow-up!).
    let iv_vov =
        b_vdd - (Interval::point(0.35).unwrap() + b_dvth - Interval::point(0.0008).unwrap() * b_t);
    let iv_tpd = b_vdd.checked_div(iv_vov * iv_vov.sqrt().unwrap()).unwrap()
        * (Interval::ONE + b_dl)
        * (Interval::point(0.002).unwrap() * b_t).exp();

    // 2. Certified 4D order-4 Multivariate Taylor Model!
    let [vdd, temp, dvth, dl] =
        MultiTaylorModel::<f64, 4, 4>::variables([b_vdd, b_t, b_dvth, b_dl]).unwrap();

    let c_035 = MultiTaylorModel::<f64, 4, 4>::constant(0.35).unwrap();
    let c_1 = MultiTaylorModel::<f64, 4, 4>::constant(1.0).unwrap();
    let vth = &(&c_035 + &dvth) - &temp.scale(Interval::point(0.0008).unwrap());
    let vov = &vdd - &vth;
    let vov15 = &vov * &vov.sqrt().unwrap();
    let temp_fac = temp.scale(Interval::point(0.002).unwrap()).exp().unwrap();
    let tm_tpd = &(&vdd.checked_div(&vov15).unwrap() * &(&c_1 + &dl)) * &temp_fac;

    let tm_enc = tm_tpd.enclosure();
    let tm_sub = tm_tpd.enclosure_subdivided(4);

    // Verify strict containment of all 16 corners + 5^4 = 625 grid points!
    let mut true_min = f64::INFINITY;
    let mut true_max = f64::NEG_INFINITY;

    for i0 in 0..5 {
        let v = 0.85 + 0.10 * (i0 as f64) / 4.0;
        for i1 in 0..5 {
            let t = -20.0 + 120.0 * (i1 as f64) / 4.0;
            for i2 in 0..5 {
                let dv = -0.03 + 0.06 * (i2 as f64) / 4.0;
                for i3 in 0..5 {
                    let d = -0.08 + 0.16 * (i3 as f64) / 4.0;
                    let exact = eval_exact(v, t, dv, d);
                    true_min = true_min.min(exact);
                    true_max = true_max.max(exact);

                    assert!(
                        tm_enc.contains(exact),
                        "tm_enc {tm_enc:?} missed exact={exact} at ({v},{t},{dv},{d})"
                    );
                    assert!(
                        tm_sub.contains(exact),
                        "tm_sub {tm_sub:?} missed exact={exact} at ({v},{t},{dv},{d})"
                    );
                }
            }
        }
    }

    let naive_w = iv_tpd.width().unwrap();
    let tm_w = tm_enc.width().unwrap();
    let sub_w = tm_sub.width().unwrap();
    let true_w = true_max - true_min;

    // Taylor Model enclosure is strictly tighter than naive interval arithmetic and
    // subdivided Taylor Model cuts width by nearly 2x while enclosing all 625 corners!
    assert!(
        tm_w < 0.75 * naive_w,
        "tm_w={tm_w} vs naive_w={naive_w}, true_w={true_w}"
    );
    assert!(
        sub_w < 0.60 * naive_w && sub_w < 1.45 * true_w,
        "sub_w={sub_w} vs true_w={true_w}, naive_w={naive_w}"
    );

    // Also verify point evaluation and transcendental identity sin^2(x + y) + cos^2(x + y) == 1.
    let center_pt = tm_tpd.eval_point([0.0, 0.0, 0.0, 0.0]).unwrap();
    assert!(center_pt.contains(eval_exact(0.90, 40.0, 0.0, 0.0)));

    let [ax, ay] = MultiTaylorModel::<f64, 2, 5>::variables([
        Interval::from_bounds(0.1, 0.4).unwrap(),
        Interval::from_bounds(-0.2, 0.3).unwrap(),
    ])
    .unwrap();
    let sum = &ax + &ay;
    let pyth = (sum.sin().unwrap().square() + sum.cos().unwrap().square()).enclosure();
    assert!(pyth.contains(1.0), "pyth={pyth:?}");
    assert!(pyth.width().unwrap() < 1e-3, "pyth={pyth:?}");

    let exp_ln = ax.exp().unwrap().ln().unwrap();
    let diff_ln = (&exp_ln - &ax).enclosure();
    assert!(diff_ln.contains(0.0), "diff_ln={diff_ln:?}");
    assert!(diff_ln.width().unwrap() < 1e-3, "diff_ln={diff_ln:?}");
}

#[test]
fn multi_taylor_subdivided_and_algebraic_smoke_miri() {
    let [x, y] = MultiTaylorModel::<f64, 2, 2>::variables([
        Interval::from_bounds(0.75, 1.25).unwrap(),
        Interval::from_bounds(1.0, 1.5).unwrap(),
    ])
    .unwrap();

    let prod = &x * &y;
    let inv = prod.recip().unwrap();
    let root = prod.sqrt().unwrap();
    let quot = x.checked_div(&y).unwrap();
    let p3 = x.powi(3).unwrap();

    let enc_sub = prod.enclosure_subdivided(2);
    let pt = prod.eval_point([0.0, 0.0]).unwrap();

    assert!(enc_sub.contains(1.25));
    assert!(pt.contains(1.25));
    assert!(inv.enclosure().contains(1.0 / 1.25));
    assert!(root.enclosure().contains(1.25_f64.sqrt()));
    assert!(quot.enclosure().contains(1.0 / 1.25));
    assert!(p3.enclosure().contains(1.0));
}

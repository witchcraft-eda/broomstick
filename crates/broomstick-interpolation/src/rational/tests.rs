use alloc::vec;

#[cfg(feature = "complex")]
use broomstick_complex::Complex64;

use super::*;
#[cfg(feature = "complex")]
use broomstick_core::Magnitude as _;

#[test]
fn aaa_approximates_sqrt_branch_cut_and_improves_with_lawson() {
    // Exponentially clustered nodes near the x = 0 branch-point singularity of sqrt(x).
    let n = 160_usize;
    let mut xs = Vec::with_capacity(n);
    let mut ys = Vec::with_capacity(n);

    for i in 0..n {
        let t = (i as f64) / ((n - 1) as f64);
        let x = if i == 0 {
            0.0
        } else {
            10.0_f64.powf(-12.0 * (1.0 - t))
        };
        xs.push(x);
        ys.push(x.sqrt());
    }

    let aaa = AaaApproximant::fit(&xs, &ys, AaaOptions::default().with_tol(1e-12)).unwrap();

    assert!(aaa.max_error() < 1e-11, "max_err={:e}", aaa.max_error());
    assert!(aaa.degree() <= 45, "degree={}", aaa.degree());

    // Check accuracy and analytic derivative at off-sample test points.
    for &x in &[1e-6_f64, 1e-3, 0.04, 0.25, 0.81] {
        let (v, dv) = aaa.eval_with_derivative(x).unwrap();
        let exact_v = x.sqrt();
        let exact_dv = 0.5 / exact_v;

        assert!((v - exact_v).abs() < 1e-11, "x={x}: v={v}, exact={exact_v}");
        assert!(
            (dv - exact_dv).abs() < 1e-8 * exact_dv,
            "x={x}: dv={dv}, exact={exact_dv}"
        );
    }

    // Lawson minimax refinement reduces L_inf error on low-degree rational fit to |x|.
    let m_abs = 81_usize;
    let xa: Vec<f64> = (0..m_abs)
        .map(|i| -1.0 + 2.0 * (i as f64) / ((m_abs - 1) as f64))
        .collect();
    let ya: Vec<f64> = xa.iter().map(|x| x.abs()).collect();

    let plain = AaaApproximant::fit(
        &xa,
        &ya,
        AaaOptions::default()
            .with_max_degree(7)
            .with_tol(0.0)
            .with_cleanup_tol(0.0),
    )
    .unwrap();
    let lawson = AaaApproximant::fit(
        &xa,
        &ya,
        AaaOptions::default()
            .with_max_degree(7)
            .with_tol(0.0)
            .with_cleanup_tol(0.0)
            .with_lawson_iters(15),
    )
    .unwrap();

    assert!(
        lawson.max_error() <= plain.max_error(),
        "lawson {:e} vs plain {:e}",
        lawson.max_error(),
        plain.max_error()
    );
}

#[test]
fn aaa_recovers_tan_meromorphic_poles_and_residues_to_1e_12() {
    // Sample tan(x) on [-1.5, 1.5] avoiding ±pi/2; AAA recovers BOTH poles at ±pi/2
    // with residues -1.0 to < 1e-12!
    let n = 120_usize;
    let xs: Vec<f64> = (0..n)
        .map(|i| -1.5 + 3.0 * (i as f64) / ((n - 1) as f64))
        .collect();
    let ys: Vec<f64> = xs.iter().map(|&x| x.tan()).collect();

    let aaa = AaaApproximant::fit(&xs, &ys, AaaOptions::default().with_tol(1e-13)).unwrap();

    assert!(aaa.max_error() < 1e-12, "max_err={:e}", aaa.max_error());

    let prs = aaa.poles_residues();
    let half_pi = core::f64::consts::FRAC_PI_2;

    let pos_pole = prs
        .iter()
        .min_by(|a, b| {
            ((a.pole_re - half_pi).hypot(a.pole_im))
                .total_cmp(&((b.pole_re - half_pi).hypot(b.pole_im)))
        })
        .unwrap();
    let neg_pole = prs
        .iter()
        .min_by(|a, b| {
            ((a.pole_re + half_pi).hypot(a.pole_im))
                .total_cmp(&((b.pole_re + half_pi).hypot(b.pole_im)))
        })
        .unwrap();

    assert!((pos_pole.pole_re - half_pi).abs() < 1e-12);
    assert!(pos_pole.pole_im.abs() < 1e-12);
    assert!((pos_pole.res_re + 1.0).abs() < 1e-11);

    assert!((neg_pole.pole_re + half_pi).abs() < 1e-12);
    assert!(neg_pole.pole_im.abs() < 1e-12);
    assert!((neg_pole.res_re + 1.0).abs() < 1e-11);

    // Derivative at a support node and an off-node point both match sec^2(x).
    for &x in &[aaa.support_nodes()[0], 0.63_f64] {
        let (v, dv) = aaa.eval_with_derivative(x).unwrap();
        let exact_dv = 1.0 / (x.cos() * x.cos());
        assert!((v - x.tan()).abs() < 1e-12);
        assert!((dv - exact_dv).abs() < 1e-10 * exact_dv);
    }
}

#[cfg(feature = "complex")]
#[test]
fn complex_aaa_recovers_resonant_sparameter_poles_and_enforces_lhp_stability() {
    // 4-pole resonant RLC / S-parameter transfer function sampled along s = j * omega:
    // H(s) = 0.2 + r1/(s - p1) + conj(r1)/(s - conj(p1)) + r2/(s - p2) + conj(r2)/(s - conj(p2))
    let p1 = Complex64::new(-0.15, 2.0);
    let r1 = Complex64::new(0.4, -0.25);
    let p2 = Complex64::new(-0.35, 5.5);
    let r2 = Complex64::new(-0.3, 0.5);
    let d_true = 0.2_f64;

    let eval_true = |s: Complex64| {
        Complex64::from(d_true)
            + r1 / (s - p1)
            + r1.conj() / (s - p1.conj())
            + r2 / (s - p2)
            + r2.conj() / (s - p2.conj())
    };

    let n = 120_usize;
    let mut s_pts = Vec::with_capacity(n);
    let mut h_pts = Vec::with_capacity(n);

    for i in 0..n {
        let w = -8.0 + 16.0 * (i as f64) / ((n - 1) as f64);
        let s = Complex64::new(0.0, w);
        s_pts.push(s);
        h_pts.push(eval_true(s));
    }

    let aaa =
        ComplexAaaApproximant::fit(&s_pts, &h_pts, AaaOptions::default().with_tol(1e-13)).unwrap();

    assert!(aaa.max_error() < 1e-12, "max_err={:e}", aaa.max_error());
    assert_eq!(aaa.poles_residues().len(), 4);

    let prs = aaa.poles_residues();

    for target in [p1, p1.conj(), p2, p2.conj()] {
        let dist = prs
            .iter()
            .map(|pr| (pr.pole() - target).abs())
            .fold(f64::INFINITY, f64::min);
        assert!(dist < 1e-11, "missed pole {target:?}, min dist={dist:e}");
    }

    // Now inject an artificial unstable RHP pole (+0.2 + 3.0i) into a noisy dataset
    // and verify MirrorToLhp / DiscardUnstable produce a strictly causal LHP model.
    let p_bad = Complex64::new(0.2, 3.0);
    let r_bad = Complex64::new(0.05, 0.02);
    let h_unstable: Vec<Complex64> = s_pts
        .iter()
        .map(|&s| eval_true(s) + r_bad / (s - p_bad) + r_bad.conj() / (s - p_bad.conj()))
        .collect();

    let aaa_bad =
        ComplexAaaApproximant::fit(&s_pts, &h_unstable, AaaOptions::default().with_tol(1e-12))
            .unwrap();

    assert!(
        aaa_bad
            .poles_residues()
            .iter()
            .any(|pr| !pr.is_lhp_stable())
    );

    let mirrored = aaa_bad
        .to_stable_pole_residue_model(&s_pts, &h_unstable, StabilityPolicy::MirrorToLhp)
        .unwrap();
    let discarded = aaa_bad
        .to_stable_pole_residue_model(&s_pts, &h_pts, StabilityPolicy::DiscardUnstable)
        .unwrap();

    assert!(mirrored.is_stable());
    assert!(discarded.is_stable());
    assert_eq!(discarded.poles_residues.len(), 4);

    for (&s, &h) in s_pts.iter().zip(h_pts.iter()) {
        assert!((discarded.eval_complex(s) - h).abs() < 1e-11);
    }
}

#[test]
fn incremental_qr_maintains_orthonormality_and_matches_full_qr_singular_vector() {
    use super::linalg::{IncrementalQr, smallest_right_singular_vector};

    let n = 600_usize;
    let max_m = 32_usize;
    let mut z = Vec::with_capacity(n);
    let mut f = Vec::with_capacity(n);

    for i in 0..n {
        let w = -10.0 + 20.0 * (i as f64) / ((n - 1) as f64);
        let zi = C64::new(0.0, w);
        // Smooth meromorphic complex function with nontrivial phase and high degree.
        let fi = C64::new((0.6 * w).cos(), (0.6 * w).sin())
            .div(C64::new(1.2, 0.3 * w))
            .add(C64::ONE.div(zi.sub(C64::new(-0.8, 3.2))))
            .add(C64::ONE.div(zi.sub(C64::new(-0.8, -3.2))));
        z.push(zi);
        f.push(fi);
    }

    let mut test_idx: Vec<usize> = (0..n).collect();
    let mut f_sup: Vec<C64> = Vec::with_capacity(max_m);
    let mut cauchy_cols: Vec<Vec<C64>> = Vec::with_capacity(max_m);
    let mut qr = IncrementalQr::new(max_m, n);
    let mut qr_valid = false;

    for step in 0..max_m {
        // Pick varied positions (first, middle, last, strided) to exercise row downdate.
        let pick_pos = match step % 4 {
            0 => 0,
            1 => test_idx.len() / 2,
            2 => test_idx.len() - 1,
            _ => (step * 17) % test_idx.len(),
        };

        let pick = test_idx.swap_remove(pick_pos);
        let s_new = z[pick];
        f_sup.push(f[pick]);

        let mut c_col = vec![C64::ZERO; n];

        for i in 0..n {
            let diff = z[i].sub(s_new);

            if diff.abs() != 0.0 {
                c_col[i] = C64::ONE.div(diff);
            }
        }

        cauchy_cols.push(c_col);

        let m = f_sup.len();
        let rows = test_idx.len();

        if m == 1 {
            let col0: Vec<C64> = test_idx
                .iter()
                .map(|&ti| f[ti].sub(f_sup[0]).mul(cauchy_cols[0][ti]))
                .collect();
            qr_valid = qr.init_first_col(col0);
        } else {
            if qr_valid {
                qr_valid = qr.downdate_row(pick_pos);
            }

            if qr_valid {
                let col_new: Vec<C64> = test_idx
                    .iter()
                    .map(|&ti| f[ti].sub(f_sup[m - 1]).mul(cauchy_cols[m - 1][ti]))
                    .collect();
                qr_valid = qr.append_column(col_new);
            } else {
                qr.rebuild_from_cauchy(&test_idx, &f, &f_sup, &cauchy_cols);
                qr_valid = true;
            }
        }

        // Verify Q^* Q == I and Q R == L whenever Q is active (non-rank-deficient).
        if qr_valid {
            let q_cols = qr.q_cols();
            assert_eq!(q_cols.len(), m);

            let mut max_orth_err = 0.0_f64;

            for a in 0..m {
                for b in a..m {
                    let mut dot = C64::ZERO;

                    for r in 0..rows {
                        dot = dot.add(q_cols[a][r].conj().mul(q_cols[b][r]));
                    }

                    let target = if a == b { C64::ONE } else { C64::ZERO };
                    max_orth_err = max_orth_err.max(dot.sub(target).abs());
                }
            }

            assert!(
                max_orth_err < 1e-12,
                "step {step} (m={m}): orthogonality error {max_orth_err:e}"
            );

            let mut max_rec_err = 0.0_f64;
            let mut max_l = 0.0_f64;

            for c in 0..m {
                for (r, &ti) in test_idx.iter().enumerate() {
                    let exact = f[ti].sub(f_sup[c]).mul(cauchy_cols[c][ti]);
                    max_l = max_l.max(exact.abs());

                    let mut recon = C64::ZERO;

                    for (j, qj) in q_cols.iter().enumerate().take(c + 1) {
                        recon = recon.add(qj[r].mul(qr.r_entry(j, c)));
                    }

                    max_rec_err = max_rec_err.max(recon.sub(exact).abs());
                }
            }

            let rel_rec = max_rec_err / max_l.max(1.0);
            assert!(
                rel_rec < 1e-12,
                "step {step} (m={m}): Q*R reconstruction rel err {rel_rec:e}"
            );
        }

        // Spot-check smallest right singular value against fresh full-QR SVD.
        if m >= 2 && (m == 10 || m == 20 || m == max_m) {
            let w_inc = qr.smallest_right_singular_vector();
            let mut loewner = vec![C64::ZERO; rows * m];

            for (r, &ti) in test_idx.iter().enumerate() {
                for c in 0..m {
                    loewner[r * m + c] = f[ti].sub(f_sup[c]).mul(cauchy_cols[c][ti]);
                }
            }

            let w_ref = smallest_right_singular_vector(rows, m, &loewner);

            let residual_norm = |w: &[C64]| -> f64 {
                let mut sq = 0.0_f64;

                for r in 0..rows {
                    let mut acc = C64::ZERO;

                    for c in 0..m {
                        acc = acc.add(loewner[r * m + c].mul(w[c]));
                    }

                    sq += acc.abs_sq();
                }

                sq.sqrt()
            };

            let frob_l = loewner
                .iter()
                .map(|c| c.abs_sq())
                .sum::<f64>()
                .sqrt()
                .max(1.0);
            let s_inc = residual_norm(&w_inc);
            let s_ref = residual_norm(&w_ref);
            let diff = (s_inc - s_ref).abs();
            assert!(
                diff <= 1e-12 * frob_l,
                "step {step} (m={m}): sigma_min mismatch inc={s_inc:e} vs ref={s_ref:e} (diff={diff:e}, frob={frob_l:e})"
            );
        }
    }
}

#[test]
fn high_degree_real_aaa_and_lawson_parity_n800() {
    // High-degree real benchmark (N = 800) with multiple sharp Lorentzian peaks + smooth carrier
    // requiring degree m = 25..40 to achieve < 1e-12 accuracy, plus Lawson minimax parity.
    let n = 800_usize;
    let poles_re = [-0.82, -0.55, -0.31, -0.12, 0.08, 0.27, 0.49, 0.74];
    let poles_im = [0.06, 0.05, 0.045, 0.05, 0.04, 0.055, 0.05, 0.065];
    let res_re = [0.35, -0.42, 0.28, 0.51, -0.37, 0.44, -0.29, 0.33];

    let eval_f = |x: f64| -> f64 {
        let mut s = 0.15 * (2.3 * x).cos() * (-0.4 * x * x).exp();

        for k in 0..poles_re.len() {
            let pr = poles_re[k];
            let pi = poles_im[k];
            let rr = res_re[k];
            // 2 * Re(rr / (x - (pr + i pi))) = 2 * rr * (x - pr) / ((x - pr)^2 + pi^2)
            let dx = x - pr;
            s += 2.0 * rr * dx / (dx * dx + pi * pi);
        }

        s
    };

    let xs: Vec<f64> = (0..n)
        .map(|i| -1.0 + 2.0 * (i as f64) / ((n - 1) as f64))
        .collect();
    let ys: Vec<f64> = xs.iter().map(|&x| eval_f(x)).collect();

    let aaa = AaaApproximant::fit(
        &xs,
        &ys,
        AaaOptions::default().with_tol(1e-13).with_max_degree(50),
    )
    .unwrap();

    assert!(
        aaa.support_count() >= 20 && aaa.support_count() <= 45,
        "expected high-degree support count in 20..=45, got {}",
        aaa.support_count()
    );
    assert!(aaa.max_error() < 1e-12, "max_err={:e}", aaa.max_error());

    // Verify every true conjugate pole pair is recovered to < 1e-11!
    let prs = aaa.poles_residues();

    for k in 0..poles_re.len() {
        for &sign in &[1.0_f64, -1.0] {
            let target_im = sign * poles_im[k];
            let best = prs
                .iter()
                .min_by(|a, b| {
                    (a.pole_re - poles_re[k])
                        .hypot(a.pole_im - target_im)
                        .total_cmp(&(b.pole_re - poles_re[k]).hypot(b.pole_im - target_im))
                })
                .unwrap();
            let pole_dist = (best.pole_re - poles_re[k]).hypot(best.pole_im - target_im);
            let res_dist = (best.res_re - res_re[k]).hypot(best.res_im);
            assert!(
                pole_dist < 1e-11,
                "missed pole ({}, {target_im}): dist={pole_dist:e}",
                poles_re[k]
            );
            assert!(
                res_dist < 1e-10,
                "residue mismatch at pole ({}, {target_im}): dist={res_dist:e}",
                poles_re[k]
            );
        }
    }

    // Verify off-sample evaluation accuracy across dense midpoint grid.
    for i in 0..(n - 1) {
        let xm = f64::midpoint(xs[i], xs[i + 1]);
        let err = (aaa.eval(xm).unwrap() - eval_f(xm)).abs();
        assert!(err < 1e-11, "off-sample err at {xm}: {err:e}");
    }

    // Verify value-only Cauchy Lawson IRLS on N = 500 with degree 18.
    let n_law = 500_usize;
    let xl: Vec<f64> = (0..n_law)
        .map(|i| -1.0 + 2.0 * (i as f64) / ((n_law - 1) as f64))
        .collect();
    let yl: Vec<f64> = xl
        .iter()
        .map(|&x| (x - 0.17).abs() + 0.5 * (x + 0.43).abs())
        .collect();

    let plain = AaaApproximant::fit(
        &xl,
        &yl,
        AaaOptions::default()
            .with_max_degree(18)
            .with_tol(0.0)
            .with_cleanup_tol(0.0),
    )
    .unwrap();
    let lawson = AaaApproximant::fit(
        &xl,
        &yl,
        AaaOptions::default()
            .with_max_degree(18)
            .with_tol(0.0)
            .with_cleanup_tol(0.0)
            .with_lawson_iters(10),
    )
    .unwrap();

    assert!(
        lawson.max_error() <= plain.max_error(),
        "lawson {:e} > plain {:e}",
        lawson.max_error(),
        plain.max_error()
    );

    // Check reported max_error matches actual direct eval max error to < 1e-12.
    let actual_max = xl
        .iter()
        .zip(&yl)
        .map(|(&x, &y)| (lawson.eval(x).unwrap() - y).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        (actual_max - lawson.max_error()).abs() < 1e-12,
        "lawson reported {:e} vs actual {:e}",
        lawson.max_error(),
        actual_max
    );
}

#[cfg(feature = "complex")]
#[test]
fn high_degree_complex_aaa_24_pole_network_n800_and_eval_parity() {
    // 12 conjugate pairs = 24 resonant LHP poles sampled on N = 800 imaginary frequencies s = j*w.
    let n = 800_usize;
    let mut true_poles = Vec::with_capacity(24);
    let mut true_res = Vec::with_capacity(24);

    for k in 0..12 {
        let kf = k as f64;
        let p = Complex64::new(-0.12 - 0.03 * (kf % 4.0), 1.0 + 1.15 * kf);
        let r = Complex64::new(
            0.25 * (if k % 2 == 0 { 1.0 } else { -1.0 }),
            0.15 - 0.02 * kf,
        );
        true_poles.push(p);
        true_res.push(r);
        true_poles.push(p.conj());
        true_res.push(r.conj());
    }

    let d_true = Complex64::new(0.35, 0.0);
    let eval_true = |s: Complex64| -> Complex64 {
        let mut acc = d_true;

        for (&p, &r) in true_poles.iter().zip(&true_res) {
            acc += r / (s - p);
        }

        acc
    };

    let s_pts: Vec<Complex64> = (0..n)
        .map(|i| Complex64::new(0.0, -16.0 + 32.0 * (i as f64) / ((n - 1) as f64)))
        .collect();
    let h_pts: Vec<Complex64> = s_pts.iter().map(|&s| eval_true(s)).collect();

    let aaa = ComplexAaaApproximant::fit(
        &s_pts,
        &h_pts,
        AaaOptions::default().with_tol(1e-13).with_max_degree(45),
    )
    .unwrap();

    assert!(
        aaa.support_count() >= 25 && aaa.support_count() <= 35,
        "unexpected support_count={}",
        aaa.support_count()
    );
    assert!(aaa.max_error() < 1e-12, "max_err={:e}", aaa.max_error());

    let prs = aaa.poles_residues();
    assert_eq!(prs.len(), 24, "expected 24 clean poles, got {}", prs.len());

    for (&tp, &tr) in true_poles.iter().zip(&true_res) {
        let best = prs
            .iter()
            .min_by(|a, b| (a.pole() - tp).abs().total_cmp(&(b.pole() - tp).abs()))
            .unwrap();
        assert!(
            (best.pole() - tp).abs() < 1e-11,
            "pole mismatch for {tp:?}: got {:?}",
            best.pole()
        );
        assert!(
            (best.residue() - tr).abs() < 1e-10,
            "residue mismatch for {tp:?}: got {:?} vs {tr:?}",
            best.residue()
        );
    }

    // Verify fast value-only ComplexAaaApproximant::eval matches eval_with_derivative().0.
    for &probe in &[
        aaa.support_nodes()[0],
        Complex64::new(0.0, 3.7),
        Complex64::new(-0.05, -7.25),
    ] {
        let v_only = aaa.eval(probe).unwrap();
        let (v_both, _) = aaa.eval_with_derivative(probe).unwrap();
        assert!((v_only - v_both).abs() < 1e-14);
        assert!((v_only - eval_true(probe)).abs() < 1e-12);
    }
}

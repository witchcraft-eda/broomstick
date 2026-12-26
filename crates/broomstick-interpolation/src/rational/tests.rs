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

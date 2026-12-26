use crate::rational::{AaaOptions, StabilityPolicy};
use broomstick_complex::Complex64;

use broomstick_core::Magnitude as _;

use super::*;

/// Exact coupled 2-port passive resonant RLC ladder network:
/// Series arm R1 + s*L1 + 1/(s*C1) between ports 1 & 2, with shunt conductance G_s + s*C_s
/// at both ports, converted to 50-ohm scattering parameters S(s) = (I - Z0 Y)(I + Z0 Y)^{-1}.
fn coupled_rlc_2port_s_matrix(s: Complex64) -> [Complex64; 4] {
    let z0 = 50.0_f64;
    let r1 = 12.0;
    let l1 = 1.5;
    let c1 = 0.12;
    let g_shunt = 0.004;
    let c_shunt = 0.08;

    let z_series = Complex64::from(r1) + s * l1 + Complex64::from(1.0) / (s * c1);
    let y_series = Complex64::from(1.0) / z_series;
    let y_shunt = Complex64::from(g_shunt) + s * c_shunt;

    // 2×2 admittance matrix Y = [[y_shunt + y_series, -y_series], [-y_series, y_shunt + y_series]]
    let y11 = y_shunt + y_series;
    let y12 = -y_series;

    // Normalized admittance y_n = Z0 * Y.
    let a = y11 * z0;
    let b = y12 * z0;

    // S = (I - y_n) * (I + y_n)^{-1} for symmetric 2×2:
    // Eigenvalues of y_n are e_even = a + b, e_odd = a - b:
    let s_even = (Complex64::from(1.0) - (a + b)) / (Complex64::from(1.0) + (a + b));
    let s_odd = (Complex64::from(1.0) - (a - b)) / (Complex64::from(1.0) + (a - b));
    let s11 = (s_even + s_odd) * 0.5;
    let s12 = (s_even - s_odd) * 0.5;

    [s11, s12, s12, s11]
}

#[test]
fn vector_aaa_reproduces_coupled_2port_rlc_s_matrix_to_1e_10_and_enforces_passivity() {
    let n_pos = 70_usize;
    let mut s_pts = Vec::with_capacity(2 * n_pos);
    let mut h_pts = Vec::with_capacity(2 * n_pos * 4);
    let mut check_omegas = Vec::with_capacity(2 * n_pos);

    for i in 0..n_pos {
        let w = 0.15 + 12.0 * (i as f64) / ((n_pos - 1) as f64);

        for &signed_w in &[-w, w] {
            let s = Complex64::new(0.0, signed_w);
            s_pts.push(s);
            check_omegas.push(signed_w);
            h_pts.extend_from_slice(&coupled_rlc_2port_s_matrix(s));
        }
    }

    let vaaa =
        VectorAaaApproximant::fit(2, 2, &s_pts, &h_pts, AaaOptions::default().with_tol(1e-12))
            .unwrap();

    assert!(vaaa.max_error() < 1e-11, "max_err={:e}", vaaa.max_error());
    assert!(vaaa.poles().len() <= 8, "poles={}", vaaa.poles().len());

    // Check off-sample frequencies to < 1e-10 across all 4 entries.
    let mut eval_buf = [Complex64::new(0.0, 0.0); 4];

    for &w in &[0.5_f64, 1.73, 3.85, 7.12, 11.4] {
        let s = Complex64::new(0.0, w);
        vaaa.eval_into(s, &mut eval_buf).unwrap();
        let exact = coupled_rlc_2port_s_matrix(s);

        for e in 0..4 {
            assert!(
                (eval_buf[e] - exact[e]).abs() < 1e-10,
                "w={w} entry={e}: got={:?}, exact={:?}",
                eval_buf[e],
                exact[e]
            );
        }
    }

    // Convert to strictly causal shared-pole MatrixPoleResidueModel and verify passivity.
    let model = vaaa
        .to_matrix_pole_residue_model(&s_pts, &h_pts, StabilityPolicy::MirrorToLhp)
        .unwrap();

    assert!(model.is_stable());

    for &w in &[0.5_f64, 2.35, 6.1, 10.7] {
        let s = Complex64::new(0.0, w);
        let got = model.eval(s).unwrap();
        let exact = coupled_rlc_2port_s_matrix(s);

        for e in 0..4 {
            assert!(
                (got[e] - exact[e]).abs() < 1e-10,
                "model w={w} entry={e}: err={:e}",
                (got[e] - exact[e]).abs()
            );
        }
    }

    let clean_report = model
        .check_passivity(&check_omegas, PassivityMode::Scattering)
        .unwrap();
    assert!(clean_report.is_passive, "report={clean_report:?}");

    // Inject a small non-passive amplification perturbation (+4% gain on D and residues)
    // and verify convex passivity enforcement restores strict passivity!
    let mut perturbed = model.clone();

    for d in &mut perturbed.d_matrix {
        *d *= 1.04;
    }

    for r in &mut perturbed.residues {
        for entry in r {
            *entry *= 1.04;
        }
    }

    let pre_report = perturbed
        .check_passivity(&check_omegas, PassivityMode::Scattering)
        .unwrap();
    assert!(
        !pre_report.is_passive,
        "perturbed network should violate passivity: {pre_report:?}"
    );

    let post_report = perturbed
        .enforce_passivity(&s_pts, &check_omegas, PassivityMode::Scattering, 200)
        .unwrap();
    assert!(
        post_report.is_passive,
        "passivity enforcement failed: {post_report:?}"
    );
    assert!(post_report.worst_margin >= 0.0);

    // Also test Admittance (positive-real) passivity enforcement on a slightly active 2×2 Y-model.
    let p_y = Complex64::new(-1.0, 2.0);
    let y_poles = vec![p_y, p_y.conj()];
    let r_y = vec![
        Complex64::new(0.8, -0.2),
        Complex64::new(-0.3, 0.1),
        Complex64::new(-0.3, 0.1),
        Complex64::new(0.8, -0.2),
    ];
    let r_y_conj: Vec<Complex64> = r_y.iter().map(|c| c.conj()).collect();
    let d_y = vec![
        Complex64::new(-0.05, 0.0),
        Complex64::new(0.0, 0.0),
        Complex64::new(0.0, 0.0),
        Complex64::new(-0.05, 0.0),
    ];

    let mut y_model = MatrixPoleResidueModel::new(2, 2, y_poles, vec![r_y, r_y_conj], d_y).unwrap();
    let y_omegas: Vec<f64> = (-40..=40).map(|i| i as f64 * 0.25).collect();
    let y_pre = y_model
        .check_passivity(&y_omegas, PassivityMode::Admittance)
        .unwrap();
    assert!(!y_pre.is_passive);

    let y_post = y_model
        .enforce_passivity(&[], &y_omegas, PassivityMode::Admittance, 150)
        .unwrap();
    assert!(y_post.is_passive, "Y passivity failed: {y_post:?}");
}

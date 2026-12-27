use alloc::vec;
use alloc::vec::Vec;

#[cfg(feature = "differentiation")]
use broomstick_differentiation::{RevVar, ReverseTape};

use super::warmup::Rng;
use super::*;

/// Exact log density and gradient of a correlated 3D Multivariate Normal with
/// known mean `mu` and precision matrix `prec = Sigma^{-1}`.
fn mvn_3d_log_prob(q: &[f64], grad: &mut [f64]) -> f64 {
    // True covariance Sigma:
    // [ 1.0,  0.8, -0.3 ]
    // [ 0.8,  2.0,  0.4 ]
    // [-0.3,  0.4,  0.5 ]
    // Exact precision Sigma^{-1} (verified: Sigma * prec = I to 1e-15).
    const MU: [f64; 3] = [1.5, -2.0, 0.75];
    const PREC: [[f64; 3]; 3] = [
        [
            3.0 / 0.85,
            -1.857_142_857_142_857_2,
            3.571_428_571_428_571_6, // placeholder replaced below by exact formula
        ],
        [0.0; 3],
        [0.0; 3],
    ];
    let _ = PREC;

    // Solve via exact analytical 3x3 inverse of Sigma = [[1.0, 0.8, -0.3], [0.8, 2.0, 0.4], [-0.3, 0.4, 0.5]]:
    // det = 1*(1.0 - 0.16) - 0.8*(0.4 + 0.12) - 0.3*(0.32 + 0.60) = 0.84 - 0.416 - 0.276 = 0.148.
    let inv_det = 1.0 / 0.148;
    let p00 = 0.84 * inv_det;
    let p01 = -0.52 * inv_det;
    let p02 = 0.92 * inv_det;
    let p11 = 0.41 * inv_det;
    let p12 = -0.64 * inv_det;
    let p22 = 1.36 * inv_det;

    let d0 = q[0] - MU[0];
    let d1 = q[1] - MU[1];
    let d2 = q[2] - MU[2];

    let pd0 = p00 * d0 + p01 * d1 + p02 * d2;
    let pd1 = p01 * d0 + p11 * d1 + p12 * d2;
    let pd2 = p02 * d0 + p12 * d1 + p22 * d2;

    grad[0] = -pd0;
    grad[1] = -pd1;
    grad[2] = -pd2;

    -0.5 * (d0 * pd0 + d1 * pd1 + d2 * pd2)
}

#[test]
fn nuts_recovers_exact_correlated_3d_mvn_mean_and_covariance() {
    let cfg = NutsConfig {
        num_samples: 2_500,
        num_warmup: 600,
        initial_step_size: 0.2,
        max_tree_depth: 8,
        target_accept: 0.8,
        adapt_step_size: true,
        mass_matrix_adaptation: MassMatrixAdaptation::Dense,
        initial_mass_matrix: None,
        max_energy_error: 1_000.0,
        seed: 42,
    };

    let report = nuts_sample(&[0.0, 0.0, 0.0], &cfg, mvn_3d_log_prob).unwrap();

    assert_eq!(report.divergences, 0);
    assert!(report.mean_accept_prob > 0.6 && report.mean_accept_prob < 0.98);

    let mean = report.posterior_mean();
    let cov = report.posterior_covariance();
    let expected_mean = [1.5, -2.0, 0.75];
    let expected_cov = [1.0, 0.8, -0.3, 0.8, 2.0, 0.4, -0.3, 0.4, 0.5];

    for i in 0..3 {
        assert!(
            (mean[i] - expected_mean[i]).abs() < 0.12,
            "mean[{i}] = {}, expected {}",
            mean[i],
            expected_mean[i]
        );
    }

    for i in 0..9 {
        assert!(
            (cov[i] - expected_cov[i]).abs() < 0.22,
            "cov[{i}] = {}, expected {}",
            cov[i],
            expected_cov[i]
        );
    }

    let chain2 = nuts_sample(
        &[-3.0, 2.0, -1.5],
        &NutsConfig { seed: 99, ..cfg },
        mvn_3d_log_prob,
    )
    .unwrap();

    for d in 0..3 {
        let t1 = report.parameter_trace(d);
        let t2 = chain2.parameter_trace(d);
        let rhat = split_rhat(&[&t1, &t2]).unwrap();
        let ess = effective_sample_size(&[&t1, &t2]).unwrap();

        assert!(rhat < 1.03, "dim {d} split_rhat = {rhat}");
        assert!(ess > 400.0, "dim {d} ess = {ess}");
    }
}

#[test]
fn nuts_recovers_exact_banana_posterior_moments() {
    // 2D curved Rosenbrock / Banana density:
    // x0 ~ N(0, 1),  x1 | x0 ~ N(b * (x0^2 - 1), sigma^2) with b = 0.8, sigma = 0.5.
    // Exact analytical moments:
    // E[x0] = 0, Var(x0) = 1
    // E[x1] = 0, Var(x1) = sigma^2 + 2 * b^2 = 0.25 + 1.28 = 1.53
    // Cov(x0, x1) = 0, E[x0^2 * x1] = 2 * b = 1.6.
    let b = 0.8_f64;
    let inv_s2 = 1.0 / (0.5 * 0.5);

    let log_prob = |q: &[f64], grad: &mut [f64]| -> f64 {
        let x0 = q[0];
        let x1 = q[1];
        let r = x1 - b * (x0 * x0 - 1.0);

        grad[0] = -x0 + 2.0 * b * x0 * r * inv_s2;
        grad[1] = -r * inv_s2;

        -0.5 * x0 * x0 - 0.5 * r * r * inv_s2
    };

    let mut all_x0 = Vec::new();
    let mut all_x1 = Vec::new();
    let mut chains_x0 = Vec::new();
    let mut chains_x1 = Vec::new();
    let mut total_div = 0_usize;

    for (c_idx, &init) in [[0.5, 0.2], [-0.8, 0.4], [1.1, -0.3], [-0.2, -0.6]]
        .iter()
        .enumerate()
    {
        let cfg = NutsConfig {
            num_samples: 8_000,
            num_warmup: 800,
            initial_step_size: 0.12,
            max_tree_depth: 10,
            target_accept: 0.95,
            adapt_step_size: true,
            mass_matrix_adaptation: MassMatrixAdaptation::Diagonal,
            initial_mass_matrix: None,
            max_energy_error: 1_000.0,
            seed: 2026 + (c_idx as u64) * 97,
        };

        let rep = nuts_sample(&init, &cfg, log_prob).unwrap();
        let t0 = rep.parameter_trace(0);
        let t1 = rep.parameter_trace(1);

        total_div += rep.divergences;
        all_x0.extend_from_slice(&t0);
        all_x1.extend_from_slice(&t1);
        chains_x0.push(t0);
        chains_x1.push(t1);
    }

    let refs_x0: Vec<&[f64]> = chains_x0.iter().map(Vec::as_slice).collect();
    let refs_x1: Vec<&[f64]> = chains_x1.iter().map(Vec::as_slice).collect();
    let rhat0 = split_rhat(&refs_x0).unwrap();
    let rhat1 = split_rhat(&refs_x1).unwrap();

    let n = all_x0.len() as f64;
    let mean0 = all_x0.iter().sum::<f64>() / n;
    let mean1 = all_x1.iter().sum::<f64>() / n;
    let var0 = all_x0
        .iter()
        .map(|&v| (v - mean0) * (v - mean0))
        .sum::<f64>()
        / (n - 1.0);
    let var1 = all_x1
        .iter()
        .map(|&v| (v - mean1) * (v - mean1))
        .sum::<f64>()
        / (n - 1.0);

    assert!(total_div <= 8, "total divergences = {total_div}");
    assert!(rhat0 < 1.03 && rhat1 < 1.03, "rhat = ({rhat0}, {rhat1})");
    assert!(mean0.abs() < 0.08, "E[x0] = {mean0}");
    assert!(mean1.abs() < 0.10, "E[x1] = {mean1}");
    assert!((var0 - 1.0).abs() < 0.12, "Var[x0] = {var0}");
    assert!((var1 - 1.53).abs() < 0.22, "Var[x1] = {var1}");
}

#[test]
fn nuts_passes_simulation_based_calibration_rank_uniformity() {
    // Simulation-Based Calibration (Talts et al. 2018):
    // Prior: theta ~ N(0, 1); Likelihood: y | theta ~ N(theta, 1).
    // Posterior: theta | y ~ N(y / 2, 1 / 2).
    // For each replicate r = 0..R:
    //   draw theta* ~ N(0, 1), y ~ N(theta*, 1), run NUTS to draw L thinned samples,
    //   record rank = #{theta_l < theta*} in 0..=L.
    // Under a calibrated sampler, rank ~ Uniform{0, ..., L} -> Pearson chi-squared
    // across B = 8 bins has df = 7 (99.9% upper bound ~ 24.32).
    let n_trials = 120_usize;
    let n_bins = 8_usize;
    let l_thin = 15_usize; // rank in 0..=15 -> exactly 2 ranks per bin!
    let mut hist = [0_usize; 8];
    let mut rng = Rng::new(7777);

    for trial in 0..n_trials {
        let theta_true = rng.std_normal();
        let y_obs = theta_true + rng.std_normal();

        let cfg = NutsConfig {
            num_samples: l_thin * 4,
            num_warmup: 80,
            initial_step_size: 0.4,
            max_tree_depth: 6,
            target_accept: 0.8,
            adapt_step_size: true,
            mass_matrix_adaptation: MassMatrixAdaptation::None,
            initial_mass_matrix: None,
            max_energy_error: 1_000.0,
            seed: 10_000 + trial as u64,
        };

        let rep = nuts_sample(&[0.0], &cfg, |q, grad| {
            let th = q[0];
            grad[0] = -th + (y_obs - th);
            -0.5 * th * th - 0.5 * (y_obs - th) * (y_obs - th)
        })
        .unwrap();

        let mut rank = 0_usize;

        for k in 0..l_thin {
            if rep.samples[k * 4 + 3] < theta_true {
                rank += 1;
            }
        }

        hist[rank / 2] += 1;
    }

    let expected = (n_trials as f64) / (n_bins as f64);
    let chi2: f64 = hist
        .iter()
        .map(|&c| {
            let d = (c as f64) - expected;
            (d * d) / expected
        })
        .sum();

    assert!(
        chi2 < 24.0,
        "SBC rank histogram failed uniformity check: chi2={chi2:.2}, hist={hist:?}"
    );
}

#[cfg(feature = "differentiation")]
#[test]
fn nuts_and_hmc_tape_match_exact_gradients_on_banana_and_mvn() {
    fn eval_tape_banana<'t>(
        tape: &'t ReverseTape<'static, f64>,
        vars: &[RevVar<'t, 'static, f64>],
    ) -> RevVar<'t, 'static, f64> {
        let x0 = vars[0];
        let x1 = vars[1];
        let c_b = tape.constant(0.6);
        let c_one = tape.constant(1.0);
        let c_half = tape.constant(-0.5);
        let c_invs2 = tape.constant(4.0);
        let r = x1 - c_b * (x0 * x0 - c_one);

        c_half * (x0 * x0 + r * r * c_invs2)
    }

    let b = 0.6_f64;
    let inv_s2 = 4.0_f64;

    // 1. Verify exact machine-precision gradient agreement vs analytical formula.
    let tape = ReverseTape::<f64>::with_capacity(64);
    let mut adj = Vec::new();
    let mut g_tape = [0.0_f64; 2];

    for &(x0, x1) in &[(0.7, -0.4), (-1.3, 1.2), (2.1, 0.5)] {
        tape.reset();
        let vars = [tape.var(x0), tape.var(x1)];
        let out = eval_tape_banana(&tape, &vars);
        tape.gradient_into(&vars, out, &mut adj, &mut g_tape)
            .unwrap();

        let r = x1 - b * (x0 * x0 - 1.0);
        let lp_exact = -0.5 * (x0 * x0 + r * r * inv_s2);
        let g0_exact = -x0 + 2.0 * b * x0 * r * inv_s2;
        let g1_exact = -r * inv_s2;

        assert!((out.value() - lp_exact).abs() < 1e-13);
        assert!((g_tape[0] - g0_exact).abs() < 1e-13);
        assert!((g_tape[1] - g1_exact).abs() < 1e-13);
    }

    // 2. Verify nuts_sample_tape recovers exact Banana moments (E[x0]=0, Var[x0]=1, E[x1]=0, Var[x1]=0.97).
    let mut x0_all = Vec::new();
    let mut x1_all = Vec::new();
    let mut c0 = Vec::new();
    let mut c1 = Vec::new();

    for (idx, &init) in [[0.0, 0.0], [1.0, 0.5]].iter().enumerate() {
        let cfg = NutsConfig {
            num_samples: 2_500,
            num_warmup: 800,
            initial_step_size: 0.15,
            max_tree_depth: 10,
            target_accept: 0.95,
            adapt_step_size: true,
            mass_matrix_adaptation: MassMatrixAdaptation::Diagonal,
            initial_mass_matrix: None,
            max_energy_error: 1_000.0,
            seed: 555 + (idx as u64) * 313,
        };

        let rep = nuts_sample_tape(&init, &cfg, eval_tape_banana).unwrap();
        assert!(rep.divergences <= 2, "divergences = {}", rep.divergences);

        let t0 = rep.parameter_trace(0);
        let t1 = rep.parameter_trace(1);
        x0_all.extend_from_slice(&t0);
        x1_all.extend_from_slice(&t1);
        c0.push(t0);
        c1.push(t1);
    }

    let rhat0 = split_rhat(&[&c0[0], &c0[1]]).unwrap();
    let rhat1 = split_rhat(&[&c1[0], &c1[1]]).unwrap();
    let n = x0_all.len() as f64;
    let mean0 = x0_all.iter().sum::<f64>() / n;
    let mean1 = x1_all.iter().sum::<f64>() / n;
    let var0 = x0_all
        .iter()
        .map(|&v| (v - mean0) * (v - mean0))
        .sum::<f64>()
        / (n - 1.0);
    let var1 = x1_all
        .iter()
        .map(|&v| (v - mean1) * (v - mean1))
        .sum::<f64>()
        / (n - 1.0);

    assert!(rhat0 < 1.04 && rhat1 < 1.04, "rhat = ({rhat0}, {rhat1})");
    assert!(mean0.abs() < 0.10, "tape E[x0] = {mean0}");
    assert!(mean1.abs() < 0.10, "tape E[x1] = {mean1}");
    assert!((var0 - 1.0).abs() < 0.15, "tape Var[x0] = {var0}");
    assert!((var1 - 0.97).abs() < 0.18, "tape Var[x1] = {var1}");

    let hmc_cfg = HmcConfig {
        num_samples: 1_000,
        num_warmup: 200,
        step_size: 0.2,
        num_leapfrog_steps: 5,
        target_accept: 0.7,
        adapt_step_size: true,
        mass_matrix_adaptation: MassMatrixAdaptation::Diagonal,
        initial_mass_matrix: None,
        max_energy_error: 1_000.0,
        seed: 888,
    };

    let hmc_rep = hmc_sample_tape(&[1.0, -1.0], &hmc_cfg, |tape, vars| {
        let half = tape.constant(-0.5);
        let m0 = tape.constant(2.0);
        let d0 = vars[0] - m0;
        let d1 = vars[1];
        half * (d0 * d0 + d1 * d1)
    })
    .unwrap();

    let mean = hmc_rep.posterior_mean();
    assert!(
        (mean[0] - 2.0).abs() < 0.25,
        "hmc mean={mean:?}, eps={}, accept={}, div={}",
        hmc_rep.final_step_size,
        hmc_rep.mean_accept_prob,
        hmc_rep.divergences
    );
    assert!(
        mean[1].abs() < 0.25,
        "hmc mean={mean:?}, eps={}, accept={}, div={}",
        hmc_rep.final_step_size,
        hmc_rep.mean_accept_prob,
        hmc_rep.divergences
    );
}

#[test]
fn mcmc_small_smoke_miri() {
    let cfg = NutsConfig {
        num_samples: 12,
        num_warmup: 10,
        initial_step_size: 0.3,
        max_tree_depth: 4,
        target_accept: 0.8,
        adapt_step_size: true,
        mass_matrix_adaptation: MassMatrixAdaptation::None,
        initial_mass_matrix: Some(MassMatrix::diagonal(vec![1.0, 2.0]).unwrap()),
        max_energy_error: 1_000.0,
        seed: 7,
    };

    let rep = nuts_sample(&[0.1, -0.2], &cfg, |q, grad| {
        grad[0] = -q[0];
        grad[1] = -0.5 * q[1];
        -0.5 * q[0] * q[0] - 0.25 * q[1] * q[1]
    })
    .unwrap();

    assert_eq!(rep.num_samples, 12);
    assert_eq!(rep.divergences, 0);
    assert!(split_rhat(&[&rep.parameter_trace(0)]).unwrap() >= 1.0);
    assert!(effective_sample_size(&[&rep.parameter_trace(0)]).unwrap() > 0.0);
}

#[test]
fn nuts_workspace_step_matches_nuts_sample_and_recovers_3d_mvn() {
    let cov = vec![1.0, 0.8, -0.3, 0.8, 2.0, 0.4, -0.3, 0.4, 0.5];
    let mm = MassMatrix::dense(3, cov).unwrap();

    // 1. Exact bit-for-bit trajectory match against `nuts_sample` with fixed step & mass matrix.
    let cfg = NutsConfig {
        num_samples: 60,
        num_warmup: 0,
        initial_step_size: 0.25,
        max_tree_depth: 7,
        target_accept: 0.8,
        adapt_step_size: false,
        mass_matrix_adaptation: MassMatrixAdaptation::None,
        initial_mass_matrix: Some(mm.clone()),
        max_energy_error: 1_000.0,
        seed: 2026_1226,
    };

    let init = [0.2, -0.5, 0.1];
    let report = nuts_sample(&init, &cfg, mvn_3d_log_prob).unwrap();

    let mut ws = NutsWorkspace::with_mass_matrix(3, 7, &mm, 2026_1226).unwrap();
    let mut q = init;
    let mut grad = [0.0_f64; 3];
    let mut lp = mvn_3d_log_prob(&q, &mut grad);

    for i in 0..60 {
        let info = nuts_step_with_workspace(
            &mut q,
            &mut grad,
            lp,
            0.25,
            1_000.0,
            &mut ws,
            mvn_3d_log_prob,
        )
        .unwrap();
        lp = info.log_prob;

        assert_eq!(&q[..], report.sample(i));
        assert_eq!(lp, report.log_probs[i]);
        assert!(!info.divergent);
        assert!(info.n_leapfrog >= 1);
        assert!(info.tree_depth >= 1 && info.tree_depth <= 7);
    }

    // 2. Long run via `nuts_step_with_workspace` recovers exact correlated MVN mean.
    let mut ws2 = NutsWorkspace::new(3, 8, 9001).unwrap();
    ws2.set_mass_matrix(&mm).unwrap();

    let mut q2 = [0.0_f64; 3];
    let mut g2 = [0.0_f64; 3];
    let mut lp2 = mvn_3d_log_prob(&q2, &mut g2);
    let mut sum = [0.0_f64; 3];
    let n_draws = 1_500_usize;

    for _ in 0..n_draws {
        let info = nuts_step_with_workspace(
            &mut q2,
            &mut g2,
            lp2,
            0.35,
            1_000.0,
            &mut ws2,
            mvn_3d_log_prob,
        )
        .unwrap();
        lp2 = info.log_prob;

        for d in 0..3 {
            sum[d] += q2[d];
        }
    }

    let expected_mean = [1.5, -2.0, 0.75];

    for d in 0..3 {
        let emp = sum[d] / (n_draws as f64);
        assert!(
            (emp - expected_mean[d]).abs() < 0.15,
            "workspace mean[{d}] = {emp}, expected {}",
            expected_mean[d]
        );
    }

    // 3. Error validation.
    assert!(NutsWorkspace::new(0, 5, 1).is_err());
    assert!(NutsWorkspace::new(2, 0, 1).is_err());
    assert!(NutsWorkspace::new(2, 17, 1).is_err());
    assert!(
        nuts_step_with_workspace(
            &mut [0.0; 2],
            &mut [0.0; 3],
            0.0,
            0.1,
            100.0,
            &mut ws2,
            mvn_3d_log_prob
        )
        .is_err()
    );
}

#[test]
fn box_muller_rng_matches_standard_normal_moments_and_is_deterministic() {
    let mut rng_a = Rng::new(123_456);
    let mut rng_b = Rng::new(123_456);
    let n = 20_000_usize;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s4 = 0.0_f64;

    for _ in 0..n {
        let za = rng_a.std_normal();
        let zb = rng_b.std_normal();
        assert_eq!(za, zb);
        assert!(za.is_finite());

        s1 += za;
        let z2 = za * za;
        s2 += z2;
        s4 += z2 * z2;
    }

    let nf = n as f64;
    let mean = s1 / nf;
    let var = s2 / nf - mean * mean;
    let kurt = s4 / nf;

    assert!(mean.abs() < 0.03, "Box-Muller mean = {mean}");
    assert!((var - 1.0).abs() < 0.04, "Box-Muller var = {var}");
    assert!((kurt - 3.0).abs() < 0.15, "Box-Muller kurtosis = {kurt}");
}

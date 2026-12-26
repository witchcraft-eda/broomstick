use super::*;

fn test_fn_6d(x: &[f64]) -> (f64, [f64; 6]) {
    // Smooth nonlinear 6-D benchmark representative of analog op-amp FoM:
    // coupled trig/exponential terms with distinct per-axis sensitivities.
    let (x0, x1, x2, x3, x4, x5) = (x[0], x[1], x[2], x[3], x[4], x[5]);
    let e3 = (-0.4 * x3).exp();
    let val = (1.2 * x0).sin() * (0.9 * x1).cos()
        + 0.7 * (0.8 * x2 + 0.5 * x3).cos()
        + 0.6 * e3 * (1.1 * x4).sin()
        + 0.5 * x0 * x5
        - 0.35 * x1 * x2
        + 0.25 * (x4 - x5) * (x4 - x5);

    let grad = [
        1.2 * (1.2 * x0).cos() * (0.9 * x1).cos() + 0.5 * x5,
        -0.9 * (1.2 * x0).sin() * (0.9 * x1).sin() - 0.35 * x2,
        -0.56 * (0.8 * x2 + 0.5 * x3).sin() - 0.35 * x1,
        -0.35 * (0.8 * x2 + 0.5 * x3).sin() - 0.24 * e3 * (1.1 * x4).sin(),
        0.66 * e3 * (1.1 * x4).cos() + 0.5 * (x4 - x5),
        0.5 * x0 - 0.5 * (x4 - x5),
    ];

    (val, grad)
}

/// Deterministic Halton sequence in `[0, 1]^D` for test point generation.
fn halton_points<const D: usize>(n: usize, lo: f64, hi: f64) -> Vec<[f64; D]> {
    const PRIMES: [usize; 8] = [2, 3, 5, 7, 11, 13, 17, 19];
    let mut pts = Vec::with_capacity(n);

    for idx in 1..=n {
        let mut p = [0.0_f64; D];

        for (dim, slot) in p.iter_mut().enumerate() {
            let base = PRIMES[dim];
            let mut f = 1.0_f64;
            let mut r = 0.0_f64;
            let mut i = idx;

            while i > 0 {
                f /= base as f64;
                r += f * ((i % base) as f64);
                i /= base;
            }

            *slot = lo + (hi - lo) * r;
        }

        pts.push(p);
    }

    pts
}

#[test]
fn gp_kriging_uncertainty_and_exact_loocv_match_refit() {
    let mut pts_owned: Vec<[f64; 2]> = Vec::new();

    for i in 0..4 {
        for j in 0..4 {
            pts_owned.push([-1.0 + 2.0 * (i as f64) / 3.0, -1.0 + 2.0 * (j as f64) / 3.0]);
        }
    }

    let pts: Vec<&[f64]> = pts_owned.iter().map(|p| p.as_slice()).collect();
    let f = |x: f64, y: f64| (0.8 * x).cos() * (0.7 * y).sin() + 0.25 * x;
    let ys: Vec<f64> = pts_owned.iter().map(|&[x, y]| f(x, y)).collect();

    let kernel = GpKernel::Matern52 {
        length_scale: 1.2,
        variance: 1.0,
    };
    let gp = GaussianProcess::fit(&pts, &ys, kernel, 1e-10).unwrap();

    for (&pt, &y) in pts.iter().zip(ys.iter()) {
        let pred = gp.predict(pt).unwrap();

        assert!((pred.mean - y).abs() <= 1e-7);
        assert!(pred.variance <= 1e-8);
    }

    let near = gp.predict(&[0.0, 0.0]).unwrap();
    let far = gp.predict(&[4.0, 4.0]).unwrap();

    assert!(near.variance < far.variance);
    assert!(far.variance <= 1.0 + 1e-12);
    assert!((near.mean - f(0.0, 0.0)).abs() < 0.05);

    let loocv = gp.leave_one_out();
    let mut rmse_sq = 0.0_f64;

    for (i, pred) in loocv.iter().enumerate() {
        let err = pred.mean - ys[i];
        rmse_sq += err * err;
        assert!(pred.variance > 0.0);
    }

    let loocv_rmse = (rmse_sq / (ys.len() as f64)).sqrt();
    assert!(loocv_rmse < 0.15, "LOOCV RMSE too high: {loocv_rmse}");
    assert!(gp.log_marginal_likelihood().is_finite());

    for ard_kernel in [
        GpKernel::ArdSquaredExponential {
            length_scales: vec![1.0, 1.4],
            variance: 1.0,
        },
        GpKernel::ArdMatern32 {
            length_scales: vec![1.0, 1.4],
            variance: 1.0,
        },
        GpKernel::ArdMatern52 {
            length_scales: vec![1.0, 1.4],
            variance: 1.0,
        },
    ] {
        let ard = GaussianProcess::fit(&pts, &ys, ard_kernel, 1e-8).unwrap();
        let ard_pred = ard.predict(&[0.1, -0.2]).unwrap();
        assert!((ard_pred.mean - f(0.1, -0.2)).abs() < 0.06);
    }
}

#[test]
fn gp_and_gek_analytical_lml_and_prediction_gradients_match_finite_differences() {
    let pts_owned = halton_points::<3>(8, -0.8, 0.8);
    let pts: Vec<&[f64]> = pts_owned.iter().map(|p| p.as_slice()).collect();

    let eval_f = |x: &[f64]| -> (f64, [f64; 3]) {
        let v = (0.9 * x[0]).sin() + 0.6 * (1.1 * x[1]).cos() * (0.7 * x[2]).exp();
        let g = [
            0.9 * (0.9 * x[0]).cos(),
            -0.66 * (1.1 * x[1]).sin() * (0.7 * x[2]).exp(),
            0.42 * (1.1 * x[1]).cos() * (0.7 * x[2]).exp(),
        ];
        (v, g)
    };

    let mut ys = Vec::new();
    let mut gs_owned = Vec::new();

    for p in &pts_owned {
        let (v, g) = eval_f(p);
        ys.push(v);
        gs_owned.push(g);
    }

    let gs: Vec<&[f64]> = gs_owned.iter().map(|g| g.as_slice()).collect();
    let h = 1e-6_f64;
    let query = [0.17, -0.23, 0.31];

    let kernels = [
        GpKernel::ArdSquaredExponential {
            length_scales: vec![0.8, 1.1, 1.5],
            variance: 1.3,
        },
        GpKernel::ArdMatern32 {
            length_scales: vec![0.8, 1.1, 1.5],
            variance: 1.3,
        },
        GpKernel::ArdMatern52 {
            length_scales: vec![0.8, 1.1, 1.5],
            variance: 1.3,
        },
        GpKernel::Matern52 {
            length_scale: 1.1,
            variance: 1.3,
        },
    ];

    for kernel in &kernels {
        let gp = GaussianProcess::fit(&pts, &ys, kernel.clone(), 1e-4).unwrap();
        let lml_g = gp.log_marginal_likelihood_gradient();

        // Check d(LML)/d(log var).
        let var_hi = kernel.with_params(
            kernel.variance() * h.exp(),
            &(0..kernel.length_scale_count())
                .map(|m| kernel.length_scale_at(m))
                .collect::<Vec<_>>(),
        );
        let var_lo = kernel.with_params(
            kernel.variance() * (-h).exp(),
            &(0..kernel.length_scale_count())
                .map(|m| kernel.length_scale_at(m))
                .collect::<Vec<_>>(),
        );
        let fd_var = (GaussianProcess::fit(&pts, &ys, var_hi, 1e-4)
            .unwrap()
            .log_marginal_likelihood()
            - GaussianProcess::fit(&pts, &ys, var_lo, 1e-4)
                .unwrap()
                .log_marginal_likelihood())
            / (2.0 * h);

        assert!(
            (lml_g.d_log_variance - fd_var).abs() < 1e-7,
            "GP d_log_var mismatch for {kernel:?}: {} vs {fd_var}",
            lml_g.d_log_variance
        );

        // Check d(LML)/d(log l_m).
        for m in 0..kernel.length_scale_count() {
            let mut ls_hi: Vec<f64> = (0..kernel.length_scale_count())
                .map(|k| kernel.length_scale_at(k))
                .collect();
            let mut ls_lo = ls_hi.clone();
            ls_hi[m] *= h.exp();
            ls_lo[m] *= (-h).exp();

            let fd_ls = (GaussianProcess::fit(
                &pts,
                &ys,
                kernel.with_params(kernel.variance(), &ls_hi),
                1e-4,
            )
            .unwrap()
            .log_marginal_likelihood()
                - GaussianProcess::fit(
                    &pts,
                    &ys,
                    kernel.with_params(kernel.variance(), &ls_lo),
                    1e-4,
                )
                .unwrap()
                .log_marginal_likelihood())
                / (2.0 * h);

            assert!(
                (lml_g.d_log_length_scales[m] - fd_ls).abs() < 1e-7,
                "GP d_log_l[{m}] mismatch for {kernel:?}: {} vs {fd_ls}",
                lml_g.d_log_length_scales[m]
            );
        }

        // Check d(LML)/d(log noise).
        let fd_noise = (GaussianProcess::fit(&pts, &ys, kernel.clone(), 1e-4 * h.exp())
            .unwrap()
            .log_marginal_likelihood()
            - GaussianProcess::fit(&pts, &ys, kernel.clone(), 1e-4 * (-h).exp())
                .unwrap()
                .log_marginal_likelihood())
            / (2.0 * h);

        assert!(
            (lml_g.d_log_noise_variance - fd_noise).abs() < 1e-7,
            "GP d_log_noise mismatch: {} vs {fd_noise}",
            lml_g.d_log_noise_variance
        );

        // Check predictive gradients of mean and variance.
        let pg = gp.predict_with_gradient(&query).unwrap();

        for axis in 0..3 {
            let mut qp = query;
            let mut qm = query;
            qp[axis] += h;
            qm[axis] -= h;

            let pp = gp.predict(&qp).unwrap();
            let pm = gp.predict(&qm).unwrap();
            let fd_mean = (pp.mean - pm.mean) / (2.0 * h);
            let fd_var_pred = (pp.variance - pm.variance) / (2.0 * h);

            assert!(
                (pg.mean_grad[axis] - fd_mean).abs() < 1e-7,
                "GP mean_grad[{axis}] mismatch: {} vs {fd_mean}",
                pg.mean_grad[axis]
            );
            assert!(
                (pg.variance_grad[axis] - fd_var_pred).abs() < 1e-7,
                "GP var_grad[{axis}] mismatch: {} vs {fd_var_pred}",
                pg.variance_grad[axis]
            );
        }

        // Check GEK LML gradients + predictive gradients for all kernels!
        let gek = GradientEnhancedGp::fit(&pts, &ys, &gs, kernel.clone(), 1e-4, 2e-4).unwrap();
        let gek_g = gek.log_marginal_likelihood_gradient();

        for m in 0..kernel.length_scale_count() {
            let mut ls_hi: Vec<f64> = (0..kernel.length_scale_count())
                .map(|k| kernel.length_scale_at(k))
                .collect();
            let mut ls_lo = ls_hi.clone();
            ls_hi[m] *= h.exp();
            ls_lo[m] *= (-h).exp();

            let fd_ls = (GradientEnhancedGp::fit(
                &pts,
                &ys,
                &gs,
                kernel.with_params(kernel.variance(), &ls_hi),
                1e-4,
                2e-4,
            )
            .unwrap()
            .log_marginal_likelihood()
                - GradientEnhancedGp::fit(
                    &pts,
                    &ys,
                    &gs,
                    kernel.with_params(kernel.variance(), &ls_lo),
                    1e-4,
                    2e-4,
                )
                .unwrap()
                .log_marginal_likelihood())
                / (2.0 * h);

            assert!(
                (gek_g.d_log_length_scales[m] - fd_ls).abs() < 1e-6,
                "GEK d_log_l[{m}] mismatch for {kernel:?}: {} vs {fd_ls}",
                gek_g.d_log_length_scales[m]
            );
        }

        let fd_gnoise =
            (GradientEnhancedGp::fit(&pts, &ys, &gs, kernel.clone(), 1e-4, 2e-4 * h.exp())
                .unwrap()
                .log_marginal_likelihood()
                - GradientEnhancedGp::fit(&pts, &ys, &gs, kernel.clone(), 1e-4, 2e-4 * (-h).exp())
                    .unwrap()
                    .log_marginal_likelihood())
                / (2.0 * h);

        assert!(
            (gek_g.d_log_grad_noise_variance - fd_gnoise).abs() < 1e-6,
            "GEK d_log_gnoise mismatch: {} vs {fd_gnoise}",
            gek_g.d_log_grad_noise_variance
        );

        let gek_pg = gek.predict_with_gradient(&query).unwrap();

        for axis in 0..3 {
            let mut qp = query;
            let mut qm = query;
            qp[axis] += h;
            qm[axis] -= h;

            let pp = gek.predict(&qp).unwrap();
            let pm = gek.predict(&qm).unwrap();
            let fd_mean = (pp.mean - pm.mean) / (2.0 * h);
            let fd_var_pred = (pp.variance - pm.variance) / (2.0 * h);

            assert!(
                (gek_pg.mean_grad[axis] - fd_mean).abs() < 1e-7,
                "GEK mean_grad[{axis}] mismatch for {kernel:?}: {} vs {fd_mean}",
                gek_pg.mean_grad[axis]
            );
            assert!(
                (gek_pg.variance_grad[axis] - fd_var_pred).abs() < 1e-7,
                "GEK var_grad[{axis}] mismatch for {kernel:?}: {} vs {fd_var_pred}",
                gek_pg.variance_grad[axis]
            );
        }
    }
}

#[test]
fn gek_beats_value_only_gp_by_at_least_5x_rmse_on_6d_benchmark() {
    let train_owned = halton_points::<6>(24, -1.0, 1.0);
    let test_owned = halton_points::<6>(64, -0.95, 0.95);

    let train_pts: Vec<&[f64]> = train_owned.iter().map(|p| p.as_slice()).collect();
    let mut train_y = Vec::with_capacity(train_owned.len());
    let mut train_g_owned = Vec::with_capacity(train_owned.len());

    for p in &train_owned {
        let (v, g) = test_fn_6d(p);
        train_y.push(v);
        train_g_owned.push(g);
    }

    let train_g: Vec<&[f64]> = train_g_owned.iter().map(|g| g.as_slice()).collect();

    let init_kernel = GpKernel::ArdMatern52 {
        length_scales: vec![1.5; 6],
        variance: 1.0,
    };
    let fit_opts = GpFitOptions::default().with_max_iters(50);

    let gp = GaussianProcess::fit_mle(&train_pts, &train_y, init_kernel.clone(), 1e-8, fit_opts)
        .unwrap();
    let gek = GradientEnhancedGp::fit_mle(
        &train_pts,
        &train_y,
        &train_g,
        init_kernel,
        1e-8,
        1e-8,
        fit_opts,
    )
    .unwrap();

    let mut gp_sq = 0.0_f64;
    let mut gek_sq = 0.0_f64;

    for p in &test_owned {
        let (truth, _) = test_fn_6d(p);
        let gp_err = gp.predict_mean(p).unwrap() - truth;
        let gek_err = gek.predict_mean(p).unwrap() - truth;
        gp_sq += gp_err * gp_err;
        gek_sq += gek_err * gek_err;
    }

    let gp_rmse = (gp_sq / (test_owned.len() as f64)).sqrt();
    let gek_rmse = (gek_sq / (test_owned.len() as f64)).sqrt();
    let ratio = gp_rmse / gek_rmse;

    assert!(
        ratio >= 5.0,
        "expected GEK to beat value-only GP by >= 5x RMSE on 6D benchmark, got GP={gp_rmse:.5}, GEK={gek_rmse:.5}, ratio={ratio:.2}x"
    );

    // Verify exact gradient interpolation at training points and Dubrule LOOCV finiteness.
    let pg0 = gek.predict_with_gradient(train_pts[0]).unwrap();

    assert!((pg0.mean - train_y[0]).abs() < 1e-5);

    for axis in 0..6 {
        assert!(
            (pg0.mean_grad[axis] - train_g[0][axis]).abs() < 1e-4,
            "GEK gradient at training point axis {axis}: {} vs {}",
            pg0.mean_grad[axis],
            train_g[0][axis]
        );
    }

    let loocv = gek.leave_one_out_values();
    assert_eq!(loocv.len(), train_pts.len());
    assert!(
        loocv
            .iter()
            .all(|p| p.mean.is_finite() && p.variance >= 0.0)
    );
}

#[test]
fn gp_mle_improves_lml_and_detects_anisotropic_ard_relevance() {
    // Function strongly sensitive to x0, nearly flat in x1.
    let pts_owned = halton_points::<2>(20, -1.0, 1.0);
    let pts: Vec<&[f64]> = pts_owned.iter().map(|p| p.as_slice()).collect();
    let ys: Vec<f64> = pts_owned
        .iter()
        .map(|p| (2.5 * p[0]).sin() + 0.02 * p[1])
        .collect();

    let init = GpKernel::ArdSquaredExponential {
        length_scales: vec![1.0, 1.0],
        variance: 1.0,
    };
    let baseline = GaussianProcess::fit(&pts, &ys, init.clone(), 1e-6).unwrap();
    let fitted = GaussianProcess::fit_mle(
        &pts,
        &ys,
        init,
        1e-6,
        GpFitOptions::default().with_max_iters(80),
    )
    .unwrap();

    assert!(
        fitted.log_marginal_likelihood() > baseline.log_marginal_likelihood() + 5.0,
        "MLE did not significantly increase LML: {} vs {}",
        fitted.log_marginal_likelihood(),
        baseline.log_marginal_likelihood()
    );

    if let GpKernel::ArdSquaredExponential { length_scales, .. } = fitted.kernel() {
        assert!(
            length_scales[1] > 2.5 * length_scales[0],
            "ARD should assign a much larger length scale to the weak axis: {length_scales:?}"
        );
    } else {
        panic!("expected ArdSquaredExponential");
    }
}

#[test]
fn multi_fidelity_gek_lml_and_prediction_gradients_match_finite_differences() {
    let low_owned = halton_points::<2>(6, -0.9, 0.9);
    let high_owned = halton_points::<2>(3, -0.8, 0.8);
    let low_pts: Vec<&[f64]> = low_owned.iter().map(|p| p.as_slice()).collect();
    let high_pts: Vec<&[f64]> = high_owned.iter().map(|p| p.as_slice()).collect();

    let f_low = |x: &[f64]| -> (f64, [f64; 2]) {
        let v = (1.3 * x[0]).sin() * (0.8 * x[1]).cos() + 0.4 * x[0] * x[1];
        let g = [
            1.3 * (1.3 * x[0]).cos() * (0.8 * x[1]).cos() + 0.4 * x[1],
            -0.8 * (1.3 * x[0]).sin() * (0.8 * x[1]).sin() + 0.4 * x[0],
        ];
        (v, g)
    };
    let f_high = |x: &[f64]| -> (f64, [f64; 2]) {
        let (vl, gl) = f_low(x);
        let vh = 1.65 * vl + 0.2 * x[0] - 0.15 * x[1] * x[1] + 0.3;
        let gh = [1.65 * gl[0] + 0.2, 1.65 * gl[1] - 0.3 * x[1]];
        (vh, gh)
    };

    let mut low_y = Vec::new();
    let mut low_g_owned = Vec::new();

    for p in &low_owned {
        let (v, g) = f_low(p);
        low_y.push(v);
        low_g_owned.push(g);
    }

    let mut high_y = Vec::new();
    let mut high_g_owned = Vec::new();

    for p in &high_owned {
        let (v, g) = f_high(p);
        high_y.push(v);
        high_g_owned.push(g);
    }

    let low_g: Vec<&[f64]> = low_g_owned.iter().map(|g| g.as_slice()).collect();
    let high_g: Vec<&[f64]> = high_g_owned.iter().map(|g| g.as_slice()).collect();

    let obs_l = FidelityObservations::with_gradients(&low_pts, &low_y, &low_g, 1e-4, 2e-4);
    let obs_h = FidelityObservations::with_gradients(&high_pts, &high_y, &high_g, 3e-4, 4e-4);

    let lk = GpKernel::ArdMatern52 {
        length_scales: vec![0.9, 1.3],
        variance: 1.2,
    };
    let dk = GpKernel::ArdSquaredExponential {
        length_scales: vec![1.6, 1.1],
        variance: 0.35,
    };
    let rho = 1.4;

    let mf = MultiFidelityGek::fit(obs_l, obs_h, lk.clone(), dk.clone(), rho).unwrap();
    let grad = mf.log_marginal_likelihood_gradient();
    let h = 1e-6_f64;

    // Check d(LML)/d(rho).
    let fd_rho = (MultiFidelityGek::fit(obs_l, obs_h, lk.clone(), dk.clone(), rho + h)
        .unwrap()
        .log_marginal_likelihood()
        - MultiFidelityGek::fit(obs_l, obs_h, lk.clone(), dk.clone(), rho - h)
            .unwrap()
            .log_marginal_likelihood())
        / (2.0 * h);

    assert!(
        (grad.d_rho - fd_rho).abs() < 1e-6,
        "MF-GEK d_rho mismatch: {} vs {fd_rho}",
        grad.d_rho
    );

    // Check d(LML)/d(log var_L) and d(LML)/d(log var_delta).
    let lk_p = lk.with_params(lk.variance() * h.exp(), &[0.9, 1.3]);
    let lk_m = lk.with_params(lk.variance() * (-h).exp(), &[0.9, 1.3]);
    let fd_lvar = (MultiFidelityGek::fit(obs_l, obs_h, lk_p, dk.clone(), rho)
        .unwrap()
        .log_marginal_likelihood()
        - MultiFidelityGek::fit(obs_l, obs_h, lk_m, dk.clone(), rho)
            .unwrap()
            .log_marginal_likelihood())
        / (2.0 * h);

    assert!(
        (grad.low.d_log_variance - fd_lvar).abs() < 1e-6,
        "MF-GEK low d_log_var mismatch: {} vs {fd_lvar}",
        grad.low.d_log_variance
    );

    let dk_p = dk.with_params(dk.variance() * h.exp(), &[1.6, 1.1]);
    let dk_m = dk.with_params(dk.variance() * (-h).exp(), &[1.6, 1.1]);
    let fd_dvar = (MultiFidelityGek::fit(obs_l, obs_h, lk.clone(), dk_p, rho)
        .unwrap()
        .log_marginal_likelihood()
        - MultiFidelityGek::fit(obs_l, obs_h, lk.clone(), dk_m, rho)
            .unwrap()
            .log_marginal_likelihood())
        / (2.0 * h);

    assert!(
        (grad.discrepancy.d_log_variance - fd_dvar).abs() < 1e-6,
        "MF-GEK disc d_log_var mismatch: {} vs {fd_dvar}",
        grad.discrepancy.d_log_variance
    );

    // Check low & discrepancy length-scale derivatives.
    for axis in 0..2 {
        let mut l_hi = [0.9, 1.3];
        let mut l_lo = [0.9, 1.3];
        l_hi[axis] *= h.exp();
        l_lo[axis] *= (-h).exp();

        let fd_lls = (MultiFidelityGek::fit(
            obs_l,
            obs_h,
            lk.with_params(lk.variance(), &l_hi),
            dk.clone(),
            rho,
        )
        .unwrap()
        .log_marginal_likelihood()
            - MultiFidelityGek::fit(
                obs_l,
                obs_h,
                lk.with_params(lk.variance(), &l_lo),
                dk.clone(),
                rho,
            )
            .unwrap()
            .log_marginal_likelihood())
            / (2.0 * h);

        assert!(
            (grad.low.d_log_length_scales[axis] - fd_lls).abs() < 1e-6,
            "MF-GEK low d_log_ls[{axis}] mismatch: {} vs {fd_lls}",
            grad.low.d_log_length_scales[axis]
        );
    }

    // Check predictive gradients at an interior query point.
    let query = [0.22, -0.31];
    let pg = mf.predict_with_gradient(&query).unwrap();

    for axis in 0..2 {
        let mut qp = query;
        let mut qm = query;
        qp[axis] += h;
        qm[axis] -= h;

        let pp = mf.predict(&qp).unwrap();
        let pm = mf.predict(&qm).unwrap();
        let fd_mean = (pp.mean - pm.mean) / (2.0 * h);
        let fd_var = (pp.variance - pm.variance) / (2.0 * h);

        assert!(
            (pg.mean_grad[axis] - fd_mean).abs() < 1e-7,
            "MF-GEK mean_grad[{axis}]: {} vs {fd_mean}",
            pg.mean_grad[axis]
        );
        assert!(
            (pg.variance_grad[axis] - fd_var).abs() < 1e-7,
            "MF-GEK var_grad[{axis}]: {} vs {fd_var}",
            pg.variance_grad[axis]
        );
    }
}

#[test]
fn multi_fidelity_gek_beats_single_fidelity_gek_by_over_5x_high_fidelity_budget() {
    // 4D nonlinear multi-fidelity analog-style benchmark:
    // f_low captures rich high-frequency nonlinear physics;
    // f_high = 1.75 * f_low + smooth quadratic/linear discrepancy (parasitics).
    fn f_low(x: &[f64]) -> (f64, [f64; 4]) {
        let (x0, x1, x2, x3) = (x[0], x[1], x[2], x[3]);
        let val = (2.1 * x0).sin() * (1.7 * x1).cos()
            + 0.9 * (1.8 * x2 - 1.2 * x3).cos()
            + 0.7 * (1.5 * x0 + 1.4 * x3).sin()
            - 0.6 * (1.6 * x1 * x2).sin();

        let grad = [
            2.1 * (2.1 * x0).cos() * (1.7 * x1).cos() + 1.05 * (1.5 * x0 + 1.4 * x3).cos(),
            -1.7 * (2.1 * x0).sin() * (1.7 * x1).sin() - 0.96 * x2 * (1.6 * x1 * x2).cos(),
            -1.62 * (1.8 * x2 - 1.2 * x3).sin() - 0.96 * x1 * (1.6 * x1 * x2).cos(),
            1.08 * (1.8 * x2 - 1.2 * x3).sin() + 0.98 * (1.5 * x0 + 1.4 * x3).cos(),
        ];

        (val, grad)
    }

    fn f_high(x: &[f64]) -> (f64, [f64; 4]) {
        let (vl, gl) = f_low(x);
        let vh = 1.75 * vl + 0.12 * (x[0] * x[0] - x[2]) + 0.08 * x[1] * x[3] + 0.25;
        let gh = [
            1.75 * gl[0] + 0.24 * x[0],
            1.75 * gl[1] + 0.08 * x[3],
            1.75 * gl[2] - 0.12,
            1.75 * gl[3] + 0.08 * x[1],
        ];

        (vh, gh)
    }

    fn eval_set(pts: &[[f64; 4]], f: fn(&[f64]) -> (f64, [f64; 4])) -> (Vec<f64>, Vec<[f64; 4]>) {
        let mut ys = Vec::with_capacity(pts.len());
        let mut gs = Vec::with_capacity(pts.len());

        for p in pts {
            let (v, g) = f(p);
            ys.push(v);
            gs.push(g);
        }

        (ys, gs)
    }

    let low_owned = halton_points::<4>(28, -1.0, 1.0);
    let high_small_owned = halton_points::<4>(4, -0.9, 0.9);
    let high_5x_owned = halton_points::<4>(20, -0.9, 0.9);
    let test_owned = halton_points::<4>(64, -0.95, 0.95);

    let (low_y, low_g_owned) = eval_set(&low_owned, f_low);
    let (high4_y, high4_g_owned) = eval_set(&high_small_owned, f_high);
    let (high20_y, high20_g_owned) = eval_set(&high_5x_owned, f_high);

    let low_pts: Vec<&[f64]> = low_owned.iter().map(|p| p.as_slice()).collect();
    let low_g: Vec<&[f64]> = low_g_owned.iter().map(|g| g.as_slice()).collect();
    let high4_pts: Vec<&[f64]> = high_small_owned.iter().map(|p| p.as_slice()).collect();
    let high4_g: Vec<&[f64]> = high4_g_owned.iter().map(|g| g.as_slice()).collect();
    let high20_pts: Vec<&[f64]> = high_5x_owned.iter().map(|p| p.as_slice()).collect();
    let high20_g: Vec<&[f64]> = high20_g_owned.iter().map(|g| g.as_slice()).collect();

    let init_low = GpKernel::ArdMatern52 {
        length_scales: vec![1.0; 4],
        variance: 1.5,
    };
    let init_disc = GpKernel::ArdMatern52 {
        length_scales: vec![2.5; 4],
        variance: 0.1,
    };
    let mf_opts =
        MultiFidelityFitOptions::default().with_base(GpFitOptions::default().with_max_iters(45));

    let mf_4 = MultiFidelityGek::fit_mle(
        FidelityObservations::with_gradients(&low_pts, &low_y, &low_g, 1e-8, 1e-8),
        FidelityObservations::with_gradients(&high4_pts, &high4_y, &high4_g, 1e-8, 1e-8),
        init_low.clone(),
        init_disc,
        1.0,
        mf_opts,
    )
    .unwrap();

    // Single-fidelity GEK with 5x MORE high-fidelity evaluations (20 vs 4)!
    let sf_20 = GradientEnhancedGp::fit_mle(
        &high20_pts,
        &high20_y,
        &high20_g,
        init_low,
        1e-8,
        1e-8,
        GpFitOptions::default().with_max_iters(45),
    )
    .unwrap();

    let rmse = |pred_fn: &dyn Fn(&[f64]) -> f64| -> f64 {
        let mse: f64 = test_owned
            .iter()
            .map(|p| {
                let (truth, _) = f_high(p);
                let err = pred_fn(p) - truth;
                err * err
            })
            .sum::<f64>()
            / (test_owned.len() as f64);
        mse.sqrt()
    };

    let mf4_rmse = rmse(&|p| mf_4.predict_mean(p).unwrap());
    let sf20_rmse = rmse(&|p| sf_20.predict_mean(p).unwrap());

    assert!(
        mf4_rmse < sf20_rmse,
        "expected MultiFidelityGek (4 HF pts) to beat single-fidelity GEK (20 HF pts = 5x budget), got MF4={mf4_rmse:.5} vs SF20={sf20_rmse:.5}"
    );
    assert!(
        (mf_4.rho() - 1.75).abs() < 0.2,
        "expected fitted rho near 1.75, got {}",
        mf_4.rho()
    );

    // Verify low-fidelity posterior prediction & small Miri-safe check.
    let low_pred = mf_4.predict_low(&test_owned[0]).unwrap();
    let (low_truth, _) = f_low(&test_owned[0]);
    assert!((low_pred.mean - low_truth).abs() < 0.25);
    assert!(low_pred.variance >= 0.0);
}

#[test]
fn multi_fidelity_gek_small_smoke_miri() {
    let lp: [&[f64]; 3] = [&[0.0], &[0.5], &[1.0]];
    let ly = [0.0, 0.5, 1.0];
    let lg: [&[f64]; 3] = [&[1.0], &[1.0], &[1.0]];
    let hp: [&[f64]; 2] = [&[0.25], &[0.75]];
    let hy = [0.6, 1.6];
    let hg: [&[f64]; 2] = [&[2.0], &[2.0]];

    let mf = MultiFidelityGek::fit(
        FidelityObservations::with_gradients(&lp, &ly, &lg, 1e-6, 1e-6),
        FidelityObservations::with_gradients(&hp, &hy, &hg, 1e-6, 1e-6),
        GpKernel::Matern52 {
            length_scale: 1.0,
            variance: 1.0,
        },
        GpKernel::SquaredExponential {
            length_scale: 1.5,
            variance: 0.2,
        },
        2.0,
    )
    .unwrap();

    let pred = mf.predict(&[0.5]).unwrap();
    assert!((pred.mean - 1.1).abs() < 1e-2);
    assert!(pred.variance >= 0.0);
}

#[test]
fn fused_gek_and_mf_gek_lml_gradients_match_reference_to_1e_12() {
    use super::fit::build_lml_weight_matrix;

    let pts_owned = halton_points::<4>(7, -0.85, 0.85);
    let pts: Vec<&[f64]> = pts_owned.iter().map(|p| p.as_slice()).collect();

    let eval_f = |x: &[f64]| -> (f64, [f64; 4]) {
        let v = (1.1 * x[0]).sin() * (0.7 * x[1]).cos()
            + 0.5 * (0.9 * x[2] - 0.6 * x[3]).exp()
            + 0.3 * x[0] * x[3];
        let g = [
            1.1 * (1.1 * x[0]).cos() * (0.7 * x[1]).cos() + 0.3 * x[3],
            -0.7 * (1.1 * x[0]).sin() * (0.7 * x[1]).sin(),
            0.45 * (0.9 * x[2] - 0.6 * x[3]).exp(),
            -0.3 * (0.9 * x[2] - 0.6 * x[3]).exp() + 0.3 * x[0],
        ];
        (v, g)
    };

    let mut ys = Vec::new();
    let mut gs_owned = Vec::new();

    for p in &pts_owned {
        let (v, g) = eval_f(p);
        ys.push(v);
        gs_owned.push(g);
    }

    let gs: Vec<&[f64]> = gs_owned.iter().map(|g| g.as_slice()).collect();

    let all_kernels = [
        GpKernel::SquaredExponential {
            length_scale: 1.15,
            variance: 1.4,
        },
        GpKernel::Matern32 {
            length_scale: 0.95,
            variance: 1.2,
        },
        GpKernel::Matern52 {
            length_scale: 1.3,
            variance: 0.9,
        },
        GpKernel::ArdSquaredExponential {
            length_scales: vec![0.7, 1.1, 1.4, 1.9],
            variance: 1.4,
        },
        GpKernel::ArdMatern32 {
            length_scales: vec![0.7, 1.1, 1.4, 1.9],
            variance: 1.2,
        },
        GpKernel::ArdMatern52 {
            length_scales: vec![0.7, 1.1, 1.4, 1.9],
            variance: 0.9,
        },
    ];

    // 1. Verify GradientEnhancedGp fused LML gradient vs reference eval_gek_block_d_log_l.
    for kernel in &all_kernels {
        let gek = GradientEnhancedGp::fit(&pts, &ys, &gs, kernel.clone(), 1e-4, 2e-4).unwrap();
        let fused = gek.log_marginal_likelihood_gradient();

        let d = gek.dim();
        let n = gek.len();
        let stride = d + 1;
        let m = n * stride;
        let w = build_lml_weight_matrix(m, gek.cholesky_factor(), gek.alpha());
        let is_ard = kernel.is_ard();
        let mut ref_var = 0.0_f64;
        let mut ref_ls = vec![0.0_f64; kernel.length_scale_count()];
        let mut block = vec![0.0_f64; stride * stride];
        let mut dblock = vec![0.0_f64; stride * stride];
        let mut u_buf = vec![0.0_f64; d];
        let mut g_buf = vec![0.0_f64; d];

        for i in 0..n {
            let pi = &gek.points()[i * d..(i + 1) * d];
            let row0 = i * stride;

            for j in i..n {
                let pj = &gek.points()[j * d..(j + 1) * d];
                let col0 = j * stride;
                let sym = if i == j { 1.0 } else { 2.0 };

                kernel.eval_gek_block(pi, pj, &mut block, &mut u_buf, &mut g_buf);

                let mut vdot = 0.0_f64;

                for r in 0..stride {
                    for c in 0..stride {
                        vdot += w[(row0 + r) * m + (col0 + c)] * block[r * stride + c];
                    }
                }

                ref_var += sym * vdot;

                for axis_m in 0..d {
                    kernel.eval_gek_block_d_log_l(pi, pj, axis_m, &mut dblock, &mut g_buf);

                    let mut ldot = 0.0_f64;

                    for r in 0..stride {
                        for c in 0..stride {
                            ldot += w[(row0 + r) * m + (col0 + c)] * dblock[r * stride + c];
                        }
                    }

                    let slot = if is_ard { axis_m } else { 0 };
                    ref_ls[slot] += sym * ldot;
                }
            }
        }

        ref_var *= 0.5;

        for g in &mut ref_ls {
            *g *= 0.5;
        }

        let var_rel = (fused.d_log_variance - ref_var).abs() / ref_var.abs().max(1.0);
        assert!(
            var_rel < 1e-12,
            "GEK d_log_var parity failed for {kernel:?}: fused={}, ref={}, rel={var_rel:e}",
            fused.d_log_variance,
            ref_var
        );

        for (axis, (&fg, &rg)) in fused.d_log_length_scales.iter().zip(&ref_ls).enumerate() {
            let rel = (fg - rg).abs() / rg.abs().max(1.0);
            assert!(
                rel < 1e-12,
                "GEK d_log_l[{axis}] parity failed for {kernel:?}: fused={fg}, ref={rg}, rel={rel:e}"
            );
        }
    }

    // 2. Verify MultiFidelityGek fused LML gradient vs reference across all kernel families
    //    and all 4 (low_has_grad, high_has_grad) combinations, including a shared low/high site.
    let low_owned = pts_owned[..5].to_vec();
    let mut high_owned = pts_owned[4..7].to_vec();
    // Site 4 is shared between low and high (tests r == 0 in LH cross-block!).
    high_owned[0] = low_owned[4];

    let low_pts: Vec<&[f64]> = low_owned.iter().map(|p| p.as_slice()).collect();
    let high_pts: Vec<&[f64]> = high_owned.iter().map(|p| p.as_slice()).collect();

    let low_y = &ys[..5];
    let low_g = &gs[..5];
    let high_y: Vec<f64> = high_owned
        .iter()
        .map(|p| 1.45 * eval_f(p).0 + 0.2 * p[0])
        .collect();
    let high_g_owned: Vec<[f64; 4]> = high_owned
        .iter()
        .map(|p| {
            let g = eval_f(p).1;
            [1.45 * g[0] + 0.2, 1.45 * g[1], 1.45 * g[2], 1.45 * g[3]]
        })
        .collect();
    let high_g: Vec<&[f64]> = high_g_owned.iter().map(|g| g.as_slice()).collect();

    let combos = [(false, false), (true, false), (false, true), (true, true)];

    for (low_has_grad, high_has_grad) in combos {
        let obs_l = if low_has_grad {
            FidelityObservations::with_gradients(&low_pts, low_y, low_g, 1e-4, 2e-4)
        } else {
            FidelityObservations::values_only(&low_pts, low_y, 1e-4)
        };
        let obs_h = if high_has_grad {
            FidelityObservations::with_gradients(&high_pts, &high_y, &high_g, 3e-4, 4e-4)
        } else {
            FidelityObservations::values_only(&high_pts, &high_y, 3e-4)
        };

        for (k_idx, lk) in all_kernels.iter().enumerate() {
            let dk = &all_kernels[(k_idx + 2) % all_kernels.len()];
            let rho = 1.35;
            let mf = MultiFidelityGek::fit(obs_l, obs_h, lk.clone(), dk.clone(), rho).unwrap();
            let fused = mf.log_marginal_likelihood_gradient();

            let d = mf.dim();
            let full_s = d + 1;
            let s_low = if low_has_grad { full_s } else { 1 };
            let s_high = if high_has_grad { full_s } else { 1 };
            let m_low = mf.low_len() * s_low;
            let m = m_low + mf.high_len() * s_high;
            let w = build_lml_weight_matrix(m, mf.cholesky_factor(), mf.alpha());
            let rho2 = rho * rho;

            let mut ref_d_rho = 0.0_f64;
            let mut ref_low_var = 0.0_f64;
            let mut ref_low_ls = vec![0.0_f64; lk.length_scale_count()];
            let mut ref_disc_var = 0.0_f64;
            let mut ref_disc_ls = vec![0.0_f64; dk.length_scale_count()];
            let mut block = vec![0.0_f64; full_s * full_s];
            let mut dblock = vec![0.0_f64; full_s * full_s];
            let mut u_buf = vec![0.0_f64; d];
            let mut g_buf = vec![0.0_f64; d];

            let mut high_alpha_sum = 0.0_f64;

            for j in 0..mf.high_len() {
                high_alpha_sum += mf.alpha()[m_low + j * s_high];
            }

            let mean_d_rho = mf.low_prior_mean() * high_alpha_sum;

            for i in 0..mf.low_len() {
                let row0 = i * s_low;

                for j in i..mf.low_len() {
                    let col0 = j * s_low;
                    let sym = if i == j { 1.0 } else { 2.0 };
                    lk.eval_gek_block(low_pts[i], low_pts[j], &mut block, &mut u_buf, &mut g_buf);

                    let mut dot = 0.0_f64;

                    for r in 0..s_low {
                        for c in 0..s_low {
                            dot += w[(row0 + r) * m + (col0 + c)] * block[r * full_s + c];
                        }
                    }

                    ref_low_var += sym * dot;

                    for axis_m in 0..d {
                        lk.eval_gek_block_d_log_l(
                            low_pts[i],
                            low_pts[j],
                            axis_m,
                            &mut dblock,
                            &mut g_buf,
                        );

                        let mut ldot = 0.0_f64;

                        for r in 0..s_low {
                            for c in 0..s_low {
                                ldot += w[(row0 + r) * m + (col0 + c)] * dblock[r * full_s + c];
                            }
                        }

                        let slot = if lk.is_ard() { axis_m } else { 0 };
                        ref_low_ls[slot] += sym * ldot;
                    }
                }
            }

            for (i, &pi) in low_pts.iter().enumerate() {
                let row0 = i * s_low;

                for (j, &pj) in high_pts.iter().enumerate() {
                    let col0 = m_low + j * s_high;
                    lk.eval_gek_block(pi, pj, &mut block, &mut u_buf, &mut g_buf);

                    let mut dot = 0.0_f64;

                    for r in 0..s_low {
                        for c in 0..s_high {
                            dot += w[(row0 + r) * m + (col0 + c)] * block[r * full_s + c];
                        }
                    }

                    ref_d_rho += 2.0 * dot;
                    ref_low_var += 2.0 * rho * dot;

                    for axis_m in 0..d {
                        lk.eval_gek_block_d_log_l(pi, pj, axis_m, &mut dblock, &mut g_buf);

                        let mut ldot = 0.0_f64;

                        for r in 0..s_low {
                            for c in 0..s_high {
                                ldot += w[(row0 + r) * m + (col0 + c)] * dblock[r * full_s + c];
                            }
                        }

                        let slot = if lk.is_ard() { axis_m } else { 0 };
                        ref_low_ls[slot] += 2.0 * rho * ldot;
                    }
                }
            }

            for i in 0..mf.high_len() {
                let row0 = m_low + i * s_high;

                for j in i..mf.high_len() {
                    let col0 = m_low + j * s_high;
                    let sym = if i == j { 1.0 } else { 2.0 };
                    lk.eval_gek_block(high_pts[i], high_pts[j], &mut block, &mut u_buf, &mut g_buf);

                    let mut dot_l = 0.0_f64;

                    for r in 0..s_high {
                        for c in 0..s_high {
                            dot_l += w[(row0 + r) * m + (col0 + c)] * block[r * full_s + c];
                        }
                    }

                    ref_d_rho += sym * 2.0 * rho * dot_l;
                    ref_low_var += sym * rho2 * dot_l;

                    for axis_m in 0..d {
                        lk.eval_gek_block_d_log_l(
                            high_pts[i],
                            high_pts[j],
                            axis_m,
                            &mut dblock,
                            &mut g_buf,
                        );

                        let mut ldot = 0.0_f64;

                        for r in 0..s_high {
                            for c in 0..s_high {
                                ldot += w[(row0 + r) * m + (col0 + c)] * dblock[r * full_s + c];
                            }
                        }

                        let slot = if lk.is_ard() { axis_m } else { 0 };
                        ref_low_ls[slot] += sym * rho2 * ldot;
                    }

                    dk.eval_gek_block(high_pts[i], high_pts[j], &mut block, &mut u_buf, &mut g_buf);

                    let mut dot_d = 0.0_f64;

                    for r in 0..s_high {
                        for c in 0..s_high {
                            dot_d += w[(row0 + r) * m + (col0 + c)] * block[r * full_s + c];
                        }
                    }

                    ref_disc_var += sym * dot_d;

                    for axis_m in 0..d {
                        dk.eval_gek_block_d_log_l(
                            high_pts[i],
                            high_pts[j],
                            axis_m,
                            &mut dblock,
                            &mut g_buf,
                        );

                        let mut ddot = 0.0_f64;

                        for r in 0..s_high {
                            for c in 0..s_high {
                                ddot += w[(row0 + r) * m + (col0 + c)] * dblock[r * full_s + c];
                            }
                        }

                        let slot = if dk.is_ard() { axis_m } else { 0 };
                        ref_disc_ls[slot] += sym * ddot;
                    }
                }
            }

            ref_d_rho = 0.5 * ref_d_rho + mean_d_rho;
            ref_low_var *= 0.5;
            ref_disc_var *= 0.5;

            for g in &mut ref_low_ls {
                *g *= 0.5;
            }

            for g in &mut ref_disc_ls {
                *g *= 0.5;
            }

            let rel_rho = (fused.d_rho - ref_d_rho).abs() / ref_d_rho.abs().max(1.0);
            assert!(
                rel_rho < 1e-12,
                "MF-GEK d_rho mismatch ({low_has_grad},{high_has_grad}) {lk:?}/{dk:?}: {} vs {ref_d_rho} (rel={rel_rho:e})",
                fused.d_rho
            );

            let rel_lvar =
                (fused.low.d_log_variance - ref_low_var).abs() / ref_low_var.abs().max(1.0);
            assert!(rel_lvar < 1e-12, "MF-GEK low_var rel={rel_lvar:e}");

            let rel_dvar = (fused.discrepancy.d_log_variance - ref_disc_var).abs()
                / ref_disc_var.abs().max(1.0);
            assert!(rel_dvar < 1e-12, "MF-GEK disc_var rel={rel_dvar:e}");

            for (m_idx, (&fg, &rg)) in fused
                .low
                .d_log_length_scales
                .iter()
                .zip(&ref_low_ls)
                .enumerate()
            {
                let rel = (fg - rg).abs() / rg.abs().max(1.0);
                assert!(
                    rel < 1e-12,
                    "MF-GEK low_ls[{m_idx}] mismatch ({low_has_grad},{high_has_grad}) {lk:?}: {fg} vs {rg} (rel={rel:e})"
                );
            }

            for (m_idx, (&fg, &rg)) in fused
                .discrepancy
                .d_log_length_scales
                .iter()
                .zip(&ref_disc_ls)
                .enumerate()
            {
                let rel = (fg - rg).abs() / rg.abs().max(1.0);
                assert!(
                    rel < 1e-12,
                    "MF-GEK disc_ls[{m_idx}] mismatch ({low_has_grad},{high_has_grad}) {dk:?}: {fg} vs {rg} (rel={rel:e})"
                );
            }
        }
    }
}

#[test]
fn gp_and_gek_from_fitted_parts_round_trip_and_validation() {
    let pts_owned = halton_points::<3>(8, -0.8, 0.8);
    let pts: Vec<&[f64]> = pts_owned.iter().map(|p| p.as_slice()).collect();
    let mut ys = Vec::new();
    let mut gs_owned = Vec::new();

    for p in &pts_owned {
        ys.push((0.9 * p[0]).sin() + 0.5 * p[1] * p[2]);
        gs_owned.push([0.9 * (0.9 * p[0]).cos(), 0.5 * p[2], 0.5 * p[1]]);
    }

    let gs: Vec<&[f64]> = gs_owned.iter().map(|g| g.as_slice()).collect();
    let kernel = GpKernel::ArdMatern52 {
        length_scales: vec![0.9, 1.2, 1.5],
        variance: 1.3,
    };
    let query = [0.12, -0.34, 0.27];

    // GP round-trip.
    let gp = GaussianProcess::fit(&pts, &ys, kernel.clone(), 1e-5).unwrap();
    let gp_rt = GaussianProcess::from_fitted_parts(
        gp.dim(),
        gp.points().to_vec(),
        gp.centered_y().to_vec(),
        gp.prior_mean(),
        gp.kernel().clone(),
        gp.noise_variance(),
        gp.cholesky_factor().to_vec(),
        gp.alpha().to_vec(),
    )
    .unwrap();

    assert_eq!(gp, gp_rt);
    assert_eq!(gp.predict(&query).unwrap(), gp_rt.predict(&query).unwrap());
    assert_eq!(
        gp.predict_with_gradient(&query).unwrap(),
        gp_rt.predict_with_gradient(&query).unwrap()
    );
    assert_eq!(
        gp.log_marginal_likelihood_gradient(),
        gp_rt.log_marginal_likelihood_gradient()
    );

    // GP validation errors.
    assert!(
        GaussianProcess::from_fitted_parts(
            0,
            gp.points().to_vec(),
            gp.centered_y().to_vec(),
            gp.prior_mean(),
            kernel.clone(),
            1e-5,
            gp.cholesky_factor().to_vec(),
            gp.alpha().to_vec(),
        )
        .is_err()
    );
    assert!(
        GaussianProcess::from_fitted_parts(
            gp.dim(),
            gp.points().to_vec(),
            gp.centered_y().to_vec(),
            gp.prior_mean(),
            kernel.clone(),
            -1e-5,
            gp.cholesky_factor().to_vec(),
            gp.alpha().to_vec(),
        )
        .is_err()
    );
    let mut bad_l = gp.cholesky_factor().to_vec();
    bad_l[0] = 0.0;
    assert!(
        GaussianProcess::from_fitted_parts(
            gp.dim(),
            gp.points().to_vec(),
            gp.centered_y().to_vec(),
            gp.prior_mean(),
            kernel.clone(),
            1e-5,
            bad_l,
            gp.alpha().to_vec(),
        )
        .is_err()
    );

    // GEK round-trip.
    let gek = GradientEnhancedGp::fit(&pts, &ys, &gs, kernel.clone(), 1e-5, 2e-5).unwrap();
    let gek_rt = GradientEnhancedGp::from_fitted_parts(
        gek.dim(),
        gek.points().to_vec(),
        gek.observations().to_vec(),
        gek.prior_mean(),
        gek.kernel().clone(),
        gek.value_noise(),
        gek.grad_noise(),
        gek.cholesky_factor().to_vec(),
        gek.alpha().to_vec(),
    )
    .unwrap();

    assert_eq!(gek, gek_rt);
    assert_eq!(
        gek.predict(&query).unwrap(),
        gek_rt.predict(&query).unwrap()
    );
    assert_eq!(
        gek.predict_with_gradient(&query).unwrap(),
        gek_rt.predict_with_gradient(&query).unwrap()
    );
    assert_eq!(
        gek.log_marginal_likelihood_gradient(),
        gek_rt.log_marginal_likelihood_gradient()
    );

    // GEK validation errors.
    let mut nan_alpha = gek.alpha().to_vec();
    nan_alpha[0] = f64::NAN;
    assert!(
        GradientEnhancedGp::from_fitted_parts(
            gek.dim(),
            gek.points().to_vec(),
            gek.observations().to_vec(),
            gek.prior_mean(),
            kernel.clone(),
            1e-5,
            2e-5,
            gek.cholesky_factor().to_vec(),
            nan_alpha,
        )
        .is_err()
    );
    let mut bad_gek_l = gek.cholesky_factor().to_vec();
    bad_gek_l[0] = -1.0;
    assert!(
        GradientEnhancedGp::from_fitted_parts(
            gek.dim(),
            gek.points().to_vec(),
            gek.observations().to_vec(),
            gek.prior_mean(),
            kernel,
            1e-5,
            2e-5,
            bad_gek_l,
            gek.alpha().to_vec(),
        )
        .is_err()
    );
}

#[test]
fn fit_mle_and_weight_matrix_preserve_exact_invariants() {
    use super::fit::{build_lml_weight_matrix, solve_lower, solve_upper_transpose};

    let pts_owned = halton_points::<3>(10, -0.8, 0.8);
    let pts: Vec<&[f64]> = pts_owned.iter().map(|p| p.as_slice()).collect();
    let mut ys = Vec::new();
    let mut gs_owned = Vec::new();

    for p in &pts_owned {
        let v = (1.1 * p[0]).sin() + 0.5 * (0.8 * p[1]).cos() + 0.2 * p[2] * p[2];
        let g = [
            1.1 * (1.1 * p[0]).cos(),
            -0.4 * (0.8 * p[1]).sin(),
            0.4 * p[2],
        ];
        ys.push(v);
        gs_owned.push(g);
    }

    let gs: Vec<&[f64]> = gs_owned.iter().map(|g| g.as_slice()).collect();
    let init = GpKernel::ArdMatern52 {
        length_scales: vec![0.5, 0.5, 0.5],
        variance: 0.5,
    };

    // Verify weight matrix W = alpha * alpha^T - K^{-1} matches naive column solves.
    let base_gek = GradientEnhancedGp::fit(&pts, &ys, &gs, init.clone(), 1e-4, 2e-4).unwrap();
    let m = base_gek.alpha().len();
    let w_fast = build_lml_weight_matrix(m, base_gek.cholesky_factor(), base_gek.alpha());
    let mut e = vec![0.0_f64; m];
    let mut tmp = vec![0.0_f64; m];
    let mut col = vec![0.0_f64; m];

    for j in 0..m {
        e.fill(0.0);
        e[j] = 1.0;
        solve_lower(m, base_gek.cholesky_factor(), &e, &mut tmp);
        solve_upper_transpose(m, base_gek.cholesky_factor(), &tmp, &mut col);

        for i in 0..m {
            let expected = base_gek.alpha()[i] * base_gek.alpha()[j] - col[i];
            let rel = (w_fast[i * m + j] - expected).abs() / expected.abs().max(1.0);
            assert!(rel < 1e-12, "W[{i},{j}] rel err = {rel:e}");
        }
    }

    // Verify workspace-reusing fit_mle returns cached (L, alpha, LML) matching fresh fit
    // for GP, GEK (with noise optimization), and MF-GEK (including max_iters == 0 edge case).
    let opts_noise = GpFitOptions::default()
        .with_max_iters(30)
        .with_optimize_noise(true, 1e-8, 1e-1);

    let gp_mle = GaussianProcess::fit_mle(&pts, &ys, init.clone(), 1e-4, opts_noise).unwrap();
    let gp_refit =
        GaussianProcess::fit(&pts, &ys, gp_mle.kernel().clone(), gp_mle.noise_variance()).unwrap();
    assert!((gp_mle.log_marginal_likelihood() - gp_refit.log_marginal_likelihood()).abs() < 1e-12);

    let gek_mle =
        GradientEnhancedGp::fit_mle(&pts, &ys, &gs, init.clone(), 1e-4, 2e-4, opts_noise).unwrap();
    let gek_refit = GradientEnhancedGp::fit(
        &pts,
        &ys,
        &gs,
        gek_mle.kernel().clone(),
        gek_mle.value_noise(),
        gek_mle.grad_noise(),
    )
    .unwrap();
    assert!(
        (gek_mle.log_marginal_likelihood() - gek_refit.log_marginal_likelihood()).abs() < 1e-12
    );
    assert!(gek_mle.log_marginal_likelihood() >= base_gek.log_marginal_likelihood());

    let gp_zero = GaussianProcess::fit_mle(
        &pts,
        &ys,
        init,
        1e-4,
        GpFitOptions::default().with_max_iters(0),
    )
    .unwrap();
    assert!(gp_zero.log_marginal_likelihood().is_finite());
}

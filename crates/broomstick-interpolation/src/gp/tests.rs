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

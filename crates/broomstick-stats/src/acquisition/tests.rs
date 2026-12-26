#[cfg(feature = "alloc")]
use alloc::vec;
#[cfg(feature = "alloc")]
use alloc::vec::Vec;

use super::{normal_pdf, *};

/// 16-point Gauss–Legendre nodes/weights on `[0, 1]` (positive half; symmetric on `[-1, 1]`).
const GL16_HALF: [(f64, f64); 8] = [
    (0.095_012_509_837_637_44, 0.189_450_610_455_068_5),
    (0.281_603_550_779_258_9, 0.182_603_415_044_923_58),
    (0.458_016_777_657_227_4, 0.169_156_519_395_002_54),
    (0.617_876_244_402_643_8, 0.149_595_988_816_576_73),
    (0.755_404_408_355_003, 0.124_628_971_255_533_87),
    (0.865_631_202_387_831_8, 0.095_158_511_682_492_78),
    (0.944_575_023_073_232_6, 0.062_253_523_938_647_894),
    (0.989_400_934_991_649_9, 0.027_152_459_411_754_095),
];

/// Integrate a smooth function over `[a, b]` using composite 16-point Gauss–Legendre.
fn gl16_integrate(a: f64, b: f64, panels: usize, f: impl Fn(f64) -> f64) -> f64 {
    let h = (b - a) / (panels as f64);
    let mut sum = 0.0_f64;

    for p in 0..panels {
        let lo = a + (p as f64) * h;
        let mid = lo + 0.5 * h;
        let half = 0.5 * h;
        let mut local = 0.0_f64;

        for &(node, weight) in &GL16_HALF {
            let dx = half * node;
            local += weight * (f(mid - dx) + f(mid + dx));
        }

        sum += half * local;
    }

    sum
}

/// Helper for tests: composite 16-point Gauss–Legendre integration split at
/// exact kink points `kinks_y` (in `y`-space), achieving `< 1e-14` accuracy.
fn expected_normal_numeric_piecewise(
    mean: f64,
    std: f64,
    kinks_y: &[f64],
    f: impl Fn(f64) -> f64,
) -> f64 {
    let mut knots = std::vec![-10.0_f64, 10.0_f64];

    for &ky in kinks_y {
        let kz = (ky - mean) / std;

        if kz > -10.0 && kz < 10.0 {
            knots.push(kz);
        }
    }

    knots.sort_by(f64::total_cmp);
    knots.dedup();

    let mut total = 0.0_f64;

    for w in knots.windows(2) {
        if w[1] - w[0] <= 1e-15 {
            continue;
        }

        total += gl16_integrate(w[0], w[1], 4, |z| f(mean + std * z) * normal_pdf(z));
    }

    total
}

#[test]
fn ei_log_ei_pi_ucb_match_exact_integration_and_finite_diff_gradients() {
    for sense in [ObjectiveSense::Minimize, ObjectiveSense::Maximize] {
        for &(mean, std, best, jitter) in &[
            (1.2, 0.45, 1.0, 0.0),
            (-0.3, 0.8, 0.5, 0.05),
            (3.0, 0.25, 1.0, 0.0),
        ] {
            let ei = expected_improvement(mean, std, best, jitter, sense).unwrap();
            let lei = log_expected_improvement(mean, std, best, jitter, sense).unwrap();
            let pi = probability_of_improvement(mean, std, best, jitter, sense).unwrap();
            let u = ucb(mean, std, 1.96, sense).unwrap();

            // Piecewise smooth numerical quadrature verification of EI.
            let s = sense.sign();
            let kink_y = best + s * jitter;
            let ei_num = expected_normal_numeric_piecewise(mean, std, &[kink_y], |y| {
                (s * (y - best) - jitter).max(0.0)
            });
            assert!(
                (ei.value - ei_num).abs() < 1e-12,
                "EI numerical mismatch: {} vs {ei_num}",
                ei.value
            );

            assert!(
                (lei.value.exp() - ei.value).abs() < 1e-12 * ei.value.max(1.0),
                "exp(LogEI) != EI: {} vs {}",
                lei.value.exp(),
                ei.value
            );

            // 4th-order central finite-difference gradient checks to < 1e-11 relative.
            let fd4 = |f: &dyn Fn(f64) -> f64, x: f64, step: f64| -> f64 {
                (f(x - 2.0 * step) - 8.0 * f(x - step) + 8.0 * f(x + step) - f(x + 2.0 * step))
                    / (12.0 * step)
            };
            let step = 1e-4_f64;

            let fd_ei_m = fd4(
                &|m| {
                    expected_improvement(m, std, best, jitter, sense)
                        .unwrap()
                        .value
                },
                mean,
                step,
            );
            let fd_ei_s = fd4(
                &|sd| {
                    expected_improvement(mean, sd, best, jitter, sense)
                        .unwrap()
                        .value
                },
                std,
                step,
            );
            assert!((ei.d_mean - fd_ei_m).abs() < 1e-11 * (1.0 + fd_ei_m.abs()));
            assert!((ei.d_std - fd_ei_s).abs() < 1e-11 * (1.0 + fd_ei_s.abs()));

            let fd_lei_m = fd4(
                &|m| {
                    log_expected_improvement(m, std, best, jitter, sense)
                        .unwrap()
                        .value
                },
                mean,
                step,
            );
            let fd_lei_s = fd4(
                &|sd| {
                    log_expected_improvement(mean, sd, best, jitter, sense)
                        .unwrap()
                        .value
                },
                std,
                step,
            );
            assert!(
                (lei.d_mean - fd_lei_m).abs() < 1e-10 * (1.0 + fd_lei_m.abs()),
                "LogEI d_mean: {} vs {fd_lei_m}",
                lei.d_mean
            );
            assert!(
                (lei.d_std - fd_lei_s).abs() < 1e-10 * (1.0 + fd_lei_s.abs()),
                "LogEI d_std: {} vs {fd_lei_s}",
                lei.d_std
            );

            let fd_pi_m = fd4(
                &|m| {
                    probability_of_improvement(m, std, best, jitter, sense)
                        .unwrap()
                        .value
                },
                mean,
                step,
            );
            let fd_pi_s = fd4(
                &|sd| {
                    probability_of_improvement(mean, sd, best, jitter, sense)
                        .unwrap()
                        .value
                },
                std,
                step,
            );
            assert!((pi.d_mean - fd_pi_m).abs() < 1e-11 * (1.0 + fd_pi_m.abs()));
            assert!((pi.d_std - fd_pi_s).abs() < 1e-11 * (1.0 + fd_pi_s.abs()));

            assert!((u.d_mean - s).abs() < 1e-15);
            assert!((u.d_std - 1.96).abs() < 1e-15);
        }
    }
}

#[test]
fn log_ei_stays_exact_and_non_underflowing_in_extreme_negative_tails() {
    // At z = -50 and z = -500, standard EI underflows to 0.0 in f64,
    // while LogEI and its derivatives must remain finite and exact!
    let h = 1e-5_f64;

    for &z_neg in &[-4.5_f64, -15.0, -50.0, -200.0] {
        let std = 0.5;
        let mean = z_neg * std;
        let lei = log_expected_improvement(mean, std, 0.0, 0.0, ObjectiveSense::Maximize).unwrap();

        assert!(lei.value.is_finite());
        assert!(lei.d_mean.is_finite() && lei.d_mean > 0.0);
        assert!(lei.d_std.is_finite() && lei.d_std > 0.0);

        let fd_m = (log_expected_improvement(mean + h, std, 0.0, 0.0, ObjectiveSense::Maximize)
            .unwrap()
            .value
            - log_expected_improvement(mean - h, std, 0.0, 0.0, ObjectiveSense::Maximize)
                .unwrap()
                .value)
            / (2.0 * h);
        let fd_s = (log_expected_improvement(mean, std + h, 0.0, 0.0, ObjectiveSense::Maximize)
            .unwrap()
            .value
            - log_expected_improvement(mean, std - h, 0.0, 0.0, ObjectiveSense::Maximize)
                .unwrap()
                .value)
            / (2.0 * h);

        let rel_m = (lei.d_mean - fd_m).abs() / fd_m.abs().max(1.0);
        let rel_s = (lei.d_std - fd_s).abs() / fd_s.abs().max(1.0);
        assert!(
            rel_m < 1e-7,
            "tail z={z_neg} d_mean: {} vs {fd_m}",
            lei.d_mean
        );
        assert!(
            rel_s < 1e-7,
            "tail z={z_neg} d_std: {} vs {fd_s}",
            lei.d_std
        );
    }
}

#[cfg(feature = "alloc")]
#[test]
fn constrained_ei_and_log_cei_match_gradients() {
    let constraints = [
        ConstraintSpec {
            mean: 64.0,
            std: 4.5,
            threshold: 60.0,
            sense: ConstraintSense::GreaterOrEqual,
        },
        ConstraintSpec {
            mean: 1.8,
            std: 0.4,
            threshold: 2.0,
            sense: ConstraintSense::LessOrEqual,
        },
    ];

    let cei = constrained_expected_improvement(
        1.1,
        0.35,
        1.25,
        0.0,
        ObjectiveSense::Minimize,
        &constraints,
    )
    .unwrap();
    let lcei = log_constrained_expected_improvement(
        1.1,
        0.35,
        1.25,
        0.0,
        ObjectiveSense::Minimize,
        &constraints,
    )
    .unwrap();

    assert!((lcei.value.exp() - cei.value).abs() < 1e-13);

    let h = 1e-6;

    for j in 0..2 {
        let mut cp = constraints;
        let mut cm = constraints;
        cp[j].mean += h;
        cm[j].mean -= h;

        let fd_m =
            (constrained_expected_improvement(1.1, 0.35, 1.25, 0.0, ObjectiveSense::Minimize, &cp)
                .unwrap()
                .value
                - constrained_expected_improvement(
                    1.1,
                    0.35,
                    1.25,
                    0.0,
                    ObjectiveSense::Minimize,
                    &cm,
                )
                .unwrap()
                .value)
                / (2.0 * h);

        assert!((cei.d_constraint_means[j] - fd_m).abs() < 1e-10);

        let fd_lm = (log_constrained_expected_improvement(
            1.1,
            0.35,
            1.25,
            0.0,
            ObjectiveSense::Minimize,
            &cp,
        )
        .unwrap()
        .value
            - log_constrained_expected_improvement(
                1.1,
                0.35,
                1.25,
                0.0,
                ObjectiveSense::Minimize,
                &cm,
            )
            .unwrap()
            .value)
            / (2.0 * h);

        assert!((lcei.d_constraint_means[j] - fd_lm).abs() < 1e-9);
    }
}

#[cfg(feature = "alloc")]
#[test]
fn ehvi_2d_and_3d_match_numerical_quadrature_gradients_and_qnehvi() {
    // 2D exact EHVI (mixed minimize / maximize: e.g. minimize power, maximize gain).
    let front_2d = [[1.5, 6.0], [2.5, 8.0], [4.0, 9.5]];
    let ref_2d = [6.0, 2.0];
    let senses_2d = [ObjectiveSense::Minimize, ObjectiveSense::Maximize];
    let mean_2d = [2.2, 8.3];
    let std_2d = [0.6, 0.9];

    let e2 = ehvi_2d(mean_2d, std_2d, &front_2d, ref_2d, senses_2d).unwrap();
    let base_hv2 = hypervolume_2d(&front_2d, ref_2d, senses_2d).unwrap();

    // Direct 2D piecewise-smooth Gauss–Legendre quadrature split along all Pareto & reference lines.
    let kinks_x = [ref_2d[0], front_2d[0][0], front_2d[1][0], front_2d[2][0]];
    let kinks_y = [ref_2d[1], front_2d[0][1], front_2d[1][1], front_2d[2][1]];
    let build_knots = |kinks: &[f64], mean: f64, std: f64| -> Vec<f64> {
        let mut ks = vec![-9.0_f64, 9.0_f64];

        for &ky in kinks {
            let kz = (ky - mean) / std;

            if kz > -9.0 && kz < 9.0 {
                ks.push(kz);
            }
        }

        ks.sort_by(f64::total_cmp);
        ks.dedup();
        ks
    };
    let kx = build_knots(&kinks_x, mean_2d[0], std_2d[0]);
    let ky = build_knots(&kinks_y, mean_2d[1], std_2d[1]);
    let mut num_2d = 0.0_f64;

    for wx in kx.windows(2) {
        for wy in ky.windows(2) {
            num_2d += gl16_integrate(wx[0], wx[1], 2, |z0| {
                let p0 = normal_pdf(z0);
                let y0 = mean_2d[0] + std_2d[0] * z0;

                p0 * gl16_integrate(wy[0], wy[1], 2, |z1| {
                    let p1 = normal_pdf(z1);
                    let y1 = mean_2d[1] + std_2d[1] * z1;
                    let hv = hypervolume_2d(
                        &[front_2d[0], front_2d[1], front_2d[2], [y0, y1]],
                        ref_2d,
                        senses_2d,
                    )
                    .unwrap();

                    (hv - base_hv2).max(0.0) * p1
                })
            });
        }
    }

    assert!(
        (e2.value - num_2d).abs() < 1e-12,
        "2D EHVI mismatch: {} vs {num_2d}",
        e2.value
    );

    // Exact gradient checks for 2D EHVI.
    let h = 1e-6;

    for m in 0..2 {
        let mut mp = mean_2d;
        let mut mm = mean_2d;
        mp[m] += h;
        mm[m] -= h;
        let fd_m = (ehvi_2d(mp, std_2d, &front_2d, ref_2d, senses_2d)
            .unwrap()
            .value
            - ehvi_2d(mm, std_2d, &front_2d, ref_2d, senses_2d)
                .unwrap()
                .value)
            / (2.0 * h);

        let mut sp = std_2d;
        let mut sm = std_2d;
        sp[m] += h;
        sm[m] -= h;
        let fd_s = (ehvi_2d(mean_2d, sp, &front_2d, ref_2d, senses_2d)
            .unwrap()
            .value
            - ehvi_2d(mean_2d, sm, &front_2d, ref_2d, senses_2d)
                .unwrap()
                .value)
            / (2.0 * h);

        assert!(
            (e2.d_mean[m] - fd_m).abs() < 1e-9 * (1.0 + fd_m.abs()),
            "2D EHVI d_mean[{m}]: {} vs {fd_m}",
            e2.d_mean[m]
        );
        assert!(
            (e2.d_std[m] - fd_s).abs() < 1e-9 * (1.0 + fd_s.abs()),
            "2D EHVI d_std[{m}]: {} vs {fd_s}",
            e2.d_std[m]
        );
    }

    // QMC qNEHVI with q = 1 converges tightly to exact 2D EHVI, and q = 2 >= q = 1.
    let f2_slices: Vec<&[f64]> = front_2d.iter().map(|p| p.as_slice()).collect();
    let q1 = qnehvi(
        &[&mean_2d],
        &[&std_2d],
        &f2_slices,
        &ref_2d,
        &senses_2d,
        2048,
        42,
    )
    .unwrap();
    assert!(
        (q1 - e2.value).abs() < 2e-2,
        "qNEHVI(q=1)={q1} vs exact EHVI={}",
        e2.value
    );

    let mean_2d_b = [1.4, 7.2];
    let std_2d_b = [0.5, 0.7];
    let q2 = qnehvi(
        &[&mean_2d, &mean_2d_b],
        &[&std_2d, &std_2d_b],
        &f2_slices,
        &ref_2d,
        &senses_2d,
        1024,
        42,
    )
    .unwrap();
    assert!(q2 >= q1 - 1e-3);

    // 3D exact EHVI + exact finite-difference gradients + QMC agreement.
    let front_3d = [
        [1.0, 3.0, 2.5],
        [2.0, 2.0, 3.2],
        [3.1, 1.2, 1.8],
        [1.5, 1.5, 3.8],
    ];
    let ref_3d = [0.0, 0.0, 0.0];
    let senses_3d = [
        ObjectiveSense::Maximize,
        ObjectiveSense::Maximize,
        ObjectiveSense::Maximize,
    ];
    let mean_3d = [2.4, 2.3, 2.9];
    let std_3d = [0.5, 0.6, 0.4];

    let e3 = ehvi_3d(mean_3d, std_3d, &front_3d, ref_3d, senses_3d).unwrap();
    let f3_slices: Vec<&[f64]> = front_3d.iter().map(|p| p.as_slice()).collect();
    let q1_3d = qnehvi(
        &[&mean_3d],
        &[&std_3d],
        &f3_slices,
        &ref_3d,
        &senses_3d,
        2048,
        7,
    )
    .unwrap();

    assert!(
        (q1_3d - e3.value).abs() < 5e-2,
        "3D qNEHVI(q=1)={q1_3d} vs exact 3D EHVI={}",
        e3.value
    );

    for m in 0..3 {
        let mut mp = mean_3d;
        let mut mm = mean_3d;
        mp[m] += h;
        mm[m] -= h;
        let fd_m = (ehvi_3d(mp, std_3d, &front_3d, ref_3d, senses_3d)
            .unwrap()
            .value
            - ehvi_3d(mm, std_3d, &front_3d, ref_3d, senses_3d)
                .unwrap()
                .value)
            / (2.0 * h);

        let mut sp = std_3d;
        let mut sm = std_3d;
        sp[m] += h;
        sm[m] -= h;
        let fd_s = (ehvi_3d(mean_3d, sp, &front_3d, ref_3d, senses_3d)
            .unwrap()
            .value
            - ehvi_3d(mean_3d, sm, &front_3d, ref_3d, senses_3d)
                .unwrap()
                .value)
            / (2.0 * h);

        assert!(
            (e3.d_mean[m] - fd_m).abs() < 1e-9,
            "3D EHVI d_mean[{m}]: {} vs {fd_m}",
            e3.d_mean[m]
        );
        assert!(
            (e3.d_std[m] - fd_s).abs() < 1e-9,
            "3D EHVI d_std[{m}]: {} vs {fd_s}",
            e3.d_std[m]
        );
    }
}

#[test]
fn echard_u_bichon_eff_and_ak_mcs_ak_ss_match_exact_formulas_and_gradients() {
    let h = 1e-6;
    let (mean, std, threshold) = (0.35, 0.4, 0.1);

    let u = echard_u(mean, std, threshold).unwrap();
    let fd_um = (echard_u(mean + h, std, threshold).unwrap().value
        - echard_u(mean - h, std, threshold).unwrap().value)
        / (2.0 * h);
    let fd_us = (echard_u(mean, std + h, threshold).unwrap().value
        - echard_u(mean, std - h, threshold).unwrap().value)
        / (2.0 * h);

    assert!((u.d_mean - fd_um).abs() < 1e-10);
    assert!((u.d_std - fd_us).abs() < 1e-10);

    // Bichon EFF exact integration & finite-difference gradients (fixed & scaled band).
    let eps = 0.7;
    let eff = bichon_eff(mean, std, threshold, eps).unwrap();
    let eff_num = expected_normal_numeric_piecewise(
        mean,
        std,
        &[threshold - eps, threshold, threshold + eps],
        |y| (eps - (y - threshold).abs()).max(0.0),
    );
    assert!(
        (eff.value - eff_num).abs() < 1e-12,
        "EFF numerical mismatch: {} vs {eff_num}",
        eff.value
    );

    let fd_em = (bichon_eff(mean + h, std, threshold, eps).unwrap().value
        - bichon_eff(mean - h, std, threshold, eps).unwrap().value)
        / (2.0 * h);
    let fd_es = (bichon_eff(mean, std + h, threshold, eps).unwrap().value
        - bichon_eff(mean, std - h, threshold, eps).unwrap().value)
        / (2.0 * h);
    assert!((eff.d_mean - fd_em).abs() < 1e-10);
    assert!((eff.d_std - fd_es).abs() < 1e-10);

    let eff_s = bichon_eff_scaled(mean, std, threshold, 2.0).unwrap();
    let fd_esm = (bichon_eff_scaled(mean + h, std, threshold, 2.0)
        .unwrap()
        .value
        - bichon_eff_scaled(mean - h, std, threshold, 2.0)
            .unwrap()
            .value)
        / (2.0 * h);
    let fd_ess = (bichon_eff_scaled(mean, std + h, threshold, 2.0)
        .unwrap()
        .value
        - bichon_eff_scaled(mean, std - h, threshold, 2.0)
            .unwrap()
            .value)
        / (2.0 * h);
    assert!((eff_s.d_mean - fd_esm).abs() < 1e-10);
    assert!((eff_s.d_std - fd_ess).abs() < 1e-10);

    // AK-MCS batch selection with diversity + AK-SS level selection.
    #[cfg(feature = "alloc")]
    {
        let pts_owned = [
            [0.0, 0.0],
            [0.01, 0.01], // very close to 0 -> skipped when min_separation = 0.2
            [1.0, 0.0],
            [2.0, 1.0],
            [3.0, 3.0],
        ];
        let pts: Vec<&[f64]> = pts_owned.iter().map(|p| p.as_slice()).collect();
        let means = [0.02, 0.03, -0.05, 0.8, 3.0];
        let stds = [0.5, 0.5, 0.4, 0.2, 0.1];

        let status = ak_mcs_status(&means, &stds, 0.0, 2.0).unwrap();
        assert!(!status.converged_u);
        assert_eq!(status.worst_index, 0);
        assert!((status.failure_prob - 0.2).abs() < 1e-15);

        let batch = select_ak_mcs_batch(
            &pts,
            &means,
            &stds,
            0.0,
            2,
            0.2,
            ActiveLearningCriterion::EchardU,
        )
        .unwrap();
        assert_eq!(batch, vec![0, 2]);

        let level = ak_ss_select_level(
            &pts,
            &means,
            &stds,
            -1.0,
            0.2,
            2,
            0.2,
            2.0,
            ActiveLearningCriterion::BichonEff { band_sigma: 2.0 },
        )
        .unwrap();
        assert!(level.intermediate_threshold >= -1.0);
        assert_eq!(level.next_indices.len(), 2);
    }
}

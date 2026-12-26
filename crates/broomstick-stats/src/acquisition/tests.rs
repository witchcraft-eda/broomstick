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
        assert!(level.status.max_eff > 0.0);

        let level_u = ak_ss_select_level(
            &pts,
            &means,
            &stds,
            -1.0,
            0.2,
            2,
            0.2,
            2.0,
            ActiveLearningCriterion::EchardU,
        )
        .unwrap();
        assert!((level_u.intermediate_threshold - level.intermediate_threshold).abs() < 1e-15);
        assert_eq!(level_u.status.max_eff, 0.0);
        assert_eq!(level_u.status.worst_index, level.status.worst_index);
    }
}

/// Independent naive `O(P^2 log P)` z-slab reference for 3D hypervolume and EHVI
/// (used solely to verify `< 1e-13` numerical parity against `Ehvi3dCache` and
/// the `O(P log P)` descending-`z` sweep).
#[cfg(feature = "alloc")]
fn reference_z_slab_hv_and_ehvi_3d(
    mean: [f64; 3],
    std: [f64; 3],
    pareto_front: &[[f64; 3]],
    reference: [f64; 3],
    senses: [ObjectiveSense; 3],
) -> (f64, EhviValue<3>) {
    use broomstick_core::special::normal_cdf;

    let psi = |l: f64, u: f64, m: f64, sd: f64| -> (f64, f64, f64) {
        if sd == 0.0 {
            let v = if m <= l {
                0.0
            } else if m >= u {
                u - l
            } else {
                m - l
            };
            let dm = if m > l && m < u { 1.0 } else { 0.0 };
            return (v, dm, 0.0);
        }

        let zl = (m - l) / sd;
        let cdfl = normal_cdf(zl);
        let pdfl = normal_pdf(zl);
        let eil = ((m - l) * cdfl + sd * pdfl).max(0.0);

        if u.is_infinite() {
            return (eil, cdfl, pdfl);
        }

        let zu = (m - u) / sd;
        let cdfu = normal_cdf(zu);
        let pdfu = normal_pdf(zu);
        let eiu = ((m - u) * cdfu + sd * pdfu).max(0.0);

        ((eil - eiu).max(0.0), cdfl - cdfu, pdfl - pdfu)
    };

    let s = [senses[0].sign(), senses[1].sign(), senses[2].sign()];
    let mu = [s[0] * mean[0], s[1] * mean[1], s[2] * mean[2]];
    let r = [
        s[0] * reference[0],
        s[1] * reference[1],
        s[2] * reference[2],
    ];
    let above: Vec<[f64; 3]> = pareto_front
        .iter()
        .map(|p| [s[0] * p[0], s[1] * p[1], s[2] * p[2]])
        .filter(|mp| mp[0] > r[0] && mp[1] > r[1] && mp[2] > r[2])
        .collect();

    let mut zs = vec![r[2]];

    for p in &above {
        zs.push(p[2]);
    }

    zs.sort_by(f64::total_cmp);
    zs.dedup();

    let extract_2d = |pts: &[[f64; 2]]| -> Vec<[f64; 2]> {
        let mut v: Vec<[f64; 2]> = pts
            .iter()
            .copied()
            .filter(|p| p[0] > r[0] && p[1] > r[1])
            .collect();
        v.sort_by(|a, b| b[0].total_cmp(&a[0]).then_with(|| b[1].total_cmp(&a[1])));
        let mut front = Vec::new();
        let mut best_y = f64::NEG_INFINITY;

        for p in v {
            if p[1] > best_y {
                best_y = p[1];
                front.push(p);
            }
        }

        front.reverse();
        front
    };

    let mut hv = 0.0_f64;

    for w in zs.windows(2) {
        let dz = w[1] - w[0];
        let slice: Vec<[f64; 2]> = above
            .iter()
            .filter(|p| p[2] >= w[1])
            .map(|p| [p[0], p[1]])
            .collect();
        let front = extract_2d(&slice);
        let mut area = 0.0_f64;
        let mut prev_x = r[0];

        for p in front {
            area += (p[0] - prev_x) * (p[1] - r[1]);
            prev_x = p[0];
        }

        hv += dz * area;
    }

    zs.push(f64::INFINITY);

    let mut total = 0.0_f64;
    let mut d_mu = [0.0_f64; 3];
    let mut d_sd = [0.0_f64; 3];

    for w in zs.windows(2) {
        let (lz, uz) = (w[0], w[1]);
        let (pz, dpz_dm, dpz_ds) = psi(lz, uz, mu[2], std[2]);

        let slice: Vec<[f64; 2]> = if uz.is_finite() {
            above
                .iter()
                .filter(|p| p[2] >= uz)
                .map(|p| [p[0], p[1]])
                .collect()
        } else {
            Vec::new()
        };
        let front = extract_2d(&slice);
        let n = front.len();

        for k in 0..=n {
            let lx = if k == 0 { r[0] } else { front[k - 1][0] };
            let ux = if k == n { f64::INFINITY } else { front[k][0] };
            let ly = if k == n { r[1] } else { front[k][1] };

            let (px, dpx_dm, dpx_ds) = psi(lx, ux, mu[0], std[0]);
            let (py, dpy_dm, dpy_ds) = psi(ly, f64::INFINITY, mu[1], std[1]);

            total += px * py * pz;
            d_mu[0] += dpx_dm * py * pz;
            d_mu[1] += px * dpy_dm * pz;
            d_mu[2] += px * py * dpz_dm;
            d_sd[0] += dpx_ds * py * pz;
            d_sd[1] += px * dpy_ds * pz;
            d_sd[2] += px * py * dpz_ds;
        }
    }

    (
        hv,
        EhviValue {
            value: total,
            d_mean: [s[0] * d_mu[0], s[1] * d_mu[1], s[2] * d_mu[2]],
            d_std: d_sd,
        },
    )
}

#[cfg(feature = "alloc")]
#[test]
fn ehvi_2d_and_3d_cache_match_reference_to_1e_13_across_p20_to_p200_and_qnehvi() {
    use broomstick_core::special::normal_inv_cdf;

    use crate::qmc::{Sobol, splitmix64};

    // 0. Empty front, single-point front, and zero-std edge cases.
    let empty_3d = Ehvi3dCache::new(
        &[],
        [0.0, 0.0, 0.0],
        [
            ObjectiveSense::Maximize,
            ObjectiveSense::Maximize,
            ObjectiveSense::Maximize,
        ],
    )
    .unwrap();
    assert_eq!(empty_3d.hypervolume(), 0.0);
    assert_eq!(empty_3d.cell_count(), 1);
    assert!((empty_3d.evaluate([2.0, 3.0, 4.0], [0.0, 0.0, 0.0]).unwrap() - 24.0).abs() < 1e-15);

    let single_3d = Ehvi3dCache::new(
        &[[1.0, 2.0, 3.0]],
        [0.0, 0.0, 0.0],
        [
            ObjectiveSense::Maximize,
            ObjectiveSense::Maximize,
            ObjectiveSense::Maximize,
        ],
    )
    .unwrap();
    assert!((single_3d.hypervolume() - 6.0).abs() < 1e-15);
    assert_eq!(single_3d.cell_count(), 3);
    assert!(
        (single_3d
            .evaluate([2.0, 3.0, 4.0], [0.0, 0.0, 0.0])
            .unwrap()
            - 18.0)
            .abs()
            < 1e-15
    );

    let mut state = 0xBEEF_CAFE_1234_5678_u64;
    let mut next_f = || -> f64 {
        let bits = splitmix64(&mut state) >> 11;
        (bits as f64) * (1.0 / ((1_u64 << 53) as f64))
    };

    // 1. 3D parity on P = 20, 50, 100, 200 with mixed senses, ties, and dominated points.
    let sense_sets = [
        [
            ObjectiveSense::Maximize,
            ObjectiveSense::Maximize,
            ObjectiveSense::Maximize,
        ],
        [
            ObjectiveSense::Minimize,
            ObjectiveSense::Maximize,
            ObjectiveSense::Minimize,
        ],
    ];

    for (s_idx, &senses) in sense_sets.iter().enumerate() {
        let reference = if s_idx == 0 {
            [-0.5, -0.25, -0.1]
        } else {
            [5.0, -0.5, 5.0]
        };

        for &p_count in &[20_usize, 50, 100, 200] {
            let mut front: Vec<[f64; 3]> = Vec::with_capacity(p_count);

            for i in 0..p_count {
                // Deliberately inject coordinate ties on every 7th point to stress tie handling.
                let x = if i % 7 == 0 && i > 0 {
                    front[i - 1][0]
                } else {
                    4.0 * next_f()
                };
                let y = if i % 11 == 0 && i > 0 {
                    front[i - 1][1]
                } else {
                    4.0 * next_f()
                };
                let z = if i % 13 == 0 && i > 0 {
                    front[i - 1][2]
                } else {
                    4.0 * next_f()
                };

                front.push([x, y, z]);
            }

            let cache = Ehvi3dCache::new(&front, reference, senses).unwrap();
            assert!(
                cache.cell_count() <= 2 * p_count + 1,
                "cell_count {} exceeded 2*P+1 = {}",
                cache.cell_count(),
                2 * p_count + 1
            );

            let hv_fast = hypervolume_3d(&front, reference, senses).unwrap();
            let mean = [2.1, 2.3, 1.9];
            let std = [0.65, 0.55, 0.75];

            let (hv_ref, ehvi_ref) =
                reference_z_slab_hv_and_ehvi_3d(mean, std, &front, reference, senses);

            assert!(
                (hv_fast - hv_ref).abs() <= 1e-13 * hv_ref.abs().max(1.0),
                "P={p_count} hv_3d mismatch: {hv_fast} vs {hv_ref}"
            );
            assert!(
                (cache.hypervolume() - hv_ref).abs() <= 1e-13 * hv_ref.abs().max(1.0),
                "P={p_count} cache.hypervolume mismatch: {} vs {hv_ref}",
                cache.hypervolume()
            );

            let ev_val = cache.evaluate(mean, std).unwrap();
            let ev_grad = cache.evaluate_with_gradient(mean, std).unwrap();
            let ev_free = ehvi_3d(mean, std, &front, reference, senses).unwrap();

            assert!(
                (ev_val - ehvi_ref.value).abs() <= 1e-13 * ehvi_ref.value.abs().max(1.0),
                "P={p_count} Ehvi3dCache::evaluate mismatch: {ev_val} vs {}",
                ehvi_ref.value
            );
            assert!((ev_val - ev_grad.value).abs() <= 1e-14 * ev_val.abs().max(1.0));
            assert!((ev_free.value - ev_grad.value).abs() <= 1e-14 * ev_val.abs().max(1.0));

            for m in 0..3 {
                assert!(
                    (ev_grad.d_mean[m] - ehvi_ref.d_mean[m]).abs()
                        <= 1e-13 * ehvi_ref.d_mean[m].abs().max(1.0),
                    "P={p_count} d_mean[{m}] mismatch: {} vs {}",
                    ev_grad.d_mean[m],
                    ehvi_ref.d_mean[m]
                );
                assert!(
                    (ev_grad.d_std[m] - ehvi_ref.d_std[m]).abs()
                        <= 1e-13 * ehvi_ref.d_std[m].abs().max(1.0),
                    "P={p_count} d_std[{m}] mismatch: {} vs {}",
                    ev_grad.d_std[m],
                    ehvi_ref.d_std[m]
                );
            }
        }
    }

    // 2. 2D cache parity on P = 20..200.
    let senses_2d = [ObjectiveSense::Minimize, ObjectiveSense::Maximize];
    let ref_2d = [5.0, -0.5];

    for &p_count in &[20_usize, 100, 200] {
        let front_2d: Vec<[f64; 2]> = (0..p_count)
            .map(|_| [4.5 * next_f(), 4.5 * next_f()])
            .collect();
        let cache = Ehvi2dCache::new(&front_2d, ref_2d, senses_2d).unwrap();
        let hv_ref = hypervolume_2d(&front_2d, ref_2d, senses_2d).unwrap();
        assert!((cache.hypervolume() - hv_ref).abs() <= 1e-14 * hv_ref.abs().max(1.0));

        let mean = [1.8, 3.2];
        let std = [0.5, 0.7];
        let ev = cache.evaluate(mean, std).unwrap();
        let ev_g = cache.evaluate_with_gradient(mean, std).unwrap();
        let free = ehvi_2d(mean, std, &front_2d, ref_2d, senses_2d).unwrap();

        assert!((ev - free.value).abs() <= 1e-14 * free.value.abs().max(1.0));
        assert!((ev_g.value - free.value).abs() <= 1e-14 * free.value.abs().max(1.0));
        assert!((ev_g.d_mean[0] - free.d_mean[0]).abs() <= 1e-14);
        assert!((ev_g.d_mean[1] - free.d_mean[1]).abs() <= 1e-14);
        assert!((ev_g.d_std[0] - free.d_std[0]).abs() <= 1e-14);
        assert!((ev_g.d_std[1] - free.d_std[1]).abs() <= 1e-14);
    }

    // 3. Box-clipped qNEHVI exact parity vs combined-HV reference for q = 1, 2, 3, 5 (2D & 3D).
    let front_3d: Vec<[f64; 3]> = (0..25)
        .map(|_| [3.5 * next_f(), 3.5 * next_f(), 3.5 * next_f()])
        .collect();
    let ref_3d = [0.0, 0.0, 0.0];
    let senses_3d = [
        ObjectiveSense::Maximize,
        ObjectiveSense::Maximize,
        ObjectiveSense::Maximize,
    ];
    let cache_3d = Ehvi3dCache::new(&front_3d, ref_3d, senses_3d).unwrap();
    let base_hv_3d = hypervolume_3d(&front_3d, ref_3d, senses_3d).unwrap();

    for &q in &[1_usize, 2, 3, 5] {
        let means: Vec<[f64; 3]> = (0..q)
            .map(|b| {
                [
                    2.4 + 0.15 * (b as f64),
                    2.5 - 0.1 * (b as f64),
                    2.3 + 0.1 * (b as f64),
                ]
            })
            .collect();
        let stds: Vec<[f64; 3]> = vec![[0.6, 0.55, 0.5]; q];
        let n_samples = 64_usize;
        let seed = 1337_u64 + q as u64;

        let mut ws = QnehviWorkspace::new(3, q, n_samples, seed).unwrap();
        let q_ws = cache_3d
            .qnehvi_with_workspace(&means, &stds, &mut ws)
            .unwrap();
        let q_cached = cache_3d.qnehvi(&means, &stds, n_samples, seed).unwrap();

        let mean_refs: Vec<&[f64]> = means.iter().map(|m| m.as_slice()).collect();
        let std_refs: Vec<&[f64]> = stds.iter().map(|s| s.as_slice()).collect();
        let front_refs: Vec<&[f64]> = front_3d.iter().map(|p| p.as_slice()).collect();
        let q_free = qnehvi(
            &mean_refs,
            &std_refs,
            &front_refs,
            &ref_3d,
            &senses_3d,
            n_samples,
            seed,
        )
        .unwrap();

        // Direct unclipped reference using `hypervolume_3d(&combined) - base_hv` on exact same Sobol draws.
        let mut sobol = Sobol::with_scramble(q * 3, seed).unwrap();
        let mut u_buf = vec![0.0_f64; q * 3];
        let mut combined = Vec::with_capacity(front_3d.len() + q);
        let mut sum_ref = 0.0_f64;

        for _ in 0..n_samples {
            sobol.next_into(&mut u_buf).unwrap();
            combined.clear();
            combined.extend_from_slice(&front_3d);

            for b in 0..q {
                let z0 = normal_inv_cdf(u_buf[b * 3].clamp(1e-12, 1.0 - 1e-12));
                let z1 = normal_inv_cdf(u_buf[b * 3 + 1].clamp(1e-12, 1.0 - 1e-12));
                let z2 = normal_inv_cdf(u_buf[b * 3 + 2].clamp(1e-12, 1.0 - 1e-12));
                combined.push([
                    means[b][0] + stds[b][0] * z0,
                    means[b][1] + stds[b][1] * z1,
                    means[b][2] + stds[b][2] * z2,
                ]);
            }

            let hv = hypervolume_3d(&combined, ref_3d, senses_3d).unwrap();
            sum_ref += (hv - base_hv_3d).max(0.0);
        }

        let q_ref = sum_ref / (n_samples as f64);

        assert!(
            (q_ws - q_ref).abs() <= 1e-13 * q_ref.abs().max(1.0),
            "3D qNEHVI(q={q}) ws={q_ws} vs ref={q_ref}"
        );
        assert!((q_cached - q_ws).abs() <= 1e-15);
        assert!((q_free - q_ws).abs() <= 1e-15);
    }

    // 4. 2D box-clipped qNEHVI exact parity for q = 1, 2, 4.
    let front_2d: Vec<[f64; 2]> = (0..25).map(|_| [4.0 * next_f(), 4.0 * next_f()]).collect();
    let cache_2d = Ehvi2dCache::new(&front_2d, ref_2d, senses_2d).unwrap();
    let base_hv_2d = hypervolume_2d(&front_2d, ref_2d, senses_2d).unwrap();

    for &q in &[1_usize, 2, 4] {
        let means: Vec<[f64; 2]> = (0..q)
            .map(|b| [1.2 + 0.3 * (b as f64), 3.1 + 0.2 * (b as f64)])
            .collect();
        let stds: Vec<[f64; 2]> = vec![[0.5, 0.6]; q];
        let n_samples = 64_usize;
        let seed = 4242_u64 + q as u64;

        let mut ws = QnehviWorkspace::new(2, q, n_samples, seed).unwrap();
        let q_ws = cache_2d
            .qnehvi_with_workspace(&means, &stds, &mut ws)
            .unwrap();

        let mut sobol = Sobol::with_scramble(q * 2, seed).unwrap();
        let mut u_buf = vec![0.0_f64; q * 2];
        let mut combined = Vec::with_capacity(front_2d.len() + q);
        let mut sum_ref = 0.0_f64;

        for _ in 0..n_samples {
            sobol.next_into(&mut u_buf).unwrap();
            combined.clear();
            combined.extend_from_slice(&front_2d);

            for b in 0..q {
                let z0 = normal_inv_cdf(u_buf[b * 2].clamp(1e-12, 1.0 - 1e-12));
                let z1 = normal_inv_cdf(u_buf[b * 2 + 1].clamp(1e-12, 1.0 - 1e-12));
                combined.push([means[b][0] + stds[b][0] * z0, means[b][1] + stds[b][1] * z1]);
            }

            let hv = hypervolume_2d(&combined, ref_2d, senses_2d).unwrap();
            sum_ref += (hv - base_hv_2d).max(0.0);
        }

        let q_ref = sum_ref / (n_samples as f64);
        assert!(
            (q_ws - q_ref).abs() <= 1e-13 * q_ref.abs().max(1.0),
            "2D qNEHVI(q={q}) ws={q_ws} vs ref={q_ref}"
        );
    }
}

#[cfg(feature = "alloc")]
#[test]
fn ak_mcs_status_lazy_eff_matches_bruteforce_and_skips_under_echard_u() {
    use crate::qmc::splitmix64;

    let mut state = 0xDEAD_BEEF_9988_7766_u64;
    let mut next_f = || -> f64 {
        let bits = splitmix64(&mut state) >> 11;
        (bits as f64) * (1.0 / ((1_u64 << 53) as f64))
    };

    let n = 500_usize;
    let mut means = Vec::with_capacity(n);
    let mut stds = Vec::with_capacity(n);

    for i in 0..n {
        if i % 50 == 0 {
            // Exact boundary or zero-std edge cases.
            means.push(if i == 0 { 0.0 } else { 3.5 });
            stds.push(0.0);
        } else if i == 333 {
            // Moderate U with larger std — tests that max_eff is not solely at worst_index!
            means.push(1.2);
            stds.push(1.8);
        } else {
            means.push(-8.0 + 16.0 * next_f());
            stds.push(0.05 + 1.5 * next_f());
        }
    }

    let threshold = 0.0;
    let status = ak_mcs_status(&means, &stds, threshold, 2.0).unwrap();

    // Brute-force exact reference max_eff.
    let mut brute_max_eff = 0.0_f64;

    for (&mu, &sd) in means.iter().zip(stds.iter()) {
        if sd > 0.0 {
            let eff = bichon_eff_scaled(mu, sd, threshold, 2.0).unwrap().value;

            if eff > brute_max_eff {
                brute_max_eff = eff;
            }
        }
    }

    assert!(
        (status.max_eff - brute_max_eff).abs() <= 1e-14 * brute_max_eff.abs().max(1.0),
        "lazy max_eff {} vs brute-force {brute_max_eff}",
        status.max_eff
    );

    let status_u = ak_mcs_status_with_criterion(
        &means,
        &stds,
        threshold,
        2.0,
        ActiveLearningCriterion::EchardU,
    )
    .unwrap();
    assert_eq!(status_u.max_eff, 0.0);
    assert_eq!(status_u.min_u, status.min_u);
    assert_eq!(status_u.worst_index, status.worst_index);
    assert_eq!(status_u.failure_prob, status.failure_prob);
    assert_eq!(status_u.cov, status.cov);
    assert_eq!(status_u.converged_u, status.converged_u);

    let status_b = ak_mcs_status_with_criterion(
        &means,
        &stds,
        threshold,
        2.0,
        ActiveLearningCriterion::BichonEff { band_sigma: 1.5 },
    )
    .unwrap();
    let brute_15: f64 = means
        .iter()
        .zip(stds.iter())
        .filter(|(_, sd)| **sd > 0.0)
        .map(|(&mu, &sd)| bichon_eff_scaled(mu, sd, threshold, 1.5).unwrap().value)
        .fold(0.0_f64, f64::max);
    assert!((status_b.max_eff - brute_15).abs() <= 1e-14 * brute_15.abs().max(1.0));
}

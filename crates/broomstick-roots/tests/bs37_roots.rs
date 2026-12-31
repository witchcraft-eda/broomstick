//! BS37 exit-gate verification suite for `broomstick-roots`:
//! - All 6 Söderlind digital-filter `StepController` variants (`I`, `PI`,
//!   `PID`, `H211b`, `H312b`, `Gustafsson`) + `Custom`, smooth arctangent
//!   limiting, rejection recovery, and `alloc_count == 0`.
//! - `DeflatedNewton`: Sherman–Morrison step verification against numerical
//!   Jacobian of $G(x) = \eta(x) F(x)$ to `< 1e-12`, systematic discovery of
//!   all 3 DC operating points of a bistable cross-coupled latch and Schmitt
//!   trigger, plus zero-alloc warm workspace verification.

#![cfg(feature = "std")]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;

use broomstick_roots::{
    DeflatedNewton, DeflatedNewtonOptions, DeflatedNewtonWorkspace, StepController,
    StepControllerConfig, StepControllerKind, soderlind_smooth_limit,
};

struct CountingAlloc;

thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

#[inline]
fn record_alloc() {
    let _ = TRACKING.try_with(|tracking| {
        if tracking.get() {
            let _ = ALLOC_COUNT.try_with(|count| count.set(count.get() + 1));
        }
    });
}

// SAFETY: Delegates directly to `std::alloc::System` while tracking thread-local allocations.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_alloc();
        // SAFETY: Caller upholds `GlobalAlloc::alloc` preconditions.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record_alloc();
        // SAFETY: Caller upholds `GlobalAlloc::alloc_zeroed` preconditions.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record_alloc();
        // SAFETY: Caller upholds `GlobalAlloc::realloc` preconditions.
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Caller upholds `GlobalAlloc::dealloc` preconditions.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

struct TrackingGuard;

impl Drop for TrackingGuard {
    fn drop(&mut self) {
        TRACKING.with(|t| t.set(false));
    }
}

fn assert_zero_allocs<R>(label: &str, f: impl FnOnce() -> R) -> R {
    ALLOC_COUNT.with(|c| c.set(0));
    TRACKING.with(|t| t.set(true));
    let guard = TrackingGuard;
    let out = f();
    let count = ALLOC_COUNT.with(Cell::get);
    drop(guard);

    assert_eq!(
        count, 0,
        "warm loop `{label}` performed {count} unexpected heap allocation(s)"
    );

    out
}

// ============================================================================
// 1. Söderlind Digital-Filter Step Controllers
// ============================================================================

#[test]
fn step_controller_all_variants_exact_recurrences_and_steady_state() {
    let order = 4_usize;
    let k = (order + 1) as f64;
    let theta = 0.9_f64;
    let theta_k = theta.powf(k);

    let all_kinds = [
        StepControllerKind::I,
        StepControllerKind::PI,
        StepControllerKind::PID,
        StepControllerKind::H211b,
        StepControllerKind::H312b,
        StepControllerKind::Gustafsson,
        StepControllerKind::h211b_with_b(6.0),
        StepControllerKind::h312b_with_b(12.0),
    ];

    // 1. Every controller has exact steady-state fixed point r = 1 when err == theta^k.
    for kind in all_kinds {
        let cfg = StepControllerConfig::new(kind, order).with_safety(theta);
        let mut ctrl = StepController::new(cfg).unwrap();
        let mut h = 0.05_f64;

        for _ in 0..8 {
            let dec = ctrl.propose(h, theta_k, true).unwrap();
            assert!(dec.accepted);
            assert!(
                (dec.ratio - 1.0).abs() < 1e-13,
                "kind {kind:?} drifted from steady state: ratio={}",
                dec.ratio
            );
            h = dec.next_h;
        }
    }

    // 2. Exact closed-form verification of each multi-step recurrence on a 3-step sequence.
    let e0 = 0.4_f64;
    let e1 = 0.25_f64;
    let e2 = 0.5_f64;

    for kind in [
        StepControllerKind::I,
        StepControllerKind::PI,
        StepControllerKind::PID,
        StepControllerKind::H211b,
        StepControllerKind::H312b,
        StepControllerKind::Gustafsson,
    ] {
        let cfg = StepControllerConfig::new(kind, order)
            .with_safety(theta)
            .with_ratio_bounds(0.1, 10.0);
        let mut ctrl = StepController::new(cfg).unwrap();

        let h0 = 0.1;
        let d0 = ctrl.propose(h0, e0, true).unwrap();
        let h1 = d0.next_h;
        let d1 = ctrl.propose(h1, e1, true).unwrap();
        let h2 = d1.next_h;
        let d2 = ctrl.propose(h2, e2, true).unwrap();

        let (kb1, kb2, kb3, a2, a3) = kind.normalized_coeffs();
        let r1 = h1 / h0;
        let r2 = h2 / h1;
        let expected_r2 = (theta_k / e2).powf(kb1 / k)
            * (theta_k / e1).powf(kb2 / k)
            * (theta_k / e0).powf(kb3 / k)
            * r2.powf(-a2)
            * r1.powf(-a3);

        assert!(
            (d2.ratio - expected_r2).abs() < 1e-12,
            "kind {kind:?}: got ratio={}, expected={expected_r2}",
            d2.ratio
        );
    }

    // 3. Smooth limiter kappa: exact formula, unit slope at 1, smooth saturation.
    let kappa = 1.5_f64;
    assert!((soderlind_smooth_limit(1.0, kappa) - 1.0).abs() < 1e-15);

    let eps = 1e-7;
    let slope_at_1 = (soderlind_smooth_limit(1.0 + eps, kappa)
        - soderlind_smooth_limit(1.0 - eps, kappa))
        / (2.0 * eps);
    assert!((slope_at_1 - 1.0).abs() < 1e-10);

    let cfg_smooth = StepControllerConfig::new(StepControllerKind::I, order)
        .with_safety(theta)
        .with_smooth_limiter(kappa)
        .with_ratio_bounds(0.1, 10.0);
    let mut ctrl_smooth = StepController::new(cfg_smooth).unwrap();
    let d_tiny_err = ctrl_smooth.propose(0.1, 1e-12, true).unwrap();
    let expected_sat = 1.0 + kappa * (0.5 * std::f64::consts::PI);
    assert!(d_tiny_err.ratio < expected_sat && d_tiny_err.ratio > expected_sat - 0.05);

    // 4. Rejection recovery, streak counting, and anti-chatter post-rejection cap.
    let mut ctrl = StepController::new(
        StepControllerConfig::new(StepControllerKind::H211b, 3)
            .with_safety(0.9)
            .with_step_bounds(1e-6, 1.0),
    )
    .unwrap();

    let d_ok = ctrl.propose(0.1, 0.3, true).unwrap();
    assert!(d_ok.accepted);
    assert_eq!(ctrl.rejected_streak(), 0);

    // Error > 1.0 forces rejection even if caller passes `accepted = true`.
    let d_rej1 = ctrl.propose(d_ok.next_h, 4.0, true).unwrap();
    assert!(!d_rej1.accepted);
    assert!(d_rej1.next_h < d_ok.next_h);
    assert_eq!(ctrl.rejected_streak(), 1);

    // External failure (`accepted = false`) shrinks further and increments streak.
    let d_rej2 = ctrl.propose(d_rej1.next_h, 0.1, false).unwrap();
    assert!(!d_rej2.accepted);
    assert!(d_rej2.next_h <= 0.5 * d_rej1.next_h + 1e-15);
    assert_eq!(ctrl.rejected_streak(), 2);

    // First accepted step after rejection caps ratio <= 1.0 and clears streak.
    let d_rec1 = ctrl.propose(d_rej2.next_h, 0.05, true).unwrap();
    assert!(d_rec1.accepted);
    assert!(d_rec1.ratio <= 1.0 + 1e-15);
    assert_eq!(ctrl.rejected_streak(), 0);

    // Second accepted step resumes normal step-size growth.
    let d_rec2 = ctrl.propose(d_rec1.next_h, 0.05, true).unwrap();
    assert!(d_rec2.accepted);
    assert!(d_rec2.ratio > 1.0);

    // 5. H211b has an exact filter zero at q = -1, annihilating Nyquist alternating-error chatter!
    let mut c_i = StepController::new(StepControllerConfig::new(StepControllerKind::I, 3)).unwrap();
    let mut c_h =
        StepController::new(StepControllerConfig::new(StepControllerKind::H211b, 3)).unwrap();
    let mut hi = 0.05_f64;
    let mut hh = 0.05_f64;
    let mut var_i = 0.0_f64;
    let mut var_h = 0.0_f64;
    let eq_err = 0.9_f64.powi(4);

    for step in 0..40 {
        let factor = if step % 2 == 0 { 1.35 } else { 1.0 / 1.35 };
        let e = eq_err * factor;
        let di = c_i.propose(hi, e, true).unwrap();
        let dh = c_h.propose(hh, e, true).unwrap();

        if step >= 20 {
            var_i += di.ratio.ln().powi(2);
            var_h += dh.ratio.ln().powi(2);
        }

        hi = di.next_h;
        hh = dh.next_h;
    }

    assert!(
        var_h < 1e-6 * var_i,
        "H211b should annihilate alternating Nyquist chatter: var_h={var_h}, var_i={var_i}"
    );
}

// ============================================================================
// 2. DeflatedNewton: Sherman–Morrison Parity & 3-Equilibria Bistable Latch
// ============================================================================

#[test]
fn deflated_newton_sherman_morrison_matches_numerical_jacobian_to_1e12() {
    // 2D nonlinear system F(x, y) = [x^2 - y - 1, x + y^2 - 2].
    let eval_f = |x: &[f64], out: &mut [f64]| {
        out[0] = x[0] * x[0] - x[1] - 1.0;
        out[1] = x[0] + x[1] * x[1] - 2.0;
    };
    let eval_jac = |x: &[f64], j: &mut [f64]| {
        j[0] = 2.0 * x[0];
        j[1] = -1.0;
        j[2] = 1.0;
        j[3] = 2.0 * x[1];
    };

    let known = vec![vec![1.2, 0.44], vec![-0.8, 1.5]];
    let x = [0.35_f64, -0.45_f64];
    let power = 2.0_f64;
    let shift = 1.0_f64;

    // 1. Exact Sherman–Morrison deflated step from undeflated Newton step.
    let mut f = [0.0_f64; 2];
    let mut jac = [0.0_f64; 4];
    eval_f(&x, &mut f);
    eval_jac(&x, &mut jac);

    // Solve J * delta0 = -f for 2×2.
    let det = jac[0] * jac[3] - jac[1] * jac[2];
    let delta0 = [
        (-f[0] * jac[3] + f[1] * jac[1]) / det,
        (-jac[0] * f[1] + jac[2] * f[0]) / det,
    ];

    let mut w = [0.0_f64; 2];
    assert!(DeflatedNewton::deflation_log_grad_into(
        &x, &known, power, shift, &mut w
    ));

    let mut delta_sm = [0.0_f64; 2];
    let tau = DeflatedNewton::deflated_step_from_newton(&delta0, &w, &mut delta_sm).unwrap();
    assert!(tau.is_finite());

    // 2. Direct 4th-order Richardson-extrapolated numerical Jacobian of G(x) = eta(x) * F(x).
    let eval_g = |pt: &[f64]| -> [f64; 2] {
        let mut fv = [0.0_f64; 2];
        eval_f(pt, &mut fv);
        let eta = DeflatedNewton::deflation_factor(pt, &known, power, shift);
        [eta * fv[0], eta * fv[1]]
    };

    let g0 = eval_g(&x);
    let h1 = 8e-3_f64;
    let h2 = 0.5 * h1;
    let h3 = 0.25 * h1;
    let mut jg = [0.0_f64; 4];

    for col in 0..2 {
        let central = |h: f64| {
            let mut xp = x;
            let mut xm = x;
            xp[col] += h;
            xm[col] -= h;
            let gp = eval_g(&xp);
            let gm = eval_g(&xm);
            [(gp[0] - gm[0]) / (2.0 * h), (gp[1] - gm[1]) / (2.0 * h)]
        };

        let d1 = central(h1);
        let d2 = central(h2);
        let d3 = central(h3);

        // 6th-order Neville/Richardson extrapolation eliminates O(h^2) and O(h^4) terms.
        let r12 = [(4.0 * d2[0] - d1[0]) / 3.0, (4.0 * d2[1] - d1[1]) / 3.0];
        let r23 = [(4.0 * d3[0] - d2[0]) / 3.0, (4.0 * d3[1] - d2[1]) / 3.0];

        jg[col] = (16.0 * r23[0] - r12[0]) / 15.0;
        jg[2 + col] = (16.0 * r23[1] - r12[1]) / 15.0;
    }

    let det_g = jg[0] * jg[3] - jg[1] * jg[2];
    let delta_num = [
        (-g0[0] * jg[3] + g0[1] * jg[1]) / det_g,
        (-jg[0] * g0[1] + jg[2] * g0[0]) / det_g,
    ];

    let err = (delta_sm[0] - delta_num[0]).hypot(delta_sm[1] - delta_num[1]);
    assert!(
        err < 1e-12,
        "Sherman–Morrison deflated step vs numerical J_G mismatch: err={err}, sm={delta_sm:?}, num={delta_num:?}"
    );

    // Also verify analytical J_G * delta_sm == -G(x) to < 1e-14!
    let eta = DeflatedNewton::deflation_factor(&x, &known, power, shift);
    let mut jg_exact = [0.0_f64; 4];

    for i in 0..2 {
        for j in 0..2 {
            jg_exact[i * 2 + j] = eta * (jac[i * 2 + j] + f[i] * w[j]);
        }
    }

    let res0 = jg_exact[0] * delta_sm[0] + jg_exact[1] * delta_sm[1] + g0[0];
    let res1 = jg_exact[2] * delta_sm[0] + jg_exact[3] * delta_sm[1] + g0[1];
    assert!(
        res0.hypot(res1) < 1e-14,
        "exact Sherman–Morrison identity failed: res=({res0}, {res1})"
    );
}

#[test]
fn deflated_newton_discovers_all_3_dc_equilibria_of_bistable_latch_and_schmitt_trigger() {
    // 1. Cross-coupled CMOS bistable latch:
    //    F_0(v1, v2) = v1 + tanh(g * v2) = 0
    //    F_1(v1, v2) = v2 + tanh(g * v1) = 0, with gain g = 2.5.
    //    Exact 3 DC equilibria: (0, 0), (+v*, -v*), (-v*, +v*) where v* ≈ 0.986614298.
    let gain = 2.5_f64;
    let latch_f = |v: &[f64], out: &mut [f64]| {
        out[0] = v[0] + (gain * v[1]).tanh();
        out[1] = v[1] + (gain * v[0]).tanh();
    };
    let latch_j = |v: &[f64], j: &mut [f64]| {
        let t1 = (gain * v[1]).tanh();
        let t0 = (gain * v[0]).tanh();
        j[0] = 1.0;
        j[1] = gain * (1.0 - t1 * t1);
        j[2] = gain * (1.0 - t0 * t0);
        j[3] = 1.0;
    };

    let opts = DeflatedNewtonOptions::default()
        .with_power(2.0)
        .with_shift(1.0)
        .with_tol(1e-12)
        .with_max_iterations(150)
        .with_max_step_norm(2.0);

    // Discover all 3 equilibria systematically!
    let seeds: [&[f64]; 3] = [&[0.2, -0.15], &[-0.3, 0.25], &[0.05, 0.05]];
    let roots = DeflatedNewton::discover_roots(&seeds, 5, latch_f, latch_j, opts).unwrap();

    assert_eq!(
        roots.len(),
        3,
        "expected all 3 DC equilibria of bistable latch, found {roots:?}"
    );

    let mut has_zero = false;
    let mut has_pos_neg = false;
    let mut has_neg_pos = false;

    for r in &roots {
        let mut fv = [0.0_f64; 2];
        latch_f(r, &mut fv);
        assert!(
            fv[0].hypot(fv[1]) < 1e-11,
            "root residual too large: {fv:?}"
        );

        if r[0].abs() < 1e-6 && r[1].abs() < 1e-6 {
            has_zero = true;
        } else if r[0] > 0.9 && r[1] < -0.9 {
            has_pos_neg = true;
        } else if r[0] < -0.9 && r[1] > 0.9 {
            has_neg_pos = true;
        }
    }

    assert!(has_zero && has_pos_neg && has_neg_pos);

    // 2. Cubic Schmitt trigger / bistable potential: x^3 - 3x = 0 (roots -sqrt(3), 0, +sqrt(3))
    //    found via `solve_fd` from a SINGLE seed!
    let cubic_f = |x: &[f64], out: &mut [f64]| {
        out[0] = x[0] * x[0] * x[0] - 3.0 * x[0];
    };
    let mut found = Vec::new();
    let fd_opts = DeflatedNewtonOptions::default()
        .with_tol(1e-12)
        .with_max_iterations(100);

    for _ in 0..3 {
        let (root, rep) = DeflatedNewton::solve_fd(&[0.7], &found, cubic_f, fd_opts).unwrap();
        assert!(
            rep.converged,
            "failed to find cubic root #{}",
            found.len() + 1
        );
        found.push(root);
    }

    found.sort_by(|a, b| a[0].total_cmp(&b[0]));
    let s3 = 3.0_f64.sqrt();
    assert!((found[0][0] + s3).abs() < 1e-11);
    assert!(found[1][0].abs() < 1e-11);
    assert!((found[2][0] - s3).abs() < 1e-11);
}

// ============================================================================
// 3. Zero-Alloc Verification for StepController & DeflatedNewtonWorkspace
// ============================================================================

#[test]
fn step_controller_and_deflated_newton_workspace_allocate_zero_bytes() {
    let mut controllers = [
        StepController::new(StepControllerConfig::new(StepControllerKind::I, 4)).unwrap(),
        StepController::new(StepControllerConfig::new(StepControllerKind::PI, 4)).unwrap(),
        StepController::new(StepControllerConfig::new(StepControllerKind::PID, 4)).unwrap(),
        StepController::new(
            StepControllerConfig::new(StepControllerKind::H211b, 4).with_smooth_limiter(1.0),
        )
        .unwrap(),
        StepController::new(
            StepControllerConfig::new(StepControllerKind::H312b, 4).with_smooth_limiter(1.5),
        )
        .unwrap(),
        StepController::new(StepControllerConfig::new(StepControllerKind::Gustafsson, 4)).unwrap(),
    ];

    assert_zero_allocs("StepController all 6 variants warm loop", || {
        for ctrl in &mut controllers {
            let mut h = 0.01_f64;

            for step in 0..64 {
                let err = if step == 17 {
                    2.5
                } else {
                    0.35 + 0.05 * ((step % 5) as f64)
                };
                let dec = ctrl.propose(h, err, step != 29).unwrap();
                black_box(dec);
                h = dec.next_h;
            }

            ctrl.reset();
        }
    });

    // DeflatedNewton warm workspace solve with known deflated root.
    let mut ws = DeflatedNewtonWorkspace::new(2).unwrap();
    let known = [[0.0_f64, 0.0_f64]];
    let gain = 2.5_f64;
    let opts = DeflatedNewtonOptions::default()
        .with_tol(1e-11)
        .with_max_step_norm(2.0);

    assert_zero_allocs("DeflatedNewton::solve_with_workspace warm loop", || {
        for _ in 0..16 {
            let mut x = [0.25_f64, -0.20_f64];
            let rep = DeflatedNewton::solve_with_workspace(
                &mut ws,
                &mut x,
                &known,
                |v, out| {
                    out[0] = v[0] + (gain * v[1]).tanh();
                    out[1] = v[1] + (gain * v[0]).tanh();
                },
                |v, j| {
                    let t1 = (gain * v[1]).tanh();
                    let t0 = (gain * v[0]).tanh();
                    j[0] = 1.0;
                    j[1] = gain * (1.0 - t1 * t1);
                    j[2] = gain * (1.0 - t0 * t0);
                    j[3] = 1.0;
                },
                opts,
            )
            .unwrap();
            assert!(rep.converged);
            assert!(x[0] > 0.9 && x[1] < -0.9);
            black_box((x, rep));
        }
    });
}

#[test]
fn step_controller_spice_tran_hooks_and_zero_allocs() {
    use broomstick_roots::Error;

    // 1. hold_band keeps dt constant when raw ratio lies inside [lo, hi], preserving cached LU.
    let cfg_hold = StepControllerConfig::new(StepControllerKind::I, 1)
        .with_safety(0.9)
        .with_hold_band(0.90, 1.25);
    let mut ctrl_hold = StepController::new(cfg_hold).unwrap();

    // Order 1 => k = 2. For err = 0.65: raw_ratio = 0.9 / sqrt(0.65) ≈ 1.116 ∈ [0.90, 1.25] => held at 1.0!
    let d_held = ctrl_hold.propose(1e-6, 0.65, true).unwrap();
    assert!(d_held.accepted);
    assert_eq!(d_held.next_h, 1e-6);
    assert_eq!(d_held.ratio, 1.0);

    // For err = 0.30: raw_ratio = 0.9 / sqrt(0.30) ≈ 1.643 > 1.25 => grows normally!
    let d_grow = ctrl_hold.propose(1e-6, 0.30, true).unwrap();
    assert!(d_grow.ratio > 1.5);

    // 2. accept_tol hysteresis (e.g. SPICE3 CKTtrunc 1.35).
    let cfg_hyst = StepControllerConfig::new(StepControllerKind::I, 2).with_accept_tol(1.35);
    let mut ctrl_hyst = StepController::new(cfg_hyst).unwrap();
    let d_acc = ctrl_hyst.propose(1e-5, 1.25, true).unwrap();
    assert!(d_acc.accepted);
    let d_rej = ctrl_hyst.propose(1e-5, 1.40, true).unwrap();
    assert!(!d_rej.accepted);
    assert!(d_rej.next_h < 1e-5);

    // 3. snap_to_h_max snaps cleanly to h_max when proposed >= 0.90 * h_max && err_norm <= 0.45.
    let cfg_snap = StepControllerConfig::new(StepControllerKind::I, 1)
        .with_safety(0.9)
        .with_step_bounds(1e-12, 1.0)
        .with_snap_to_h_max(0.90, 0.45);
    let mut ctrl_snap = StepController::new(cfg_snap).unwrap();

    // h = 0.65, err = 0.40 => raw_ratio = 0.9 / sqrt(0.40) ≈ 1.423 => proposed = 0.925 >= 0.90 => snaps to 1.0!
    let d_snapped = ctrl_snap.propose(0.65, 0.40, true).unwrap();
    assert_eq!(d_snapped.next_h, 1.0);

    // Same proposed >= 0.90, but err = 0.60 > 0.45 => must NOT snap to 1.0!
    ctrl_snap.reset();
    let d_no_snap = ctrl_snap.propose(0.80, 0.60, true).unwrap();
    assert!(d_no_snap.next_h > 0.90 && d_no_snap.next_h < 1.0);

    // 4. post_reject_max_ratio allows configurable growth ceiling (e.g. 1.15) after rejection.
    let cfg_pr = StepControllerConfig::new(StepControllerKind::I, 2)
        .with_safety(0.9)
        .with_post_reject_max_ratio(1.15);
    let mut ctrl_pr = StepController::new(cfg_pr).unwrap();
    let d_r = ctrl_pr.propose(1.0, 2.0, true).unwrap();
    assert!(!d_r.accepted);

    let d_after = ctrl_pr.propose(d_r.next_h, 0.01, true).unwrap();
    assert!(d_after.accepted);
    assert!((d_after.ratio - 1.15).abs() < 1e-13);

    // 5. proactive_shrink_guard blocks PI derivative-term shrink when err_norm < guard.
    let cfg_pi_raw = StepControllerConfig::new(StepControllerKind::PI, 2).with_safety(0.9);
    let cfg_pi_guard = cfg_pi_raw.with_proactive_shrink_guard(0.5);
    let mut pi_raw = StepController::new(cfg_pi_raw).unwrap();
    let mut pi_guard = StepController::new(cfg_pi_guard).unwrap();

    // First step tiny error e0 = 1e-4, second step modest error e1 = 0.25 (< 0.5).
    let _ = pi_raw.propose(0.1, 1e-4, true).unwrap();
    let _ = pi_guard.propose(0.1, 1e-4, true).unwrap();
    let d_pi_raw = pi_raw.propose(0.2, 0.25, true).unwrap();
    let d_pi_guard = pi_guard.propose(0.2, 0.25, true).unwrap();

    assert!(
        d_pi_raw.ratio < 1.0,
        "expected unguarded PI derivative term to shrink: ratio={}",
        d_pi_raw.ratio
    );
    assert_eq!(d_pi_guard.ratio, 1.0);

    // When err_norm >= guard (0.8 >= 0.5), shrink is NOT blocked.
    let _ = pi_guard.propose(0.2, 1e-4, true).unwrap();
    let d_pi_allow_shrink = pi_guard.propose(0.2, 0.8, true).unwrap();
    assert!(d_pi_allow_shrink.ratio < 1.0);

    // 6. Dynamic set_order, propose_with_order, and set_step_bounds.
    let mut ctrl_dyn =
        StepController::new(StepControllerConfig::new(StepControllerKind::I, 2).with_safety(0.9))
            .unwrap();
    assert_eq!(ctrl_dyn.set_order(0), Err(Error::InvalidTolerance));
    assert_eq!(
        ctrl_dyn.propose_with_order(0.1, 0.25, 0, true),
        Err(Error::InvalidTolerance)
    );

    // Per-step order=1 override does NOT mutate config().order (stays 2).
    let d_ord1 = ctrl_dyn.propose_with_order(0.1, 0.25, 1, true).unwrap();
    assert_eq!(ctrl_dyn.config().order, 2);
    let expected_r_ord1 = (0.9_f64.powi(2) / 0.25).powf(0.5);
    assert!((d_ord1.ratio - expected_r_ord1).abs() < 1e-13);

    // Permanent set_order(1) updates config().order.
    ctrl_dyn.set_order(1).unwrap();
    assert_eq!(ctrl_dyn.config().order, 1);
    let d_ord1_perm = ctrl_dyn.propose(0.1, 0.25, true).unwrap();
    assert!((d_ord1_perm.ratio - expected_r_ord1).abs() < 1e-13);

    // Dynamic set_step_bounds (Verilog-A $bound_step).
    assert_eq!(
        ctrl_dyn.set_step_bounds(1.0, 0.5),
        Err(Error::InvalidTolerance)
    );
    ctrl_dyn.set_step_bounds(1e-9, 0.12).unwrap();
    let d_bounded = ctrl_dyn.propose(0.1, 0.01, true).unwrap();
    assert_eq!(d_bounded.next_h, 0.12);

    // 7. propose_truncated preserves nominal prev_accepted_h so breakpoint slivers never corrupt H211b/Gustafsson!
    let cfg_bp = StepControllerConfig::new(StepControllerKind::H211b, 2)
        .with_safety(0.9)
        .with_ratio_bounds(0.1, 10.0);
    let mut ctrl_bp = StepController::new(cfg_bp).unwrap();
    let mut ctrl_ref = StepController::new(cfg_bp).unwrap();

    // Step 0: normal step h = 1.0, err = 0.5.
    let _ = ctrl_bp.propose(1.0, 0.5, true).unwrap();
    let _ = ctrl_ref.propose(1.0, 0.5, true).unwrap();

    // Step 1: breakpoint truncates h_nominal = 1.0 down to h_actual = 1e-4, with same error 0.5.
    let d_trunc = ctrl_bp.propose_truncated(1e-4, 1.0, 0.5, true).unwrap();
    let _ = ctrl_ref.propose(1.0, 0.5, true).unwrap();

    assert!(d_trunc.accepted);
    assert_eq!(ctrl_bp.prev_accepted_h(), Some(1.0));
    assert_eq!(ctrl_bp.prev_ratio(), Some(1.0));

    // Step 2: resume normal step h = 1.0 -> must match uninterrupted ctrl_ref identically!
    let d_after_bp = ctrl_bp.propose(1.0, 0.4, true).unwrap();
    let d_ref = ctrl_ref.propose(1.0, 0.4, true).unwrap();
    assert!(
        (d_after_bp.ratio - d_ref.ratio).abs() < 1e-14,
        "breakpoint corrupted next ratio: got={} ref={}",
        d_after_bp.ratio,
        d_ref.ratio
    );

    // Rejection on truncated step shrinks h_actual and does NOT overwrite prev_accepted_h.
    let d_trunc_rej = ctrl_bp.propose_truncated(1e-4, 1.0, 4.0, true).unwrap();
    assert!(!d_trunc_rej.accepted);
    assert!(d_trunc_rej.next_h < 1e-4);
    assert_eq!(ctrl_bp.prev_accepted_h(), Some(1.0));

    // 8. Config validation rejects malformed SPICE hook parameters.
    assert_eq!(
        StepController::new(StepControllerConfig::default().with_hold_band(1.1, 1.3)),
        Err(Error::InvalidTolerance)
    );
    assert_eq!(
        StepController::new(StepControllerConfig::default().with_accept_tol(0.0)),
        Err(Error::InvalidTolerance)
    );
    assert_eq!(
        StepController::new(StepControllerConfig::default().with_snap_to_h_max(1.2, 0.4)),
        Err(Error::InvalidTolerance)
    );
    assert_eq!(
        StepController::new(StepControllerConfig::default().with_post_reject_max_ratio(0.0)),
        Err(Error::InvalidTolerance)
    );
    assert_eq!(
        StepController::new(StepControllerConfig::default().with_proactive_shrink_guard(-0.1)),
        Err(Error::InvalidTolerance)
    );

    // 9. Copy semantics + zero heap allocations across every new hook!
    let mut ctrl_copy = StepController::new(
        StepControllerConfig::new(StepControllerKind::PI, 2)
            .with_hold_band(0.9, 1.2)
            .with_accept_tol(1.35)
            .with_snap_to_h_max(0.9, 0.45)
            .with_post_reject_max_ratio(1.15)
            .with_proactive_shrink_guard(0.5)
            .with_step_bounds(1e-12, 1.0),
    )
    .unwrap();
    let _copied: StepController = ctrl_copy;

    assert_zero_allocs("StepController SPICE .tran hooks warm loop", || {
        let mut h = 0.05_f64;

        for i in 0..40 {
            ctrl_copy.set_order((i % 2) + 1).unwrap();
            ctrl_copy.set_step_bounds(1e-12, 1.0).unwrap();

            let dec = if i % 7 == 0 {
                ctrl_copy.propose_truncated(0.1 * h, h, 0.2, true).unwrap()
            } else {
                ctrl_copy
                    .propose_with_order(h, 0.25 + 0.3 * ((i % 4) as f64), (i % 3) + 1, true)
                    .unwrap()
            };

            black_box(dec);
            h = dec.next_h;
        }
    });
}

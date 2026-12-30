//! Integration tests for BS31: Composable forward-over-reverse HVP (`hvp_into`),
//! Griewank–Walther `RevolveSchedule` / `OnlineRevolve` discrete ODE adjoints,
//! and SIMD-batched `DualBatch<F, W>` sparse Jacobians with zero warm allocations.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use broomstick_core::Elementary;
use broomstick_differentiation::{
    Dual, DualBatch, HvpWorkspace, OnlineForwardAction, OnlineRevolve, RevVar, ReverseTape,
    RevolveAction, RevolveSchedule, SparseJacobianWorkspace, SparsityPattern, TapeNode,
    color_hessian_symmetric, color_jacobian_columns, hvp_and_grad_into, hvp_into, hvp_with_scratch,
    revolve_max_steps, revolve_min_advances, revolve_min_reps,
    sparse_hessian_from_gradient_batched_into, sparse_hessian_from_gradient_into,
    sparse_jacobian_forward_batched_into, sparse_jacobian_forward_into,
};

struct CountingAlloc;

thread_local! {
    static THREAD_ALLOCS: Cell<usize> = const { Cell::new(0) };
}

// SAFETY: delegates directly to `System` allocator while counting allocations
// on the current thread so parallel test threads do not interfere.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = THREAD_ALLOCS.try_with(|c| c.set(c.get() + 1));
        // SAFETY: forwards to global `System` allocator with identical layout.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: forwards to global `System` allocator with identical pointer/layout.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = THREAD_ALLOCS.try_with(|c| c.set(c.get() + 1));
        // SAFETY: forwards to global `System` allocator.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn alloc_count() -> usize {
    THREAD_ALLOCS.with(Cell::get)
}

fn rosenbrock_tape<'t, 'a>(
    tape: &'t ReverseTape<'a, Dual<f64>>,
    x: &[RevVar<'t, 'a, Dual<f64>>],
) -> RevVar<'t, 'a, Dual<f64>> {
    let mut sum = tape.constant(Dual::constant(0.0));

    for i in 0..(x.len() - 1) {
        let d = x[i + 1] - x[i] * x[i];
        let o = 1.0 - x[i];
        sum += d * d * 100.0 + o * o;
    }

    sum
}

fn rosenbrock_analytic_grad_and_hvp(x: &[f64], v: &[f64]) -> (f64, Vec<f64>, Vec<f64>) {
    let n = x.len();
    let mut val = 0.0;
    let mut grad = vec![0.0; n];
    let mut hvp = vec![0.0; n];

    for i in 0..(n - 1) {
        let xi = x[i];
        let xip1 = x[i + 1];
        let d = xip1 - xi * xi;
        let o = 1.0 - xi;

        val += 100.0 * d * d + o * o;
        grad[i] += -400.0 * xi * d - 2.0 * o;
        grad[i + 1] += 200.0 * d;

        let h_ii = 1200.0 * xi * xi - 400.0 * xip1 + 2.0;
        let h_ij = -400.0 * xi;
        let h_jj = 200.0;

        hvp[i] += h_ii * v[i] + h_ij * v[i + 1];
        hvp[i + 1] += h_ij * v[i] + h_jj * v[i + 1];
    }

    (val, grad, hvp)
}

#[test]
fn hvp_rosenbrock_analytic_parity_and_zero_warm_allocs() {
    let n = 64_usize;
    let x: Vec<f64> = (0..n).map(|i| -0.6 + 0.03 * (i as f64)).collect();
    let v: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.37 + 0.1).sin()).collect();

    let (exact_val, exact_grad, exact_hvp) = rosenbrock_analytic_grad_and_hvp(&x, &v);
    let exact_dir: f64 = exact_grad.iter().zip(&v).map(|(g, vi)| g * vi).sum();

    let mut ws = HvpWorkspace::<f64>::with_capacity(n * 32);
    let mut grad = vec![0.0_f64; n];
    let mut hvp = vec![0.0_f64; n];

    // Warm-up call.
    let (val, dir) =
        hvp_and_grad_into(&mut ws, &x, &v, rosenbrock_tape, &mut grad, &mut hvp).unwrap();

    assert!((val - exact_val).abs() <= 1e-12 * exact_val.abs().max(1.0));
    assert!((dir - exact_dir).abs() <= 1e-12 * exact_dir.abs().max(1.0));

    for i in 0..n {
        assert!(
            (grad[i] - exact_grad[i]).abs() <= 1e-12 * exact_grad[i].abs().max(1.0),
            "grad[{i}] mismatch: {} vs {}",
            grad[i],
            exact_grad[i]
        );
        assert!(
            (hvp[i] - exact_hvp[i]).abs() <= 1e-12 * exact_hvp[i].abs().max(1.0),
            "hvp[{i}] mismatch: {} vs {}",
            hvp[i],
            exact_hvp[i]
        );
    }

    // Verify strictly zero heap allocations on warm `hvp_into` and `hvp_and_grad_into`.
    let before = alloc_count();

    for _ in 0..10 {
        let f_val = hvp_into(&mut ws, &x, &v, rosenbrock_tape, &mut hvp).unwrap();
        assert!((f_val - exact_val).abs() <= 1e-12 * exact_val.abs().max(1.0));
    }

    let after_hvp = alloc_count();
    assert_eq!(after_hvp - before, 0, "warm hvp_into must allocate 0 times");

    for _ in 0..10 {
        let _ = hvp_and_grad_into(&mut ws, &x, &v, rosenbrock_tape, &mut grad, &mut hvp).unwrap();
    }

    assert_eq!(
        alloc_count() - after_hvp,
        0,
        "warm hvp_and_grad_into must allocate 0 times"
    );
}

#[test]
fn hvp_session_large_dim_zero_warm_allocs_and_scratch_no_std_path() {
    // 1. HvpSession guarantees zero warm allocations even past stack tier (n = 1500 > 1024).
    let n = 1500_usize;
    let x: Vec<f64> = (0..n).map(|i| 0.25 + 1e-3 * (i as f64)).collect();
    let v: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.13).cos()).collect();
    let (_, _, exact_hvp) = rosenbrock_analytic_grad_and_hvp(&x, &v);

    let mut ws = HvpWorkspace::<f64>::with_capacity(n * 24);
    let mut session = ws.session(n);
    let mut hvp = vec![0.0_f64; n];

    session.hvp_into(&x, &v, rosenbrock_tape, &mut hvp).unwrap();

    let before = alloc_count();

    for _ in 0..5 {
        session.hvp_into(&x, &v, rosenbrock_tape, &mut hvp).unwrap();
    }

    assert_eq!(
        alloc_count() - before,
        0,
        "warm HvpSession::hvp_into at n=1500 must allocate 0 times"
    );

    for i in 0..n {
        assert!((hvp[i] - exact_hvp[i]).abs() <= 1e-11 * exact_hvp[i].abs().max(1.0));
    }

    // 2. Pure stack-scratch `hvp_with_scratch` performs zero heap allocations from cold start.
    let xs = [0.7_f64, -0.4, 1.3, 0.9];
    let vs = [1.2_f64, -0.5, 0.8, -1.1];
    let mut nodes = [TapeNode::<Dual<f64>>::empty(); 128];
    let mut adjoints = [Dual::<f64>::new(0.0, 0.0); 128];
    let mut scratch_hvp = [0.0_f64; 4];

    let before_scratch = alloc_count();
    let _ = hvp_with_scratch(
        &mut nodes,
        &mut adjoints,
        &xs,
        &vs,
        rosenbrock_tape,
        &mut scratch_hvp,
    )
    .unwrap();
    assert_eq!(alloc_count() - before_scratch, 0);

    let (_, _, exact_small) = rosenbrock_analytic_grad_and_hvp(&xs, &vs);

    for i in 0..4 {
        assert!((scratch_hvp[i] - exact_small[i]).abs() <= 1e-12 * exact_small[i].abs().max(1.0));
    }
}

#[test]
fn hvp_nonlinear_elementary_and_special_ops_match_central_fd_gradient() {
    fn eval_generic<'t, 'a, S>(
        _tape: &'t ReverseTape<'a, S>,
        x: &[RevVar<'t, 'a, S>],
    ) -> RevVar<'t, 'a, S>
    where
        S: broomstick_differentiation::TapeScalar<Real = f64>,
    {
        let a = x[0];
        let b = x[1];
        let c = x[2];
        let d = x[3];

        let t1 = (a * b).sin() * c.exp();
        let t2 = (b * b + d * d + S::from_real(1.0)).ln();
        let t3 = a.atan2(c) + b.hypot(d).sqrt();
        let t4 = (c + S::from_real(2.0)).pow_var(d * S::from_real(0.5)) + a.tanh() * d.erf();
        let t5 = b.erfc() * c.cos() + (a * a + S::from_real(1.5)).asinh();

        t1 + t2 + t3 + t4 + t5
    }

    let x = [0.65_f64, -0.45, 0.85, 1.15];
    let v = [0.4_f64, -0.7, 0.9, -0.3];

    let mut ws = HvpWorkspace::<f64>::with_capacity(256);
    let mut hvp = [0.0_f64; 4];
    let mut grad = [0.0_f64; 4];
    hvp_and_grad_into(&mut ws, &x, &v, eval_generic, &mut grad, &mut hvp).unwrap();

    // Central finite difference of exact reverse-mode gradient:
    // H(x) v ≈ (∇f(x + h v) - ∇f(x - h v)) / (2 h).
    let h = 1e-6_f64;
    let mut grad_p = [0.0_f64; 4];
    let mut grad_m = [0.0_f64; 4];
    let xp: [f64; 4] = core::array::from_fn(|i| x[i] + h * v[i]);
    let xm: [f64; 4] = core::array::from_fn(|i| x[i] - h * v[i]);

    let tape = ReverseTape::<f64>::with_capacity(256);
    let mut adj = Vec::with_capacity(256);

    {
        tape.reset();
        let vars: Vec<_> = xp.iter().map(|&xi| tape.var(xi)).collect();
        let out = eval_generic(&tape, &vars);
        tape.gradient_into(&vars, out, &mut adj, &mut grad_p)
            .unwrap();
    }

    {
        tape.reset();
        let vars: Vec<_> = xm.iter().map(|&xi| tape.var(xi)).collect();
        let out = eval_generic(&tape, &vars);
        tape.gradient_into(&vars, out, &mut adj, &mut grad_m)
            .unwrap();
    }

    for i in 0..4 {
        let fd = (grad_p[i] - grad_m[i]) / (2.0 * h);
        assert!(
            (hvp[i] - fd).abs() < 1e-9,
            "component {i}: exact hvp={}, fd={fd}",
            hvp[i]
        );
    }

    // Also verify symmetry v^T H w == w^T H v to < 1e-13!
    let w = [-0.8_f64, 0.25, 0.55, 0.65];
    let mut hvp_w = [0.0_f64; 4];
    hvp_into(&mut ws, &x, &w, eval_generic, &mut hvp_w).unwrap();

    let lhs: f64 = w.iter().zip(&hvp).map(|(wi, hi)| wi * hi).sum();
    let rhs: f64 = v.iter().zip(&hvp_w).map(|(vi, hi)| vi * hi).sum();

    assert!(
        (lhs - rhs).abs() < 1e-13,
        "Hessian symmetry mismatch: {lhs} vs {rhs}"
    );
}

const ODE_STEPS: usize = 200;
const ODE_SNAPS: usize = 6;
const ODE_DT: f64 = 0.02;

fn ode_rhs_scalar(y: [f64; 3], p: [f64; 2]) -> [f64; 3] {
    [
        p[0] * y[1] - 0.3 * y[0] * y[2],
        -y[0] - p[1] * y[1].tanh() + 0.2 * y[2].sin(),
        0.5 * y[0] * y[1] - 0.4 * y[2],
    ]
}

fn ode_step_scalar(y: [f64; 3], p: [f64; 2]) -> [f64; 3] {
    let k1 = ode_rhs_scalar(y, p);
    let mid = [
        y[0] + 0.5 * ODE_DT * k1[0],
        y[1] + 0.5 * ODE_DT * k1[1],
        y[2] + 0.5 * ODE_DT * k1[2],
    ];
    let k2 = ode_rhs_scalar(mid, p);

    [
        y[0] + ODE_DT * k2[0],
        y[1] + ODE_DT * k2[1],
        y[2] + ODE_DT * k2[2],
    ]
}

fn ode_rhs_tape<'t, 'a>(
    y: [RevVar<'t, 'a, f64>; 3],
    p: [RevVar<'t, 'a, f64>; 2],
) -> [RevVar<'t, 'a, f64>; 3] {
    [
        p[0] * y[1] - y[0] * y[2] * 0.3,
        -y[0] - p[1] * y[1].tanh() + y[2].sin() * 0.2,
        y[0] * y[1] * 0.5 - y[2] * 0.4,
    ]
}

fn ode_step_tape<'t, 'a>(
    y: [RevVar<'t, 'a, f64>; 3],
    p: [RevVar<'t, 'a, f64>; 2],
) -> [RevVar<'t, 'a, f64>; 3] {
    let k1 = ode_rhs_tape(y, p);
    let mid = [
        y[0] + k1[0] * (0.5 * ODE_DT),
        y[1] + k1[1] * (0.5 * ODE_DT),
        y[2] + k1[2] * (0.5 * ODE_DT),
    ];
    let k2 = ode_rhs_tape(mid, p);

    [
        y[0] + k2[0] * ODE_DT,
        y[1] + k2[1] * ODE_DT,
        y[2] + k2[2] * ODE_DT,
    ]
}

fn ode_loss_grad_final(y: [f64; 3]) -> [f64; 3] {
    let c = (y[0] * y[2]).cos();
    [y[0] + c * y[2], 2.0 * y[1], 3.0 * y[2] + c * y[0]]
}

fn stencil_8_eval<T: Elementary<Real = f64>>(x: &[T], out: &mut [T]) {
    let n = x.len();

    for (i, dst) in out.iter_mut().enumerate().take(n) {
        let lo = i.saturating_sub(3);
        let hi = (i + 4).min(n - 1);
        let mut acc = T::ZERO;

        for (offset, &xj) in x[lo..=hi].iter().enumerate() {
            let w = 0.15 * (offset as f64 + 1.0);
            let term = (xj * T::from_real(w)).sin() + (xj * xj + T::from_real(1.0)).sqrt().ln();
            acc += term / (T::from_real(2.0) + xj.tanh());
        }

        *dst = acc;
    }
}

fn chained_grad_eval<T: Elementary<Real = f64>>(x: &[T], g: &mut [T]) {
    for slot in g.iter_mut() {
        *slot = T::ZERO;
    }

    for i in 0..(x.len() - 1) {
        let t = x[i + 1] - x[i] * x[i];
        g[i] -= t * x[i] * T::from_real(4.0);
        g[i + 1] += t * T::from_real(2.0);
    }
}

#[test]
fn revolve_optimality_table_and_discrete_ode_adjoint_checkpointing() {
    // 1. Verify Griewank-Walther binomial table and zero-allocation scheduling.
    let table_checks = [
        (3, 1, 2, 3),
        (6, 2, 2, 8),
        (10, 3, 2, 15),
        (15, 4, 2, 24),
        (56, 5, 3, 140),
        (126, 5, 4, 420),
        (250, 7, 4, 835),
        (495, 8, 4, 1760),
        (500, 8, 5, 1785),
    ];

    for (steps, snaps, exp_reps, exp_adv) in table_checks {
        assert_eq!(revolve_min_reps(steps, snaps), Some(exp_reps));
        assert_eq!(revolve_min_advances(steps, snaps), Some(exp_adv));
        assert!(revolve_max_steps(snaps, exp_reps) >= steps);

        let before = alloc_count();
        let mut sched = RevolveSchedule::<16>::new(steps, snaps);
        let mut turns = 0_usize;

        loop {
            match sched.next_action() {
                RevolveAction::FirstTurn { .. } | RevolveAction::YouTurn { .. } => turns += 1,
                RevolveAction::Terminate => break,
                RevolveAction::Error => panic!("unexpected Revolve error"),
                _ => {}
            }
        }

        assert_eq!(alloc_count() - before, 0);
        assert_eq!(turns, steps);
        assert_eq!(sched.advances(), exp_adv);
    }

    // 2. End-to-end discrete nonlinear ODE adjoint verification:
    //    State y in R^3, parameters p in R^2, T = 200 RK2 time steps with dt = 0.02.
    //    Compare uncheckpointed full-trajectory ReverseTape (O(T) memory) against
    //    RevolveSchedule with ONLY 6 checkpoints (O(log T) memory) and OnlineRevolve.
    let y0 = [0.8_f64, -0.5, 0.3];
    let params = [1.15_f64, 0.65];

    // Reference: uncheckpointed full-trajectory ReverseTape (stores all 200 steps at once).
    let full_tape = ReverseTape::<f64>::with_capacity(ODE_STEPS * 128);
    let y0_vars = [
        full_tape.var(y0[0]),
        full_tape.var(y0[1]),
        full_tape.var(y0[2]),
    ];
    let p_vars = [full_tape.var(params[0]), full_tape.var(params[1])];
    let mut y_cur = y0_vars;

    for _ in 0..ODE_STEPS {
        y_cur = ode_step_tape(y_cur, p_vars);
    }

    let loss = (y_cur[0] * y_cur[0] + y_cur[1] * y_cur[1] * 2.0 + y_cur[2] * y_cur[2] * 3.0) * 0.5
        + (y_cur[0] * y_cur[2]).sin();
    let full_nodes_used = full_tape.len();

    let mut full_adj = Vec::with_capacity(full_nodes_used);
    let mut ref_grad = [0.0_f64; 5];
    let ref_inputs = [y0_vars[0], y0_vars[1], y0_vars[2], p_vars[0], p_vars[1]];
    full_tape
        .gradient_into(&ref_inputs, loss, &mut full_adj, &mut ref_grad)
        .unwrap();

    // Checkpointed adjoint via RevolveSchedule with only ODE_SNAPS = 6 checkpoints and
    // a tiny 1-step local stack tape (128 nodes instead of 10,000+!).
    let mut step_nodes = [TapeNode::<f64>::empty(); 128];
    let mut step_adj = [0.0_f64; 128];

    let mut run_checkpointed = |mut next_action: Box<dyn FnMut() -> RevolveAction>,
                                mut state: [f64; 3],
                                mut checkpoints: [[f64; 3]; ODE_SNAPS]|
     -> ([f64; 5], usize) {
        let mut lambda_y = [0.0_f64; 3];
        let mut grad_p = [0.0_f64; 2];
        let mut peak_local_nodes = 0_usize;

        loop {
            match next_action() {
                RevolveAction::Advance { from, to } => {
                    for _ in from..to {
                        state = ode_step_scalar(state, params);
                    }
                }
                RevolveAction::TakeSnapshot { slot, .. } => {
                    checkpoints[slot] = state;
                }
                RevolveAction::Restore { slot, .. } => {
                    state = checkpoints[slot];
                }
                RevolveAction::FirstTurn { .. } => {
                    let local_tape = ReverseTape::from_scratch(&mut step_nodes);
                    let yv = [
                        local_tape.var(state[0]),
                        local_tape.var(state[1]),
                        local_tape.var(state[2]),
                    ];
                    let pv = [local_tape.var(params[0]), local_tape.var(params[1])];
                    let y_next = ode_step_tape(yv, pv);
                    let y_final = [y_next[0].value(), y_next[1].value(), y_next[2].value()];

                    peak_local_nodes = peak_local_nodes.max(local_tape.len());
                    lambda_y = ode_loss_grad_final(y_final);

                    let len = local_tape.len();
                    step_adj[..len].fill(0.0);

                    for j in 0..3 {
                        step_adj[y_next[j].id()] += lambda_y[j];
                    }

                    local_tape.propagate_adjoints(&mut step_adj[..len]).unwrap();

                    lambda_y = [
                        step_adj[yv[0].id()],
                        step_adj[yv[1].id()],
                        step_adj[yv[2].id()],
                    ];
                    grad_p[0] += step_adj[pv[0].id()];
                    grad_p[1] += step_adj[pv[1].id()];
                    state = y_final;
                }
                RevolveAction::YouTurn { .. } => {
                    let local_tape = ReverseTape::from_scratch(&mut step_nodes);
                    let yv = [
                        local_tape.var(state[0]),
                        local_tape.var(state[1]),
                        local_tape.var(state[2]),
                    ];
                    let pv = [local_tape.var(params[0]), local_tape.var(params[1])];
                    let y_next = ode_step_tape(yv, pv);
                    let len = local_tape.len();

                    peak_local_nodes = peak_local_nodes.max(len);
                    step_adj[..len].fill(0.0);

                    for j in 0..3 {
                        step_adj[y_next[j].id()] += lambda_y[j];
                    }

                    local_tape.propagate_adjoints(&mut step_adj[..len]).unwrap();

                    lambda_y = [
                        step_adj[yv[0].id()],
                        step_adj[yv[1].id()],
                        step_adj[yv[2].id()],
                    ];
                    grad_p[0] += step_adj[pv[0].id()];
                    grad_p[1] += step_adj[pv[1].id()];
                    state = [y_next[0].value(), y_next[1].value(), y_next[2].value()];
                }
                RevolveAction::Terminate => break,
                RevolveAction::Error => panic!("unexpected RevolveError in ODE test"),
            }
        }

        (
            [lambda_y[0], lambda_y[1], lambda_y[2], grad_p[0], grad_p[1]],
            peak_local_nodes,
        )
    };

    // Fixed-horizon RevolveSchedule.
    let mut sched = RevolveSchedule::<ODE_SNAPS>::new(ODE_STEPS, ODE_SNAPS);
    let (revolve_grad, peak_nodes) = run_checkpointed(
        Box::new(move || sched.next_action()),
        y0,
        [[0.0; 3]; ODE_SNAPS],
    );

    assert!(
        peak_nodes * 50 < full_nodes_used,
        "checkpointed local tape ({peak_nodes}) should be << full trajectory ({full_nodes_used})"
    );

    for i in 0..5 {
        assert!(
            (revolve_grad[i] - ref_grad[i]).abs() < 1e-12,
            "Revolve grad[{i}] mismatch: {} vs {}",
            revolve_grad[i],
            ref_grad[i]
        );
    }

    // Online unknown-horizon OnlineRevolve.
    let mut online = OnlineRevolve::<ODE_SNAPS>::new(ODE_SNAPS);
    let mut online_cps = [[0.0_f64; 3]; ODE_SNAPS];
    let mut online_state = y0;

    for _ in 0..ODE_STEPS {
        match online.forward_step() {
            OnlineForwardAction::TakeSnapshot { slot, .. } => {
                online_cps[slot] = online_state;
                online_state = ode_step_scalar(online_state, params);
            }
            OnlineForwardAction::Advance { .. } => {
                online_state = ode_step_scalar(online_state, params);
            }
            OnlineForwardAction::Error => panic!("unexpected OnlineForwardAction::Error"),
        }
    }

    let mut online_rev = online.finish_forward();
    let (online_grad, _) = run_checkpointed(
        Box::new(move || online_rev.next_action()),
        online_state,
        online_cps,
    );

    for i in 0..5 {
        assert!(
            (online_grad[i] - ref_grad[i]).abs() < 1e-12,
            "OnlineRevolve grad[{i}] mismatch: {} vs {}",
            online_grad[i],
            ref_grad[i]
        );
    }
}

#[test]
fn dual_batch_8_color_sparse_jacobian_parity_and_zero_warm_allocs() {
    // 8-diagonal nonlinear stencil (columns j in [i-3..=i+4]) -> exactly 8 colors!
    let n = 128_usize;
    let mut triplets = Vec::new();

    for i in 0..n {
        let lo = i.saturating_sub(3);
        let hi = (i + 4).min(n - 1);

        for j in lo..=hi {
            triplets.push((i, j));
        }
    }

    let pat = SparsityPattern::from_triplets(n, n, &triplets).unwrap();
    let coloring = color_jacobian_columns(&pat);
    assert_eq!(coloring.num_colors(), 8);

    let x: Vec<f64> = (0..n).map(|i| -0.8 + 0.012 * (i as f64)).collect();
    let mut scalar_vals = vec![0.0_f64; pat.nnz()];
    let mut batch8_vals = vec![0.0_f64; pat.nnz()];
    let mut batch4_vals = vec![0.0_f64; pat.nnz()];
    let mut batch3_vals = vec![0.0_f64; pat.nnz()];

    let mut scalar_calls = 0_usize;
    sparse_jacobian_forward_into(
        &pat,
        &coloring,
        &x,
        |xd, yd| {
            scalar_calls += 1;
            stencil_8_eval(xd, yd);
        },
        &mut scalar_vals,
    )
    .unwrap();
    assert_eq!(scalar_calls, 8);

    let mut ws8 = SparseJacobianWorkspace::<f64, 8>::new(n, n);
    let mut ws4 = SparseJacobianWorkspace::<f64, 4>::new(n, n);
    let mut ws3 = SparseJacobianWorkspace::<f64, 3>::new(n, n);

    let mut b8_calls = 0_usize;
    let mut b4_calls = 0_usize;
    let mut b3_calls = 0_usize;

    let before = alloc_count();

    sparse_jacobian_forward_batched_into(
        &pat,
        &coloring,
        &x,
        |xd: &[DualBatch<f64, 8>], yd| {
            b8_calls += 1;
            stencil_8_eval(xd, yd);
        },
        &mut ws8,
        &mut batch8_vals,
    )
    .unwrap();

    sparse_jacobian_forward_batched_into(
        &pat,
        &coloring,
        &x,
        |xd: &[DualBatch<f64, 4>], yd| {
            b4_calls += 1;
            stencil_8_eval(xd, yd);
        },
        &mut ws4,
        &mut batch4_vals,
    )
    .unwrap();

    sparse_jacobian_forward_batched_into(
        &pat,
        &coloring,
        &x,
        |xd: &[DualBatch<f64, 3>], yd| {
            b3_calls += 1;
            stencil_8_eval(xd, yd);
        },
        &mut ws3,
        &mut batch3_vals,
    )
    .unwrap();

    assert_eq!(
        alloc_count() - before,
        0,
        "batched sparse Jacobian with pre-sized workspace must allocate 0 times"
    );

    assert_eq!(b8_calls, 1);
    assert_eq!(b4_calls, 2);
    assert_eq!(b3_calls, 3);

    for idx in 0..pat.nnz() {
        let s = scalar_vals[idx];
        assert!((batch8_vals[idx] - s).abs() < 1e-13);
        assert!((batch4_vals[idx] - s).abs() < 1e-13);
        assert!((batch3_vals[idx] - s).abs() < 1e-13);
    }

    // Also verify batched sparse Hessian from gradient with zero warm allocations.
    let h_n = 32_usize;
    let mut h_triplets = Vec::new();

    for i in 0..h_n {
        if i > 0 {
            h_triplets.push((i, i - 1));
        }

        h_triplets.push((i, i));

        if i + 1 < h_n {
            h_triplets.push((i, i + 1));
        }
    }

    let h_pat = SparsityPattern::from_triplets(h_n, h_n, &h_triplets).unwrap();
    let h_col = color_hessian_symmetric(&h_pat).unwrap();
    let hx: Vec<f64> = (0..h_n).map(|i| 0.2 + 0.02 * (i as f64)).collect();
    let mut h_scalar = vec![0.0_f64; h_pat.nnz()];
    let mut h_batch = vec![0.0_f64; h_pat.nnz()];

    sparse_hessian_from_gradient_into(&h_pat, &h_col, &hx, chained_grad_eval, &mut h_scalar)
        .unwrap();

    let mut h_ws = SparseJacobianWorkspace::<f64, 4>::new(h_n, h_n);
    let before_h = alloc_count();

    sparse_hessian_from_gradient_batched_into(
        &h_pat,
        &h_col,
        &hx,
        chained_grad_eval,
        &mut h_ws,
        &mut h_batch,
    )
    .unwrap();

    assert_eq!(alloc_count() - before_h, 0);

    for (a, b) in h_scalar.iter().zip(&h_batch) {
        assert!((a - b).abs() < 1e-13);
    }
}

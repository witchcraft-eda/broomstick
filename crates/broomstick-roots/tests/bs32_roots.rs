//! Integration tests for BS32 roots: O(n^3) single-LU `fd_inverse_jacobian`,
//! matrix-free Limited-Memory Broyden (`LBroyden`) scaling to n = 5,000+ with
//! zero warm allocations, and sparse bordered Sherman–Morrison–Woodbury
//! `ContinuationStepper` traversing a 10,000-node 1D Bratu fold bifurcation
//! with zero dense matrices and zero warm heap allocations.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use broomstick_roots::{
    BorderedLinearSolver, BroydenOptions, BroydenVariant, ContinuationOptions, ContinuationStepper,
    LBroydenOptions, LBroydenWorkspace, broyden_solve, lbroyden_solve,
    lbroyden_solve_preconditioned_with_workspace,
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

/// Zero-allocation tridiagonal Thomas solver implementing `BorderedLinearSolver`
/// for the $h^2$-scaled 1D Bratu PDE:
/// `(u_{i-1} - 2 u_i + u_{i+1}) + h^2 * lam * exp(u_i) = 0`.
struct BratuTridiagSolver {
    n: usize,
    h2: f64,
    diag: Vec<f64>,
    c_prime: Vec<f64>,
    d_prime: Vec<f64>,
}

impl BratuTridiagSolver {
    fn new(n: usize) -> Self {
        let h = 1.0 / ((n + 1) as f64);

        Self {
            n,
            h2: h * h,
            diag: vec![0.0_f64; n],
            c_prime: vec![0.0_f64; n],
            d_prime: vec![0.0_f64; n],
        }
    }
}

impl BorderedLinearSolver for BratuTridiagSolver {
    fn prepare(&mut self, x: &[f64], lambda: f64, fl_out: &mut [f64]) -> bool {
        let n = self.n;

        for i in 0..n {
            let eu = x[i].exp();

            if !eu.is_finite() {
                return false;
            }

            fl_out[i] = self.h2 * eu;
            self.diag[i] = -2.0 + self.h2 * lambda * eu;
        }

        // Factor the tridiagonal matrix ONCE in O(n) via Thomas forward sweep.
        let d0 = self.diag[0];

        if d0.abs() <= 1e-15 {
            return false;
        }

        self.c_prime[0] = 1.0 / d0;

        for i in 1..n {
            let denom = self.diag[i] - self.c_prime[i - 1];

            if !denom.is_finite() || denom.abs() <= 1e-15 {
                return false;
            }

            self.diag[i] = denom;
            self.c_prime[i] = if i + 1 < n { 1.0 / denom } else { 0.0 };
        }

        true
    }

    fn solve(&mut self, rhs: &[f64], sol: &mut [f64]) -> bool {
        let n = self.n;

        self.d_prime[0] = rhs[0] / self.diag[0];

        for i in 1..n {
            self.d_prime[i] = (rhs[i] - self.d_prime[i - 1]) / self.diag[i];
        }

        sol[n - 1] = self.d_prime[n - 1];

        for i in (0..(n - 1)).rev() {
            sol[i] = self.d_prime[i] - self.c_prime[i] * sol[i + 1];
        }

        sol.iter().all(|v| v.is_finite())
    }
}

#[test]
fn broyden_single_lu_fd_inverse_jacobian_64d_converges_accurately() {
    let n = 64_usize;
    let residual = |v: &[f64], out: &mut [f64]| {
        for i in 0..n {
            let left = if i == 0 { 0.0 } else { v[i - 1] };
            let right = if i + 1 == n { 0.0 } else { v[i + 1] };
            let rhs = ((i as f64) * 0.1).cos();
            out[i] = 4.0 * v[i] + 0.3 * v[i] * v[i] * v[i] - left - right - rhs;
        }
    };

    let mut x = vec![0.0_f64; n];
    let rep = broyden_solve(
        &mut x,
        BroydenOptions::default()
            .with_tol(1e-11)
            .with_max_iterations(50),
        residual,
    )
    .unwrap();

    assert!(rep.converged);
    assert!(rep.residual_norm <= 1e-11);
    assert!(rep.iterations <= 15);
}

#[test]
fn lbroyden_5000d_good_bad_and_zero_warm_alloc_preconditioned() {
    let n = 5_000_usize;
    let residual = |v: &[f64], out: &mut [f64]| {
        for i in 0..n {
            let left = if i == 0 { 0.0 } else { v[i - 1] };
            let right = if i + 1 == n { 0.0 } else { v[i + 1] };
            let rhs = ((i as f64) * 0.017).sin();
            out[i] = 3.5 * v[i] + 0.2 * v[i].tanh() - 0.5 * left - 0.5 * right - rhs;
        }
    };

    // 1. Good L-Broyden at n = 5,000.
    let mut x_good = vec![0.0_f64; n];
    let rep_good = lbroyden_solve(
        &mut x_good,
        LBroydenOptions::default()
            .with_variant(BroydenVariant::Good)
            .with_memory(15)
            .with_tol(1e-10)
            .with_max_iterations(80),
        residual,
    )
    .unwrap();

    assert!(rep_good.converged && rep_good.residual_norm <= 1e-10);

    // 2. Bad L-Broyden at n = 5,000 matches Good L-Broyden solution.
    let mut x_bad = vec![0.0_f64; n];
    let rep_bad = lbroyden_solve(
        &mut x_bad,
        LBroydenOptions::default()
            .with_variant(BroydenVariant::Bad)
            .with_memory(15)
            .with_tol(1e-10)
            .with_max_iterations(80),
        residual,
    )
    .unwrap();

    assert!(rep_bad.converged && rep_bad.residual_norm <= 1e-10);

    for (a, b) in x_good.iter().zip(&x_bad) {
        assert!((a - b).abs() < 1e-8);
    }

    // 3. Preconditioned L-Broyden with reusable workspace performs ZERO warm allocations!
    let mut ws = LBroydenWorkspace::new(n, 12);
    let opts = LBroydenOptions::default()
        .with_memory(12)
        .with_tol(1e-10)
        .with_max_iterations(80);
    let mut x_pre = vec![0.0_f64; n];

    // Warm up once, then reset x and measure zero allocations.
    let _ = lbroyden_solve_preconditioned_with_workspace(
        &mut x_pre,
        opts,
        &mut ws,
        residual,
        |z, out| {
            for (o, &zi) in out.iter_mut().zip(z) {
                *o = zi / 3.5;
            }
        },
    )
    .unwrap();

    x_pre.fill(0.0);
    let before = alloc_count();
    let rep_pre = lbroyden_solve_preconditioned_with_workspace(
        &mut x_pre,
        opts,
        &mut ws,
        residual,
        |z, out| {
            for (o, &zi) in out.iter_mut().zip(z) {
                *o = zi / 3.5;
            }
        },
    )
    .unwrap();

    assert_eq!(
        alloc_count() - before,
        0,
        "warm preconditioned L-Broyden must allocate 0 bytes"
    );
    assert!(rep_pre.converged && rep_pre.residual_norm <= 1e-10);
}

#[test]
fn sparse_bordered_continuation_10k_node_bratu_fold_bifurcation_zero_warm_allocs() {
    // 10,000-node 1D Bratu nonlinear PDE homotopy curve around its exact fold bifurcation
    // at lambda_c ≈ 3.513830719... using O(n) tridiagonal Thomas BorderedLinearSolver
    // (ZERO dense 10k x 10k matrix allocations!).
    let n = 10_000_usize;
    let h = 1.0 / ((n + 1) as f64);
    let h2 = h * h;

    let eval_residual = |u: &[f64], lam: f64, out: &mut [f64]| {
        for i in 0..n {
            let left = if i == 0 { 0.0 } else { u[i - 1] };
            let right = if i + 1 == n { 0.0 } else { u[i + 1] };
            out[i] = (left - 2.0 * u[i] + right) + h2 * lam * u[i].exp();
        }
    };

    let mut solver = BratuTridiagSolver::new(n);
    let u0 = vec![0.0_f64; n];

    // Note: in R^10000 the L2 norm of u scales as sqrt(n) = 100, so scale arclength
    // steps accordingly (ds = 4.0 corresponds to ~0.04 average state change per node).
    let mut stepper = ContinuationStepper::new_with_linear_solver(
        &u0,
        0.0,
        1.0,
        ContinuationOptions::default()
            .with_initial_step(4.0)
            .with_step_bounds(1e-4, 30.0)
            .with_tol(1e-10),
        &mut solver,
    )
    .unwrap();

    let mut max_lam = 0.0_f64;
    let mut saw_fold = false;

    // Verify strictly zero heap allocations across the entire 10k-node continuation sweep!
    let before = alloc_count();

    for _ in 0..45 {
        let rep = stepper
            .step_with_linear_solver(eval_residual, &mut solver)
            .unwrap();

        assert!(rep.residual_norm <= 1e-10);

        if rep.lambda > max_lam {
            max_lam = rep.lambda;
        }

        if rep.crossed_fold {
            saw_fold = true;
        }

        if saw_fold && stepper.lambda() < 2.5 {
            break;
        }
    }

    assert_eq!(
        alloc_count() - before,
        0,
        "10k-node sparse bordered continuation steps must allocate 0 bytes"
    );
    assert!(
        saw_fold,
        "failed to traverse 10k-node Bratu fold bifurcation"
    );
    assert!(
        (max_lam - 3.5138).abs() < 0.02,
        "10k-node Bratu critical point mismatch: max_lam={max_lam}"
    );
    assert!(
        stepper.state()[n / 2] > 2.0,
        "expected upper branch midpoint u(0.5) > 2.0, got {}",
        stepper.state()[n / 2]
    );
}

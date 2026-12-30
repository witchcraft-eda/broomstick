//! 1D and Multi-D Keller Pseudo-Arclength Continuation (`ContinuationStepper`)
//! for tracing parameterized solution branches $F(\mathbf{x}, \lambda) = \mathbf{0}$
//! smoothly around fold / turning points (hysteresis, Schmitt-trigger snapback,
//! Bratu bifurcation) where plain parameter stepping becomes singular.
//!
//! Pre-allocates all bordered $(n + 1) \times (n + 1)$ buffers once at
//! construction for **zero warm heap allocations** per continuation step.
//! Pure `#![no_std]` (`alloc`-backed) with `#![forbid(unsafe_code)]`.

use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::Elementary as _;

use crate::Error;

/// Configuration for [`ContinuationStepper`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContinuationOptions {
    /// Initial pseudo-arclength step size $\Delta s > 0$ (default `0.1`).
    pub initial_step: f64,
    /// Minimum allowed step size before declaring stall (default `1e-6`).
    pub min_step: f64,
    /// Maximum allowed step size (default `0.5`).
    pub max_step: f64,
    /// Residual & pseudo-arclength Newton corrector tolerance (default `1e-10`).
    pub tol: f64,
    /// Maximum Newton corrector iterations per step (default `12`).
    pub max_corrector_iters: usize,
    /// Optimal corrector iteration count target for adaptive step scaling (default `4`).
    pub desired_iters: usize,
}

impl Default for ContinuationOptions {
    fn default() -> Self {
        Self {
            initial_step: 0.1,
            min_step: 1e-6,
            max_step: 0.5,
            tol: 1e-10,
            max_corrector_iters: 12,
            desired_iters: 4,
        }
    }
}

impl ContinuationOptions {
    /// Set initial arclength step $\Delta s$.
    #[must_use]
    pub const fn with_initial_step(mut self, step: f64) -> Self {
        self.initial_step = step;
        self
    }

    /// Set minimum and maximum adaptive step bounds.
    #[must_use]
    pub const fn with_step_bounds(mut self, min_step: f64, max_step: f64) -> Self {
        self.min_step = min_step;
        self.max_step = max_step;
        self
    }

    /// Set Newton corrector residual tolerance.
    #[must_use]
    pub const fn with_tol(mut self, tol: f64) -> Self {
        self.tol = tol;
        self
    }
}

/// Summary of a single successful continuation step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContinuationStepReport {
    /// New continuation parameter $\lambda_{k+1}$.
    pub lambda: f64,
    /// Arclength step $\Delta s$ actually accepted.
    pub step_size: f64,
    /// Residual norm $\|F(\mathbf{x}_{k+1}, \lambda_{k+1})\|_2$.
    pub residual_norm: f64,
    /// Corrector Newton iterations used on the accepted step.
    pub corrector_iters: usize,
    /// Parameter tangent component $\dot{\lambda}_{k+1}$ (`d(lambda)/ds`).
    pub dlambda_ds: f64,
    /// `true` if $\dot{\lambda}$ changed sign across this step, indicating a
    /// fold / turning / snapback point was traversed!
    pub crossed_fold: bool,
}

/// User-supplied linear solver for $J(\mathbf{x}, \lambda)\mathbf{u} = \mathbf{b}$
/// enabling matrix-free / sparse Keller pseudo-arclength continuation via
/// bordered Sherman–Morrison–Woodbury block elimination.
///
/// Solving the $(n + 1) \times (n + 1)$ bordered system
/// $$\begin{bmatrix} J & \mathbf{f}_\lambda \\ \mathbf{t}_x^\top & t_\lambda \end{bmatrix} \begin{bmatrix} \Delta\mathbf{x} \\ \Delta\lambda \end{bmatrix} = \begin{bmatrix} \mathbf{r}_x \\ r_\lambda \end{bmatrix}$$
/// requires only **two solves with $J$** (`J v = r_x` and `J w = f_lambda`) plus
/// one scalar Schur complement, with **zero dense $n \times n$ matrix allocation**
/// (scaling cleanly to $n = 10{,}000+$ sparse or tridiagonal PDE/circuit systems).
pub trait BorderedLinearSolver {
    /// Assemble (and optionally factor) $J(\mathbf{x}, \lambda)$ at `(x, lambda)`
    /// and write $\partial F / \partial \lambda$ into `fl_out` (`len == x.len()`).
    ///
    /// Return `false` if the Jacobian or parameter derivative is non-finite or
    /// factorization fails.
    fn prepare(&mut self, x: &[f64], lambda: f64, fl_out: &mut [f64]) -> bool;

    /// Solve $J(\mathbf{x}, \lambda)\mathbf{u} = \mathbf{rhs}$ using the
    /// Jacobian prepared by the preceding [`Self::prepare`] call, writing the
    /// solution into `sol` (`len == rhs.len()`).
    ///
    /// Return `false` if the solve fails or produces non-finite entries.
    fn solve(&mut self, rhs: &[f64], sol: &mut [f64]) -> bool;
}

/// Zero-warm-allocation Keller pseudo-arclength continuation stepper for
/// $F(\mathbf{x}, \lambda) = \mathbf{0}$, $\mathbf{x} \in \mathbb{R}^n, \lambda \in \mathbb{R}$.
///
/// Construct with [`Self::new`] for dense small-to-medium systems, or with
/// [`Self::new_with_linear_solver`] for sparse/matrix-free large-scale systems
/// with zero dense matrix allocation.
#[derive(Clone, Debug)]
pub struct ContinuationStepper {
    dim: usize,
    options: ContinuationOptions,
    /// Current state x[0..n].
    x: Vec<f64>,
    /// Current continuation parameter lambda.
    lambda: f64,
    /// Current unit tangent vector t = (dx/ds, dlambda/ds) of length n + 1.
    tangent: Vec<f64>,
    /// Current adaptive arclength step size.
    step_size: f64,
    /// Pre-allocated scratch buffers of size n (and n^2 / (n+1)^2 only for dense mode).
    x_trial: Vec<f64>,
    f_buf: Vec<f64>,
    fx_buf: Vec<f64>,
    fl_buf: Vec<f64>,
    aug_mat: Vec<f64>,
    aug_rhs: Vec<f64>,
    aug_sol: Vec<f64>,
    /// $O(n)$ scratch vectors for bordered Sherman–Morrison–Woodbury solves.
    v_buf: Vec<f64>,
    w_buf: Vec<f64>,
    dx_buf: Vec<f64>,
}

/// In-place Gaussian elimination with partial pivoting solving `m × m` system
/// `a * sol = rhs` with zero heap allocation.
fn solve_in_place(m: usize, a: &mut [f64], rhs: &mut [f64], sol: &mut [f64]) -> bool {
    for k in 0..m {
        let mut piv_row = k;
        let mut piv_abs = a[k * m + k].abs();

        for i in (k + 1)..m {
            let v = a[i * m + k].abs();

            if v > piv_abs {
                piv_abs = v;
                piv_row = i;
            }
        }

        if !piv_abs.is_finite() || piv_abs <= 1e-14 {
            return false;
        }

        if piv_row != k {
            for j in k..m {
                a.swap(k * m + j, piv_row * m + j);
            }

            rhs.swap(k, piv_row);
        }

        let piv = a[k * m + k];

        for i in (k + 1)..m {
            let factor = a[i * m + k] / piv;
            a[i * m + k] = 0.0;

            for j in (k + 1)..m {
                a[i * m + j] -= factor * a[k * m + j];
            }

            rhs[i] -= factor * rhs[k];
        }
    }

    for k in (0..m).rev() {
        let mut s = rhs[k];

        for j in (k + 1)..m {
            s -= a[k * m + j] * sol[j];
        }

        let val = s / a[k * m + k];

        if !val.is_finite() {
            return false;
        }

        sol[k] = val;
    }

    true
}

impl ContinuationStepper {
    /// Initialize a continuation stepper at a known solution `(x0, lambda0)`
    /// (`F(x0, lambda0) ≈ 0`) with initial parameter sweep sign `initial_dlambda_sign`
    /// (`+1.0` to start increasing $\lambda$, `-1.0` to start decreasing $\lambda$).
    ///
    /// Computes the initial unit tangent vector $\mathbf{t}_0$ from the Jacobian
    /// $(F_x, F_\lambda)$ at `(x0, lambda0)`.
    ///
    /// # Errors
    ///
    /// Rejects empty `x0`, non-finite inputs, invalid options, or a singular
    /// initial tangent system.
    pub fn new(
        x0: &[f64],
        lambda0: f64,
        initial_dlambda_sign: f64,
        options: ContinuationOptions,
        mut eval_jacobian: impl FnMut(&[f64], f64, &mut [f64], &mut [f64]),
    ) -> Result<Self, Error> {
        let n = x0.len();

        if n == 0
            || !options.initial_step.is_finite()
            || !options.min_step.is_finite()
            || !options.max_step.is_finite()
            || options.min_step <= 0.0
            || options.initial_step < options.min_step
            || options.max_step < options.initial_step
            || !options.tol.is_finite()
            || options.tol < 0.0
            || options.max_corrector_iters == 0
        {
            return Err(Error::InvalidTolerance);
        }

        if !lambda0.is_finite()
            || !initial_dlambda_sign.is_finite()
            || initial_dlambda_sign == 0.0
            || !x0.iter().all(|v| v.is_finite())
        {
            return Err(Error::NonFinite);
        }

        let m = n + 1;
        let mut stepper = Self {
            dim: n,
            options,
            x: x0.to_vec(),
            lambda: lambda0,
            tangent: vec![0.0_f64; m],
            step_size: options.initial_step,
            x_trial: vec![0.0_f64; n],
            f_buf: vec![0.0_f64; n],
            fx_buf: vec![0.0_f64; n * n],
            fl_buf: vec![0.0_f64; n],
            aug_mat: vec![0.0_f64; m * m],
            aug_rhs: vec![0.0_f64; m],
            aug_sol: vec![0.0_f64; m],
            v_buf: Vec::new(),
            w_buf: Vec::new(),
            dx_buf: Vec::new(),
        };

        // Initial orientation seed e_{n+1} = (0, ..., 0, sign).
        stepper.tangent[n] = if initial_dlambda_sign > 0.0 {
            1.0
        } else {
            -1.0
        };

        if !stepper.refresh_tangent(&mut eval_jacobian) {
            return Err(Error::NonFinite);
        }

        Ok(stepper)
    }

    /// Initialize a **matrix-free / sparse** continuation stepper at a known
    /// solution `(x0, lambda0)` using a pluggable [`BorderedLinearSolver`].
    ///
    /// Allocates strictly $O(n)$ memory (zero dense $n \times n$ or
    /// $(n + 1) \times (n + 1)$ matrices) and computes the initial unit tangent
    /// via a single linear solve $J \mathbf{w} = \mathbf{f}_\lambda$. Pair with
    /// [`Self::step_with_linear_solver`] for zero warm heap allocations per
    /// continuation step at $n = 10{,}000+$.
    ///
    /// # Errors
    ///
    /// Rejects empty `x0`, non-finite inputs, invalid options, or a failed
    /// initial tangent solve.
    pub fn new_with_linear_solver(
        x0: &[f64],
        lambda0: f64,
        initial_dlambda_sign: f64,
        options: ContinuationOptions,
        solver: &mut impl BorderedLinearSolver,
    ) -> Result<Self, Error> {
        let n = x0.len();

        if n == 0
            || !options.initial_step.is_finite()
            || !options.min_step.is_finite()
            || !options.max_step.is_finite()
            || options.min_step <= 0.0
            || options.initial_step < options.min_step
            || options.max_step < options.initial_step
            || !options.tol.is_finite()
            || options.tol < 0.0
            || options.max_corrector_iters == 0
        {
            return Err(Error::InvalidTolerance);
        }

        if !lambda0.is_finite()
            || !initial_dlambda_sign.is_finite()
            || initial_dlambda_sign == 0.0
            || !x0.iter().all(|v| v.is_finite())
        {
            return Err(Error::NonFinite);
        }

        let m = n + 1;
        let mut stepper = Self {
            dim: n,
            options,
            x: x0.to_vec(),
            lambda: lambda0,
            tangent: vec![0.0_f64; m],
            step_size: options.initial_step,
            x_trial: vec![0.0_f64; n],
            f_buf: vec![0.0_f64; n],
            fx_buf: Vec::new(),
            fl_buf: vec![0.0_f64; n],
            aug_mat: Vec::new(),
            aug_rhs: Vec::new(),
            aug_sol: Vec::new(),
            v_buf: vec![0.0_f64; n],
            w_buf: vec![0.0_f64; n],
            dx_buf: vec![0.0_f64; n],
        };

        stepper.tangent[n] = if initial_dlambda_sign > 0.0 {
            1.0
        } else {
            -1.0
        };

        if !stepper.refresh_tangent_with_linear_solver(solver) {
            return Err(Error::NonFinite);
        }

        Ok(stepper)
    }

    /// Current state vector $\mathbf{x}_k$.
    #[inline]
    #[must_use]
    pub fn state(&self) -> &[f64] {
        &self.x
    }

    /// Current continuation parameter $\lambda_k$.
    #[inline]
    #[must_use]
    pub const fn lambda(&self) -> f64 {
        self.lambda
    }

    /// Current unit tangent vector $(\dot{\mathbf{x}}_k, \dot{\lambda}_k)$ of length `dim + 1`.
    #[inline]
    #[must_use]
    pub fn tangent(&self) -> &[f64] {
        &self.tangent
    }

    /// Current adaptive arclength step size $\Delta s$.
    #[inline]
    #[must_use]
    pub const fn step_size(&self) -> f64 {
        self.step_size
    }

    /// Solve the bordered $(n + 1) \times (n + 1)$ tangent system preserving
    /// orientation $\mathbf{t}_{\text{new}} \cdot \mathbf{t}_{\text{old}} > 0$.
    fn refresh_tangent(
        &mut self,
        eval_jacobian: &mut impl FnMut(&[f64], f64, &mut [f64], &mut [f64]),
    ) -> bool {
        let n = self.dim;
        let m = n + 1;

        if self.fx_buf.len() < n * n {
            self.fx_buf.resize(n * n, 0.0);
        }

        if self.aug_mat.len() < m * m {
            self.aug_mat.resize(m * m, 0.0);
            self.aug_rhs.resize(m, 0.0);
            self.aug_sol.resize(m, 0.0);
        }

        eval_jacobian(&self.x, self.lambda, &mut self.fx_buf, &mut self.fl_buf);

        if !self.fx_buf.iter().all(|v| v.is_finite()) || !self.fl_buf.iter().all(|v| v.is_finite())
        {
            return false;
        }

        // Assemble bordered matrix:
        // [ F_x      F_lambda ] [ t_x ] = [ 0 ]
        // [ t_old^T           ] [ t_l ]   [ 1 ]
        for i in 0..n {
            for j in 0..n {
                self.aug_mat[i * m + j] = self.fx_buf[i * n + j];
            }

            self.aug_mat[i * m + n] = self.fl_buf[i];
            self.aug_rhs[i] = 0.0;
        }

        for j in 0..m {
            self.aug_mat[n * m + j] = self.tangent[j];
        }

        self.aug_rhs[n] = 1.0;

        if !solve_in_place(m, &mut self.aug_mat, &mut self.aug_rhs, &mut self.aug_sol) {
            return false;
        }

        let norm = self.aug_sol.iter().map(|&v| v * v).sum::<f64>().sqrt();

        if !norm.is_finite() || norm <= 1e-15 {
            return false;
        }

        let dot: f64 = self
            .aug_sol
            .iter()
            .zip(self.tangent.iter())
            .map(|(&a, &b)| a * b)
            .sum();
        let sign = if dot >= 0.0 { 1.0 } else { -1.0 };
        let scale = sign / norm;

        for j in 0..m {
            self.tangent[j] = self.aug_sol[j] * scale;
        }

        true
    }

    /// Refresh the unit tangent vector using a single linear solve
    /// $J \mathbf{w} = \mathbf{f}_\lambda$ (since $J(-\mathbf{w}) + \mathbf{f}_\lambda \cdot 1 = \mathbf{0}$)
    /// with orientation preserved via $\mathbf{t}_{\text{new}} \cdot \mathbf{t}_{\text{old}} > 0$.
    fn refresh_tangent_with_linear_solver(
        &mut self,
        solver: &mut impl BorderedLinearSolver,
    ) -> bool {
        let n = self.dim;

        if self.w_buf.len() < n {
            self.w_buf.resize(n, 0.0);
        }

        if !solver.prepare(&self.x, self.lambda, &mut self.fl_buf)
            || !self.fl_buf.iter().all(|v| v.is_finite())
        {
            return false;
        }

        if !solver.solve(&self.fl_buf, &mut self.w_buf) || !self.w_buf.iter().all(|v| v.is_finite())
        {
            return false;
        }

        let w_sq: f64 = self.w_buf.iter().map(|&v| v * v).sum();
        let norm = (w_sq + 1.0).sqrt();

        if !norm.is_finite() || norm <= 1e-15 {
            return false;
        }

        let mut dot = self.tangent[n];

        for i in 0..n {
            dot -= self.w_buf[i] * self.tangent[i];
        }

        let sign = if dot >= 0.0 { 1.0 } else { -1.0 };
        let scale = sign / norm;

        for i in 0..n {
            self.tangent[i] = -self.w_buf[i] * scale;
        }

        self.tangent[n] = scale;

        true
    }

    /// Advance one pseudo-arclength continuation step using a caller-supplied
    /// [`BorderedLinearSolver`] via bordered Sherman–Morrison–Woodbury block
    /// elimination (2 solves with $J$ + 1 scalar Schur complement per corrector
    /// iteration).
    ///
    /// Allocates **zero** dense $n \times n$ matrices and performs **zero warm
    /// heap allocations** when constructed via [`Self::new_with_linear_solver`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::NoConvergence`] if the corrector fails to converge even
    /// at `options.min_step`, or [`Error::NonFinite`] if tangent refresh fails.
    pub fn step_with_linear_solver(
        &mut self,
        mut eval_residual: impl FnMut(&[f64], f64, &mut [f64]),
        solver: &mut impl BorderedLinearSolver,
    ) -> Result<ContinuationStepReport, Error> {
        let n = self.dim;

        if self.v_buf.len() < n {
            self.v_buf.resize(n, 0.0);
            self.w_buf.resize(n, 0.0);
            self.dx_buf.resize(n, 0.0);
        }

        let prev_dlambda = self.tangent[n];

        loop {
            let ds = self.step_size;

            for i in 0..n {
                self.x_trial[i] = self.x[i] + ds * self.tangent[i];
            }

            let mut lam_trial = self.lambda + ds * self.tangent[n];
            let mut converged = false;
            let mut res_norm = f64::INFINITY;
            let mut iters_used = 0_usize;

            for iter in 1..=self.options.max_corrector_iters {
                iters_used = iter;
                eval_residual(&self.x_trial, lam_trial, &mut self.f_buf);

                if !self.f_buf.iter().all(|v| v.is_finite()) {
                    break;
                }

                let mut plane_res = self.tangent[n] * (lam_trial - self.lambda) - ds;

                for i in 0..n {
                    plane_res += self.tangent[i] * (self.x_trial[i] - self.x[i]);
                }

                res_norm = self.f_buf.iter().map(|&v| v * v).sum::<f64>().sqrt();
                let aug_norm = (res_norm * res_norm + plane_res * plane_res).sqrt();

                if aug_norm <= self.options.tol {
                    converged = true;
                    break;
                }

                let mut dist_sq = (lam_trial - self.lambda) * (lam_trial - self.lambda);

                for i in 0..n {
                    let dx = self.x_trial[i] - self.x[i];
                    dist_sq += dx * dx;
                }

                if iter > 1 && dist_sq.sqrt() > 2.5 * ds {
                    break;
                }

                if !solver.prepare(&self.x_trial, lam_trial, &mut self.fl_buf)
                    || !self.fl_buf.iter().all(|v| v.is_finite())
                {
                    break;
                }

                // Negate residual in place as r_x = -F.
                for slot in &mut self.f_buf {
                    *slot = -*slot;
                }

                // Bordered Sherman-Morrison-Woodbury block elimination:
                //   1) J * v = -F
                //   2) J * w = f_lambda
                //   3) dlam = (-plane_res - t_x^T v) / (t_lam - t_x^T w)
                //   4) dx   = v - dlam * w
                if !solver.solve(&self.f_buf, &mut self.v_buf)
                    || !self.v_buf.iter().all(|v| v.is_finite())
                {
                    break;
                }

                if !solver.solve(&self.fl_buf, &mut self.w_buf)
                    || !self.w_buf.iter().all(|v| v.is_finite())
                {
                    break;
                }

                let mut tx_dot_v = 0.0_f64;
                let mut tx_dot_w = 0.0_f64;

                for i in 0..n {
                    let ti = self.tangent[i];
                    tx_dot_v += ti * self.v_buf[i];
                    tx_dot_w += ti * self.w_buf[i];
                }

                let schur = self.tangent[n] - tx_dot_w;

                if !schur.is_finite() || schur.abs() <= 1e-14 {
                    break;
                }

                let dlam = (-plane_res - tx_dot_v) / schur;

                if !dlam.is_finite() {
                    break;
                }

                let mut corr_sq = dlam * dlam;

                for i in 0..n {
                    let dxi = self.v_buf[i] - dlam * self.w_buf[i];
                    self.dx_buf[i] = dxi;
                    self.x_trial[i] += dxi;
                    corr_sq += dxi * dxi;
                }

                lam_trial += dlam;

                if corr_sq.sqrt() <= self.options.tol && res_norm <= 10.0 * self.options.tol {
                    eval_residual(&self.x_trial, lam_trial, &mut self.f_buf);
                    res_norm = self.f_buf.iter().map(|&v| v * v).sum::<f64>().sqrt();

                    if res_norm <= self.options.tol {
                        converged = true;
                        break;
                    }
                }
            }

            if converged {
                let mut dist_sq = (lam_trial - self.lambda) * (lam_trial - self.lambda);

                for i in 0..n {
                    let dx = self.x_trial[i] - self.x[i];
                    dist_sq += dx * dx;
                }

                if dist_sq.sqrt() > 2.5 * ds {
                    converged = false;
                }
            }

            if converged {
                self.x.copy_from_slice(&self.x_trial);
                self.lambda = lam_trial;

                if !self.refresh_tangent_with_linear_solver(solver) {
                    return Err(Error::NonFinite);
                }

                let new_dlambda = self.tangent[n];
                let crossed_fold = (prev_dlambda > 0.0 && new_dlambda < 0.0)
                    || (prev_dlambda < 0.0 && new_dlambda > 0.0);

                if iters_used <= self.options.desired_iters {
                    self.step_size = (self.step_size * 1.25).min(self.options.max_step);
                } else if iters_used > self.options.desired_iters + 2 {
                    self.step_size = (self.step_size * 0.7).max(self.options.min_step);
                }

                return Ok(ContinuationStepReport {
                    lambda: self.lambda,
                    step_size: ds,
                    residual_norm: res_norm,
                    corrector_iters: iters_used,
                    dlambda_ds: new_dlambda,
                    crossed_fold,
                });
            }

            if self.step_size <= self.options.min_step {
                return Err(Error::NoConvergence {
                    iterations: self.options.max_corrector_iters,
                    estimate: self.lambda,
                    residual: res_norm,
                });
            }

            self.step_size = (0.5 * self.step_size).max(self.options.min_step);
        }
    }

    /// Advance one pseudo-arclength continuation step with **zero warm heap
    /// allocations**, automatically adapting $\Delta s$ and traversing fold points.
    ///
    /// - `eval_residual(x, lambda, f_out)` evaluates $F(\mathbf{x}, \lambda)$.
    /// - `eval_jacobian(x, lambda, fx_row_major_out, fl_out)` evaluates
    ///   $(\partial F / \partial \mathbf{x}, \partial F / \partial \lambda)$.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NoConvergence`] if the corrector fails to converge even
    /// at `options.min_step`.
    pub fn step(
        &mut self,
        mut eval_residual: impl FnMut(&[f64], f64, &mut [f64]),
        mut eval_jacobian: impl FnMut(&[f64], f64, &mut [f64], &mut [f64]),
    ) -> Result<ContinuationStepReport, Error> {
        let n = self.dim;
        let m = n + 1;
        let prev_dlambda = self.tangent[n];

        loop {
            let ds = self.step_size;

            // Tangent predictor: (x_trial, lam_trial) = (x, lam) + ds * tangent.
            for i in 0..n {
                self.x_trial[i] = self.x[i] + ds * self.tangent[i];
            }

            let mut lam_trial = self.lambda + ds * self.tangent[n];
            let mut converged = false;
            let mut res_norm = f64::INFINITY;
            let mut iters_used = 0_usize;

            for iter in 1..=self.options.max_corrector_iters {
                iters_used = iter;
                eval_residual(&self.x_trial, lam_trial, &mut self.f_buf);

                if !self.f_buf.iter().all(|v| v.is_finite()) {
                    break;
                }

                // Pseudo-arclength hyperplane constraint:
                // p(x, lam) = t_x · (x - x_k) + t_l * (lam - lam_k) - ds = 0.
                let mut plane_res = self.tangent[n] * (lam_trial - self.lambda) - ds;

                for i in 0..n {
                    plane_res += self.tangent[i] * (self.x_trial[i] - self.x[i]);
                }

                res_norm = self.f_buf.iter().map(|&v| v * v).sum::<f64>().sqrt();
                let aug_norm = (res_norm * res_norm + plane_res * plane_res).sqrt();

                if aug_norm <= self.options.tol {
                    converged = true;
                    break;
                }

                // Abort early if Newton wanders far off the local branch (prevents jumping
                // across folds onto a distant disconnected branch of an S-curve).
                let mut dist_sq = (lam_trial - self.lambda) * (lam_trial - self.lambda);

                for i in 0..n {
                    let dx = self.x_trial[i] - self.x[i];
                    dist_sq += dx * dx;
                }

                if iter > 1 && dist_sq.sqrt() > 2.5 * ds {
                    break;
                }

                eval_jacobian(&self.x_trial, lam_trial, &mut self.fx_buf, &mut self.fl_buf);

                if !self.fx_buf.iter().all(|v| v.is_finite())
                    || !self.fl_buf.iter().all(|v| v.is_finite())
                {
                    break;
                }

                // Bordered Newton system:
                // [ F_x    F_lam ] [ dx   ] = [ -F     ]
                // [ t_x^T  t_lam ] [ dlam ]   [ -plane ]
                for i in 0..n {
                    for j in 0..n {
                        self.aug_mat[i * m + j] = self.fx_buf[i * n + j];
                    }

                    self.aug_mat[i * m + n] = self.fl_buf[i];
                    self.aug_rhs[i] = -self.f_buf[i];
                }

                for j in 0..m {
                    self.aug_mat[n * m + j] = self.tangent[j];
                }

                self.aug_rhs[n] = -plane_res;

                if !solve_in_place(m, &mut self.aug_mat, &mut self.aug_rhs, &mut self.aug_sol) {
                    break;
                }

                let mut corr_sq = self.aug_sol[n] * self.aug_sol[n];

                for i in 0..n {
                    self.x_trial[i] += self.aug_sol[i];
                    corr_sq += self.aug_sol[i] * self.aug_sol[i];
                }

                lam_trial += self.aug_sol[n];

                if corr_sq.sqrt() <= self.options.tol && res_norm <= 10.0 * self.options.tol {
                    eval_residual(&self.x_trial, lam_trial, &mut self.f_buf);
                    res_norm = self.f_buf.iter().map(|&v| v * v).sum::<f64>().sqrt();

                    if res_norm <= self.options.tol {
                        converged = true;
                        break;
                    }
                }
            }

            if converged {
                // Reject branch jumps where the converged point lies far outside the
                // local predictor neighborhood (||z_{k+1} - z_k|| > 2.5 * ds).
                let mut dist_sq = (lam_trial - self.lambda) * (lam_trial - self.lambda);

                for i in 0..n {
                    let dx = self.x_trial[i] - self.x[i];
                    dist_sq += dx * dx;
                }

                if dist_sq.sqrt() > 2.5 * ds {
                    converged = false;
                }
            }

            if converged {
                self.x.copy_from_slice(&self.x_trial);
                self.lambda = lam_trial;

                if !self.refresh_tangent(&mut eval_jacobian) {
                    return Err(Error::NonFinite);
                }

                let new_dlambda = self.tangent[n];
                let crossed_fold = (prev_dlambda > 0.0 && new_dlambda < 0.0)
                    || (prev_dlambda < 0.0 && new_dlambda > 0.0);

                // Adaptive step-size adjustment based on Newton convergence speed.
                if iters_used <= self.options.desired_iters {
                    self.step_size = (self.step_size * 1.25).min(self.options.max_step);
                } else if iters_used > self.options.desired_iters + 2 {
                    self.step_size = (self.step_size * 0.7).max(self.options.min_step);
                }

                return Ok(ContinuationStepReport {
                    lambda: self.lambda,
                    step_size: ds,
                    residual_norm: res_norm,
                    corrector_iters: iters_used,
                    dlambda_ds: new_dlambda,
                    crossed_fold,
                });
            }

            // Corrector failed: halve step size and retry until min_step is exhausted.
            if self.step_size <= self.options.min_step {
                return Err(Error::NoConvergence {
                    iterations: self.options.max_corrector_iters,
                    estimate: self.lambda,
                    residual: res_norm,
                });
            }

            self.step_size = (0.5 * self.step_size).max(self.options.min_step);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn continuation_traverses_both_folds_of_schmitt_trigger_snapback_scurve() {
        // Classic hysteresis / Schmitt-trigger S-curve: F(v, lam) = v^3 - 3 v - lam = 0.
        // Fold points occur at (v = -1, lam = +2) and (v = +1, lam = -2)!
        let f = |x: &[f64], lam: f64, out: &mut [f64]| {
            let v = x[0];
            out[0] = v * v * v - 3.0 * v - lam;
        };
        let jac = |x: &[f64], _lam: f64, fx: &mut [f64], fl: &mut [f64]| {
            let v = x[0];
            fx[0] = 3.0 * v * v - 3.0;
            fl[0] = -1.0;
        };

        // Start on lower branch at v = -2.0 -> lam = -8 + 6 = -2.0, sweeping +lam.
        let mut stepper = ContinuationStepper::new(
            &[-2.0],
            -2.0,
            1.0,
            ContinuationOptions::default()
                .with_initial_step(0.15)
                .with_step_bounds(1e-5, 0.25),
            jac,
        )
        .unwrap();

        let mut folds = 0_usize;
        let mut max_lam_first_fold = -2.0_f64;
        let mut min_lam_second_fold = f64::INFINITY;

        for _ in 0..80 {
            let rep = stepper.step(f, jac).unwrap();
            assert!(rep.residual_norm <= 1e-10);

            if rep.crossed_fold {
                folds += 1;
            }

            if folds <= 1 && rep.lambda > max_lam_first_fold {
                max_lam_first_fold = rep.lambda;
            }

            if folds >= 1 && rep.lambda < min_lam_second_fold {
                min_lam_second_fold = rep.lambda;
            }

            if stepper.state()[0] > 2.0 {
                break;
            }
        }

        // Traversed BOTH snapback folds around lam = +2 and lam = -2 and reached v > +2!
        assert_eq!(
            folds,
            2,
            "expected 2 fold traversals, saw {folds} (final v={}, lam={}, max_lam={max_lam_first_fold}, min_lam={min_lam_second_fold})",
            stepper.state()[0],
            stepper.lambda()
        );
        assert!(
            (max_lam_first_fold - 2.0).abs() < 0.05,
            "max_lam_first_fold={max_lam_first_fold}"
        );
        assert!(
            (min_lam_second_fold + 2.0).abs() < 0.05,
            "min_lam_second_fold={min_lam_second_fold}"
        );
        assert!(stepper.state()[0] > 2.0);
    }

    #[test]
    fn continuation_traverses_1d_bratu_fold_turning_point() {
        // Discretized 1D Bratu problem on [0, 1] with N = 15 interior nodes:
        // (u_{i-1} - 2 u_i + u_{i+1}) / h^2 + lam * exp(u_i) = 0, u(0) = u(1) = 0.
        // Exact turning point occurs near lam_c ≈ 3.5138 (discrete N=15 ≈ 3.505)!
        let n = 15_usize;
        let h = 1.0 / ((n + 1) as f64);
        let inv_h2 = 1.0 / (h * h);

        let f = |u: &[f64], lam: f64, out: &mut [f64]| {
            for i in 0..n {
                let left = if i == 0 { 0.0 } else { u[i - 1] };
                let right = if i + 1 == n { 0.0 } else { u[i + 1] };
                out[i] = (left - 2.0 * u[i] + right) * inv_h2 + lam * u[i].exp();
            }
        };
        let jac = |u: &[f64], lam: f64, fx: &mut [f64], fl: &mut [f64]| {
            fx.fill(0.0);

            for i in 0..n {
                let eu = u[i].exp();

                if i > 0 {
                    fx[i * n + (i - 1)] = inv_h2;
                }

                fx[i * n + i] = -2.0 * inv_h2 + lam * eu;

                if i + 1 < n {
                    fx[i * n + (i + 1)] = inv_h2;
                }

                fl[i] = eu;
            }
        };

        let u0 = vec![0.0_f64; n];
        let mut stepper = ContinuationStepper::new(
            &u0,
            0.0,
            1.0,
            ContinuationOptions::default()
                .with_initial_step(0.25)
                .with_step_bounds(1e-5, 0.5),
            jac,
        )
        .unwrap();

        let mut max_lam = 0.0_f64;
        let mut saw_fold = false;

        for _ in 0..50 {
            let rep = stepper.step(f, jac).unwrap();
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

        // Cleanly turned the Bratu critical point lambda_c ≈ 3.51 and descended on the upper branch!
        assert!(saw_fold, "failed to traverse Bratu fold turning point");
        assert!(
            (max_lam - 3.51).abs() < 0.04,
            "Bratu turning point mismatch: max_lam={max_lam}"
        );
        // Upper-branch midpoint u(0.5) > 2.0 while lambda < 2.5.
        assert!(stepper.state()[n / 2] > 2.0);
    }
}

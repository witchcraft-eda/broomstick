//! Limited-Memory Broyden (`L-Broyden`) matrix-free nonlinear system solvers
//! for large-scale $F(\mathbf{x}) = \mathbf{0}$.
//!
//! Maintains at most $m$ rank-1 secant update pairs in $O(m n)$ memory and
//! $O(m n)$ work per iteration — zero $n \times n$ dense Jacobian storage —
//! scaling cleanly to $n = 5{,}000+$ variables. Supports both Good Broyden
//! (multiplicative Sherman–Morrison inverse form) and Bad Broyden (additive
//! inverse form), optional user preconditioners $H_0$, automatic Rayleigh-quotient
//! initial scaling, and Grippo–Lampariello–Lucidi (GLL) non-monotone Armijo
//! backtracking line search.
//!
//! Pure `#![no_std]` (`alloc`-backed) with `#![forbid(unsafe_code)]`.

use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::Elementary as _;

use crate::{BroydenVariant, Error, MultiRootReport};

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let (a4, a_rem) = a.as_chunks::<4>();
    let (b4, b_rem) = b.as_chunks::<4>();
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;

    for (ac, bc) in a4.iter().zip(b4) {
        s0 += ac[0] * bc[0];
        s1 += ac[1] * bc[1];
        s2 += ac[2] * bc[2];
        s3 += ac[3] * bc[3];
    }

    let mut sum = (s0 + s1) + (s2 + s3);

    for (&x, &y) in a_rem.iter().zip(b_rem) {
        sum += x * y;
    }

    sum
}

#[inline]
fn axpy(dst: &mut [f64], src: &[f64], alpha: f64) {
    let (d4, d_rem) = dst.as_chunks_mut::<4>();
    let (s4, s_rem) = src.as_chunks::<4>();

    for (dc, sc) in d4.iter_mut().zip(s4) {
        dc[0] += alpha * sc[0];
        dc[1] += alpha * sc[1];
        dc[2] += alpha * sc[2];
        dc[3] += alpha * sc[3];
    }

    for (d, &s) in d_rem.iter_mut().zip(s_rem) {
        *d += alpha * s;
    }
}

#[inline]
fn l2_norm(v: &[f64]) -> f64 {
    dot(v, v).sqrt()
}

/// Configuration for Limited-Memory Broyden solvers ([`lbroyden_solve`],
/// [`lbroyden_solve_preconditioned`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LBroydenOptions {
    /// Good (multiplicative inverse) or Bad (additive inverse) L-Broyden update
    /// (default [`BroydenVariant::Good`]).
    pub variant: BroydenVariant,
    /// Maximum number of stored rank-1 update pairs $m \ge 1$ (default `15`).
    /// Total memory is $O(m n)$ with zero $n \times n$ matrix allocation.
    pub memory: usize,
    /// Residual Euclidean norm tolerance $\|F(\mathbf{x})\|_2 \le \text{tol}$ (default `1e-10`).
    pub tol: f64,
    /// Maximum outer iterations (default `200`).
    pub max_iterations: usize,
    /// Fallback scalar initial inverse-Jacobian scale $\gamma_0$ for $H_0 = \gamma_0 I$
    /// when `auto_scale` is `false` or directional probe is degenerate (default `1.0`).
    pub initial_scale: f64,
    /// Estimate initial scalar inverse scale $\gamma_0 = (F_0^\top J F_0) / \|J F_0\|^2$
    /// via one directional finite-difference residual probe in [`lbroyden_solve`]
    /// (default `true`).
    pub auto_scale: bool,
    /// Armijo sufficient-decrease slope parameter $c_1 \in (0, 1)$ (default `1e-4`).
    pub armijo_c1: f64,
    /// Non-monotone GLL merit watchdog history length $M \ge 1$ (default `5`).
    pub gll_memory: usize,
    /// Maximum backtracking halvings per line search (default `15`).
    pub max_line_search: usize,
}

impl Default for LBroydenOptions {
    fn default() -> Self {
        Self {
            variant: BroydenVariant::Good,
            memory: 15,
            tol: 1e-10,
            max_iterations: 200,
            initial_scale: 1.0,
            auto_scale: true,
            armijo_c1: 1e-4,
            gll_memory: 5,
            max_line_search: 15,
        }
    }
}

impl LBroydenOptions {
    /// Choose Good or Bad Limited-Memory Broyden update.
    #[must_use]
    pub const fn with_variant(mut self, variant: BroydenVariant) -> Self {
        self.variant = variant;
        self
    }

    /// Set the rank-1 history window size $m \ge 1$.
    #[must_use]
    pub const fn with_memory(mut self, memory: usize) -> Self {
        self.memory = memory;
        self
    }

    /// Set residual L2 tolerance.
    #[must_use]
    pub const fn with_tol(mut self, tol: f64) -> Self {
        self.tol = tol;
        self
    }

    /// Set maximum outer iterations.
    #[must_use]
    pub const fn with_max_iterations(mut self, max_iterations: usize) -> Self {
        self.max_iterations = max_iterations;
        self
    }

    /// Set the scalar initial inverse-Jacobian scale $\gamma_0$.
    #[must_use]
    pub const fn with_initial_scale(mut self, scale: f64) -> Self {
        self.initial_scale = scale;
        self
    }

    /// Enable or disable one-probe Rayleigh-quotient initial scaling.
    #[must_use]
    pub const fn with_auto_scale(mut self, auto_scale: bool) -> Self {
        self.auto_scale = auto_scale;
        self
    }

    fn validate(&self) -> Result<(), Error> {
        if self.memory == 0
            || !self.tol.is_finite()
            || self.tol < 0.0
            || !self.initial_scale.is_finite()
            || self.initial_scale == 0.0
            || !self.armijo_c1.is_finite()
            || self.armijo_c1 <= 0.0
            || self.armijo_c1 >= 1.0
            || self.gll_memory == 0
        {
            return Err(Error::InvalidTolerance);
        }

        Ok(())
    }
}

/// Reusable $O(m n)$ workspace for zero-warm-allocation Limited-Memory Broyden
/// nonlinear solves.
#[derive(Clone, Debug, Default)]
pub struct LBroydenWorkspace {
    dim: usize,
    memory: usize,
    /// Flat row-major `memory * dim` storage for update vectors `u_j`.
    u_hist: Vec<f64>,
    /// Flat row-major `memory * dim` storage for paired vectors `v_j` (`s_j` for Good, `y_j` for Bad).
    v_hist: Vec<f64>,
    fx: Vec<f64>,
    f_trial: Vec<f64>,
    x_trial: Vec<f64>,
    step: Vec<f64>,
    df: Vec<f64>,
    h_df: Vec<f64>,
    merit_hist: Vec<f64>,
}

impl LBroydenWorkspace {
    /// Allocate an $O(m n)$ workspace sized for dimension `dim` and history
    /// capacity `memory`.
    #[must_use]
    pub fn new(dim: usize, memory: usize) -> Self {
        let mut ws = Self::default();
        ws.ensure_capacity(dim, memory, 8);
        ws
    }

    fn ensure_capacity(&mut self, dim: usize, memory: usize, gll_memory: usize) {
        let hist_len = dim.saturating_mul(memory);

        if self.u_hist.len() < hist_len {
            self.u_hist.resize(hist_len, 0.0);
        }

        if self.v_hist.len() < hist_len {
            self.v_hist.resize(hist_len, 0.0);
        }

        if self.fx.len() < dim {
            self.fx.resize(dim, 0.0);
            self.f_trial.resize(dim, 0.0);
            self.x_trial.resize(dim, 0.0);
            self.step.resize(dim, 0.0);
            self.df.resize(dim, 0.0);
            self.h_df.resize(dim, 0.0);
        }

        if self.merit_hist.capacity() < gll_memory {
            self.merit_hist.reserve(gll_memory - self.merit_hist.len());
        }

        self.dim = dim;
        self.memory = memory;
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_lbroyden_inverse(
    u_hist: &[f64],
    v_hist: &[f64],
    n: usize,
    hist_len: usize,
    variant: BroydenVariant,
    z: &[f64],
    out: &mut [f64],
    apply_h0: &mut impl FnMut(&[f64], &mut [f64]),
) {
    apply_h0(z, out);

    match variant {
        BroydenVariant::Good => {
            // Multiplicative Good L-Broyden: r <- (I + u_j s_j^T) r for j = 0..hist_len.
            for j in 0..hist_len {
                let off = j * n;
                let sj = &v_hist[off..off + n];
                let uj = &u_hist[off..off + n];
                let alpha = dot(sj, out);
                axpy(out, uj, alpha);
            }
        }
        BroydenVariant::Bad => {
            // Additive Bad L-Broyden: r = H_0 z + sum_{j=0..hist_len} (y_j^T z) u_j.
            for j in 0..hist_len {
                let off = j * n;
                let yj = &v_hist[off..off + n];
                let uj = &u_hist[off..off + n];
                let alpha = dot(yj, z);
                axpy(out, uj, alpha);
            }
        }
    }
}

/// Solve $F(\mathbf{x}) = \mathbf{0}$ in place using matrix-free Limited-Memory
/// Broyden (`L-Broyden`) with $O(m n)$ memory and zero $n \times n$ Jacobian
/// storage.
///
/// # Errors
///
/// Rejects empty inputs, invalid options, or non-finite coordinates/residuals.
pub fn lbroyden_solve(
    x: &mut [f64],
    options: LBroydenOptions,
    mut residual: impl FnMut(&[f64], &mut [f64]),
) -> Result<MultiRootReport, Error> {
    let n = x.len();

    if n == 0 {
        return Err(Error::InvalidTolerance);
    }

    options.validate()?;

    let mut ws = LBroydenWorkspace::new(n, options.memory);

    lbroyden_solve_with_workspace(x, options, &mut ws, &mut residual)
}

/// Solve $F(\mathbf{x}) = \mathbf{0}$ in place using matrix-free Limited-Memory
/// Broyden reusing a pre-allocated [`LBroydenWorkspace`] (zero warm heap
/// allocations).
///
/// # Errors
///
/// Rejects empty inputs, invalid options, or non-finite coordinates/residuals.
pub fn lbroyden_solve_with_workspace(
    x: &mut [f64],
    options: LBroydenOptions,
    workspace: &mut LBroydenWorkspace,
    mut residual: impl FnMut(&[f64], &mut [f64]),
) -> Result<MultiRootReport, Error> {
    let n = x.len();

    if n == 0 {
        return Err(Error::InvalidTolerance);
    }

    options.validate()?;

    if !x.iter().all(|v| v.is_finite()) {
        return Err(Error::NonFinite);
    }

    workspace.ensure_capacity(n, options.memory, options.gll_memory);

    let mut gamma = options.initial_scale;
    let mut probe_evals = 0_usize;

    if options.auto_scale {
        residual(x, &mut workspace.fx[..n]);
        probe_evals += 1;

        if !workspace.fx[..n].iter().all(|v| v.is_finite()) {
            return Err(Error::NonFinite);
        }

        let f_norm = l2_norm(&workspace.fx[..n]);

        if f_norm <= options.tol {
            return Ok(MultiRootReport {
                residual_norm: f_norm,
                iterations: 0,
                evaluations: probe_evals,
                converged: true,
            });
        }

        // One directional finite-difference probe along F(x) to estimate
        // optimal scalar inverse Jacobian H_0 = gamma * I minimizing ||I - gamma J||_F along F.
        let x_norm = l2_norm(x);
        let eps = 1e-7 * x_norm.max(1.0) / f_norm;

        for i in 0..n {
            workspace.x_trial[i] = x[i] + eps * workspace.fx[i];
        }

        residual(&workspace.x_trial[..n], &mut workspace.f_trial[..n]);
        probe_evals += 1;

        if workspace.f_trial[..n].iter().all(|v| v.is_finite()) {
            let inv_eps = 1.0 / eps;

            for i in 0..n {
                workspace.df[i] = (workspace.f_trial[i] - workspace.fx[i]) * inv_eps;
            }

            let fy = dot(&workspace.fx[..n], &workspace.df[..n]);
            let yy = dot(&workspace.df[..n], &workspace.df[..n]);

            if yy > 1e-28 && fy.abs() > 1e-28 {
                let est = fy / yy;

                if est.is_finite() && est.abs() > 1e-12 && est.abs() < 1e12 {
                    gamma = est;
                }
            }
        }
    }

    let mut report =
        lbroyden_solve_preconditioned_with_workspace(x, options, workspace, residual, |z, out| {
            for (dst, &src) in out.iter_mut().zip(z) {
                *dst = gamma * src;
            }
        })?;

    report.evaluations += probe_evals;

    Ok(report)
}

/// Solve $F(\mathbf{x}) = \mathbf{0}$ in place using matrix-free Limited-Memory
/// Broyden accelerated by a caller-provided initial inverse-Jacobian action
/// `apply_h0(z, out)` ($out \approx J_0^{-1} z$, e.g. diagonal Jacobi or
/// tridiagonal Thomas preconditioner).
///
/// # Errors
///
/// Rejects empty inputs, invalid options, or non-finite coordinates/residuals.
pub fn lbroyden_solve_preconditioned(
    x: &mut [f64],
    options: LBroydenOptions,
    residual: impl FnMut(&[f64], &mut [f64]),
    apply_h0: impl FnMut(&[f64], &mut [f64]),
) -> Result<MultiRootReport, Error> {
    let n = x.len();

    if n == 0 {
        return Err(Error::InvalidTolerance);
    }

    options.validate()?;

    let mut ws = LBroydenWorkspace::new(n, options.memory);

    lbroyden_solve_preconditioned_with_workspace(x, options, &mut ws, residual, apply_h0)
}

/// Preconditioned Limited-Memory Broyden reusing a pre-allocated
/// [`LBroydenWorkspace`] for zero warm heap allocations.
///
/// # Errors
///
/// Rejects empty inputs, invalid options, or non-finite coordinates/residuals.
pub fn lbroyden_solve_preconditioned_with_workspace(
    x: &mut [f64],
    options: LBroydenOptions,
    workspace: &mut LBroydenWorkspace,
    mut residual: impl FnMut(&[f64], &mut [f64]),
    mut apply_h0: impl FnMut(&[f64], &mut [f64]),
) -> Result<MultiRootReport, Error> {
    let n = x.len();

    if n == 0 {
        return Err(Error::InvalidTolerance);
    }

    options.validate()?;

    if !x.iter().all(|v| v.is_finite()) {
        return Err(Error::NonFinite);
    }

    workspace.ensure_capacity(n, options.memory, options.gll_memory);

    let mut evals = 0_usize;
    residual(x, &mut workspace.fx[..n]);
    evals += 1;

    if !workspace.fx[..n].iter().all(|v| v.is_finite()) {
        return Err(Error::NonFinite);
    }

    let mut res_norm = l2_norm(&workspace.fx[..n]);

    if res_norm <= options.tol {
        return Ok(MultiRootReport {
            residual_norm: res_norm,
            iterations: 0,
            evaluations: evals,
            converged: true,
        });
    }

    workspace.merit_hist.clear();
    workspace.merit_hist.push(0.5 * res_norm * res_norm);

    let mut hist_len = 0_usize;

    for iter in 1..=options.max_iterations {
        // Compute quasi-Newton search direction p = -H_k * F(x_k) in O(m * n).
        apply_lbroyden_inverse(
            &workspace.u_hist,
            &workspace.v_hist,
            n,
            hist_len,
            options.variant,
            &workspace.fx[..n],
            &mut workspace.h_df[..n],
            &mut apply_h0,
        );

        for i in 0..n {
            workspace.step[i] = -workspace.h_df[i];
        }

        if !workspace.step[..n].iter().all(|v| v.is_finite()) {
            if hist_len > 0 {
                hist_len = 0;
                continue;
            }

            return Ok(MultiRootReport {
                residual_norm: res_norm,
                iterations: iter,
                evaluations: evals,
                converged: false,
            });
        }

        // Non-monotone GLL Armijo backtracking on phi(x) = 0.5 * ||F(x)||^2.
        let phi_ref = workspace
            .merit_hist
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        let mut alpha = 1.0_f64;
        let mut accepted = false;
        let mut trial_norm = f64::INFINITY;

        for _ls in 0..options.max_line_search {
            for i in 0..n {
                workspace.x_trial[i] = x[i] + alpha * workspace.step[i];
            }

            residual(&workspace.x_trial[..n], &mut workspace.f_trial[..n]);
            evals += 1;

            if workspace.f_trial[..n].iter().all(|v| v.is_finite()) {
                trial_norm = l2_norm(&workspace.f_trial[..n]);
                let phi_trial = 0.5 * trial_norm * trial_norm;

                if phi_trial <= (1.0 - 2.0 * options.armijo_c1 * alpha) * phi_ref {
                    accepted = true;
                    break;
                }
            }

            alpha *= 0.5;
        }

        if !accepted {
            if hist_len > 0 {
                // Reset secant history and retry from fresh preconditioner H_0.
                hist_len = 0;
                continue;
            }

            return Ok(MultiRootReport {
                residual_norm: res_norm,
                iterations: iter,
                evaluations: evals,
                converged: false,
            });
        }

        // Compute secant pair s_k = x_trial - x and y_k = f_trial - fx.
        for i in 0..n {
            workspace.step[i] = workspace.x_trial[i] - x[i];
            workspace.df[i] = workspace.f_trial[i] - workspace.fx[i];
        }

        x.copy_from_slice(&workspace.x_trial[..n]);
        workspace.fx[..n].copy_from_slice(&workspace.f_trial[..n]);
        res_norm = trial_norm;

        if res_norm <= options.tol {
            return Ok(MultiRootReport {
                residual_norm: res_norm,
                iterations: iter,
                evaluations: evals,
                converged: true,
            });
        }

        let phi_new = 0.5 * res_norm * res_norm;

        if workspace.merit_hist.len() == options.gll_memory {
            workspace.merit_hist.remove(0);
        }

        workspace.merit_hist.push(phi_new);

        // Compute w_k = H_k * y_k before updating history.
        apply_lbroyden_inverse(
            &workspace.u_hist,
            &workspace.v_hist,
            n,
            hist_len,
            options.variant,
            &workspace.df[..n],
            &mut workspace.h_df[..n],
            &mut apply_h0,
        );

        let push_update = match options.variant {
            BroydenVariant::Good => {
                let denom = dot(&workspace.step[..n], &workspace.h_df[..n]);
                let s_norm = l2_norm(&workspace.step[..n]);
                let w_norm = l2_norm(&workspace.h_df[..n]);

                if denom.is_finite() && denom.abs() > 1e-12 * s_norm * w_norm {
                    Some(1.0 / denom)
                } else {
                    None
                }
            }
            BroydenVariant::Bad => {
                let y_sq = dot(&workspace.df[..n], &workspace.df[..n]);

                if y_sq.is_finite() && y_sq > 1e-28 {
                    Some(1.0 / y_sq)
                } else {
                    None
                }
            }
        };

        if let Some(inv_denom) = push_update {
            if hist_len == options.memory {
                // Restart window cleanly when capacity is reached, re-evaluating
                // w_k = H_0 * y_k so the fresh factor satisfies H_1 y_k = s_k exactly.
                hist_len = 0;
                apply_h0(&workspace.df[..n], &mut workspace.h_df[..n]);

                let fresh_inv = match options.variant {
                    BroydenVariant::Good => {
                        let d = dot(&workspace.step[..n], &workspace.h_df[..n]);
                        let sn = l2_norm(&workspace.step[..n]);
                        let wn = l2_norm(&workspace.h_df[..n]);

                        if d.is_finite() && d.abs() > 1e-12 * sn * wn {
                            Some(1.0 / d)
                        } else {
                            None
                        }
                    }
                    BroydenVariant::Bad => Some(inv_denom),
                };

                if let Some(scale) = fresh_inv {
                    let off = 0_usize;

                    for i in 0..n {
                        workspace.u_hist[off + i] = (workspace.step[i] - workspace.h_df[i]) * scale;
                    }

                    match options.variant {
                        BroydenVariant::Good => {
                            workspace.v_hist[off..off + n].copy_from_slice(&workspace.step[..n]);
                        }
                        BroydenVariant::Bad => {
                            workspace.v_hist[off..off + n].copy_from_slice(&workspace.df[..n]);
                        }
                    }

                    hist_len = 1;
                }
            } else {
                let off = hist_len * n;

                for i in 0..n {
                    workspace.u_hist[off + i] = (workspace.step[i] - workspace.h_df[i]) * inv_denom;
                }

                match options.variant {
                    BroydenVariant::Good => {
                        workspace.v_hist[off..off + n].copy_from_slice(&workspace.step[..n]);
                    }
                    BroydenVariant::Bad => {
                        workspace.v_hist[off..off + n].copy_from_slice(&workspace.df[..n]);
                    }
                }

                hist_len += 1;
            }
        }
    }

    Ok(MultiRootReport {
        residual_norm: res_norm,
        iterations: options.max_iterations,
        evaluations: evals,
        converged: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn lbroyden_solves_coupled_5000d_nonlinear_system_without_dense_jacobian() {
        // Weakly coupled tridiagonal nonlinear system F_i(x) = 3 x_i + 0.25 sin(x_i)
        // - 0.5 x_{i-1} - 0.5 x_{i+1} - rhs_i = 0 for n = 5,000.
        let n = 5_000_usize;
        let residual = |v: &[f64], out: &mut [f64]| {
            for i in 0..n {
                let left = if i == 0 { 0.0 } else { v[i - 1] };
                let right = if i + 1 == n { 0.0 } else { v[i + 1] };
                let rhs = ((i as f64) * 0.01).sin();
                out[i] = 3.0 * v[i] + 0.25 * v[i].sin() - 0.5 * left - 0.5 * right - rhs;
            }
        };

        let mut x = vec![0.0_f64; n];
        let rep = lbroyden_solve(
            &mut x,
            LBroydenOptions::default()
                .with_memory(15)
                .with_tol(1e-10)
                .with_max_iterations(100),
            residual,
        )
        .unwrap();

        assert!(
            rep.converged,
            "L-Broyden did not converge: residual={}, iters={}",
            rep.residual_norm, rep.iterations
        );
        assert!(rep.residual_norm <= 1e-10);
        assert!(rep.iterations < 40);
    }
}

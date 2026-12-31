//! Farrell–Birkisson–Funke (2015) deflated Newton solver for discovering
//! multiple distinct roots of nonlinear systems $F(\mathbf{x}) = \mathbf{0}$
//! (such as all DC operating points of a bistable latch, Schmitt trigger, or
//! multi-branch equilibrium).
//!
//! Given already-discovered roots $\{\mathbf{x}_1, \dots, \mathbf{x}_m\}$,
//! defines the deflated residual
//!
//! $$G(\mathbf{x}) = \eta(\mathbf{x})\, F(\mathbf{x}), \qquad
//! \eta(\mathbf{x}) = \prod_{k=1}^{m} \left(\frac{1}{\|\mathbf{x} - \mathbf{x}_k\|_2^p} + \sigma\right)$$
//!
//! and computes the **exact Sherman–Morrison rank-1 Newton step** on $G$ using
//! a single unmodified linear solve with $J(\mathbf{x}) = F'(\mathbf{x})$:
//!
//! $$\boldsymbol{\delta}_0 = -J(\mathbf{x})^{-1} F(\mathbf{x}), \qquad
//! \mathbf{w}(\mathbf{x}) = \frac{\nabla \eta(\mathbf{x})}{\eta(\mathbf{x})}
//! = \sum_{k=1}^{m} \frac{-p}{r_k^2 (1 + \sigma r_k^p)} (\mathbf{x} - \mathbf{x}_k), \qquad
//! \boldsymbol{\delta} = \frac{\boldsymbol{\delta}_0}{1 - \mathbf{w}(\mathbf{x})^\top \boldsymbol{\delta}_0}.$$
//!
//! Pure `#![no_std]` (`alloc`-backed, with a zero-warm-allocation
//! [`DeflatedNewtonWorkspace`]) and `#![forbid(unsafe_code)]`.

use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::Elementary as _;

use crate::{Error, MultiRootReport};

/// Configuration for [`DeflatedNewton`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeflatedNewtonOptions {
    /// Deflation singularity exponent $p > 0$ (default `2.0`).
    pub power: f64,
    /// Asymptotic deflation shift $\sigma \ge 0$ (default `1.0`).
    pub shift: f64,
    /// Undeflated Euclidean residual tolerance $\|F(\mathbf{x})\|_2 \le \text{tol}$ (default `1e-10`).
    pub tol: f64,
    /// Maximum outer Newton iterations per solve (default `100`).
    pub max_iterations: usize,
    /// Armijo sufficient-decrease slope parameter $c_1 \in (0, 1)$ on
    /// $\frac{1}{2}\|G(\mathbf{x})\|_2^2$ (default `1e-4`).
    pub armijo_c1: f64,
    /// Maximum line-search backtracking halvings (default `25`).
    pub max_line_search: usize,
    /// Minimum Euclidean separation between distinct roots (default `1e-5`).
    pub min_root_separation: f64,
    /// Optional Euclidean trust cap on a single deflated step norm (default `None`).
    pub max_step_norm: Option<f64>,
    /// Finite-difference step for [`DeflatedNewton::solve_fd`] (default `1e-7`).
    pub fd_eps: f64,
}

impl Default for DeflatedNewtonOptions {
    fn default() -> Self {
        Self {
            power: 2.0,
            shift: 1.0,
            tol: 1e-10,
            max_iterations: 100,
            armijo_c1: 1e-4,
            max_line_search: 25,
            min_root_separation: 1e-5,
            max_step_norm: None,
            fd_eps: 1e-7,
        }
    }
}

impl DeflatedNewtonOptions {
    /// Set deflation power $p > 0$.
    #[inline]
    #[must_use]
    pub const fn with_power(mut self, power: f64) -> Self {
        self.power = power;
        self
    }

    /// Set deflation shift $\sigma \ge 0$.
    #[inline]
    #[must_use]
    pub const fn with_shift(mut self, shift: f64) -> Self {
        self.shift = shift;
        self
    }

    /// Set residual norm tolerance.
    #[inline]
    #[must_use]
    pub const fn with_tol(mut self, tol: f64) -> Self {
        self.tol = tol;
        self
    }

    /// Set maximum outer Newton iterations.
    #[inline]
    #[must_use]
    pub const fn with_max_iterations(mut self, max_iterations: usize) -> Self {
        self.max_iterations = max_iterations;
        self
    }

    /// Set Armijo sufficient-decrease slope parameter $c_1 \in (0, 1)$.
    #[inline]
    #[must_use]
    pub const fn with_armijo_c1(mut self, armijo_c1: f64) -> Self {
        self.armijo_c1 = armijo_c1;
        self
    }

    /// Set maximum line-search backtracking steps.
    #[inline]
    #[must_use]
    pub const fn with_max_line_search(mut self, max_line_search: usize) -> Self {
        self.max_line_search = max_line_search;
        self
    }

    /// Set minimum distinct root separation radius.
    #[inline]
    #[must_use]
    pub const fn with_min_root_separation(mut self, sep: f64) -> Self {
        self.min_root_separation = sep;
        self
    }

    /// Cap single deflated Newton step norms to `max_step_norm > 0`.
    #[inline]
    #[must_use]
    pub const fn with_max_step_norm(mut self, max_step_norm: f64) -> Self {
        self.max_step_norm = Some(max_step_norm);
        self
    }

    /// Set finite-difference step for Jacobian approximation.
    #[inline]
    #[must_use]
    pub const fn with_fd_eps(mut self, fd_eps: f64) -> Self {
        self.fd_eps = fd_eps;
        self
    }

    fn validate(&self) -> Result<(), Error> {
        if !self.power.is_finite()
            || !self.shift.is_finite()
            || !self.tol.is_finite()
            || !self.armijo_c1.is_finite()
            || !self.min_root_separation.is_finite()
            || !self.fd_eps.is_finite()
        {
            return Err(Error::InvalidTolerance);
        }

        if self.power <= 0.0
            || self.shift < 0.0
            || self.tol <= 0.0
            || self.max_iterations == 0
            || self.armijo_c1 <= 0.0
            || self.armijo_c1 >= 1.0
            || self.min_root_separation < 0.0
            || self.fd_eps <= 0.0
        {
            return Err(Error::InvalidTolerance);
        }

        if let Some(cap) = self.max_step_norm
            && (!cap.is_finite() || cap <= 0.0)
        {
            return Err(Error::InvalidTolerance);
        }

        Ok(())
    }
}

/// Reusable pre-allocated workspace for [`DeflatedNewton::solve_with_workspace`],
/// guaranteeing strictly zero heap allocations across warm solves.
#[derive(Clone, Debug)]
pub struct DeflatedNewtonWorkspace {
    dim: usize,
    f: Vec<f64>,
    f_trial: Vec<f64>,
    jac: Vec<f64>,
    lu: Vec<f64>,
    rhs: Vec<f64>,
    delta0: Vec<f64>,
    delta: Vec<f64>,
    log_grad: Vec<f64>,
    x_trial: Vec<f64>,
}

impl DeflatedNewtonWorkspace {
    /// Allocate scratch buffers for an `n`-dimensional nonlinear system.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidBounds`] if `dim == 0` or `dim * dim` overflows.
    pub fn new(dim: usize) -> Result<Self, Error> {
        if dim == 0 {
            return Err(Error::InvalidBounds);
        }

        let nn = dim.checked_mul(dim).ok_or(Error::InvalidBounds)?;

        Ok(Self {
            dim,
            f: vec![0.0; dim],
            f_trial: vec![0.0; dim],
            jac: vec![0.0; nn],
            lu: vec![0.0; nn],
            rhs: vec![0.0; dim],
            delta0: vec![0.0; dim],
            delta: vec![0.0; dim],
            log_grad: vec![0.0; dim],
            x_trial: vec![0.0; dim],
        })
    }

    /// System dimension this workspace was sized for.
    #[inline]
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }
}

/// Farrell–Birkisson–Funke (2015) deflated Newton solver with exact
/// Sherman–Morrison rank-1 linear solves and multi-root discovery.
#[derive(Clone, Copy, Debug, Default)]
pub struct DeflatedNewton;

impl DeflatedNewton {
    /// Evaluate the scalar deflation multiplier
    /// $\eta(\mathbf{x}) = \prod_{k=1}^{m} \left(\|\mathbf{x} - \mathbf{x}_k\|_2^{-p} + \sigma\right)$.
    ///
    /// Returns `1.0` when `known_roots` is empty, or `f64::INFINITY` if `x`
    /// coincides with a known root.
    #[inline]
    #[must_use]
    pub fn deflation_factor<K: AsRef<[f64]>>(
        x: &[f64],
        known_roots: &[K],
        power: f64,
        shift: f64,
    ) -> f64 {
        let mut eta = 1.0_f64;

        for root in known_roots {
            let dist = l2_dist(x, root.as_ref());

            if dist == 0.0 {
                return f64::INFINITY;
            }

            let term = dist.powf(-power) + shift;
            eta *= term;
        }

        eta
    }

    /// Write the logarithmic deflation gradient
    /// $\mathbf{w}(\mathbf{x}) = \eta(\mathbf{x})^{-1} \nabla \eta(\mathbf{x})
    /// = \sum_{k=1}^{m} \frac{-p}{r_k^2 (1 + \sigma r_k^p)} (\mathbf{x} - \mathbf{x}_k)$
    /// into `out` with zero heap allocation.
    ///
    /// Returns `false` if `x` coincides with a known root ($r_k = 0$).
    #[inline]
    pub fn deflation_log_grad_into<K: AsRef<[f64]>>(
        x: &[f64],
        known_roots: &[K],
        power: f64,
        shift: f64,
        out: &mut [f64],
    ) -> bool {
        out.fill(0.0);

        for root in known_roots {
            let r_slice = root.as_ref();
            let dist_sq = l2_dist_sq(x, r_slice);

            if dist_sq <= 1e-300 {
                return false;
            }

            let dist = dist_sq.sqrt();
            let denom = dist_sq * (1.0 + shift * dist.powf(power));

            if !denom.is_finite() || denom <= 1e-300 {
                return false;
            }

            let coeff = -power / denom;

            for i in 0..x.len() {
                out[i] += coeff * (x[i] - r_slice[i]);
            }
        }

        true
    }

    /// Compute the exact Sherman–Morrison rank-1 deflated Newton step
    /// $\boldsymbol{\delta} = \frac{\boldsymbol{\delta}_0}{1 - \mathbf{w}^\top \boldsymbol{\delta}_0}$
    /// into `out` from the undeflated Newton step $\boldsymbol{\delta}_0 = -J^{-1} F$
    /// and logarithmic deflation gradient $\mathbf{w} = \eta^{-1}\nabla\eta$.
    ///
    /// Returns `Some(tau)` where `tau = 1 / (1 - w^T delta0)`, or `None` if
    /// the rank-1 denominator is singular (`|1 - w^T delta0| <= 1e-14`).
    #[inline]
    pub fn deflated_step_from_newton(
        delta0: &[f64],
        log_grad: &[f64],
        out: &mut [f64],
    ) -> Option<f64> {
        let w_dot_d0 = dot(log_grad, delta0);
        let denom = 1.0 - w_dot_d0;

        if !denom.is_finite() || denom.abs() <= 1e-14 {
            return None;
        }

        let tau = 1.0 / denom;

        for i in 0..delta0.len() {
            out[i] = tau * delta0[i];
        }

        Some(tau)
    }

    /// Solve $G(\mathbf{x}) = \eta(\mathbf{x}) F(\mathbf{x}) = \mathbf{0}$ in
    /// place starting from `x`, using a pre-allocated [`DeflatedNewtonWorkspace`]
    /// with strictly zero heap allocations.
    ///
    /// `eval_f(x, f_out)` writes $F(\mathbf{x})$ into `f_out`;
    /// `eval_jac(x, jac_out)` writes the row-major $n \times n$ Jacobian
    /// $J(\mathbf{x})$ into `jac_out`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidTolerance`] on invalid options,
    /// [`Error::InvalidBounds`] if `x.len() != ws.dim()` or any known root
    /// length mismatches, or [`Error::NonFinite`] if the initial point is
    /// non-finite.
    pub fn solve_with_workspace<K, F, J>(
        ws: &mut DeflatedNewtonWorkspace,
        x: &mut [f64],
        known_roots: &[K],
        mut eval_f: F,
        mut eval_jac: J,
        options: DeflatedNewtonOptions,
    ) -> Result<MultiRootReport, Error>
    where
        K: AsRef<[f64]>,
        F: FnMut(&[f64], &mut [f64]),
        J: FnMut(&[f64], &mut [f64]),
    {
        options.validate()?;

        let n = ws.dim;

        if x.len() != n {
            return Err(Error::InvalidBounds);
        }

        for root in known_roots {
            if root.as_ref().len() != n {
                return Err(Error::InvalidBounds);
            }
        }

        if !x.iter().all(|v| v.is_finite()) {
            return Err(Error::NonFinite);
        }

        // If starting right on top of a deflated root, abort cleanly.
        for root in known_roots {
            if l2_dist(x, root.as_ref()) <= 1e-14 {
                return Ok(MultiRootReport {
                    residual_norm: f64::INFINITY,
                    iterations: 0,
                    evaluations: 0,
                    converged: false,
                });
            }
        }

        eval_f(x, &mut ws.f);
        let mut evaluations = 1_usize;

        if !ws.f.iter().all(|v| v.is_finite()) {
            return Err(Error::NonFinite);
        }

        let mut f_norm = l2_norm(&ws.f);

        if f_norm <= options.tol && is_far_from_known(x, known_roots, options.min_root_separation) {
            return Ok(MultiRootReport {
                residual_norm: f_norm,
                iterations: 0,
                evaluations,
                converged: true,
            });
        }

        let mut iterations = 0_usize;

        for iter in 1..=options.max_iterations {
            iterations = iter;

            let eta = Self::deflation_factor(x, known_roots, options.power, options.shift);

            if !eta.is_finite()
                || !Self::deflation_log_grad_into(
                    x,
                    known_roots,
                    options.power,
                    options.shift,
                    &mut ws.log_grad,
                )
            {
                break;
            }

            eval_jac(x, &mut ws.jac);

            if !ws.jac.iter().all(|v| v.is_finite()) {
                break;
            }

            ws.lu.copy_from_slice(&ws.jac);

            for i in 0..n {
                ws.rhs[i] = -ws.f[i];
            }

            let solved_undeflated =
                solve_dense_lu_in_place(n, &mut ws.lu, &mut ws.rhs, &mut ws.delta0);

            let have_step = if solved_undeflated {
                if let Some(_tau) =
                    Self::deflated_step_from_newton(&ws.delta0, &ws.log_grad, &mut ws.delta)
                {
                    true
                } else {
                    // Codimension-1 Sherman–Morrison singularity: fall back to steepest
                    // descent of phi_G = 0.5 * ||eta F||^2.
                    compute_deflated_steepest_descent(
                        n,
                        &ws.jac,
                        &ws.f,
                        &ws.log_grad,
                        eta,
                        &mut ws.delta,
                    )
                }
            } else {
                // Singular J(x): regularized gradient step on deflated merit.
                compute_deflated_steepest_descent(
                    n,
                    &ws.jac,
                    &ws.f,
                    &ws.log_grad,
                    eta,
                    &mut ws.delta,
                )
            };

            if !have_step || !ws.delta.iter().all(|v| v.is_finite()) {
                break;
            }

            // Optional trust cap preserving step direction.
            if let Some(cap) = options.max_step_norm {
                let d_norm = l2_norm(&ws.delta);

                if d_norm > cap {
                    let s = cap / d_norm;

                    for slot in &mut ws.delta {
                        *slot *= s;
                    }
                }
            }

            let g_norm = eta * f_norm;
            let merit_curr = 0.5 * g_norm * g_norm;

            // Exact directional derivative nabla(0.5 ||G||^2)^T delta = G^T J_G delta.
            let mut dir_deriv = 0.0_f64;
            let w_dot_delta = dot(&ws.log_grad, &ws.delta);

            for i in 0..n {
                let mut j_delta_i = 0.0_f64;
                let row = i * n;

                for j in 0..n {
                    j_delta_i += ws.jac[row + j] * ws.delta[j];
                }

                let jg_delta_i = eta * (j_delta_i + ws.f[i] * w_dot_delta);
                dir_deriv += (eta * ws.f[i]) * jg_delta_i;
            }

            let mut alpha = 1.0_f64;
            let mut accepted = false;

            for _ in 0..=options.max_line_search {
                for i in 0..n {
                    ws.x_trial[i] = x[i] + alpha * ws.delta[i];
                }

                let eta_trial =
                    Self::deflation_factor(&ws.x_trial, known_roots, options.power, options.shift);

                if eta_trial.is_finite() {
                    eval_f(&ws.x_trial, &mut ws.f_trial);
                    evaluations += 1;

                    if ws.f_trial.iter().all(|v| v.is_finite()) {
                        let f_trial_norm = l2_norm(&ws.f_trial);
                        let g_trial_norm = eta_trial * f_trial_norm;
                        let merit_trial = 0.5 * g_trial_norm * g_trial_norm;

                        let target = if dir_deriv < 0.0 {
                            merit_curr + options.armijo_c1 * alpha * dir_deriv
                        } else {
                            merit_curr
                        };

                        if merit_trial <= target || f_trial_norm <= options.tol {
                            x.copy_from_slice(&ws.x_trial);
                            ws.f.copy_from_slice(&ws.f_trial);
                            f_norm = f_trial_norm;
                            accepted = true;
                            break;
                        }
                    }
                }

                alpha *= 0.5;
            }

            if !accepted {
                break;
            }

            if f_norm <= options.tol
                && is_far_from_known(x, known_roots, options.min_root_separation)
            {
                return Ok(MultiRootReport {
                    residual_norm: f_norm,
                    iterations,
                    evaluations,
                    converged: true,
                });
            }
        }

        let converged =
            f_norm <= options.tol && is_far_from_known(x, known_roots, options.min_root_separation);

        Ok(MultiRootReport {
            residual_norm: f_norm,
            iterations,
            evaluations,
            converged,
        })
    }

    /// Solve $G(\mathbf{x}) = \eta(\mathbf{x}) F(\mathbf{x}) = \mathbf{0}$
    /// starting from `x0` with analytical residual and Jacobian callbacks.
    ///
    /// # Errors
    ///
    /// Propagates validation errors from [`Self::solve_with_workspace`].
    pub fn solve<K, F, J>(
        x0: &[f64],
        known_roots: &[K],
        eval_f: F,
        eval_jac: J,
        options: DeflatedNewtonOptions,
    ) -> Result<(Vec<f64>, MultiRootReport), Error>
    where
        K: AsRef<[f64]>,
        F: FnMut(&[f64], &mut [f64]),
        J: FnMut(&[f64], &mut [f64]),
    {
        let mut ws = DeflatedNewtonWorkspace::new(x0.len())?;
        let mut x = x0.to_vec();
        let report =
            Self::solve_with_workspace(&mut ws, &mut x, known_roots, eval_f, eval_jac, options)?;

        Ok((x, report))
    }

    /// Solve $G(\mathbf{x}) = \eta(\mathbf{x}) F(\mathbf{x}) = \mathbf{0}$
    /// using central finite differences for $J(\mathbf{x})$.
    ///
    /// # Errors
    ///
    /// Propagates validation errors from [`Self::solve_with_workspace`].
    pub fn solve_fd<K, F>(
        x0: &[f64],
        known_roots: &[K],
        eval_f: F,
        options: DeflatedNewtonOptions,
    ) -> Result<(Vec<f64>, MultiRootReport), Error>
    where
        K: AsRef<[f64]>,
        F: FnMut(&[f64], &mut [f64]),
    {
        options.validate()?;

        let n = x0.len();
        let mut ws = DeflatedNewtonWorkspace::new(n)?;
        let mut x = x0.to_vec();
        let mut x_pert = vec![0.0_f64; n];
        let mut f_plus = vec![0.0_f64; n];
        let mut f_minus = vec![0.0_f64; n];
        let eps = options.fd_eps;
        let eval_cell = core::cell::RefCell::new(eval_f);

        let report = Self::solve_with_workspace(
            &mut ws,
            &mut x,
            known_roots,
            |xv, fout| (eval_cell.borrow_mut())(xv, fout),
            |xv, jout| {
                x_pert.copy_from_slice(xv);

                for j in 0..n {
                    let h = eps * 1.0_f64.max(xv[j].abs());
                    let orig = x_pert[j];

                    x_pert[j] = orig + h;
                    (eval_cell.borrow_mut())(&x_pert, &mut f_plus);

                    x_pert[j] = orig - h;
                    (eval_cell.borrow_mut())(&x_pert, &mut f_minus);

                    x_pert[j] = orig;
                    let inv_2h = 0.5 / h;

                    for i in 0..n {
                        jout[i * n + j] = (f_plus[i] - f_minus[i]) * inv_2h;
                    }
                }
            },
            options,
        )?;

        Ok((x, report))
    }

    /// Systematically discover up to `max_roots` distinct roots of
    /// $F(\mathbf{x}) = \mathbf{0}$ by repeatedly deflating each newly found
    /// root and re-launching deflated Newton from `seeds`.
    ///
    /// Each seed is re-attempted after finding a root (with deflation excluding
    /// all previously found roots) so even a single initial guess can discover
    /// multiple branches of a bistable or multi-equilibrium system.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidBounds`] if `seeds` is empty or any seed has zero
    /// or mismatched dimension, [`Error::InvalidTolerance`] on invalid options,
    /// or [`Error::NonFinite`] if any seed contains non-finite entries.
    pub fn discover_roots<S, F, J>(
        seeds: &[S],
        max_roots: usize,
        mut eval_f: F,
        mut eval_jac: J,
        options: DeflatedNewtonOptions,
    ) -> Result<Vec<Vec<f64>>, Error>
    where
        S: AsRef<[f64]>,
        F: FnMut(&[f64], &mut [f64]),
        J: FnMut(&[f64], &mut [f64]),
    {
        options.validate()?;

        if seeds.is_empty() {
            return Err(Error::InvalidBounds);
        }

        let dim = seeds[0].as_ref().len();

        if dim == 0 {
            return Err(Error::InvalidBounds);
        }

        for seed in seeds {
            let s = seed.as_ref();

            if s.len() != dim {
                return Err(Error::InvalidBounds);
            }

            if !s.iter().all(|v| v.is_finite()) {
                return Err(Error::NonFinite);
            }
        }

        if max_roots == 0 {
            return Ok(Vec::new());
        }

        let mut ws = DeflatedNewtonWorkspace::new(dim)?;
        let mut discovered: Vec<Vec<f64>> = Vec::new();
        let mut x_work = vec![0.0_f64; dim];

        for seed in seeds {
            if discovered.len() >= max_roots {
                break;
            }

            // Re-try the same seed while deflation continues peeling off new roots.
            let mut local_attempts = 0_usize;

            while discovered.len() < max_roots && local_attempts < max_roots {
                local_attempts += 1;
                x_work.copy_from_slice(seed.as_ref());

                // If seed coincides with an already-found root, nudge slightly so deflation is finite.
                if !is_far_from_known(&x_work, &discovered, 1e-12) {
                    let nudge = (1e-3 * (local_attempts as f64)).max(1e-3);

                    for (i, slot) in x_work.iter_mut().enumerate() {
                        let sign = if (i + local_attempts).is_multiple_of(2) {
                            1.0
                        } else {
                            -1.0
                        };
                        *slot += sign * nudge * (1.0 + slot.abs());
                    }
                }

                let report = Self::solve_with_workspace(
                    &mut ws,
                    &mut x_work,
                    &discovered,
                    &mut eval_f,
                    &mut eval_jac,
                    options,
                )?;

                if report.converged
                    && is_far_from_known(&x_work, &discovered, options.min_root_separation)
                {
                    discovered.push(x_work.clone());
                } else {
                    break;
                }
            }
        }

        Ok(discovered)
    }
}

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

#[inline]
fn l2_norm(v: &[f64]) -> f64 {
    dot(v, v).sqrt()
}

#[inline]
fn l2_dist_sq(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = x - y;
            d * d
        })
        .sum()
}

#[inline]
fn l2_dist(a: &[f64], b: &[f64]) -> f64 {
    l2_dist_sq(a, b).sqrt()
}

#[inline]
fn is_far_from_known<K: AsRef<[f64]>>(x: &[f64], known: &[K], sep: f64) -> bool {
    let sep_sq = sep * sep;

    known
        .iter()
        .all(|root| l2_dist_sq(x, root.as_ref()) > sep_sq)
}

/// Zero-allocation in-place Gaussian elimination with partial pivoting solving
/// `A x = b`, overwriting `a` and `b` and writing the solution to `x`.
fn solve_dense_lu_in_place(n: usize, a: &mut [f64], b: &mut [f64], x: &mut [f64]) -> bool {
    for k in 0..n {
        let mut piv_row = k;
        let mut piv_abs = a[k * n + k].abs();

        for i in (k + 1)..n {
            let v = a[i * n + k].abs();

            if v > piv_abs {
                piv_abs = v;
                piv_row = i;
            }
        }

        if !piv_abs.is_finite() || piv_abs <= 1e-14 {
            return false;
        }

        if piv_row != k {
            for j in k..n {
                a.swap(k * n + j, piv_row * n + j);
            }

            b.swap(k, piv_row);
        }

        let piv = a[k * n + k];

        for i in (k + 1)..n {
            let factor = a[i * n + k] / piv;
            a[i * n + k] = 0.0;

            for j in (k + 1)..n {
                a[i * n + j] -= factor * a[k * n + j];
            }

            b[i] -= factor * b[k];
        }
    }

    for k in (0..n).rev() {
        let mut rhs = b[k];

        for j in (k + 1)..n {
            rhs -= a[k * n + j] * x[j];
        }

        let val = rhs / a[k * n + k];

        if !val.is_finite() {
            return false;
        }

        x[k] = val;
    }

    true
}

/// Fallback scaled steepest-descent direction for $\frac{1}{2}\|G(\mathbf{x})\|_2^2$
/// when $J$ or the Sherman–Morrison rank-1 factor is singular.
fn compute_deflated_steepest_descent(
    n: usize,
    jac: &[f64],
    f: &[f64],
    log_grad: &[f64],
    eta: f64,
    out: &mut [f64],
) -> bool {
    let f_sq = dot(f, f);

    for j in 0..n {
        let mut jt_f = 0.0_f64;

        for i in 0..n {
            jt_f += jac[i * n + j] * f[i];
        }

        // grad(0.5 ||eta F||^2) = eta^2 * (J^T F + ||F||^2 * w).
        out[j] = -(jt_f + f_sq * log_grad[j]);
    }

    let grad_norm = l2_norm(out);

    if !grad_norm.is_finite() || grad_norm <= 1e-300 || !eta.is_finite() {
        return false;
    }

    let step_scale = (f_sq.sqrt() / grad_norm).min(1.0);

    for slot in out.iter_mut() {
        *slot *= step_scale;
    }

    true
}

//! Gradient-accelerated structural reliability methods (`FORM` and `SORM`) for
//! rare-event ($4\sigma$–$6\sigma$) failure probability analysis.
//!
//! Operates on a smooth limit-state function $g(\mathbf{u})$ in standard normal
//! $u$-space ($\mathbf{u} \sim \mathcal{N}(\mathbf{0}, I_d)$) with safe domain
//! $g(\mathbf{u}) > 0$ and failure domain $g(\mathbf{u}) \le 0$:
//!
//! - [`form_hlrf`]: Classical Hasofer–Lind–Rackwitz–Fiessler (HLRF) algorithm
//!   locating the most probable failure point (MPP) $\mathbf{u}^*$.
//! - [`form_ihlrf`]: Zhang–Der Kiureghian (1995) improved HLRF (iHLRF) with
//!   exact-descent merit function $m(\mathbf{u}) = \frac{1}{2}\|\mathbf{u}\|_2^2 + c|g(\mathbf{u})|$
//!   and Armijo backtracking line search.
//! - [`form_ihlrf_independent`]: Maps arbitrary independent marginal
//!   [`ContinuousDistribution`] inputs into $u$-space via the Rosenblatt / Nataf
//!   isoprobabilistic transform with exact chain-rule gradients.
//! - [`sorm_breitung`] & [`sorm_breitung_fd`]: Second-Order Reliability Method
//!   extracting exact principal curvatures $\kappa_1, \dots, \kappa_{d-1}$ of
//!   the limit-state surface at $\mathbf{u}^*$ via orthogonal Householder
//!   rotation of $\nabla^2 g(\mathbf{u}^*) / \|\nabla g(\mathbf{u}^*)\|_2$ into
//!   the tangent hyperplane, returning both Breitung's asymptotic probability
//!   and the Hohenbichler–Rackwitz inverse-Mills-ratio refinement.
//!
//! Pure `#![no_std]` (`alloc`-backed) with `#![forbid(unsafe_code)]`.

use alloc::vec;
use alloc::vec::Vec;
use core::f64::consts::{FRAC_1_SQRT_2, FRAC_2_PI};

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::Elementary as _;
use broomstick_core::special::{erfcx, normal_cdf, normal_inv_cdf};

use crate::multivariate::jacobi_symmetric_eigen;
use crate::{ContinuousDistribution, Normal, StatsError};

/// Configuration for [`form_hlrf`], [`form_ihlrf`], and [`form_ihlrf_independent`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FormOptions {
    /// Maximum outer HLRF / iHLRF iterations (default `100`).
    pub max_iterations: usize,
    /// Absolute limit-state tolerance $|g(\mathbf{u}^*)| \le \text{tol\_g}$ (default `1e-9`).
    pub tol_g: f64,
    /// Design-point step and optimality tolerance (default `1e-9`).
    pub tol_u: f64,
    /// Armijo sufficient-decrease slope parameter $c_1 \in (0, 1)$ for iHLRF (default `1e-4`).
    pub armijo_c: f64,
    /// Backtracking step shrink factor $\rho \in (0, 1)$ for iHLRF (default `0.5`).
    pub step_shrink: f64,
    /// Maximum backtracking steps per iHLRF iteration (default `30`).
    pub max_line_search: usize,
    /// Penalty multiplier $> 1$ for the Zhang–Der Kiureghian merit function (default `2.0`).
    pub merit_penalty_factor: f64,
}

impl Default for FormOptions {
    fn default() -> Self {
        Self {
            max_iterations: 100,
            tol_g: 1e-9,
            tol_u: 1e-9,
            armijo_c: 1e-4,
            step_shrink: 0.5,
            max_line_search: 30,
            merit_penalty_factor: 2.0,
        }
    }
}

impl FormOptions {
    /// Set maximum outer iterations.
    #[must_use]
    pub const fn with_max_iterations(mut self, max_iterations: usize) -> Self {
        self.max_iterations = max_iterations;
        self
    }

    /// Set limit-state residual tolerance.
    #[must_use]
    pub const fn with_tol_g(mut self, tol_g: f64) -> Self {
        self.tol_g = tol_g;
        self
    }

    /// Set design-point step and orthogonality tolerance.
    #[must_use]
    pub const fn with_tol_u(mut self, tol_u: f64) -> Self {
        self.tol_u = tol_u;
        self
    }

    /// Set Armijo sufficient-decrease slope parameter $c_1 \in (0, 1)$.
    #[must_use]
    pub const fn with_armijo_c(mut self, armijo_c: f64) -> Self {
        self.armijo_c = armijo_c;
        self
    }

    /// Set backtracking shrink factor $\rho \in (0, 1)$.
    #[must_use]
    pub const fn with_step_shrink(mut self, step_shrink: f64) -> Self {
        self.step_shrink = step_shrink;
        self
    }

    /// Set maximum line-search backtrack steps.
    #[must_use]
    pub const fn with_max_line_search(mut self, max_line_search: usize) -> Self {
        self.max_line_search = max_line_search;
        self
    }

    /// Set Zhang–Der Kiureghian merit penalty factor ($> 1$).
    #[must_use]
    pub const fn with_merit_penalty_factor(mut self, factor: f64) -> Self {
        self.merit_penalty_factor = factor;
        self
    }

    fn validate(&self) -> Result<(), StatsError> {
        if self.max_iterations == 0 {
            return Err(StatsError::InvalidSampleCount);
        }

        if !self.tol_g.is_finite()
            || !self.tol_u.is_finite()
            || !self.armijo_c.is_finite()
            || !self.step_shrink.is_finite()
            || !self.merit_penalty_factor.is_finite()
        {
            return Err(StatsError::InvalidParameter);
        }

        if self.tol_g <= 0.0
            || self.tol_u <= 0.0
            || self.armijo_c <= 0.0
            || self.armijo_c >= 1.0
            || self.step_shrink <= 0.0
            || self.step_shrink >= 1.0
            || self.merit_penalty_factor <= 1.0
        {
            return Err(StatsError::InvalidParameter);
        }

        Ok(())
    }
}

/// First-Order Reliability Method (`FORM`) solution summary.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FormReport {
    /// Signed Hasofer–Lind reliability index $\beta = \boldsymbol{\alpha}^\top \mathbf{u}^*$.
    pub beta: f64,
    /// First-order failure probability $P_f = \Phi(-\beta)$.
    pub failure_prob: f64,
    /// Most probable failure point (design point) $\mathbf{u}^*$ in standard normal space.
    pub u_star: Vec<f64>,
    /// Unit direction cosines $\boldsymbol{\alpha} = -\nabla g(\mathbf{u}^*) / \|\nabla g(\mathbf{u}^*)\|_2$
    /// pointing toward the failure domain.
    pub alpha: Vec<f64>,
    /// Importance factors $\alpha_i^2$ (non-negative sensitivities summing to `1.0`).
    pub importance: Vec<f64>,
    /// Limit-state value $g(\mathbf{u}^*)$ at the design point.
    pub limit_state: f64,
    /// Number of outer iterations performed.
    pub iterations: usize,
    /// Total limit-state + gradient evaluations performed.
    pub evaluations: usize,
    /// Whether both limit-state and optimality tolerances were satisfied.
    pub converged: bool,
}

/// Second-Order Reliability Method (`SORM`) curvature-corrected summary.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SormReport {
    /// Underlying FORM reliability index $\beta$.
    pub beta_form: f64,
    /// Underlying FORM failure probability $\Phi(-\beta)$.
    pub form_prob: f64,
    /// Breitung (1984) asymptotic failure probability
    /// $\Phi(-\beta) \prod_{i=1}^{d-1} (1 + \beta \kappa_i)^{-1/2}$.
    pub breitung_prob: f64,
    /// Equivalent normal reliability index $-\Phi^{-1}(P_f^{\text{Breitung}})$.
    pub breitung_beta: f64,
    /// Hohenbichler–Rackwitz (1988) refined failure probability
    /// $\Phi(-\beta) \prod_{i=1}^{d-1} (1 + \psi(\beta) \kappa_i)^{-1/2}$,
    /// where $\psi(\beta) = \phi(\beta)/\Phi(-\beta)$ is the inverse Mills ratio.
    pub hohenbichler_rackwitz_prob: f64,
    /// Equivalent normal reliability index $-\Phi^{-1}(P_f^{\text{HR}})$.
    pub hohenbichler_rackwitz_beta: f64,
    /// Principal curvatures $\kappa_1, \dots, \kappa_{d-1}$ of the limit-state
    /// hypersurface at $\mathbf{u}^*$ (sorted descending).
    pub curvatures: Vec<f64>,
    /// Breitung multiplicative curvature correction factor.
    pub curvature_factor_breitung: f64,
    /// Hohenbichler–Rackwitz multiplicative curvature correction factor.
    pub curvature_factor_hr: f64,
}

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

#[inline]
fn norm2(v: &[f64]) -> f64 {
    dot(v, v).sqrt()
}

fn check_convergence(
    u: &[f64],
    alpha: &[f64],
    g: f64,
    step_norm: f64,
    options: &FormOptions,
) -> bool {
    let beta_proj = dot(alpha, u);
    let mut perp_sq = 0.0_f64;

    for i in 0..u.len() {
        let diff = u[i] - beta_proj * alpha[i];
        perp_sq += diff * diff;
    }

    let u_scale = 1.0_f64.max(norm2(u));
    let perp_norm = perp_sq.sqrt();

    g.abs() <= options.tol_g
        && perp_norm <= options.tol_u * u_scale
        && step_norm <= options.tol_u * u_scale
}

fn build_form_report(
    u: Vec<f64>,
    grad: &[f64],
    g: f64,
    iterations: usize,
    evaluations: usize,
    converged: bool,
) -> Result<FormReport, StatsError> {
    let g_norm = norm2(grad);

    if !g_norm.is_finite() || g_norm == 0.0 {
        return Err(StatsError::InvalidParameter);
    }

    let alpha: Vec<f64> = grad.iter().map(|&gi| -gi / g_norm).collect();
    let importance: Vec<f64> = alpha.iter().map(|&a| a * a).collect();
    let beta = dot(&alpha, &u);
    let failure_prob = normal_cdf(-beta).clamp(0.0, 1.0);

    Ok(FormReport {
        beta,
        failure_prob,
        u_star: u,
        alpha,
        importance,
        limit_state: g,
        iterations,
        evaluations,
        converged,
    })
}

/// Locate the FORM design point using the classical Hasofer–Lind–Rackwitz–Fiessler
/// (`HLRF`) iteration in standard normal $u$-space.
///
/// `eval_g_and_grad(u, grad_out)` writes $\nabla g(\mathbf{u})$ into `grad_out`
/// and returns $g(\mathbf{u})$ (with failure defined as $g(\mathbf{u}) \le 0$).
///
/// # Errors
///
/// Returns [`StatsError::InvalidDimension`] if `u0` is empty,
/// [`StatsError::InvalidSampleCount`] if `options.max_iterations == 0`, or
/// [`StatsError::InvalidParameter`] if inputs, options, limit-state values, or
/// gradients are non-finite or vanish at an iterate.
pub fn form_hlrf<F>(
    u0: &[f64],
    mut eval_g_and_grad: F,
    options: FormOptions,
) -> Result<FormReport, StatsError>
where
    F: FnMut(&[f64], &mut [f64]) -> f64,
{
    let dim = u0.len();

    if dim == 0 {
        return Err(StatsError::InvalidDimension {
            requested: 0,
            max: usize::MAX,
        });
    }

    options.validate()?;

    if !u0.iter().all(|v| v.is_finite()) {
        return Err(StatsError::InvalidParameter);
    }

    let mut u = u0.to_vec();
    let mut grad = vec![0.0_f64; dim];
    let mut alpha = vec![0.0_f64; dim];
    let mut u_next = vec![0.0_f64; dim];

    let mut g = eval_g_and_grad(&u, &mut grad);
    let mut evaluations = 1_usize;

    if !g.is_finite() || !grad.iter().all(|v| v.is_finite()) {
        return Err(StatsError::InvalidParameter);
    }

    let mut converged = false;
    let mut iterations = 0_usize;

    for iter in 1..=options.max_iterations {
        let g_norm = norm2(&grad);

        if !g_norm.is_finite() || g_norm <= 1e-300 {
            return Err(StatsError::InvalidParameter);
        }

        for i in 0..dim {
            alpha[i] = -grad[i] / g_norm;
        }

        let target_beta = dot(&alpha, &u) + g / g_norm;
        let mut step_sq = 0.0_f64;

        for i in 0..dim {
            u_next[i] = target_beta * alpha[i];
            let d = u_next[i] - u[i];
            step_sq += d * d;
        }

        let step_norm = step_sq.sqrt();
        u.copy_from_slice(&u_next);
        iterations = iter;

        g = eval_g_and_grad(&u, &mut grad);
        evaluations += 1;

        if !g.is_finite() || !grad.iter().all(|v| v.is_finite()) {
            return Err(StatsError::InvalidParameter);
        }

        let new_g_norm = norm2(&grad);

        if !new_g_norm.is_finite() || new_g_norm <= 1e-300 {
            return Err(StatsError::InvalidParameter);
        }

        for i in 0..dim {
            alpha[i] = -grad[i] / new_g_norm;
        }

        if check_convergence(&u, &alpha, g, step_norm, &options) {
            converged = true;
            break;
        }
    }

    build_form_report(u, &grad, g, iterations, evaluations, converged)
}

/// Locate the FORM design point using the Zhang–Der Kiureghian (1995) improved
/// HLRF (`iHLRF`) algorithm with merit-function Armijo backtracking line search.
///
/// Guarantees global descent on strongly nonlinear or concave limit-state
/// surfaces where undamped HLRF oscillates or diverges.
///
/// `eval_g_and_grad(u, grad_out)` writes $\nabla g(\mathbf{u})$ into `grad_out`
/// and returns $g(\mathbf{u})$ (with failure defined as $g(\mathbf{u}) \le 0$).
///
/// # Errors
///
/// Returns [`StatsError::InvalidDimension`] if `u0` is empty,
/// [`StatsError::InvalidSampleCount`] if `options.max_iterations == 0`, or
/// [`StatsError::InvalidParameter`] if inputs, options, limit-state values, or
/// gradients are non-finite or vanish at an iterate.
pub fn form_ihlrf<F>(
    u0: &[f64],
    mut eval_g_and_grad: F,
    options: FormOptions,
) -> Result<FormReport, StatsError>
where
    F: FnMut(&[f64], &mut [f64]) -> f64,
{
    let dim = u0.len();

    if dim == 0 {
        return Err(StatsError::InvalidDimension {
            requested: 0,
            max: usize::MAX,
        });
    }

    options.validate()?;

    if !u0.iter().all(|v| v.is_finite()) {
        return Err(StatsError::InvalidParameter);
    }

    let mut u = u0.to_vec();
    let mut grad = vec![0.0_f64; dim];
    let mut alpha = vec![0.0_f64; dim];
    let mut dir = vec![0.0_f64; dim];
    let mut u_trial = vec![0.0_f64; dim];
    let mut grad_trial = vec![0.0_f64; dim];

    let mut g = eval_g_and_grad(&u, &mut grad);
    let mut evaluations = 1_usize;

    if !g.is_finite() || !grad.iter().all(|v| v.is_finite()) {
        return Err(StatsError::InvalidParameter);
    }

    let mut converged = false;
    let mut iterations = 0_usize;

    for iter in 1..=options.max_iterations {
        let g_norm = norm2(&grad);

        if !g_norm.is_finite() || g_norm <= 1e-300 {
            return Err(StatsError::InvalidParameter);
        }

        for i in 0..dim {
            alpha[i] = -grad[i] / g_norm;
        }

        if iter == 1 && check_convergence(&u, &alpha, g, 0.0, &options) {
            converged = true;
            break;
        }

        let target_beta = dot(&alpha, &u) + g / g_norm;

        for i in 0..dim {
            dir[i] = target_beta * alpha[i] - u[i];
        }

        let dir_norm = norm2(&dir);

        if dir_norm <= 1e-15 * 1.0_f64.max(norm2(&u)) && g.abs() <= options.tol_g {
            converged = true;
            iterations = iter;
            break;
        }

        let u_norm = norm2(&u);
        let u_hlrf_norm = target_beta.abs();
        let u_dot_d = dot(&u, &dir);

        // Choose Zhang–Der Kiureghian merit penalty c guaranteeing strict descent.
        let mut c = options.merit_penalty_factor * (u_norm.max(u_hlrf_norm) / g_norm) + 1.0;

        if g.abs() > 0.0 {
            let min_c = (u_dot_d / g.abs()).max(0.0);

            if c <= min_c {
                c = options.merit_penalty_factor * min_c + 1.0;
            }
        }

        let merit_curr = 0.5 * dot(&u, &u) + c * g.abs();
        let d_merit = u_dot_d - c * g.abs();

        let mut step_len = 1.0_f64;
        let mut accepted = false;
        let mut g_next = g;

        for _ in 0..=options.max_line_search {
            for i in 0..dim {
                u_trial[i] = u[i] + step_len * dir[i];
            }

            let g_cand = eval_g_and_grad(&u_trial, &mut grad_trial);
            evaluations += 1;

            if g_cand.is_finite() && grad_trial.iter().all(|v| v.is_finite()) {
                let merit_cand = 0.5 * dot(&u_trial, &u_trial) + c * g_cand.abs();

                if merit_cand <= merit_curr + options.armijo_c * step_len * d_merit {
                    g_next = g_cand;
                    accepted = true;
                    break;
                }
            }

            step_len *= options.step_shrink;
        }

        if !accepted {
            // Fall back to the smallest evaluated finite trial step if Armijo hit machine floor.
            let g_cand = eval_g_and_grad(&u_trial, &mut grad_trial);
            evaluations += 1;

            if !g_cand.is_finite() || !grad_trial.iter().all(|v| v.is_finite()) {
                return Err(StatsError::InvalidParameter);
            }

            g_next = g_cand;
        }

        let actual_step = step_len * dir_norm;
        u.copy_from_slice(&u_trial);
        grad.copy_from_slice(&grad_trial);
        g = g_next;
        iterations = iter;

        let new_g_norm = norm2(&grad);

        if !new_g_norm.is_finite() || new_g_norm <= 1e-300 {
            return Err(StatsError::InvalidParameter);
        }

        for i in 0..dim {
            alpha[i] = -grad[i] / new_g_norm;
        }

        if check_convergence(&u, &alpha, g, actual_step, &options) {
            converged = true;
            break;
        }
    }

    build_form_report(u, &grad, g, iterations, evaluations, converged)
}

/// Map a standard normal vector $\mathbf{u}$ to physical $x$-space under
/// independent marginal distributions via $x_i = F_i^{-1}(\Phi(u_i))$.
///
/// # Errors
///
/// Returns [`StatsError::LengthMismatch`] if `u.len() != marginals.len()`, or
/// [`StatsError::InvalidParameter`] if any coordinate is non-finite or its
/// quantile is non-finite.
pub fn u_to_x_independent(
    u: &[f64],
    marginals: &[&dyn ContinuousDistribution],
) -> Result<Vec<f64>, StatsError> {
    if u.len() != marginals.len() {
        return Err(StatsError::LengthMismatch {
            expected: marginals.len(),
            actual: u.len(),
        });
    }

    let mut x = Vec::with_capacity(u.len());

    for (&ui, &dist) in u.iter().zip(marginals.iter()) {
        if !ui.is_finite() {
            return Err(StatsError::InvalidParameter);
        }

        let p = normal_cdf(ui).clamp(1e-15, 1.0 - 1e-15);
        let xi = dist.quantile(p)?;

        if !xi.is_finite() {
            return Err(StatsError::InvalidParameter);
        }

        x.push(xi);
    }

    Ok(x)
}

/// Run [`form_ihlrf`] directly on a physical-space limit-state function
/// $g_X(\mathbf{x})$ with arbitrary independent marginal
/// [`ContinuousDistribution`] inputs via the Nataf / Rosenblatt
/// isoprobabilistic transform $x_i = F_i^{-1}(\Phi(u_i))$ and exact chain-rule
/// Jacobian $\frac{\partial x_i}{\partial u_i} = \frac{\phi(u_i)}{f_i(x_i)}$.
///
/// `eval_g_and_grad_x(x, grad_x_out)` writes $\nabla_{\mathbf{x}} g_X(\mathbf{x})$
/// into `grad_x_out` and returns $g_X(\mathbf{x})$.
///
/// # Errors
///
/// Returns [`StatsError::InvalidDimension`] if `marginals` is empty,
/// [`StatsError::LengthMismatch`] if `u0.len() != marginals.len()`, or
/// [`StatsError::InvalidParameter`] if any transformation density vanishes or
/// an evaluation becomes non-finite.
pub fn form_ihlrf_independent<F>(
    u0: &[f64],
    marginals: &[&dyn ContinuousDistribution],
    mut eval_g_and_grad_x: F,
    options: FormOptions,
) -> Result<FormReport, StatsError>
where
    F: FnMut(&[f64], &mut [f64]) -> f64,
{
    let dim = marginals.len();

    if dim == 0 {
        return Err(StatsError::InvalidDimension {
            requested: 0,
            max: usize::MAX,
        });
    }

    if u0.len() != dim {
        return Err(StatsError::LengthMismatch {
            expected: dim,
            actual: u0.len(),
        });
    }

    let std_norm = Normal::standard();
    let mut x_buf = vec![0.0_f64; dim];
    let mut grad_x = vec![0.0_f64; dim];

    form_ihlrf(
        u0,
        |u, grad_u| {
            for i in 0..dim {
                let p = normal_cdf(u[i]).clamp(1e-15, 1.0 - 1e-15);

                let Ok(xi) = marginals[i].quantile(p) else {
                    grad_u.fill(f64::NAN);
                    return f64::NAN;
                };

                x_buf[i] = xi;
            }

            let val = eval_g_and_grad_x(&x_buf, &mut grad_x);

            for i in 0..dim {
                let phi_u = std_norm.pdf(u[i]);
                let pdf_x = marginals[i].pdf(x_buf[i]);

                if !pdf_x.is_finite() || pdf_x <= 1e-300 {
                    grad_u[i] = f64::NAN;
                } else {
                    grad_u[i] = grad_x[i] * (phi_u / pdf_x);
                }
            }

            val
        },
        options,
    )
}

/// Evaluate the inverse Mills ratio $\psi(\beta) = \phi(\beta) / \Phi(-\beta)$
/// without underflow for arbitrarily large $\beta > 0$.
#[inline]
fn inverse_mills_ratio(beta: f64) -> f64 {
    if beta >= 0.0 {
        let denom = erfcx(beta * FRAC_1_SQRT_2);

        FRAC_2_PI.sqrt() / denom
    } else {
        let phi = Normal::standard().pdf(beta);
        let cdf_neg = normal_cdf(-beta);

        phi / cdf_neg
    }
}

/// Apply orthogonal Householder reflection $R = I - 2 \frac{\mathbf{v}\mathbf{v}^\top}{\|\mathbf{v}\|^2}$
/// mapping $\boldsymbol{\alpha} \mapsto \mathbf{e}_{d-1}$ to the symmetric matrix
/// $H$ and return the $(d-1) \times (d-1)$ tangent-hyperplane block
/// $(R H R^\top)_{0..d-1, 0..d-1}$ scaled by `1 / grad_norm`.
fn rotated_tangent_hessian(alpha: &[f64], hessian: &[f64], grad_norm: f64) -> Vec<f64> {
    let d = alpha.len();
    let m = d - 1;

    // Symmetrize H and scale by 1 / ||grad g(u*)||.
    let mut a = vec![0.0_f64; d * d];
    let inv_g = 1.0 / grad_norm;

    for i in 0..d {
        for j in 0..d {
            a[i * d + j] = f64::midpoint(hessian[i * d + j], hessian[j * d + i]) * inv_g;
        }
    }

    // Householder vector v = alpha - e_{d-1}.
    let mut v = alpha.to_vec();
    v[d - 1] -= 1.0;
    let v_norm_sq = dot(&v, &v);

    if v_norm_sq > 1e-28 {
        let tau = 2.0 / v_norm_sq;

        // Left multiply: B = R A = A - tau * v * (v^T A).
        let mut vt_a = vec![0.0_f64; d];

        for j in 0..d {
            let mut sum = 0.0_f64;

            for i in 0..d {
                sum += v[i] * a[i * d + j];
            }

            vt_a[j] = sum;
        }

        for i in 0..d {
            let vi_tau = tau * v[i];

            for j in 0..d {
                a[i * d + j] -= vi_tau * vt_a[j];
            }
        }

        // Right multiply: C = B R^T = B R = B - tau * (B v) * v^T.
        let mut b_v = vec![0.0_f64; d];

        for i in 0..d {
            let mut sum = 0.0_f64;

            for j in 0..d {
                sum += a[i * d + j] * v[j];
            }

            b_v[i] = sum;
        }

        for i in 0..d {
            let bvi_tau = tau * b_v[i];

            for j in 0..d {
                a[i * d + j] -= bvi_tau * v[j];
            }
        }
    }

    // Extract leading (d - 1) × (d - 1) tangent block.
    let mut tangent = vec![0.0_f64; m * m];

    for i in 0..m {
        for j in 0..m {
            tangent[i * m + j] = f64::midpoint(a[i * d + j], a[j * d + i]);
        }
    }

    tangent
}

/// Second-Order Reliability Method (`SORM`) using Breitung's asymptotic formula
/// and the Hohenbichler–Rackwitz inverse-Mills-ratio refinement.
///
/// Given a converged [`FormReport`], the exact gradient $\nabla g(\mathbf{u}^*)$
/// (`grad`, length `d`), and the symmetric Hessian $\nabla^2 g(\mathbf{u}^*)$
/// (`hessian`, row-major length `d * d`), computes the $d - 1$ principal
/// curvatures $\kappa_i$ of the limit-state hypersurface in the hyperplane
/// orthogonal to $\boldsymbol{\alpha}$ and evaluates:
///
/// $$P_f^{\text{Breitung}} = \Phi(-\beta) \prod_{i=1}^{d-1} (1 + \beta \kappa_i)^{-1/2}, \qquad
/// P_f^{\text{HR}} = \Phi(-\beta) \prod_{i=1}^{d-1} (1 + \psi(\beta) \kappa_i)^{-1/2}.$$
///
/// # Errors
///
/// Returns [`StatsError::InvalidDimension`] if `form.u_star` is empty,
/// [`StatsError::LengthMismatch`] if `grad.len() != d` or `hessian.len() != d * d`,
/// or [`StatsError::InvalidParameter`] if `grad` or `hessian` contain non-finite
/// values, $\|\nabla g\| = 0$, or any principal curvature violates $1 + \beta \kappa_i > 0$
/// or $1 + \psi(\beta) \kappa_i > 0$.
pub fn sorm_breitung(
    form: &FormReport,
    grad: &[f64],
    hessian: &[f64],
) -> Result<SormReport, StatsError> {
    let d = form.u_star.len();

    if d == 0 {
        return Err(StatsError::InvalidDimension {
            requested: 0,
            max: usize::MAX,
        });
    }

    if grad.len() != d {
        return Err(StatsError::LengthMismatch {
            expected: d,
            actual: grad.len(),
        });
    }

    let expected_h = d.checked_mul(d).ok_or(StatsError::InvalidSampleCount)?;

    if hessian.len() != expected_h {
        return Err(StatsError::LengthMismatch {
            expected: expected_h,
            actual: hessian.len(),
        });
    }

    if !grad.iter().all(|v| v.is_finite()) || !hessian.iter().all(|v| v.is_finite()) {
        return Err(StatsError::InvalidParameter);
    }

    let grad_norm = norm2(grad);

    if !grad_norm.is_finite() || grad_norm <= 1e-300 {
        return Err(StatsError::InvalidParameter);
    }

    let beta = form.beta;
    let form_prob = normal_cdf(-beta).clamp(0.0, 1.0);

    if d == 1 {
        return Ok(SormReport {
            beta_form: beta,
            form_prob,
            breitung_prob: form_prob,
            breitung_beta: beta,
            hohenbichler_rackwitz_prob: form_prob,
            hohenbichler_rackwitz_beta: beta,
            curvatures: Vec::new(),
            curvature_factor_breitung: 1.0,
            curvature_factor_hr: 1.0,
        });
    }

    let alpha: Vec<f64> = grad.iter().map(|&gi| -gi / grad_norm).collect();
    let tangent = rotated_tangent_hessian(&alpha, hessian, grad_norm);
    let (curvatures, _) = jacobi_symmetric_eigen(&tangent, d - 1)?;

    let psi = inverse_mills_ratio(beta);
    let mut prod_b = 1.0_f64;
    let mut prod_hr = 1.0_f64;

    for &kappa in &curvatures {
        let term_b = 1.0 + beta * kappa;
        let term_hr = 1.0 + psi * kappa;

        if !term_b.is_finite() || term_b <= 0.0 || !term_hr.is_finite() || term_hr <= 0.0 {
            return Err(StatsError::InvalidParameter);
        }

        prod_b *= term_b;
        prod_hr *= term_hr;
    }

    let factor_b = 1.0 / prod_b.sqrt();
    let factor_hr = 1.0 / prod_hr.sqrt();

    let breitung_prob = (form_prob * factor_b).clamp(0.0, 1.0);
    let hr_prob = (form_prob * factor_hr).clamp(0.0, 1.0);

    let breitung_beta = prob_to_beta(breitung_prob);
    let hr_beta = prob_to_beta(hr_prob);

    Ok(SormReport {
        beta_form: beta,
        form_prob,
        breitung_prob,
        breitung_beta,
        hohenbichler_rackwitz_prob: hr_prob,
        hohenbichler_rackwitz_beta: hr_beta,
        curvatures,
        curvature_factor_breitung: factor_b,
        curvature_factor_hr: factor_hr,
    })
}

/// Convenience wrapper for [`sorm_breitung`] that estimates the Hessian
/// $\nabla^2 g(\mathbf{u}^*)$ via central finite differences of the gradient
/// callback with perturbation size `fd_step > 0` (e.g. `1e-5`).
///
/// # Errors
///
/// Propagates validation errors from [`sorm_breitung`] or rejects non-positive /
/// non-finite `fd_step`.
pub fn sorm_breitung_fd<F>(
    form: &FormReport,
    mut eval_g_and_grad: F,
    fd_step: f64,
) -> Result<SormReport, StatsError>
where
    F: FnMut(&[f64], &mut [f64]) -> f64,
{
    let d = form.u_star.len();

    if d == 0 {
        return Err(StatsError::InvalidDimension {
            requested: 0,
            max: usize::MAX,
        });
    }

    if !fd_step.is_finite() || fd_step <= 0.0 {
        return Err(StatsError::InvalidParameter);
    }

    let mut grad = vec![0.0_f64; d];
    let _ = eval_g_and_grad(&form.u_star, &mut grad);

    let mut u_pert = form.u_star.clone();
    let mut g_plus = vec![0.0_f64; d];
    let mut g_minus = vec![0.0_f64; d];
    let mut hessian = vec![0.0_f64; d * d];
    let inv_2h = 0.5 / fd_step;

    for j in 0..d {
        let orig = u_pert[j];

        u_pert[j] = orig + fd_step;
        let _ = eval_g_and_grad(&u_pert, &mut g_plus);

        u_pert[j] = orig - fd_step;
        let _ = eval_g_and_grad(&u_pert, &mut g_minus);

        u_pert[j] = orig;

        for i in 0..d {
            hessian[i * d + j] = (g_plus[i] - g_minus[i]) * inv_2h;
        }
    }

    sorm_breitung(form, &grad, &hessian)
}

#[inline]
fn prob_to_beta(p: f64) -> f64 {
    if p <= 0.0 {
        f64::INFINITY
    } else if p >= 1.0 {
        f64::NEG_INFINITY
    } else {
        -normal_inv_cdf(p)
    }
}

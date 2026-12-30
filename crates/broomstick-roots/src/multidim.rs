//! Multi-dimensional nonlinear system solvers $F(\mathbf{x}) = \mathbf{0}$:
//! - Safeguarded **Good & Bad Broyden** quasi-Newton solvers with Armijo line search,
//! - **Damped Newton** with Grippo–Lampariello–Lucidi (GLL) non-monotone Armijo
//!   line search and Levenberg–Marquardt trust-region regularization fallback.
//!
//! Pure `#![no_std]` (`alloc`-backed) with `#![forbid(unsafe_code)]`.

use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::Elementary as _;

use crate::Error;

/// Factor an `n × n` row-major matrix `a` in place as `P A = L U` using
/// partial pivoting, storing unit-lower `L` (below diagonal) and upper `U`
/// (on and above diagonal) in `a` and returning the row permutation `piv`.
pub(crate) fn factor_dense_lu(n: usize, a: &mut [f64]) -> Option<Vec<usize>> {
    let mut piv: Vec<usize> = (0..n).collect();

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
            return None;
        }

        if piv_row != k {
            for j in 0..n {
                a.swap(k * n + j, piv_row * n + j);
            }

            piv.swap(k, piv_row);
        }

        let diag = a[k * n + k];

        for i in (k + 1)..n {
            let factor = a[i * n + k] / diag;
            a[i * n + k] = factor;

            for j in (k + 1)..n {
                a[i * n + j] -= factor * a[k * n + j];
            }
        }
    }

    Some(piv)
}

/// Invert an `n × n` row-major matrix `a` in $O(n^3)$ time using a single
/// partial-pivoting LU factorization followed by $n$ triangular solves.
pub(crate) fn invert_dense_lu(n: usize, a: &mut [f64]) -> Option<Vec<f64>> {
    let piv = factor_dense_lu(n, a)?;
    let mut inv = vec![0.0_f64; n * n];
    let mut col_buf = vec![0.0_f64; n];

    // Map each original unit vector index `col` to its permuted row index.
    let mut inv_piv = vec![0_usize; n];

    for (row, &orig_row) in piv.iter().enumerate() {
        inv_piv[orig_row] = row;
    }

    for col in 0..n {
        let start = inv_piv[col];

        // Forward substitution solving L y = P e_col (y[0..start] == 0, y[start] == 1).
        for slot in &mut col_buf[..start] {
            *slot = 0.0;
        }

        col_buf[start] = 1.0;

        for i in (start + 1)..n {
            let mut sum = 0.0_f64;
            let row_off = i * n;

            for j in start..i {
                sum -= a[row_off + j] * col_buf[j];
            }

            col_buf[i] = sum;
        }

        // Backward substitution solving U x = y.
        for k in (0..n).rev() {
            let mut sum = col_buf[k];
            let row_off = k * n;

            for j in (k + 1)..n {
                sum -= a[row_off + j] * col_buf[j];
            }

            let val = sum / a[row_off + k];

            if !val.is_finite() {
                return None;
            }

            col_buf[k] = val;
        }

        for row in 0..n {
            inv[row * n + col] = col_buf[row];
        }
    }

    Some(inv)
}

/// Solve `n × n` linear system `A x = b` via Gaussian elimination with partial pivoting.
pub(crate) fn solve_dense_lu(n: usize, a: &mut [f64], b: &mut [f64]) -> Option<Vec<f64>> {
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
            return None;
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

    let mut x = vec![0.0_f64; n];

    for k in (0..n).rev() {
        let mut rhs = b[k];

        for j in (k + 1)..n {
            rhs -= a[k * n + j] * x[j];
        }

        let val = rhs / a[k * n + k];

        if !val.is_finite() {
            return None;
        }

        x[k] = val;
    }

    Some(x)
}

#[inline]
fn l2_norm(v: &[f64]) -> f64 {
    v.iter().map(|&x| x * x).sum::<f64>().sqrt()
}

/// Summary returned by multi-dimensional nonlinear solvers ([`broyden_solve`],
/// [`damped_newton_solve`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MultiRootReport {
    /// Final Euclidean residual norm $\|F(\mathbf{x})\|_2$.
    pub residual_norm: f64,
    /// Number of outer iterations completed.
    pub iterations: usize,
    /// Total residual callback evaluations.
    pub evaluations: usize,
    /// Whether `residual_norm <= tol`.
    pub converged: bool,
}

/// Broyden quasi-Newton update rule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BroydenVariant {
    /// Good Broyden (rank-1 update of approximate Jacobian / Sherman–Morrison inverse).
    Good,
    /// Bad Broyden (rank-1 update of approximate inverse Jacobian directly).
    Bad,
}

/// Configuration for [`broyden_solve`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BroydenOptions {
    /// Good or Bad Broyden rank-1 update (default [`BroydenVariant::Good`]).
    pub variant: BroydenVariant,
    /// Residual L2 tolerance (default `1e-10`).
    pub tol: f64,
    /// Maximum outer iterations (default `200`).
    pub max_iterations: usize,
    /// Relative step size for initial finite-difference Jacobian seeding (default `1e-7`).
    pub fd_eps: f64,
    /// Armijo sufficient-decrease slope parameter $c_1 \in (0, 1)$ (default `1e-4`).
    pub armijo_c1: f64,
    /// Maximum backtracking halvings per line search (default `20`).
    pub max_line_search: usize,
}

impl Default for BroydenOptions {
    fn default() -> Self {
        Self {
            variant: BroydenVariant::Good,
            tol: 1e-10,
            max_iterations: 200,
            fd_eps: 1e-7,
            armijo_c1: 1e-4,
            max_line_search: 20,
        }
    }
}

impl BroydenOptions {
    /// Choose Good or Bad Broyden update.
    #[must_use]
    pub const fn with_variant(mut self, variant: BroydenVariant) -> Self {
        self.variant = variant;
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
}

/// Estimate Jacobian via forward finite differences and invert it to initialize `H ≈ J^{-1}`.
fn fd_inverse_jacobian(
    x: &[f64],
    fx: &[f64],
    fd_eps: f64,
    residual: &mut impl FnMut(&[f64], &mut [f64]),
    evals: &mut usize,
) -> Option<Vec<f64>> {
    let n = x.len();
    let mut x_pert = x.to_vec();
    let mut f_pert = vec![0.0_f64; n];
    let mut jac = vec![0.0_f64; n * n];

    for j in 0..n {
        let h = fd_eps * x[j].abs().max(1.0);
        let old = x_pert[j];
        x_pert[j] = old + h;
        residual(&x_pert, &mut f_pert);
        *evals += 1;
        x_pert[j] = old;

        if !f_pert.iter().all(|v| v.is_finite()) {
            return None;
        }

        let inv_h = 1.0 / h;

        for i in 0..n {
            jac[i * n + j] = (f_pert[i] - fx[i]) * inv_h;
        }
    }

    // Invert jac in O(n^3) via a single LU factorization + n triangular solves.
    invert_dense_lu(n, &mut jac)
}

/// Solve $F(\mathbf{x}) = \mathbf{0}$ in place using safeguarded Good or Bad
/// Broyden quasi-Newton updates with Armijo backtracking line search and
/// automatic Jacobian refresh when line search stalls.
///
/// # Errors
///
/// Rejects empty inputs, invalid options, or non-finite residual evaluations.
pub fn broyden_solve(
    x: &mut [f64],
    options: BroydenOptions,
    mut residual: impl FnMut(&[f64], &mut [f64]),
) -> Result<MultiRootReport, Error> {
    let n = x.len();

    if n == 0
        || !options.tol.is_finite()
        || options.tol < 0.0
        || !options.fd_eps.is_finite()
        || options.fd_eps <= 0.0
    {
        return Err(Error::InvalidTolerance);
    }

    if !x.iter().all(|v| v.is_finite()) {
        return Err(Error::NonFinite);
    }

    let mut fx = vec![0.0_f64; n];
    let mut evals = 0_usize;
    residual(x, &mut fx);
    evals += 1;

    if !fx.iter().all(|v| v.is_finite()) {
        return Err(Error::NonFinite);
    }

    let mut res_norm = l2_norm(&fx);

    if res_norm <= options.tol {
        return Ok(MultiRootReport {
            residual_norm: res_norm,
            iterations: 0,
            evaluations: evals,
            converged: true,
        });
    }

    let mut h_inv = fd_inverse_jacobian(x, &fx, options.fd_eps, &mut residual, &mut evals)
        .unwrap_or_else(|| {
            let mut id = vec![0.0_f64; n * n];

            for i in 0..n {
                id[i * n + i] = 1.0;
            }

            id
        });

    let mut step = vec![0.0_f64; n];
    let mut x_trial = vec![0.0_f64; n];
    let mut f_trial = vec![0.0_f64; n];
    let mut df = vec![0.0_f64; n];
    let mut h_df = vec![0.0_f64; n];
    let mut s_h = vec![0.0_f64; n];

    for iter in 1..=options.max_iterations {
        // Quasi-Newton step p = -H * f(x).
        for (i, slot) in step.iter_mut().enumerate() {
            let mut s = 0.0_f64;
            let row = &h_inv[i * n..(i + 1) * n];

            for (&hij, &fj) in row.iter().zip(fx.iter()) {
                s -= hij * fj;
            }

            *slot = s;
        }

        // Backtracking Armijo line search on merit phi = 0.5 * ||F||^2.
        let phi0 = 0.5 * res_norm * res_norm;
        let mut alpha = 1.0_f64;
        let mut accepted = false;

        for _ls in 0..options.max_line_search {
            for i in 0..n {
                x_trial[i] = x[i] + alpha * step[i];
            }

            residual(&x_trial, &mut f_trial);
            evals += 1;

            if f_trial.iter().all(|v| v.is_finite()) {
                let trial_norm = l2_norm(&f_trial);
                let phi_trial = 0.5 * trial_norm * trial_norm;

                if phi_trial <= (1.0 - 2.0 * options.armijo_c1 * alpha) * phi0 {
                    accepted = true;
                    break;
                }
            }

            alpha *= 0.5;
        }

        if !accepted {
            // Refresh inverse Jacobian via finite differences and retry once.
            if let Some(fresh) =
                fd_inverse_jacobian(x, &fx, options.fd_eps, &mut residual, &mut evals)
            {
                h_inv = fresh;
                continue;
            }

            return Ok(MultiRootReport {
                residual_norm: res_norm,
                iterations: iter,
                evaluations: evals,
                converged: false,
            });
        }

        // Compute s = x_trial - x and y = f_trial - fx.
        for i in 0..n {
            step[i] = x_trial[i] - x[i];
            df[i] = f_trial[i] - fx[i];
        }

        x.copy_from_slice(&x_trial);
        fx.copy_from_slice(&f_trial);
        res_norm = l2_norm(&fx);

        if res_norm <= options.tol {
            return Ok(MultiRootReport {
                residual_norm: res_norm,
                iterations: iter,
                evaluations: evals,
                converged: true,
            });
        }

        // Compute H * df.
        for (i, slot) in h_df.iter_mut().enumerate() {
            let mut acc = 0.0_f64;
            let row = &h_inv[i * n..(i + 1) * n];

            for (&hij, &yj) in row.iter().zip(df.iter()) {
                acc += hij * yj;
            }

            *slot = acc;
        }

        match options.variant {
            BroydenVariant::Good => {
                let denom: f64 = step.iter().zip(h_df.iter()).map(|(&si, &hy)| si * hy).sum();
                let s_norm = l2_norm(&step);
                let hy_norm = l2_norm(&h_df);

                if denom.abs() > 1e-12 * s_norm * hy_norm {
                    for j in 0..n {
                        let mut acc = 0.0_f64;

                        for i in 0..n {
                            acc += step[i] * h_inv[i * n + j];
                        }

                        s_h[j] = acc;
                    }

                    let inv_d = 1.0 / denom;

                    for i in 0..n {
                        let diff = (step[i] - h_df[i]) * inv_d;

                        for j in 0..n {
                            h_inv[i * n + j] += diff * s_h[j];
                        }
                    }
                }
            }
            BroydenVariant::Bad => {
                let df_sq: f64 = df.iter().map(|&y| y * y).sum();

                if df_sq > 1e-28 {
                    let inv_sq = 1.0 / df_sq;

                    for i in 0..n {
                        let diff = (step[i] - h_df[i]) * inv_sq;

                        for j in 0..n {
                            h_inv[i * n + j] += diff * df[j];
                        }
                    }
                }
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

/// Configuration for [`damped_newton_solve`] (Grippo–Lampariello–Lucidi
/// non-monotone Armijo line search + Levenberg–Marquardt trust-region fallback).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DampedNewtonOptions {
    /// Residual L2 tolerance (default `1e-11`).
    pub tol: f64,
    /// Maximum outer Newton iterations (default `100`).
    pub max_iterations: usize,
    /// Armijo sufficient-decrease slope parameter $c_1 \in (0, 1)$ (default `1e-4`).
    pub armijo_c1: f64,
    /// Non-monotone GLL merit watchdog history length $M \ge 1$ (`1` = strictly monotone; default `5`).
    pub gll_memory: usize,
    /// Initial Levenberg–Marquardt damping $\lambda$ used only when $J$ is singular (default `1e-6`).
    pub lm_damping: f64,
    /// Maximum backtracking steps per line search (default `25`).
    pub max_line_search: usize,
}

impl Default for DampedNewtonOptions {
    fn default() -> Self {
        Self {
            tol: 1e-11,
            max_iterations: 100,
            armijo_c1: 1e-4,
            gll_memory: 5,
            lm_damping: 1e-6,
            max_line_search: 25,
        }
    }
}

impl DampedNewtonOptions {
    /// Set residual L2 tolerance.
    #[must_use]
    pub const fn with_tol(mut self, tol: f64) -> Self {
        self.tol = tol;
        self
    }

    /// Set maximum outer Newton iterations.
    #[must_use]
    pub const fn with_max_iterations(mut self, max_iterations: usize) -> Self {
        self.max_iterations = max_iterations;
        self
    }

    /// Set GLL non-monotone watchdog history length (`>= 1`).
    #[must_use]
    pub const fn with_gll_memory(mut self, memory: usize) -> Self {
        self.gll_memory = memory;
        self
    }
}

/// Solve $F(\mathbf{x}) = \mathbf{0}$ in place using damped Newton iteration with
/// Grippo–Lampariello–Lucidi (GLL) non-monotone Armijo line search and automatic
/// Levenberg–Marquardt trust-region regularization whenever $J(\mathbf{x})$ is
/// singular or ill-conditioned.
///
/// `eval_f_and_j(x, f_out, jac_row_major_out)` fills residual `f_out` (`len == n`)
/// and row-major Jacobian `jac_out` (`len == n * n`).
///
/// # Errors
///
/// Rejects empty inputs, invalid options, or non-finite callback outputs.
pub fn damped_newton_solve(
    x: &mut [f64],
    options: DampedNewtonOptions,
    mut residual: impl FnMut(&[f64], &mut [f64]),
    mut jacobian: impl FnMut(&[f64], &mut [f64]),
) -> Result<MultiRootReport, Error> {
    let n = x.len();

    if n == 0
        || !options.tol.is_finite()
        || options.tol < 0.0
        || options.gll_memory == 0
        || !options.armijo_c1.is_finite()
        || options.armijo_c1 <= 0.0
        || options.armijo_c1 >= 1.0
    {
        return Err(Error::InvalidTolerance);
    }

    if !x.iter().all(|v| v.is_finite()) {
        return Err(Error::NonFinite);
    }

    let mut fx = vec![0.0_f64; n];
    let mut jac = vec![0.0_f64; n * n];
    let mut evals = 0_usize;

    residual(x, &mut fx);
    evals += 1;

    if !fx.iter().all(|v| v.is_finite()) {
        return Err(Error::NonFinite);
    }

    let mut res_norm = l2_norm(&fx);

    if res_norm <= options.tol {
        return Ok(MultiRootReport {
            residual_norm: res_norm,
            iterations: 0,
            evaluations: evals,
            converged: true,
        });
    }

    // Ring buffer of the last M merit values phi_k = 0.5 * ||F(x_k)||^2 for GLL watchdog.
    let mut merit_hist = Vec::with_capacity(options.gll_memory);
    merit_hist.push(0.5 * res_norm * res_norm);

    let mut x_trial = vec![0.0_f64; n];
    let mut f_trial = vec![0.0_f64; n];
    let mut grad = vec![0.0_f64; n];

    for iter in 1..=options.max_iterations {
        jacobian(x, &mut jac);

        if !jac.iter().all(|v| v.is_finite()) {
            return Err(Error::NonFinite);
        }

        // Merit gradient grad(phi) = J^T F(x).
        for j in 0..n {
            let mut s = 0.0_f64;

            for i in 0..n {
                s += jac[i * n + j] * fx[i];
            }

            grad[j] = s;
        }

        // Try exact Newton step J p = -F; fall back to Levenberg–Marquardt (J^T J + lambda I) p = -J^T F.
        let mut a = jac.clone();
        let mut rhs: Vec<f64> = fx.iter().map(|&v| -v).collect();
        let mut step = solve_dense_lu(n, &mut a, &mut rhs);

        if let Some(ref p) = step {
            let slope: f64 = grad.iter().zip(p.iter()).map(|(&g, &pi)| g * pi).sum();

            if !slope.is_finite() || slope >= 0.0 {
                step = None;
            }
        }

        let p = if let Some(p) = step {
            p
        } else {
            let mut lam = options.lm_damping.max(1e-12);
            let mut lm_sol = None;

            for _ in 0..10 {
                let mut jtj = vec![0.0_f64; n * n];

                for i in 0..n {
                    for j in 0..n {
                        let mut s = 0.0_f64;

                        for k in 0..n {
                            s += jac[k * n + i] * jac[k * n + j];
                        }

                        jtj[i * n + j] = s;
                    }

                    jtj[i * n + i] += lam;
                }

                let mut neg_g: Vec<f64> = grad.iter().map(|&v| -v).collect();

                if let Some(sol) = solve_dense_lu(n, &mut jtj, &mut neg_g) {
                    lm_sol = Some(sol);
                    break;
                }

                lam *= 10.0;
            }

            let Some(sol) = lm_sol else {
                return Ok(MultiRootReport {
                    residual_norm: res_norm,
                    iterations: iter,
                    evaluations: evals,
                    converged: false,
                });
            };

            sol
        };

        let dir_deriv: f64 = grad.iter().zip(p.iter()).map(|(&g, &pi)| g * pi).sum();
        let phi_ref = merit_hist.iter().copied().fold(f64::NEG_INFINITY, f64::max);

        let mut alpha = 1.0_f64;
        let mut accepted = false;

        for _ls in 0..options.max_line_search {
            for i in 0..n {
                x_trial[i] = x[i] + alpha * p[i];
            }

            residual(&x_trial, &mut f_trial);
            evals += 1;

            if f_trial.iter().all(|v| v.is_finite()) {
                let trial_norm = l2_norm(&f_trial);
                let phi_trial = 0.5 * trial_norm * trial_norm;

                if phi_trial <= phi_ref + options.armijo_c1 * alpha * dir_deriv {
                    accepted = true;
                    break;
                }
            }

            alpha *= 0.5;
        }

        if !accepted {
            return Ok(MultiRootReport {
                residual_norm: res_norm,
                iterations: iter,
                evaluations: evals,
                converged: false,
            });
        }

        x.copy_from_slice(&x_trial);
        fx.copy_from_slice(&f_trial);
        res_norm = l2_norm(&fx);

        let phi_new = 0.5 * res_norm * res_norm;

        if merit_hist.len() == options.gll_memory {
            merit_hist.remove(0);
        }

        merit_hist.push(phi_new);

        if res_norm <= options.tol {
            return Ok(MultiRootReport {
                residual_norm: res_norm,
                iterations: iter,
                evaluations: evals,
                converged: true,
            });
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

    #[test]
    fn broyden_and_damped_newton_solve_curved_rosenbrock_stationarity() {
        // Gradient of 2D Rosenbrock: F0 = -2(1 - x) - 400 x (y - x^2), F1 = 200 (y - x^2).
        // Exact root: (1, 1). Starting from (-1.2, 1.0) tests curved-valley non-monotone stepping!
        let f = |v: &[f64], out: &mut [f64]| {
            let (x, y) = (v[0], v[1]);
            out[0] = -2.0 * (1.0 - x) - 400.0 * x * (y - x * x);
            out[1] = 200.0 * (y - x * x);
        };
        let jac = |v: &[f64], j: &mut [f64]| {
            let (x, y) = (v[0], v[1]);
            j[0] = 2.0 - 400.0 * y + 1200.0 * x * x;
            j[1] = -400.0 * x;
            j[2] = -400.0 * x;
            j[3] = 200.0;
        };

        let mut x_dn = [-1.2_f64, 1.0];
        let rep_dn =
            damped_newton_solve(&mut x_dn, DampedNewtonOptions::default(), f, jac).unwrap();

        assert!(rep_dn.converged);
        assert!((x_dn[0] - 1.0).abs() < 1e-11);
        assert!((x_dn[1] - 1.0).abs() < 1e-11);

        let mut x_gb = [0.5_f64, 0.5];
        let rep_gb = broyden_solve(
            &mut x_gb,
            BroydenOptions::default().with_variant(BroydenVariant::Good),
            f,
        )
        .unwrap();

        assert!(rep_gb.converged);
        assert!((x_gb[0] - 1.0).abs() < 1e-9);
        assert!((x_gb[1] - 1.0).abs() < 1e-9);

        let mut x_bb = [0.5_f64, 0.5];
        let rep_bb = broyden_solve(
            &mut x_bb,
            BroydenOptions::default().with_variant(BroydenVariant::Bad),
            f,
        )
        .unwrap();

        assert!(rep_bb.converged);
        assert!((x_bb[0] - 1.0).abs() < 1e-9);
        assert!((x_bb[1] - 1.0).abs() < 1e-9);
    }
}

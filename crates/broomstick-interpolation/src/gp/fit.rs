use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Arithmetic as _, Elementary as _, Float as _};

use crate::Error;

use super::GpFitOptions;

/// Cholesky decomposition $A = L L^\top$ for an `n × n` SPD matrix stored row-major,
/// writing into pre-allocated buffer `l` (`len >= n * n`).
///
/// Only the lower triangle (`j <= i`) of `l` is written; callers reusing `l` should
/// ensure the strict upper triangle is zeroed once at allocation.
pub(super) fn cholesky_lower_into(n: usize, a: &[f64], l: &mut [f64]) -> Result<(), Error> {
    for i in 0..n {
        let row_i = i * n;

        for j in 0..=i {
            let row_j = j * n;
            let mut sum = a[row_i + j];

            let (li_chunks, li_rem) = l[row_i..row_i + j].as_chunks::<4>();
            let (lj_chunks, lj_rem) = l[row_j..row_j + j].as_chunks::<4>();

            let mut s0 = 0.0_f64;
            let mut s1 = 0.0_f64;
            let mut s2 = 0.0_f64;
            let mut s3 = 0.0_f64;

            for (a4, b4) in li_chunks.iter().zip(lj_chunks) {
                s0 += a4[0] * b4[0];
                s1 += a4[1] * b4[1];
                s2 += a4[2] * b4[2];
                s3 += a4[3] * b4[3];
            }

            let mut dot = (s0 + s1) + (s2 + s3);

            for (&x, &y) in li_rem.iter().zip(lj_rem) {
                dot += x * y;
            }

            sum -= dot;

            if i == j {
                if !sum.is_finite() || sum <= 0.0 {
                    return Err(Error::Shape);
                }

                l[row_i + j] = sum.sqrt();
            } else {
                l[row_i + j] = sum / l[row_j + j];
            }
        }
    }

    Ok(())
}

/// Cholesky decomposition $A = L L^\top$ for an `n × n` SPD matrix stored row-major.
#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn cholesky_lower(n: usize, a: &[f64]) -> Result<Vec<f64>, Error> {
    let mut l = vec![0.0_f64; n * n];
    cholesky_lower_into(n, a, &mut l)?;
    Ok(l)
}

#[inline]
pub(super) fn fill_inv_chol_diag(n: usize, chol_l: &[f64], out: &mut [f64]) {
    for (i, slot) in out[..n].iter_mut().enumerate() {
        *slot = 1.0 / chol_l[i * n + i];
    }
}

#[inline]
pub(super) fn inv_chol_diag(n: usize, chol_l: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0_f64; n];
    fill_inv_chol_diag(n, chol_l, &mut out);
    out
}

#[inline]
pub(super) fn dot_unrolled8(a: &[f64], b: &[f64]) -> f64 {
    let (a8, a_rem) = a.as_chunks::<8>();
    let (b8, b_rem) = b.as_chunks::<8>();

    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    let mut s4 = 0.0_f64;
    let mut s5 = 0.0_f64;
    let mut s6 = 0.0_f64;
    let mut s7 = 0.0_f64;

    for (ac, bc) in a8.iter().zip(b8) {
        s0 += ac[0] * bc[0];
        s1 += ac[1] * bc[1];
        s2 += ac[2] * bc[2];
        s3 += ac[3] * bc[3];
        s4 += ac[4] * bc[4];
        s5 += ac[5] * bc[5];
        s6 += ac[6] * bc[6];
        s7 += ac[7] * bc[7];
    }

    let mut dot = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));

    for (&x, &y) in a_rem.iter().zip(b_rem) {
        dot += x * y;
    }

    dot
}

#[inline]
fn axpy_sub_unrolled8(dst: &mut [f64], src: &[f64], scale: f64) {
    let (d8, d_rem) = dst.as_chunks_mut::<8>();
    let (s8, s_rem) = src.as_chunks::<8>();

    for (dc, sc) in d8.iter_mut().zip(s8) {
        dc[0] -= scale * sc[0];
        dc[1] -= scale * sc[1];
        dc[2] -= scale * sc[2];
        dc[3] -= scale * sc[3];
        dc[4] -= scale * sc[4];
        dc[5] -= scale * sc[5];
        dc[6] -= scale * sc[6];
        dc[7] -= scale * sc[7];
    }

    for (d, &s) in d_rem.iter_mut().zip(s_rem) {
        *d -= scale * s;
    }
}

/// Solve `L y = b` by forward substitution using precomputed `inv_diag[i] = 1 / L[i, i]`.
#[inline]
pub(super) fn solve_lower_inv_diag(
    n: usize,
    l: &[f64],
    inv_diag: &[f64],
    b: &[f64],
    out: &mut [f64],
) {
    for i in 0..n {
        let row = &l[i * n..i * n + i];
        let dot = dot_unrolled8(row, &out[..i]);
        out[i] = (b[i] - dot) * inv_diag[i];
    }
}

/// Solve `L y = b` by forward substitution (lower-triangular `L` of size `n × n`).
pub(crate) fn solve_lower(n: usize, l: &[f64], b: &[f64], out: &mut [f64]) {
    for i in 0..n {
        let row = &l[i * n..i * n + i];
        let dot = dot_unrolled8(row, &out[..i]);
        out[i] = (b[i] - dot) / l[i * n + i];
    }
}

/// Solve `L^T x = y` by backward substitution using cache-friendly row-major AXPY
/// sweeps and precomputed `inv_diag[i] = 1 / L[i, i]`.
#[inline]
pub(super) fn solve_upper_transpose_inv_diag(
    n: usize,
    l: &[f64],
    inv_diag: &[f64],
    y: &[f64],
    out: &mut [f64],
) {
    out[..n].copy_from_slice(&y[..n]);

    for k in (0..n).rev() {
        let xk = out[k] * inv_diag[k];
        out[k] = xk;

        let row = &l[k * n..k * n + k];
        axpy_sub_unrolled8(&mut out[..k], row, xk);
    }
}

/// Solve `L^T x = y` by backward substitution using cache-friendly row-major AXPY sweeps.
pub(crate) fn solve_upper_transpose(n: usize, l: &[f64], y: &[f64], out: &mut [f64]) {
    out[..n].copy_from_slice(&y[..n]);

    for k in (0..n).rev() {
        let xk = out[k] / l[k * n + k];
        out[k] = xk;

        let row = &l[k * n..k * n + k];
        axpy_sub_unrolled8(&mut out[..k], row, xk);
    }
}

/// Form $W = \boldsymbol{\alpha}\boldsymbol{\alpha}^\top - K^{-1}$ into pre-allocated
/// symmetric row-major buffer `w` (`len >= m * m`), exploiting lower-triangular
/// leading zeros (`0..j`) and symmetry so both forward and row-major backward AXPY
/// sweeps operate strictly on indices `j..m`.
pub(super) fn build_lml_weight_matrix_into(
    m: usize,
    chol_l: &[f64],
    alpha: &[f64],
    inv_diag: &[f64],
    buf: &mut [f64],
    w: &mut [f64],
) {
    for j in 0..m {
        // Forward substitution for L * t = e_j: t[0..j] = 0, t[j] = 1 / L[j, j].
        buf[j] = inv_diag[j];

        for i in (j + 1)..m {
            let row = &chol_l[i * m + j..i * m + i];
            let dot = dot_unrolled8(row, &buf[j..i]);
            buf[i] = -dot * inv_diag[i];
        }

        // Row-major backward AXPY sweep solving the trailing (m - j) block of L^T * c = t.
        for k in (j..m).rev() {
            let xk = buf[k] * inv_diag[k];
            buf[k] = xk;

            let row = &chol_l[k * m + j..k * m + k];
            axpy_sub_unrolled8(&mut buf[j..k], row, xk);
        }

        let aj = alpha[j];
        w[j * m + j] = aj * aj - buf[j];

        for i in (j + 1)..m {
            let val = alpha[i] * aj - buf[i];
            w[j * m + i] = val;
            w[i * m + j] = val;
        }
    }
}

/// Form $W = \boldsymbol{\alpha}\boldsymbol{\alpha}^\top - K^{-1}$ from the Cholesky factor `L`
/// and dual weights `alpha`, returning an `m × m` symmetric row-major matrix.
#[cfg(test)]
pub(super) fn build_lml_weight_matrix(m: usize, chol_l: &[f64], alpha: &[f64]) -> Vec<f64> {
    let inv_diag = inv_chol_diag(m, chol_l);
    let mut buf = vec![0.0_f64; m];
    let mut w = vec![0.0_f64; m * m];

    build_lml_weight_matrix_into(m, chol_l, alpha, &inv_diag, &mut buf, &mut w);

    w
}

/// Stateful log-marginal-likelihood objective separating value-only Armijo trial
/// evaluations from deferred gradient evaluations while reusing workspace buffers.
pub(super) trait LmlObjective {
    /// Evaluate $\log p(\mathbf{y} \mid X, \theta)$ at `theta`, caching the
    /// Cholesky factorization and dual weights in `self`.
    fn eval_value(&mut self, theta: &[f64]) -> Result<f64, Error>;

    /// Compute the analytical gradient of $\log p(\mathbf{y} \mid X, \theta)$ into
    /// `grad`, reusing the factorization cached by the immediately preceding
    /// successful [`Self::eval_value`] call.
    fn eval_grad(&mut self, theta: &[f64], grad: &mut [f64]);
}

/// Bounded L-BFGS maximizer on log-hyperparameters using projected backtracking
/// Armijo search with value-only trial evaluations and deferred gradient computation.
///
/// Upon returning `Ok(best_theta)`, the `objective`'s cached factorization is
/// guaranteed to correspond to `best_theta`.
pub(super) fn maximize_lml_lbfgs<O: LmlObjective>(
    mut theta: Vec<f64>,
    lo: &[f64],
    hi: &[f64],
    options: &GpFitOptions,
    objective: &mut O,
) -> Result<Vec<f64>, Error> {
    let p = theta.len();

    for i in 0..p {
        theta[i] = theta[i].clamp(lo[i], hi[i]);
    }

    let mut best_val = objective.eval_value(&theta)?;

    if options.max_iters == 0 {
        return Ok(theta);
    }

    let mut grad = vec![0.0_f64; p];
    let mut new_grad = vec![0.0_f64; p];
    objective.eval_grad(&theta, &mut grad);

    let mut cached_is_best = true;
    let mem = 8_usize;
    let mut s_hist: Vec<Vec<f64>> = Vec::with_capacity(mem);
    let mut y_hist: Vec<Vec<f64>> = Vec::with_capacity(mem);
    let mut rho_hist: Vec<f64> = Vec::with_capacity(mem);

    let mut q = vec![0.0_f64; p];
    let mut dir = vec![0.0_f64; p];
    let mut trial = vec![0.0_f64; p];
    let mut a_coeff = [0.0_f64; 8];

    for iter in 0..options.max_iters {
        // Compute projected gradient norm (zero out components pushed into active box bounds).
        let mut proj_grad_norm = 0.0_f64;

        for i in 0..p {
            let at_lo = theta[i] <= lo[i] + 1e-12 && grad[i] < 0.0;
            let at_hi = theta[i] >= hi[i] - 1e-12 && grad[i] > 0.0;

            if !at_lo && !at_hi {
                proj_grad_norm = proj_grad_norm.max(grad[i].abs());
            }
        }

        if proj_grad_norm <= options.grad_tol {
            break;
        }

        // Two-loop L-BFGS ascent direction (applied to negative gradient = minimization of -LML).
        for i in 0..p {
            q[i] = -grad[i];
        }

        let k_len = s_hist.len();

        for k in (0..k_len).rev() {
            let dot_sq: f64 = s_hist[k].iter().zip(&q).map(|(&s, &qi)| s * qi).sum();
            let ak = rho_hist[k] * dot_sq;
            a_coeff[k] = ak;

            for i in 0..p {
                q[i] -= ak * y_hist[k][i];
            }
        }

        let gamma = if let (Some(sk), Some(yk)) = (s_hist.last(), y_hist.last()) {
            let sy: f64 = sk.iter().zip(yk).map(|(&s, &y)| s * y).sum();
            let yy: f64 = yk.iter().map(|&y| y * y).sum();

            if yy > 1e-24 && sy > 0.0 {
                (sy / yy).clamp(1e-4, 1e4)
            } else {
                1.0
            }
        } else {
            1.0 / (1.0 + proj_grad_norm)
        };

        for i in 0..p {
            dir[i] = -gamma * q[i];
        }

        for k in 0..k_len {
            let dot_yr: f64 = y_hist[k].iter().zip(&dir).map(|(&y, &di)| y * (-di)).sum();
            let beta = rho_hist[k] * dot_yr;

            for i in 0..p {
                dir[i] -= s_hist[k][i] * (a_coeff[k] - beta);
            }
        }

        // Ensure ascent direction; fall back to scaled steepest ascent if curvature went negative.
        let mut dir_dot_g = 0.0_f64;

        for i in 0..p {
            let at_lo = theta[i] <= lo[i] + 1e-12 && dir[i] < 0.0;
            let at_hi = theta[i] >= hi[i] - 1e-12 && dir[i] > 0.0;

            if at_lo || at_hi {
                dir[i] = 0.0;
            }

            dir_dot_g += dir[i] * grad[i];
        }

        if !dir_dot_g.is_finite() || dir_dot_g <= 1e-16 {
            s_hist.clear();
            y_hist.clear();
            rho_hist.clear();

            let scale = 1.0 / (1.0 + proj_grad_norm);
            dir_dot_g = 0.0;

            for i in 0..p {
                let at_lo = theta[i] <= lo[i] + 1e-12 && grad[i] < 0.0;
                let at_hi = theta[i] >= hi[i] - 1e-12 && grad[i] > 0.0;
                dir[i] = if at_lo || at_hi { 0.0 } else { grad[i] * scale };
                dir_dot_g += dir[i] * grad[i];
            }
        }

        // Cap maximum single-step log-change to avoid numerical Cholesky blowup.
        let max_dir = dir.iter().fold(0.0_f64, |acc, &d| acc.max(d.abs()));

        if max_dir > 2.5 {
            let shrink = 2.5 / max_dir;

            for d in &mut dir {
                *d *= shrink;
            }

            dir_dot_g *= shrink;
        }

        // Projected backtracking Armijo line search using value-only evaluations.
        let mut step = 1.0_f64;
        let mut accepted_val = None;

        for _ in 0..18 {
            for i in 0..p {
                trial[i] = (theta[i] + step * dir[i]).clamp(lo[i], hi[i]);
            }

            cached_is_best = false;

            if let Ok(cand_val) = objective.eval_value(&trial)
                && cand_val.is_finite()
                && cand_val >= best_val + 1e-4 * step * dir_dot_g
            {
                accepted_val = Some(cand_val);
                cached_is_best = true;
                break;
            }

            step *= 0.5;
        }

        let Some(new_val) = accepted_val else {
            break;
        };

        let step_delta = new_val - best_val;
        best_val = new_val;

        if step_delta.abs() <= 1e-12 * (1.0 + best_val.abs()) || iter + 1 == options.max_iters {
            theta.copy_from_slice(&trial);
            break;
        }

        // Deferred gradient evaluation only on accepted steps that will continue iterating.
        objective.eval_grad(&trial, &mut new_grad);

        let mut s_vec = if s_hist.len() == mem {
            s_hist.remove(0)
        } else {
            vec![0.0_f64; p]
        };
        let mut y_vec = if y_hist.len() == mem {
            y_hist.remove(0)
        } else {
            vec![0.0_f64; p]
        };

        if rho_hist.len() == mem {
            rho_hist.remove(0);
        }

        // For minimizing -LML, y_k = (-new_grad) - (-grad) = grad - new_grad.
        let mut sy = 0.0_f64;

        for i in 0..p {
            let si = trial[i] - theta[i];
            let yi = grad[i] - new_grad[i];
            s_vec[i] = si;
            y_vec[i] = yi;
            sy += si * yi;
        }

        if sy > 1e-12 {
            s_hist.push(s_vec);
            y_hist.push(y_vec);
            rho_hist.push(1.0 / sy);
        }

        theta.copy_from_slice(&trial);
        core::mem::swap(&mut grad, &mut new_grad);
    }

    if !cached_is_best {
        let _ = objective.eval_value(&theta)?;
    }

    Ok(theta)
}

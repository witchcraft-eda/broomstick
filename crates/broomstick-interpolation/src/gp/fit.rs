use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Arithmetic as _, Elementary as _, Float as _};

use crate::Error;

use super::GpFitOptions;

/// Cholesky decomposition $A = L L^\top$ for an `n × n` SPD matrix stored row-major.
pub(crate) fn cholesky_lower(n: usize, a: &[f64]) -> Result<Vec<f64>, Error> {
    let mut l = vec![0.0_f64; n * n];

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

    Ok(l)
}

#[inline]
pub(super) fn inv_chol_diag(n: usize, chol_l: &[f64]) -> Vec<f64> {
    (0..n).map(|i| 1.0 / chol_l[i * n + i]).collect()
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

/// Solve `L^T x = y` by backward substitution.
pub(crate) fn solve_upper_transpose(n: usize, l: &[f64], y: &[f64], out: &mut [f64]) {
    for i in (0..n).rev() {
        let mut sum = y[i];

        for k in (i + 1)..n {
            sum -= l[k * n + i] * out[k];
        }

        out[i] = sum / l[i * n + i];
    }
}

/// Form $W = \boldsymbol{\alpha}\boldsymbol{\alpha}^\top - K^{-1}$ from the Cholesky factor `L`
/// and dual weights `alpha`, returning an `m × m` symmetric row-major matrix.
pub(super) fn build_lml_weight_matrix(m: usize, chol_l: &[f64], alpha: &[f64]) -> Vec<f64> {
    let mut w = vec![0.0_f64; m * m];
    let mut e = vec![0.0_f64; m];
    let mut tmp = vec![0.0_f64; m];
    let mut col = vec![0.0_f64; m];

    for j in 0..m {
        e.fill(0.0);
        e[j] = 1.0;

        solve_lower(m, chol_l, &e, &mut tmp);
        solve_upper_transpose(m, chol_l, &tmp, &mut col);

        for i in 0..m {
            w[i * m + j] = alpha[i] * alpha[j] - col[i];
        }
    }

    w
}

/// Bounded L-BFGS maximizer on log-hyperparameters using projected backtracking Armijo search.
pub(super) fn maximize_lml_lbfgs<T>(
    mut theta: Vec<f64>,
    lo: &[f64],
    hi: &[f64],
    options: &GpFitOptions,
    mut eval: impl FnMut(&[f64]) -> Result<(T, f64, Vec<f64>), Error>,
) -> Result<T, Error> {
    let p = theta.len();

    for i in 0..p {
        theta[i] = theta[i].clamp(lo[i], hi[i]);
    }

    let (mut best_model, mut best_val, mut grad) = eval(&theta)?;
    let mem = 8_usize;
    let mut s_hist: Vec<Vec<f64>> = Vec::with_capacity(mem);
    let mut y_hist: Vec<Vec<f64>> = Vec::with_capacity(mem);
    let mut rho_hist: Vec<f64> = Vec::with_capacity(mem);

    for _ in 0..options.max_iters {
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
        let mut q: Vec<f64> = grad.iter().map(|&g| -g).collect();
        let k_len = s_hist.len();
        let mut a_coeff = vec![0.0_f64; k_len];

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

        let mut dir: Vec<f64> = q.iter().map(|&qi| -gamma * qi).collect();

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

        // Projected backtracking Armijo line search.
        let mut step = 1.0_f64;
        let mut accepted = None;
        let mut trial = vec![0.0_f64; p];

        for _ in 0..18 {
            for i in 0..p {
                trial[i] = (theta[i] + step * dir[i]).clamp(lo[i], hi[i]);
            }

            if let Ok((cand_model, cand_val, cand_grad)) = eval(&trial)
                && cand_val.is_finite()
                && cand_val >= best_val + 1e-4 * step * dir_dot_g
            {
                accepted = Some((trial.clone(), cand_model, cand_val, cand_grad));
                break;
            }

            step *= 0.5;
        }

        let Some((new_theta, new_model, new_val, new_grad)) = accepted else {
            break;
        };

        let s_vec: Vec<f64> = new_theta
            .iter()
            .zip(&theta)
            .map(|(&nt, &ot)| nt - ot)
            .collect();
        // For minimizing -LML, y_k = (-new_grad) - (-grad) = grad - new_grad.
        let y_vec: Vec<f64> = grad
            .iter()
            .zip(&new_grad)
            .map(|(&og, &ng)| og - ng)
            .collect();
        let sy: f64 = s_vec.iter().zip(&y_vec).map(|(&s, &y)| s * y).sum();

        if sy > 1e-12 {
            if s_hist.len() == mem {
                s_hist.remove(0);
                y_hist.remove(0);
                rho_hist.remove(0);
            }

            s_hist.push(s_vec);
            y_hist.push(y_vec);
            rho_hist.push(1.0 / sy);
        }

        let step_delta = new_val - best_val;
        theta = new_theta;
        best_model = new_model;
        best_val = new_val;
        grad = new_grad;

        if step_delta.abs() <= 1e-12 * (1.0 + best_val.abs()) {
            break;
        }
    }

    Ok(best_model)
}

use alloc::vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Arithmetic as _, Elementary as _, Float as _};

use crate::Error;

use super::fit::{build_lml_weight_matrix_into, inv_chol_diag, solve_lower, solve_upper_transpose};
use super::kernel::{GekLmlBlockSpec, GekLmlScratch, PrecomputedKernel};
use super::multifidelity::{MfDataView, MfModelParams, MultiFidelityGek, MultiFidelityLmlGradient};
use super::{GpKernel, GpLmlGradient, GpPrediction, GpPredictionWithGradient};

pub(super) struct MfLmlScalarGrads {
    pub(super) d_rho: f64,
    pub(super) low_d_var: f64,
    pub(super) low_d_vnoise: f64,
    pub(super) low_d_gnoise: f64,
    pub(super) disc_d_var: f64,
    pub(super) high_d_vnoise: f64,
    pub(super) high_d_gnoise: f64,
}

pub(super) fn compute_mf_lml_gradient_into(
    data: MfDataView<'_>,
    params: MfModelParams<'_>,
    low_prior_mean: f64,
    alpha: &[f64],
    w: &[f64],
    scratch: &mut GekLmlScratch,
    (low_d_ls, disc_d_ls): (&mut [f64], &mut [f64]),
) -> MfLmlScalarGrads {
    let MfDataView {
        dim,
        n_low,
        n_high,
        low_has_grad,
        high_has_grad,
        low_points,
        high_points,
        ..
    } = data;
    let MfModelParams {
        low: low_kern,
        disc: disc_kern,
        rho,
        low_value_noise,
        low_grad_noise,
        high_value_noise,
        high_grad_noise,
    } = params;
    let full_s = dim + 1;
    let s_low = if low_has_grad { full_s } else { 1 };
    let s_high = if high_has_grad { full_s } else { 1 };
    let m_low = n_low * s_low;
    let m = m_low + n_high * s_high;
    let rho2 = rho * rho;

    let mut d_rho = 0.0_f64;
    let mut low_d_var = 0.0_f64;
    let mut low_d_vnoise = 0.0_f64;
    let mut low_d_gnoise = 0.0_f64;
    let mut disc_d_var = 0.0_f64;
    let mut high_d_vnoise = 0.0_f64;
    let mut high_d_gnoise = 0.0_f64;

    low_d_ls.fill(0.0);
    disc_d_ls.fill(0.0);

    // Envelope-theorem mean contribution to d(LML)/d(rho):
    // alpha^T (d(H mu_hat)/d(rho)) = mu_L * sum_{j in high values} alpha_j.
    let mut high_alpha_sum = 0.0_f64;

    for j in 0..n_high {
        high_alpha_sum += alpha[m_low + j * s_high];
    }

    let mean_d_rho = low_prior_mean * high_alpha_sum;

    // Noise diagonal terms.
    for i in 0..n_low {
        let row0 = i * s_low;
        low_d_vnoise += w[row0 * m + row0] * low_value_noise;

        for r in 1..s_low {
            let idx = row0 + r;
            low_d_gnoise += w[idx * m + idx] * low_grad_noise;
        }
    }

    for j in 0..n_high {
        let row0 = m_low + j * s_high;
        high_d_vnoise += w[row0 * m + row0] * high_value_noise;

        for r in 1..s_high {
            let idx = row0 + r;
            high_d_gnoise += w[idx * m + idx] * high_grad_noise;
        }
    }

    // 1. Low-Low contribution to low_kernel.
    for i in 0..n_low {
        let pi = &low_points[i * dim..(i + 1) * dim];
        let row0 = i * s_low;

        for j in i..n_low {
            let pj = &low_points[j * dim..(j + 1) * dim];
            let col0 = j * s_low;
            let sym = if i == j { 1.0 } else { 2.0 };

            let dot = GpKernel::accumulate_gek_lml_block(
                low_kern,
                pi,
                pj,
                w,
                GekLmlBlockSpec {
                    w_stride: m,
                    row0,
                    col0,
                    has_row_grad: low_has_grad,
                    has_col_grad: low_has_grad,
                    scale: sym,
                },
                low_d_ls,
                scratch,
            );

            low_d_var += sym * dot;
        }
    }

    // 2. Low-High (& symmetric High-Low) contribution to rho and low_kernel.
    for i in 0..n_low {
        let pi = &low_points[i * dim..(i + 1) * dim];
        let row0 = i * s_low;

        for j in 0..n_high {
            let pj = &high_points[j * dim..(j + 1) * dim];
            let col0 = m_low + j * s_high;

            let dot = GpKernel::accumulate_gek_lml_block(
                low_kern,
                pi,
                pj,
                w,
                GekLmlBlockSpec {
                    w_stride: m,
                    row0,
                    col0,
                    has_row_grad: low_has_grad,
                    has_col_grad: high_has_grad,
                    scale: 2.0 * rho,
                },
                low_d_ls,
                scratch,
            );

            // Factor 2 accounts for both LH and HL blocks.
            d_rho += 2.0 * dot;
            low_d_var += 2.0 * rho * dot;
        }
    }

    // 3. High-High contribution to rho, low_kernel, and discrepancy_kernel.
    for i in 0..n_high {
        let pi = &high_points[i * dim..(i + 1) * dim];
        let row0 = m_low + i * s_high;

        for j in i..n_high {
            let pj = &high_points[j * dim..(j + 1) * dim];
            let col0 = m_low + j * s_high;
            let sym = if i == j { 1.0 } else { 2.0 };

            let dot_l = GpKernel::accumulate_gek_lml_block(
                low_kern,
                pi,
                pj,
                w,
                GekLmlBlockSpec {
                    w_stride: m,
                    row0,
                    col0,
                    has_row_grad: high_has_grad,
                    has_col_grad: high_has_grad,
                    scale: sym * rho2,
                },
                low_d_ls,
                scratch,
            );

            d_rho += sym * 2.0 * rho * dot_l;
            low_d_var += sym * rho2 * dot_l;

            let dot_d = GpKernel::accumulate_gek_lml_block(
                disc_kern,
                pi,
                pj,
                w,
                GekLmlBlockSpec {
                    w_stride: m,
                    row0,
                    col0,
                    has_row_grad: high_has_grad,
                    has_col_grad: high_has_grad,
                    scale: sym,
                },
                disc_d_ls,
                scratch,
            );

            disc_d_var += sym * dot_d;
        }
    }

    for g in low_d_ls.iter_mut() {
        *g *= 0.5;
    }

    for g in disc_d_ls.iter_mut() {
        *g *= 0.5;
    }

    MfLmlScalarGrads {
        d_rho: 0.5 * d_rho + mean_d_rho,
        low_d_var: 0.5 * low_d_var,
        low_d_vnoise: 0.5 * low_d_vnoise,
        low_d_gnoise: 0.5 * low_d_gnoise,
        disc_d_var: 0.5 * disc_d_var,
        high_d_vnoise: 0.5 * high_d_vnoise,
        high_d_gnoise: 0.5 * high_d_gnoise,
    }
}

impl MultiFidelityGek {
    /// Exact analytical gradient of the profiled multi-fidelity log marginal
    /// likelihood via the envelope theorem.
    #[must_use]
    pub fn log_marginal_likelihood_gradient(&self) -> MultiFidelityLmlGradient {
        let d = self.dim;
        let full_s = d + 1;
        let s_low = if self.low_has_grad { full_s } else { 1 };
        let s_high = if self.high_has_grad { full_s } else { 1 };
        let m = self.n_low * s_low + self.n_high * s_high;

        let inv_diag = inv_chol_diag(m, &self.chol_l);
        let mut buf = vec![0.0_f64; m];
        let mut w = vec![0.0_f64; m * m];

        build_lml_weight_matrix_into(m, &self.chol_l, &self.alpha, &inv_diag, &mut buf, &mut w);

        let (low_inv_l, low_inv_l2) = self.low_kernel.inv_length_scales(d);
        let (disc_inv_l, disc_inv_l2) = self.discrepancy_kernel.inv_length_scales(d);
        let mut low_d_ls = vec![0.0_f64; self.low_kernel.length_scale_count()];
        let mut disc_d_ls = vec![0.0_f64; self.discrepancy_kernel.length_scale_count()];
        let mut scratch = GekLmlScratch::new(d);

        let data = MfDataView {
            dim: d,
            n_low: self.n_low,
            n_high: self.n_high,
            low_has_grad: self.low_has_grad,
            high_has_grad: self.high_has_grad,
            low_points: &self.low_points,
            high_points: &self.high_points,
            raw_observations: &self.raw_observations,
        };
        let params = MfModelParams {
            low: PrecomputedKernel {
                family: self.low_kernel.family(),
                var: self.low_kernel.variance(),
                is_ard: self.low_kernel.is_ard(),
                inv_l: &low_inv_l,
                inv_l2: &low_inv_l2,
            },
            disc: PrecomputedKernel {
                family: self.discrepancy_kernel.family(),
                var: self.discrepancy_kernel.variance(),
                is_ard: self.discrepancy_kernel.is_ard(),
                inv_l: &disc_inv_l,
                inv_l2: &disc_inv_l2,
            },
            rho: self.rho,
            low_value_noise: self.low_value_noise,
            low_grad_noise: self.low_grad_noise,
            high_value_noise: self.high_value_noise,
            high_grad_noise: self.high_grad_noise,
        };
        let scalars = compute_mf_lml_gradient_into(
            data,
            params,
            self.low_prior_mean,
            &self.alpha,
            &w,
            &mut scratch,
            (&mut low_d_ls, &mut disc_d_ls),
        );

        MultiFidelityLmlGradient {
            d_rho: scalars.d_rho,
            low: GpLmlGradient {
                d_log_variance: scalars.low_d_var,
                d_log_length_scales: low_d_ls,
                d_log_noise_variance: scalars.low_d_vnoise,
                d_log_grad_noise_variance: scalars.low_d_gnoise,
            },
            discrepancy: GpLmlGradient {
                d_log_variance: scalars.disc_d_var,
                d_log_length_scales: disc_d_ls,
                d_log_noise_variance: scalars.high_d_vnoise,
                d_log_grad_noise_variance: scalars.high_d_gnoise,
            },
        }
    }

    /// Predict the high-fidelity posterior mean $\hat{f}_H(\mathbf{x})$ only.
    ///
    /// # Errors
    ///
    /// Rejects wrong dimension or non-finite coordinates.
    pub fn predict_mean(&self, x: &[f64]) -> Result<f64, Error> {
        if x.len() != self.dim {
            return Err(Error::Shape);
        }

        if !x.iter().all(|v| v.is_finite()) {
            return Err(Error::NonFinite);
        }

        let d = self.dim;
        let full_s = d + 1;
        let s_low = if self.low_has_grad { full_s } else { 1 };
        let s_high = if self.high_has_grad { full_s } else { 1 };
        let m_low = self.n_low * s_low;
        let rho = self.rho;
        let rho2 = rho * rho;

        let mut grad_l = vec![0.0_f64; d];
        let mut grad_d = vec![0.0_f64; d];
        let mut mean = rho * self.low_prior_mean + self.discrepancy_prior_mean;

        for i in 0..self.n_low {
            let pi = &self.low_points[i * d..(i + 1) * d];
            let base = i * s_low;

            if self.low_has_grad {
                let k = self.low_kernel.eval_with_grad_a(x, pi, &mut grad_l);
                mean += rho * k * self.alpha[base];

                for q in 0..d {
                    mean += rho * (-grad_l[q]) * self.alpha[base + 1 + q];
                }
            } else {
                mean += rho * self.low_kernel.eval(x, pi) * self.alpha[base];
            }
        }

        for j in 0..self.n_high {
            let pj = &self.high_points[j * d..(j + 1) * d];
            let base = m_low + j * s_high;

            if self.high_has_grad {
                let kl = self.low_kernel.eval_with_grad_a(x, pj, &mut grad_l);
                let kd = self.discrepancy_kernel.eval_with_grad_a(x, pj, &mut grad_d);
                mean += (rho2 * kl + kd) * self.alpha[base];

                for q in 0..d {
                    mean += (rho2 * (-grad_l[q]) + (-grad_d[q])) * self.alpha[base + 1 + q];
                }
            } else {
                let k = rho2 * self.low_kernel.eval(x, pj) + self.discrepancy_kernel.eval(x, pj);
                mean += k * self.alpha[base];
            }
        }

        if mean.is_finite() {
            Ok(mean)
        } else {
            Err(Error::NonFinite)
        }
    }

    /// Predict the high-fidelity posterior mean, variance, and standard deviation at `x`.
    ///
    /// # Errors
    ///
    /// Rejects wrong dimension or non-finite coordinates.
    pub fn predict(&self, x: &[f64]) -> Result<GpPrediction, Error> {
        if x.len() != self.dim {
            return Err(Error::Shape);
        }

        if !x.iter().all(|v| v.is_finite()) {
            return Err(Error::NonFinite);
        }

        let d = self.dim;
        let full_s = d + 1;
        let s_low = if self.low_has_grad { full_s } else { 1 };
        let s_high = if self.high_has_grad { full_s } else { 1 };
        let m_low = self.n_low * s_low;
        let m = m_low + self.n_high * s_high;
        let rho = self.rho;
        let rho2 = rho * rho;

        let mut k_star = vec![0.0_f64; m];
        let mut grad_l = vec![0.0_f64; d];
        let mut grad_d = vec![0.0_f64; d];
        let mut mean = rho * self.low_prior_mean + self.discrepancy_prior_mean;

        for i in 0..self.n_low {
            let pi = &self.low_points[i * d..(i + 1) * d];
            let base = i * s_low;

            if self.low_has_grad {
                let k = self.low_kernel.eval_with_grad_a(x, pi, &mut grad_l);
                let v0 = rho * k;
                k_star[base] = v0;
                mean += v0 * self.alpha[base];

                for q in 0..d {
                    let vq = rho * (-grad_l[q]);
                    k_star[base + 1 + q] = vq;
                    mean += vq * self.alpha[base + 1 + q];
                }
            } else {
                let v0 = rho * self.low_kernel.eval(x, pi);
                k_star[base] = v0;
                mean += v0 * self.alpha[base];
            }
        }

        for j in 0..self.n_high {
            let pj = &self.high_points[j * d..(j + 1) * d];
            let base = m_low + j * s_high;

            if self.high_has_grad {
                let kl = self.low_kernel.eval_with_grad_a(x, pj, &mut grad_l);
                let kd = self.discrepancy_kernel.eval_with_grad_a(x, pj, &mut grad_d);
                let v0 = rho2 * kl + kd;
                k_star[base] = v0;
                mean += v0 * self.alpha[base];

                for q in 0..d {
                    let vq = rho2 * (-grad_l[q]) + (-grad_d[q]);
                    k_star[base + 1 + q] = vq;
                    mean += vq * self.alpha[base + 1 + q];
                }
            } else {
                let v0 = rho2 * self.low_kernel.eval(x, pj) + self.discrepancy_kernel.eval(x, pj);
                k_star[base] = v0;
                mean += v0 * self.alpha[base];
            }
        }

        let mut v = vec![0.0_f64; m];
        solve_lower(m, &self.chol_l, &k_star, &mut v);

        let prior_var = rho2 * self.low_kernel.variance() + self.discrepancy_kernel.variance();
        let v_norm_sq: f64 = v.iter().map(|&vi| vi * vi).sum();
        let variance = (prior_var - v_norm_sq).max(0.0);

        if !mean.is_finite() || !variance.is_finite() {
            return Err(Error::NonFinite);
        }

        Ok(GpPrediction {
            mean,
            variance,
            std_dev: variance.sqrt(),
        })
    }

    /// Predict the high-fidelity posterior mean, variance, standard deviation,
    /// and exact spatial gradients $\nabla_x \hat{f}_H(x)$ and $\nabla_x \sigma_H^2(x)$.
    ///
    /// # Errors
    ///
    /// Rejects wrong dimension or non-finite coordinates.
    pub fn predict_with_gradient(&self, x: &[f64]) -> Result<GpPredictionWithGradient, Error> {
        if x.len() != self.dim {
            return Err(Error::Shape);
        }

        if !x.iter().all(|v| v.is_finite()) {
            return Err(Error::NonFinite);
        }

        let d = self.dim;
        let full_s = d + 1;
        let s_low = if self.low_has_grad { full_s } else { 1 };
        let s_high = if self.high_has_grad { full_s } else { 1 };
        let m_low = self.n_low * s_low;
        let m = m_low + self.n_high * s_high;
        let rho = self.rho;
        let rho2 = rho * rho;

        let mut k_star = vec![0.0_f64; m];
        let mut dk_star = vec![0.0_f64; d * m];
        let mut block_l = vec![0.0_f64; full_s * full_s];
        let mut block_d = vec![0.0_f64; full_s * full_s];
        let mut u_buf = vec![0.0_f64; d];
        let mut g_buf = vec![0.0_f64; d];

        let mut mean = rho * self.low_prior_mean + self.discrepancy_prior_mean;
        let mut mean_grad = vec![0.0_f64; d];

        for i in 0..self.n_low {
            let pi = &self.low_points[i * d..(i + 1) * d];
            let base = i * s_low;

            self.low_kernel
                .eval_gek_block(x, pi, &mut block_l, &mut u_buf, &mut g_buf);

            for c in 0..s_low {
                let val = rho * block_l[c];
                k_star[base + c] = val;
                mean += val * self.alpha[base + c];
            }

            for p in 0..d {
                let mut acc = 0.0_f64;

                for c in 0..s_low {
                    let dv = rho * block_l[(p + 1) * full_s + c];
                    dk_star[p * m + base + c] = dv;
                    acc += dv * self.alpha[base + c];
                }

                mean_grad[p] += acc;
            }
        }

        for j in 0..self.n_high {
            let pj = &self.high_points[j * d..(j + 1) * d];
            let base = m_low + j * s_high;

            self.low_kernel
                .eval_gek_block(x, pj, &mut block_l, &mut u_buf, &mut g_buf);
            self.discrepancy_kernel
                .eval_gek_block(x, pj, &mut block_d, &mut u_buf, &mut g_buf);

            for c in 0..s_high {
                let val = rho2 * block_l[c] + block_d[c];
                k_star[base + c] = val;
                mean += val * self.alpha[base + c];
            }

            for p in 0..d {
                let mut acc = 0.0_f64;

                for c in 0..s_high {
                    let idx = (p + 1) * full_s + c;
                    let dv = rho2 * block_l[idx] + block_d[idx];
                    dk_star[p * m + base + c] = dv;
                    acc += dv * self.alpha[base + c];
                }

                mean_grad[p] += acc;
            }
        }

        let mut v = vec![0.0_f64; m];
        let mut k_inv_kstar = vec![0.0_f64; m];

        solve_lower(m, &self.chol_l, &k_star, &mut v);
        solve_upper_transpose(m, &self.chol_l, &v, &mut k_inv_kstar);

        let prior_var = rho2 * self.low_kernel.variance() + self.discrepancy_kernel.variance();
        let v_norm_sq: f64 = v.iter().map(|&vi| vi * vi).sum();
        let variance = (prior_var - v_norm_sq).max(0.0);

        let mut variance_grad = vec![0.0_f64; d];

        for p in 0..d {
            let row = &dk_star[p * m..(p + 1) * m];
            let dot: f64 = row.iter().zip(&k_inv_kstar).map(|(&a, &b)| a * b).sum();
            variance_grad[p] = -2.0 * dot;
        }

        if !mean.is_finite()
            || !variance.is_finite()
            || !mean_grad.iter().all(|g| g.is_finite())
            || !variance_grad.iter().all(|g| g.is_finite())
        {
            return Err(Error::NonFinite);
        }

        Ok(GpPredictionWithGradient {
            mean,
            variance,
            std_dev: variance.sqrt(),
            mean_grad,
            variance_grad,
        })
    }

    /// Predict the posterior of the low-fidelity latent process $f_L(\mathbf{x})$
    /// conditioned jointly on both low- and high-fidelity observations.
    ///
    /// # Errors
    ///
    /// Rejects wrong dimension or non-finite coordinates.
    pub fn predict_low(&self, x: &[f64]) -> Result<GpPrediction, Error> {
        if x.len() != self.dim {
            return Err(Error::Shape);
        }

        if !x.iter().all(|v| v.is_finite()) {
            return Err(Error::NonFinite);
        }

        let d = self.dim;
        let full_s = d + 1;
        let s_low = if self.low_has_grad { full_s } else { 1 };
        let s_high = if self.high_has_grad { full_s } else { 1 };
        let m_low = self.n_low * s_low;
        let m = m_low + self.n_high * s_high;
        let rho = self.rho;

        let mut k_star = vec![0.0_f64; m];
        let mut grad_l = vec![0.0_f64; d];
        let mut mean = self.low_prior_mean;

        for i in 0..self.n_low {
            let pi = &self.low_points[i * d..(i + 1) * d];
            let base = i * s_low;

            if self.low_has_grad {
                let k = self.low_kernel.eval_with_grad_a(x, pi, &mut grad_l);
                k_star[base] = k;
                mean += k * self.alpha[base];

                for q in 0..d {
                    let vq = -grad_l[q];
                    k_star[base + 1 + q] = vq;
                    mean += vq * self.alpha[base + 1 + q];
                }
            } else {
                let k = self.low_kernel.eval(x, pi);
                k_star[base] = k;
                mean += k * self.alpha[base];
            }
        }

        for j in 0..self.n_high {
            let pj = &self.high_points[j * d..(j + 1) * d];
            let base = m_low + j * s_high;

            if self.high_has_grad {
                let k = self.low_kernel.eval_with_grad_a(x, pj, &mut grad_l);
                let v0 = rho * k;
                k_star[base] = v0;
                mean += v0 * self.alpha[base];

                for q in 0..d {
                    let vq = rho * (-grad_l[q]);
                    k_star[base + 1 + q] = vq;
                    mean += vq * self.alpha[base + 1 + q];
                }
            } else {
                let v0 = rho * self.low_kernel.eval(x, pj);
                k_star[base] = v0;
                mean += v0 * self.alpha[base];
            }
        }

        let mut v = vec![0.0_f64; m];
        solve_lower(m, &self.chol_l, &k_star, &mut v);

        let v_norm_sq: f64 = v.iter().map(|&vi| vi * vi).sum();
        let variance = (self.low_kernel.variance() - v_norm_sq).max(0.0);

        if !mean.is_finite() || !variance.is_finite() {
            return Err(Error::NonFinite);
        }

        Ok(GpPrediction {
            mean,
            variance,
            std_dev: variance.sqrt(),
        })
    }
}

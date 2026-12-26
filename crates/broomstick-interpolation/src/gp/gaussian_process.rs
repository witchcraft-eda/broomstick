use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Arithmetic as _, Elementary as _, Float as _};

use crate::Error;

use super::fit::{
    build_lml_weight_matrix, cholesky_lower, dot_unrolled8, inv_chol_diag, maximize_lml_lbfgs,
    solve_lower, solve_lower_inv_diag, solve_upper_transpose,
};
use super::{
    GpFitOptions, GpKernel, GpLmlGradient, GpPrediction, GpPredictionWithGradient, GpWorkspace,
};

/// Gaussian Process / Kriging surrogate providing posterior mean, predictive
/// variance, exact predictive gradients, analytical log marginal likelihood
/// gradients, MLE hyperparameter fitting, and Dubrule leave-one-out
/// cross-validation (LOOCV).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct GaussianProcess {
    dim: usize,
    n_points: usize,
    kernel: GpKernel,
    noise_variance: f64,
    prior_mean: f64,
    /// Flattened `n_points * dim` training points.
    points: Vec<f64>,
    /// Centered training targets `y_i - prior_mean`.
    centered_y: Vec<f64>,
    /// Lower Cholesky factor `L` of `K + noise_variance * I`.
    chol_l: Vec<f64>,
    /// Dual weights `alpha = (K + noise_variance * I)^{-1} (y - prior_mean)`.
    alpha: Vec<f64>,
    /// Log marginal likelihood $\log p(y \mid X)$.
    log_marginal_likelihood: f64,
    /// Precomputed per-axis `1 / length_scale`.
    #[cfg_attr(feature = "serde", serde(skip))]
    inv_length_scales: Vec<f64>,
    /// Precomputed `1 / chol_l[i, i]` for division-free triangular solves.
    #[cfg_attr(feature = "serde", serde(skip))]
    inv_chol_diag: Vec<f64>,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for GaussianProcess {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(serde::Deserialize)]
        struct RawGp {
            dim: usize,
            n_points: usize,
            kernel: GpKernel,
            noise_variance: f64,
            prior_mean: f64,
            points: Vec<f64>,
            centered_y: Vec<f64>,
            chol_l: Vec<f64>,
            alpha: Vec<f64>,
            log_marginal_likelihood: f64,
        }

        let raw = RawGp::deserialize(deserializer)?;

        if raw.dim == 0
            || raw.n_points == 0
            || !raw.noise_variance.is_finite()
            || raw.noise_variance < 0.0
            || !raw.prior_mean.is_finite()
            || !raw.log_marginal_likelihood.is_finite()
        {
            return Err(serde::de::Error::custom(
                "invalid GaussianProcess dimensions or scalar parameters",
            ));
        }

        raw.kernel
            .validate(raw.dim)
            .map_err(|_| serde::de::Error::custom("invalid GaussianProcess kernel"))?;

        let expected_pts = raw
            .n_points
            .checked_mul(raw.dim)
            .ok_or_else(|| serde::de::Error::custom("point count overflow"))?;
        let expected_mat = raw
            .n_points
            .checked_mul(raw.n_points)
            .ok_or_else(|| serde::de::Error::custom("covariance size overflow"))?;

        if raw.points.len() != expected_pts
            || raw.centered_y.len() != raw.n_points
            || raw.chol_l.len() != expected_mat
            || raw.alpha.len() != raw.n_points
        {
            return Err(serde::de::Error::custom(
                "GaussianProcess buffer length mismatch",
            ));
        }

        if !raw.points.iter().all(|v| v.is_finite())
            || !raw.centered_y.iter().all(|v| v.is_finite())
            || !raw.chol_l.iter().all(|v| v.is_finite())
            || !raw.alpha.iter().all(|v| v.is_finite())
        {
            return Err(serde::de::Error::custom(
                "non-finite entry in GaussianProcess state",
            ));
        }

        for i in 0..raw.n_points {
            if raw.chol_l[i * raw.n_points + i] <= 0.0 {
                return Err(serde::de::Error::custom(
                    "non-positive Cholesky diagonal in GaussianProcess",
                ));
            }
        }

        let (inv_length_scales, _) = raw.kernel.inv_length_scales(raw.dim);
        let inv_chol_diag = inv_chol_diag(raw.n_points, &raw.chol_l);

        Ok(Self {
            dim: raw.dim,
            n_points: raw.n_points,
            kernel: raw.kernel,
            noise_variance: raw.noise_variance,
            prior_mean: raw.prior_mean,
            points: raw.points,
            centered_y: raw.centered_y,
            chol_l: raw.chol_l,
            alpha: raw.alpha,
            log_marginal_likelihood: raw.log_marginal_likelihood,
            inv_length_scales,
            inv_chol_diag,
        })
    }
}

impl GaussianProcess {
    /// Fit a Gaussian Process surrogate to training sites `points`, targets `values`,
    /// covariance `kernel`, and observation noise variance `noise_variance >= 0.0`.
    ///
    /// # Errors
    ///
    /// Rejects empty or inconsistent shapes, non-finite inputs, invalid kernel or
    /// negative noise variance, or a non-positive-definite covariance matrix
    /// (e.g. duplicate points with `noise_variance == 0.0`).
    pub fn fit(
        points: &[&[f64]],
        values: &[f64],
        kernel: GpKernel,
        noise_variance: f64,
    ) -> Result<Self, Error> {
        if !noise_variance.is_finite() || noise_variance < 0.0 {
            return Err(Error::NonFinite);
        }

        let n = points.len();

        if n == 0 {
            return Err(Error::Shape);
        }

        if values.len() != n {
            return Err(Error::SampleCount {
                expected: n,
                actual: values.len(),
            });
        }

        let dim = points[0].len();

        if dim == 0 {
            return Err(Error::Shape);
        }

        kernel.validate(dim)?;

        let mut flat = Vec::with_capacity(n.checked_mul(dim).ok_or(Error::Shape)?);
        let mut mean_sum = 0.0_f64;

        for (i, (pt, &val)) in points.iter().zip(values.iter()).enumerate() {
            if pt.len() != dim {
                return Err(Error::Shape);
            }

            if !val.is_finite() {
                return Err(Error::NonFiniteSample { index: i });
            }

            mean_sum += val;

            for &c in *pt {
                if !c.is_finite() {
                    return Err(Error::NonFiniteSample { index: i });
                }

                flat.push(c);
            }
        }

        let prior_mean = mean_sum / (n as f64);
        let centered_y: Vec<f64> = values.iter().map(|&y| y - prior_mean).collect();

        Self::from_validated(dim, n, flat, prior_mean, centered_y, kernel, noise_variance)
    }

    fn from_validated(
        dim: usize,
        n: usize,
        points: Vec<f64>,
        prior_mean: f64,
        centered_y: Vec<f64>,
        kernel: GpKernel,
        noise_variance: f64,
    ) -> Result<Self, Error> {
        let mut gram = vec![0.0_f64; n * n];

        for i in 0..n {
            let pi = &points[i * dim..(i + 1) * dim];
            gram[i * n + i] = kernel.variance() + noise_variance;

            for j in (i + 1)..n {
                let pj = &points[j * dim..(j + 1) * dim];
                let kij = kernel.eval(pi, pj);
                gram[i * n + j] = kij;
                gram[j * n + i] = kij;
            }
        }

        let chol_l = cholesky_lower(n, &gram)?;
        let mut tmp = vec![0.0_f64; n];
        let mut alpha = vec![0.0_f64; n];

        solve_lower(n, &chol_l, &centered_y, &mut tmp);
        solve_upper_transpose(n, &chol_l, &tmp, &mut alpha);

        let mut data_fit = 0.0_f64;
        let mut log_det_half = 0.0_f64;

        for i in 0..n {
            data_fit += centered_y[i] * alpha[i];
            log_det_half += chol_l[i * n + i].ln();
        }

        let log_marginal_likelihood =
            -0.5 * data_fit - log_det_half - 0.5 * (n as f64) * core::f64::consts::TAU.ln();

        let (inv_length_scales, _) = kernel.inv_length_scales(dim);
        let inv_chol_diag = inv_chol_diag(n, &chol_l);

        Ok(Self {
            dim,
            n_points: n,
            kernel,
            noise_variance,
            prior_mean,
            points,
            centered_y,
            chol_l,
            alpha,
            log_marginal_likelihood,
            inv_length_scales,
            inv_chol_diag,
        })
    }

    /// Fit a Gaussian Process surrogate by maximizing the exact log marginal
    /// likelihood over kernel hyperparameters (and optionally `noise_variance`)
    /// using bounded L-BFGS with analytical LML gradients.
    ///
    /// # Errors
    ///
    /// Rejects invalid data, options, initial kernel, or initial covariance failure.
    pub fn fit_mle(
        points: &[&[f64]],
        values: &[f64],
        initial_kernel: GpKernel,
        initial_noise: f64,
        options: GpFitOptions,
    ) -> Result<Self, Error> {
        options.validate()?;

        let initial = Self::fit(points, values, initial_kernel.clone(), initial_noise)?;
        let dim = initial.dim;
        let n = initial.n_points;
        let flat = initial.points;
        let prior_mean = initial.prior_mean;
        let centered_y = initial.centered_y;

        let n_ls = initial_kernel.length_scale_count();
        let opt_noise = options.optimize_noise;
        let mut theta = Vec::with_capacity(1 + n_ls + usize::from(opt_noise));
        let mut lo = Vec::with_capacity(theta.capacity());
        let mut hi = Vec::with_capacity(theta.capacity());

        theta.push(initial_kernel.variance().ln());
        lo.push(options.min_variance.ln());
        hi.push(options.max_variance.ln());

        for m in 0..n_ls {
            theta.push(initial_kernel.length_scale_at(m).ln());
            lo.push(options.min_length_scale.ln());
            hi.push(options.max_length_scale.ln());
        }

        if opt_noise {
            theta.push(initial_noise.max(options.min_noise).ln());
            lo.push(options.min_noise.ln());
            hi.push(options.max_noise.ln());
        }

        maximize_lml_lbfgs(theta, &lo, &hi, &options, |params| {
            let variance = params[0].exp();
            let ls: Vec<f64> = params[1..=n_ls].iter().map(|&v| v.exp()).collect();
            let noise = if opt_noise {
                params[1 + n_ls].exp()
            } else {
                initial_noise
            };
            let kernel = initial_kernel.with_params(variance, &ls);
            let gp = Self::from_validated(
                dim,
                n,
                flat.clone(),
                prior_mean,
                centered_y.clone(),
                kernel,
                noise,
            )?;
            let lml = gp.log_marginal_likelihood();
            let g = gp.log_marginal_likelihood_gradient();
            let mut g_vec = Vec::with_capacity(params.len());

            g_vec.push(g.d_log_variance);
            g_vec.extend_from_slice(&g.d_log_length_scales);

            if opt_noise {
                g_vec.push(g.d_log_noise_variance);
            }

            Ok((gp, lml, g_vec))
        })
    }

    /// Input space dimension `d`.
    #[inline]
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Number of training observations.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.n_points
    }

    /// Always `false` for a fitted GP.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.n_points == 0
    }

    /// Borrow the covariance kernel.
    #[inline]
    #[must_use]
    pub const fn kernel(&self) -> &GpKernel {
        &self.kernel
    }

    /// Sample mean subtracted prior to conditioning.
    #[inline]
    #[must_use]
    pub const fn prior_mean(&self) -> f64 {
        self.prior_mean
    }

    /// Observation noise variance $\sigma_n^2$.
    #[inline]
    #[must_use]
    pub const fn noise_variance(&self) -> f64 {
        self.noise_variance
    }

    /// Log marginal likelihood $\log p(y \mid X)$ for hyperparameter selection.
    #[inline]
    #[must_use]
    pub const fn log_marginal_likelihood(&self) -> f64 {
        self.log_marginal_likelihood
    }

    /// Compute the exact analytical gradient of $\log p(\mathbf{y} \mid X, \theta)$
    /// with respect to $(\log \sigma_f^2, \log \ell_m, \log \sigma_n^2)$ via
    /// Rasmussen & Williams Eq. 5.9:
    ///
    /// $$\frac{\partial \log p}{\partial \theta_j} = \frac{1}{2} \operatorname{tr}\!\left((\boldsymbol{\alpha}\boldsymbol{\alpha}^\top - K^{-1}) \frac{\partial K}{\partial \theta_j}\right)$$
    #[must_use]
    pub fn log_marginal_likelihood_gradient(&self) -> GpLmlGradient {
        let n = self.n_points;
        let dim = self.dim;
        let w = build_lml_weight_matrix(n, &self.chol_l, &self.alpha);
        let is_ard = self.kernel.is_ard();
        let n_ls = self.kernel.length_scale_count();

        let mut d_log_var = 0.0_f64;
        let mut d_log_ls = vec![0.0_f64; n_ls];
        let mut d_log_noise = 0.0_f64;
        let mut pair_d_ls = vec![0.0_f64; dim];

        for i in 0..n {
            let pi = &self.points[i * dim..(i + 1) * dim];
            let w_ii = w[i * n + i];

            d_log_var += w_ii * self.kernel.variance();
            d_log_noise += w_ii * self.noise_variance;

            for j in (i + 1)..n {
                let pj = &self.points[j * dim..(j + 1) * dim];
                let w_ij = w[i * n + j];
                let k_ij = self.kernel.eval(pi, pj);

                // Symmetric off-diagonal contribution counted twice, then multiplied by 0.5 below.
                d_log_var += 2.0 * w_ij * k_ij;

                self.kernel.eval_d_log_length_scales(pi, pj, &mut pair_d_ls);

                if is_ard {
                    for m in 0..dim {
                        d_log_ls[m] += 2.0 * w_ij * pair_d_ls[m];
                    }
                } else {
                    let sum: f64 = pair_d_ls.iter().sum();
                    d_log_ls[0] += 2.0 * w_ij * sum;
                }
            }
        }

        for g in &mut d_log_ls {
            *g *= 0.5;
        }

        GpLmlGradient {
            d_log_variance: 0.5 * d_log_var,
            d_log_length_scales: d_log_ls,
            d_log_noise_variance: 0.5 * d_log_noise,
            d_log_grad_noise_variance: 0.0,
        }
    }

    /// Allocate a reusable [`GpWorkspace`] sized for zero-allocation [`Self::predict_with_workspace`] calls.
    #[must_use]
    pub fn new_workspace(&self) -> GpWorkspace {
        GpWorkspace::with_capacity(self.n_points)
    }

    /// Predict posterior mean only at `x` (avoids the triangular variance solve and allocates zero heap memory).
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

        let family = self.kernel.family();
        let var = self.kernel.variance();
        let inv_l = &self.inv_length_scales;
        let d = self.dim;
        let mut sum = self.prior_mean;

        for (i, &ai) in self.alpha.iter().enumerate() {
            let pi = &self.points[i * d..(i + 1) * d];
            sum += GpKernel::eval_precomputed(family, var, inv_l, x, pi) * ai;
        }

        if sum.is_finite() {
            Ok(sum)
        } else {
            Err(Error::NonFinite)
        }
    }

    #[inline]
    fn predict_into_slices(
        &self,
        x: &[f64],
        k_star: &mut [f64],
        v: &mut [f64],
    ) -> Result<GpPrediction, Error> {
        let n = self.n_points;
        let d = self.dim;
        let family = self.kernel.family();
        let var = self.kernel.variance();
        let inv_l = &self.inv_length_scales;
        let mut mean = self.prior_mean;

        for (i, (slot, &ai)) in k_star[..n].iter_mut().zip(&self.alpha).enumerate() {
            let pi = &self.points[i * d..(i + 1) * d];
            let k = GpKernel::eval_precomputed(family, var, inv_l, x, pi);
            *slot = k;
            mean += k * ai;
        }

        solve_lower_inv_diag(
            n,
            &self.chol_l,
            &self.inv_chol_diag,
            &k_star[..n],
            &mut v[..n],
        );

        let v_norm_sq = dot_unrolled8(&v[..n], &v[..n]);
        let variance = (var - v_norm_sq).max(0.0);

        if !mean.is_finite() || !variance.is_finite() {
            return Err(Error::NonFinite);
        }

        Ok(GpPrediction {
            mean,
            variance,
            std_dev: variance.sqrt(),
        })
    }

    /// Predict posterior mean, latent variance $\sigma^2(x) \ge 0$, and standard
    /// deviation $\sigma(x)$ at query point `x` using a reusable [`GpWorkspace`]
    /// with zero heap allocations once initialized.
    ///
    /// # Errors
    ///
    /// Rejects wrong dimension or non-finite coordinates.
    pub fn predict_with_workspace(
        &self,
        x: &[f64],
        workspace: &mut GpWorkspace,
    ) -> Result<GpPrediction, Error> {
        if x.len() != self.dim {
            return Err(Error::Shape);
        }

        if !x.iter().all(|v| v.is_finite()) {
            return Err(Error::NonFinite);
        }

        let n = self.n_points;
        workspace.ensure_len(n);

        self.predict_into_slices(x, &mut workspace.k_star[..n], &mut workspace.v[..n])
    }

    /// Predict posterior mean, latent variance $\sigma^2(x) \ge 0$, and standard
    /// deviation $\sigma(x)$ at query point `x`.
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

        let n = self.n_points;

        if n <= 128 {
            let mut k_star = [0.0_f64; 128];
            let mut v = [0.0_f64; 128];

            return self.predict_into_slices(x, &mut k_star[..n], &mut v[..n]);
        }

        let mut k_star = vec![0.0_f64; n];
        let mut v = vec![0.0_f64; n];

        self.predict_into_slices(x, &mut k_star, &mut v)
    }

    /// Predict posterior mean, variance, standard deviation, and exact spatial
    /// gradients $\nabla_x \hat{y}(x)$ and $\nabla_x \sigma^2(x)$ at `x`.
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

        let n = self.n_points;
        let d = self.dim;
        let mut k_star = vec![0.0_f64; n];
        let mut dk_star = vec![0.0_f64; n * d];
        let mut mean = self.prior_mean;
        let mut mean_grad = vec![0.0_f64; d];

        for i in 0..n {
            let pi = &self.points[i * d..(i + 1) * d];
            let g_slice = &mut dk_star[i * d..(i + 1) * d];
            let k = self.kernel.eval_with_grad_a(x, pi, g_slice);
            let ai = self.alpha[i];

            k_star[i] = k;
            mean += k * ai;

            for axis in 0..d {
                mean_grad[axis] += g_slice[axis] * ai;
            }
        }

        let mut v = vec![0.0_f64; n];
        let mut k_inv_kstar = vec![0.0_f64; n];

        solve_lower(n, &self.chol_l, &k_star, &mut v);
        solve_upper_transpose(n, &self.chol_l, &v, &mut k_inv_kstar);

        let v_norm_sq: f64 = v.iter().map(|&vi| vi * vi).sum();
        let variance = (self.kernel.variance() - v_norm_sq).max(0.0);

        // d(sigma^2)/dx_p = -2 (dk_*/dx_p)^T K^{-1} k_*.
        let mut variance_grad = vec![0.0_f64; d];

        for i in 0..n {
            let coeff = -2.0 * k_inv_kstar[i];
            let g_slice = &dk_star[i * d..(i + 1) * d];

            for axis in 0..d {
                variance_grad[axis] += coeff * g_slice[axis];
            }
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

    /// Compute exact analytical leave-one-out cross-validation (LOOCV) predictions
    /// for all `n` training points using Dubrule's formula (Rasmussen & Williams
    /// Eq. 5.12):
    ///
    /// $$\mu_{-i} = y_i - \frac{\alpha_i}{[K^{-1}]_{ii}}, \qquad \sigma^2_{-i} = \frac{1}{[K^{-1}]_{ii}}$$
    #[must_use]
    pub fn leave_one_out(&self) -> Vec<GpPrediction> {
        let n = self.n_points;
        let mut out = Vec::with_capacity(n);
        let mut e_i = vec![0.0_f64; n];
        let mut v = vec![0.0_f64; n];

        for i in 0..n {
            e_i.fill(0.0);
            e_i[i] = 1.0;
            solve_lower(n, &self.chol_l, &e_i, &mut v);

            let k_inv_ii: f64 = v.iter().map(|&x| x * x).sum();
            let y_i = self.centered_y[i] + self.prior_mean;
            let mean = y_i - self.alpha[i] / k_inv_ii;
            let variance = (1.0 / k_inv_ii).max(0.0);

            out.push(GpPrediction {
                mean,
                variance,
                std_dev: variance.sqrt(),
            });
        }

        out
    }
}

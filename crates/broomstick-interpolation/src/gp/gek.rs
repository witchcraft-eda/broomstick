use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Arithmetic as _, Elementary as _, Float as _};

use crate::Error;

use super::fit::{
    LmlObjective, build_lml_weight_matrix_into, cholesky_lower_into, dot_unrolled8,
    fill_inv_chol_diag, inv_chol_diag, maximize_lml_lbfgs, solve_lower, solve_lower_inv_diag,
    solve_upper_transpose, solve_upper_transpose_inv_diag,
};
use super::kernel::{GekLmlBlockSpec, GekLmlScratch, KernelFamily, PrecomputedKernel};
use super::{
    GpFitOptions, GpKernel, GpLmlGradient, GpPrediction, GpPredictionWithGradient, GpWorkspace,
};

/// Gradient-Enhanced Kriging (`GEK`) surrogate jointly conditioning on both
/// scalar function values $f(\mathbf{x}_i)$ and exact adjoint gradients
/// $\nabla f(\mathbf{x}_i)$ via the full $(1 + d) \times (1 + d)$ block
/// covariance kernel.
///
/// For smooth design spaces of dimension $d$, each gradient observation supplies
/// $d$ additional linear constraints on the latent Gaussian Process, typically
/// reducing prediction RMSE by `5×–20×` compared to value-only GP surrogates.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct GradientEnhancedGp {
    dim: usize,
    n_points: usize,
    kernel: GpKernel,
    value_noise: f64,
    grad_noise: f64,
    prior_mean: f64,
    /// Flattened `n_points * dim` training coordinates.
    points: Vec<f64>,
    /// Stacked observation vector of length `m = n_points * (dim + 1)`, ordered
    /// per site as `[y_i - prior_mean, df_i/dx_0, ..., df_i/dx_{d-1}]`.
    observations: Vec<f64>,
    /// Lower Cholesky factor `L` of the `m × m` block covariance matrix.
    chol_l: Vec<f64>,
    /// Dual weights `alpha = K_gek^{-1} observations` of length `m`.
    alpha: Vec<f64>,
    /// Log marginal likelihood $\log p(\mathbf{y}, \nabla\mathbf{y} \mid X)$.
    log_marginal_likelihood: f64,
    /// Precomputed per-axis `1 / length_scale`.
    #[cfg_attr(feature = "serde", serde(skip))]
    inv_length_scales: Vec<f64>,
    /// Precomputed per-axis `1 / length_scale^2`.
    #[cfg_attr(feature = "serde", serde(skip))]
    inv_length_scales_sq: Vec<f64>,
    /// Precomputed `1 / chol_l[i, i]` for division-free triangular solves.
    #[cfg_attr(feature = "serde", serde(skip))]
    inv_chol_diag: Vec<f64>,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for GradientEnhancedGp {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(serde::Deserialize)]
        struct RawGek {
            dim: usize,
            n_points: usize,
            kernel: GpKernel,
            value_noise: f64,
            grad_noise: f64,
            prior_mean: f64,
            points: Vec<f64>,
            observations: Vec<f64>,
            chol_l: Vec<f64>,
            alpha: Vec<f64>,
            log_marginal_likelihood: f64,
        }

        let raw = RawGek::deserialize(deserializer)?;

        if raw.dim == 0
            || raw.n_points == 0
            || !raw.value_noise.is_finite()
            || raw.value_noise < 0.0
            || !raw.grad_noise.is_finite()
            || raw.grad_noise < 0.0
            || !raw.prior_mean.is_finite()
            || !raw.log_marginal_likelihood.is_finite()
        {
            return Err(serde::de::Error::custom(
                "invalid GradientEnhancedGp dimensions or scalar parameters",
            ));
        }

        raw.kernel
            .validate(raw.dim)
            .map_err(|_| serde::de::Error::custom("invalid GradientEnhancedGp kernel"))?;

        let stride = raw
            .dim
            .checked_add(1)
            .ok_or_else(|| serde::de::Error::custom("dimension overflow"))?;
        let m = raw
            .n_points
            .checked_mul(stride)
            .ok_or_else(|| serde::de::Error::custom("observation count overflow"))?;
        let expected_pts = raw
            .n_points
            .checked_mul(raw.dim)
            .ok_or_else(|| serde::de::Error::custom("point count overflow"))?;
        let expected_mat = m
            .checked_mul(m)
            .ok_or_else(|| serde::de::Error::custom("covariance size overflow"))?;

        if raw.points.len() != expected_pts
            || raw.observations.len() != m
            || raw.chol_l.len() != expected_mat
            || raw.alpha.len() != m
        {
            return Err(serde::de::Error::custom(
                "GradientEnhancedGp buffer length mismatch",
            ));
        }

        if !raw.points.iter().all(|v| v.is_finite())
            || !raw.observations.iter().all(|v| v.is_finite())
            || !raw.chol_l.iter().all(|v| v.is_finite())
            || !raw.alpha.iter().all(|v| v.is_finite())
        {
            return Err(serde::de::Error::custom(
                "non-finite entry in GradientEnhancedGp state",
            ));
        }

        for i in 0..m {
            if raw.chol_l[i * m + i] <= 0.0 {
                return Err(serde::de::Error::custom(
                    "non-positive Cholesky diagonal in GradientEnhancedGp",
                ));
            }
        }

        let (inv_length_scales, inv_length_scales_sq) = raw.kernel.inv_length_scales(raw.dim);
        let inv_chol_diag = inv_chol_diag(m, &raw.chol_l);

        Ok(Self {
            dim: raw.dim,
            n_points: raw.n_points,
            kernel: raw.kernel,
            value_noise: raw.value_noise,
            grad_noise: raw.grad_noise,
            prior_mean: raw.prior_mean,
            points: raw.points,
            observations: raw.observations,
            chol_l: raw.chol_l,
            alpha: raw.alpha,
            log_marginal_likelihood: raw.log_marginal_likelihood,
            inv_length_scales,
            inv_length_scales_sq,
            inv_chol_diag,
        })
    }
}

struct ValidatedGekInputs {
    dim: usize,
    n: usize,
    points: Vec<f64>,
    prior_mean: f64,
    observations: Vec<f64>,
}

impl GradientEnhancedGp {
    fn validate_fit_inputs(
        points: &[&[f64]],
        values: &[f64],
        gradients: &[&[f64]],
        kernel: &GpKernel,
        value_noise: f64,
        grad_noise: f64,
    ) -> Result<ValidatedGekInputs, Error> {
        if !value_noise.is_finite()
            || value_noise < 0.0
            || !grad_noise.is_finite()
            || grad_noise < 0.0
        {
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

        if gradients.len() != n {
            return Err(Error::SampleCount {
                expected: n,
                actual: gradients.len(),
            });
        }

        let dim = points[0].len();

        if dim == 0 {
            return Err(Error::Shape);
        }

        kernel.validate(dim)?;

        let stride = dim.checked_add(1).ok_or(Error::Shape)?;
        let m = n.checked_mul(stride).ok_or(Error::Shape)?;
        let mut flat = Vec::with_capacity(n.checked_mul(dim).ok_or(Error::Shape)?);
        let mut mean_sum = 0.0_f64;

        for (i, ((pt, &val), grad)) in points
            .iter()
            .zip(values.iter())
            .zip(gradients.iter())
            .enumerate()
        {
            if pt.len() != dim || grad.len() != dim {
                return Err(Error::Shape);
            }

            if !val.is_finite()
                || !pt.iter().all(|c| c.is_finite())
                || !grad.iter().all(|g| g.is_finite())
            {
                return Err(Error::NonFiniteSample { index: i });
            }

            mean_sum += val;
            flat.extend_from_slice(pt);
        }

        let prior_mean = mean_sum / (n as f64);
        let mut observations = Vec::with_capacity(m);

        for (&val, grad) in values.iter().zip(gradients.iter()) {
            observations.push(val - prior_mean);
            observations.extend_from_slice(grad);
        }

        Ok(ValidatedGekInputs {
            dim,
            n,
            points: flat,
            prior_mean,
            observations,
        })
    }

    /// Fit a Gradient-Enhanced Kriging surrogate to sites `points`, scalar targets
    /// `values`, and exact gradients `gradients` (`gradients[i].len() == dim`),
    /// using covariance `kernel`, value observation noise variance `value_noise >= 0`,
    /// and gradient observation noise variance `grad_noise >= 0`.
    ///
    /// # Errors
    ///
    /// Rejects empty or mismatched shapes, non-finite coordinates/values/gradients,
    /// invalid kernel or negative noise variances, or a non-SPD block covariance
    /// matrix.
    pub fn fit(
        points: &[&[f64]],
        values: &[f64],
        gradients: &[&[f64]],
        kernel: GpKernel,
        value_noise: f64,
        grad_noise: f64,
    ) -> Result<Self, Error> {
        let inp =
            Self::validate_fit_inputs(points, values, gradients, &kernel, value_noise, grad_noise)?;

        Self::from_validated(inp, kernel, value_noise, grad_noise)
    }

    /// Construct a [`GradientEnhancedGp`] directly from a pre-factored lower
    /// Cholesky factor `chol_l` ($m \times m$, row-major, $m = n (d + 1)$) and
    /// dual weight vector `alpha` (length $m$), avoiding an $O(m^3)$ covariance
    /// refactorization.
    ///
    /// `points` is the flattened `n * dim` training matrix (row-major) and
    /// `observations` is the stacked length-$m$ observation vector ordered per
    /// site as `[y_i - prior_mean, df_i/dx_0, ..., df_i/dx_{d-1}]`. The log
    /// marginal likelihood is computed directly in $O(m)$ from
    /// `(observations, chol_l, alpha)`.
    ///
    /// # Errors
    ///
    /// Rejects zero `dim` or empty sample set, mismatched buffer lengths or
    /// arithmetic overflow, invalid `kernel`, negative noise variances, any
    /// non-finite scalar or buffer entry, or a non-positive Cholesky diagonal entry.
    #[allow(clippy::too_many_arguments)]
    pub fn from_fitted_parts(
        dim: usize,
        points: Vec<f64>,
        observations: Vec<f64>,
        prior_mean: f64,
        kernel: GpKernel,
        value_noise: f64,
        grad_noise: f64,
        chol_l: Vec<f64>,
        alpha: Vec<f64>,
    ) -> Result<Self, Error> {
        if dim == 0 || points.is_empty() || !points.len().is_multiple_of(dim) {
            return Err(Error::Shape);
        }

        if !prior_mean.is_finite()
            || !value_noise.is_finite()
            || value_noise < 0.0
            || !grad_noise.is_finite()
            || grad_noise < 0.0
        {
            return Err(Error::NonFinite);
        }

        kernel.validate(dim)?;

        let n = points.len() / dim;
        let stride = dim.checked_add(1).ok_or(Error::Shape)?;
        let m = n.checked_mul(stride).ok_or(Error::Shape)?;
        let expected_mat = m.checked_mul(m).ok_or(Error::Shape)?;

        if observations.len() != m || chol_l.len() != expected_mat || alpha.len() != m {
            return Err(Error::Shape);
        }

        if !points.iter().all(|v| v.is_finite())
            || !observations.iter().all(|v| v.is_finite())
            || !chol_l.iter().all(|v| v.is_finite())
            || !alpha.iter().all(|v| v.is_finite())
        {
            return Err(Error::NonFinite);
        }

        let mut log_det_half = 0.0_f64;

        for i in 0..m {
            let diag = chol_l[i * m + i];

            if diag <= 0.0 {
                return Err(Error::Shape);
            }

            log_det_half += diag.ln();
        }

        let (inv_length_scales, inv_length_scales_sq) = kernel.inv_length_scales(dim);
        let inv_chol_diag = inv_chol_diag(m, &chol_l);
        let mut tmp = vec![0.0_f64; m];

        solve_lower_inv_diag(m, &chol_l, &inv_chol_diag, &observations, &mut tmp);

        let data_fit = dot_unrolled8(&tmp, &tmp);
        let log_marginal_likelihood =
            -0.5 * data_fit - log_det_half - 0.5 * (m as f64) * core::f64::consts::TAU.ln();

        if !log_marginal_likelihood.is_finite() {
            return Err(Error::NonFinite);
        }

        Ok(Self {
            dim,
            n_points: n,
            kernel,
            value_noise,
            grad_noise,
            prior_mean,
            points,
            observations,
            chol_l,
            alpha,
            log_marginal_likelihood,
            inv_length_scales,
            inv_length_scales_sq,
            inv_chol_diag,
        })
    }

    fn from_validated(
        inp: ValidatedGekInputs,
        kernel: GpKernel,
        value_noise: f64,
        grad_noise: f64,
    ) -> Result<Self, Error> {
        let ValidatedGekInputs {
            dim,
            n,
            points,
            prior_mean,
            observations,
        } = inp;
        let stride = dim + 1;
        let m = n * stride;
        let mm = m.checked_mul(m).ok_or(Error::Shape)?;
        let (inv_length_scales, inv_length_scales_sq) = kernel.inv_length_scales(dim);

        let mut gram = vec![0.0_f64; mm];
        let mut chol_l = vec![0.0_f64; mm];
        let mut inv_chol_diag = vec![0.0_f64; m];
        let mut tmp = vec![0.0_f64; m];
        let mut alpha = vec![0.0_f64; m];
        let mut block = vec![0.0_f64; stride * stride];
        let mut g_buf = vec![0.0_f64; dim];

        let kern = PrecomputedKernel {
            family: kernel.family(),
            var: kernel.variance(),
            is_ard: kernel.is_ard(),
            inv_l: &inv_length_scales,
            inv_l2: &inv_length_scales_sq,
        };
        let mut scratch = GekFactorScratch {
            block: &mut block,
            g_buf: &mut g_buf,
            gram: &mut gram,
            chol_l: &mut chol_l,
            inv_diag: &mut inv_chol_diag,
            tmp: &mut tmp,
            alpha: &mut alpha,
        };
        let log_marginal_likelihood = factor_gek_gram_into(
            dim,
            n,
            kern,
            (value_noise, grad_noise),
            &points,
            &observations,
            &mut scratch,
        )?;

        Ok(Self {
            dim,
            n_points: n,
            kernel,
            value_noise,
            grad_noise,
            prior_mean,
            points,
            observations,
            chol_l,
            alpha,
            log_marginal_likelihood,
            inv_length_scales,
            inv_length_scales_sq,
            inv_chol_diag,
        })
    }

    /// Fit a [`GradientEnhancedGp`] by maximizing the exact joint value+gradient
    /// log marginal likelihood over kernel hyperparameters using bounded L-BFGS.
    ///
    /// # Errors
    ///
    /// Rejects invalid data, options, initial kernel, or initial covariance failure.
    pub fn fit_mle(
        points: &[&[f64]],
        values: &[f64],
        gradients: &[&[f64]],
        initial_kernel: GpKernel,
        value_noise: f64,
        grad_noise: f64,
        options: GpFitOptions,
    ) -> Result<Self, Error> {
        options.validate()?;

        let inp = Self::validate_fit_inputs(
            points,
            values,
            gradients,
            &initial_kernel,
            value_noise,
            grad_noise,
        )?;
        let dim = inp.dim;
        let n = inp.n;
        let flat = inp.points;
        let prior_mean = inp.prior_mean;
        let observations = inp.observations;
        let stride = dim + 1;
        let m = n * stride;
        let mm = m.checked_mul(m).ok_or(Error::Shape)?;

        let n_ls = initial_kernel.length_scale_count();
        let opt_noise = options.optimize_noise;
        let mut theta = Vec::with_capacity(1 + n_ls + 2 * usize::from(opt_noise));
        let mut lo = Vec::with_capacity(theta.capacity());
        let mut hi = Vec::with_capacity(theta.capacity());

        theta.push(initial_kernel.variance().ln());
        lo.push(options.min_variance.ln());
        hi.push(options.max_variance.ln());

        for k in 0..n_ls {
            theta.push(initial_kernel.length_scale_at(k).ln());
            lo.push(options.min_length_scale.ln());
            hi.push(options.max_length_scale.ln());
        }

        if opt_noise {
            theta.push(value_noise.max(options.min_noise).ln());
            lo.push(options.min_noise.ln());
            hi.push(options.max_noise.ln());

            theta.push(grad_noise.max(options.min_noise).ln());
            lo.push(options.min_noise.ln());
            hi.push(options.max_noise.ln());
        }

        let mut ws = GekLmlWorkspace {
            dim,
            n,
            m,
            family: initial_kernel.family(),
            is_ard: initial_kernel.is_ard(),
            n_ls,
            opt_noise,
            initial_value_noise: value_noise,
            initial_grad_noise: grad_noise,
            points: flat,
            observations,
            gram: vec![0.0_f64; mm],
            chol_l: vec![0.0_f64; mm],
            inv_diag: vec![0.0_f64; m],
            tmp: vec![0.0_f64; m],
            alpha: vec![0.0_f64; m],
            w: vec![0.0_f64; mm],
            block: vec![0.0_f64; stride * stride],
            inv_l: vec![0.0_f64; dim],
            inv_l2: vec![0.0_f64; dim],
            g_buf: vec![0.0_f64; dim],
            ls_buf: vec![0.0_f64; n_ls],
            d_log_ls: vec![0.0_f64; n_ls],
            lml_scratch: GekLmlScratch::new(dim),
            variance: initial_kernel.variance(),
            value_noise,
            grad_noise,
            lml: 0.0,
        };

        let _ = maximize_lml_lbfgs(theta, &lo, &hi, &options, &mut ws)?;
        let kernel = initial_kernel.with_params(ws.variance, &ws.ls_buf);

        Ok(Self {
            dim,
            n_points: n,
            kernel,
            value_noise: ws.value_noise,
            grad_noise: ws.grad_noise,
            prior_mean,
            points: ws.points,
            observations: ws.observations,
            chol_l: ws.chol_l,
            alpha: ws.alpha,
            log_marginal_likelihood: ws.lml,
            inv_length_scales: ws.inv_l,
            inv_length_scales_sq: ws.inv_l2,
            inv_chol_diag: ws.inv_diag,
        })
    }

    /// Input space dimension `d`.
    #[inline]
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Number of training sites (`total_observations == len() * (dim() + 1)`).
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.n_points
    }

    /// Always `false` for a fitted GEK model.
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

    /// Sample mean subtracted from scalar value observations prior to conditioning.
    #[inline]
    #[must_use]
    pub const fn prior_mean(&self) -> f64 {
        self.prior_mean
    }

    /// Value observation noise variance $\sigma_n^2$.
    #[inline]
    #[must_use]
    pub const fn value_noise(&self) -> f64 {
        self.value_noise
    }

    /// Gradient observation noise variance $\sigma_g^2$.
    #[inline]
    #[must_use]
    pub const fn grad_noise(&self) -> f64 {
        self.grad_noise
    }

    /// Flattened row-major `len() * dim()` training sites.
    #[inline]
    #[must_use]
    pub fn points(&self) -> &[f64] {
        &self.points
    }

    /// Stacked observation vector of length `len() * (dim() + 1)`, ordered per site
    /// as `[y_i - prior_mean, df_i/dx_0, ..., df_i/dx_{d-1}]`.
    #[inline]
    #[must_use]
    pub fn observations(&self) -> &[f64] {
        &self.observations
    }

    /// Row-major `m × m` (`m = len() * (dim() + 1)`) lower Cholesky factor $L$
    /// of the joint block covariance matrix.
    #[inline]
    #[must_use]
    pub fn cholesky_factor(&self) -> &[f64] {
        &self.chol_l
    }

    /// Dual weight vector $\boldsymbol{\alpha} = K_{\text{gek}}^{-1} \mathbf{y}_{\text{obs}}$
    /// of length `m = len() * (dim() + 1)`.
    #[inline]
    #[must_use]
    pub fn alpha(&self) -> &[f64] {
        &self.alpha
    }

    /// Joint value+gradient log marginal likelihood $\log p(\mathbf{y}, \nabla \mathbf{y} \mid X)$.
    #[inline]
    #[must_use]
    pub const fn log_marginal_likelihood(&self) -> f64 {
        self.log_marginal_likelihood
    }

    /// Exact analytical gradient of the joint GEK log marginal likelihood with
    /// respect to $(\log \sigma_f^2, \log \ell_m, \log \sigma_n^2, \log \sigma_g^2)$.
    #[must_use]
    pub fn log_marginal_likelihood_gradient(&self) -> GpLmlGradient {
        let d = self.dim;
        let n = self.n_points;
        let m = n * (d + 1);
        let mut w = vec![0.0_f64; m * m];
        let mut buf = vec![0.0_f64; m];

        build_lml_weight_matrix_into(
            m,
            &self.chol_l,
            &self.alpha,
            &self.inv_chol_diag,
            &mut buf,
            &mut w,
        );

        let mut d_log_ls = vec![0.0_f64; self.kernel.length_scale_count()];
        let mut scratch = GekLmlScratch::new(d);
        let kern = PrecomputedKernel {
            family: self.kernel.family(),
            var: self.kernel.variance(),
            is_ard: self.kernel.is_ard(),
            inv_l: &self.inv_length_scales,
            inv_l2: &self.inv_length_scales_sq,
        };
        let (d_log_variance, d_log_noise_variance, d_log_grad_noise_variance) =
            compute_gek_lml_gradient_into(
                (d, n),
                kern,
                (self.value_noise, self.grad_noise),
                &self.points,
                &w,
                &mut scratch,
                &mut d_log_ls,
            );

        GpLmlGradient {
            d_log_variance,
            d_log_length_scales: d_log_ls,
            d_log_noise_variance,
            d_log_grad_noise_variance,
        }
    }

    /// Allocate a reusable [`GpWorkspace`] sized for zero-allocation [`Self::predict_with_workspace`] calls.
    #[must_use]
    pub fn new_workspace(&self) -> GpWorkspace {
        GpWorkspace::with_capacity(self.n_points * (self.dim + 1))
    }

    /// Predict posterior mean only at `x` with zero heap allocations.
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
        let stride = d + 1;
        let family = self.kernel.family();
        let var = self.kernel.variance();
        let inv_l = &self.inv_length_scales;
        let inv_l2 = &self.inv_length_scales_sq;
        let mut mean = self.prior_mean;

        for i in 0..self.n_points {
            let pi = &self.points[i * d..(i + 1) * d];
            let base = i * stride;
            let alpha_block = &self.alpha[base..base + stride];

            mean += GpKernel::eval_gek_mean_contrib(family, var, inv_l, inv_l2, x, pi, alpha_block);
        }

        if mean.is_finite() {
            Ok(mean)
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
        let d = self.dim;
        let stride = d + 1;
        let m = self.n_points * stride;
        let kern = PrecomputedKernel {
            family: self.kernel.family(),
            var: self.kernel.variance(),
            is_ard: self.kernel.is_ard(),
            inv_l: &self.inv_length_scales,
            inv_l2: &self.inv_length_scales_sq,
        };
        let mut mean = self.prior_mean;

        for i in 0..self.n_points {
            let pi = &self.points[i * d..(i + 1) * d];
            let base = i * stride;

            mean += GpKernel::fill_gek_kstar_block(
                kern,
                x,
                pi,
                &mut k_star[base..base + stride],
                &self.alpha[base..base + stride],
            );
        }

        solve_lower_inv_diag(
            m,
            &self.chol_l,
            &self.inv_chol_diag,
            &k_star[..m],
            &mut v[..m],
        );

        let v_norm_sq = dot_unrolled8(&v[..m], &v[..m]);
        let variance = (kern.var - v_norm_sq).max(0.0);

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

        let m = self.n_points * (self.dim + 1);
        workspace.ensure_len(m);

        self.predict_into_slices(x, &mut workspace.k_star[..m], &mut workspace.v[..m])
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

        let m = self.n_points * (self.dim + 1);

        if m <= 320 {
            let mut k_star = [0.0_f64; 320];
            let mut v = [0.0_f64; 320];

            return self.predict_into_slices(x, &mut k_star[..m], &mut v[..m]);
        }

        let mut k_star = vec![0.0_f64; m];
        let mut v = vec![0.0_f64; m];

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

        let d = self.dim;
        let stride = d + 1;
        let m = self.n_points * stride;
        let mut k_star = vec![0.0_f64; m];
        // Row p of dk_star is d/dx_p k_star (length m), for p in 0..d.
        let mut dk_star = vec![0.0_f64; d * m];
        let mut block = vec![0.0_f64; stride * stride];
        let mut u_buf = vec![0.0_f64; d];
        let mut g_buf = vec![0.0_f64; d];

        let mut mean = self.prior_mean;
        let mut mean_grad = vec![0.0_f64; d];

        for i in 0..self.n_points {
            let pi = &self.points[i * d..(i + 1) * d];
            let base = i * stride;

            self.kernel
                .eval_gek_block(x, pi, &mut block, &mut u_buf, &mut g_buf);

            // Row 0 of block is Cov(f(x), [f(x_i), grad f(x_i)]).
            for c in 0..stride {
                let val = block[c];
                k_star[base + c] = val;
                mean += val * self.alpha[base + c];
            }

            // Row (p+1) of block is d/dx_p Cov(f(x), [f(x_i), grad f(x_i)]).
            for p in 0..d {
                let mut acc = 0.0_f64;

                for c in 0..stride {
                    let dv = block[(p + 1) * stride + c];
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

        let v_norm_sq: f64 = v.iter().map(|&vi| vi * vi).sum();
        let variance = (self.kernel.variance() - v_norm_sq).max(0.0);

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

    /// Compute Dubrule leave-one-observation-out predictions for the `n` scalar
    /// value entries of the joint GEK system (holding out $y_i$ while keeping
    /// all other observations).
    #[must_use]
    pub fn leave_one_out_values(&self) -> Vec<GpPrediction> {
        let stride = self.dim + 1;
        let m = self.n_points * stride;
        let mut out = Vec::with_capacity(self.n_points);
        let mut e = vec![0.0_f64; m];
        let mut v = vec![0.0_f64; m];

        for i in 0..self.n_points {
            let row = i * stride;
            e.fill(0.0);
            e[row] = 1.0;

            solve_lower(m, &self.chol_l, &e, &mut v);

            let k_inv_ii: f64 = v.iter().map(|&x| x * x).sum();
            let y_i = self.observations[row] + self.prior_mean;
            let mean = y_i - self.alpha[row] / k_inv_ii;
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

struct GekFactorScratch<'a> {
    block: &'a mut [f64],
    g_buf: &'a mut [f64],
    gram: &'a mut [f64],
    chol_l: &'a mut [f64],
    inv_diag: &'a mut [f64],
    tmp: &'a mut [f64],
    alpha: &'a mut [f64],
}

fn factor_gek_gram_into(
    dim: usize,
    n: usize,
    kern: PrecomputedKernel<'_>,
    (value_noise, grad_noise): (f64, f64),
    points: &[f64],
    observations: &[f64],
    scratch: &mut GekFactorScratch<'_>,
) -> Result<f64, Error> {
    let stride = dim + 1;
    let m = n * stride;

    for i in 0..n {
        let pi = &points[i * dim..(i + 1) * dim];
        let row0 = i * stride;

        for j in i..n {
            let pj = &points[j * dim..(j + 1) * dim];
            let col0 = j * stride;

            GpKernel::eval_gek_block_precomputed(kern, pi, pj, scratch.block, scratch.g_buf);

            if i == j {
                for r in 0..stride {
                    for c in 0..stride {
                        let mut val = scratch.block[r * stride + c];

                        if r == c {
                            val += if r == 0 { value_noise } else { grad_noise };
                        }

                        scratch.gram[(row0 + r) * m + (col0 + c)] = val;
                    }
                }
            } else {
                for r in 0..stride {
                    for c in 0..stride {
                        let val = scratch.block[r * stride + c];
                        scratch.gram[(row0 + r) * m + (col0 + c)] = val;
                        scratch.gram[(col0 + c) * m + (row0 + r)] = val;
                    }
                }
            }
        }
    }

    cholesky_lower_into(m, scratch.gram, scratch.chol_l)?;
    fill_inv_chol_diag(m, scratch.chol_l, scratch.inv_diag);
    solve_lower_inv_diag(
        m,
        scratch.chol_l,
        scratch.inv_diag,
        observations,
        scratch.tmp,
    );
    solve_upper_transpose_inv_diag(
        m,
        scratch.chol_l,
        scratch.inv_diag,
        scratch.tmp,
        scratch.alpha,
    );

    let data_fit = dot_unrolled8(scratch.tmp, scratch.tmp);
    let mut log_det_half = 0.0_f64;

    for i in 0..m {
        log_det_half += scratch.chol_l[i * m + i].ln();
    }

    Ok(-0.5 * data_fit - log_det_half - 0.5 * (m as f64) * core::f64::consts::TAU.ln())
}

fn compute_gek_lml_gradient_into(
    (dim, n): (usize, usize),
    kern: PrecomputedKernel<'_>,
    (value_noise, grad_noise): (f64, f64),
    points: &[f64],
    w: &[f64],
    scratch: &mut GekLmlScratch,
    d_log_ls: &mut [f64],
) -> (f64, f64, f64) {
    let stride = dim + 1;
    let m = n * stride;

    let mut d_log_var = 0.0_f64;
    let mut d_log_vnoise = 0.0_f64;
    let mut d_log_gnoise = 0.0_f64;
    d_log_ls.fill(0.0);

    for i in 0..n {
        let pi = &points[i * dim..(i + 1) * dim];
        let row0 = i * stride;

        d_log_vnoise += w[row0 * m + row0] * value_noise;

        for r in 1..stride {
            let idx = row0 + r;
            d_log_gnoise += w[idx * m + idx] * grad_noise;
        }

        for j in i..n {
            let pj = &points[j * dim..(j + 1) * dim];
            let col0 = j * stride;
            let sym = if i == j { 1.0 } else { 2.0 };

            let var_dot = GpKernel::accumulate_gek_lml_block(
                kern,
                pi,
                pj,
                w,
                GekLmlBlockSpec {
                    w_stride: m,
                    row0,
                    col0,
                    has_row_grad: true,
                    has_col_grad: true,
                    scale: sym,
                },
                d_log_ls,
                scratch,
            );

            d_log_var += sym * var_dot;
        }
    }

    for g in d_log_ls.iter_mut() {
        *g *= 0.5;
    }

    (0.5 * d_log_var, 0.5 * d_log_vnoise, 0.5 * d_log_gnoise)
}

struct GekLmlWorkspace {
    dim: usize,
    n: usize,
    m: usize,
    family: KernelFamily,
    is_ard: bool,
    n_ls: usize,
    opt_noise: bool,
    initial_value_noise: f64,
    initial_grad_noise: f64,
    points: Vec<f64>,
    observations: Vec<f64>,
    gram: Vec<f64>,
    chol_l: Vec<f64>,
    inv_diag: Vec<f64>,
    tmp: Vec<f64>,
    alpha: Vec<f64>,
    w: Vec<f64>,
    block: Vec<f64>,
    inv_l: Vec<f64>,
    inv_l2: Vec<f64>,
    g_buf: Vec<f64>,
    ls_buf: Vec<f64>,
    d_log_ls: Vec<f64>,
    lml_scratch: GekLmlScratch,
    variance: f64,
    value_noise: f64,
    grad_noise: f64,
    lml: f64,
}

impl LmlObjective for GekLmlWorkspace {
    fn eval_value(&mut self, theta: &[f64]) -> Result<f64, Error> {
        self.variance = theta[0].exp();

        for (slot, &log_l) in self.ls_buf.iter_mut().zip(&theta[1..=self.n_ls]) {
            *slot = log_l.exp();
        }

        if self.opt_noise {
            self.value_noise = theta[1 + self.n_ls].exp();
            self.grad_noise = theta[2 + self.n_ls].exp();
        } else {
            self.value_noise = self.initial_value_noise;
            self.grad_noise = self.initial_grad_noise;
        }

        GpKernel::fill_inv_length_scales_from_slice(
            self.is_ard,
            &self.ls_buf,
            &mut self.inv_l,
            &mut self.inv_l2,
        );

        let kern = PrecomputedKernel {
            family: self.family,
            var: self.variance,
            is_ard: self.is_ard,
            inv_l: &self.inv_l,
            inv_l2: &self.inv_l2,
        };
        let mut scratch = GekFactorScratch {
            block: &mut self.block,
            g_buf: &mut self.g_buf,
            gram: &mut self.gram,
            chol_l: &mut self.chol_l,
            inv_diag: &mut self.inv_diag,
            tmp: &mut self.tmp,
            alpha: &mut self.alpha,
        };
        let lml = factor_gek_gram_into(
            self.dim,
            self.n,
            kern,
            (self.value_noise, self.grad_noise),
            &self.points,
            &self.observations,
            &mut scratch,
        )?;

        self.lml = lml;

        Ok(lml)
    }

    fn eval_grad(&mut self, _theta: &[f64], grad: &mut [f64]) {
        build_lml_weight_matrix_into(
            self.m,
            &self.chol_l,
            &self.alpha,
            &self.inv_diag,
            &mut self.tmp,
            &mut self.w,
        );

        let kern = PrecomputedKernel {
            family: self.family,
            var: self.variance,
            is_ard: self.is_ard,
            inv_l: &self.inv_l,
            inv_l2: &self.inv_l2,
        };
        let (d_log_var, d_log_vnoise, d_log_gnoise) = compute_gek_lml_gradient_into(
            (self.dim, self.n),
            kern,
            (self.value_noise, self.grad_noise),
            &self.points,
            &self.w,
            &mut self.lml_scratch,
            &mut self.d_log_ls,
        );

        grad[0] = d_log_var;
        grad[1..=self.n_ls].copy_from_slice(&self.d_log_ls);

        if self.opt_noise {
            grad[1 + self.n_ls] = d_log_vnoise;
            grad[2 + self.n_ls] = d_log_gnoise;
        }
    }
}

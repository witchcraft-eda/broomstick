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
use super::kernel::{KernelFamily, PrecomputedKernel};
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
    /// Uncentered training targets `y_i` for drift-free incremental mean updates.
    #[cfg_attr(feature = "serde", serde(skip))]
    raw_y: Vec<f64>,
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
        let raw_y: Vec<f64> = raw.centered_y.iter().map(|&y| y + raw.prior_mean).collect();

        Ok(Self {
            dim: raw.dim,
            n_points: raw.n_points,
            kernel: raw.kernel,
            noise_variance: raw.noise_variance,
            prior_mean: raw.prior_mean,
            points: raw.points,
            centered_y: raw.centered_y,
            raw_y,
            chol_l: raw.chol_l,
            alpha: raw.alpha,
            log_marginal_likelihood: raw.log_marginal_likelihood,
            inv_length_scales,
            inv_chol_diag,
        })
    }
}

struct ValidatedGpInputs {
    dim: usize,
    n: usize,
    points: Vec<f64>,
    prior_mean: f64,
    raw_y: Vec<f64>,
    centered_y: Vec<f64>,
}

impl GaussianProcess {
    fn validate_fit_inputs(
        points: &[&[f64]],
        values: &[f64],
        kernel: &GpKernel,
        noise_variance: f64,
    ) -> Result<ValidatedGpInputs, Error> {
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
        let raw_y = values.to_vec();
        let centered_y: Vec<f64> = values.iter().map(|&y| y - prior_mean).collect();

        Ok(ValidatedGpInputs {
            dim,
            n,
            points: flat,
            prior_mean,
            raw_y,
            centered_y,
        })
    }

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
        let inp = Self::validate_fit_inputs(points, values, &kernel, noise_variance)?;

        Self::from_validated(
            inp.dim,
            inp.n,
            inp.points,
            inp.prior_mean,
            inp.raw_y,
            inp.centered_y,
            kernel,
            noise_variance,
        )
    }

    /// Construct a [`GaussianProcess`] directly from a pre-factored lower Cholesky
    /// factor `chol_l` ($n \times n$, row-major) and dual weight vector `alpha`
    /// (length $n$), avoiding an $O(n^3)$ covariance refactorization.
    ///
    /// `points` is the flattened `n * dim` training matrix (row-major) and
    /// `centered_y` holds `y_i - prior_mean` (length `n`). The log marginal
    /// likelihood is computed directly in $O(n)$ from `(centered_y, chol_l, alpha)`.
    ///
    /// # Errors
    ///
    /// Rejects zero `dim` or empty sample set, mismatched buffer lengths or
    /// arithmetic overflow, invalid `kernel`, negative `noise_variance`, any
    /// non-finite scalar or buffer entry, or a non-positive Cholesky diagonal entry.
    #[allow(clippy::too_many_arguments)]
    pub fn from_fitted_parts(
        dim: usize,
        points: Vec<f64>,
        centered_y: Vec<f64>,
        prior_mean: f64,
        kernel: GpKernel,
        noise_variance: f64,
        chol_l: Vec<f64>,
        alpha: Vec<f64>,
    ) -> Result<Self, Error> {
        if dim == 0 || centered_y.is_empty() {
            return Err(Error::Shape);
        }

        if !prior_mean.is_finite() || !noise_variance.is_finite() || noise_variance < 0.0 {
            return Err(Error::NonFinite);
        }

        kernel.validate(dim)?;

        let n = centered_y.len();
        let expected_pts = n.checked_mul(dim).ok_or(Error::Shape)?;
        let expected_mat = n.checked_mul(n).ok_or(Error::Shape)?;

        if points.len() != expected_pts || chol_l.len() != expected_mat || alpha.len() != n {
            return Err(Error::Shape);
        }

        if !points.iter().all(|v| v.is_finite())
            || !centered_y.iter().all(|v| v.is_finite())
            || !chol_l.iter().all(|v| v.is_finite())
            || !alpha.iter().all(|v| v.is_finite())
        {
            return Err(Error::NonFinite);
        }

        let mut log_det_half = 0.0_f64;

        for i in 0..n {
            let diag = chol_l[i * n + i];

            if diag <= 0.0 {
                return Err(Error::Shape);
            }

            log_det_half += diag.ln();
        }

        let (inv_length_scales, _) = kernel.inv_length_scales(dim);
        let inv_chol_diag = inv_chol_diag(n, &chol_l);
        let mut tmp = vec![0.0_f64; n];

        solve_lower_inv_diag(n, &chol_l, &inv_chol_diag, &centered_y, &mut tmp);

        let data_fit = dot_unrolled8(&tmp, &tmp);
        let log_marginal_likelihood =
            -0.5 * data_fit - log_det_half - 0.5 * (n as f64) * core::f64::consts::TAU.ln();

        if !log_marginal_likelihood.is_finite() {
            return Err(Error::NonFinite);
        }

        let raw_y: Vec<f64> = centered_y.iter().map(|&y| y + prior_mean).collect();

        Ok(Self {
            dim,
            n_points: n,
            kernel,
            noise_variance,
            prior_mean,
            points,
            centered_y,
            raw_y,
            chol_l,
            alpha,
            log_marginal_likelihood,
            inv_length_scales,
            inv_chol_diag,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn from_validated(
        dim: usize,
        n: usize,
        points: Vec<f64>,
        prior_mean: f64,
        raw_y: Vec<f64>,
        centered_y: Vec<f64>,
        kernel: GpKernel,
        noise_variance: f64,
    ) -> Result<Self, Error> {
        let nn = n.checked_mul(n).ok_or(Error::Shape)?;
        let (inv_length_scales, _) = kernel.inv_length_scales(dim);
        let mut gram = vec![0.0_f64; nn];
        let mut chol_l = vec![0.0_f64; nn];
        let mut inv_chol_diag = vec![0.0_f64; n];
        let mut tmp = vec![0.0_f64; n];
        let mut alpha = vec![0.0_f64; n];

        let kern = PrecomputedKernel {
            family: kernel.family(),
            var: kernel.variance(),
            is_ard: kernel.is_ard(),
            inv_l: &inv_length_scales,
            inv_l2: &[],
        };
        let mut scratch = GpFactorScratch {
            gram: &mut gram,
            chol_l: &mut chol_l,
            inv_diag: &mut inv_chol_diag,
            tmp: &mut tmp,
            alpha: &mut alpha,
        };
        let log_marginal_likelihood = factor_gp_gram_into(
            dim,
            n,
            kern,
            noise_variance,
            &points,
            &centered_y,
            &mut scratch,
        )?;

        Ok(Self {
            dim,
            n_points: n,
            kernel,
            noise_variance,
            prior_mean,
            points,
            centered_y,
            raw_y,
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

        let inp = Self::validate_fit_inputs(points, values, &initial_kernel, initial_noise)?;
        let dim = inp.dim;
        let n = inp.n;
        let flat = inp.points;
        let prior_mean = inp.prior_mean;
        let raw_y = inp.raw_y;
        let centered_y = inp.centered_y;
        let nn = n.checked_mul(n).ok_or(Error::Shape)?;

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

        let mut ws = GpLmlWorkspace {
            dim,
            n,
            family: initial_kernel.family(),
            is_ard: initial_kernel.is_ard(),
            n_ls,
            opt_noise,
            initial_noise,
            points: flat,
            centered_y,
            gram: vec![0.0_f64; nn],
            chol_l: vec![0.0_f64; nn],
            inv_diag: vec![0.0_f64; n],
            tmp: vec![0.0_f64; n],
            alpha: vec![0.0_f64; n],
            w: vec![0.0_f64; nn],
            inv_l: vec![0.0_f64; dim],
            inv_l2: vec![0.0_f64; dim],
            ls_buf: vec![0.0_f64; n_ls],
            pair_d_ls: vec![0.0_f64; dim],
            d_log_ls: vec![0.0_f64; n_ls],
            variance: initial_kernel.variance(),
            noise_variance: initial_noise,
            lml: 0.0,
        };

        let _ = maximize_lml_lbfgs(theta, &lo, &hi, &options, &mut ws)?;
        let kernel = initial_kernel.with_params(ws.variance, &ws.ls_buf);

        Ok(Self {
            dim,
            n_points: n,
            kernel,
            noise_variance: ws.noise_variance,
            prior_mean,
            points: ws.points,
            centered_y: ws.centered_y,
            raw_y,
            chol_l: ws.chol_l,
            alpha: ws.alpha,
            log_marginal_likelihood: ws.lml,
            inv_length_scales: ws.inv_l,
            inv_chol_diag: ws.inv_diag,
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

    /// Flattened row-major `len() * dim()` training sites.
    #[inline]
    #[must_use]
    pub fn points(&self) -> &[f64] {
        &self.points
    }

    /// Centered training targets `y_i - prior_mean` (length `len()`).
    #[inline]
    #[must_use]
    pub fn centered_y(&self) -> &[f64] {
        &self.centered_y
    }

    /// Row-major `len() × len()` lower Cholesky factor $L$ of $K + \sigma_n^2 I$.
    #[inline]
    #[must_use]
    pub fn cholesky_factor(&self) -> &[f64] {
        &self.chol_l
    }

    /// Dual weight vector $\boldsymbol{\alpha} = (K + \sigma_n^2 I)^{-1} (\mathbf{y} - \mu)$
    /// (length `len()`).
    #[inline]
    #[must_use]
    pub fn alpha(&self) -> &[f64] {
        &self.alpha
    }

    /// Log marginal likelihood $\log p(y \mid X)$ for hyperparameter selection.
    #[inline]
    #[must_use]
    pub const fn log_marginal_likelihood(&self) -> f64 {
        self.log_marginal_likelihood
    }

    /// Incrementally append a single training observation `(point, value)` in
    /// $O(n^2)$ time via rank-1 Cholesky extension without $O(n^3)$
    /// refactorization.
    ///
    /// Updates the empirical prior mean, lower Cholesky factor $L$, dual
    /// weights $\boldsymbol{\alpha}$, and exact log marginal likelihood to
    /// match a full [`Self::fit`] within floating-point round-off
    /// ($\le 10^{-12}$). Leaves `self` unchanged if an error is returned.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Shape`] if `point.len() != self.dim()` or the extended
    /// covariance matrix is not strictly positive definite, or
    /// [`Error::NonFinite`] if `point` or `value` is non-finite.
    pub fn append_observation(&mut self, point: &[f64], value: f64) -> Result<(), Error> {
        let pts = [point];
        let vals = [value];

        self.append_observations(&pts, &vals)
    }

    /// Incrementally append a batch of $k$ training observations
    /// `(new_points, new_values)` in $O(k n^2 + k^2 n + k^3)$ time via block
    /// Cholesky extension without $O((n + k)^3)$ full refactorization.
    ///
    /// Shifts the existing Cholesky factor storage only once and leaves `self`
    /// completely unchanged if any validation or positive-definiteness check
    /// fails.
    ///
    /// # Errors
    ///
    /// Returns [`Error::SampleCount`] if `new_points.len() != new_values.len()`,
    /// [`Error::Shape`] on mismatched point dimensions, size overflow, or a
    /// non-positive-definite covariance extension, or
    /// [`Error::NonFiniteSample`] if any new coordinate or value is non-finite.
    pub fn append_observations(
        &mut self,
        new_points: &[&[f64]],
        new_values: &[f64],
    ) -> Result<(), Error> {
        let k = new_points.len();

        if new_values.len() != k {
            return Err(Error::SampleCount {
                expected: k,
                actual: new_values.len(),
            });
        }

        if k == 0 {
            return Ok(());
        }

        let d = self.dim;
        let old_n = self.n_points;
        let new_n = old_n.checked_add(k).ok_or(Error::Shape)?;
        let new_nn = new_n.checked_mul(new_n).ok_or(Error::Shape)?;
        let _ = new_n.checked_mul(d).ok_or(Error::Shape)?;

        for (idx, (pt, &val)) in new_points.iter().zip(new_values).enumerate() {
            if pt.len() != d {
                return Err(Error::Shape);
            }

            if !val.is_finite() || !pt.iter().all(|c| c.is_finite()) {
                return Err(Error::NonFiniteSample { index: idx });
            }
        }

        let family = self.kernel.family();
        let var = self.kernel.variance();
        let inv_l = &self.inv_length_scales;
        let diag_self = var + self.noise_variance;

        // Precompute all `k` new lower-triangular rows of length `new_n` before mutating `self`.
        let mut new_rows = vec![0.0_f64; k * new_n];
        let mut new_inv_diag = vec![0.0_f64; k];
        let mut k_old = vec![0.0_f64; old_n];

        for b in 0..k {
            let pb = new_points[b];
            let row_off = b * new_n;

            for (i, slot) in k_old.iter_mut().enumerate() {
                let pi = &self.points[i * d..(i + 1) * d];
                *slot = GpKernel::eval_precomputed(family, var, inv_l, pi, pb);
            }

            // Solve L_old * r = k_old into the first `old_n` entries of new_rows[b]
            // using direct division matching `cholesky_lower_into` for minimal round-off.
            solve_lower(
                old_n,
                &self.chol_l,
                &k_old,
                &mut new_rows[row_off..row_off + old_n],
            );

            // Fill intra-batch columns `old_n .. old_n + b`.
            for (c, &pc) in new_points.iter().enumerate().take(b) {
                let k_cb = GpKernel::eval_precomputed(family, var, inv_l, pc, pb);
                let col_c = old_n + c;
                let prev_off = c * new_n;
                let dot = dot_unrolled8(
                    &new_rows[row_off..row_off + col_c],
                    &new_rows[prev_off..prev_off + col_c],
                );
                new_rows[row_off + col_c] = (k_cb - dot) / new_rows[prev_off + col_c];
            }

            let diag_col = old_n + b;
            let norm_sq = dot_unrolled8(
                &new_rows[row_off..row_off + diag_col],
                &new_rows[row_off..row_off + diag_col],
            );
            let schur = diag_self - norm_sq;

            if !schur.is_finite() || schur <= 0.0 {
                return Err(Error::Shape);
            }

            let l_diag = schur.sqrt();
            new_rows[row_off + diag_col] = l_diag;
            new_inv_diag[b] = 1.0 / l_diag;
        }

        // Shift existing lower-triangular rows of `chol_l` in reverse order to stride `new_n`.
        self.chol_l.resize(new_nn, 0.0);

        for i in (1..old_n).rev() {
            let src = i * old_n;
            let dst = i * new_n;
            self.chol_l.copy_within(src..src + i + 1, dst);
            self.chol_l[dst + i + 1..(i + 1) * new_n].fill(0.0);
        }

        self.chol_l[1..new_n].fill(0.0);
        self.chol_l[old_n * new_n..new_nn].copy_from_slice(&new_rows);
        self.inv_chol_diag.extend_from_slice(&new_inv_diag);

        for pt in new_points {
            self.points.extend_from_slice(pt);
        }

        // Update exact drift-free empirical prior mean and centered targets.
        self.raw_y.extend_from_slice(new_values);
        let mean_sum: f64 = self.raw_y.iter().sum();
        let new_mean = mean_sum / (new_n as f64);

        self.centered_y.resize(new_n, 0.0);

        for (cy, &ry) in self.centered_y.iter_mut().zip(&self.raw_y) {
            *cy = ry - new_mean;
        }

        self.prior_mean = new_mean;
        self.n_points = new_n;

        // Recompute dual weights alpha = L^{-T} L^{-1} centered_y in O(new_n^2).
        self.alpha.resize(new_n, 0.0);
        let mut tmp = vec![0.0_f64; new_n];

        solve_lower_inv_diag(
            new_n,
            &self.chol_l,
            &self.inv_chol_diag,
            &self.centered_y,
            &mut tmp,
        );
        solve_upper_transpose_inv_diag(
            new_n,
            &self.chol_l,
            &self.inv_chol_diag,
            &tmp,
            &mut self.alpha,
        );

        let data_fit = dot_unrolled8(&tmp, &tmp);
        let mut log_det_half = 0.0_f64;

        for i in 0..new_n {
            log_det_half += self.chol_l[i * new_n + i].ln();
        }

        let lml =
            -0.5 * data_fit - log_det_half - 0.5 * (new_n as f64) * core::f64::consts::TAU.ln();

        if !lml.is_finite() {
            return Err(Error::NonFinite);
        }

        self.log_marginal_likelihood = lml;

        Ok(())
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
        let mut w = vec![0.0_f64; n * n];
        let mut buf = vec![0.0_f64; n];

        build_lml_weight_matrix_into(
            n,
            &self.chol_l,
            &self.alpha,
            &self.inv_chol_diag,
            &mut buf,
            &mut w,
        );

        let mut d_log_ls = vec![0.0_f64; self.kernel.length_scale_count()];
        let mut pair_d_ls = vec![0.0_f64; dim];
        let kern = PrecomputedKernel {
            family: self.kernel.family(),
            var: self.kernel.variance(),
            is_ard: self.kernel.is_ard(),
            inv_l: &self.inv_length_scales,
            inv_l2: &[],
        };
        let (d_log_variance, d_log_noise_variance) = compute_gp_lml_gradient_into(
            (dim, n),
            kern,
            self.noise_variance,
            &self.points,
            &w,
            &mut pair_d_ls,
            &mut d_log_ls,
        );

        GpLmlGradient {
            d_log_variance,
            d_log_length_scales: d_log_ls,
            d_log_noise_variance,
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

struct GpFactorScratch<'a> {
    gram: &'a mut [f64],
    chol_l: &'a mut [f64],
    inv_diag: &'a mut [f64],
    tmp: &'a mut [f64],
    alpha: &'a mut [f64],
}

fn factor_gp_gram_into(
    dim: usize,
    n: usize,
    kern: PrecomputedKernel<'_>,
    noise_variance: f64,
    points: &[f64],
    centered_y: &[f64],
    scratch: &mut GpFactorScratch<'_>,
) -> Result<f64, Error> {
    for i in 0..n {
        let pi = &points[i * dim..(i + 1) * dim];
        scratch.gram[i * n + i] = kern.var + noise_variance;

        for j in (i + 1)..n {
            let pj = &points[j * dim..(j + 1) * dim];
            let kij = GpKernel::eval_precomputed(kern.family, kern.var, kern.inv_l, pi, pj);
            scratch.gram[i * n + j] = kij;
            scratch.gram[j * n + i] = kij;
        }
    }

    cholesky_lower_into(n, scratch.gram, scratch.chol_l)?;
    fill_inv_chol_diag(n, scratch.chol_l, scratch.inv_diag);
    solve_lower_inv_diag(n, scratch.chol_l, scratch.inv_diag, centered_y, scratch.tmp);
    solve_upper_transpose_inv_diag(
        n,
        scratch.chol_l,
        scratch.inv_diag,
        scratch.tmp,
        scratch.alpha,
    );

    let data_fit = dot_unrolled8(scratch.tmp, scratch.tmp);
    let mut log_det_half = 0.0_f64;

    for i in 0..n {
        log_det_half += scratch.chol_l[i * n + i].ln();
    }

    Ok(-0.5 * data_fit - log_det_half - 0.5 * (n as f64) * core::f64::consts::TAU.ln())
}

fn compute_gp_lml_gradient_into(
    (dim, n): (usize, usize),
    kern: PrecomputedKernel<'_>,
    noise_variance: f64,
    points: &[f64],
    w: &[f64],
    pair_d_ls: &mut [f64],
    d_log_ls: &mut [f64],
) -> (f64, f64) {
    let mut d_log_var = 0.0_f64;
    let mut d_log_noise = 0.0_f64;
    d_log_ls.fill(0.0);

    for i in 0..n {
        let pi = &points[i * dim..(i + 1) * dim];
        let w_ii = w[i * n + i];

        d_log_var += w_ii * kern.var;
        d_log_noise += w_ii * noise_variance;

        for j in (i + 1)..n {
            let pj = &points[j * dim..(j + 1) * dim];
            let w_ij = w[i * n + j];
            let k_ij = GpKernel::eval_val_and_d_log_length_scales_precomputed(
                kern.family,
                kern.var,
                kern.inv_l,
                pi,
                pj,
                pair_d_ls,
            );

            d_log_var += 2.0 * w_ij * k_ij;

            if kern.is_ard {
                for m in 0..dim {
                    d_log_ls[m] += 2.0 * w_ij * pair_d_ls[m];
                }
            } else {
                let sum: f64 = pair_d_ls.iter().sum();
                d_log_ls[0] += 2.0 * w_ij * sum;
            }
        }
    }

    for g in d_log_ls.iter_mut() {
        *g *= 0.5;
    }

    (0.5 * d_log_var, 0.5 * d_log_noise)
}

struct GpLmlWorkspace {
    dim: usize,
    n: usize,
    family: KernelFamily,
    is_ard: bool,
    n_ls: usize,
    opt_noise: bool,
    initial_noise: f64,
    points: Vec<f64>,
    centered_y: Vec<f64>,
    gram: Vec<f64>,
    chol_l: Vec<f64>,
    inv_diag: Vec<f64>,
    tmp: Vec<f64>,
    alpha: Vec<f64>,
    w: Vec<f64>,
    inv_l: Vec<f64>,
    inv_l2: Vec<f64>,
    ls_buf: Vec<f64>,
    pair_d_ls: Vec<f64>,
    d_log_ls: Vec<f64>,
    variance: f64,
    noise_variance: f64,
    lml: f64,
}

impl LmlObjective for GpLmlWorkspace {
    fn eval_value(&mut self, theta: &[f64]) -> Result<f64, Error> {
        self.variance = theta[0].exp();

        for (slot, &log_l) in self.ls_buf.iter_mut().zip(&theta[1..=self.n_ls]) {
            *slot = log_l.exp();
        }

        self.noise_variance = if self.opt_noise {
            theta[1 + self.n_ls].exp()
        } else {
            self.initial_noise
        };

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
        let mut scratch = GpFactorScratch {
            gram: &mut self.gram,
            chol_l: &mut self.chol_l,
            inv_diag: &mut self.inv_diag,
            tmp: &mut self.tmp,
            alpha: &mut self.alpha,
        };
        let lml = factor_gp_gram_into(
            self.dim,
            self.n,
            kern,
            self.noise_variance,
            &self.points,
            &self.centered_y,
            &mut scratch,
        )?;

        self.lml = lml;

        Ok(lml)
    }

    fn eval_grad(&mut self, _theta: &[f64], grad: &mut [f64]) {
        build_lml_weight_matrix_into(
            self.n,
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
        let (d_log_var, d_log_noise) = compute_gp_lml_gradient_into(
            (self.dim, self.n),
            kern,
            self.noise_variance,
            &self.points,
            &self.w,
            &mut self.pair_d_ls,
            &mut self.d_log_ls,
        );

        grad[0] = d_log_var;
        grad[1..=self.n_ls].copy_from_slice(&self.d_log_ls);

        if self.opt_noise {
            grad[1 + self.n_ls] = d_log_noise;
        }
    }
}

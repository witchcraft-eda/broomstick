//! Inducing-point Sparse Gaussian Process surrogates (`SparseGp`) supporting
//! both **FITC** (Fully Independent Training Conditional) and **Nyström / SoR**
//! (Subset of Regressors) approximations.
//!
//! Streams training data in $O(n m^2)$ time and $O(m^2)$ memory (no $n \times n$
//! or $n \times m$ matrix allocation), enabling scaling to $n = 10{,}000+$
//! observations with $O(m^2)$ zero-warm-allocation posterior mean and variance
//! predictions.

use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Arithmetic as _, Elementary as _, Float as _};

use crate::Error;

use super::fit::{
    cholesky_lower_into, dot_unrolled8, inv_chol_diag, solve_lower_inv_diag,
    solve_upper_transpose_inv_diag,
};
use super::{GpKernel, GpPrediction};

/// Inducing-point sparse Gaussian Process approximation family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SparseGpMethod {
    /// Fully Independent Training Conditional (Snelson & Ghahramani 2006):
    /// retains exact diagonal prior covariance via
    /// $\Lambda_{ii} = \max(k(x_i, x_i) - q_{ii}, 0) + \sigma_n^2$, preventing
    /// variance underestimation away from inducing points.
    Fitc,
    /// Nyström / Subset of Regressors (SoR): uses $\Lambda = \sigma_n^2 I$ and
    /// low-rank Nyström posterior covariance.
    Nystrom,
}

/// Reusable scratch buffers for zero-allocation [`SparseGp::predict_with_workspace`] calls.
#[derive(Clone, Debug, Default)]
pub struct SparseGpWorkspace {
    k_star: Vec<f64>,
    v: Vec<f64>,
    w: Vec<f64>,
}

impl SparseGpWorkspace {
    /// Create a prediction workspace pre-sized for `num_inducing` inducing points.
    #[must_use]
    pub fn with_capacity(num_inducing: usize) -> Self {
        Self {
            k_star: vec![0.0_f64; num_inducing],
            v: vec![0.0_f64; num_inducing],
            w: vec![0.0_f64; num_inducing],
        }
    }

    #[inline]
    fn ensure_len(&mut self, m: usize) {
        if self.k_star.len() < m {
            self.k_star.resize(m, 0.0);
        }

        if self.v.len() < m {
            self.v.resize(m, 0.0);
        }

        if self.w.len() < m {
            self.w.resize(m, 0.0);
        }
    }
}

/// Inducing-point Sparse Gaussian Process surrogate ($O(n m^2)$ streaming fit,
/// $O(m^2)$ predictive mean and variance).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SparseGp {
    dim: usize,
    n_observations: usize,
    m_inducing: usize,
    method: SparseGpMethod,
    kernel: GpKernel,
    noise_variance: f64,
    prior_mean: f64,
    /// Flattened `m * dim` inducing points $Z$.
    inducing: Vec<f64>,
    /// Row-major `m × m` lower Cholesky factor $L_m$ of $K_{mm} + \epsilon I$.
    chol_m: Vec<f64>,
    /// Precomputed `1 / chol_m[j, j]`.
    inv_diag_m: Vec<f64>,
    /// Row-major `m × m` lower Cholesky factor $L_B$ of $B = I_m + V \Lambda^{-1} V^\top$.
    chol_b: Vec<f64>,
    /// Precomputed `1 / chol_b[j, j]`.
    inv_diag_b: Vec<f64>,
    /// Whitened inducing weights $\boldsymbol{\beta} = B^{-1} V \Lambda^{-1} (\mathbf{y} - \mu)$.
    beta: Vec<f64>,
    /// Direct inducing weights $\boldsymbol{\alpha}_u = L_m^{-\top} \boldsymbol{\beta}$
    /// for $O(m d)$ mean-only predictions.
    alpha_u: Vec<f64>,
    /// Precomputed per-axis `1 / length_scale`.
    inv_length_scales: Vec<f64>,
    /// Approximate log marginal likelihood $\log p_{\text{sparse}}(\mathbf{y} \mid X, Z)$.
    log_marginal_likelihood: f64,
}

/// Select `num_inducing` well-spread inducing points from `points` using
/// deterministic farthest-point (greedy minimax) subsampling starting from the
/// point nearest the sample centroid.
///
/// # Errors
///
/// Returns [`Error::Shape`] if `points` is empty, `num_inducing == 0`,
/// `num_inducing > points.len()`, or point dimensions are inconsistent; returns
/// [`Error::NonFiniteSample`] if any coordinate is non-finite.
pub fn select_inducing_farthest(
    points: &[&[f64]],
    num_inducing: usize,
) -> Result<Vec<Vec<f64>>, Error> {
    let n = points.len();

    if n == 0 || num_inducing == 0 || num_inducing > n {
        return Err(Error::Shape);
    }

    let d = points[0].len();

    if d == 0 {
        return Err(Error::Shape);
    }

    let mut centroid = vec![0.0_f64; d];

    for (i, pt) in points.iter().enumerate() {
        if pt.len() != d {
            return Err(Error::Shape);
        }

        for (axis, &c) in pt.iter().enumerate() {
            if !c.is_finite() {
                return Err(Error::NonFiniteSample { index: i });
            }

            centroid[axis] += c;
        }
    }

    let inv_n = 1.0 / (n as f64);

    for c in &mut centroid {
        *c *= inv_n;
    }

    // Start from the point closest to the centroid.
    let mut first_idx = 0_usize;
    let mut best_dist = f64::INFINITY;

    for (i, pt) in points.iter().enumerate() {
        let d2: f64 = pt
            .iter()
            .zip(&centroid)
            .map(|(&a, &b)| {
                let diff = a - b;
                diff * diff
            })
            .sum();

        if d2 < best_dist {
            best_dist = d2;
            first_idx = i;
        }
    }

    let mut chosen = Vec::with_capacity(num_inducing);
    chosen.push(points[first_idx].to_vec());

    let mut min_dist_sq = vec![f64::INFINITY; n];
    let mut last_pt = points[first_idx];

    for _ in 1..num_inducing {
        let mut farthest_idx = 0_usize;
        let mut farthest_dist = -1.0_f64;

        for (i, pt) in points.iter().enumerate() {
            let d2: f64 = pt
                .iter()
                .zip(last_pt)
                .map(|(&a, &b)| {
                    let diff = a - b;
                    diff * diff
                })
                .sum();

            if d2 < min_dist_sq[i] {
                min_dist_sq[i] = d2;
            }

            if min_dist_sq[i] > farthest_dist {
                farthest_dist = min_dist_sq[i];
                farthest_idx = i;
            }
        }

        last_pt = points[farthest_idx];
        chosen.push(last_pt.to_vec());
    }

    Ok(chosen)
}

impl SparseGp {
    /// Fit an inducing-point sparse Gaussian Process (`FITC` or `Nystrom` / SoR)
    /// to training observations `(points, values)` using inducing locations
    /// `inducing_points`, covariance `kernel`, and positive observation noise
    /// variance `noise_variance > 0.0`.
    ///
    /// Streams all `n` observations in $O(n m^2)$ time and $O(m^2)$ working
    /// memory without ever allocating an $n \times n$ or $n \times m$ matrix.
    ///
    /// # Errors
    ///
    /// Rejects empty inputs, mismatched shapes or dimensions, non-finite inputs,
    /// non-positive `noise_variance`, invalid `kernel`, or a non-positive-definite
    /// inducing covariance matrix $K_{mm}$.
    pub fn fit(
        points: &[&[f64]],
        values: &[f64],
        inducing_points: &[&[f64]],
        kernel: GpKernel,
        noise_variance: f64,
        method: SparseGpMethod,
    ) -> Result<Self, Error> {
        let n = points.len();
        let m = inducing_points.len();

        if n == 0 || m == 0 {
            return Err(Error::Shape);
        }

        if values.len() != n {
            return Err(Error::SampleCount {
                expected: n,
                actual: values.len(),
            });
        }

        if !noise_variance.is_finite() || noise_variance <= 0.0 {
            return Err(Error::NonFinite);
        }

        let d = points[0].len();

        if d == 0 {
            return Err(Error::Shape);
        }

        kernel.validate(d)?;

        let mm = m.checked_mul(m).ok_or(Error::Shape)?;
        let mut flat_z = Vec::with_capacity(m.checked_mul(d).ok_or(Error::Shape)?);

        for (j, pt) in inducing_points.iter().enumerate() {
            if pt.len() != d {
                return Err(Error::Shape);
            }

            for &c in *pt {
                if !c.is_finite() {
                    return Err(Error::NonFiniteSample { index: j });
                }

                flat_z.push(c);
            }
        }

        let mut mean_sum = 0.0_f64;

        for (i, (pt, &val)) in points.iter().zip(values).enumerate() {
            if pt.len() != d {
                return Err(Error::Shape);
            }

            if !val.is_finite() || !pt.iter().all(|c| c.is_finite()) {
                return Err(Error::NonFiniteSample { index: i });
            }

            mean_sum += val;
        }

        let prior_mean = mean_sum / (n as f64);
        let (inv_length_scales, _) = kernel.inv_length_scales(d);
        let family = kernel.family();
        let var = kernel.variance();

        // 1. Assemble and Cholesky-factor K_mm + jitter * I = L_m L_m^T in O(m^3).
        let jitter = (1e-10 * var).max(1e-12);
        let mut k_mm = vec![0.0_f64; mm];

        for a in 0..m {
            let za = &flat_z[a * d..(a + 1) * d];
            k_mm[a * m + a] = var + jitter;

            for b in (a + 1)..m {
                let zb = &flat_z[b * d..(b + 1) * d];
                let kab = GpKernel::eval_precomputed(family, var, &inv_length_scales, za, zb);
                k_mm[a * m + b] = kab;
                k_mm[b * m + a] = kab;
            }
        }

        let mut chol_m = vec![0.0_f64; mm];
        cholesky_lower_into(m, &k_mm, &mut chol_m)?;
        let inv_diag_m = inv_chol_diag(m, &chol_m);

        // 2. Stream observations i = 0..n accumulating:
        //    B = I_m + sum_i (1 / lambda_i) v_i v_i^T,
        //    c = sum_i (y_tilde_i / lambda_i) v_i,
        //    where L_m v_i = k_m(x_i).
        let mut b_mat = vec![0.0_f64; mm];

        for a in 0..m {
            b_mat[a * m + a] = 1.0;
        }

        let mut c_vec = vec![0.0_f64; m];
        let mut k_xi = vec![0.0_f64; m];
        let mut v_i = vec![0.0_f64; m];
        let mut y_inv_lam_y = 0.0_f64;
        let mut log_det_lam = 0.0_f64;

        for (pt, &y_val) in points.iter().zip(values) {
            for a in 0..m {
                let za = &flat_z[a * d..(a + 1) * d];
                k_xi[a] = GpKernel::eval_precomputed(family, var, &inv_length_scales, za, pt);
            }

            solve_lower_inv_diag(m, &chol_m, &inv_diag_m, &k_xi, &mut v_i);

            let lambda_i = match method {
                SparseGpMethod::Fitc => {
                    let q_ii = dot_unrolled8(&v_i, &v_i);
                    (var - q_ii).max(0.0) + noise_variance
                }
                SparseGpMethod::Nystrom => noise_variance,
            };

            let inv_lam = 1.0 / lambda_i;
            let y_centered = y_val - prior_mean;

            y_inv_lam_y += y_centered * y_centered * inv_lam;
            log_det_lam += lambda_i.ln();

            let y_scaled = y_centered * inv_lam;

            for a in 0..m {
                let va = v_i[a];
                c_vec[a] += va * y_scaled;

                let va_w = va * inv_lam;
                let row_a = &mut b_mat[a * m..a * m + a + 1];

                for (slot, &vb) in row_a.iter_mut().zip(&v_i[..=a]) {
                    *slot += va_w * vb;
                }
            }
        }

        // Mirror lower triangle of symmetric B into upper triangle for Cholesky.
        for a in 0..m {
            for b in (a + 1)..m {
                b_mat[a * m + b] = b_mat[b * m + a];
            }
        }

        // 3. Cholesky-factor B = L_B L_B^T in O(m^3) and solve beta = B^{-1} c.
        let mut chol_b = vec![0.0_f64; mm];
        cholesky_lower_into(m, &b_mat, &mut chol_b)?;
        let inv_diag_b = inv_chol_diag(m, &chol_b);

        let mut tmp_b = vec![0.0_f64; m];
        let mut beta = vec![0.0_f64; m];
        let mut alpha_u = vec![0.0_f64; m];

        solve_lower_inv_diag(m, &chol_b, &inv_diag_b, &c_vec, &mut tmp_b);
        solve_upper_transpose_inv_diag(m, &chol_b, &inv_diag_b, &tmp_b, &mut beta);
        solve_upper_transpose_inv_diag(m, &chol_m, &inv_diag_m, &beta, &mut alpha_u);

        let quad_form = (y_inv_lam_y - dot_unrolled8(&tmp_b, &tmp_b)).max(0.0);
        let mut log_det_b_half = 0.0_f64;

        for a in 0..m {
            log_det_b_half += chol_b[a * m + a].ln();
        }

        let log_marginal_likelihood = -0.5 * quad_form
            - 0.5 * log_det_lam
            - log_det_b_half
            - 0.5 * (n as f64) * core::f64::consts::TAU.ln();

        if !log_marginal_likelihood.is_finite() {
            return Err(Error::NonFinite);
        }

        Ok(Self {
            dim: d,
            n_observations: n,
            m_inducing: m,
            method,
            kernel,
            noise_variance,
            prior_mean,
            inducing: flat_z,
            chol_m,
            inv_diag_m,
            chol_b,
            inv_diag_b,
            beta,
            alpha_u,
            inv_length_scales,
            log_marginal_likelihood,
        })
    }

    /// Fit a [`SparseGp`] by automatically selecting `num_inducing` inducing
    /// points from `points` via deterministic farthest-point subsampling
    /// ([`select_inducing_farthest`]).
    ///
    /// # Errors
    ///
    /// Propagates selection and fitting errors.
    pub fn fit_auto_inducing(
        points: &[&[f64]],
        values: &[f64],
        num_inducing: usize,
        kernel: GpKernel,
        noise_variance: f64,
        method: SparseGpMethod,
    ) -> Result<Self, Error> {
        let selected = select_inducing_farthest(points, num_inducing)?;
        let refs: Vec<&[f64]> = selected.iter().map(Vec::as_slice).collect();

        Self::fit(points, values, &refs, kernel, noise_variance, method)
    }

    /// Input space dimension $d$.
    #[inline]
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Number of training observations $n$ incorporated into the surrogate.
    #[inline]
    #[must_use]
    pub const fn n_observations(&self) -> usize {
        self.n_observations
    }

    /// Number of inducing points $m$.
    #[inline]
    #[must_use]
    pub const fn num_inducing(&self) -> usize {
        self.m_inducing
    }

    /// Sparse approximation method ([`SparseGpMethod::Fitc`] or [`SparseGpMethod::Nystrom`]).
    #[inline]
    #[must_use]
    pub const fn method(&self) -> SparseGpMethod {
        self.method
    }

    /// Borrow the covariance kernel.
    #[inline]
    #[must_use]
    pub const fn kernel(&self) -> &GpKernel {
        &self.kernel
    }

    /// Observation noise variance $\sigma_n^2$.
    #[inline]
    #[must_use]
    pub const fn noise_variance(&self) -> f64 {
        self.noise_variance
    }

    /// Empirical prior mean $\mu$.
    #[inline]
    #[must_use]
    pub const fn prior_mean(&self) -> f64 {
        self.prior_mean
    }

    /// Sparse log marginal likelihood $\log p_{\text{sparse}}(\mathbf{y} \mid X, Z)$.
    #[inline]
    #[must_use]
    pub const fn log_marginal_likelihood(&self) -> f64 {
        self.log_marginal_likelihood
    }

    /// Allocate a reusable [`SparseGpWorkspace`] for zero-allocation queries.
    #[must_use]
    pub fn new_workspace(&self) -> SparseGpWorkspace {
        SparseGpWorkspace::with_capacity(self.m_inducing)
    }

    /// Predict posterior mean only at `x` in $O(m d)$ time with zero heap
    /// allocation.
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
        let mut mean = self.prior_mean;

        for (a, &au) in self.alpha_u.iter().enumerate() {
            let za = &self.inducing[a * d..(a + 1) * d];
            mean += GpKernel::eval_precomputed(family, var, inv_l, x, za) * au;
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
        w: &mut [f64],
    ) -> Result<GpPrediction, Error> {
        let m = self.m_inducing;
        let d = self.dim;
        let family = self.kernel.family();
        let var = self.kernel.variance();
        let inv_l = &self.inv_length_scales;

        for (a, slot) in k_star[..m].iter_mut().enumerate() {
            let za = &self.inducing[a * d..(a + 1) * d];
            *slot = GpKernel::eval_precomputed(family, var, inv_l, x, za);
        }

        solve_lower_inv_diag(m, &self.chol_m, &self.inv_diag_m, &k_star[..m], &mut v[..m]);
        solve_lower_inv_diag(m, &self.chol_b, &self.inv_diag_b, &v[..m], &mut w[..m]);

        let mean = self.prior_mean + dot_unrolled8(&v[..m], &self.beta);
        let w_norm_sq = dot_unrolled8(&w[..m], &w[..m]);

        let variance = match self.method {
            SparseGpMethod::Fitc => {
                let v_norm_sq = dot_unrolled8(&v[..m], &v[..m]);
                (var - v_norm_sq + w_norm_sq).max(0.0)
            }
            SparseGpMethod::Nystrom => w_norm_sq.max(0.0),
        };

        if !mean.is_finite() || !variance.is_finite() {
            return Err(Error::NonFinite);
        }

        Ok(GpPrediction {
            mean,
            variance,
            std_dev: variance.sqrt(),
        })
    }

    /// Predict posterior mean, latent variance, and standard deviation at `x`
    /// in $O(m^2)$ time using a reusable [`SparseGpWorkspace`] with zero heap
    /// allocations.
    ///
    /// # Errors
    ///
    /// Rejects wrong dimension or non-finite coordinates.
    pub fn predict_with_workspace(
        &self,
        x: &[f64],
        workspace: &mut SparseGpWorkspace,
    ) -> Result<GpPrediction, Error> {
        if x.len() != self.dim {
            return Err(Error::Shape);
        }

        if !x.iter().all(|v| v.is_finite()) {
            return Err(Error::NonFinite);
        }

        let m = self.m_inducing;
        workspace.ensure_len(m);

        self.predict_into_slices(
            x,
            &mut workspace.k_star[..m],
            &mut workspace.v[..m],
            &mut workspace.w[..m],
        )
    }

    /// Predict posterior mean, latent variance, and standard deviation at `x`
    /// in $O(m^2)$ time.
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

        let m = self.m_inducing;

        if m <= 128 {
            let mut k_star = [0.0_f64; 128];
            let mut v = [0.0_f64; 128];
            let mut w = [0.0_f64; 128];

            return self.predict_into_slices(x, &mut k_star[..m], &mut v[..m], &mut w[..m]);
        }

        let mut k_star = vec![0.0_f64; m];
        let mut v = vec![0.0_f64; m];
        let mut w = vec![0.0_f64; m];

        self.predict_into_slices(x, &mut k_star, &mut v, &mut w)
    }
}

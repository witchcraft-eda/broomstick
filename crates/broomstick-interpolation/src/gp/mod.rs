//! Gaussian Process (Kriging), Gradient-Enhanced Kriging (`GEK`), and
//! Multi-Fidelity Co-Kriging (`MultiFidelityGek`) surrogates with ARD
//! Matérn-5/2, Matérn-3/2, and Squared-Exponential kernels, exact analytical
//! log-marginal-likelihood gradients, MLE hyperparameter fitting, predictive
//! gradients, and Dubrule leave-one-out cross-validation.
//!
//! Pure `#![no_std]` (`alloc`-backed) with `#![forbid(unsafe_code)]`.

use alloc::vec;
use alloc::vec::Vec;

use crate::Error;

mod fit;
mod gaussian_process;
mod gek;
mod kernel;
mod multifidelity;
mod multifidelity_predict;
mod sparse;
#[cfg(test)]
mod tests;

pub use gaussian_process::GaussianProcess;
pub use gek::GradientEnhancedGp;
pub use kernel::GpKernel;
pub use multifidelity::{
    FidelityObservations, MultiFidelityFitOptions, MultiFidelityGek, MultiFidelityLmlGradient,
};
pub use sparse::{SparseGp, SparseGpMethod, SparseGpWorkspace, select_inducing_farthest};

/// Posterior prediction returned by [`GaussianProcess::predict`] and
/// [`GradientEnhancedGp::predict`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GpPrediction {
    /// Posterior mean estimate $\hat{y}(x)$.
    pub mean: f64,
    /// Non-negative latent posterior variance $\sigma^2(x) \ge 0$.
    pub variance: f64,
    /// Posterior standard deviation $\sigma(x) = \sqrt{\sigma^2(x)}$.
    pub std_dev: f64,
}

/// Posterior prediction augmented with exact analytical spatial gradients of
/// the posterior mean $\nabla \hat{y}(x)$ and variance $\nabla \sigma^2(x)$.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GpPredictionWithGradient {
    /// Posterior mean estimate $\hat{y}(x)$.
    pub mean: f64,
    /// Non-negative latent posterior variance $\sigma^2(x) \ge 0$.
    pub variance: f64,
    /// Posterior standard deviation $\sigma(x) = \sqrt{\sigma^2(x)}$.
    pub std_dev: f64,
    /// Exact gradient of posterior mean $\nabla_x \hat{y}(x)$ (`len == dim`).
    pub mean_grad: Vec<f64>,
    /// Exact gradient of posterior variance $\nabla_x \sigma^2(x)$ (`len == dim`).
    pub variance_grad: Vec<f64>,
}

impl GpPredictionWithGradient {
    /// Gradient of the posterior standard deviation $\nabla_x \sigma(x) = \frac{1}{2\sigma(x)} \nabla_x \sigma^2(x)$
    /// (zero vector when `std_dev <= 0.0`).
    #[must_use]
    pub fn std_dev_grad(&self) -> Vec<f64> {
        if self.std_dev <= 0.0 {
            return vec![0.0_f64; self.variance_grad.len()];
        }

        let inv = 0.5 / self.std_dev;
        self.variance_grad.iter().map(|&g| g * inv).collect()
    }
}

/// Exact analytical gradient of the log marginal likelihood $\log p(\mathbf{y} \mid X, \theta)$
/// with respect to log-hyperparameters.
#[derive(Clone, Debug, PartialEq)]
pub struct GpLmlGradient {
    /// $\partial \log p / \partial \log \sigma_f^2$.
    pub d_log_variance: f64,
    /// $\partial \log p / \partial \log \ell_m$ (`len == 1` for isotropic, `len == dim` for ARD).
    pub d_log_length_scales: Vec<f64>,
    /// $\partial \log p / \partial \log \sigma_n^2$ (value observation noise variance).
    pub d_log_noise_variance: f64,
    /// $\partial \log p / \partial \log \sigma_{g}^2$ (gradient observation noise variance;
    /// `0.0` for value-only [`GaussianProcess`]).
    pub d_log_grad_noise_variance: f64,
}

/// Configuration for maximum-marginal-likelihood (`fit_mle`) hyperparameter fitting.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpFitOptions {
    /// Maximum optimization iterations (default `80`).
    pub max_iters: usize,
    /// Stopping tolerance on the infinity norm of the log-space LML gradient (default `1e-5`).
    pub grad_tol: f64,
    /// Minimum allowed length scale (default `1e-3`).
    pub min_length_scale: f64,
    /// Maximum allowed length scale (default `1e3`).
    pub max_length_scale: f64,
    /// Minimum allowed signal variance (default `1e-6`).
    pub min_variance: f64,
    /// Maximum allowed signal variance (default `1e6`).
    pub max_variance: f64,
    /// Whether to also optimize observation noise variance (default `false` for deterministic
    /// simulation surrogates where jitter is fixed).
    pub optimize_noise: bool,
    /// Minimum allowed noise variance when `optimize_noise` is `true` (default `1e-10`).
    pub min_noise: f64,
    /// Maximum allowed noise variance when `optimize_noise` is `true` (default `1e2`).
    pub max_noise: f64,
}

impl Default for GpFitOptions {
    fn default() -> Self {
        Self {
            max_iters: 80,
            grad_tol: 1e-5,
            min_length_scale: 1e-3,
            max_length_scale: 1e3,
            min_variance: 1e-6,
            max_variance: 1e6,
            optimize_noise: false,
            min_noise: 1e-10,
            max_noise: 1e2,
        }
    }
}

impl GpFitOptions {
    /// Set maximum optimizer iterations.
    #[must_use]
    pub const fn with_max_iters(mut self, max_iters: usize) -> Self {
        self.max_iters = max_iters;
        self
    }

    /// Set stopping tolerance on the log-space gradient norm.
    #[must_use]
    pub const fn with_grad_tol(mut self, grad_tol: f64) -> Self {
        self.grad_tol = grad_tol;
        self
    }

    /// Set lower and upper bounds on length scales.
    #[must_use]
    pub const fn with_length_scale_bounds(mut self, min: f64, max: f64) -> Self {
        self.min_length_scale = min;
        self.max_length_scale = max;
        self
    }

    /// Set lower and upper bounds on signal variance.
    #[must_use]
    pub const fn with_variance_bounds(mut self, min: f64, max: f64) -> Self {
        self.min_variance = min;
        self.max_variance = max;
        self
    }

    /// Enable or disable noise-variance optimization and configure its bounds.
    #[must_use]
    pub const fn with_optimize_noise(mut self, optimize: bool, min: f64, max: f64) -> Self {
        self.optimize_noise = optimize;
        self.min_noise = min;
        self.max_noise = max;
        self
    }

    pub(super) fn validate(&self) -> Result<(), Error> {
        if !self.grad_tol.is_finite()
            || self.grad_tol <= 0.0
            || !self.min_length_scale.is_finite()
            || !self.max_length_scale.is_finite()
            || self.min_length_scale <= 0.0
            || self.min_length_scale > self.max_length_scale
            || !self.min_variance.is_finite()
            || !self.max_variance.is_finite()
            || self.min_variance <= 0.0
            || self.min_variance > self.max_variance
        {
            return Err(Error::NonFinite);
        }

        if self.optimize_noise
            && (!self.min_noise.is_finite()
                || !self.max_noise.is_finite()
                || self.min_noise <= 0.0
                || self.min_noise > self.max_noise)
        {
            return Err(Error::NonFinite);
        }

        Ok(())
    }
}

/// Reusable scratch workspace for zero-allocation [`GaussianProcess`] and
/// [`GradientEnhancedGp`] predictions of arbitrary size.
#[derive(Clone, Debug, Default)]
pub struct GpWorkspace {
    k_star: Vec<f64>,
    v: Vec<f64>,
}

impl GpWorkspace {
    /// Create a reusable prediction workspace sized for `obs_count` total
    /// observations (`n_points` for [`GaussianProcess`], `n_points * (dim + 1)`
    /// for [`GradientEnhancedGp`]).
    #[must_use]
    pub fn with_capacity(obs_count: usize) -> Self {
        Self {
            k_star: vec![0.0_f64; obs_count],
            v: vec![0.0_f64; obs_count],
        }
    }

    #[inline]
    fn ensure_len(&mut self, len: usize) {
        if self.k_star.len() < len {
            self.k_star.resize(len, 0.0);
        }

        if self.v.len() < len {
            self.v.resize(len, 0.0);
        }
    }
}

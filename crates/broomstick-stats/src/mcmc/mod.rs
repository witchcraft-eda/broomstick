//! `#![no_std]` Hamiltonian Monte Carlo (HMC) and No-U-Turn Sampler (NUTS)
//! with Nesterov dual-averaging step-size adaptation, Stan-style windowed
//! diagonal/dense mass-matrix warmup, split-$\hat{R}$ & bulk effective sample
//! size diagnostics, and direct zero-warm-allocation integration with
//! `broomstick-differentiation::ReverseTape` (under the `differentiation` feature).
//!
//! Pure `#![no_std]` (`alloc`-backed) with `#![forbid(unsafe_code)]`.

use alloc::vec;
use alloc::vec::Vec;

use crate::StatsError;

mod diagnostics;
mod hmc;
mod nuts;
#[cfg(test)]
mod tests;
mod warmup;

pub use diagnostics::{effective_sample_size, split_rhat};
pub use hmc::hmc_sample;
#[cfg(feature = "differentiation")]
pub use hmc::hmc_sample_tape;
#[cfg(feature = "differentiation")]
pub use nuts::nuts_sample_tape;
pub use nuts::{NutsStepInfo, NutsWorkspace, nuts_sample, nuts_step_with_workspace};

use warmup::cholesky_lower_spd;

/// Inverse mass matrix $M^{-1}$ (approximating the posterior covariance $\Sigma$)
/// used as the Euclidean metric for HMC / NUTS kinetic energy
/// $K(\mathbf{p}) = \frac{1}{2} \mathbf{p}^\top M^{-1} \mathbf{p}$.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum MassMatrix {
    /// Unit Euclidean metric $M^{-1} = I$.
    Identity,
    /// Diagonal inverse mass matrix $M^{-1} = \operatorname{diag}(v_1, \dots, v_d)$
    /// with strictly positive marginal variance entries $v_i > 0$.
    Diagonal(Vec<f64>),
    /// Dense symmetric positive-definite inverse mass matrix $M^{-1} \in \mathbb{R}^{d \times d}$
    /// stored row-major (`len == d * d`).
    Dense(Vec<f64>),
}

impl MassMatrix {
    /// Unit identity inverse mass matrix.
    #[inline]
    #[must_use]
    pub const fn identity() -> Self {
        Self::Identity
    }

    /// Construct a validated diagonal inverse mass matrix from strictly positive
    /// diagonal entries (marginal posterior variances).
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::InvalidSampleCount`] if empty, or
    /// [`StatsError::InvalidParameter`] if any entry is non-finite or `<= 0`.
    pub fn diagonal(inv_diag: Vec<f64>) -> Result<Self, StatsError> {
        if inv_diag.is_empty() {
            return Err(StatsError::InvalidSampleCount);
        }

        if !inv_diag.iter().all(|&v| v.is_finite() && v > 0.0) {
            return Err(StatsError::InvalidParameter);
        }

        Ok(Self::Diagonal(inv_diag))
    }

    /// Construct a validated dense SPD inverse mass matrix stored row-major (`dim * dim`).
    ///
    /// # Errors
    ///
    /// Rejects wrong length, non-finite entries, or non-SPD matrices.
    pub fn dense(dim: usize, inv_cov: Vec<f64>) -> Result<Self, StatsError> {
        if dim == 0 {
            return Err(StatsError::InvalidDimension {
                requested: 0,
                max: usize::MAX,
            });
        }

        let expected = dim.checked_mul(dim).ok_or(StatsError::InvalidSampleCount)?;

        if inv_cov.len() != expected {
            return Err(StatsError::LengthMismatch {
                expected,
                actual: inv_cov.len(),
            });
        }

        let _ = cholesky_lower_spd(&inv_cov, dim)?;

        Ok(Self::Dense(inv_cov))
    }
}

/// Strategy for adapting the inverse mass matrix during warmup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum MassMatrixAdaptation {
    /// Keep the initial mass matrix fixed throughout warmup and sampling.
    None,
    /// Adapt per-coordinate posterior variances via regularized Welford windows.
    Diagonal,
    /// Adapt the full posterior covariance matrix via regularized Welford windows.
    Dense,
}

/// Configuration for fixed-trajectory Hamiltonian Monte Carlo ([`hmc_sample`]).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct HmcConfig {
    /// Number of post-warmup posterior draws to record.
    pub num_samples: usize,
    /// Number of warmup iterations for step-size and mass-matrix adaptation.
    pub num_warmup: usize,
    /// Initial symplectic leapfrog step size $\epsilon > 0$.
    pub step_size: f64,
    /// Number of leapfrog integration steps per HMC transition ($L \ge 1$).
    pub num_leapfrog_steps: usize,
    /// Target Metropolis acceptance probability for dual averaging (default `0.65`).
    pub target_accept: f64,
    /// Whether to adapt `step_size` with Nesterov dual averaging during warmup.
    pub adapt_step_size: bool,
    /// Mass-matrix warmup adaptation mode.
    pub mass_matrix_adaptation: MassMatrixAdaptation,
    /// Optional starting inverse mass matrix (`None` starts from identity).
    pub initial_mass_matrix: Option<MassMatrix>,
    /// Hamiltonian energy-error threshold flagging a numerical divergence (default `1000.0`).
    pub max_energy_error: f64,
    /// Deterministic PRNG seed.
    pub seed: u64,
}

impl Default for HmcConfig {
    fn default() -> Self {
        Self {
            num_samples: 1_000,
            num_warmup: 500,
            step_size: 0.1,
            num_leapfrog_steps: 10,
            target_accept: 0.65,
            adapt_step_size: true,
            mass_matrix_adaptation: MassMatrixAdaptation::Diagonal,
            initial_mass_matrix: None,
            max_energy_error: 1_000.0,
            seed: 0x517C_C1B7_2722_0A95,
        }
    }
}

/// Configuration for the No-U-Turn Sampler ([`nuts_sample`]).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct NutsConfig {
    /// Number of post-warmup posterior draws to record.
    pub num_samples: usize,
    /// Number of warmup iterations for dual averaging & mass-matrix adaptation.
    pub num_warmup: usize,
    /// Starting step size hint $\epsilon_0 > 0$ (refined automatically when `adapt_step_size` is true).
    pub initial_step_size: f64,
    /// Maximum binary trajectory tree depth (at most $2^{\text{max\_tree\_depth}}$ leapfrog steps,
    /// default `10`).
    pub max_tree_depth: usize,
    /// Target expected acceptance probability for dual averaging (default `0.8`).
    pub target_accept: f64,
    /// Whether to adapt step size via Nesterov dual averaging during warmup (default `true`).
    pub adapt_step_size: bool,
    /// Mass-matrix warmup adaptation mode (default [`MassMatrixAdaptation::Diagonal`]).
    pub mass_matrix_adaptation: MassMatrixAdaptation,
    /// Optional initial inverse mass matrix (`None` starts from identity).
    pub initial_mass_matrix: Option<MassMatrix>,
    /// Hamiltonian energy-error threshold flagging a divergence (default `1000.0`).
    pub max_energy_error: f64,
    /// Deterministic PRNG seed.
    pub seed: u64,
}

impl Default for NutsConfig {
    fn default() -> Self {
        Self {
            num_samples: 1_000,
            num_warmup: 500,
            initial_step_size: 0.1,
            max_tree_depth: 10,
            target_accept: 0.8,
            adapt_step_size: true,
            mass_matrix_adaptation: MassMatrixAdaptation::Diagonal,
            initial_mass_matrix: None,
            max_energy_error: 1_000.0,
            seed: 0x517C_C1B7_2722_0A95,
        }
    }
}

/// Posterior draws, adapted tuning parameters, and transition diagnostics returned
/// by [`hmc_sample`] and [`nuts_sample`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct McmcSampleReport {
    /// Parameter space dimensionality $d$.
    pub dim: usize,
    /// Number of recorded post-warmup posterior draws.
    pub num_samples: usize,
    /// Recorded posterior draws stored row-major (`num_samples * dim`).
    pub samples: Vec<f64>,
    /// Unnormalized log posterior densities $\log \pi(\mathbf{q}^{(t)})$ at each draw.
    pub log_probs: Vec<f64>,
    /// Final adapted leapfrog step size $\bar{\epsilon}$.
    pub final_step_size: f64,
    /// Final adapted inverse mass matrix $M^{-1}$.
    pub final_mass_matrix: MassMatrix,
    /// Average Metropolis / tree acceptance statistic across post-warmup draws.
    pub mean_accept_prob: f64,
    /// Number of post-warmup transitions exhibiting a divergent Hamiltonian energy jump.
    pub divergences: usize,
    /// Mean NUTS tree depth across post-warmup draws (`0.0` for fixed-step HMC).
    pub mean_tree_depth: f64,
    /// Total post-warmup leapfrog gradient evaluations performed.
    pub total_leapfrog_steps: usize,
}

impl McmcSampleReport {
    /// Borrow draw `index` (`0 <= index < num_samples`) as a slice of length `dim`.
    #[inline]
    #[must_use]
    pub fn sample(&self, index: usize) -> &[f64] {
        let start = index * self.dim;
        &self.samples[start..start + self.dim]
    }

    /// Extract the 1D chain trace of parameter `param_index` across all draws.
    #[must_use]
    pub fn parameter_trace(&self, param_index: usize) -> Vec<f64> {
        let mut trace = Vec::with_capacity(self.num_samples);

        for i in 0..self.num_samples {
            trace.push(self.samples[i * self.dim + param_index]);
        }

        trace
    }

    /// Empirical posterior mean vector of length `dim`.
    #[must_use]
    pub fn posterior_mean(&self) -> Vec<f64> {
        let mut mean = vec![0.0_f64; self.dim];

        if self.num_samples == 0 {
            return mean;
        }

        for i in 0..self.num_samples {
            let row = self.sample(i);

            for d in 0..self.dim {
                mean[d] += row[d];
            }
        }

        let inv = 1.0 / (self.num_samples as f64);

        for m in &mut mean {
            *m *= inv;
        }

        mean
    }

    /// Empirical unbiased posterior marginal variance vector of length `dim`.
    #[must_use]
    pub fn posterior_variance(&self) -> Vec<f64> {
        let mut var = vec![0.0_f64; self.dim];

        if self.num_samples < 2 {
            return var;
        }

        let mean = self.posterior_mean();

        for i in 0..self.num_samples {
            let row = self.sample(i);

            for d in 0..self.dim {
                let diff = row[d] - mean[d];
                var[d] += diff * diff;
            }
        }

        let inv = 1.0 / ((self.num_samples - 1) as f64);

        for v in &mut var {
            *v *= inv;
        }

        var
    }

    /// Empirical unbiased `dim × dim` posterior covariance matrix stored row-major.
    #[must_use]
    pub fn posterior_covariance(&self) -> Vec<f64> {
        let d = self.dim;
        let mut cov = vec![0.0_f64; d * d];

        if self.num_samples < 2 {
            return cov;
        }

        let mean = self.posterior_mean();

        for i in 0..self.num_samples {
            let row = self.sample(i);

            for r in 0..d {
                let dr = row[r] - mean[r];

                for c in r..d {
                    cov[r * d + c] += dr * (row[c] - mean[c]);
                }
            }
        }

        let inv = 1.0 / ((self.num_samples - 1) as f64);

        for r in 0..d {
            for c in r..d {
                let val = cov[r * d + c] * inv;
                cov[r * d + c] = val;
                cov[c * d + r] = val;
            }
        }

        cov
    }
}

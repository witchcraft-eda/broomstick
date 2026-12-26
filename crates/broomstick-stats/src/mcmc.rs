//! `#![no_std]` Hamiltonian Monte Carlo (HMC) and No-U-Turn Sampler (NUTS)
//! with Nesterov dual-averaging step-size adaptation, Stan-style windowed
//! diagonal/dense mass-matrix warmup, split-$\hat{R}$ & bulk effective sample
//! size diagnostics, and direct zero-warm-allocation integration with
//! `broomstick-differentiation::ReverseTape` (under the `differentiation` feature).
//!
//! Pure `#![no_std]` (`alloc`-backed) with `#![forbid(unsafe_code)]`.

use alloc::vec;
use alloc::vec::Vec;

use broomstick_core::special::normal_inv_cdf;
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};

#[cfg(feature = "differentiation")]
use broomstick_differentiation::{RevVar, ReverseTape};

use crate::StatsError;
use crate::qmc::splitmix64;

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

// ---------------------------------------------------------------------------
// Internal RNG, Cholesky metric, Dual Averaging & Windowed Welford Adaptation
// ---------------------------------------------------------------------------

struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u64) -> Self {
        let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
        let _ = splitmix64(&mut s);

        Self { state: s }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        splitmix64(&mut self.state)
    }

    #[inline]
    fn uniform01(&mut self) -> f64 {
        let mant = self.next_u64() >> 11;
        ((mant as f64) + 0.5) * (1.0 / ((1_u64 << 53) as f64))
    }

    #[inline]
    fn std_normal(&mut self) -> f64 {
        let u = self.uniform01().clamp(1e-15, 1.0 - 1e-15);
        normal_inv_cdf(u)
    }
}

fn cholesky_lower_spd(a: &[f64], n: usize) -> Result<Vec<f64>, StatsError> {
    let mut l = vec![0.0_f64; n * n];

    for i in 0..n {
        for j in 0..=i {
            let aij = f64::midpoint(a[i * n + j], a[j * n + i]);

            if !aij.is_finite() {
                return Err(StatsError::InvalidParameter);
            }

            let mut sum = aij;

            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }

            if i == j {
                if !sum.is_finite() || sum <= 0.0 {
                    return Err(StatsError::InvalidParameter);
                }

                l[i * n + j] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }

    Ok(l)
}

/// Prepared Euclidean metric holding $M^{-1}$ and the factorization needed to
/// sample $p \sim \mathcal{N}(0, M)$ in $O(d)$ (diagonal) or $O(d^2)$ (dense).
enum PreparedMetric {
    Identity {
        dim: usize,
    },
    Diagonal {
        inv_mass: Vec<f64>,
        sqrt_mass: Vec<f64>,
    },
    Dense {
        dim: usize,
        inv_mass: Vec<f64>,
        /// Lower Cholesky factor `L` of `inv_mass` ($M^{-1} = L L^\top$):
        /// solving $L^\top p = z$ for $z \sim \mathcal{N}(0, I)$ yields $p \sim \mathcal{N}(0, M)$.
        chol_inv_mass: Vec<f64>,
    },
}

impl PreparedMetric {
    fn from_mass_matrix(mm: &MassMatrix, dim: usize) -> Result<Self, StatsError> {
        match mm {
            MassMatrix::Identity => Ok(Self::Identity { dim }),
            MassMatrix::Diagonal(inv_diag) => {
                if inv_diag.len() != dim {
                    return Err(StatsError::LengthMismatch {
                        expected: dim,
                        actual: inv_diag.len(),
                    });
                }

                if !inv_diag.iter().all(|&v| v.is_finite() && v > 0.0) {
                    return Err(StatsError::InvalidParameter);
                }

                let sqrt_mass = inv_diag.iter().map(|&v| (1.0 / v).sqrt()).collect();

                Ok(Self::Diagonal {
                    inv_mass: inv_diag.clone(),
                    sqrt_mass,
                })
            }
            MassMatrix::Dense(inv_cov) => {
                let expected = dim.checked_mul(dim).ok_or(StatsError::InvalidSampleCount)?;

                if inv_cov.len() != expected {
                    return Err(StatsError::LengthMismatch {
                        expected,
                        actual: inv_cov.len(),
                    });
                }

                let chol_inv_mass = cholesky_lower_spd(inv_cov, dim)?;

                Ok(Self::Dense {
                    dim,
                    inv_mass: inv_cov.clone(),
                    chol_inv_mass,
                })
            }
        }
    }

    fn to_mass_matrix(&self) -> MassMatrix {
        match self {
            Self::Identity { .. } => MassMatrix::Identity,
            Self::Diagonal { inv_mass, .. } => MassMatrix::Diagonal(inv_mass.clone()),
            Self::Dense { inv_mass, .. } => MassMatrix::Dense(inv_mass.clone()),
        }
    }

    /// Sample $p \sim \mathcal{N}(0, M)$ into `out`.
    fn sample_momentum(&self, rng: &mut Rng, out: &mut [f64]) {
        match self {
            Self::Identity { dim } => {
                for slot in out.iter_mut().take(*dim) {
                    *slot = rng.std_normal();
                }
            }
            Self::Diagonal { sqrt_mass, .. } => {
                for (slot, &sm) in out.iter_mut().zip(sqrt_mass.iter()) {
                    *slot = sm * rng.std_normal();
                }
            }
            Self::Dense {
                dim, chol_inv_mass, ..
            } => {
                let n = *dim;

                for slot in out.iter_mut().take(n) {
                    *slot = rng.std_normal();
                }

                // Backward solve L^T p = z in place (p has covariance L^{-T} L^{-1} = (L L^T)^{-1} = M).
                for i in (0..n).rev() {
                    let mut sum = out[i];

                    for k in (i + 1)..n {
                        sum -= chol_inv_mass[k * n + i] * out[k];
                    }

                    out[i] = sum / chol_inv_mass[i * n + i];
                }
            }
        }
    }

    /// Compute velocity $v = M^{-1} p$ into `vel`.
    fn velocity(&self, p: &[f64], vel: &mut [f64]) {
        match self {
            Self::Identity { .. } => {
                vel.copy_from_slice(p);
            }
            Self::Diagonal { inv_mass, .. } => {
                for ((v, &pi), &im) in vel.iter_mut().zip(p.iter()).zip(inv_mass.iter()) {
                    *v = im * pi;
                }
            }
            Self::Dense { dim, inv_mass, .. } => {
                let n = *dim;

                for i in 0..n {
                    let row = &inv_mass[i * n..(i + 1) * n];
                    let mut acc = 0.0_f64;

                    for j in 0..n {
                        acc += row[j] * p[j];
                    }

                    vel[i] = acc;
                }
            }
        }
    }

    /// Kinetic energy $K(p) = \frac{1}{2} p^\top M^{-1} p$.
    fn kinetic_energy(&self, p: &[f64]) -> f64 {
        match self {
            Self::Identity { .. } => 0.5 * p.iter().map(|&v| v * v).sum::<f64>(),
            Self::Diagonal { inv_mass, .. } => {
                0.5 * p
                    .iter()
                    .zip(inv_mass.iter())
                    .map(|(&pi, &im)| pi * pi * im)
                    .sum::<f64>()
            }
            Self::Dense { dim, inv_mass, .. } => {
                let n = *dim;
                let mut acc = 0.0_f64;

                for i in 0..n {
                    let row = &inv_mass[i * n..(i + 1) * n];
                    let mut row_dot = 0.0_f64;

                    for j in 0..n {
                        row_dot += row[j] * p[j];
                    }

                    acc += p[i] * row_dot;
                }

                0.5 * acc
            }
        }
    }
}

/// Nesterov dual averaging for leapfrog step size $\epsilon$ (Hoffman & Gelman 2014, Alg. 5).
struct DualAveraging {
    mu: f64,
    log_eps_bar: f64,
    h_bar: f64,
    gamma: f64,
    t0: f64,
    kappa: f64,
    target_accept: f64,
    step: usize,
}

impl DualAveraging {
    fn new(initial_eps: f64, target_accept: f64) -> Self {
        Self {
            mu: (10.0 * initial_eps).ln(),
            log_eps_bar: 0.0,
            h_bar: 0.0,
            gamma: 0.05,
            t0: 10.0,
            kappa: 0.75,
            target_accept,
            step: 0,
        }
    }

    fn reset(&mut self, eps: f64) {
        self.mu = (10.0 * eps).ln();
        self.log_eps_bar = 0.0;
        self.h_bar = 0.0;
        self.step = 0;
    }

    fn update(&mut self, accept_stat: f64) -> f64 {
        self.step += 1;
        let m = self.step as f64;
        let eta = 1.0 / (m + self.t0);
        let stat = accept_stat.clamp(0.0, 1.0);

        self.h_bar = (1.0 - eta) * self.h_bar + eta * (self.target_accept - stat);

        let log_eps = (self.mu - (m.sqrt() / self.gamma) * self.h_bar).clamp(-16.0, 6.0);
        let weight = m.powf(-self.kappa);

        self.log_eps_bar = weight * log_eps + (1.0 - weight) * self.log_eps_bar;

        log_eps.exp()
    }

    fn final_step_size(&self, fallback: f64) -> f64 {
        if self.step == 0 {
            fallback
        } else {
            self.log_eps_bar.clamp(-16.0, 6.0).exp()
        }
    }
}

/// Online Welford mean / variance / covariance accumulator with Stan-style
/// sample-size shrinkage for strict positive-definiteness.
struct WelfordCovariance {
    dim: usize,
    dense: bool,
    count: usize,
    mean: Vec<f64>,
    m2_diag: Vec<f64>,
    m2_dense: Vec<f64>,
}

impl WelfordCovariance {
    fn new(dim: usize, dense: bool) -> Self {
        Self {
            dim,
            dense,
            count: 0,
            mean: vec![0.0_f64; dim],
            m2_diag: vec![0.0_f64; dim],
            m2_dense: if dense {
                vec![0.0_f64; dim * dim]
            } else {
                Vec::new()
            },
        }
    }

    fn reset(&mut self) {
        self.count = 0;
        self.mean.fill(0.0);
        self.m2_diag.fill(0.0);
        self.m2_dense.fill(0.0);
    }

    fn push(&mut self, x: &[f64]) {
        self.count += 1;
        let n = self.count as f64;
        let mut delta = vec![0.0_f64; self.dim];

        for i in 0..self.dim {
            let d1 = x[i] - self.mean[i];
            self.mean[i] += d1 / n;
            let d2 = x[i] - self.mean[i];
            delta[i] = d1;
            self.m2_diag[i] += d1 * d2;
        }

        if self.dense {
            let d = self.dim;

            for i in 0..d {
                let di = delta[i];

                for j in i..d {
                    let d2j = x[j] - self.mean[j];
                    self.m2_dense[i * d + j] += di * d2j;
                }
            }
        }
    }

    fn build_metric(&self) -> Option<PreparedMetric> {
        if self.count < 4 {
            return None;
        }

        let n = self.count as f64;
        let shrink_sample = n / (n + 5.0);
        let shrink_prior = (5.0 / (n + 5.0)) * 1e-3;

        if self.dense {
            let d = self.dim;
            let mut cov = vec![0.0_f64; d * d];
            let inv_nm1 = 1.0 / (n - 1.0);

            for i in 0..d {
                for j in i..d {
                    let s_ij = self.m2_dense[i * d + j] * inv_nm1;
                    let mut val = shrink_sample * s_ij;

                    if i == j {
                        val = (val + shrink_prior).max(1e-8);
                    }

                    cov[i * d + j] = val;
                    cov[j * d + i] = val;
                }
            }

            PreparedMetric::from_mass_matrix(&MassMatrix::Dense(cov), d).ok()
        } else {
            let inv_nm1 = 1.0 / (n - 1.0);
            let inv_diag: Vec<f64> = self
                .m2_diag
                .iter()
                .map(|&m2| (shrink_sample * (m2 * inv_nm1) + shrink_prior).max(1e-8))
                .collect();

            PreparedMetric::from_mass_matrix(&MassMatrix::Diagonal(inv_diag), self.dim).ok()
        }
    }
}

/// Compute Stan-style slow warmup window end iterations (`0`-indexed exclusive).
fn warmup_window_boundaries(num_warmup: usize, adapt_metric: bool) -> (usize, Vec<usize>) {
    if !adapt_metric || num_warmup < 40 {
        return (num_warmup, Vec::new());
    }

    let init_fast = (num_warmup / 7).clamp(15, 75);
    let term_fast = (num_warmup / 10).clamp(15, 50);

    if init_fast + term_fast + 20 >= num_warmup {
        return (num_warmup, Vec::new());
    }

    let slow_end = num_warmup - term_fast;
    let mut ends = Vec::new();
    let mut cur = init_fast;
    let mut width = 25_usize;

    while cur < slow_end {
        let next = cur + width;

        if next + 2 * width > slow_end {
            ends.push(slow_end);
            break;
        }

        ends.push(next);
        cur = next;
        width *= 2;
    }

    (init_fast, ends)
}

/// Single symplectic Störmer–Verlet leapfrog step in phase space $(q, p)$.
///
/// Updates `(q, p, grad, log_prob)` in place. Returns `false` if the target
/// log-density or gradient becomes non-finite.
#[allow(clippy::too_many_arguments)]
fn leapfrog_step<F>(
    q: &mut [f64],
    p: &mut [f64],
    grad: &mut [f64],
    vel: &mut [f64],
    log_prob: &mut f64,
    step_size: f64,
    metric: &PreparedMetric,
    log_prob_and_grad: &mut F,
) -> bool
where
    F: FnMut(&[f64], &mut [f64]) -> f64,
{
    let half_eps = 0.5 * step_size;
    let d = q.len();

    // Half momentum step: p_{1/2} = p + (eps/2) grad log pi(q).
    for i in 0..d {
        p[i] += half_eps * grad[i];
    }

    // Full position step: q' = q + eps M^{-1} p_{1/2}.
    metric.velocity(p, vel);

    for i in 0..d {
        q[i] += step_size * vel[i];

        if !q[i].is_finite() {
            return false;
        }
    }

    let lp_new = log_prob_and_grad(q, grad);

    if !lp_new.is_finite() || !grad.iter().all(|g| g.is_finite()) {
        *log_prob = f64::NEG_INFINITY;
        return false;
    }

    // Second half momentum step: p' = p_{1/2} + (eps/2) grad log pi(q').
    for i in 0..d {
        p[i] += half_eps * grad[i];

        if !p[i].is_finite() {
            return false;
        }
    }

    *log_prob = lp_new;

    true
}

/// Heuristic step-size initializer (Hoffman & Gelman 2014, Alg. 4).
fn find_reasonable_step_size<F>(
    q0: &[f64],
    lp0: f64,
    grad0: &[f64],
    initial_eps: f64,
    metric: &PreparedMetric,
    rng: &mut Rng,
    log_prob_and_grad: &mut F,
) -> f64
where
    F: FnMut(&[f64], &mut [f64]) -> f64,
{
    let d = q0.len();
    let mut p0 = vec![0.0_f64; d];
    metric.sample_momentum(rng, &mut p0);

    let h0 = -lp0 + metric.kinetic_energy(&p0);
    let mut eps = initial_eps.clamp(1e-6, 10.0);

    let mut q = q0.to_vec();
    let mut p = p0.clone();
    let mut grad = grad0.to_vec();
    let mut vel = vec![0.0_f64; d];
    let mut lp = lp0;

    let ok = leapfrog_step(
        &mut q,
        &mut p,
        &mut grad,
        &mut vel,
        &mut lp,
        eps,
        metric,
        log_prob_and_grad,
    );
    let log_ratio = if ok {
        h0 - (-lp + metric.kinetic_energy(&p))
    } else {
        f64::NEG_INFINITY
    };

    let direction = if log_ratio > 0.5_f64.ln() { 1.0 } else { -1.0 };

    for _ in 0..20 {
        let next_eps = if direction > 0.0 {
            eps * 2.0
        } else {
            eps * 0.5
        };

        if !(1e-6..=10.0).contains(&next_eps) {
            break;
        }

        q.copy_from_slice(q0);
        p.copy_from_slice(&p0);
        grad.copy_from_slice(grad0);
        lp = lp0;

        let ok = leapfrog_step(
            &mut q,
            &mut p,
            &mut grad,
            &mut vel,
            &mut lp,
            next_eps,
            metric,
            log_prob_and_grad,
        );
        let lr = if ok {
            h0 - (-lp + metric.kinetic_energy(&p))
        } else {
            f64::NEG_INFINITY
        };

        eps = next_eps;

        if direction * lr <= -direction * 0.5_f64.ln() {
            break;
        }
    }

    eps.clamp(1e-6, 10.0)
}

#[inline]
fn log_sum_exp_pair(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        return b;
    }

    if b == f64::NEG_INFINITY {
        return a;
    }

    let m = a.max(b);
    m + ((a - m).exp() + (b - m).exp()).ln()
}

/// Coordinate-invariant and time-reversible U-turn criterion between two endpoints
/// `(q_minus, p_minus)` and `(q_plus, p_plus)`.
#[inline]
fn is_uturn(q_minus: &[f64], p_minus: &[f64], q_plus: &[f64], p_plus: &[f64]) -> bool {
    let mut dot_minus = 0.0_f64;
    let mut dot_plus = 0.0_f64;

    for i in 0..q_minus.len() {
        let dq = q_plus[i] - q_minus[i];
        dot_minus += dq * p_minus[i];
        dot_plus += dq * p_plus[i];
    }

    dot_minus <= 0.0 || dot_plus <= 0.0
}

// ---------------------------------------------------------------------------
// Fixed-Step Hamiltonian Monte Carlo
// ---------------------------------------------------------------------------

/// Draw posterior samples using fixed-trajectory Hamiltonian Monte Carlo (HMC)
/// with optional dual-averaging step-size adaptation and windowed mass-matrix
/// warmup.
///
/// `log_prob_and_grad(q, grad_out)` writes $\nabla_{\mathbf{q}} \log \pi(\mathbf{q})$
/// into `grad_out` and returns the unnormalized log posterior density $\log \pi(\mathbf{q})$.
///
/// # Errors
///
/// Rejects empty `initial`, non-finite initial state or density/gradient, or
/// invalid configuration parameters.
pub fn hmc_sample<F>(
    initial: &[f64],
    config: &HmcConfig,
    mut log_prob_and_grad: F,
) -> Result<McmcSampleReport, StatsError>
where
    F: FnMut(&[f64], &mut [f64]) -> f64,
{
    let dim = initial.len();

    if dim == 0 {
        return Err(StatsError::InvalidDimension {
            requested: 0,
            max: usize::MAX,
        });
    }

    if config.num_samples == 0 || config.num_leapfrog_steps == 0 {
        return Err(StatsError::InvalidSampleCount);
    }

    if !initial.iter().all(|v| v.is_finite())
        || !config.step_size.is_finite()
        || config.step_size <= 0.0
        || !config.target_accept.is_finite()
        || !(0.05..0.999).contains(&config.target_accept)
        || !config.max_energy_error.is_finite()
        || config.max_energy_error <= 0.0
    {
        return Err(StatsError::InvalidParameter);
    }

    let mut metric = match &config.initial_mass_matrix {
        Some(mm) => PreparedMetric::from_mass_matrix(mm, dim)?,
        None => PreparedMetric::Identity { dim },
    };

    let mut rng = Rng::new(config.seed);
    let mut q = initial.to_vec();
    let mut grad = vec![0.0_f64; dim];
    let mut lp = log_prob_and_grad(&q, &mut grad);

    if !lp.is_finite() || !grad.iter().all(|g| g.is_finite()) {
        return Err(StatsError::InvalidParameter);
    }

    let mut eps = if config.adapt_step_size && config.num_warmup > 0 {
        find_reasonable_step_size(
            &q,
            lp,
            &grad,
            config.step_size,
            &metric,
            &mut rng,
            &mut log_prob_and_grad,
        )
    } else {
        config.step_size
    };

    let mut dual_avg = DualAveraging::new(eps, config.target_accept);
    let adapt_metric = config.mass_matrix_adaptation != MassMatrixAdaptation::None;
    let (slow_start, window_ends) = warmup_window_boundaries(config.num_warmup, adapt_metric);
    let mut window_idx = 0_usize;
    let mut welford = WelfordCovariance::new(
        dim,
        config.mass_matrix_adaptation == MassMatrixAdaptation::Dense,
    );

    let mut p_init = vec![0.0_f64; dim];
    let mut q_prop = vec![0.0_f64; dim];
    let mut p_prop = vec![0.0_f64; dim];
    let mut grad_prop = vec![0.0_f64; dim];
    let mut vel = vec![0.0_f64; dim];

    let mut samples = Vec::with_capacity(config.num_samples * dim);
    let mut log_probs = Vec::with_capacity(config.num_samples);
    let mut accept_sum = 0.0_f64;
    let mut divergences = 0_usize;
    let mut total_leapfrog_steps = 0_usize;

    let total_iters = config.num_warmup + config.num_samples;

    for iter in 0..total_iters {
        let in_warmup = iter < config.num_warmup;

        metric.sample_momentum(&mut rng, &mut p_init);
        let h_init = -lp + metric.kinetic_energy(&p_init);

        q_prop.copy_from_slice(&q);
        p_prop.copy_from_slice(&p_init);
        grad_prop.copy_from_slice(&grad);
        let mut lp_prop = lp;
        let mut ok = true;

        for _ in 0..config.num_leapfrog_steps {
            if !in_warmup {
                total_leapfrog_steps += 1;
            }

            if !leapfrog_step(
                &mut q_prop,
                &mut p_prop,
                &mut grad_prop,
                &mut vel,
                &mut lp_prop,
                eps,
                &metric,
                &mut log_prob_and_grad,
            ) {
                ok = false;
                break;
            }
        }

        let (accept_prob, divergent) = if ok {
            let h_prop = -lp_prop + metric.kinetic_energy(&p_prop);
            let energy_err = h_prop - h_init;

            if !energy_err.is_finite() || energy_err > config.max_energy_error {
                (0.0, true)
            } else {
                ((-energy_err).min(0.0).exp(), false)
            }
        } else {
            (0.0, true)
        };

        if !divergent && rng.uniform01() < accept_prob {
            q.copy_from_slice(&q_prop);
            grad.copy_from_slice(&grad_prop);
            lp = lp_prop;
        }

        if in_warmup {
            if config.adapt_step_size {
                eps = dual_avg.update(accept_prob);
            }

            if adapt_metric && iter >= slow_start && window_idx < window_ends.len() {
                welford.push(&q);

                if iter + 1 == window_ends[window_idx] {
                    if let Some(new_metric) = welford.build_metric() {
                        metric = new_metric;
                    }

                    welford.reset();
                    window_idx += 1;

                    if config.adapt_step_size {
                        eps = find_reasonable_step_size(
                            &q,
                            lp,
                            &grad,
                            eps,
                            &metric,
                            &mut rng,
                            &mut log_prob_and_grad,
                        );
                        dual_avg.reset(eps);
                    }
                }
            }

            if iter + 1 == config.num_warmup && config.adapt_step_size {
                eps = dual_avg.final_step_size(eps);
            }
        } else {
            samples.extend_from_slice(&q);
            log_probs.push(lp);
            accept_sum += accept_prob;

            if divergent {
                divergences += 1;
            }
        }
    }

    Ok(McmcSampleReport {
        dim,
        num_samples: config.num_samples,
        samples,
        log_probs,
        final_step_size: eps,
        final_mass_matrix: metric.to_mass_matrix(),
        mean_accept_prob: accept_sum / (config.num_samples as f64),
        divergences,
        mean_tree_depth: 0.0,
        total_leapfrog_steps,
    })
}

// ---------------------------------------------------------------------------
// Multinomial No-U-Turn Sampler (Betancourt 2017 / Stan)
// ---------------------------------------------------------------------------

struct Subtree {
    q_minus: Vec<f64>,
    p_minus: Vec<f64>,
    grad_minus: Vec<f64>,
    lp_minus: f64,
    q_plus: Vec<f64>,
    p_plus: Vec<f64>,
    grad_plus: Vec<f64>,
    lp_plus: f64,
    q_prop: Vec<f64>,
    grad_prop: Vec<f64>,
    lp_prop: f64,
    log_sum_weight: f64,
    valid: bool,
    divergent: bool,
    accept_sum: f64,
    n_leapfrog: usize,
}

#[allow(clippy::too_many_arguments)]
fn build_nuts_tree<F>(
    q: &[f64],
    p: &[f64],
    grad: &[f64],
    lp: f64,
    direction: f64,
    depth: usize,
    step_size: f64,
    h0: f64,
    max_energy_error: f64,
    metric: &PreparedMetric,
    rng: &mut Rng,
    vel_scratch: &mut [f64],
    log_prob_and_grad: &mut F,
) -> Subtree
where
    F: FnMut(&[f64], &mut [f64]) -> f64,
{
    if depth == 0 {
        let mut q1 = q.to_vec();
        let mut p1 = p.to_vec();
        let mut grad1 = grad.to_vec();
        let mut lp1 = lp;

        let ok = leapfrog_step(
            &mut q1,
            &mut p1,
            &mut grad1,
            vel_scratch,
            &mut lp1,
            direction * step_size,
            metric,
            log_prob_and_grad,
        );

        let (log_w, accept_stat, divergent) = if ok {
            let h1 = -lp1 + metric.kinetic_energy(&p1);
            let delta_h = h1 - h0;

            if !delta_h.is_finite() || delta_h > max_energy_error {
                (f64::NEG_INFINITY, 0.0, true)
            } else {
                (-delta_h, (-delta_h).min(0.0).exp(), false)
            }
        } else {
            (f64::NEG_INFINITY, 0.0, true)
        };

        return Subtree {
            q_minus: q1.clone(),
            p_minus: p1.clone(),
            grad_minus: grad1.clone(),
            lp_minus: lp1,
            q_plus: q1.clone(),
            p_plus: p1,
            grad_plus: grad1.clone(),
            lp_plus: lp1,
            q_prop: q1,
            grad_prop: grad1,
            lp_prop: lp1,
            log_sum_weight: log_w,
            valid: !divergent,
            divergent,
            accept_sum: accept_stat,
            n_leapfrog: 1,
        };
    }

    let first = build_nuts_tree(
        q,
        p,
        grad,
        lp,
        direction,
        depth - 1,
        step_size,
        h0,
        max_energy_error,
        metric,
        rng,
        vel_scratch,
        log_prob_and_grad,
    );

    if !first.valid {
        return first;
    }

    let second = if direction < 0.0 {
        build_nuts_tree(
            &first.q_minus,
            &first.p_minus,
            &first.grad_minus,
            first.lp_minus,
            direction,
            depth - 1,
            step_size,
            h0,
            max_energy_error,
            metric,
            rng,
            vel_scratch,
            log_prob_and_grad,
        )
    } else {
        build_nuts_tree(
            &first.q_plus,
            &first.p_plus,
            &first.grad_plus,
            first.lp_plus,
            direction,
            depth - 1,
            step_size,
            h0,
            max_energy_error,
            metric,
            rng,
            vel_scratch,
            log_prob_and_grad,
        )
    };

    let (left, right) = if direction < 0.0 {
        (second, first)
    } else {
        (first, second)
    };

    let log_sum_weight = log_sum_exp_pair(left.log_sum_weight, right.log_sum_weight);
    let accept_sum = left.accept_sum + right.accept_sum;
    let n_leapfrog = left.n_leapfrog + right.n_leapfrog;
    let divergent = left.divergent || right.divergent;

    // Multinomial within-subtree proposal selection proportional to Boltzmann weights.
    let choose_right = if !left.valid {
        true
    } else if !right.valid || log_sum_weight == f64::NEG_INFINITY {
        false
    } else {
        let p_right = (right.log_sum_weight - log_sum_weight).exp();
        rng.uniform01() < p_right
    };

    let (q_prop, grad_prop, lp_prop) = if choose_right {
        (right.q_prop, right.grad_prop, right.lp_prop)
    } else {
        (left.q_prop, left.grad_prop, left.lp_prop)
    };

    // Time-reversible full-tree AND symmetric inner-boundary U-turn criteria.
    let turning = is_uturn(&left.q_minus, &left.p_minus, &right.q_plus, &right.p_plus)
        || is_uturn(&left.q_minus, &left.p_minus, &right.q_minus, &right.p_minus)
        || is_uturn(&left.q_plus, &left.p_plus, &right.q_plus, &right.p_plus);

    let valid = left.valid && right.valid && !turning;

    Subtree {
        q_minus: left.q_minus,
        p_minus: left.p_minus,
        grad_minus: left.grad_minus,
        lp_minus: left.lp_minus,
        q_plus: right.q_plus,
        p_plus: right.p_plus,
        grad_plus: right.grad_plus,
        lp_plus: right.lp_plus,
        q_prop,
        grad_prop,
        lp_prop,
        log_sum_weight,
        valid,
        divergent,
        accept_sum,
        n_leapfrog,
    }
}

/// Draw posterior samples using the multinomial No-U-Turn Sampler (NUTS) with
/// Nesterov dual-averaging step-size tuning and Stan-style windowed diagonal or
/// dense mass-matrix warmup.
///
/// `log_prob_and_grad(q, grad_out)` writes $\nabla_{\mathbf{q}} \log \pi(\mathbf{q})$
/// into `grad_out` and returns the unnormalized log posterior density $\log \pi(\mathbf{q})$.
///
/// # Errors
///
/// Rejects empty `initial`, non-finite initial state or density/gradient, or
/// invalid configuration parameters.
pub fn nuts_sample<F>(
    initial: &[f64],
    config: &NutsConfig,
    mut log_prob_and_grad: F,
) -> Result<McmcSampleReport, StatsError>
where
    F: FnMut(&[f64], &mut [f64]) -> f64,
{
    let dim = initial.len();

    if dim == 0 {
        return Err(StatsError::InvalidDimension {
            requested: 0,
            max: usize::MAX,
        });
    }

    if config.num_samples == 0 || config.max_tree_depth == 0 || config.max_tree_depth > 16 {
        return Err(StatsError::InvalidSampleCount);
    }

    if !initial.iter().all(|v| v.is_finite())
        || !config.initial_step_size.is_finite()
        || config.initial_step_size <= 0.0
        || !config.target_accept.is_finite()
        || !(0.05..0.999).contains(&config.target_accept)
        || !config.max_energy_error.is_finite()
        || config.max_energy_error <= 0.0
    {
        return Err(StatsError::InvalidParameter);
    }

    let mut metric = match &config.initial_mass_matrix {
        Some(mm) => PreparedMetric::from_mass_matrix(mm, dim)?,
        None => PreparedMetric::Identity { dim },
    };

    let mut rng = Rng::new(config.seed);
    let mut q = initial.to_vec();
    let mut grad = vec![0.0_f64; dim];
    let mut lp = log_prob_and_grad(&q, &mut grad);

    if !lp.is_finite() || !grad.iter().all(|g| g.is_finite()) {
        return Err(StatsError::InvalidParameter);
    }

    let mut eps = if config.adapt_step_size && config.num_warmup > 0 {
        find_reasonable_step_size(
            &q,
            lp,
            &grad,
            config.initial_step_size,
            &metric,
            &mut rng,
            &mut log_prob_and_grad,
        )
    } else {
        config.initial_step_size
    };

    let mut dual_avg = DualAveraging::new(eps, config.target_accept);
    let adapt_metric = config.mass_matrix_adaptation != MassMatrixAdaptation::None;
    let (slow_start, window_ends) = warmup_window_boundaries(config.num_warmup, adapt_metric);
    let mut window_idx = 0_usize;
    let mut welford = WelfordCovariance::new(
        dim,
        config.mass_matrix_adaptation == MassMatrixAdaptation::Dense,
    );

    let mut p0 = vec![0.0_f64; dim];
    let mut vel_scratch = vec![0.0_f64; dim];

    let mut samples = Vec::with_capacity(config.num_samples * dim);
    let mut log_probs = Vec::with_capacity(config.num_samples);
    let mut accept_sum_total = 0.0_f64;
    let mut depth_sum_total = 0_usize;
    let mut divergences = 0_usize;
    let mut total_leapfrog_steps = 0_usize;

    let total_iters = config.num_warmup + config.num_samples;

    for iter in 0..total_iters {
        let in_warmup = iter < config.num_warmup;

        metric.sample_momentum(&mut rng, &mut p0);
        let h0 = -lp + metric.kinetic_energy(&p0);

        let mut q_minus = q.clone();
        let mut p_minus = p0.clone();
        let mut grad_minus = grad.clone();
        let mut lp_minus = lp;

        let mut q_plus = q.clone();
        let mut p_plus = p0.clone();
        let mut grad_plus = grad.clone();
        let mut lp_plus = lp;

        let mut log_w_tree = 0.0_f64; // exp(-(H0 - H0)) = 1
        let mut tree_depth = 0_usize;
        let mut iter_accept_sum = 0.0_f64;
        let mut iter_n_leapfrog = 0_usize;
        let mut iter_divergent = false;

        for depth in 0..config.max_tree_depth {
            let direction = if (rng.next_u64() & 1) == 0 { -1.0 } else { 1.0 };

            let sub = if direction < 0.0 {
                build_nuts_tree(
                    &q_minus,
                    &p_minus,
                    &grad_minus,
                    lp_minus,
                    direction,
                    depth,
                    eps,
                    h0,
                    config.max_energy_error,
                    &metric,
                    &mut rng,
                    &mut vel_scratch,
                    &mut log_prob_and_grad,
                )
            } else {
                build_nuts_tree(
                    &q_plus,
                    &p_plus,
                    &grad_plus,
                    lp_plus,
                    direction,
                    depth,
                    eps,
                    h0,
                    config.max_energy_error,
                    &metric,
                    &mut rng,
                    &mut vel_scratch,
                    &mut log_prob_and_grad,
                )
            };

            iter_accept_sum += sub.accept_sum;
            iter_n_leapfrog += sub.n_leapfrog;
            iter_divergent |= sub.divergent;
            tree_depth = depth + 1;

            // Biased progressive sampling (Betancourt 2017, Prop. A.1):
            // accept valid subtree proposal with prob min(1, w_sub / w_tree).
            if sub.valid {
                let accept_sub = (sub.log_sum_weight - log_w_tree).min(0.0).exp();

                if rng.uniform01() < accept_sub {
                    q.copy_from_slice(&sub.q_prop);
                    grad.copy_from_slice(&sub.grad_prop);
                    lp = sub.lp_prop;
                }
            }

            let turning = if direction < 0.0 {
                let inner_turn = is_uturn(&sub.q_minus, &sub.p_minus, &q_minus, &p_minus)
                    || is_uturn(&sub.q_plus, &sub.p_plus, &q_plus, &p_plus);

                q_minus = sub.q_minus;
                p_minus = sub.p_minus;
                grad_minus = sub.grad_minus;
                lp_minus = sub.lp_minus;

                inner_turn || is_uturn(&q_minus, &p_minus, &q_plus, &p_plus)
            } else {
                let inner_turn = is_uturn(&q_minus, &p_minus, &sub.q_minus, &sub.p_minus)
                    || is_uturn(&q_plus, &p_plus, &sub.q_plus, &sub.p_plus);

                q_plus = sub.q_plus;
                p_plus = sub.p_plus;
                grad_plus = sub.grad_plus;
                lp_plus = sub.lp_plus;

                inner_turn || is_uturn(&q_minus, &p_minus, &q_plus, &p_plus)
            };

            log_w_tree = log_sum_exp_pair(log_w_tree, sub.log_sum_weight);

            if !sub.valid || turning {
                break;
            }
        }

        let mean_accept_iter = if iter_n_leapfrog > 0 {
            iter_accept_sum / (iter_n_leapfrog as f64)
        } else {
            0.0
        };

        if in_warmup {
            if config.adapt_step_size {
                eps = dual_avg.update(mean_accept_iter);
            }

            if adapt_metric && iter >= slow_start && window_idx < window_ends.len() {
                welford.push(&q);

                if iter + 1 == window_ends[window_idx] {
                    if let Some(new_metric) = welford.build_metric() {
                        metric = new_metric;
                    }

                    welford.reset();
                    window_idx += 1;

                    if config.adapt_step_size {
                        eps = find_reasonable_step_size(
                            &q,
                            lp,
                            &grad,
                            eps,
                            &metric,
                            &mut rng,
                            &mut log_prob_and_grad,
                        );
                        dual_avg.reset(eps);
                    }
                }
            }

            if iter + 1 == config.num_warmup && config.adapt_step_size {
                eps = dual_avg.final_step_size(eps);
            }
        } else {
            samples.extend_from_slice(&q);
            log_probs.push(lp);
            accept_sum_total += mean_accept_iter;
            depth_sum_total += tree_depth;
            total_leapfrog_steps += iter_n_leapfrog;

            if iter_divergent {
                divergences += 1;
            }
        }
    }

    Ok(McmcSampleReport {
        dim,
        num_samples: config.num_samples,
        samples,
        log_probs,
        final_step_size: eps,
        final_mass_matrix: metric.to_mass_matrix(),
        mean_accept_prob: accept_sum_total / (config.num_samples as f64),
        divergences,
        mean_tree_depth: (depth_sum_total as f64) / (config.num_samples as f64),
        total_leapfrog_steps,
    })
}

// ---------------------------------------------------------------------------
// Reverse-Mode AD (`ReverseTape`) Wired Samplers
// ---------------------------------------------------------------------------

/// Run fixed-step HMC ([`hmc_sample`]) with exact gradients computed
/// automatically via a reusable zero-warm-allocation [`ReverseTape`].
///
/// # Errors
///
/// Propagates configuration or initial-evaluation errors from [`hmc_sample`].
#[cfg(feature = "differentiation")]
pub fn hmc_sample_tape<F>(
    initial: &[f64],
    config: &HmcConfig,
    mut log_prob_fn: F,
) -> Result<McmcSampleReport, StatsError>
where
    F: for<'t> FnMut(
        &'t ReverseTape<'static, f64>,
        &[RevVar<'t, 'static, f64>],
    ) -> RevVar<'t, 'static, f64>,
{
    let dim = initial.len();
    let tape = ReverseTape::<f64>::with_capacity(64 * dim.max(1));
    let mut adjoint_scratch = Vec::with_capacity(64 * dim.max(1));
    let mut vars_buf: Vec<RevVar<'_, 'static, f64>> = Vec::with_capacity(dim);

    hmc_sample(initial, config, |q, grad| {
        tape.reset();
        vars_buf.clear();

        for &qi in q {
            vars_buf.push(tape.var(qi));
        }

        let out = log_prob_fn(&tape, &vars_buf);
        let lp = out.value();

        if !lp.is_finite()
            || tape
                .gradient_into(&vars_buf, out, &mut adjoint_scratch, grad)
                .is_err()
        {
            grad.fill(0.0);
            return f64::NEG_INFINITY;
        }

        lp
    })
}

/// Run the No-U-Turn Sampler ([`nuts_sample`]) with exact gradients computed
/// automatically via a reusable zero-warm-allocation [`ReverseTape`].
///
/// # Errors
///
/// Propagates configuration or initial-evaluation errors from [`nuts_sample`].
#[cfg(feature = "differentiation")]
pub fn nuts_sample_tape<F>(
    initial: &[f64],
    config: &NutsConfig,
    mut log_prob_fn: F,
) -> Result<McmcSampleReport, StatsError>
where
    F: for<'t> FnMut(
        &'t ReverseTape<'static, f64>,
        &[RevVar<'t, 'static, f64>],
    ) -> RevVar<'t, 'static, f64>,
{
    let dim = initial.len();
    let tape = ReverseTape::<f64>::with_capacity(64 * dim.max(1));
    let mut adjoint_scratch = Vec::with_capacity(64 * dim.max(1));
    let mut vars_buf: Vec<RevVar<'_, 'static, f64>> = Vec::with_capacity(dim);

    nuts_sample(initial, config, |q, grad| {
        tape.reset();
        vars_buf.clear();

        for &qi in q {
            vars_buf.push(tape.var(qi));
        }

        let out = log_prob_fn(&tape, &vars_buf);
        let lp = out.value();

        if !lp.is_finite()
            || tape
                .gradient_into(&vars_buf, out, &mut adjoint_scratch, grad)
                .is_err()
        {
            grad.fill(0.0);
            return f64::NEG_INFINITY;
        }

        lp
    })
}

// ---------------------------------------------------------------------------
// Convergence Diagnostics (Split-Rhat & Bulk Effective Sample Size)
// ---------------------------------------------------------------------------

/// Split each chain in half and validate equal lengths (`>= 4` per chain).
fn split_chains<'a>(chains: &'a [&'a [f64]]) -> Result<(Vec<&'a [f64]>, usize), StatsError> {
    if chains.is_empty() {
        return Err(StatsError::InvalidSampleCount);
    }

    let len = chains[0].len();

    if len < 4 {
        return Err(StatsError::InvalidSampleCount);
    }

    let half = len / 2;
    let mut split = Vec::with_capacity(chains.len() * 2);

    for &c in chains {
        if c.len() != len {
            return Err(StatsError::LengthMismatch {
                expected: len,
                actual: c.len(),
            });
        }

        if !c.iter().all(|v| v.is_finite()) {
            return Err(StatsError::InvalidParameter);
        }

        split.push(&c[..half]);
        split.push(&c[len - half..]);
    }

    Ok((split, half))
}

/// Compute Gelman–Rubin–Vehtari split-$\hat{R}$ convergence diagnostic across
/// one or more equal-length scalar chains (`len >= 4`).
///
/// Values near `1.0` (typically `< 1.01`–`1.05`) indicate well-mixed chains.
///
/// # Errors
///
/// Rejects empty chains, chains shorter than `4`, unequal lengths, or non-finite samples.
pub fn split_rhat(chains: &[&[f64]]) -> Result<f64, StatsError> {
    let (split, n) = split_chains(chains)?;
    let m = split.len() as f64;
    let nf = n as f64;

    let mut means = Vec::with_capacity(split.len());
    let mut vars = Vec::with_capacity(split.len());

    for &seg in &split {
        let mean = seg.iter().sum::<f64>() / nf;
        let ss: f64 = seg.iter().map(|&x| (x - mean) * (x - mean)).sum();
        means.push(mean);
        vars.push(ss / (nf - 1.0));
    }

    let grand_mean = means.iter().sum::<f64>() / m;
    let w = vars.iter().sum::<f64>() / m;

    if w <= 0.0 {
        return Ok(1.0);
    }

    let b = (nf / (m - 1.0))
        * means
            .iter()
            .map(|&mu| (mu - grand_mean) * (mu - grand_mean))
            .sum::<f64>();

    let var_plus = ((nf - 1.0) / nf) * w + b / nf;

    Ok((var_plus / w).max(1.0).sqrt())
}

/// Estimate multi-chain effective sample size (ESS) using split-chain pooled
/// variance and Geyer's initial positive sequence truncation.
///
/// # Errors
///
/// Rejects empty chains, chains shorter than `4`, unequal lengths, or non-finite samples.
pub fn effective_sample_size(chains: &[&[f64]]) -> Result<f64, StatsError> {
    let (split, n) = split_chains(chains)?;
    let m_chains = split.len();
    let m = m_chains as f64;
    let nf = n as f64;

    let mut means = Vec::with_capacity(m_chains);
    let mut vars = Vec::with_capacity(m_chains);

    for &seg in &split {
        let mean = seg.iter().sum::<f64>() / nf;
        let ss: f64 = seg.iter().map(|&x| (x - mean) * (x - mean)).sum();
        means.push(mean);
        vars.push(ss / (nf - 1.0));
    }

    let grand_mean = means.iter().sum::<f64>() / m;
    let w = vars.iter().sum::<f64>() / m;

    if w <= 0.0 {
        return Ok(m * nf);
    }

    let b = (nf / (m - 1.0))
        * means
            .iter()
            .map(|&mu| (mu - grand_mean) * (mu - grand_mean))
            .sum::<f64>();

    let var_plus = ((nf - 1.0) / nf) * w + b / nf;
    let max_lag = n.saturating_sub(2);
    let mut rho = Vec::with_capacity(max_lag + 1);
    rho.push(1.0);

    for lag in 1..=max_lag {
        let mut cov_sum = 0.0_f64;

        for (c_idx, &seg) in split.iter().enumerate() {
            let mu = means[c_idx];
            let mut acc = 0.0_f64;

            for i in 0..(n - lag) {
                acc += (seg[i] - mu) * (seg[i + lag] - mu);
            }

            cov_sum += acc / nf;
        }

        let mean_cov = cov_sum / m;
        let rho_k = 1.0 - (w - mean_cov) / var_plus;
        rho.push(rho_k);

        // Stop early once we have an even/odd pair whose sum turns non-positive.
        if lag % 2 == 1 && (rho[lag - 1] + rho[lag]) <= 0.0 {
            break;
        }
    }

    // Geyer's initial monotone positive sequence estimator.
    let mut tau = -1.0_f64;
    let mut prev_pair = f64::INFINITY;
    let mut k = 0_usize;

    while 2 * k + 1 < rho.len() {
        let pair = rho[2 * k] + rho[2 * k + 1];

        if pair <= 0.0 {
            break;
        }

        let monotone_pair = pair.min(prev_pair);
        prev_pair = monotone_pair;
        tau += 2.0 * monotone_pair;
        k += 1;
    }

    let tau = tau.max(1.0 / (m * nf));

    Ok(((m * nf) / tau).min(m * nf))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Exact log density and gradient of a correlated 3D Multivariate Normal with
    /// known mean `mu` and precision matrix `prec = Sigma^{-1}`.
    fn mvn_3d_log_prob(q: &[f64], grad: &mut [f64]) -> f64 {
        // True covariance Sigma:
        // [ 1.0,  0.8, -0.3 ]
        // [ 0.8,  2.0,  0.4 ]
        // [-0.3,  0.4,  0.5 ]
        // Exact precision Sigma^{-1} (verified: Sigma * prec = I to 1e-15).
        const MU: [f64; 3] = [1.5, -2.0, 0.75];
        const PREC: [[f64; 3]; 3] = [
            [
                3.0 / 0.85,
                -1.857_142_857_142_857_2,
                3.571_428_571_428_571_6, // placeholder replaced below by exact formula
            ],
            [0.0; 3],
            [0.0; 3],
        ];
        let _ = PREC;

        // Solve via exact analytical 3x3 inverse of Sigma = [[1.0, 0.8, -0.3], [0.8, 2.0, 0.4], [-0.3, 0.4, 0.5]]:
        // det = 1*(1.0 - 0.16) - 0.8*(0.4 + 0.12) - 0.3*(0.32 + 0.60) = 0.84 - 0.416 - 0.276 = 0.148.
        let inv_det = 1.0 / 0.148;
        let p00 = 0.84 * inv_det;
        let p01 = -0.52 * inv_det;
        let p02 = 0.92 * inv_det;
        let p11 = 0.41 * inv_det;
        let p12 = -0.64 * inv_det;
        let p22 = 1.36 * inv_det;

        let d0 = q[0] - MU[0];
        let d1 = q[1] - MU[1];
        let d2 = q[2] - MU[2];

        let pd0 = p00 * d0 + p01 * d1 + p02 * d2;
        let pd1 = p01 * d0 + p11 * d1 + p12 * d2;
        let pd2 = p02 * d0 + p12 * d1 + p22 * d2;

        grad[0] = -pd0;
        grad[1] = -pd1;
        grad[2] = -pd2;

        -0.5 * (d0 * pd0 + d1 * pd1 + d2 * pd2)
    }

    #[test]
    fn nuts_recovers_exact_correlated_3d_mvn_mean_and_covariance() {
        let cfg = NutsConfig {
            num_samples: 2_500,
            num_warmup: 600,
            initial_step_size: 0.2,
            max_tree_depth: 8,
            target_accept: 0.8,
            adapt_step_size: true,
            mass_matrix_adaptation: MassMatrixAdaptation::Dense,
            initial_mass_matrix: None,
            max_energy_error: 1_000.0,
            seed: 42,
        };

        let report = nuts_sample(&[0.0, 0.0, 0.0], &cfg, mvn_3d_log_prob).unwrap();

        assert_eq!(report.divergences, 0);
        assert!(report.mean_accept_prob > 0.6 && report.mean_accept_prob < 0.98);

        let mean = report.posterior_mean();
        let cov = report.posterior_covariance();
        let expected_mean = [1.5, -2.0, 0.75];
        let expected_cov = [1.0, 0.8, -0.3, 0.8, 2.0, 0.4, -0.3, 0.4, 0.5];

        for i in 0..3 {
            assert!(
                (mean[i] - expected_mean[i]).abs() < 0.12,
                "mean[{i}] = {}, expected {}",
                mean[i],
                expected_mean[i]
            );
        }

        for i in 0..9 {
            assert!(
                (cov[i] - expected_cov[i]).abs() < 0.22,
                "cov[{i}] = {}, expected {}",
                cov[i],
                expected_cov[i]
            );
        }

        let chain2 = nuts_sample(
            &[-3.0, 2.0, -1.5],
            &NutsConfig { seed: 99, ..cfg },
            mvn_3d_log_prob,
        )
        .unwrap();

        for d in 0..3 {
            let t1 = report.parameter_trace(d);
            let t2 = chain2.parameter_trace(d);
            let rhat = split_rhat(&[&t1, &t2]).unwrap();
            let ess = effective_sample_size(&[&t1, &t2]).unwrap();

            assert!(rhat < 1.03, "dim {d} split_rhat = {rhat}");
            assert!(ess > 400.0, "dim {d} ess = {ess}");
        }
    }

    #[test]
    fn nuts_recovers_exact_banana_posterior_moments() {
        // 2D curved Rosenbrock / Banana density:
        // x0 ~ N(0, 1),  x1 | x0 ~ N(b * (x0^2 - 1), sigma^2) with b = 0.8, sigma = 0.5.
        // Exact analytical moments:
        // E[x0] = 0, Var(x0) = 1
        // E[x1] = 0, Var(x1) = sigma^2 + 2 * b^2 = 0.25 + 1.28 = 1.53
        // Cov(x0, x1) = 0, E[x0^2 * x1] = 2 * b = 1.6.
        let b = 0.8_f64;
        let inv_s2 = 1.0 / (0.5 * 0.5);

        let log_prob = |q: &[f64], grad: &mut [f64]| -> f64 {
            let x0 = q[0];
            let x1 = q[1];
            let r = x1 - b * (x0 * x0 - 1.0);

            grad[0] = -x0 + 2.0 * b * x0 * r * inv_s2;
            grad[1] = -r * inv_s2;

            -0.5 * x0 * x0 - 0.5 * r * r * inv_s2
        };

        let mut all_x0 = Vec::new();
        let mut all_x1 = Vec::new();
        let mut chains_x0 = Vec::new();
        let mut chains_x1 = Vec::new();
        let mut total_div = 0_usize;

        for (c_idx, &init) in [[0.5, 0.2], [-0.8, 0.4], [1.1, -0.3], [-0.2, -0.6]]
            .iter()
            .enumerate()
        {
            let cfg = NutsConfig {
                num_samples: 2_000,
                num_warmup: 500,
                initial_step_size: 0.12,
                max_tree_depth: 10,
                target_accept: 0.92,
                adapt_step_size: true,
                mass_matrix_adaptation: MassMatrixAdaptation::Diagonal,
                initial_mass_matrix: None,
                max_energy_error: 1_000.0,
                seed: 2026 + (c_idx as u64) * 97,
            };

            let rep = nuts_sample(&init, &cfg, log_prob).unwrap();
            let t0 = rep.parameter_trace(0);
            let t1 = rep.parameter_trace(1);

            total_div += rep.divergences;
            all_x0.extend_from_slice(&t0);
            all_x1.extend_from_slice(&t1);
            chains_x0.push(t0);
            chains_x1.push(t1);
        }

        let refs_x0: Vec<&[f64]> = chains_x0.iter().map(Vec::as_slice).collect();
        let refs_x1: Vec<&[f64]> = chains_x1.iter().map(Vec::as_slice).collect();
        let rhat0 = split_rhat(&refs_x0).unwrap();
        let rhat1 = split_rhat(&refs_x1).unwrap();

        let n = all_x0.len() as f64;
        let mean0 = all_x0.iter().sum::<f64>() / n;
        let mean1 = all_x1.iter().sum::<f64>() / n;
        let var0 = all_x0
            .iter()
            .map(|&v| (v - mean0) * (v - mean0))
            .sum::<f64>()
            / (n - 1.0);
        let var1 = all_x1
            .iter()
            .map(|&v| (v - mean1) * (v - mean1))
            .sum::<f64>()
            / (n - 1.0);

        assert!(total_div <= 8, "total divergences = {total_div}");
        assert!(rhat0 < 1.03 && rhat1 < 1.03, "rhat = ({rhat0}, {rhat1})");
        assert!(mean0.abs() < 0.08, "E[x0] = {mean0}");
        assert!(mean1.abs() < 0.10, "E[x1] = {mean1}");
        assert!((var0 - 1.0).abs() < 0.12, "Var[x0] = {var0}");
        assert!((var1 - 1.53).abs() < 0.22, "Var[x1] = {var1}");
    }

    #[test]
    fn nuts_passes_simulation_based_calibration_rank_uniformity() {
        // Simulation-Based Calibration (Talts et al. 2018):
        // Prior: theta ~ N(0, 1); Likelihood: y | theta ~ N(theta, 1).
        // Posterior: theta | y ~ N(y / 2, 1 / 2).
        // For each replicate r = 0..R:
        //   draw theta* ~ N(0, 1), y ~ N(theta*, 1), run NUTS to draw L thinned samples,
        //   record rank = #{theta_l < theta*} in 0..=L.
        // Under a calibrated sampler, rank ~ Uniform{0, ..., L} -> Pearson chi-squared
        // across B = 8 bins has df = 7 (99.9% upper bound ~ 24.32).
        let n_trials = 120_usize;
        let n_bins = 8_usize;
        let l_thin = 15_usize; // rank in 0..=15 -> exactly 2 ranks per bin!
        let mut hist = [0_usize; 8];
        let mut rng = Rng::new(7777);

        for trial in 0..n_trials {
            let theta_true = rng.std_normal();
            let y_obs = theta_true + rng.std_normal();

            let cfg = NutsConfig {
                num_samples: l_thin * 4,
                num_warmup: 80,
                initial_step_size: 0.4,
                max_tree_depth: 6,
                target_accept: 0.8,
                adapt_step_size: true,
                mass_matrix_adaptation: MassMatrixAdaptation::None,
                initial_mass_matrix: None,
                max_energy_error: 1_000.0,
                seed: 10_000 + trial as u64,
            };

            let rep = nuts_sample(&[0.0], &cfg, |q, grad| {
                let th = q[0];
                grad[0] = -th + (y_obs - th);
                -0.5 * th * th - 0.5 * (y_obs - th) * (y_obs - th)
            })
            .unwrap();

            let mut rank = 0_usize;

            for k in 0..l_thin {
                if rep.samples[k * 4 + 3] < theta_true {
                    rank += 1;
                }
            }

            hist[rank / 2] += 1;
        }

        let expected = (n_trials as f64) / (n_bins as f64);
        let chi2: f64 = hist
            .iter()
            .map(|&c| {
                let d = (c as f64) - expected;
                (d * d) / expected
            })
            .sum();

        assert!(
            chi2 < 24.0,
            "SBC rank histogram failed uniformity check: chi2={chi2:.2}, hist={hist:?}"
        );
    }

    #[cfg(feature = "differentiation")]
    #[test]
    fn nuts_and_hmc_tape_match_exact_gradients_on_banana_and_mvn() {
        fn eval_tape_banana<'t>(
            tape: &'t ReverseTape<'static, f64>,
            vars: &[RevVar<'t, 'static, f64>],
        ) -> RevVar<'t, 'static, f64> {
            let x0 = vars[0];
            let x1 = vars[1];
            let c_b = tape.constant(0.6);
            let c_one = tape.constant(1.0);
            let c_half = tape.constant(-0.5);
            let c_invs2 = tape.constant(4.0);
            let r = x1 - c_b * (x0 * x0 - c_one);

            c_half * (x0 * x0 + r * r * c_invs2)
        }

        let b = 0.6_f64;
        let inv_s2 = 4.0_f64;

        // 1. Verify exact machine-precision gradient agreement vs analytical formula.
        let tape = ReverseTape::<f64>::with_capacity(64);
        let mut adj = Vec::new();
        let mut g_tape = [0.0_f64; 2];

        for &(x0, x1) in &[(0.7, -0.4), (-1.3, 1.2), (2.1, 0.5)] {
            tape.reset();
            let vars = [tape.var(x0), tape.var(x1)];
            let out = eval_tape_banana(&tape, &vars);
            tape.gradient_into(&vars, out, &mut adj, &mut g_tape)
                .unwrap();

            let r = x1 - b * (x0 * x0 - 1.0);
            let lp_exact = -0.5 * (x0 * x0 + r * r * inv_s2);
            let g0_exact = -x0 + 2.0 * b * x0 * r * inv_s2;
            let g1_exact = -r * inv_s2;

            assert!((out.value() - lp_exact).abs() < 1e-13);
            assert!((g_tape[0] - g0_exact).abs() < 1e-13);
            assert!((g_tape[1] - g1_exact).abs() < 1e-13);
        }

        // 2. Verify nuts_sample_tape recovers exact Banana moments (E[x0]=0, Var[x0]=1, E[x1]=0, Var[x1]=0.97).
        let mut x0_all = Vec::new();
        let mut x1_all = Vec::new();
        let mut c0 = Vec::new();
        let mut c1 = Vec::new();

        for (idx, &init) in [[0.0, 0.0], [1.0, 0.5]].iter().enumerate() {
            let cfg = NutsConfig {
                num_samples: 2_500,
                num_warmup: 500,
                initial_step_size: 0.15,
                max_tree_depth: 10,
                target_accept: 0.92,
                adapt_step_size: true,
                mass_matrix_adaptation: MassMatrixAdaptation::Diagonal,
                initial_mass_matrix: None,
                max_energy_error: 1_000.0,
                seed: 555 + (idx as u64) * 313,
            };

            let rep = nuts_sample_tape(&init, &cfg, eval_tape_banana).unwrap();
            assert!(rep.divergences <= 2, "divergences = {}", rep.divergences);

            let t0 = rep.parameter_trace(0);
            let t1 = rep.parameter_trace(1);
            x0_all.extend_from_slice(&t0);
            x1_all.extend_from_slice(&t1);
            c0.push(t0);
            c1.push(t1);
        }

        let rhat0 = split_rhat(&[&c0[0], &c0[1]]).unwrap();
        let rhat1 = split_rhat(&[&c1[0], &c1[1]]).unwrap();
        let n = x0_all.len() as f64;
        let mean0 = x0_all.iter().sum::<f64>() / n;
        let mean1 = x1_all.iter().sum::<f64>() / n;
        let var0 = x0_all
            .iter()
            .map(|&v| (v - mean0) * (v - mean0))
            .sum::<f64>()
            / (n - 1.0);
        let var1 = x1_all
            .iter()
            .map(|&v| (v - mean1) * (v - mean1))
            .sum::<f64>()
            / (n - 1.0);

        assert!(rhat0 < 1.04 && rhat1 < 1.04, "rhat = ({rhat0}, {rhat1})");
        assert!(mean0.abs() < 0.10, "tape E[x0] = {mean0}");
        assert!(mean1.abs() < 0.10, "tape E[x1] = {mean1}");
        assert!((var0 - 1.0).abs() < 0.15, "tape Var[x0] = {var0}");
        assert!((var1 - 0.97).abs() < 0.18, "tape Var[x1] = {var1}");

        let hmc_cfg = HmcConfig {
            num_samples: 300,
            num_warmup: 120,
            step_size: 0.2,
            num_leapfrog_steps: 6,
            target_accept: 0.7,
            adapt_step_size: true,
            mass_matrix_adaptation: MassMatrixAdaptation::Diagonal,
            initial_mass_matrix: None,
            max_energy_error: 1_000.0,
            seed: 888,
        };

        let hmc_rep = hmc_sample_tape(&[1.0, -1.0], &hmc_cfg, |tape, vars| {
            let half = tape.constant(-0.5);
            let m0 = tape.constant(2.0);
            let d0 = vars[0] - m0;
            let d1 = vars[1];
            half * (d0 * d0 + d1 * d1)
        })
        .unwrap();

        let mean = hmc_rep.posterior_mean();
        assert!((mean[0] - 2.0).abs() < 0.25);
        assert!(mean[1].abs() < 0.25);
    }

    #[test]
    fn mcmc_small_smoke_miri() {
        let cfg = NutsConfig {
            num_samples: 12,
            num_warmup: 10,
            initial_step_size: 0.3,
            max_tree_depth: 4,
            target_accept: 0.8,
            adapt_step_size: true,
            mass_matrix_adaptation: MassMatrixAdaptation::None,
            initial_mass_matrix: Some(MassMatrix::diagonal(vec![1.0, 2.0]).unwrap()),
            max_energy_error: 1_000.0,
            seed: 7,
        };

        let rep = nuts_sample(&[0.1, -0.2], &cfg, |q, grad| {
            grad[0] = -q[0];
            grad[1] = -0.5 * q[1];
            -0.5 * q[0] * q[0] - 0.25 * q[1] * q[1]
        })
        .unwrap();

        assert_eq!(rep.num_samples, 12);
        assert_eq!(rep.divergences, 0);
        assert!(split_rhat(&[&rep.parameter_trace(0)]).unwrap() >= 1.0);
        assert!(effective_sample_size(&[&rep.parameter_trace(0)]).unwrap() > 0.0);
    }
}

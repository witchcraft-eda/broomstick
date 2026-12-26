//! Rare-event (`5σ–6σ`, $p \sim 10^{-9}$) failure-probability estimation engines
//! operating in standard normal $u$-space ($\mathbf{u} \sim \mathcal{N}(\mathbf{0}, I_d)$)
//! for limit-state functions $g(\mathbf{u})$ with failure region $g(\mathbf{u}) \le 0$:
//!
//! - **Importance Sampling** ([`importance_sampling`], [`adaptive_importance_sampling`])
//!   supporting single mean-shift and multi-center Gaussian mixture biasing,
//! - **Subset Simulation** ([`subset_simulation`], Au & Beck 2001) using
//!   dimension-independent component-wise Modified Metropolis–Hastings (MMA),
//! - **Line Sampling** ([`line_sampling`], Koutsourelakis et al. 2004) integrating
//!   analytically along an important failure direction $\boldsymbol{\alpha}$.
//!
//! Pure `#![no_std]` (`alloc`-backed) with `#![forbid(unsafe_code)]`.

use alloc::vec;
use alloc::vec::Vec;
use core::f64::consts::TAU;

use broomstick_core::special::{normal_cdf, normal_inv_cdf};
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};

use crate::StatsError;
use crate::qmc::{MAX_SOBOL_DIM, Sobol, splitmix64};

/// Summary returned by [`importance_sampling`], [`adaptive_importance_sampling`],
/// [`subset_simulation`], and [`line_sampling`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RareEventReport {
    /// Estimated failure probability $\hat{P}_f = P(g(\mathbf{u}) \le 0)$.
    pub failure_prob: f64,
    /// Estimated standard error of `failure_prob`.
    pub std_error: f64,
    /// Coefficient of variation `std_error / failure_prob` (`0.0` if `failure_prob == 0`).
    pub cov: f64,
    /// Approximate 95% confidence interval `(lower, upper)` clamped to `[0, 1]`.
    pub ci_95: (f64, f64),
    /// Equivalent one-sided normal reliability index $\beta = -\Phi^{-1}(\hat{P}_f)$.
    pub equivalent_sigma: f64,
    /// Total limit-state evaluations performed.
    pub evaluations: usize,
}

impl RareEventReport {
    fn from_estimate(failure_prob: f64, std_error: f64, evaluations: usize) -> Self {
        let p = failure_prob.clamp(0.0, 1.0);
        let se = std_error.max(0.0);
        let cov = if p > 0.0 { se / p } else { 0.0 };
        let z95 = 1.959_963_984_540_054;
        let lo = (p - z95 * se).max(0.0);
        let hi = (p + z95 * se).min(1.0);
        let equivalent_sigma = if p <= 0.0 {
            f64::INFINITY
        } else if p >= 1.0 {
            f64::NEG_INFINITY
        } else {
            -normal_inv_cdf(p)
        };

        Self {
            failure_prob: p,
            std_error: se,
            cov,
            ci_95: (lo, hi),
            equivalent_sigma,
            evaluations,
        }
    }
}

/// Deterministic Box–Muller PRNG state built on SplitMix64.
struct Rng {
    state: u64,
    spare: Option<f64>,
}

impl Rng {
    fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0xA076_1D64_78BD_642F,
            spare: None,
        }
    }

    #[inline]
    fn next_u01(&mut self) -> f64 {
        let bits = splitmix64(&mut self.state);
        // Open interval (0, 1) with 53 bits of uniform precision.
        (((bits >> 11) as f64) + 0.5) * (1.0 / ((1_u64 << 53) as f64))
    }

    #[inline]
    fn next_normal(&mut self) -> f64 {
        if let Some(z) = self.spare.take() {
            return z;
        }

        let u1 = self.next_u01().max(1e-300);
        let u2 = self.next_u01();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = TAU * u2;

        self.spare = Some(r * theta.sin());
        r * theta.cos()
    }
}

// ============================================================================
// 1. Importance Sampling (Single Shift, Mixture of Gaussians, & Adaptive)
// ============================================================================

/// Options controlling [`importance_sampling`] and [`adaptive_importance_sampling`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImportanceSamplingOptions {
    /// Number of importance-sampled points (default `2048`).
    pub samples: usize,
    /// Isotropic standard deviation $\sigma_b > 0$ of each biasing Gaussian (default `1.0`).
    pub proposal_scale: f64,
    /// Number of adaptive mean-shift refinement rounds for [`adaptive_importance_sampling`] (default `3`).
    pub adaptive_rounds: usize,
    /// Deterministic PRNG seed (default `0x517C_C1B7_2722_0A95`).
    pub seed: u64,
}

impl Default for ImportanceSamplingOptions {
    fn default() -> Self {
        Self {
            samples: 2048,
            proposal_scale: 1.0,
            adaptive_rounds: 3,
            seed: 0x517C_C1B7_2722_0A95,
        }
    }
}

impl ImportanceSamplingOptions {
    /// Set sample count.
    #[must_use]
    pub const fn with_samples(mut self, samples: usize) -> Self {
        self.samples = samples;
        self
    }

    /// Set proposal Gaussian standard deviation $\sigma_b > 0$.
    #[must_use]
    pub const fn with_proposal_scale(mut self, proposal_scale: f64) -> Self {
        self.proposal_scale = proposal_scale;
        self
    }

    /// Set number of adaptive rounds.
    #[must_use]
    pub const fn with_adaptive_rounds(mut self, rounds: usize) -> Self {
        self.adaptive_rounds = rounds;
        self
    }

    /// Set deterministic seed.
    #[must_use]
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }
}

/// Evaluate exact log-likelihood ratio $\ln(\phi(\mathbf{u}) / q(\mathbf{u}))$
/// where $q$ is the equal-weighted Gaussian mixture $\frac{1}{M}\sum_m \mathcal{N}(\boldsymbol{\mu}_m, \sigma_b^2 I_d)$.
fn log_mixture_weight(u: &[f64], centers: &[&[f64]], scale: f64) -> f64 {
    let d = u.len() as f64;
    let inv_var = 1.0 / (scale * scale);
    let log_norm = -d * scale.ln();
    let u_norm_sq: f64 = u.iter().map(|&x| x * x).sum();
    let log_target = -0.5 * u_norm_sq;

    let mut max_exp = f64::NEG_INFINITY;
    let mut exps = Vec::with_capacity(centers.len());

    for &c in centers {
        let mut sq = 0.0_f64;

        for (&ui, &ci) in u.iter().zip(c.iter()) {
            let diff = ui - ci;
            sq += diff * diff;
        }

        let e = log_norm - 0.5 * inv_var * sq;

        if e > max_exp {
            max_exp = e;
        }

        exps.push(e);
    }

    let sum_exp: f64 = exps.iter().map(|&e| (e - max_exp).exp()).sum();
    let log_q = max_exp + sum_exp.ln() - (centers.len() as f64).ln();

    log_target - log_q
}

/// Estimate $P(g(\mathbf{u}) \le 0)$ for $\mathbf{u} \sim \mathcal{N}(\mathbf{0}, I_d)$
/// using Importance Sampling with an equal-weighted Gaussian mixture centered at
/// `centers` (typically one or more Most Probable Failure Points / design points).
///
/// # Errors
///
/// Rejects `dim == 0`, empty `centers`, mismatched center lengths, invalid
/// options (`samples < 2` or `proposal_scale <= 0`), or non-finite inputs.
pub fn importance_sampling(
    dim: usize,
    centers: &[&[f64]],
    options: ImportanceSamplingOptions,
    mut limit_state: impl FnMut(&[f64]) -> f64,
) -> Result<RareEventReport, StatsError> {
    if dim == 0 {
        return Err(StatsError::InvalidDimension {
            requested: 0,
            max: usize::MAX,
        });
    }

    if centers.is_empty() {
        return Err(StatsError::InvalidParameter);
    }

    if options.samples < 2 {
        return Err(StatsError::InvalidSampleCount);
    }

    if !options.proposal_scale.is_finite() || options.proposal_scale <= 0.0 {
        return Err(StatsError::InvalidParameter);
    }

    for &c in centers {
        if c.len() != dim {
            return Err(StatsError::LengthMismatch {
                expected: dim,
                actual: c.len(),
            });
        }

        if !c.iter().all(|v| v.is_finite()) {
            return Err(StatsError::InvalidParameter);
        }
    }

    let mut rng = Rng::new(options.seed);
    let mut u = vec![0.0_f64; dim];
    let m = centers.len();
    let mut sum_w = 0.0_f64;
    let mut sum_w2 = 0.0_f64;

    for i in 0..options.samples {
        let comp = i % m;
        let center = centers[comp];

        for j in 0..dim {
            u[j] = center[j] + options.proposal_scale * rng.next_normal();
        }

        let g = limit_state(&u);

        if g <= 0.0 {
            let w = log_mixture_weight(&u, centers, options.proposal_scale).exp();

            if w.is_finite() {
                sum_w += w;
                sum_w2 += w * w;
            }
        }
    }

    let n = options.samples as f64;
    let mean = sum_w / n;
    let var = ((sum_w2 / n) - mean * mean).max(0.0) / (n - 1.0);

    Ok(RareEventReport::from_estimate(
        mean,
        var.sqrt(),
        options.samples,
    ))
}

/// Adaptive mean-shift Importance Sampling that refines an initial biasing mean
/// `initial_center` toward the importance-weighted failure centroid over
/// `options.adaptive_rounds` stages before producing the final unbiased estimate.
///
/// # Errors
///
/// Rejects invalid dimensions, options, or non-finite initial centers.
pub fn adaptive_importance_sampling(
    dim: usize,
    initial_center: &[f64],
    options: ImportanceSamplingOptions,
    mut limit_state: impl FnMut(&[f64]) -> f64,
) -> Result<(Vec<f64>, RareEventReport), StatsError> {
    if dim == 0 {
        return Err(StatsError::InvalidDimension {
            requested: 0,
            max: usize::MAX,
        });
    }

    if initial_center.len() != dim {
        return Err(StatsError::LengthMismatch {
            expected: dim,
            actual: initial_center.len(),
        });
    }

    if !initial_center.iter().all(|v| v.is_finite())
        || !options.proposal_scale.is_finite()
        || options.proposal_scale <= 0.0
    {
        return Err(StatsError::InvalidParameter);
    }

    if options.samples < 2 || options.adaptive_rounds == 0 {
        return Err(StatsError::InvalidSampleCount);
    }

    let mut center = initial_center.to_vec();
    let mut rng = Rng::new(options.seed);
    let mut u = vec![0.0_f64; dim];
    let mut total_evals = 0_usize;

    let pilot_n = (options.samples / 2).max(64);

    // Adaptation rounds: shift center toward importance-weighted failure centroid
    // (or best-g elite subset if no failures observed yet).
    for _ in 0..options.adaptive_rounds.saturating_sub(1) {
        let mut weighted_pos = vec![0.0_f64; dim];
        let mut total_w = 0.0_f64;
        let mut best_g = f64::INFINITY;
        let mut best_u = center.clone();
        let c_slice = [center.as_slice()];

        for _ in 0..pilot_n {
            for j in 0..dim {
                u[j] = center[j] + options.proposal_scale * rng.next_normal();
            }

            let g = limit_state(&u);
            total_evals += 1;

            if g < best_g {
                best_g = g;
                best_u.copy_from_slice(&u);
            }

            if g <= 0.0 {
                let w = log_mixture_weight(&u, &c_slice, options.proposal_scale).exp();

                if w.is_finite() && w > 0.0 {
                    total_w += w;

                    for j in 0..dim {
                        weighted_pos[j] += w * u[j];
                    }
                }
            }
        }

        if total_w > 0.0 {
            for j in 0..dim {
                center[j] = weighted_pos[j] / total_w;
            }
        } else if best_g.is_finite() {
            center.copy_from_slice(&best_u);
        }
    }

    // Final unbiased importance sampling evaluation at the adapted center.
    let c_slice = [center.as_slice()];
    let mut final_opts = options;
    final_opts.seed = splitmix64(&mut rng.state);

    let mut report = importance_sampling(dim, &c_slice, final_opts, limit_state)?;
    report.evaluations += total_evals;

    Ok((center, report))
}

// ============================================================================
// 2. Subset Simulation (Au & Beck 2001) — Component-Wise Modified M-H (MMA)
// ============================================================================

/// Options controlling [`subset_simulation`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SubsetOptions {
    /// Samples per conditional level (default `2000`; must be divisible by `round(1/p0)`).
    pub samples_per_level: usize,
    /// Conditional level probability $p_0 \in (0, 0.5]$ (default `0.1`).
    pub level_prob: f64,
    /// Maximum number of conditional levels (default `16`, reaching down to $p_0^{16} = 10^{-16}$).
    pub max_levels: usize,
    /// Proposal standard deviation $\sigma_p > 0$ for component-wise MMA random walk (default `1.0`).
    pub proposal_std: f64,
    /// Deterministic PRNG seed (default `0x9E37_79B9_7F4A_7C15`).
    pub seed: u64,
}

impl Default for SubsetOptions {
    fn default() -> Self {
        Self {
            samples_per_level: 2000,
            level_prob: 0.1,
            max_levels: 16,
            proposal_std: 1.0,
            seed: 0x9E37_79B9_7F4A_7C15,
        }
    }
}

impl SubsetOptions {
    /// Set sample count per conditional level.
    #[must_use]
    pub const fn with_samples_per_level(mut self, samples: usize) -> Self {
        self.samples_per_level = samples;
        self
    }

    /// Set conditional level probability $p_0 \in (0, 0.5]$.
    #[must_use]
    pub const fn with_level_prob(mut self, level_prob: f64) -> Self {
        self.level_prob = level_prob;
        self
    }

    /// Set maximum conditional levels.
    #[must_use]
    pub const fn with_max_levels(mut self, max_levels: usize) -> Self {
        self.max_levels = max_levels;
        self
    }

    /// Set proposal standard deviation for component-wise Modified Metropolis–Hastings.
    #[must_use]
    pub const fn with_proposal_std(mut self, proposal_std: f64) -> Self {
        self.proposal_std = proposal_std;
        self
    }

    /// Set deterministic seed.
    #[must_use]
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }
}

/// Estimate rare-event failure probability $P(g(\mathbf{u}) \le 0)$ in arbitrary
/// dimension `dim` via Subset Simulation (Au & Beck, 2001) using component-wise
/// Modified Metropolis–Hastings (MMA) level splitting.
///
/// Reaches `6σ` ($p \sim 10^{-9}$) in $\sim 10 \times N_{\text{level}}$ evaluations
/// without requiring prior knowledge of the failure design point or gradient.
///
/// # Errors
///
/// Rejects `dim == 0` or invalid [`SubsetOptions`].
pub fn subset_simulation(
    dim: usize,
    options: SubsetOptions,
    mut limit_state: impl FnMut(&[f64]) -> f64,
) -> Result<RareEventReport, StatsError> {
    if dim == 0 {
        return Err(StatsError::InvalidDimension {
            requested: 0,
            max: usize::MAX,
        });
    }

    if options.samples_per_level < 20
        || options.max_levels == 0
        || !options.level_prob.is_finite()
        || options.level_prob <= 0.0
        || options.level_prob > 0.5
        || !options.proposal_std.is_finite()
        || options.proposal_std <= 0.0
    {
        return Err(StatsError::InvalidParameter);
    }

    let n_seeds = ((options.samples_per_level as f64) * options.level_prob).round() as usize;

    if n_seeds == 0 || n_seeds >= options.samples_per_level {
        return Err(StatsError::InvalidParameter);
    }

    let n = options.samples_per_level;
    let chain_len = n / n_seeds;
    let n_actual = n_seeds * chain_len;

    let mut rng = Rng::new(options.seed);
    let mut samples = vec![0.0_f64; n_actual * dim];
    let mut responses = vec![0.0_f64; n_actual];
    let mut evaluations = 0_usize;

    // Level 0: crude Monte Carlo samples in standard normal space.
    for i in 0..n_actual {
        let row = &mut samples[i * dim..(i + 1) * dim];

        for slot in row.iter_mut() {
            *slot = rng.next_normal();
        }

        responses[i] = limit_state(row);
        evaluations += 1;
    }

    let mut order: Vec<usize> = (0..n_actual).collect();
    order.sort_by(|&a, &b| responses[a].total_cmp(&responses[b]));

    let fail_count = responses.iter().filter(|&&y| y <= 0.0).count();

    if fail_count >= n_seeds || options.max_levels == 1 {
        let pf = (fail_count as f64) / (n_actual as f64);
        let se = (pf * (1.0 - pf) / (n_actual as f64)).sqrt();
        return Ok(RareEventReport::from_estimate(pf, se, evaluations));
    }

    let mut log_pf = ((n_seeds as f64) / (n_actual as f64)).ln();
    let p0_eff = (n_seeds as f64) / (n_actual as f64);
    let mut cov_sq_sum = (1.0 - p0_eff) / (p0_eff * (n_actual as f64));
    let mut threshold = f64::midpoint(responses[order[n_seeds - 1]], responses[order[n_seeds]]);

    // Extract initial seed states for level 1.
    let mut seeds = vec![0.0_f64; n_seeds * dim];
    let mut seed_vals = vec![0.0_f64; n_seeds];

    for s in 0..n_seeds {
        let idx = order[s];
        seeds[s * dim..(s + 1) * dim].copy_from_slice(&samples[idx * dim..(idx + 1) * dim]);
        seed_vals[s] = responses[idx];
    }

    let mut cand = vec![0.0_f64; dim];

    for _level in 1..options.max_levels {
        // Generate n_seeds chains of length chain_len via component-wise MMA.
        for s in 0..n_seeds {
            let mut cur_val = seed_vals[s];
            let base = s * chain_len;

            // Chain state 0 is the seed itself (no extra limit-state evaluation needed!).
            samples[base * dim..(base + 1) * dim].copy_from_slice(&seeds[s * dim..(s + 1) * dim]);
            responses[base] = cur_val;

            for step in 1..chain_len {
                let prev_idx = base + step - 1;
                let cur_idx = base + step;

                // Component-wise independent 1D Metropolis–Hastings proposals against N(0, 1).
                for j in 0..dim {
                    let xj = samples[prev_idx * dim + j];
                    let prop = xj + options.proposal_std * rng.next_normal();
                    let log_acc = 0.5 * (xj * xj - prop * prop);

                    if log_acc >= 0.0 || rng.next_u01().ln() < log_acc {
                        cand[j] = prop;
                    } else {
                        cand[j] = xj;
                    }
                }

                let y_cand = limit_state(&cand);
                evaluations += 1;

                if y_cand <= threshold {
                    samples[cur_idx * dim..(cur_idx + 1) * dim].copy_from_slice(&cand);
                    responses[cur_idx] = y_cand;
                    cur_val = y_cand;
                } else {
                    let prev_start = prev_idx * dim;
                    let cur_start = cur_idx * dim;

                    for j in 0..dim {
                        samples[cur_start + j] = samples[prev_start + j];
                    }

                    responses[cur_idx] = cur_val;
                }
            }
        }

        // Check how many samples at this conditional level lie in the true failure domain g <= 0.
        let level_fails = responses.iter().filter(|&&y| y <= 0.0).count();

        if level_fails >= n_seeds {
            let p_last = (level_fails as f64) / (n_actual as f64);
            let gamma = estimate_chain_gamma(&responses, n_seeds, chain_len, 0.0, p_last);
            log_pf += p_last.ln();
            cov_sq_sum += ((1.0 - p_last) / (p_last * (n_actual as f64))) * (1.0 + gamma);

            let pf = log_pf.exp();
            let se = pf * cov_sq_sum.sqrt();
            return Ok(RareEventReport::from_estimate(pf, se, evaluations));
        }

        order.clear();
        order.extend(0..n_actual);
        order.sort_by(|&a, &b| responses[a].total_cmp(&responses[b]));

        let next_threshold =
            f64::midpoint(responses[order[n_seeds - 1]], responses[order[n_seeds]]);

        if next_threshold <= 0.0 {
            let p_last = (level_fails as f64) / (n_actual as f64);

            if p_last == 0.0 {
                return Ok(RareEventReport::from_estimate(0.0, 0.0, evaluations));
            }

            let gamma = estimate_chain_gamma(&responses, n_seeds, chain_len, 0.0, p_last);
            log_pf += p_last.ln();
            cov_sq_sum += ((1.0 - p_last) / (p_last * (n_actual as f64))) * (1.0 + gamma);

            let pf = log_pf.exp();
            let se = pf * cov_sq_sum.sqrt();
            return Ok(RareEventReport::from_estimate(pf, se, evaluations));
        }

        let gamma = estimate_chain_gamma(&responses, n_seeds, chain_len, next_threshold, p0_eff);
        log_pf += p0_eff.ln();
        cov_sq_sum += ((1.0 - p0_eff) / (p0_eff * (n_actual as f64))) * (1.0 + gamma);
        threshold = next_threshold;

        for s in 0..n_seeds {
            let idx = order[s];
            seeds[s * dim..(s + 1) * dim].copy_from_slice(&samples[idx * dim..(idx + 1) * dim]);
            seed_vals[s] = responses[idx];
        }
    }

    // Reached max_levels without crossing zero: report final level fraction.
    let final_fails = responses.iter().filter(|&&y| y <= 0.0).count();

    if final_fails == 0 {
        return Ok(RareEventReport::from_estimate(0.0, 0.0, evaluations));
    }

    let p_last = (final_fails as f64) / (n_actual as f64);
    log_pf += p_last.ln();
    cov_sq_sum += (1.0 - p_last) / (p_last * (n_actual as f64));

    let pf = log_pf.exp();
    let se = pf * cov_sq_sum.sqrt();
    Ok(RareEventReport::from_estimate(pf, se, evaluations))
}

/// Au & Beck (2001) Eq. (27) lag-autocorrelation variance inflation factor $\gamma \ge 0$
/// across MCMC chains of length `chain_len`.
fn estimate_chain_gamma(
    responses: &[f64],
    n_chains: usize,
    chain_len: usize,
    threshold: f64,
    p_hat: f64,
) -> f64 {
    if chain_len <= 1 || p_hat <= 0.0 || p_hat >= 1.0 {
        return 0.0;
    }

    let var0 = p_hat * (1.0 - p_hat);
    let mut gamma = 0.0_f64;

    for lag in 1..chain_len {
        let mut cov_sum = 0.0_f64;
        let pairs = n_chains * (chain_len - lag);

        for c in 0..n_chains {
            let base = c * chain_len;

            for k in 0..(chain_len - lag) {
                let i1 = if responses[base + k] <= threshold {
                    1.0
                } else {
                    0.0
                };
                let i2 = if responses[base + k + lag] <= threshold {
                    1.0
                } else {
                    0.0
                };
                cov_sum += i1 * i2;
            }
        }

        let r_lag = (cov_sum / (pairs as f64)) - p_hat * p_hat;
        let rho_lag = (r_lag / var0).clamp(-1.0, 1.0);
        let weight = 1.0 - (lag as f64) / (chain_len as f64);
        gamma += 2.0 * weight * rho_lag;
    }

    gamma.max(0.0)
}

// ============================================================================
// 3. Line Sampling (Koutsourelakis, Pradlwarter & Schuëller 2004)
// ============================================================================

/// Options controlling [`line_sampling`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LineSamplingOptions {
    /// Number of parallel lines sampled orthogonal to `direction` (default `256`).
    pub num_lines: usize,
    /// Maximum search distance $|c|$ along each line in standard deviations (default `12.0`).
    pub max_distance: f64,
    /// Root-bracketing tolerance along each 1D line (default `1e-5`).
    pub root_tol: f64,
    /// Use Owen-scrambled Sobol QMC points when `dim <= 1024` (default `true`).
    pub use_qmc: bool,
    /// Deterministic seed (default `0xD6E8_FEB8_6659_FD93`).
    pub seed: u64,
}

impl Default for LineSamplingOptions {
    fn default() -> Self {
        Self {
            num_lines: 256,
            max_distance: 12.0,
            root_tol: 1e-5,
            use_qmc: true,
            seed: 0xD6E8_FEB8_6659_FD93,
        }
    }
}

impl LineSamplingOptions {
    /// Set number of sampled lines.
    #[must_use]
    pub const fn with_num_lines(mut self, num_lines: usize) -> Self {
        self.num_lines = num_lines;
        self
    }

    /// Set maximum search distance along each line (in $\sigma$).
    #[must_use]
    pub const fn with_max_distance(mut self, max_distance: f64) -> Self {
        self.max_distance = max_distance;
        self
    }

    /// Set 1D boundary root tolerance.
    #[must_use]
    pub const fn with_root_tol(mut self, root_tol: f64) -> Self {
        self.root_tol = root_tol;
        self
    }

    /// Toggle QMC Sobol vs pseudo-random hyperplane sampling.
    #[must_use]
    pub const fn with_qmc(mut self, use_qmc: bool) -> Self {
        self.use_qmc = use_qmc;
        self
    }

    /// Set deterministic seed.
    #[must_use]
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }
}

/// Estimate $P(g(\mathbf{u}) \le 0)$ via Line Sampling along important failure
/// direction `direction` (need not be pre-normalized; must be nonzero and point
/// toward the failure region $g \le 0$).
///
/// Integrates analytically along each 1D line $\mathbf{u}^\perp + c \boldsymbol{\alpha}$
/// via $\Phi(-c^*)$, reaching `6σ–10σ` ($p \in [10^{-23}, 10^{-9}]$) with minimal
/// variance and only hundreds to thousands of limit-state evaluations.
///
/// # Errors
///
/// Rejects `dim == 0`, zero/non-finite `direction`, or invalid [`LineSamplingOptions`].
pub fn line_sampling(
    direction: &[f64],
    options: LineSamplingOptions,
    mut limit_state: impl FnMut(&[f64]) -> f64,
) -> Result<RareEventReport, StatsError> {
    let dim = direction.len();

    if dim == 0 {
        return Err(StatsError::InvalidDimension {
            requested: 0,
            max: usize::MAX,
        });
    }

    if options.num_lines < 2
        || !options.max_distance.is_finite()
        || options.max_distance <= 0.0
        || !options.root_tol.is_finite()
        || options.root_tol <= 0.0
    {
        return Err(StatsError::InvalidParameter);
    }

    let mut norm_sq = 0.0_f64;

    for &v in direction {
        if !v.is_finite() {
            return Err(StatsError::InvalidParameter);
        }

        norm_sq += v * v;
    }

    let norm = norm_sq.sqrt();

    if norm <= 0.0 || !norm.is_finite() {
        return Err(StatsError::InvalidParameter);
    }

    let alpha: Vec<f64> = direction.iter().map(|&v| v / norm).collect();

    let mut rng = Rng::new(options.seed);
    let mut sobol = if options.use_qmc && dim <= MAX_SOBOL_DIM {
        Some(Sobol::with_scramble(dim, options.seed)?)
    } else {
        None
    };

    let mut u_raw = vec![0.0_f64; dim];
    let mut u_perp = vec![0.0_f64; dim];
    let mut probe = vec![0.0_f64; dim];
    let mut line_probs = Vec::with_capacity(options.num_lines);
    let mut evaluations = 0_usize;

    for _ in 0..options.num_lines {
        if let Some(ref mut sob) = sobol {
            sob.next_into(&mut u_raw)?;

            for slot in &mut u_raw {
                *slot = normal_inv_cdf(slot.clamp(1e-15, 1.0 - 1e-15));
            }
        } else {
            for slot in &mut u_raw {
                *slot = rng.next_normal();
            }
        }

        // Project onto the hyperplane orthogonal to alpha: u_perp = u_raw - (u_raw · alpha) alpha.
        let dot: f64 = u_raw.iter().zip(alpha.iter()).map(|(&a, &b)| a * b).sum();

        for j in 0..dim {
            u_perp[j] = u_raw[j] - dot * alpha[j];
        }

        let mut eval_c = |c: f64| -> f64 {
            for j in 0..dim {
                probe[j] = u_perp[j] + c * alpha[j];
            }

            evaluations += 1;
            limit_state(&probe)
        };

        let g0 = eval_c(0.0);
        let mut bracket: Option<(f64, f64, f64, f64)> = None;

        if g0 > 0.0 {
            // Safe at c = 0: step outward in +alpha direction to find failure g <= 0.
            let mut prev_c = 0.0_f64;
            let mut prev_g = g0;
            let mut step = 1.0_f64;

            while prev_c < options.max_distance {
                let next_c = (prev_c + step).min(options.max_distance);
                let next_g = eval_c(next_c);

                if next_g <= 0.0 {
                    bracket = Some((prev_c, prev_g, next_c, next_g));
                    break;
                }

                prev_c = next_c;
                prev_g = next_g;
                step = (step * 1.5).min(2.5);
            }

            let Some((mut lo, mut g_lo, mut hi, mut g_hi)) = bracket else {
                line_probs.push(0.0);
                continue;
            };

            let c_star = refine_line_root(
                &mut eval_c,
                &mut lo,
                &mut g_lo,
                &mut hi,
                &mut g_hi,
                options.root_tol,
            );
            line_probs.push(normal_cdf(-c_star));
        } else {
            // Already failing at c = 0: step in -alpha direction to find safe boundary g > 0.
            let mut prev_c = 0.0_f64;
            let mut prev_g = g0;
            let mut step = 1.0_f64;

            while prev_c > -options.max_distance {
                let next_c = (prev_c - step).max(-options.max_distance);
                let next_g = eval_c(next_c);

                if next_g > 0.0 {
                    bracket = Some((next_c, next_g, prev_c, prev_g));
                    break;
                }

                prev_c = next_c;
                prev_g = next_g;
                step = (step * 1.5).min(2.5);
            }

            let Some((mut lo, mut g_lo, mut hi, mut g_hi)) = bracket else {
                line_probs.push(1.0);
                continue;
            };

            let c_star = refine_line_root(
                &mut eval_c,
                &mut lo,
                &mut g_lo,
                &mut hi,
                &mut g_hi,
                options.root_tol,
            );
            line_probs.push(normal_cdf(-c_star));
        }
    }

    let n = line_probs.len() as f64;
    let mean = line_probs.iter().sum::<f64>() / n;
    let var = line_probs
        .iter()
        .map(|&p| {
            let d = p - mean;
            d * d
        })
        .sum::<f64>()
        / (n - 1.0);

    Ok(RareEventReport::from_estimate(
        mean,
        (var / n).sqrt(),
        evaluations,
    ))
}

/// Safeguarded secant-bisection solver finding `c*` in `[lo, hi]` where `g(lo) > 0 >= g(hi)`.
fn refine_line_root(
    eval_c: &mut impl FnMut(f64) -> f64,
    lo: &mut f64,
    g_lo: &mut f64,
    hi: &mut f64,
    g_hi: &mut f64,
    tol: f64,
) -> f64 {
    for iter in 0..48 {
        if *g_hi == 0.0 {
            return *hi;
        }

        if (*hi - *lo).abs() <= tol {
            break;
        }

        // Alternate safeguarded secant with bisection for guaranteed rapid convergence.
        let mid = if iter % 2 == 0 && (*g_lo - *g_hi).abs() > 1e-15 {
            let sec = *lo + (*g_lo / (*g_lo - *g_hi)) * (*hi - *lo);
            let pad = 0.05 * (*hi - *lo);

            if sec > *lo + pad && sec < *hi - pad {
                sec
            } else {
                lo.midpoint(*hi)
            }
        } else {
            lo.midpoint(*hi)
        };

        let g_mid = eval_c(mid);

        if g_mid == 0.0 {
            return mid;
        } else if g_mid > 0.0 {
            *lo = mid;
            *g_lo = g_mid;
        } else {
            *hi = mid;
            *g_hi = g_mid;
        }
    }

    lo.midpoint(*hi)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn six_sigma_half_space_benchmark_matches_exact_normal_cdf() {
        // Exact 10-D half-space failure at beta = 6.0: g(u) = 6.0 - (1/sqrt(10)) * sum(u_i) <= 0.
        // True P_f = Phi(-6.0) ≈ 9.86587645037698e-10 (~1e-9, impossible for crude MC!).
        let d = 10_usize;
        let inv_sqrt_d = 1.0 / (d as f64).sqrt();
        let beta = 6.0_f64;
        let exact_pf = normal_cdf(-beta);
        let mpp = vec![beta * inv_sqrt_d; d];

        let g = |u: &[f64]| beta - inv_sqrt_d * u.iter().sum::<f64>();

        // 1. Importance Sampling centered at MPP: < 10% error in just 4096 evals!
        let is_rep = importance_sampling(
            d,
            &[mpp.as_slice()],
            ImportanceSamplingOptions::default().with_samples(4096),
            g,
        )
        .unwrap();

        assert!(
            (is_rep.failure_prob - exact_pf).abs() / exact_pf < 0.12,
            "IS 6-sigma: got {:e}, exact {:e}",
            is_rep.failure_prob,
            exact_pf
        );
        assert!((is_rep.equivalent_sigma - 6.0).abs() < 0.05);

        // 2. Adaptive Importance Sampling starting far from MPP (at 3.5 sigma) discovers MPP!
        let seed_center = vec![3.5 * inv_sqrt_d; d];
        let (_adapted, ais_rep) = adaptive_importance_sampling(
            d,
            &seed_center,
            ImportanceSamplingOptions::default()
                .with_samples(4096)
                .with_adaptive_rounds(3),
            g,
        )
        .unwrap();

        assert!(
            (ais_rep.failure_prob - exact_pf).abs() / exact_pf < 0.15,
            "AIS 6-sigma: got {:e}, exact {:e}",
            ais_rep.failure_prob,
            exact_pf
        );

        // 3. Subset Simulation (no prior direction or MPP!) reaches 6-sigma in ~20,000 evals!
        let ss_rep = subset_simulation(
            d,
            SubsetOptions::default()
                .with_samples_per_level(2500)
                .with_level_prob(0.1),
            g,
        )
        .unwrap();

        assert!(
            ss_rep.failure_prob > 0.3 * exact_pf && ss_rep.failure_prob < 3.0 * exact_pf,
            "SubsetSim 6-sigma: got {:e}, exact {:e}",
            ss_rep.failure_prob,
            exact_pf
        );
        assert!((ss_rep.equivalent_sigma - 6.0).abs() < 0.25);

        // 4. Line Sampling along unit direction matches exact 6-sigma to < 1e-4 relative error!
        let ls_rep =
            line_sampling(&mpp, LineSamplingOptions::default().with_num_lines(64), g).unwrap();

        assert!(
            (ls_rep.failure_prob - exact_pf).abs() / exact_pf < 1e-4,
            "LineSampling 6-sigma: got {:e}, exact {:e}",
            ls_rep.failure_prob,
            exact_pf
        );
    }

    #[test]
    fn nonlinear_sphere_and_bimodal_rare_event_benchmarks() {
        // Nonlinear curved 4D limit state: g(u) = 5.5 - u_0 - 0.03 * (u_1^2 + u_2^2 + u_3^2).
        // Compare Importance Sampling vs Line Sampling against exact 1D quadrature truth!
        let g_nl = |u: &[f64]| 5.5 - u[0] - 0.03 * (u[1] * u[1] + u[2] * u[2] + u[3] * u[3]);

        let ls = line_sampling(
            &[1.0, 0.0, 0.0, 0.0],
            LineSamplingOptions::default().with_num_lines(512),
            g_nl,
        )
        .unwrap();

        let is = importance_sampling(
            4,
            &[&[5.4, 0.0, 0.0, 0.0]],
            ImportanceSamplingOptions::default()
                .with_samples(8192)
                .with_proposal_scale(1.15),
            g_nl,
        )
        .unwrap();

        // Exact analytic value E_{S~chi2(3)}[Phi(-(5.5 - 0.03 S))] ≈ 3.492064449095e-8.
        let exact_nl = 3.492_064_449_095e-8_f64;

        assert!(
            (ls.failure_prob - exact_nl).abs() / exact_nl < 0.05,
            "Nonlinear 5.4-sigma LS={:e} vs exact={:e}",
            ls.failure_prob,
            exact_nl
        );
        assert!(
            (is.failure_prob - exact_nl).abs() / exact_nl < 0.12,
            "Nonlinear 5.4-sigma IS={:e} vs exact={:e}",
            is.failure_prob,
            exact_nl
        );

        // Bimodal mixture IS: fail if |u_0| >= 5.0 (exact P_f = 2 * Phi(-5.0)).
        let exact_bi = 2.0 * normal_cdf(-5.0);
        let bi_is = importance_sampling(
            3,
            &[&[5.0, 0.0, 0.0], &[-5.0, 0.0, 0.0]],
            ImportanceSamplingOptions::default().with_samples(4096),
            |u| 5.0 - u[0].abs(),
        )
        .unwrap();

        assert!(
            (bi_is.failure_prob - exact_bi).abs() / exact_bi < 0.12,
            "Bimodal IS: got {:e}, exact {:e}",
            bi_is.failure_prob,
            exact_bi
        );
    }
}

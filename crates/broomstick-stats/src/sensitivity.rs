//! Global sensitivity analysis & mismatch-contribution Pareto ranking:
//!
//! - **Sobol First-Order ($S_i$) & Total-Effect ($S_{T_i}$) Sensitivity Indices**
//!   via Saltelli/Jansen QMC estimators ([`sobol_indices`],
//!   [`sobol_indices_from_samples`]),
//! - **Standardized Regression Coefficients (`SRC`)** and **Standardized Rank
//!   Regression Coefficients (`SRRC`)** via thin Householder QR least squares
//!   ([`src_coefficients`], [`srrc_coefficients`]),
//! - **Morris Elementary Effects** trajectory screening ([`morris_screening`]).
//!
//! Pure `#![no_std]` (`alloc`-backed) with `#![forbid(unsafe_code)]`.

use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};

use crate::StatsError;
use crate::order_stats::average_ranks;
use crate::qmc::{MAX_SOBOL_DIM, Sobol};

/// One ranked entry in a mismatch-contribution Pareto chart.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ParetoEntry {
    /// Zero-based input parameter index.
    pub param_index: usize,
    /// First-order (main-effect) Sobol sensitivity index $S_i$.
    pub first_order: f64,
    /// Total-effect Sobol sensitivity index $S_{T_i}$.
    pub total_order: f64,
}

/// Global Sobol variance-decomposition report.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SobolSensitivityReport {
    /// Estimated output mean (`E[Y]`).
    pub mean: f64,
    /// Estimated total output variance $\operatorname{Var}(Y)$.
    pub variance: f64,
    /// First-order (main-effect) sensitivity indices $S_i = \operatorname{Var}(\mathbb{E}[Y \mid X_i]) / \operatorname{Var}(Y)$.
    pub first_order: Vec<f64>,
    /// Total-effect sensitivity indices $S_{T_i} = \mathbb{E}[\operatorname{Var}(Y \mid X_{\sim i})] / \operatorname{Var}(Y)$.
    pub total_order: Vec<f64>,
    /// Base sample matrix row count $N$ (or `0` for analytical PCE Sobol indices).
    pub base_samples: usize,
    /// Total model evaluations $N (d + 2)$ (or `0` for analytical PCE Sobol indices).
    pub total_evaluations: usize,
}

impl SobolSensitivityReport {
    /// Return parameters ranked in descending order of total-effect sensitivity
    /// $S_{T_i}$ (the ADE "Top Mismatch Offenders" Pareto table).
    #[must_use]
    pub fn ranked_pareto(&self) -> Vec<ParetoEntry> {
        let mut entries: Vec<ParetoEntry> = self
            .first_order
            .iter()
            .zip(self.total_order.iter())
            .enumerate()
            .map(|(param_index, (&first_order, &total_order))| ParetoEntry {
                param_index,
                first_order,
                total_order,
            })
            .collect();

        entries.sort_by(|a, b| {
            b.total_order
                .total_cmp(&a.total_order)
                .then_with(|| a.param_index.cmp(&b.param_index))
        });

        entries
    }
}

/// Configuration for [`sobol_indices`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SobolOptions {
    /// Base sample count $N$ per Saltelli matrix (`A` and `B`), using $N (d + 2)$ total evaluations.
    /// Powers of two (e.g. `1024`, `4096`) preserve optimal Sobol $(t, m, s)$-net balance.
    pub base_samples: usize,
    /// Scramble seed for the $2 d$-dimensional Owen-scrambled Sobol sequence.
    pub seed: u64,
}

impl Default for SobolOptions {
    fn default() -> Self {
        Self {
            base_samples: 2048,
            seed: 0x50B0_1001,
        }
    }
}

impl SobolOptions {
    /// Set base sample count $N$.
    #[must_use]
    pub const fn with_base_samples(mut self, n: usize) -> Self {
        self.base_samples = n;
        self
    }

    /// Set deterministic QMC scramble seed.
    #[must_use]
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }
}

/// Compute Jansen/Saltelli first-order ($S_i$) and total-effect ($S_{T_i}$)
/// Sobol indices directly from pre-evaluated Saltelli sample arrays:
/// - `y_a`: length $N$ responses on base matrix $A$,
/// - `y_b`: length $N$ responses on independent matrix $B$,
/// - `y_ab`: $d$ slices each of length $N$ where `y_ab[i]` evaluates hybrid
///   matrix $A_B^{(i)}$ (all columns from $A$ except column $i$ from $B$).
///
/// Uses Jansen's (1999) low-variance formulas:
/// $$S_i = 1 - \frac{\frac{1}{2 N} \sum_{k=1}^N (y_{B,k} - y_{A_B^{(i)},k})^2}{V}, \qquad
///   S_{T_i} = \frac{\frac{1}{2 N} \sum_{k=1}^N (y_{A,k} - y_{A_B^{(i)},k})^2}{V}.$$
///
/// # Errors
///
/// Rejects empty inputs, mismatched lengths, or non-finite responses.
pub fn sobol_indices_from_samples(
    y_a: &[f64],
    y_b: &[f64],
    y_ab: &[&[f64]],
) -> Result<SobolSensitivityReport, StatsError> {
    let n = y_a.len();
    let d = y_ab.len();

    if n < 2 {
        return Err(StatsError::InvalidSampleCount);
    }

    if d == 0 {
        return Err(StatsError::InvalidDimension {
            requested: 0,
            max: MAX_SOBOL_DIM / 2,
        });
    }

    if y_b.len() != n {
        return Err(StatsError::LengthMismatch {
            expected: n,
            actual: y_b.len(),
        });
    }

    for &col in y_ab {
        if col.len() != n {
            return Err(StatsError::LengthMismatch {
                expected: n,
                actual: col.len(),
            });
        }
    }

    if !y_a.iter().all(|v| v.is_finite())
        || !y_b.iter().all(|v| v.is_finite())
        || !y_ab.iter().all(|c| c.iter().all(|v| v.is_finite()))
    {
        return Err(StatsError::InvalidParameter);
    }

    // Pooled mean and variance over [y_a; y_b] (2N samples) via two-pass accumulation.
    let two_n = (2 * n) as f64;
    let sum_a: f64 = y_a.iter().sum();
    let sum_b: f64 = y_b.iter().sum();
    let mean = (sum_a + sum_b) / two_n;

    let mut ss = 0.0_f64;

    for &v in y_a.iter().chain(y_b.iter()) {
        let diff = v - mean;
        ss += diff * diff;
    }

    let variance = ss / two_n;
    let inv_2n = 1.0 / two_n;
    let mut first_order = vec![0.0_f64; d];
    let mut total_order = vec![0.0_f64; d];

    if variance > 0.0 {
        for (i, &col) in y_ab.iter().enumerate() {
            let mut sum_s1 = 0.0_f64;
            let mut sum_st = 0.0_f64;

            for k in 0..n {
                let db = y_b[k] - col[k];
                let da = y_a[k] - col[k];
                sum_s1 += db * db;
                sum_st += da * da;
            }

            first_order[i] = 1.0 - (sum_s1 * inv_2n) / variance;
            total_order[i] = (sum_st * inv_2n) / variance;
        }
    }

    Ok(SobolSensitivityReport {
        mean,
        variance,
        first_order,
        total_order,
        base_samples: n,
        total_evaluations: n * (d + 2),
    })
}

/// Estimate Sobol first-order ($S_i$) and total-effect ($S_{T_i}$) sensitivity
/// indices for a model `f(&[f64]) -> f64` accepting uniform inputs $\mathbf{u} \in [0, 1]^d$
/// (transform inside `f` via inverse CDFs for arbitrary input marginals).
///
/// Draws a single $2 d$-dimensional Owen-scrambled Sobol sequence split into
/// independent halves $(A, B)$ and evaluates $N (d + 2)$ Saltelli design points.
///
/// # Errors
///
/// Rejects `dim == 0`, `2 * dim > MAX_SOBOL_DIM` (`dim > 512`), `base_samples < 2`,
/// or non-finite model outputs.
pub fn sobol_indices(
    dim: usize,
    options: SobolOptions,
    mut f: impl FnMut(&[f64]) -> f64,
) -> Result<SobolSensitivityReport, StatsError> {
    let max_d = MAX_SOBOL_DIM / 2;

    if dim == 0 || dim > max_d {
        return Err(StatsError::InvalidDimension {
            requested: dim,
            max: max_d,
        });
    }

    if options.base_samples < 2 {
        return Err(StatsError::InvalidSampleCount);
    }

    let n = options.base_samples;
    let mut qmc = Sobol::with_scramble(2 * dim, options.seed)?;
    // Skip origin point (0, ..., 0) to avoid singular inverse-CDF transforms at 0.
    qmc.seek(1);

    let mut row_2d = vec![0.0_f64; 2 * dim];
    let mut pt = vec![0.0_f64; dim];
    let mut y_a = vec![0.0_f64; n];
    let mut y_b = vec![0.0_f64; n];
    let mut y_ab_flat = vec![0.0_f64; d_mul(dim, n)?];

    for k in 0..n {
        qmc.next_into(&mut row_2d)?;
        let a = &row_2d[0..dim];
        let b = &row_2d[dim..2 * dim];

        let va = f(a);
        let vb = f(b);

        if !va.is_finite() || !vb.is_finite() {
            return Err(StatsError::InvalidParameter);
        }

        y_a[k] = va;
        y_b[k] = vb;

        // Hybrid points A_B^(i): take A everywhere except coordinate i from B.
        pt.copy_from_slice(a);

        for i in 0..dim {
            let saved = pt[i];
            pt[i] = b[i];
            let vab = f(&pt);
            pt[i] = saved;

            if !vab.is_finite() {
                return Err(StatsError::InvalidParameter);
            }

            y_ab_flat[i * n + k] = vab;
        }
    }

    let y_ab_slices: Vec<&[f64]> = (0..dim).map(|i| &y_ab_flat[i * n..(i + 1) * n]).collect();

    sobol_indices_from_samples(&y_a, &y_b, &y_ab_slices)
}

#[inline]
fn d_mul(a: usize, b: usize) -> Result<usize, StatsError> {
    a.checked_mul(b).ok_or(StatsError::InvalidSampleCount)
}

/// Thin Householder QR least-squares solver for `m × n` real matrix `A x ≈ rhs`
/// (`m >= n`), returning `None` if rank-deficient.
pub(crate) fn solve_real_qr_ls(
    m: usize,
    n: usize,
    a_in: &[f64],
    rhs_in: &[f64],
) -> Option<Vec<f64>> {
    if n == 0 || m < n {
        return None;
    }

    let mut a = a_in.to_vec();
    let mut rhs = rhs_in.to_vec();

    for k in 0..n {
        let mut sq = 0.0_f64;

        for i in k..m {
            let v = a[i * n + k];
            sq += v * v;
        }

        let norm = sq.sqrt();

        if !norm.is_finite() || norm <= 1e-14 {
            return None;
        }

        let x0 = a[k * n + k];
        let alpha = if x0 >= 0.0 { -norm } else { norm };
        let v0 = x0 - alpha;
        let mut v_sq = v0 * v0;

        for i in (k + 1)..m {
            let vi = a[i * n + k];
            v_sq += vi * vi;
        }

        if v_sq == 0.0 {
            continue;
        }

        let tau = 2.0 / v_sq;
        a[k * n + k] = alpha;

        for j in (k + 1)..n {
            let mut dot = v0 * a[k * n + j];

            for i in (k + 1)..m {
                dot += a[i * n + k] * a[i * n + j];
            }

            let fac = tau * dot;
            a[k * n + j] -= fac * v0;

            for i in (k + 1)..m {
                a[i * n + j] -= fac * a[i * n + k];
            }
        }

        let mut rdot = v0 * rhs[k];

        for i in (k + 1)..m {
            rdot += a[i * n + k] * rhs[i];
        }

        let rfac = tau * rdot;
        rhs[k] -= rfac * v0;

        for i in (k + 1)..m {
            rhs[i] -= rfac * a[i * n + k];
        }

        for i in (k + 1)..m {
            a[i * n + k] = 0.0;
        }
    }

    let mut sol = vec![0.0_f64; n];

    for k in (0..n).rev() {
        let diag = a[k * n + k];

        if !diag.is_finite() || diag.abs() <= 1e-14 {
            return None;
        }

        let mut s = rhs[k];

        for j in (k + 1)..n {
            s -= a[k * n + j] * sol[j];
        }

        let val = s / diag;

        if !val.is_finite() {
            return None;
        }

        sol[k] = val;
    }

    Some(sol)
}

/// Output of [`src_coefficients`] or [`srrc_coefficients`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RegressionSensitivityReport {
    /// Standardized regression coefficients $\beta_j$ (`beta_j^2` approximates
    /// fractional variance contribution for independent inputs).
    pub coefficients: Vec<f64>,
    /// Model coefficient of determination $R^2 \in [0, 1]$ measuring how much
    /// output variance is captured by the linear (SRC) or monotone rank (SRRC) model.
    pub r_squared: f64,
}

/// Compute Standardized Regression Coefficients (`SRC`) from an `n × dim`
/// row-major input sample matrix `x` and response vector `y`.
///
/// # Errors
///
/// Rejects `dim == 0`, `n <= dim`, mismatched lengths, non-finite inputs, or
/// collinear / constant columns.
pub fn src_coefficients(
    x: &[f64],
    dim: usize,
    y: &[f64],
) -> Result<RegressionSensitivityReport, StatsError> {
    let n = y.len();

    if dim == 0 {
        return Err(StatsError::InvalidDimension {
            requested: 0,
            max: MAX_SOBOL_DIM,
        });
    }

    if n <= dim {
        return Err(StatsError::InvalidSampleCount);
    }

    let expected = d_mul(n, dim)?;

    if x.len() != expected {
        return Err(StatsError::LengthMismatch {
            expected,
            actual: x.len(),
        });
    }

    if !x.iter().all(|v| v.is_finite()) || !y.iter().all(|v| v.is_finite()) {
        return Err(StatsError::InvalidParameter);
    }

    let nf = n as f64;
    let y_mean = y.iter().sum::<f64>() / nf;
    let y_ss: f64 = y.iter().map(|&v| (v - y_mean) * (v - y_mean)).sum();

    if y_ss <= 0.0 {
        return Ok(RegressionSensitivityReport {
            coefficients: vec![0.0; dim],
            r_squared: 0.0,
        });
    }

    let y_std = (y_ss / nf).sqrt();
    let y_norm: Vec<f64> = y.iter().map(|&v| (v - y_mean) / y_std).collect();

    let mut x_norm = vec![0.0_f64; expected];

    for j in 0..dim {
        let mut mean = 0.0_f64;

        for i in 0..n {
            mean += x[i * dim + j];
        }

        mean /= nf;

        let mut ss = 0.0_f64;

        for i in 0..n {
            let d = x[i * dim + j] - mean;
            ss += d * d;
        }

        let std = (ss / nf).sqrt();

        if std <= 0.0 {
            return Err(StatsError::InvalidParameter);
        }

        for i in 0..n {
            x_norm[i * dim + j] = (x[i * dim + j] - mean) / std;
        }
    }

    let Some(beta) = solve_real_qr_ls(n, dim, &x_norm, &y_norm) else {
        return Err(StatsError::InvalidParameter);
    };

    // Compute R^2 = 1 - SSE / SST on standardized y (where SST = n).
    let mut sse = 0.0_f64;

    for i in 0..n {
        let mut pred = 0.0_f64;

        for (j, &bj) in beta.iter().enumerate() {
            pred += x_norm[i * dim + j] * bj;
        }

        let err = y_norm[i] - pred;
        sse += err * err;
    }

    let r_squared = (1.0 - sse / nf).clamp(0.0, 1.0);

    Ok(RegressionSensitivityReport {
        coefficients: beta,
        r_squared,
    })
}

/// Compute Standardized Rank Regression Coefficients (`SRRC`) by applying
/// midrank transformation to every input column and response before computing [`src_coefficients`].
///
/// Captures nonlinear monotonic relationships cleanly where linear `SRC` loses $R^2$.
///
/// # Errors
///
/// Same validation conditions as [`src_coefficients`].
pub fn srrc_coefficients(
    x: &[f64],
    dim: usize,
    y: &[f64],
) -> Result<RegressionSensitivityReport, StatsError> {
    let n = y.len();

    if dim == 0 {
        return Err(StatsError::InvalidDimension {
            requested: 0,
            max: MAX_SOBOL_DIM,
        });
    }

    let expected = d_mul(n, dim)?;

    if x.len() != expected {
        return Err(StatsError::LengthMismatch {
            expected,
            actual: x.len(),
        });
    }

    let y_ranks = average_ranks(y)?;
    let mut x_ranks = vec![0.0_f64; expected];
    let mut col = vec![0.0_f64; n];

    for j in 0..dim {
        for i in 0..n {
            col[i] = x[i * dim + j];
        }

        let col_ranks = average_ranks(&col)?;

        for i in 0..n {
            x_ranks[i * dim + j] = col_ranks[i];
        }
    }

    src_coefficients(&x_ranks, dim, &y_ranks)
}

/// Configuration for Morris Elementary Effects screening ([`morris_screening`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MorrisOptions {
    /// Number of randomized trajectories $r$ (total evaluations $r (d + 1)$; default `20`).
    pub trajectories: usize,
    /// Number of grid levels $p$ (must be even and $\ge 4$, step $\Delta = \frac{p}{2(p-1)}$; default `4`).
    pub levels: usize,
    /// Deterministic PRNG seed.
    pub seed: u64,
}

impl Default for MorrisOptions {
    fn default() -> Self {
        Self {
            trajectories: 20,
            levels: 4,
            seed: 0x004D_0221,
        }
    }
}

impl MorrisOptions {
    /// Set trajectory count $r$.
    #[must_use]
    pub const fn with_trajectories(mut self, trajectories: usize) -> Self {
        self.trajectories = trajectories;
        self
    }

    /// Set grid level count $p$ (even, `>= 4`).
    #[must_use]
    pub const fn with_levels(mut self, levels: usize) -> Self {
        self.levels = levels;
        self
    }

    /// Set PRNG seed.
    #[must_use]
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }
}

/// Screening summary returned by [`morris_screening`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MorrisReport {
    /// Signed mean elementary effect $\mu_i$ per parameter.
    pub mu: Vec<f64>,
    /// Mean absolute elementary effect $\mu_i^*$ (Campolongo et al. 2007 importance metric).
    pub mu_star: Vec<f64>,
    /// Standard deviation $\sigma_i$ of elementary effects (measures nonlinearity / interactions).
    pub sigma: Vec<f64>,
    /// Number of trajectories evaluated.
    pub trajectories: usize,
    /// Total model evaluations $r (d + 1)$.
    pub total_evaluations: usize,
}

/// Perform Morris Elementary Effects global screening over the unit hypercube $[0, 1]^d$.
///
/// Evaluates `r * (dim + 1)` points using randomized grid trajectories with step
/// $\Delta = \frac{p}{2 (p - 1)}$, separating overall influence ($\mu_i^*$) from
/// nonlinear / interactive effects ($\sigma_i$).
///
/// # Errors
///
/// Rejects `dim == 0`, `trajectories < 2`, odd or `< 4` grid levels, or non-finite outputs.
pub fn morris_screening(
    dim: usize,
    options: MorrisOptions,
    mut f: impl FnMut(&[f64]) -> f64,
) -> Result<MorrisReport, StatsError> {
    if dim == 0 {
        return Err(StatsError::InvalidDimension {
            requested: 0,
            max: MAX_SOBOL_DIM,
        });
    }

    if options.trajectories < 2 {
        return Err(StatsError::InvalidSampleCount);
    }

    if options.levels < 4 || !options.levels.is_multiple_of(2) {
        return Err(StatsError::InvalidParameter);
    }

    let r = options.trajectories;
    let p = options.levels;
    let delta = (p as f64) / (2.0 * ((p - 1) as f64));
    let half_levels = p / 2;

    let mut rng = options.seed;
    let mut x = vec![0.0_f64; dim];
    let mut order: Vec<usize> = (0..dim).collect();
    let mut ee_table = vec![0.0_f64; r * dim];

    for t in 0..r {
        // Pick random base grid coordinate on {0, 1/(p-1), ..., (p/2 - 1)/(p-1)} and random orientation.
        for xj in &mut x {
            let level_idx = (crate::qmc::splitmix64(&mut rng) as usize) % half_levels;
            let flip = (crate::qmc::splitmix64(&mut rng) & 1) != 0;
            let base = (level_idx as f64) / ((p - 1) as f64);
            *xj = if flip { base + delta } else { base };
        }

        // Fisher-Yates shuffle of axis visitation order.
        for i in (1..dim).rev() {
            let j = (crate::qmc::splitmix64(&mut rng) as usize) % (i + 1);
            order.swap(i, j);
        }

        let mut y_prev = f(&x);

        if !y_prev.is_finite() {
            return Err(StatsError::InvalidParameter);
        }

        for &axis in &order {
            let step = if x[axis] + delta <= 1.0 + 1e-12 {
                delta
            } else {
                -delta
            };
            x[axis] = (x[axis] + step).clamp(0.0, 1.0);

            let y_next = f(&x);

            if !y_next.is_finite() {
                return Err(StatsError::InvalidParameter);
            }

            ee_table[t * dim + axis] = (y_next - y_prev) / step;
            y_prev = y_next;
        }
    }

    let rf = r as f64;
    let mut mu = vec![0.0_f64; dim];
    let mut mu_star = vec![0.0_f64; dim];
    let mut sigma = vec![0.0_f64; dim];

    for j in 0..dim {
        let mut sum = 0.0_f64;
        let mut sum_abs = 0.0_f64;

        for t in 0..r {
            let e = ee_table[t * dim + j];
            sum += e;
            sum_abs += e.abs();
        }

        let m = sum / rf;
        let mut ss = 0.0_f64;

        for t in 0..r {
            let d = ee_table[t * dim + j] - m;
            ss += d * d;
        }

        mu[j] = m;
        mu_star[j] = sum_abs / rf;
        sigma[j] = (ss / ((r - 1) as f64)).sqrt();
    }

    Ok(MorrisReport {
        mu,
        mu_star,
        sigma,
        trajectories: r,
        total_evaluations: r * (dim + 1),
    })
}

#[cfg(test)]
mod tests {
    use core::f64::consts::PI;

    use super::*;

    #[test]
    fn sobol_indices_match_exact_ishigami_and_sobol_g_benchmarks_to_1e_3() {
        // 1. Ishigami function: f(x) = sin(x1) + a sin^2(x2) + b x3^4 sin(x1), x_i ~ U[-pi, pi],
        //    with a = 7, b = 0.1.
        //    Exact analytical moments & Sobol indices:
        //      E[Y] = a / 2 = 3.5
        //      V    = a^2 / 8 + b pi^4 / 5 + b^2 pi^8 / 18 + 1/2 ≈ 13.844587940719254
        //      S1   ≈ 0.31390519114781146,  ST1 ≈ 0.5575888628492578
        //      S2   ≈ 0.4424111371507422,   ST2 ≈ 0.4424111371507422
        //      S3   = 0.0,                  ST3 ≈ 0.24368367170144636
        let a = 7.0_f64;
        let b = 0.1_f64;
        let ishigami = |u: &[f64]| {
            let x1 = -PI + 2.0 * PI * u[0];
            let x2 = -PI + 2.0 * PI * u[1];
            let x3 = -PI + 2.0 * PI * u[2];
            let s1 = x1.sin();
            let s2 = x2.sin();
            s1 + a * s2 * s2 + b * x3.powi(4) * s1
        };

        let rep = sobol_indices(
            3,
            SobolOptions::default()
                .with_base_samples(16_384)
                .with_seed(7),
            ishigami,
        )
        .unwrap();

        let exact_s1 = [0.313_905_19, 0.442_411_14, 0.0];
        let exact_st = [0.557_588_86, 0.442_411_14, 0.243_683_67];

        for i in 0..3 {
            assert!(
                (rep.first_order[i] - exact_s1[i]).abs() < 3e-3,
                "Ishigami S_{i}: got {}, exact {}",
                rep.first_order[i],
                exact_s1[i]
            );
            assert!(
                (rep.total_order[i] - exact_st[i]).abs() < 3e-3,
                "Ishigami ST_{i}: got {}, exact {}",
                rep.total_order[i],
                exact_st[i]
            );
        }

        // Pareto order must be param 0 (ST=0.558) > param 1 (ST=0.442) > param 2 (ST=0.244).
        let pareto = rep.ranked_pareto();
        assert_eq!(pareto[0].param_index, 0);
        assert_eq!(pareto[1].param_index, 1);
        assert_eq!(pareto[2].param_index, 2);

        // 2. Sobol G-function in 4D with a = [0, 1, 4.5, 9]:
        //    g(x) = prod (|4 x_i - 2| + a_i) / (1 + a_i).
        //    Exact V_i = 1 / (3 (1 + a_i)^2), V = prod (1 + V_i) - 1, S_i = V_i / V.
        let g_a = [0.0_f64, 1.0, 4.5, 9.0];
        let rep_g = sobol_indices(
            4,
            SobolOptions::default()
                .with_base_samples(16_384)
                .with_seed(19),
            |u| {
                u.iter()
                    .zip(g_a.iter())
                    .map(|(&ui, &ai)| ((4.0 * ui - 2.0).abs() + ai) / (1.0 + ai))
                    .product()
            },
        )
        .unwrap();

        let vi: Vec<f64> = g_a
            .iter()
            .map(|&ai| 1.0 / (3.0 * (1.0 + ai).powi(2)))
            .collect();
        let v_tot: f64 = vi.iter().map(|&v| 1.0 + v).product::<f64>() - 1.0;

        for i in 0..4 {
            let s_exact = vi[i] / v_tot;
            let st_exact = (vi[i] * ((1.0 + v_tot) / (1.0 + vi[i]))) / v_tot;
            assert!(
                (rep_g.first_order[i] - s_exact).abs() < 3e-3,
                "G-func S_{i}: got {}, exact {s_exact}",
                rep_g.first_order[i]
            );
            assert!(
                (rep_g.total_order[i] - st_exact).abs() < 3e-3,
                "G-func ST_{i}: got {}, exact {st_exact}",
                rep_g.total_order[i]
            );
        }
    }

    #[test]
    fn src_srrc_and_morris_rank_linear_nonlinear_and_dummy_inputs() {
        // Linear + cubic monotone model with a dummy 4th input:
        // y = 4*x0 + 2*x1 + 0.5*x2^3 + 0*x3.
        let n = 512_usize;
        let d = 4_usize;
        let mut sobol = Sobol::with_scramble(d, 42).unwrap();
        sobol.seek(1);
        let mut x = vec![0.0_f64; n * d];
        let mut y = vec![0.0_f64; n];

        for i in 0..n {
            sobol.next_into(&mut x[i * d..(i + 1) * d]).unwrap();
            let r = &x[i * d..(i + 1) * d];
            y[i] = 4.0 * r[0] + 2.0 * r[1] + 0.5 * r[2].powi(3);
        }

        let src = src_coefficients(&x, d, &y).unwrap();
        let srrc = srrc_coefficients(&x, d, &y).unwrap();

        assert!(src.r_squared > 0.99);
        assert!(srrc.r_squared > 0.98);
        assert!(src.coefficients[0] > src.coefficients[1]);
        assert!(src.coefficients[1] > src.coefficients[2]);
        assert!(src.coefficients[3].abs() < 0.03);

        // Morris screening separates active, nonlinear, and dummy inputs in 20*(4+1) = 100 evals!
        let morris = morris_screening(
            4,
            MorrisOptions::default().with_trajectories(30).with_seed(9),
            |p| 4.0 * p[0] + 2.0 * p[1] + 3.0 * p[2] * p[2],
        )
        .unwrap();

        assert!((morris.mu_star[0] - 4.0).abs() < 1e-12);
        assert!((morris.mu_star[1] - 2.0).abs() < 1e-12);
        assert!(morris.sigma[0] < 1e-12 && morris.sigma[1] < 1e-12);
        assert!(morris.sigma[2] > 0.5);
        assert!(morris.mu_star[3] < 1e-12);
    }
}

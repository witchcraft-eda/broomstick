//! Optimal Transport (exact 1D Wasserstein-$p$, log-stabilized $d$-dimensional
//! Sinkhorn–Knopp entropic Wasserstein & debiased Sinkhorn divergence) and
//! change-point detection (exact PELT $O(n)$ pruned DP and two-sided Page CUSUM).
//!
//! Designed for automated distribution regression monitoring, silicon/SPICE drift
//! detection, and uncertainty quantification in `#![no_std]` (`alloc`-backed)
//! with `#![forbid(unsafe_code)]`.

use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};

use crate::StatsError;

const LN_2PI_PLUS_1: f64 = 2.837_877_066_409_345_3; // ln(2*pi) + 1

/// Validate finite samples and return a sorted copy.
fn sorted_finite_samples(data: &[f64]) -> Result<Vec<f64>, StatsError> {
    if data.is_empty() {
        return Err(StatsError::InvalidSampleCount);
    }

    if !data.iter().all(|v| v.is_finite()) {
        return Err(StatsError::InvalidParameter);
    }

    let mut sorted = data.to_vec();
    sorted.sort_by(f64::total_cmp);

    Ok(sorted)
}

/// Validate finite weighted samples, normalize non-negative weights to sum to `1`,
/// and sort pairs ascending by coordinate.
fn sorted_weighted_samples(coords: &[f64], weights: &[f64]) -> Result<Vec<(f64, f64)>, StatsError> {
    if coords.is_empty() {
        return Err(StatsError::InvalidSampleCount);
    }

    if coords.len() != weights.len() {
        return Err(StatsError::LengthMismatch {
            expected: coords.len(),
            actual: weights.len(),
        });
    }

    let mut total_w = 0.0_f64;

    for (&x, &w) in coords.iter().zip(weights.iter()) {
        if !x.is_finite() || !w.is_finite() || w < 0.0 {
            return Err(StatsError::InvalidParameter);
        }

        total_w += w;
    }

    if !total_w.is_finite() || total_w <= 0.0 {
        return Err(StatsError::InvalidParameter);
    }

    let inv_total = 1.0 / total_w;
    let mut pairs: Vec<(f64, f64)> = coords
        .iter()
        .zip(weights.iter())
        .filter_map(|(&x, &w)| {
            if w > 0.0 {
                Some((x, w * inv_total))
            } else {
                None
            }
        })
        .collect();

    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));

    Ok(pairs)
}

/// Exact 1D Wasserstein-$p$ distance
/// $W_p(\mu, \nu) = \left(\int_0^1 |F_\mu^{-1}(t) - F_\nu^{-1}(t)|^p \, dt\right)^{1/p}$
/// between two unweighted empirical samples `u` and `v` of arbitrary sizes $n, m \ge 1$
/// in $O((n + m) \log(n + m))$ time.
///
/// # Errors
///
/// Returns [`StatsError::InvalidSampleCount`] if `u` or `v` is empty, or
/// [`StatsError::InvalidParameter`] if `p < 1.0`, `!p.is_finite()`, or any
/// sample is non-finite.
pub fn wasserstein_1d(u: &[f64], v: &[f64], p: f64) -> Result<f64, StatsError> {
    if !p.is_finite() || p < 1.0 {
        return Err(StatsError::InvalidParameter);
    }

    let su = sorted_finite_samples(u)?;
    let sv = sorted_finite_samples(v)?;

    let n = su.len();
    let m = sv.len();

    if n == m {
        let mut acc = 0.0_f64;

        for (&a, &b) in su.iter().zip(sv.iter()) {
            let diff = (a - b).abs();
            acc += if p == 1.0 {
                diff
            } else if p == 2.0 {
                diff * diff
            } else {
                diff.powf(p)
            };
        }

        let mean_cost = acc / (n as f64);

        return Ok(if p == 1.0 {
            mean_cost
        } else if p == 2.0 {
            mean_cost.sqrt()
        } else {
            mean_cost.powf(1.0 / p)
        });
    }

    // Two-pointer walk over the merged quantile breakpoints t in [0, 1].
    let inv_n = 1.0 / (n as f64);
    let inv_m = 1.0 / (m as f64);
    let mut i = 0_usize;
    let mut j = 0_usize;
    let mut cdf_u = inv_n;
    let mut cdf_v = inv_m;
    let mut prev_t = 0.0_f64;
    let mut acc = 0.0_f64;

    while i < n && j < m {
        let next_t = cdf_u.min(cdf_v).min(1.0);
        let dt = next_t - prev_t;

        if dt > 0.0 {
            let diff = (su[i] - sv[j]).abs();
            let term = if p == 1.0 {
                diff
            } else if p == 2.0 {
                diff * diff
            } else {
                diff.powf(p)
            };
            acc += dt * term;
            prev_t = next_t;
        }

        if cdf_u <= cdf_v {
            i += 1;
            cdf_u = ((i + 1) as f64) * inv_n;
        } else {
            j += 1;
            cdf_v = ((j + 1) as f64) * inv_m;
        }
    }

    Ok(if p == 1.0 {
        acc
    } else if p == 2.0 {
        acc.sqrt()
    } else {
        acc.powf(1.0 / p)
    })
}

/// Exact 1D Wasserstein-$p$ distance between two discrete weighted empirical
/// measures $\sum_i a_i \delta_{u_i}$ and $\sum_j b_j \delta_{v_j}$.
///
/// Non-negative weights are normalized automatically to sum to `1`.
///
/// # Errors
///
/// Rejects empty inputs, mismatched slice lengths, `p < 1.0`, negative or
/// zero-sum weights, or non-finite values.
pub fn wasserstein_1d_weighted(
    u: &[f64],
    u_weights: &[f64],
    v: &[f64],
    v_weights: &[f64],
    p: f64,
) -> Result<f64, StatsError> {
    if !p.is_finite() || p < 1.0 {
        return Err(StatsError::InvalidParameter);
    }

    let su = sorted_weighted_samples(u, u_weights)?;
    let sv = sorted_weighted_samples(v, v_weights)?;

    let mut i = 0_usize;
    let mut j = 0_usize;
    let mut rem_u = su[0].1;
    let mut rem_v = sv[0].1;
    let mut acc = 0.0_f64;

    while i < su.len() && j < sv.len() {
        let mass = rem_u.min(rem_v);

        if mass > 0.0 {
            let diff = (su[i].0 - sv[j].0).abs();
            let term = if p == 1.0 {
                diff
            } else if p == 2.0 {
                diff * diff
            } else {
                diff.powf(p)
            };
            acc += mass * term;
        }

        rem_u -= mass;
        rem_v -= mass;

        if rem_u <= 1e-15 {
            i += 1;
            rem_u = if i < su.len() { su[i].1 } else { 0.0 };
        }

        if rem_v <= 1e-15 {
            j += 1;
            rem_v = if j < sv.len() { sv[j].1 } else { 0.0 };
        }
    }

    Ok(if p == 1.0 {
        acc
    } else if p == 2.0 {
        acc.sqrt()
    } else {
        acc.powf(1.0 / p)
    })
}

/// Configuration for log-stabilized Sinkhorn–Knopp entropic Optimal Transport.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SinkhornOptions {
    /// Positive entropic regularization strength $\varepsilon > 0$ (default `0.05`).
    pub regularization: f64,
    /// Cost exponent $p \ge 1$ for point-cloud ground cost $C_{ij} = \|x_i - y_j\|_2^p$
    /// (default `2.0`, corresponding to squared Euclidean cost and $W_2$).
    pub p: f64,
    /// Maximum Sinkhorn dual-potential iterations (default `2_000`).
    pub max_iters: usize,
    /// Convergence tolerance on total $L_1$ marginal error
    /// $\|P\mathbf{1} - \mathbf{a}\|_1 + \|P^\top \mathbf{1} - \mathbf{b}\|_1$
    /// (default `1e-9`).
    pub tol: f64,
}

impl Default for SinkhornOptions {
    fn default() -> Self {
        Self {
            regularization: 0.05,
            p: 2.0,
            max_iters: 2_000,
            tol: 1e-9,
        }
    }
}

impl SinkhornOptions {
    /// Set entropic regularization $\varepsilon > 0$.
    #[must_use]
    pub const fn with_regularization(mut self, regularization: f64) -> Self {
        self.regularization = regularization;
        self
    }

    /// Set Euclidean cost exponent $p \ge 1$.
    #[must_use]
    pub const fn with_p(mut self, p: f64) -> Self {
        self.p = p;
        self
    }

    /// Set maximum iterations and $L_1$ marginal tolerance.
    #[must_use]
    pub const fn with_convergence(mut self, max_iters: usize, tol: f64) -> Self {
        self.max_iters = max_iters;
        self.tol = tol;
        self
    }

    fn validate(&self) -> Result<(), StatsError> {
        if !self.regularization.is_finite()
            || self.regularization <= 0.0
            || !self.p.is_finite()
            || self.p < 1.0
            || !self.tol.is_finite()
            || self.tol <= 0.0
            || self.max_iters == 0
        {
            return Err(StatsError::InvalidParameter);
        }

        Ok(())
    }
}

/// Output of log-stabilized Sinkhorn–Knopp entropic Optimal Transport.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SinkhornResult {
    /// Expected transport cost $\langle P, C \rangle = \sum_{i,j} P_{ij} C_{ij}$.
    pub transport_cost: f64,
    /// Regularized Wasserstein-$p$ distance $\langle P, C \rangle^{1/p}$.
    pub wasserstein_distance: f64,
    /// Regularized dual objective $\langle f, a \rangle + \langle g, b \rangle$
    /// (equals $\langle P, C \rangle + \varepsilon \operatorname{KL}(P \| a \otimes b)$ at convergence).
    pub entropic_ot_cost: f64,
    /// Optimal transport plan $P$ stored row-major (`n * m`).
    pub plan: Vec<f64>,
    /// Final total $L_1$ marginal violation $\|P \mathbf{1} - a\|_1 + \|P^\top \mathbf{1} - b\|_1$.
    pub marginal_error: f64,
    /// Number of Sinkhorn iterations executed.
    pub iterations: usize,
    /// Whether `marginal_error <= tol` was reached within `max_iters`.
    pub converged: bool,
}

fn normalize_simplex(weights: &[f64]) -> Result<Vec<f64>, StatsError> {
    if weights.is_empty() {
        return Err(StatsError::InvalidSampleCount);
    }

    let mut sum = 0.0_f64;

    for &w in weights {
        if !w.is_finite() || w < 0.0 {
            return Err(StatsError::InvalidParameter);
        }

        sum += w;
    }

    if !sum.is_finite() || sum <= 0.0 {
        return Err(StatsError::InvalidParameter);
    }

    let inv = 1.0 / sum;

    Ok(weights.iter().map(|&w| w * inv).collect())
}

/// Solve entropic Optimal Transport for an arbitrary `n × m` row-major cost
/// matrix `cost` and probability weights `a` (length `n`) and `b` (length `m`)
/// using overflow-safe log-domain Sinkhorn–Knopp iterations.
///
/// # Errors
///
/// Rejects invalid options, empty or non-positive weights, mismatched cost
/// matrix dimensions, or non-finite cost entries.
pub fn sinkhorn_cost_matrix(
    cost: &[f64],
    a: &[f64],
    b: &[f64],
    options: SinkhornOptions,
) -> Result<SinkhornResult, StatsError> {
    options.validate()?;

    let a_norm = normalize_simplex(a)?;
    let b_norm = normalize_simplex(b)?;
    let n = a_norm.len();
    let m = b_norm.len();
    let expected = n.checked_mul(m).ok_or(StatsError::InvalidSampleCount)?;

    if cost.len() != expected {
        return Err(StatsError::LengthMismatch {
            expected,
            actual: cost.len(),
        });
    }

    if !cost.iter().all(|c| c.is_finite()) {
        return Err(StatsError::InvalidParameter);
    }

    let eps = options.regularization;
    let inv_eps = 1.0 / eps;

    // Shift ground cost by its minimum so dual potentials stay O(spread(C)) rather than O(max(C)).
    let min_cost = cost.iter().copied().fold(f64::INFINITY, f64::min);
    let max_cost = cost.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let cost_spread = (max_cost - min_cost).max(0.0);

    let log_a: Vec<f64> = a_norm
        .iter()
        .map(|&v| if v > 0.0 { v.ln() } else { f64::NEG_INFINITY })
        .collect();
    let log_b: Vec<f64> = b_norm
        .iter()
        .map(|&v| if v > 0.0 { v.ln() } else { f64::NEG_INFINITY })
        .collect();

    let mut f = vec![0.0_f64; n];
    let mut g = vec![0.0_f64; m];

    let sinkhorn_step = |cur_eps: f64, f: &mut [f64], g: &mut [f64]| {
        let cur_inv_eps = 1.0 / cur_eps;

        // Update f_i = eps * log(a_i) - eps * logsumexp_j((g_j - (C_ij - min_cost)) / eps).
        for i in 0..n {
            if a_norm[i] == 0.0 {
                f[i] = f64::NEG_INFINITY;
                continue;
            }

            let row_off = i * m;
            let mut max_v = f64::NEG_INFINITY;

            for j in 0..m {
                if b_norm[j] == 0.0 {
                    continue;
                }

                let val = (g[j] - (cost[row_off + j] - min_cost)) * cur_inv_eps;

                if val > max_v {
                    max_v = val;
                }
            }

            let mut sum_exp = 0.0_f64;

            for j in 0..m {
                if b_norm[j] == 0.0 {
                    continue;
                }

                sum_exp += ((g[j] - (cost[row_off + j] - min_cost)) * cur_inv_eps - max_v).exp();
            }

            f[i] = cur_eps * (log_a[i] - (max_v + sum_exp.ln()));
        }

        // Update g_j = eps * log(b_j) - eps * logsumexp_i((f_i - (C_ij - min_cost)) / eps).
        for j in 0..m {
            if b_norm[j] == 0.0 {
                g[j] = f64::NEG_INFINITY;
                continue;
            }

            let mut max_v = f64::NEG_INFINITY;

            for i in 0..n {
                if a_norm[i] == 0.0 {
                    continue;
                }

                let val = (f[i] - (cost[i * m + j] - min_cost)) * cur_inv_eps;

                if val > max_v {
                    max_v = val;
                }
            }

            let mut sum_exp = 0.0_f64;

            for i in 0..n {
                if a_norm[i] == 0.0 {
                    continue;
                }

                sum_exp += ((f[i] - (cost[i * m + j] - min_cost)) * cur_inv_eps - max_v).exp();
            }

            g[j] = cur_eps * (log_b[j] - (max_v + sum_exp.ln()));
        }
    };

    // Epsilon-scaling homotopy warm-start (Schmitzer 2019): anneals from cost_spread
    // down to target eps so degenerate dual faces converge geometrically instead of O(1/k).
    let mut cur_eps = cost_spread;

    while cur_eps > 2.0 * eps {
        for _ in 0..8 {
            sinkhorn_step(cur_eps, &mut f, &mut g);
        }

        cur_eps *= 0.5;
    }

    let mut iterations = 0_usize;
    let mut marginal_error = f64::INFINITY;
    let mut converged = false;

    for iter in 0..options.max_iters {
        iterations = iter + 1;
        sinkhorn_step(eps, &mut f, &mut g);

        // Check L1 marginal error every 5 iterations (and on the final iteration).
        if (iter + 1) % 5 == 0 || iter + 1 == options.max_iters {
            let mut row_err = 0.0_f64;
            let mut col_sums = vec![0.0_f64; m];

            for i in 0..n {
                let mut rsum = 0.0_f64;

                if a_norm[i] > 0.0 {
                    for j in 0..m {
                        if b_norm[j] > 0.0 {
                            let pij =
                                ((f[i] + g[j] - (cost[i * m + j] - min_cost)) * inv_eps).exp();
                            rsum += pij;
                            col_sums[j] += pij;
                        }
                    }
                }

                row_err += (rsum - a_norm[i]).abs();
            }

            let col_err: f64 = col_sums
                .iter()
                .zip(b_norm.iter())
                .map(|(&cs, &bj)| (cs - bj).abs())
                .sum();

            marginal_error = row_err + col_err;

            if marginal_error <= options.tol {
                converged = true;
                break;
            }
        }
    }

    let mut plan = vec![0.0_f64; n * m];
    let mut transport_cost = 0.0_f64;

    for i in 0..n {
        if a_norm[i] == 0.0 {
            continue;
        }

        for j in 0..m {
            if b_norm[j] == 0.0 {
                continue;
            }

            let pij = ((f[i] + g[j] - (cost[i * m + j] - min_cost)) * inv_eps).exp();
            plan[i * m + j] = pij;
            transport_cost += pij * cost[i * m + j];
        }
    }

    let mut entropic_ot_cost = min_cost;

    for i in 0..n {
        if a_norm[i] > 0.0 {
            entropic_ot_cost += a_norm[i] * f[i];
        }
    }

    for j in 0..m {
        if b_norm[j] > 0.0 {
            entropic_ot_cost += b_norm[j] * g[j];
        }
    }

    let transport_cost = transport_cost.max(0.0);
    let p = options.p;
    let wasserstein_distance = if p == 1.0 {
        transport_cost
    } else if p == 2.0 {
        transport_cost.sqrt()
    } else {
        transport_cost.powf(1.0 / p)
    };

    Ok(SinkhornResult {
        transport_cost,
        wasserstein_distance,
        entropic_ot_cost,
        plan,
        marginal_error,
        iterations,
        converged,
    })
}

fn pairwise_cost_matrix(x: &[f64], y: &[f64], dim: usize, p: f64) -> Result<Vec<f64>, StatsError> {
    if dim == 0 {
        return Err(StatsError::InvalidDimension {
            requested: 0,
            max: usize::MAX,
        });
    }

    if x.is_empty() || y.is_empty() || !x.len().is_multiple_of(dim) || !y.len().is_multiple_of(dim)
    {
        return Err(StatsError::InvalidSampleCount);
    }

    if !x.iter().all(|v| v.is_finite()) || !y.iter().all(|v| v.is_finite()) {
        return Err(StatsError::InvalidParameter);
    }

    let n = x.len() / dim;
    let m = y.len() / dim;
    let mut cost = vec![0.0_f64; n.checked_mul(m).ok_or(StatsError::InvalidSampleCount)?];

    for i in 0..n {
        let xi = &x[i * dim..(i + 1) * dim];

        for j in 0..m {
            let yj = &y[j * dim..(j + 1) * dim];
            let mut dist_sq = 0.0_f64;

            for d in 0..dim {
                let diff = xi[d] - yj[d];
                dist_sq += diff * diff;
            }

            cost[i * m + j] = if p == 2.0 {
                dist_sq
            } else if p == 1.0 {
                dist_sq.sqrt()
            } else {
                dist_sq.sqrt().powf(p)
            };
        }
    }

    Ok(cost)
}

/// Compute log-stabilized Sinkhorn–Knopp entropic Wasserstein distance between
/// two $d$-dimensional point clouds `x` (`n * dim` row-major) and `y` (`m * dim`
/// row-major) with optional weights (uniform when `None`).
///
/// # Errors
///
/// Rejects invalid dimensions, empty or mismatched point/weight slices, invalid
/// options, or non-finite values.
pub fn sinkhorn_wasserstein(
    x: &[f64],
    a: Option<&[f64]>,
    y: &[f64],
    b: Option<&[f64]>,
    dim: usize,
    options: SinkhornOptions,
) -> Result<SinkhornResult, StatsError> {
    options.validate()?;

    let cost = pairwise_cost_matrix(x, y, dim, options.p)?;
    let n = x.len() / dim;
    let m = y.len() / dim;

    let uniform_a;
    let a_slice = match a {
        Some(w) => {
            if w.len() != n {
                return Err(StatsError::LengthMismatch {
                    expected: n,
                    actual: w.len(),
                });
            }

            w
        }
        None => {
            uniform_a = vec![1.0 / (n as f64); n];
            &uniform_a
        }
    };

    let uniform_b;
    let b_slice = match b {
        Some(w) => {
            if w.len() != m {
                return Err(StatsError::LengthMismatch {
                    expected: m,
                    actual: w.len(),
                });
            }

            w
        }
        None => {
            uniform_b = vec![1.0 / (m as f64); m];
            &uniform_b
        }
    };

    sinkhorn_cost_matrix(&cost, a_slice, b_slice, options)
}

/// Compute the debiased Sinkhorn divergence
/// $S_\varepsilon(\alpha, \beta) = \operatorname{OT}_\varepsilon(\alpha, \beta)
/// - \frac{1}{2}\operatorname{OT}_\varepsilon(\alpha, \alpha)
/// - \frac{1}{2}\operatorname{OT}_\varepsilon(\beta, \beta) \ge 0$.
///
/// Eliminates entropic self-transport bias so $S_\varepsilon(\alpha, \alpha) = 0$.
///
/// # Errors
///
/// Propagates validation errors from [`sinkhorn_wasserstein`].
pub fn sinkhorn_divergence(
    x: &[f64],
    a: Option<&[f64]>,
    y: &[f64],
    b: Option<&[f64]>,
    dim: usize,
    options: SinkhornOptions,
) -> Result<f64, StatsError> {
    let xy = sinkhorn_wasserstein(x, a, y, b, dim, options)?;
    let xx = sinkhorn_wasserstein(x, a, x, a, dim, options)?;
    let yy = sinkhorn_wasserstein(y, b, y, b, dim, options)?;

    Ok((xy.entropic_ot_cost - 0.5 * xx.entropic_ot_cost - 0.5 * yy.entropic_ot_cost).max(0.0))
}

/// Segment cost model for exact PELT change-point detection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum PeltCost {
    /// Piecewise-constant mean with $L_2$ residual sum of squares
    /// $\mathcal{C}(y_{s:t}) = \sum_{i=s}^{t-1} (y_i - \bar{y}_{s:t})^2$.
    L2Mean,
    /// Piecewise-constant Gaussian mean and variance negative twice-log-likelihood
    /// $\mathcal{C}(y_{s:t}) = (t - s)(\ln(2\pi) + 1 + \ln \hat{\sigma}_{s:t}^2)$.
    NormalMeanVariance,
}

/// Configuration for exact PELT (Pruned Exact Linear Time) change-point detection.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PeltOptions {
    /// Segment cost function (default [`PeltCost::L2Mean`]).
    pub cost: PeltCost,
    /// Positive penalty $\beta > 0$ per change-point (e.g. BIC $\beta = p \ln n$).
    pub penalty: f64,
    /// Minimum number of observations per segment (default `2`).
    pub min_segment_len: usize,
    /// Variance floor for [`PeltCost::NormalMeanVariance`] (default `1e-12`).
    pub variance_floor: f64,
}

impl PeltOptions {
    /// Construct PELT options with cost model `cost` and penalty `penalty > 0`.
    #[must_use]
    pub const fn new(cost: PeltCost, penalty: f64) -> Self {
        Self {
            cost,
            penalty,
            min_segment_len: 2,
            variance_floor: 1e-12,
        }
    }

    /// Set minimum allowed segment length (`>= 1` for `L2Mean`, `>= 2` for `NormalMeanVariance`).
    #[must_use]
    pub const fn with_min_segment_len(mut self, min_len: usize) -> Self {
        self.min_segment_len = min_len;
        self
    }

    /// Set variance floor for Gaussian mean+variance cost.
    #[must_use]
    pub const fn with_variance_floor(mut self, floor: f64) -> Self {
        self.variance_floor = floor;
        self
    }
}

/// Exact globally optimal segmentation returned by [`pelt_changepoints`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PeltResult {
    /// Sorted 0-based indices where each new segment begins (strictly inside `1..n`).
    pub changepoints: Vec<usize>,
    /// Globally optimal penalized objective value $\sum_j \mathcal{C}_j + k \beta$.
    pub total_cost: f64,
    /// Empirical mean of each detected segment (`len == changepoints.len() + 1`).
    pub segment_means: Vec<f64>,
    /// Empirical MLE variance of each detected segment (`len == changepoints.len() + 1`).
    pub segment_variances: Vec<f64>,
}

/// Exact PELT (Killick–Fearnhead–Eckley 2012) change-point detection in $O(n)$
/// expected time using mathematically exact pruning.
///
/// Minimizes $\sum_{j=0}^k \mathcal{C}(y_{\tau_j:\tau_{j+1}}) + k \beta$ over
/// all partitions with segment lengths $\ge \text{min\_segment\_len}$.
///
/// # Errors
///
/// Returns [`StatsError::InvalidSampleCount`] if `data` is shorter than
/// `min_segment_len`, or [`StatsError::InvalidParameter`] if `penalty <= 0`,
/// `min_segment_len` is invalid for the cost model, `variance_floor <= 0`, or
/// `data` contains non-finite values.
pub fn pelt_changepoints(data: &[f64], options: PeltOptions) -> Result<PeltResult, StatsError> {
    let n = data.len();
    let min_req = match options.cost {
        PeltCost::L2Mean => 1,
        PeltCost::NormalMeanVariance => 2,
    };

    if options.min_segment_len < min_req
        || !options.penalty.is_finite()
        || options.penalty <= 0.0
        || !options.variance_floor.is_finite()
        || options.variance_floor <= 0.0
    {
        return Err(StatsError::InvalidParameter);
    }

    if n < options.min_segment_len {
        return Err(StatsError::InvalidSampleCount);
    }

    if !data.iter().all(|v| v.is_finite()) {
        return Err(StatsError::InvalidParameter);
    }

    // Shift by data[0] to keep prefix sums numerically accurate even for large offsets.
    let shift = data[0];
    let mut pref1 = vec![0.0_f64; n + 1];
    let mut pref2 = vec![0.0_f64; n + 1];

    for i in 0..n {
        let z = data[i] - shift;
        pref1[i + 1] = pref1[i] + z;
        pref2[i + 1] = pref2[i] + z * z;
    }

    let seg_cost = |s: usize, t: usize| -> f64 {
        let len = (t - s) as f64;
        let s1 = pref1[t] - pref1[s];
        let s2 = pref2[t] - pref2[s];
        let sse = (s2 - (s1 * s1) / len).max(0.0);

        match options.cost {
            PeltCost::L2Mean => sse,
            PeltCost::NormalMeanVariance => {
                let var = (sse / len).max(options.variance_floor);
                len * (LN_2PI_PLUS_1 + var.ln())
            }
        }
    };

    let min_len = options.min_segment_len;
    let beta = options.penalty;

    // F[t] = optimal penalized cost for prefix data[0..t], with F[0] = -beta so
    // the very first segment incurs no penalty (total penalty = k * beta).
    let mut dp = vec![f64::INFINITY; n + 1];
    let mut prev = vec![0_usize; n + 1];
    dp[0] = -beta;

    let mut active: Vec<usize> = Vec::with_capacity(64);
    active.push(0);

    for t in min_len..=n {
        // Any split point s = t - min_len becomes newly admissible if dp[s] is finite.
        let cand_new = t - min_len;

        if cand_new > 0 && dp[cand_new].is_finite() {
            active.push(cand_new);
        }

        let mut best_val = f64::INFINITY;
        let mut best_s = 0_usize;

        for &s in &active {
            let val = dp[s] + seg_cost(s, t) + beta;

            if val < best_val {
                best_val = val;
                best_s = s;
            }
        }

        dp[t] = best_val;
        prev[t] = best_s;

        // Exact PELT pruning (Killick et al. 2012, Theorem 3.1, K = 0):
        // since C(s:u) + C(u:t) <= C(s:t) for both L2 and Gaussian NLL,
        // if F(s) + C(s:t) > F(t), s can NEVER be optimal for any future T >= t.
        active.retain(|&s| dp[s] + seg_cost(s, t) <= best_val + 1e-12);
    }

    let mut changepoints = Vec::new();
    let mut cur = prev[n];

    while cur > 0 {
        changepoints.push(cur);
        cur = prev[cur];
    }

    changepoints.reverse();

    let mut boundaries = Vec::with_capacity(changepoints.len() + 2);
    boundaries.push(0);
    boundaries.extend_from_slice(&changepoints);
    boundaries.push(n);

    let mut segment_means = Vec::with_capacity(boundaries.len() - 1);
    let mut segment_variances = Vec::with_capacity(boundaries.len() - 1);

    for win in boundaries.windows(2) {
        let (s, t) = (win[0], win[1]);
        let len = (t - s) as f64;
        let mean_shifted = (pref1[t] - pref1[s]) / len;
        let mean = mean_shifted + shift;
        let mut sse = 0.0_f64;

        for &val in &data[s..t] {
            let d = val - mean;
            sse += d * d;
        }

        segment_means.push(mean);
        segment_variances.push(sse / len);
    }

    Ok(PeltResult {
        changepoints,
        total_cost: dp[n],
        segment_means,
        segment_variances,
    })
}

/// Direction of a Page CUSUM drift alarm.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum CusumDirection {
    /// Positive (upward) mean shift detected ($S_t^+ > h$).
    Upward,
    /// Negative (downward) mean shift detected ($S_t^- > h$).
    Downward,
}

/// Configuration for two-sided Page CUSUM sequential drift detection.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CusumConfig {
    /// Baseline in-control mean $\mu_0$.
    pub target_mean: f64,
    /// Positive baseline standard deviation $\sigma_0 > 0$.
    pub target_std: f64,
    /// Reference allowance (slack) $k > 0$ in units of $\sigma_0$ (default `0.5`,
    /// optimal for detecting a $1\sigma$ mean shift).
    pub allowance_sigma: f64,
    /// Decision threshold $h > 0$ in units of $\sigma_0$ (default `5.0`).
    pub threshold_sigma: f64,
    /// Whether to reset both accumulators to `0` immediately after triggering an
    /// alarm so subsequent shifts can be detected independently (default `true`).
    pub reset_on_alarm: bool,
}

impl CusumConfig {
    /// Construct a standard two-sided CUSUM detector (`k = 0.5 σ`, `h = 5.0 σ`).
    #[must_use]
    pub const fn new(target_mean: f64, target_std: f64) -> Self {
        Self {
            target_mean,
            target_std,
            allowance_sigma: 0.5,
            threshold_sigma: 5.0,
            reset_on_alarm: true,
        }
    }

    /// Override slack `allowance_sigma` and decision threshold `threshold_sigma`.
    #[must_use]
    pub const fn with_thresholds(mut self, allowance_sigma: f64, threshold_sigma: f64) -> Self {
        self.allowance_sigma = allowance_sigma;
        self.threshold_sigma = threshold_sigma;
        self
    }

    /// Control whether accumulators reset to zero after each alarm.
    #[must_use]
    pub const fn with_reset_on_alarm(mut self, reset: bool) -> Self {
        self.reset_on_alarm = reset;
        self
    }
}

/// Single drift alarm emitted by [`cusum_detect`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CusumAlarm {
    /// Sample index where the CUSUM statistic crossed `threshold_sigma`.
    pub index: usize,
    /// Estimated change-point onset index (first sample where the active run left zero).
    pub onset_index: usize,
    /// Direction of the detected mean shift.
    pub direction: CusumDirection,
    /// Standardized CUSUM statistic value ($S_t^+$ or $S_t^-$) at detection.
    pub statistic: f64,
}

/// Full output trace of [`cusum_detect`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CusumResult {
    /// Chronological list of detected shift alarms.
    pub alarms: Vec<CusumAlarm>,
    /// Upper standardized CUSUM trace $S_t^+$ (`len == data.len()`).
    pub upper: Vec<f64>,
    /// Lower standardized CUSUM trace $S_t^-$ (`len == data.len()`).
    pub lower: Vec<f64>,
}

/// Run two-sided standardized Page CUSUM drift detection on `data`.
///
/// # Errors
///
/// Returns [`StatsError::InvalidSampleCount`] if `data` is empty, or
/// [`StatsError::InvalidParameter`] if configuration parameters are non-finite /
/// non-positive or any sample is non-finite.
pub fn cusum_detect(data: &[f64], config: CusumConfig) -> Result<CusumResult, StatsError> {
    if data.is_empty() {
        return Err(StatsError::InvalidSampleCount);
    }

    if !config.target_mean.is_finite()
        || !config.target_std.is_finite()
        || config.target_std <= 0.0
        || !config.allowance_sigma.is_finite()
        || config.allowance_sigma < 0.0
        || !config.threshold_sigma.is_finite()
        || config.threshold_sigma <= 0.0
    {
        return Err(StatsError::InvalidParameter);
    }

    if !data.iter().all(|v| v.is_finite()) {
        return Err(StatsError::InvalidParameter);
    }

    let inv_std = 1.0 / config.target_std;
    let k = config.allowance_sigma;
    let h = config.threshold_sigma;

    let mut upper = Vec::with_capacity(data.len());
    let mut lower = Vec::with_capacity(data.len());
    let mut alarms = Vec::new();

    let mut s_pos = 0.0_f64;
    let mut s_neg = 0.0_f64;
    let mut pos_onset = 0_usize;
    let mut neg_onset = 0_usize;

    for (idx, &y) in data.iter().enumerate() {
        let z = (y - config.target_mean) * inv_std;

        let next_pos = s_pos + z - k;

        if next_pos > 0.0 {
            if s_pos == 0.0 {
                pos_onset = idx;
            }

            s_pos = next_pos;
        } else {
            s_pos = 0.0;
        }

        let next_neg = s_neg - z - k;

        if next_neg > 0.0 {
            if s_neg == 0.0 {
                neg_onset = idx;
            }

            s_neg = next_neg;
        } else {
            s_neg = 0.0;
        }

        upper.push(s_pos);
        lower.push(s_neg);

        if s_pos > h {
            alarms.push(CusumAlarm {
                index: idx,
                onset_index: pos_onset,
                direction: CusumDirection::Upward,
                statistic: s_pos,
            });

            if config.reset_on_alarm {
                s_pos = 0.0;
                s_neg = 0.0;
            }
        } else if s_neg > h {
            alarms.push(CusumAlarm {
                index: idx,
                onset_index: neg_onset,
                direction: CusumDirection::Downward,
                statistic: s_neg,
            });

            if config.reset_on_alarm {
                s_pos = 0.0;
                s_neg = 0.0;
            }
        }
    }

    Ok(CusumResult {
        alarms,
        upper,
        lower,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wasserstein_1d_exact_equal_unequal_and_weighted() {
        let u = [0.0, 1.0, 2.0, 3.0];
        let v_shifted = [2.5, 3.5, 4.5, 5.5];

        let w1 = wasserstein_1d(&u, &v_shifted, 1.0).unwrap();
        let w2 = wasserstein_1d(&u, &v_shifted, 2.0).unwrap();

        assert!((w1 - 2.5).abs() < 1e-14);
        assert!((w2 - 2.5).abs() < 1e-14);

        // Unequal sample sizes: empirical {0, 1} vs {0, 0, 1, 1} have identical distribution!
        let a = [0.0, 1.0];
        let b = [1.0, 0.0, 1.0, 0.0];
        assert!(wasserstein_1d(&a, &b, 1.0).unwrap() < 1e-14);
        assert!(wasserstein_1d(&a, &b, 2.0).unwrap() < 1e-14);

        // Weighted discrete measures: 0.25 at 0, 0.75 at 2 vs 1.0 at 2 -> W1 = 0.25 * 2 = 0.5, W2 = sqrt(0.25 * 4) = 1.0.
        let w1_wt = wasserstein_1d_weighted(&[0.0, 2.0], &[1.0, 3.0], &[2.0], &[5.0], 1.0).unwrap();
        let w2_wt = wasserstein_1d_weighted(&[0.0, 2.0], &[1.0, 3.0], &[2.0], &[5.0], 2.0).unwrap();

        assert!((w1_wt - 0.5).abs() < 1e-14);
        assert!((w2_wt - 1.0).abs() < 1e-14);
    }

    #[test]
    fn sinkhorn_2d_matches_translation_and_debiased_divergence_vanishes() {
        // Two 2D point clouds shifted by (3.0, 4.0) -> exact W_2 = 5.0!
        let x = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        let y = [3.0, 4.0, 4.0, 4.0, 3.0, 5.0, 4.0, 5.0];

        let opts = SinkhornOptions::default()
            .with_regularization(0.01)
            .with_p(2.0)
            .with_convergence(2_000, 1e-11);
        let res = sinkhorn_wasserstein(&x, None, &y, None, 2, opts).unwrap();

        assert!(res.converged, "marginal_error = {}", res.marginal_error);
        assert!(res.marginal_error <= 1e-11);
        assert!(
            (res.wasserstein_distance - 5.0).abs() < 1e-8,
            "got W2 = {}",
            res.wasserstein_distance
        );

        let div_self = sinkhorn_divergence(&x, None, &x, None, 2, opts).unwrap();
        let div_shift = sinkhorn_divergence(&x, None, &y, None, 2, opts).unwrap();

        assert!(div_self < 1e-10, "self divergence = {div_self}");
        assert!(
            (div_shift - 25.0).abs() < 0.05,
            "shifted Sinkhorn divergence = {div_shift}"
        );
    }

    #[test]
    fn pelt_recovers_mean_and_variance_changepoints_and_matches_exact_dp() {
        // 3 clear mean-shift regimes: [0..20] ~ 0.0, [20..45] ~ 4.0, [45..70] ~ -2.0.
        let mut series = Vec::with_capacity(70);

        for i in 0..70 {
            let ripple = 0.08 * ((i as f64) * 1.7).sin();
            let base = if i < 20 {
                0.0
            } else if i < 45 {
                4.0
            } else {
                -2.0
            };
            series.push(base + ripple);
        }

        let opts = PeltOptions::new(PeltCost::L2Mean, 12.0).with_min_segment_len(4);
        let res = pelt_changepoints(&series, opts).unwrap();

        assert_eq!(res.changepoints, vec![20, 45]);
        assert!((res.segment_means[0] - 0.0).abs() < 0.1);
        assert!((res.segment_means[1] - 4.0).abs() < 0.1);
        assert!((res.segment_means[2] + 2.0).abs() < 0.1);

        // Verify PELT exactness against unpruned O(n^2) DP on a noisy sequence.
        let n = 40;
        let noisy: Vec<f64> = (0..n)
            .map(|i| {
                let step = if i < 14 {
                    0.0
                } else if i < 27 {
                    1.8
                } else {
                    0.4
                };
                step + 0.35 * ((i as f64) * 2.3).cos()
            })
            .collect();

        let pelt = pelt_changepoints(&noisy, PeltOptions::new(PeltCost::L2Mean, 3.5)).unwrap();

        // Brute-force O(n^2) dynamic programming without pruning.
        let mut dp = vec![f64::INFINITY; n + 1];
        dp[0] = -3.5;

        for t in 2..=n {
            for s in 0..=(t - 2) {
                if !dp[s].is_finite() {
                    continue;
                }

                let len = (t - s) as f64;
                let mean: f64 = noisy[s..t].iter().sum::<f64>() / len;
                let sse: f64 = noisy[s..t].iter().map(|&v| (v - mean) * (v - mean)).sum();
                let cand = dp[s] + sse + 3.5;

                if cand < dp[t] {
                    dp[t] = cand;
                }
            }
        }

        assert!(
            (pelt.total_cost - dp[n]).abs() < 1e-11,
            "PELT pruned optimal cost! pelt={} vs exact_dp={}",
            pelt.total_cost,
            dp[n]
        );

        // Variance shift at index 30 with constant mean 0: std 0.1 -> std 2.0.
        let mut var_series = Vec::with_capacity(60);

        for i in 0..60 {
            let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
            let amp = if i < 30 { 0.1 } else { 2.0 };
            var_series.push(sign * amp * (1.0 + 0.1 * ((i as f64) * 0.7).sin()));
        }

        let var_res = pelt_changepoints(
            &var_series,
            PeltOptions::new(PeltCost::NormalMeanVariance, 15.0).with_min_segment_len(5),
        )
        .unwrap();

        assert_eq!(var_res.changepoints, vec![30]);
    }

    #[test]
    fn cusum_detects_upward_and_downward_shifts_with_accurate_onset() {
        let mut data = Vec::with_capacity(90);

        // [0..30]: in-control near 0.0, [30..50]: upward shift +2.0, [50..65]: back to 0, [65..90]: downward -2.0.
        for i in 0..90 {
            let jitter = 0.15 * ((i as f64) * 1.9).sin();
            let mean = if (30..50).contains(&i) {
                2.0
            } else if i >= 65 {
                -2.0
            } else {
                0.0
            };
            data.push(mean + jitter);
        }

        let cfg = CusumConfig::new(0.0, 1.0)
            .with_thresholds(0.5, 4.5)
            .with_reset_on_alarm(true);
        let res = cusum_detect(&data, cfg).unwrap();

        assert!(!res.alarms.is_empty());
        assert_eq!(res.alarms[0].direction, CusumDirection::Upward);
        assert!((29..=32).contains(&res.alarms[0].onset_index));
        assert!(res.alarms[0].index >= 30 && res.alarms[0].index <= 36);

        let down = res
            .alarms
            .iter()
            .find(|a| a.direction == CusumDirection::Downward)
            .expect("expected downward shift alarm");

        assert!((64..=67).contains(&down.onset_index));
        assert!(down.index >= 65 && down.index <= 71);
    }
}

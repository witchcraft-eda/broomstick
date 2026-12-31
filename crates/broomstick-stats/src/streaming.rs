//! Streaming tail statistics, online higher-order moments, Dual-Dirac jitter
//! decomposition, and IEEE 1139 oscillator Allan deviation.
//!
//! - [`OnlineHigherMoments`]: Pure `#![no_std]`, zero-alloc Pébay–Terriberry
//!   single-pass numerically stable mean, variance, skewness, excess kurtosis,
//!   min, max, count, with exact associative `merge`.
//! - [`DualDirac`]: Pure `#![no_std]`, zero-alloc tail-Q-factor `RJ`/`DJ`
//!   jitter decomposition with exact probit-space Levenberg–Marquardt
//!   refinement and `tj_at_ber(ber)` extrapolation (e.g. `1e-12`).
//! - [`AllanDeviation`]: Pure `#![no_std]`, zero-alloc $O(N)$ overlapping Allan
//!   deviation (`ODEV`) and modified Allan deviation (`MDEV`) from phase or
//!   fractional-frequency series.
//! - [`TDigest`] (`#[cfg(feature = "alloc")]`): Dunning merging t-digest with
//!   $k_1$ arcsin scale function and fixed pre-allocated buffers guaranteeing
//!   **strictly zero heap allocations** (`alloc_count == 0`) on warm `add`,
//!   `compress`, `quantile`, and `cdf` loops.

#[cfg(feature = "alloc")]
use alloc::vec::Vec;
#[cfg(feature = "alloc")]
use core::f64::consts::PI;

use broomstick_core::special::{normal_cdf, normal_inv_cdf};
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};

use crate::StatsError;

// ============================================================================
// 1. OnlineHigherMoments (Pébay–Terriberry, pure #![no_std], zero-alloc)
// ============================================================================

/// Numerically stable single-pass streaming accumulator for count, min, max,
/// mean, variance, skewness, and excess kurtosis (Pébay 2008 / Terriberry 2007).
///
/// Supports exact associative parallel reduction via [`Self::merge`] with zero
/// heap allocation.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct OnlineHigherMoments {
    count: u64,
    mean: f64,
    m2: f64,
    m3: f64,
    m4: f64,
    min: f64,
    max: f64,
}

impl Default for OnlineHigherMoments {
    fn default() -> Self {
        Self::new()
    }
}

impl OnlineHigherMoments {
    /// Construct an empty moments accumulator.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            count: 0,
            mean: 0.0,
            m2: 0.0,
            m3: 0.0,
            m4: 0.0,
            min: 0.0,
            max: 0.0,
        }
    }

    /// Reset the accumulator to its empty initial state.
    #[inline]
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Push a single finite observation `x` into the running moments in $O(1)$.
    #[inline]
    pub fn push(&mut self, x: f64) {
        if self.count == 0 {
            self.min = x;
            self.max = x;
        } else {
            self.min = self.min.min(x);
            self.max = self.max.max(x);
        }

        let n1 = self.count as f64;
        self.count += 1;
        let n = self.count as f64;

        let delta = x - self.mean;
        let delta_n = delta / n;
        let delta_n2 = delta_n * delta_n;
        let term1 = delta * delta_n * n1;

        self.mean += delta_n;
        self.m4 += term1 * delta_n2 * (n * n - 3.0 * n + 3.0) + 6.0 * delta_n2 * self.m2
            - 4.0 * delta_n * self.m3;
        self.m3 += term1 * delta_n * (n - 2.0) - 3.0 * delta_n * self.m2;
        self.m2 += term1;
    }

    /// Push every observation in `slice`.
    #[inline]
    pub fn extend_slice(&mut self, slice: &[f64]) {
        for &x in slice {
            self.push(x);
        }
    }

    /// Merge two independent accumulators using Pébay's exact pairwise parallel
    /// central-moment identity.
    #[inline]
    #[must_use]
    pub fn merge(&self, other: &Self) -> Self {
        if self.count == 0 {
            return *other;
        }

        if other.count == 0 {
            return *self;
        }

        let na = self.count as f64;
        let nb = other.count as f64;
        let n = na + nb;

        let delta = other.mean - self.mean;
        let delta2 = delta * delta;
        let delta3 = delta2 * delta;
        let delta4 = delta2 * delta2;

        let mean = self.mean + delta * (nb / n);
        let m2 = self.m2 + other.m2 + delta2 * (na * nb / n);
        let m3 = self.m3
            + other.m3
            + delta3 * (na * nb * (na - nb) / (n * n))
            + 3.0 * delta * ((na * other.m2 - nb * self.m2) / n);
        let m4 = self.m4
            + other.m4
            + delta4 * (na * nb * (na * na - na * nb + nb * nb) / (n * n * n))
            + 6.0 * delta2 * ((na * na * other.m2 + nb * nb * self.m2) / (n * n))
            + 4.0 * delta * ((na * other.m3 - nb * self.m3) / n);

        Self {
            count: self.count + other.count,
            mean,
            m2,
            m3,
            m4,
            min: self.min.min(other.min),
            max: self.max.max(other.max),
        }
    }

    /// Number of observations accumulated so far.
    #[inline]
    #[must_use]
    pub const fn count(&self) -> u64 {
        self.count
    }

    /// Minimum observed value, or `None` if empty.
    #[inline]
    #[must_use]
    pub const fn min(&self) -> Option<f64> {
        if self.count == 0 {
            None
        } else {
            Some(self.min)
        }
    }

    /// Maximum observed value, or `None` if empty.
    #[inline]
    #[must_use]
    pub const fn max(&self) -> Option<f64> {
        if self.count == 0 {
            None
        } else {
            Some(self.max)
        }
    }

    /// Sample mean, or `None` if empty.
    #[inline]
    #[must_use]
    pub const fn mean(&self) -> Option<f64> {
        if self.count == 0 {
            None
        } else {
            Some(self.mean)
        }
    }

    /// Unbiased sample variance $M_2 / (n - 1)$, or `None` if $n < 2$.
    #[inline]
    #[must_use]
    pub fn variance(&self) -> Option<f64> {
        if self.count < 2 {
            None
        } else {
            Some(self.m2 / ((self.count - 1) as f64))
        }
    }

    /// Population variance $M_2 / n$, or `None` if empty.
    #[inline]
    #[must_use]
    pub fn population_variance(&self) -> Option<f64> {
        if self.count == 0 {
            None
        } else {
            Some(self.m2 / (self.count as f64))
        }
    }

    /// Sample standard deviation $\sqrt{M_2 / (n - 1)}$, or `None` if $n < 2$.
    #[inline]
    #[must_use]
    pub fn std_dev(&self) -> Option<f64> {
        self.variance().map(|v| v.max(0.0).sqrt())
    }

    /// Population skewness $g_1 = \frac{M_3 / n}{(M_2 / n)^{3/2}}$, or `None`
    /// if $n < 2$ or variance is zero.
    #[inline]
    #[must_use]
    pub fn skewness(&self) -> Option<f64> {
        if self.count < 2 || self.m2 <= 0.0 {
            return None;
        }

        let n = self.count as f64;
        let var = self.m2 / n;

        Some((self.m3 / n) / (var * var.sqrt()))
    }

    /// Bias-corrected Fisher–Pearson sample skewness $G_1$, or `None` if $n < 3$
    /// or variance is zero.
    #[inline]
    #[must_use]
    pub fn sample_skewness(&self) -> Option<f64> {
        if self.count < 3 {
            return None;
        }

        let g1 = self.skewness()?;
        let n = self.count as f64;

        Some(((n * (n - 1.0)).sqrt() / (n - 2.0)) * g1)
    }

    /// Population excess kurtosis $g_2 = \frac{n M_4}{M_2^2} - 3$, or `None`
    /// if $n < 2$ or variance is zero.
    #[inline]
    #[must_use]
    pub fn excess_kurtosis(&self) -> Option<f64> {
        if self.count < 2 || self.m2 <= 0.0 {
            return None;
        }

        let n = self.count as f64;

        Some((n * self.m4) / (self.m2 * self.m2) - 3.0)
    }

    /// Bias-corrected sample excess kurtosis $G_2$, or `None` if $n < 4$ or
    /// variance is zero.
    #[inline]
    #[must_use]
    pub fn sample_excess_kurtosis(&self) -> Option<f64> {
        if self.count < 4 {
            return None;
        }

        let g2 = self.excess_kurtosis()?;
        let n = self.count as f64;

        Some(((n - 1.0) / ((n - 2.0) * (n - 3.0))) * ((n + 1.0) * g2 + 6.0))
    }
}

// ============================================================================
// 2. DualDirac (Tail-Q-Factor RJ/DJ Jitter Decomposition, pure #![no_std])
// ============================================================================

/// Dual-Dirac Gaussian-tail jitter decomposition model (`RJ` RMS random jitter
/// + `DJ` peak-to-peak deterministic jitter) for SerDes / clock eye analysis.
///
/// Models the jitter CDF as an equal-weight bimodal Gaussian convolution:
/// $$F(t) = \frac{1}{2}\Phi\!\left(\frac{t - \mu_L}{\sigma_{\text{RJ}}}\right)
///        + \frac{1}{2}\Phi\!\left(\frac{t - \mu_R}{\sigma_{\text{RJ}}}\right),
/// \qquad \text{DJ}_{\text{pp}} = \mu_R - \mu_L \ge 0.$$
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DualDirac {
    /// Left Dirac peak location $\mu_L$.
    pub mu_left: f64,
    /// Right Dirac peak location $\mu_R \ge \mu_L$.
    pub mu_right: f64,
    /// Random jitter standard deviation $\sigma_{\text{RJ}} > 0$ (RMS).
    pub rj_rms: f64,
    /// Deterministic jitter peak-to-peak $\text{DJ}_{\text{pp}} = \mu_R - \mu_L \ge 0$.
    pub dj_pp: f64,
}

impl DualDirac {
    /// Construct a Dual-Dirac model directly from `(mu_left, mu_right, rj_rms)`.
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::InvalidParameter`] if parameters are non-finite,
    /// `mu_right < mu_left`, or `rj_rms <= 0`.
    pub fn new(mu_left: f64, mu_right: f64, rj_rms: f64) -> Result<Self, StatsError> {
        if !mu_left.is_finite()
            || !mu_right.is_finite()
            || !rj_rms.is_finite()
            || mu_right < mu_left
            || rj_rms <= 0.0
        {
            return Err(StatsError::InvalidParameter);
        }

        Ok(Self {
            mu_left,
            mu_right,
            rj_rms,
            dj_pp: mu_right - mu_left,
        })
    }

    /// Evaluate the exact Dual-Dirac cumulative distribution function $F(t)$.
    #[inline]
    #[must_use]
    pub fn cdf(&self, t: f64) -> f64 {
        let zl = (t - self.mu_left) / self.rj_rms;
        let zr = (t - self.mu_right) / self.rj_rms;

        f64::midpoint(normal_cdf(zl), normal_cdf(zr))
    }

    /// Evaluate the exact Dual-Dirac survival function $S(t) = 1 - F(t)$
    /// without subtractive cancellation in the right tail.
    #[inline]
    #[must_use]
    pub fn sf(&self, t: f64) -> f64 {
        let zl = (t - self.mu_left) / self.rj_rms;
        let zr = (t - self.mu_right) / self.rj_rms;

        f64::midpoint(normal_cdf(-zl), normal_cdf(-zr))
    }

    /// One-sided normal tail multiplier $Q(\text{BER}) = -\Phi^{-1}(\text{BER})$
    /// (e.g. $Q(10^{-12}) \approx 7.0345$, giving $2Q \approx 14.069$).
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::InvalidProbability`] if `ber` is not strictly in `(0, 0.5)`.
    #[inline]
    pub fn q_factor(ber: f64) -> Result<f64, StatsError> {
        if !ber.is_finite() || ber <= 0.0 || ber >= 0.5 {
            return Err(StatsError::InvalidProbability);
        }

        Ok(-normal_inv_cdf(ber))
    }

    /// Total jitter $\text{TJ}(\text{BER}) = \text{DJ}_{\text{pp}} + 2 Q(\text{BER}) \cdot \text{RJ}_{\text{rms}}$
    /// at target bit error rate `ber` (for example `1e-12`).
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::InvalidProbability`] if `ber` is not strictly in `(0, 0.5)`.
    #[inline]
    pub fn tj_at_ber(&self, ber: f64) -> Result<f64, StatsError> {
        let q = Self::q_factor(ber)?;

        Ok(self.dj_pp + 2.0 * q * self.rj_rms)
    }

    /// Fit the Dual-Dirac model from observed left-tail CDF pairs `(t, cdf)`
    /// (`0 < cdf < 0.5`) and right-tail survival pairs `(t, sf)` (`0 < sf < 0.5`).
    ///
    /// Initializes $(\mu_L, \mu_R, \sigma_{\text{RJ}})$ via closed-form Q-scale
    /// linear regression on each tail and refines all three parameters jointly
    /// in probit space via zero-allocation Levenberg–Marquardt.
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::InvalidSampleCount`] if either tail has fewer than
    /// `2` points, [`StatsError::InvalidProbability`] if any tail probability is
    /// outside `(0, 0.5)`, or [`StatsError::InvalidParameter`] if coordinates are
    /// non-finite or degenerate.
    pub fn from_tail_quantiles(
        left_tail: &[(f64, f64)],
        right_tail: &[(f64, f64)],
    ) -> Result<Self, StatsError> {
        if left_tail.len() < 2 || right_tail.len() < 2 {
            return Err(StatsError::InvalidSampleCount);
        }

        for &(t, p) in left_tail {
            if !t.is_finite() {
                return Err(StatsError::InvalidParameter);
            }

            if !p.is_finite() || p <= 0.0 || p >= 0.5 {
                return Err(StatsError::InvalidProbability);
            }
        }

        for &(t, s) in right_tail {
            if !t.is_finite() {
                return Err(StatsError::InvalidParameter);
            }

            if !s.is_finite() || s <= 0.0 || s >= 0.5 {
                return Err(StatsError::InvalidProbability);
            }
        }

        let (mut mu_l, sigma_l) = ols_tail_line(left_tail, false)?;
        let (mut mu_r, sigma_r) = ols_tail_line(right_tail, true)?;

        let mut sigma = f64::midpoint(sigma_l, sigma_r);

        if !sigma.is_finite() || sigma <= 0.0 {
            return Err(StatsError::InvalidParameter);
        }

        if mu_r < mu_l {
            let mid = f64::midpoint(mu_l, mu_r);
            mu_l = mid;
            mu_r = mid;
        }

        // Refine (mu_l, mu_r, sigma) in probit space via 3×3 Levenberg–Marquardt.
        let mut lambda = 1e-3_f64;
        let mut cost = dual_dirac_probit_cost(left_tail, right_tail, mu_l, mu_r, sigma);

        for _ in 0..40 {
            let (jtj, jtr) = dual_dirac_normal_eqs(left_tail, right_tail, mu_l, mu_r, sigma);
            let mut a = jtj;

            for (k, row) in a.iter_mut().enumerate() {
                row[k] += lambda * (1.0 + row[k]);
            }

            let rhs = [-jtr[0], -jtr[1], -jtr[2]];

            let Some(step) = solve_3x3(a, rhs) else {
                lambda *= 10.0;
                continue;
            };

            let mut cand_l = mu_l + step[0];
            let mut cand_r = mu_r + step[1];
            let cand_s = sigma + step[2];

            if !cand_l.is_finite() || !cand_r.is_finite() || !cand_s.is_finite() || cand_s <= 0.0 {
                lambda *= 10.0;
                continue;
            }

            if cand_r < cand_l {
                let mid = f64::midpoint(cand_l, cand_r);
                cand_l = mid;
                cand_r = mid;
            }

            let cand_cost = dual_dirac_probit_cost(left_tail, right_tail, cand_l, cand_r, cand_s);

            if cand_cost < cost {
                let rel_improv = (cost - cand_cost) / (1.0 + cost);
                mu_l = cand_l;
                mu_r = cand_r;
                sigma = cand_s;
                cost = cand_cost;
                lambda = (lambda * 0.3).max(1e-12);

                if rel_improv < 1e-15
                    && (step[0] * step[0] + step[1] * step[1] + step[2] * step[2]).sqrt()
                        < 1e-13 * (1.0 + sigma)
                {
                    break;
                }
            } else {
                lambda = (lambda * 5.0).min(1e12);
            }
        }

        Self::new(mu_l, mu_r, sigma)
    }

    /// Fit the Dual-Dirac model directly from a pre-sorted slice of jitter
    /// samples without heap allocation.
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::InvalidSampleCount`] if `sorted_samples.len() < 64`,
    /// or [`StatsError::InvalidParameter`] if samples are non-finite, unsorted,
    /// or have zero spread.
    pub fn from_sorted_samples(sorted_samples: &[f64]) -> Result<Self, StatsError> {
        const NUM_PTS: usize = 12;

        let n = sorted_samples.len();

        if n < 64 {
            return Err(StatsError::InvalidSampleCount);
        }

        for i in 0..n {
            if !sorted_samples[i].is_finite() {
                return Err(StatsError::InvalidParameter);
            }

            if i > 0 && sorted_samples[i] < sorted_samples[i - 1] {
                return Err(StatsError::InvalidParameter);
            }
        }

        let nf = n as f64;
        let p_min = (1.5 / nf).max(0.001);
        let p_max = 0.15_f64;

        let mut left = [(0.0_f64, 0.0_f64); NUM_PTS];
        let mut right = [(0.0_f64, 0.0_f64); NUM_PTS];
        let log_min = p_min.ln();
        let log_max = p_max.ln();

        for k in 0..NUM_PTS {
            let frac = (k as f64) / ((NUM_PTS - 1) as f64);
            let p = (log_min + frac * (log_max - log_min)).exp();

            let tl = sorted_quantile_linear(sorted_samples, p);
            let tr = sorted_quantile_linear(sorted_samples, 1.0 - p);

            left[k] = (tl, p);
            right[k] = (tr, p);
        }

        Self::from_tail_quantiles(&left, &right)
    }

    /// Fit the Dual-Dirac model from a histogram defined by strictly increasing
    /// `bin_edges` (length `k + 1`) and `counts` (length `k`) with zero heap
    /// allocation.
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::LengthMismatch`] if `bin_edges.len() != counts.len() + 1`,
    /// [`StatsError::InvalidSampleCount`] if total count is zero or fewer than
    /// `2` populated tail bins exist on either side, or [`StatsError::InvalidParameter`]
    /// if `bin_edges` are non-finite or not strictly increasing.
    pub fn from_histogram(bin_edges: &[f64], counts: &[u64]) -> Result<Self, StatsError> {
        const MAX_PTS: usize = 32;

        if bin_edges.len() != counts.len() + 1 {
            return Err(StatsError::LengthMismatch {
                expected: counts.len() + 1,
                actual: bin_edges.len(),
            });
        }

        for i in 0..bin_edges.len() {
            if !bin_edges[i].is_finite() {
                return Err(StatsError::InvalidParameter);
            }

            if i > 0 && bin_edges[i] <= bin_edges[i - 1] {
                return Err(StatsError::InvalidParameter);
            }
        }

        let total: u64 = counts.iter().copied().sum();

        if total == 0 {
            return Err(StatsError::InvalidSampleCount);
        }

        let total_f = total as f64;
        let mut left = [(0.0_f64, 0.0_f64); MAX_PTS];
        let mut right = [(0.0_f64, 0.0_f64); MAX_PTS];
        let mut n_left = 0_usize;
        let mut n_right = 0_usize;

        let mut cum = 0_u64;

        for (i, &c) in counts.iter().enumerate() {
            cum += c;
            let p = (cum as f64) / total_f;

            if c > 0 && p > 0.0 && p <= 0.20 && n_left < MAX_PTS {
                left[n_left] = (bin_edges[i + 1], p);
                n_left += 1;
            }
        }

        let mut surv = 0_u64;

        for (i, &c) in counts.iter().enumerate().rev() {
            surv += c;
            let s = (surv as f64) / total_f;

            if c > 0 && s > 0.0 && s <= 0.20 && n_right < MAX_PTS {
                right[n_right] = (bin_edges[i], s);
                n_right += 1;
            }
        }

        Self::from_tail_quantiles(&left[..n_left], &right[..n_right])
    }
}

fn sorted_quantile_linear(sorted: &[f64], p: f64) -> f64 {
    let n = sorted.len();
    let pos = p * ((n - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(n - 1);
    let frac = pos - (lo as f64);

    sorted[lo] + frac * (sorted[hi] - sorted[lo])
}

/// Closed-form OLS fit of `t = mu + sigma * z` on a tail where `z = ±Phi^{-1}(2 p)`.
fn ols_tail_line(points: &[(f64, f64)], is_right: bool) -> Result<(f64, f64), StatsError> {
    let n = points.len() as f64;
    let mut sum_z = 0.0_f64;
    let mut sum_t = 0.0_f64;

    for &(t, p) in points {
        let p2 = (2.0 * p).clamp(1e-300, 1.0 - 1e-15);
        let z = if is_right {
            -normal_inv_cdf(p2)
        } else {
            normal_inv_cdf(p2)
        };
        sum_z += z;
        sum_t += t;
    }

    let mean_z = sum_z / n;
    let mean_t = sum_t / n;

    let mut s_zz = 0.0_f64;
    let mut s_zt = 0.0_f64;

    for &(t, p) in points {
        let p2 = (2.0 * p).clamp(1e-300, 1.0 - 1e-15);
        let z = if is_right {
            -normal_inv_cdf(p2)
        } else {
            normal_inv_cdf(p2)
        };
        let dz = z - mean_z;
        s_zz += dz * dz;
        s_zt += dz * (t - mean_t);
    }

    if s_zz <= 0.0 {
        return Err(StatsError::InvalidParameter);
    }

    let slope = s_zt / s_zz;
    let intercept = mean_t - slope * mean_z;

    if !slope.is_finite() || !intercept.is_finite() || slope <= 0.0 {
        return Err(StatsError::InvalidParameter);
    }

    Ok((intercept, slope))
}

fn dual_dirac_probit_residual_and_jac(
    t: f64,
    prob: f64,
    is_right: bool,
    mu_l: f64,
    mu_r: f64,
    sigma: f64,
) -> (f64, [f64; 3]) {
    let zl = (t - mu_l) / sigma;
    let zr = (t - mu_r) / sigma;

    let (pred_p, sign) = if is_right {
        (f64::midpoint(normal_cdf(-zl), normal_cdf(-zr)), 1.0_f64)
    } else {
        (f64::midpoint(normal_cdf(zl), normal_cdf(zr)), -1.0_f64)
    };

    let pred_p_clamped = pred_p.clamp(1e-300, 1.0 - 1e-15);
    let q_pred = normal_inv_cdf(pred_p_clamped);
    let q_obs = normal_inv_cdf(prob);
    let res = q_pred - q_obs;

    // Ratio phi(z) / phi(q_pred) = exp(0.5 * (q_pred^2 - z^2)) avoids tail underflow.
    let inv_2s = 0.5 / sigma;
    let ratio_l = (0.5 * (q_pred * q_pred - zl * zl))
        .clamp(-700.0, 700.0)
        .exp();
    let ratio_r = (0.5 * (q_pred * q_pred - zr * zr))
        .clamp(-700.0, 700.0)
        .exp();

    let d_mu_l = sign * inv_2s * ratio_l;
    let d_mu_r = sign * inv_2s * ratio_r;
    let d_sigma = sign * inv_2s * (zl * ratio_l + zr * ratio_r);

    (res, [d_mu_l, d_mu_r, d_sigma])
}

fn dual_dirac_probit_cost(
    left: &[(f64, f64)],
    right: &[(f64, f64)],
    mu_l: f64,
    mu_r: f64,
    sigma: f64,
) -> f64 {
    let mut sum = 0.0_f64;

    for &(t, p) in left {
        let (r, _) = dual_dirac_probit_residual_and_jac(t, p, false, mu_l, mu_r, sigma);
        sum += r * r;
    }

    for &(t, s) in right {
        let (r, _) = dual_dirac_probit_residual_and_jac(t, s, true, mu_l, mu_r, sigma);
        sum += r * r;
    }

    0.5 * sum
}

fn dual_dirac_normal_eqs(
    left: &[(f64, f64)],
    right: &[(f64, f64)],
    mu_l: f64,
    mu_r: f64,
    sigma: f64,
) -> ([[f64; 3]; 3], [f64; 3]) {
    let mut jtj = [[0.0_f64; 3]; 3];
    let mut jtr = [0.0_f64; 3];

    for &(t, p) in left {
        let (r, j) = dual_dirac_probit_residual_and_jac(t, p, false, mu_l, mu_r, sigma);

        for a in 0..3 {
            jtr[a] += j[a] * r;

            for b in 0..3 {
                jtj[a][b] += j[a] * j[b];
            }
        }
    }

    for &(t, s) in right {
        let (r, j) = dual_dirac_probit_residual_and_jac(t, s, true, mu_l, mu_r, sigma);

        for a in 0..3 {
            jtr[a] += j[a] * r;

            for b in 0..3 {
                jtj[a][b] += j[a] * j[b];
            }
        }
    }

    (jtj, jtr)
}

fn solve_3x3(mut a: [[f64; 3]; 3], mut b: [f64; 3]) -> Option<[f64; 3]> {
    for k in 0..3 {
        let mut piv = k;
        let mut max_abs = a[k][k].abs();

        for (i, row) in a.iter().enumerate().skip(k + 1) {
            let v = row[k].abs();

            if v > max_abs {
                max_abs = v;
                piv = i;
            }
        }

        if !max_abs.is_finite() || max_abs <= 1e-18 {
            return None;
        }

        if piv != k {
            a.swap(k, piv);
            b.swap(k, piv);
        }

        let diag = a[k][k];

        for i in (k + 1)..3 {
            let factor = a[i][k] / diag;
            a[i][k] = 0.0;

            for j in (k + 1)..3 {
                a[i][j] -= factor * a[k][j];
            }

            b[i] -= factor * b[k];
        }
    }

    let mut x = [0.0_f64; 3];

    for k in (0..3).rev() {
        let mut rhs = b[k];

        for j in (k + 1)..3 {
            rhs -= a[k][j] * x[j];
        }

        let val = rhs / a[k][k];

        if !val.is_finite() {
            return None;
        }

        x[k] = val;
    }

    Some(x)
}

// ============================================================================
// 3. AllanDeviation (Overlapping & Modified Allan Deviation, pure #![no_std])
// ============================================================================

/// Single averaging-time evaluation from [`AllanDeviation`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AllanPoint {
    /// Averaging time $\tau = m \tau_0$.
    pub tau: f64,
    /// Integer averaging stride $m \ge 1$.
    pub stride: usize,
    /// Allan variance $\sigma_y^2(\tau)$ (or $\operatorname{Mod}\sigma_y^2(\tau)$).
    pub variance: f64,
    /// Allan deviation $\sigma_y(\tau) = \sqrt{\sigma_y^2(\tau)}$.
    pub deviation: f64,
    /// Number of overlapping terms averaged in the estimator.
    pub sample_pairs: usize,
}

/// IEEE Std 1139 overlapping Allan deviation (`ODEV`) and modified Allan
/// deviation (`MDEV`) estimators for oscillator phase and frequency stability.
///
/// All core routines run in $O(N)$ time with zero heap allocations and pure
/// `#![no_std]` compatibility.
#[derive(Clone, Copy, Debug, Default)]
pub struct AllanDeviation;

impl AllanDeviation {
    /// Compute the overlapping Allan variance & deviation at stride `m`
    /// ($\tau = m \tau_0$) from a phase (time-error) series `phase` sampled at
    /// interval `tau0 > 0`.
    ///
    /// $$\sigma_y^2(m \tau_0) = \frac{1}{2 m^2 \tau_0^2 (N - 2m)}
    /// \sum_{i=0}^{N - 2m - 1} \left(x_{i+2m} - 2 x_{i+m} + x_i\right)^2.$$
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::InvalidParameter`] if `tau0 <= 0` / non-finite,
    /// `stride == 0`, or any sample is non-finite; returns
    /// [`StatsError::InvalidSampleCount`] if `phase.len() < 2 * stride + 1`.
    pub fn overlapping_from_phase(
        phase: &[f64],
        tau0: f64,
        stride: usize,
    ) -> Result<AllanPoint, StatsError> {
        validate_allan_inputs(phase, tau0, stride)?;

        let n = phase.len();
        let min_len = stride
            .checked_mul(2)
            .and_then(|v| v.checked_add(1))
            .ok_or(StatsError::InvalidSampleCount)?;

        if n < min_len {
            return Err(StatsError::InvalidSampleCount);
        }

        let pairs = n - 2 * stride;
        let mut sum_sq = 0.0_f64;

        for i in 0..pairs {
            let d = phase[i + 2 * stride] - 2.0 * phase[i + stride] + phase[i];
            sum_sq += d * d;
        }

        let tau = (stride as f64) * tau0;
        let variance = sum_sq / (2.0 * tau * tau * (pairs as f64));

        Ok(AllanPoint {
            tau,
            stride,
            variance,
            deviation: variance.max(0.0).sqrt(),
            sample_pairs: pairs,
        })
    }

    /// Compute the overlapping Allan variance & deviation at stride `m`
    /// ($\tau = m \tau_0$) from a fractional-frequency series `freq` sampled
    /// at interval `tau0 > 0` in $O(N)$ time using sliding sums.
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::InvalidParameter`] if `tau0 <= 0` / non-finite,
    /// `stride == 0`, or any sample is non-finite; returns
    /// [`StatsError::InvalidSampleCount`] if `freq.len() < 2 * stride`.
    pub fn overlapping_from_frequency(
        freq: &[f64],
        tau0: f64,
        stride: usize,
    ) -> Result<AllanPoint, StatsError> {
        validate_allan_inputs(freq, tau0, stride)?;

        let n = freq.len();
        let min_len = stride
            .checked_mul(2)
            .ok_or(StatsError::InvalidSampleCount)?;

        if n < min_len {
            return Err(StatsError::InvalidSampleCount);
        }

        let pairs = n - 2 * stride + 1;
        let m = stride;
        let mut s_prev: f64 = freq[..m].iter().copied().sum();
        let mut s_next: f64 = freq[m..(2 * m)].iter().copied().sum();
        let mut sum_sq = (s_next - s_prev) * (s_next - s_prev);

        for k in 1..pairs {
            s_prev += freq[k + m - 1] - freq[k - 1];
            s_next += freq[k + 2 * m - 1] - freq[k + m - 1];
            let diff = s_next - s_prev;
            sum_sq += diff * diff;
        }

        let mf = m as f64;
        let variance = sum_sq / (2.0 * mf * mf * (pairs as f64));
        let tau = mf * tau0;

        Ok(AllanPoint {
            tau,
            stride,
            variance,
            deviation: variance.max(0.0).sqrt(),
            sample_pairs: pairs,
        })
    }

    /// Compute the modified Allan variance & deviation (`MDEV`) at stride `m`
    /// ($\tau = m \tau_0$) from a phase (time-error) series `phase` sampled at
    /// interval `tau0 > 0` in $O(N)$ time with zero heap allocation.
    ///
    /// $$\operatorname{Mod}\sigma_y^2(m\tau_0) =
    /// \frac{1}{2 m^4 \tau_0^2 (N - 3m + 1)}
    /// \sum_{j=0}^{N - 3m} \left[\sum_{i=j}^{j+m-1} (x_{i+2m} - 2 x_{i+m} + x_i)\right]^2.$$
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::InvalidParameter`] if `tau0 <= 0` / non-finite,
    /// `stride == 0`, or any sample is non-finite; returns
    /// [`StatsError::InvalidSampleCount`] if `phase.len() < 3 * stride`.
    pub fn modified_from_phase(
        phase: &[f64],
        tau0: f64,
        stride: usize,
    ) -> Result<AllanPoint, StatsError> {
        validate_allan_inputs(phase, tau0, stride)?;

        let n = phase.len();
        let min_len = stride
            .checked_mul(3)
            .ok_or(StatsError::InvalidSampleCount)?;

        if n < min_len {
            return Err(StatsError::InvalidSampleCount);
        }

        let m = stride;
        let pairs = n - 3 * m + 1;
        let mut inner = 0.0_f64;

        for i in 0..m {
            inner += phase[i + 2 * m] - 2.0 * phase[i + m] + phase[i];
        }

        let mut sum_sq = inner * inner;

        for j in 1..pairs {
            let add_idx = j + m - 1;
            let rem_idx = j - 1;
            let d_add = phase[add_idx + 2 * m] - 2.0 * phase[add_idx + m] + phase[add_idx];
            let d_rem = phase[rem_idx + 2 * m] - 2.0 * phase[rem_idx + m] + phase[rem_idx];

            inner += d_add - d_rem;
            sum_sq += inner * inner;
        }

        let mf = m as f64;
        let tau = mf * tau0;
        let variance = sum_sq / (2.0 * mf * mf * tau * tau * (pairs as f64));

        Ok(AllanPoint {
            tau,
            stride,
            variance,
            deviation: variance.max(0.0).sqrt(),
            sample_pairs: pairs,
        })
    }

    /// Compute the modified Allan variance & deviation (`MDEV`) at stride `m`
    /// ($\tau = m \tau_0$) from a fractional-frequency series `freq` sampled at
    /// interval `tau0 > 0` in $O(N)$ time with zero heap allocation.
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::InvalidParameter`] if `tau0 <= 0` / non-finite,
    /// `stride == 0`, or any sample is non-finite; returns
    /// [`StatsError::InvalidSampleCount`] if `freq.len() < 3 * stride - 1`.
    pub fn modified_from_frequency(
        freq: &[f64],
        tau0: f64,
        stride: usize,
    ) -> Result<AllanPoint, StatsError> {
        validate_allan_inputs(freq, tau0, stride)?;

        let n = freq.len();
        let min_len = stride
            .checked_mul(3)
            .and_then(|v| v.checked_sub(1))
            .ok_or(StatsError::InvalidSampleCount)?;

        if n < min_len {
            return Err(StatsError::InvalidSampleCount);
        }

        let m = stride;
        let pairs = n - (3 * m - 1) + 1;

        // Maintain d_i = S_{i+m} - S_i where S_i = sum_{r=0}^{m-1} freq[i + r].
        // Initialize sliding sums at both the leading edge (add_i = m - 1) and
        // trailing edge (rem_i = 0) of the inner window of width m.
        let mut s_lead_lo: f64 = freq[..m].iter().copied().sum();
        let mut s_lead_hi: f64 = freq[m..(2 * m)].iter().copied().sum();

        let mut s_trail_lo = s_lead_lo;
        let mut s_trail_hi = s_lead_hi;

        let mut inner = s_lead_hi - s_lead_lo;

        for i in 1..m {
            s_lead_lo += freq[i + m - 1] - freq[i - 1];
            s_lead_hi += freq[i + 2 * m - 1] - freq[i + m - 1];
            inner += s_lead_hi - s_lead_lo;
        }

        let mut sum_sq = inner * inner;

        for j in 1..pairs {
            let d_rem = s_trail_hi - s_trail_lo;

            let lead = j + m - 1;
            s_lead_lo += freq[lead + m - 1] - freq[lead - 1];
            s_lead_hi += freq[lead + 2 * m - 1] - freq[lead + m - 1];
            let d_add = s_lead_hi - s_lead_lo;

            inner += d_add - d_rem;
            sum_sq += inner * inner;

            s_trail_lo += freq[j + m - 1] - freq[j - 1];
            s_trail_hi += freq[j + 2 * m - 1] - freq[j + m - 1];
        }

        let mf = m as f64;
        let mf4 = mf * mf * mf * mf;
        let variance = sum_sq / (2.0 * mf4 * (pairs as f64));
        let tau = mf * tau0;

        Ok(AllanPoint {
            tau,
            stride,
            variance,
            deviation: variance.max(0.0).sqrt(),
            sample_pairs: pairs,
        })
    }

    /// Evaluate overlapping Allan deviation over caller-supplied `strides` into
    /// `out` with zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::LengthMismatch`] if `strides.len() != out.len()`,
    /// or propagates errors from [`Self::overlapping_from_frequency`].
    pub fn overlapping_from_frequency_into(
        freq: &[f64],
        tau0: f64,
        strides: &[usize],
        out: &mut [AllanPoint],
    ) -> Result<(), StatsError> {
        if strides.len() != out.len() {
            return Err(StatsError::LengthMismatch {
                expected: strides.len(),
                actual: out.len(),
            });
        }

        for (&m, slot) in strides.iter().zip(out.iter_mut()) {
            *slot = Self::overlapping_from_frequency(freq, tau0, m)?;
        }

        Ok(())
    }
}

fn validate_allan_inputs(data: &[f64], tau0: f64, stride: usize) -> Result<(), StatsError> {
    if !tau0.is_finite() || tau0 <= 0.0 || stride == 0 {
        return Err(StatsError::InvalidParameter);
    }

    if !data.iter().all(|v| v.is_finite()) {
        return Err(StatsError::InvalidParameter);
    }

    Ok(())
}

// ============================================================================
// 4. TDigest (Dunning Merging t-Digest with k1 Scale, zero warm allocs)
// ============================================================================

/// Weighted centroid inside a [`TDigest`].
#[cfg(feature = "alloc")]
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct Centroid {
    mean: f64,
    weight: f64,
}

/// Dunning merging t-digest using the $k_1$ arcsin scale function for accurate
/// streaming quantile and extreme-tail estimation ($q = 10^{-3}, 10^{-4}, \dots$).
///
/// Pre-allocates fixed-capacity centroid, staging, and sort-scratch buffers at
/// construction (and restores them on `serde` deserialization) so that warm
/// [`Self::add`], [`Self::add_weighted`], [`Self::compress`], [`Self::quantile`],
/// and [`Self::cdf`] loops perform **strictly zero heap allocations** (`alloc_count == 0`).
#[cfg(feature = "alloc")]
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct TDigest {
    compression: f64,
    buffer_capacity: usize,
    centroids: Vec<Centroid>,
    unmerged: Vec<Centroid>,
    #[cfg_attr(feature = "serde", serde(skip_serializing))]
    scratch: Vec<Centroid>,
    total_weight: f64,
    unmerged_weight: f64,
    min: f64,
    max: f64,
    reverse_merge: bool,
}

#[cfg(all(feature = "alloc", feature = "serde"))]
#[derive(serde::Deserialize)]
struct TDigestRepr {
    compression: f64,
    #[serde(default)]
    buffer_capacity: Option<usize>,
    centroids: Vec<Centroid>,
    unmerged: Vec<Centroid>,
    total_weight: f64,
    unmerged_weight: f64,
    min: f64,
    max: f64,
    reverse_merge: bool,
}

#[cfg(all(feature = "alloc", feature = "serde"))]
impl<'de> serde::Deserialize<'de> for TDigest {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let repr = TDigestRepr::deserialize(deserializer)?;

        if !repr.compression.is_finite() || repr.compression < 10.0 {
            return Err(serde::de::Error::custom(
                "TDigest compression must be finite and >= 10.0",
            ));
        }

        if !repr.total_weight.is_finite()
            || repr.total_weight < 0.0
            || !repr.unmerged_weight.is_finite()
            || repr.unmerged_weight < 0.0
            || !repr.min.is_finite()
            || !repr.max.is_finite()
        {
            return Err(serde::de::Error::custom(
                "TDigest weights and extrema must be finite",
            ));
        }

        let default_max_c = (repr.compression.ceil() as usize) + 16;
        let default_buf_cap = (default_max_c * 5).max(512);
        let buffer_capacity = repr
            .buffer_capacity
            .unwrap_or(default_buf_cap)
            .max(32)
            .max(repr.unmerged.len());
        let max_centroids = ((repr.compression.ceil() as usize) + 32).max(repr.centroids.len());

        let mut centroids = repr.centroids;

        if centroids.capacity() < max_centroids {
            centroids.reserve_exact(max_centroids - centroids.len());
        }

        let mut unmerged = repr.unmerged;

        if unmerged.capacity() < buffer_capacity {
            unmerged.reserve_exact(buffer_capacity - unmerged.len());
        }

        let scratch = Vec::with_capacity(centroids.capacity() + unmerged.capacity());

        Ok(Self {
            compression: repr.compression,
            buffer_capacity,
            centroids,
            unmerged,
            scratch,
            total_weight: repr.total_weight,
            unmerged_weight: repr.unmerged_weight,
            min: repr.min,
            max: repr.max,
            reverse_merge: repr.reverse_merge,
        })
    }
}

#[cfg(feature = "alloc")]
impl TDigest {
    /// Construct a new merging t-digest with compression parameter $\delta \ge 10$
    /// (commonly `100.0`–`500.0`) and automatic fixed staging buffer capacity.
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::InvalidParameter`] if `compression` is non-finite
    /// or `< 10.0`.
    pub fn new(compression: f64) -> Result<Self, StatsError> {
        if !compression.is_finite() || compression < 10.0 {
            return Err(StatsError::InvalidParameter);
        }

        let max_centroids = (compression.ceil() as usize) + 16;
        let buffer_capacity = (max_centroids * 5).max(512);

        Self::with_buffer_capacity(compression, buffer_capacity)
    }

    /// Configured fixed unmerged staging buffer capacity (used for zero-allocation warm updates).
    #[inline]
    #[must_use]
    pub const fn buffer_capacity(&self) -> usize {
        self.buffer_capacity
    }

    /// Construct a merging t-digest with an explicit fixed unmerged staging
    /// buffer capacity `buffer_capacity >= 32`.
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::InvalidParameter`] if `compression` is non-finite
    /// or `< 10.0`, or [`StatsError::InvalidSampleCount`] if `buffer_capacity < 32`.
    pub fn with_buffer_capacity(
        compression: f64,
        buffer_capacity: usize,
    ) -> Result<Self, StatsError> {
        if !compression.is_finite() || compression < 10.0 {
            return Err(StatsError::InvalidParameter);
        }

        if buffer_capacity < 32 {
            return Err(StatsError::InvalidSampleCount);
        }

        // Dunning k1(q) = (delta / (2*pi)) * asin(2q - 1) spans [-delta/4, +delta/4]
        // (length delta/2). Because no two adjacent emitted centroids can have combined
        // k-span <= 1, compressed centroid count is strictly bounded by ceil(delta) + 2.
        let max_centroids = (compression.ceil() as usize) + 32;
        let centroids = Vec::with_capacity(max_centroids);
        let unmerged = Vec::with_capacity(buffer_capacity);
        let scratch = Vec::with_capacity(centroids.capacity() + unmerged.capacity());

        Ok(Self {
            compression,
            buffer_capacity,
            centroids,
            unmerged,
            scratch,
            total_weight: 0.0,
            unmerged_weight: 0.0,
            min: 0.0,
            max: 0.0,
            reverse_merge: false,
        })
    }

    /// Compression parameter $\delta$.
    #[inline]
    #[must_use]
    pub const fn compression(&self) -> f64 {
        self.compression
    }

    /// Total weight (observation count for unit-weight updates) ingested so far.
    #[inline]
    #[must_use]
    pub const fn total_weight(&self) -> f64 {
        self.total_weight + self.unmerged_weight
    }

    /// Number of currently compressed centroids.
    #[inline]
    #[must_use]
    pub fn centroid_count(&self) -> usize {
        self.centroids.len()
    }

    /// Minimum observed value, or `None` if empty.
    #[inline]
    #[must_use]
    pub fn min(&self) -> Option<f64> {
        if self.total_weight() == 0.0 {
            None
        } else {
            Some(self.min)
        }
    }

    /// Maximum observed value, or `None` if empty.
    #[inline]
    #[must_use]
    pub fn max(&self) -> Option<f64> {
        if self.total_weight() == 0.0 {
            None
        } else {
            Some(self.max)
        }
    }

    /// Clear all ingested observations while retaining pre-allocated buffers
    /// (zero heap allocations).
    #[inline]
    pub fn reset(&mut self) {
        self.centroids.clear();
        self.unmerged.clear();
        self.scratch.clear();
        self.total_weight = 0.0;
        self.unmerged_weight = 0.0;
        self.min = 0.0;
        self.max = 0.0;
        self.reverse_merge = false;
    }

    /// Add a single unit-weight finite observation with zero heap allocation.
    #[inline]
    pub fn add(&mut self, value: f64) {
        self.add_weighted(value, 1.0);
    }

    /// Add a weighted observation (`weight > 0`, finite) with zero heap allocation.
    ///
    /// Ignores non-finite values or non-positive weights.
    #[inline]
    pub fn add_weighted(&mut self, value: f64, weight: f64) {
        if !value.is_finite() || !weight.is_finite() || weight <= 0.0 {
            return;
        }

        if self.total_weight() == 0.0 {
            self.min = value;
            self.max = value;
        } else {
            if value < self.min {
                self.min = value;
            }

            if value > self.max {
                self.max = value;
            }
        }

        if self.unmerged.len() == self.unmerged.capacity() {
            self.compress();
        }

        self.unmerged.push(Centroid {
            mean: value,
            weight,
        });
        self.unmerged_weight += weight;
    }

    /// Merge all staged unmerged observations into the compressed centroids
    /// using an in-place zero-allocation unstable sort and the $k_1$ arcsin
    /// scale function.
    pub fn compress(&mut self) {
        if self.unmerged.is_empty() {
            return;
        }

        self.scratch.clear();
        self.scratch.extend_from_slice(&self.centroids);
        self.scratch.extend_from_slice(&self.unmerged);
        self.unmerged.clear();

        let new_total = self.total_weight + self.unmerged_weight;
        self.total_weight = new_total;
        self.unmerged_weight = 0.0;

        // `sort_unstable_by` is strictly in-place (zero heap allocations).
        self.scratch
            .sort_unstable_by(|a, b| a.mean.total_cmp(&b.mean));

        if self.reverse_merge {
            self.scratch.reverse();
        }

        self.reverse_merge = !self.reverse_merge;
        self.centroids.clear();

        let Some(&first) = self.scratch.first() else {
            return;
        };

        let mut cur_mean = first.mean;
        let mut cur_weight = first.weight;
        let mut weight_so_far = 0.0_f64;
        let mut k_limit = self.scale_k(0.0) + 1.0;

        for idx in 1..self.scratch.len() {
            let next = self.scratch[idx];
            let proposed = cur_weight + next.weight;
            let q_next = (weight_so_far + proposed) / new_total;

            // Never overflow pre-allocated centroid capacity.
            let at_cap = self.centroids.len() + 1 >= self.centroids.capacity();

            if self.scale_k(q_next) <= k_limit || at_cap {
                cur_mean += (next.mean - cur_mean) * (next.weight / proposed);
                cur_weight = proposed;
            } else {
                self.centroids.push(Centroid {
                    mean: cur_mean,
                    weight: cur_weight,
                });
                weight_so_far += cur_weight;
                k_limit = self.scale_k(weight_so_far / new_total) + 1.0;
                cur_mean = next.mean;
                cur_weight = next.weight;
            }
        }

        self.centroids.push(Centroid {
            mean: cur_mean,
            weight: cur_weight,
        });

        // Ensure ascending order after alternating reverse-sweep passes.
        if !self.reverse_merge {
            self.centroids.reverse();
        }
    }

    /// Merge another [`TDigest`] into `self` with zero heap allocations.
    pub fn merge(&mut self, other: &mut Self) {
        other.compress();

        if other.total_weight() == 0.0 {
            return;
        }

        let was_empty = self.total_weight() == 0.0;

        for &c in &other.centroids {
            self.add_weighted(c.mean, c.weight);
        }

        if was_empty {
            self.min = other.min;
            self.max = other.max;
        } else {
            if other.min < self.min {
                self.min = other.min;
            }

            if other.max > self.max {
                self.max = other.max;
            }
        }
    }

    /// Estimate the quantile at cumulative probability `q` in `[0, 1]` with
    /// zero heap allocation.
    ///
    /// Compresses any staged samples in place before evaluating.
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::InvalidProbability`] if `q` is `NaN` or outside
    /// `[0, 1]`, or [`StatsError::InvalidSampleCount`] if the digest is empty.
    pub fn quantile(&mut self, q: f64) -> Result<f64, StatsError> {
        if q.is_nan() || !(0.0..=1.0).contains(&q) {
            return Err(StatsError::InvalidProbability);
        }

        self.compress();

        let n = self.centroids.len();

        if n == 0 || self.total_weight <= 0.0 {
            return Err(StatsError::InvalidSampleCount);
        }

        if n == 1 {
            return Ok(self.centroids[0].mean);
        }

        if q == 0.0 {
            return Ok(self.min);
        }

        if q == 1.0 {
            return Ok(self.max);
        }

        let index = q * self.total_weight;
        let first = self.centroids[0];

        if index < 0.5 * first.weight {
            if first.weight <= 1.0 {
                return Ok(self.min);
            }

            let frac = index / (0.5 * first.weight);

            return Ok(self.min + frac * (first.mean - self.min));
        }

        let last = self.centroids[n - 1];

        if self.total_weight - index < 0.5 * last.weight {
            if last.weight <= 1.0 {
                return Ok(self.max);
            }

            let frac = (self.total_weight - index) / (0.5 * last.weight);

            return Ok(self.max - frac * (self.max - last.mean));
        }

        let mut cum = 0.5 * first.weight;

        for i in 0..(n - 1) {
            let c0 = self.centroids[i];
            let c1 = self.centroids[i + 1];
            let dw = f64::midpoint(c0.weight, c1.weight);

            if cum + dw >= index {
                let frac = if dw > 0.0 { (index - cum) / dw } else { 0.5 };

                return Ok(c0.mean + frac * (c1.mean - c0.mean));
            }

            cum += dw;
        }

        Ok(last.mean)
    }

    /// Estimate the empirical CDF $F(x) = P(X \le x)$ with zero heap allocation.
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::InvalidParameter`] if `x` is `NaN`, or
    /// [`StatsError::InvalidSampleCount`] if the digest is empty.
    pub fn cdf(&mut self, x: f64) -> Result<f64, StatsError> {
        if x.is_nan() {
            return Err(StatsError::InvalidParameter);
        }

        self.compress();

        let n = self.centroids.len();

        if n == 0 || self.total_weight <= 0.0 {
            return Err(StatsError::InvalidSampleCount);
        }

        if x < self.min {
            return Ok(0.0);
        }

        if x >= self.max {
            return Ok(1.0);
        }

        if n == 1 {
            return Ok(if x < self.centroids[0].mean { 0.0 } else { 1.0 });
        }

        let first = self.centroids[0];

        if x < first.mean {
            let span = first.mean - self.min;
            let frac = if span > 0.0 {
                (x - self.min) / span
            } else {
                0.5
            };

            return Ok((frac * 0.5 * first.weight) / self.total_weight);
        }

        let mut cum = 0.5 * first.weight;

        for i in 0..(n - 1) {
            let c0 = self.centroids[i];
            let c1 = self.centroids[i + 1];
            let dw = f64::midpoint(c0.weight, c1.weight);

            if x < c1.mean {
                let span = c1.mean - c0.mean;
                let frac = if span > 0.0 {
                    (x - c0.mean) / span
                } else {
                    0.5
                };

                return Ok((cum + frac * dw) / self.total_weight);
            }

            cum += dw;
        }

        let last = self.centroids[n - 1];
        let span = self.max - last.mean;
        let frac = if span > 0.0 {
            (x - last.mean) / span
        } else {
            0.5
        };

        Ok((self.total_weight - 0.5 * last.weight + frac * 0.5 * last.weight) / self.total_weight)
    }

    #[inline]
    fn scale_k(&self, q: f64) -> f64 {
        let clamped = (2.0 * q - 1.0).clamp(-1.0, 1.0);

        (self.compression / (2.0 * PI)) * clamped.asin()
    }
}

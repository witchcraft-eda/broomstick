//! Order statistics, streaming $P^2$ quantiles, exact empirical quantiles,
//! rank correlations (Spearman $\rho$, Kendall $\tau_b$), and normality
//! goodness-of-fit tests (Kolmogorov–Smirnov and Anderson–Darling).
//!
//! [`P2Quantile`] is pure `#![no_std]` with zero heap allocations; exact sorted
//! quantiles, rank correlations, and goodness-of-fit tests require `alloc`.

#[cfg(feature = "alloc")]
use alloc::vec;
#[cfg(feature = "alloc")]
use alloc::vec::Vec;

#[cfg(feature = "alloc")]
use broomstick_core::special::normal_cdf;
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};

use crate::StatsError;
#[cfg(feature = "alloc")]
use crate::{ContinuousDistribution, Normal};

/// Streaming, zero-allocation piecewise-parabolic ($P^2$) quantile estimator
/// (Jain & Chlamtac, 1985) using constant $O(1)$ memory (5 markers).
///
/// Supports arbitrary target quantiles $p \in (0, 1)$, streaming [`Self::update`],
/// and combining independent streams via [`Self::merge`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct P2Quantile {
    p: f64,
    count: u64,
    /// Marker heights q[0..5] (sorted after 5 observations).
    q: [f64; 5],
    /// Actual integer marker positions n[0..5] (1-indexed).
    n: [f64; 5],
    /// Desired fractional marker positions n'[0..5].
    n_prime: [f64; 5],
    /// Desired position increments dn'[0..5].
    dn: [f64; 5],
}

impl P2Quantile {
    /// Construct a streaming $P^2$ estimator for quantile $p \in (0, 1)$.
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::InvalidProbability`] if `p` is non-finite or outside `(0, 1)`.
    pub fn new(p: f64) -> Result<Self, StatsError> {
        if !p.is_finite() || p <= 0.0 || p >= 1.0 {
            return Err(StatsError::InvalidProbability);
        }

        Ok(Self {
            p,
            count: 0,
            q: [0.0; 5],
            n: [1.0, 2.0, 3.0, 4.0, 5.0],
            n_prime: [1.0, 1.0 + 2.0 * p, 1.0 + 4.0 * p, 3.0 + 2.0 * p, 5.0],
            dn: [0.0, 0.5 * p, p, f64::midpoint(1.0, p), 1.0],
        })
    }

    /// Target quantile probability $p \in (0, 1)$.
    #[inline]
    #[must_use]
    pub const fn quantile_prob(&self) -> f64 {
        self.p
    }

    /// Total number of finite samples ingested so far.
    #[inline]
    #[must_use]
    pub const fn count(&self) -> u64 {
        self.count
    }

    /// Ingest a single finite observation `x` in $O(1)$ time and zero allocations.
    /// Non-finite inputs are ignored.
    pub fn update(&mut self, x: f64) {
        if !x.is_finite() {
            return;
        }

        if self.count < 5 {
            self.q[self.count as usize] = x;
            self.count += 1;

            if self.count == 5 {
                // Sort the initial 5 markers with a tiny insertion sort.
                for i in 1..5 {
                    let key = self.q[i];
                    let mut j = i;

                    while j > 0 && self.q[j - 1] > key {
                        self.q[j] = self.q[j - 1];
                        j -= 1;
                    }

                    self.q[j] = key;
                }
            }

            return;
        }

        self.count += 1;

        let k = if x < self.q[0] {
            self.q[0] = x;
            0_usize
        } else if x < self.q[1] {
            0
        } else if x < self.q[2] {
            1
        } else if x < self.q[3] {
            2
        } else if x <= self.q[4] {
            3
        } else {
            self.q[4] = x;
            3
        };

        for slot in self.n.iter_mut().skip(k + 1) {
            *slot += 1.0;
        }

        for i in 0..5 {
            self.n_prime[i] += self.dn[i];
        }

        for i in 1..4 {
            let d = self.n_prime[i] - self.n[i];

            if (d >= 1.0 && self.n[i + 1] - self.n[i] > 1.0)
                || (d <= -1.0 && self.n[i - 1] - self.n[i] < -1.0)
            {
                let d_sign = if d >= 0.0 { 1.0 } else { -1.0 };
                let q_parabolic = self.parabolic(i, d_sign);

                if self.q[i - 1] < q_parabolic && q_parabolic < self.q[i + 1] {
                    self.q[i] = q_parabolic;
                } else {
                    self.q[i] = self.linear(i, d_sign);
                }

                self.n[i] += d_sign;
            }
        }
    }

    #[inline]
    fn parabolic(&self, i: usize, d: f64) -> f64 {
        let nm1 = self.n[i] - self.n[i - 1];
        let np1 = self.n[i + 1] - self.n[i];
        let span = self.n[i + 1] - self.n[i - 1];
        let term1 = (nm1 + d) * (self.q[i + 1] - self.q[i]) / np1;
        let term2 = (np1 - d) * (self.q[i] - self.q[i - 1]) / nm1;

        self.q[i] + (d / span) * (term1 + term2)
    }

    #[inline]
    fn linear(&self, i: usize, d: f64) -> f64 {
        let idx = if d > 0.0 { i + 1 } else { i - 1 };
        self.q[i] + d * (self.q[idx] - self.q[i]) / (self.n[idx] - self.n[i])
    }

    /// Current quantile estimate, or `None` if no samples have been observed.
    #[must_use]
    pub fn estimate(&self) -> Option<f64> {
        if self.count == 0 {
            return None;
        }

        if self.count < 5 {
            let k = self.count as usize;
            let mut small = [0.0_f64; 5];
            small[..k].copy_from_slice(&self.q[..k]);

            for i in 1..k {
                let key = small[i];
                let mut j = i;

                while j > 0 && small[j - 1] > key {
                    small[j] = small[j - 1];
                    j -= 1;
                }

                small[j] = key;
            }

            let pos = self.p * ((k - 1) as f64);
            let lo = pos as usize;
            let hi = (lo + 1).min(k - 1);
            let frac = pos - (lo as f64);

            return Some(small[lo] + frac * (small[hi] - small[lo]));
        }

        Some(self.q[2])
    }

    /// Approximate CDF rank (in `[0, count]`) at value `x` from this estimator's
    /// 5 piecewise-linear markers.
    fn approx_rank(&self, x: f64) -> f64 {
        if self.count == 0 {
            return 0.0;
        }

        if self.count < 5 {
            let mut r = 0.0_f64;

            for &v in self.q.iter().take(self.count as usize) {
                if v <= x {
                    r += 1.0;
                }
            }

            return r;
        }

        if x <= self.q[0] {
            return 0.0;
        }

        if x >= self.q[4] {
            return self.count as f64;
        }

        for i in 0..4 {
            if x <= self.q[i + 1] {
                let dx = self.q[i + 1] - self.q[i];
                let frac = if dx == 0.0 { 0.5 } else { (x - self.q[i]) / dx };
                return (self.n[i] - 1.0) + frac * (self.n[i + 1] - self.n[i]);
            }
        }

        self.count as f64
    }

    /// Merge another [`P2Quantile`] estimator with the same target `p` into `self`
    /// in $O(1)$ space by inverting the combined piecewise-linear empirical CDF.
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::InvalidParameter`] if the two estimators target different quantiles.
    pub fn merge(&mut self, other: &Self) -> Result<(), StatsError> {
        if (self.p - other.p).abs() > 1e-12 {
            return Err(StatsError::InvalidParameter);
        }

        if other.count == 0 {
            return Ok(());
        }

        if self.count == 0 {
            *self = *other;
            return Ok(());
        }

        if other.count < 5 {
            for &v in other.q.iter().take(other.count as usize) {
                self.update(v);
            }

            return Ok(());
        }

        if self.count < 5 {
            let mut merged = *other;

            for &v in self.q.iter().take(self.count as usize) {
                merged.update(v);
            }

            *self = merged;
            return Ok(());
        }

        // Both estimators have >= 5 observations: combine piecewise-linear marker CDFs.
        let total = self.count + other.count;
        let total_f = total as f64;
        let lo = self.q[0].min(other.q[0]);
        let hi = self.q[4].max(other.q[4]);
        let targets = [0.0, 0.5 * self.p, self.p, f64::midpoint(1.0, self.p), 1.0];

        let mut new_q = [lo, lo, lo, lo, hi];

        for idx in 1..4 {
            let target_rank = targets[idx] * total_f;
            let mut a = lo;
            let mut b = hi;

            for _ in 0..48 {
                let mid = a.midpoint(b);
                let r = self.approx_rank(mid) + other.approx_rank(mid);

                if r < target_rank {
                    a = mid;
                } else {
                    b = mid;
                }
            }

            new_q[idx] = a.midpoint(b);
        }

        self.count = total;
        self.q = new_q;

        for i in 0..5 {
            let pos = 1.0 + targets[i] * (total_f - 1.0);
            self.n[i] = pos.round().clamp(1.0, total_f);
            self.n_prime[i] = pos;
        }

        Ok(())
    }
}

/// Exact empirical quantile on a **sorted** finite slice using Hyndman–Fan Type 7
/// linear interpolation (`p * (n - 1)`, matching NumPy/SciPy/R defaults).
///
/// # Errors
///
/// Rejects empty slices or `p` outside `[0, 1]`.
pub fn quantile_sorted(sorted: &[f64], p: f64) -> Result<f64, StatsError> {
    if sorted.is_empty() {
        return Err(StatsError::InvalidSampleCount);
    }

    if !p.is_finite() || !(0.0..=1.0).contains(&p) {
        return Err(StatsError::InvalidProbability);
    }

    let n = sorted.len();

    if n == 1 {
        return Ok(sorted[0]);
    }

    let pos = p * ((n - 1) as f64);
    let lo = (pos as usize).min(n - 1);
    let hi = (lo + 1).min(n - 1);
    let frac = pos - (lo as f64);

    Ok(sorted[lo] + frac * (sorted[hi] - sorted[lo]))
}

/// Exact empirical quantile on an unsorted slice (clones & sorts internally).
///
/// # Errors
///
/// Rejects empty slices, non-finite samples, or `p` outside `[0, 1]`.
#[cfg(feature = "alloc")]
pub fn quantile_unsorted(data: &[f64], p: f64) -> Result<f64, StatsError> {
    if data.is_empty() {
        return Err(StatsError::InvalidSampleCount);
    }

    if !data.iter().all(|v| v.is_finite()) {
        return Err(StatsError::InvalidParameter);
    }

    let mut sorted = data.to_vec();
    sorted.sort_by(f64::total_cmp);
    quantile_sorted(&sorted, p)
}

/// Compute 1-based fractional average ranks of `data` (assigning the average rank
/// to tied values).
///
/// # Errors
///
/// Rejects empty slices or non-finite values.
#[cfg(feature = "alloc")]
pub fn average_ranks(data: &[f64]) -> Result<Vec<f64>, StatsError> {
    if data.is_empty() {
        return Err(StatsError::InvalidSampleCount);
    }

    if !data.iter().all(|v| v.is_finite()) {
        return Err(StatsError::InvalidParameter);
    }

    let n = data.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| data[a].total_cmp(&data[b]));

    let mut ranks = vec![0.0_f64; n];
    let mut i = 0_usize;

    while i < n {
        let mut j = i + 1;

        while j < n && data[order[j]] == data[order[i]] {
            j += 1;
        }

        // Average 1-based rank across indices i..j is 0.5 * ((i + 1) + j).
        let avg_rank = 0.5 * ((i + 1 + j) as f64);

        for &idx in &order[i..j] {
            ranks[idx] = avg_rank;
        }

        i = j;
    }

    Ok(ranks)
}

/// Spearman rank correlation coefficient $\rho_s \in [-1, 1]$ with exact tie
/// handling via average ranks.
///
/// # Errors
///
/// Rejects mismatched lengths, fewer than 2 samples, non-finite inputs, or
/// constant slices (zero rank variance).
#[cfg(feature = "alloc")]
pub fn spearman_correlation(x: &[f64], y: &[f64]) -> Result<f64, StatsError> {
    if x.len() != y.len() {
        return Err(StatsError::LengthMismatch {
            expected: x.len(),
            actual: y.len(),
        });
    }

    if x.len() < 2 {
        return Err(StatsError::InvalidSampleCount);
    }

    let rx = average_ranks(x)?;
    let ry = average_ranks(y)?;
    let n = x.len() as f64;
    let mean = f64::midpoint(n, 1.0);

    let mut cov = 0.0_f64;
    let mut vx = 0.0_f64;
    let mut vy = 0.0_f64;

    for (&a, &b) in rx.iter().zip(ry.iter()) {
        let da = a - mean;
        let db = b - mean;
        cov += da * db;
        vx += da * da;
        vy += db * db;
    }

    if vx == 0.0 || vy == 0.0 {
        return Err(StatsError::InvalidParameter);
    }

    Ok((cov / (vx * vy).sqrt()).clamp(-1.0, 1.0))
}

/// Tie-adjusted Kendall's $\tau_b \in [-1, 1]$ rank correlation coefficient.
///
/// # Errors
///
/// Rejects mismatched lengths, fewer than 2 samples, non-finite inputs, or
/// constant slices.
#[cfg(feature = "alloc")]
pub fn kendall_tau_b(x: &[f64], y: &[f64]) -> Result<f64, StatsError> {
    if x.len() != y.len() {
        return Err(StatsError::LengthMismatch {
            expected: x.len(),
            actual: y.len(),
        });
    }

    let n = x.len();

    if n < 2 {
        return Err(StatsError::InvalidSampleCount);
    }

    if !x.iter().all(|v| v.is_finite()) || !y.iter().all(|v| v.is_finite()) {
        return Err(StatsError::InvalidParameter);
    }

    let mut concordant = 0_i64;
    let mut discordant = 0_i64;
    let mut ties_x = 0_i64;
    let mut ties_y = 0_i64;

    for i in 0..n {
        for j in (i + 1)..n {
            let dx = x[i] - x[j];
            let dy = y[i] - y[j];

            if dx == 0.0 && dy == 0.0 {
                continue;
            } else if dx == 0.0 {
                ties_x += 1;
            } else if dy == 0.0 {
                ties_y += 1;
            } else if (dx > 0.0) == (dy > 0.0) {
                concordant += 1;
            } else {
                discordant += 1;
            }
        }
    }

    let n_c = (concordant + discordant + ties_x) as f64;
    let n_d = (concordant + discordant + ties_y) as f64;

    if n_c == 0.0 || n_d == 0.0 {
        return Err(StatsError::InvalidParameter);
    }

    Ok((((concordant - discordant) as f64) / (n_c * n_d).sqrt()).clamp(-1.0, 1.0))
}

/// Result of a one-sample Kolmogorov–Smirnov goodness-of-fit test ([`ks_test_normal`]).
#[cfg(feature = "alloc")]
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct KsTestResult {
    /// Two-sided supremum distance $D_n = \sup_x |F_n(x) - F(x)|$.
    pub statistic: f64,
    /// Two-sided asymptotic $p$-value (Stephens-modified Kolmogorov distribution).
    pub p_value: f64,
    /// Sample count $n$.
    pub sample_size: usize,
}

/// One-sample two-sided Kolmogorov–Smirnov test against a specified [`Normal`]
/// distribution (with known mean and standard deviation).
///
/// # Errors
///
/// Rejects empty or non-finite samples.
#[cfg(feature = "alloc")]
pub fn ks_test_normal(data: &[f64], dist: Normal) -> Result<KsTestResult, StatsError> {
    if data.is_empty() {
        return Err(StatsError::InvalidSampleCount);
    }

    if !data.iter().all(|v| v.is_finite()) {
        return Err(StatsError::InvalidParameter);
    }

    let mut sorted = data.to_vec();
    sorted.sort_by(f64::total_cmp);

    let n = sorted.len();
    let nf = n as f64;
    let mut d_max = 0.0_f64;

    for (i, &x) in sorted.iter().enumerate() {
        let f_x = dist.cdf(x);
        let d_plus = ((i + 1) as f64) / nf - f_x;
        let d_minus = f_x - (i as f64) / nf;
        d_max = d_max.max(d_plus).max(d_minus);
    }

    // Stephens-corrected Kolmogorov survival function Q_KS(lambda).
    let sqrt_n = nf.sqrt();
    let lambda = (sqrt_n + 0.12 + 0.11 / sqrt_n) * d_max;
    let p_value = if lambda <= 0.0 {
        1.0
    } else if lambda > 8.0 {
        0.0
    } else {
        let mut sum = 0.0_f64;

        for k in 1_i32..=100 {
            let kf = f64::from(k);
            let term = (-2.0 * kf * kf * lambda * lambda).exp();

            if k % 2 == 1 {
                sum += term;
            } else {
                sum -= term;
            }

            if term <= 1e-16 * sum.abs().max(1e-30) {
                break;
            }
        }

        (2.0 * sum).clamp(0.0, 1.0)
    };

    Ok(KsTestResult {
        statistic: d_max,
        p_value,
        sample_size: n,
    })
}

/// Result of a composite Anderson–Darling normality test ([`anderson_darling_normal`]).
#[cfg(feature = "alloc")]
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AndersonDarlingResult {
    /// Raw Anderson–Darling statistic $A^2$.
    pub statistic: f64,
    /// Finite-sample Stephens-adjusted statistic $A^{*2} = A^2 (1 + 0.75/n + 2.25/n^2)$.
    pub adjusted_statistic: f64,
    /// Approximate composite normality $p$-value (D'Agostino & Stephens, 1986).
    pub p_value: f64,
    /// Sample count $n$.
    pub sample_size: usize,
}

/// Composite Anderson–Darling normality test with unknown mean and variance
/// estimated from `data` (Stephens, 1986).
///
/// More sensitive to heavy/light tail departures than Kolmogorov–Smirnov, making
/// it well suited for screening SPICE Monte Carlo data for non-Gaussian tails.
///
/// # Errors
///
/// Rejects fewer than 4 samples, non-finite inputs, or zero sample variance.
#[cfg(feature = "alloc")]
pub fn anderson_darling_normal(data: &[f64]) -> Result<AndersonDarlingResult, StatsError> {
    let n = data.len();

    if n < 4 {
        return Err(StatsError::InvalidSampleCount);
    }

    if !data.iter().all(|v| v.is_finite()) {
        return Err(StatsError::InvalidParameter);
    }

    let nf = n as f64;
    let mean = data.iter().sum::<f64>() / nf;
    let var = data
        .iter()
        .map(|&x| {
            let d = x - mean;
            d * d
        })
        .sum::<f64>()
        / (nf - 1.0);

    if var <= 0.0 || !var.is_finite() {
        return Err(StatsError::InvalidParameter);
    }

    let std_dev = var.sqrt();
    let mut z: Vec<f64> = data.iter().map(|&x| (x - mean) / std_dev).collect();
    z.sort_by(f64::total_cmp);

    let mut s = 0.0_f64;

    for i in 0..n {
        let f_lo = normal_cdf(z[i]).clamp(1e-300, 1.0 - 1e-16);
        let f_hi = normal_cdf(-z[n - 1 - i]).clamp(1e-300, 1.0 - 1e-16);
        let w = (2 * i + 1) as f64;
        s += w * (f_lo.ln() + f_hi.ln());
    }

    let a2 = (-nf - s / nf).max(0.0);
    let a2_star = a2 * (1.0 + 0.75 / nf + 2.25 / (nf * nf));

    // D'Agostino & Stephens (1986) Table 4.9 composite-normality p-value approximation.
    let p_value = if a2_star >= 13.0 {
        0.0
    } else if a2_star >= 0.6 {
        (1.2937 - 5.709 * a2_star + 0.0186 * a2_star * a2_star).exp()
    } else if a2_star >= 0.34 {
        (0.9177 - 4.279 * a2_star - 1.38 * a2_star * a2_star).exp()
    } else if a2_star >= 0.2 {
        1.0 - (-8.318 + 42.796 * a2_star - 59.938 * a2_star * a2_star).exp()
    } else {
        1.0 - (-13.436 + 101.14 * a2_star - 223.73 * a2_star * a2_star).exp()
    }
    .clamp(0.0, 1.0);

    Ok(AndersonDarlingResult {
        statistic: a2,
        adjusted_statistic: a2_star,
        p_value,
        sample_size: n,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn p2_streaming_quantile_and_merge_track_true_quantiles() {
        let mut p2_full = P2Quantile::new(0.9).unwrap();
        let mut p2_a = P2Quantile::new(0.9).unwrap();
        let mut p2_b = P2Quantile::new(0.9).unwrap();

        // Deterministic stratified standard normal quantiles across 1000 points.
        for i in 0..1000_usize {
            let u = (((i * 2_654_435_761_usize) % 1000) as f64 + 0.5) / 1000.0;
            let x = broomstick_core::special::normal_inv_cdf(u);

            p2_full.update(x);

            if i < 500 {
                p2_a.update(x);
            } else {
                p2_b.update(x);
            }
        }

        let true_q90 = broomstick_core::special::normal_inv_cdf(0.9);
        assert!((p2_full.estimate().unwrap() - true_q90).abs() < 0.08);

        p2_a.merge(&p2_b).unwrap();
        assert_eq!(p2_a.count(), 1000);
        assert!((p2_a.estimate().unwrap() - true_q90).abs() < 0.12);
    }

    #[cfg(feature = "alloc")]
    #[test]
    fn rank_correlations_and_normality_tests_behave_as_expected() {
        let x = [1.0, 2.0, 2.0, 4.0, 5.0];
        let y = [10.0, 20.0, 30.0, 40.0, 50.0];

        assert_eq!(average_ranks(&x).unwrap(), vec![1.0, 2.5, 2.5, 4.0, 5.0]);
        assert!(spearman_correlation(&x, &y).unwrap() > 0.95);
        assert!(kendall_tau_b(&x, &y).unwrap() > 0.9);
        assert!(
            (spearman_correlation(&[1.0, 2.0, 3.0], &[3.0, 2.0, 1.0]).unwrap() + 1.0).abs() < 1e-14
        );
        assert!((kendall_tau_b(&[1.0, 2.0, 3.0], &[3.0, 2.0, 1.0]).unwrap() + 1.0).abs() < 1e-14);

        // Stratified Gaussian sample passes both KS and Anderson–Darling with high p-value.
        let n = 200_usize;
        let gaussian: Vec<f64> = (0..n)
            .map(|i| broomstick_core::special::normal_inv_cdf((i as f64 + 0.5) / (n as f64)))
            .collect();

        let ks = ks_test_normal(&gaussian, Normal::standard()).unwrap();
        let ad = anderson_darling_normal(&gaussian).unwrap();

        assert!(ks.p_value > 0.5, "Gaussian KS p_value={}", ks.p_value);
        assert!(ad.p_value > 0.5, "Gaussian AD p_value={}", ad.p_value);

        // Exponential sample strongly rejected by both KS and Anderson–Darling!
        let exp_data: Vec<f64> = (0..n)
            .map(|i| -((i as f64 + 0.5) / (n as f64)).ln())
            .collect();

        let ks_exp = ks_test_normal(&exp_data, Normal::new(1.0, 1.0).unwrap()).unwrap();
        let ad_exp = anderson_darling_normal(&exp_data).unwrap();

        assert!(ks_exp.p_value < 0.01);
        assert!(ad_exp.p_value < 1e-4);
    }
}

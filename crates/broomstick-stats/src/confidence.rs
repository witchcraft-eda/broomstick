//! Exact binomial yield confidence intervals (Clopper–Pearson, Wilson score,
//! Agresti–Coull) and sample-size calculators for target failure rates and
//! process capability ($C_{pk}$) bounds.
//!
//! Pure `#![no_std]` with `#![forbid(unsafe_code)]`.

use broomstick_core::special::{betaincinv, normal_inv_cdf};
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};

use crate::StatsError;

/// Two-sided confidence interval for a binomial proportion or yield rate.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ConfidenceInterval {
    /// Lower confidence bound in `[0, 1]`.
    pub lower: f64,
    /// Upper confidence bound in `[0, 1]`.
    pub upper: f64,
    /// Observed sample proportion `successes / trials`.
    pub point_estimate: f64,
    /// Nominal two-sided confidence level $1 - \alpha \in (0, 1)$.
    pub confidence: f64,
}

#[inline]
fn validate_binomial(successes: u64, trials: u64, confidence: f64) -> Result<f64, StatsError> {
    if trials == 0 {
        return Err(StatsError::InvalidSampleCount);
    }

    if successes > trials {
        return Err(StatsError::InvalidParameter);
    }

    if !confidence.is_finite() || confidence <= 0.0 || confidence >= 1.0 {
        return Err(StatsError::InvalidProbability);
    }

    Ok(1.0 - confidence)
}

/// Exact Clopper–Pearson two-sided binomial confidence interval using exact
/// regularized incomplete Beta quantile inversion (`betaincinv`).
///
/// Guarantees conservative coverage $\ge \text{confidence}$ for every `(successes, trials)`,
/// including zero-failure (`successes == 0` or `successes == trials`) high-sigma sign-off.
///
/// # Errors
///
/// Rejects `trials == 0`, `successes > trials`, or `confidence` outside `(0, 1)`.
pub fn clopper_pearson(
    successes: u64,
    trials: u64,
    confidence: f64,
) -> Result<ConfidenceInterval, StatsError> {
    let alpha = validate_binomial(successes, trials, confidence)?;
    let half_alpha = 0.5 * alpha;
    let k = successes as f64;
    let n = trials as f64;

    let lower = if successes == 0 {
        0.0
    } else if successes == trials {
        // Exact lower bound for k == n: (alpha / 2)^(1 / n) = exp(ln(alpha/2) / n).
        (half_alpha.ln() / n).exp()
    } else {
        betaincinv(k, n - k + 1.0, half_alpha)
    };

    let upper = if successes == trials {
        1.0
    } else if successes == 0 {
        // Exact upper bound for k == 0: 1 - (alpha / 2)^(1 / n) = -expm1(ln(alpha/2) / n).
        -(half_alpha.ln() / n).exp_m1()
    } else {
        // Symmetry avoids 1 - half_alpha cancellation near 1:
        // betaincinv(k+1, n-k, 1 - a/2) == 1 - betaincinv(n-k, k+1, a/2).
        1.0 - betaincinv(n - k, k + 1.0, half_alpha)
    };

    Ok(ConfidenceInterval {
        lower: lower.clamp(0.0, 1.0),
        upper: upper.clamp(0.0, 1.0),
        point_estimate: k / n,
        confidence,
    })
}

/// Wilson score two-sided binomial confidence interval.
///
/// # Errors
///
/// Rejects `trials == 0`, `successes > trials`, or `confidence` outside `(0, 1)`.
pub fn wilson_interval(
    successes: u64,
    trials: u64,
    confidence: f64,
) -> Result<ConfidenceInterval, StatsError> {
    let alpha = validate_binomial(successes, trials, confidence)?;
    let z = -normal_inv_cdf(0.5 * alpha);
    let z2 = z * z;
    let n = trials as f64;
    let p_hat = (successes as f64) / n;

    let denom = 1.0 + z2 / n;
    let center = (p_hat + 0.5 * z2 / n) / denom;
    let half = (z / denom) * ((p_hat * (1.0 - p_hat) + 0.25 * z2 / n) / n).sqrt();

    Ok(ConfidenceInterval {
        lower: (center - half).clamp(0.0, 1.0),
        upper: (center + half).clamp(0.0, 1.0),
        point_estimate: p_hat,
        confidence,
    })
}

/// Agresti–Coull two-sided binomial confidence interval.
///
/// # Errors
///
/// Rejects `trials == 0`, `successes > trials`, or `confidence` outside `(0, 1)`.
pub fn agresti_coull_interval(
    successes: u64,
    trials: u64,
    confidence: f64,
) -> Result<ConfidenceInterval, StatsError> {
    let alpha = validate_binomial(successes, trials, confidence)?;
    let z = -normal_inv_cdf(0.5 * alpha);
    let z2 = z * z;
    let n = trials as f64;
    let k = successes as f64;

    let n_tilde = n + z2;
    let p_tilde = (k + 0.5 * z2) / n_tilde;
    let half = z * (p_tilde * (1.0 - p_tilde) / n_tilde).sqrt();

    Ok(ConfidenceInterval {
        lower: (p_tilde - half).clamp(0.0, 1.0),
        upper: (p_tilde + half).clamp(0.0, 1.0),
        point_estimate: k / n,
        confidence,
    })
}

/// Minimum sample count $N$ required so that observing **zero failures** certifies
/// a true failure rate $p < \text{max\_failure\_rate}$ at one-sided confidence
/// `confidence` (generalized Rule of Three):
///
/// $$N = \left\lceil \frac{\ln(1 - \text{confidence})}{\ln(1 - \text{max\_failure\_rate})} \right\rceil$$
///
/// # Errors
///
/// Rejects `max_failure_rate` or `confidence` outside `(0, 1)`.
pub fn sample_size_zero_failures(
    max_failure_rate: f64,
    confidence: f64,
) -> Result<u64, StatsError> {
    if !max_failure_rate.is_finite()
        || max_failure_rate <= 0.0
        || max_failure_rate >= 1.0
        || !confidence.is_finite()
        || confidence <= 0.0
        || confidence >= 1.0
    {
        return Err(StatsError::InvalidProbability);
    }

    let n = ((-confidence).ln_1p() / (-max_failure_rate).ln_1p()).ceil();

    if !n.is_finite() || n > (u64::MAX as f64) {
        return Err(StatsError::InvalidParameter);
    }

    Ok((n as u64).max(1))
}

/// Minimum sample count $N$ for a two-sided binomial confidence interval around
/// expected proportion `p_est` to have half-width at most `half_width` at level
/// `confidence` (normal/Wilson approximation).
///
/// # Errors
///
/// Rejects `p_est` outside `[0, 1]`, `half_width <= 0`, or `confidence` outside `(0, 1)`.
pub fn sample_size_binomial_margin(
    p_est: f64,
    half_width: f64,
    confidence: f64,
) -> Result<u64, StatsError> {
    if !p_est.is_finite()
        || !(0.0..=1.0).contains(&p_est)
        || !half_width.is_finite()
        || half_width <= 0.0
        || half_width >= 1.0
        || !confidence.is_finite()
        || confidence <= 0.0
        || confidence >= 1.0
    {
        return Err(StatsError::InvalidProbability);
    }

    let z = -normal_inv_cdf(0.5 * (1.0 - confidence));
    let p = if p_est == 0.0 || p_est == 1.0 {
        0.5
    } else {
        p_est
    };
    let n = (z * z * p * (1.0 - p) / (half_width * half_width)).ceil();

    if !n.is_finite() || n > (u64::MAX as f64) {
        return Err(StatsError::InvalidParameter);
    }

    Ok((n as u64).max(1))
}

/// Minimum sample count $N$ required so that an estimated process capability
/// $\hat{C}_{pk} = \text{target\_cpk}$ achieves a one-sided lower confidence
/// bound of at least `lower_cpk_bound` at confidence level `confidence`
/// (Zhang–Stenback–Wardrop / Bissell variance approximation):
///
/// $$\hat{C}_{pk} - z_{1-\alpha} \sqrt{\frac{1}{9 N} + \frac{\hat{C}_{pk}^2}{2 (N - 1)}} \ge C_{pk,\min}$$
///
/// # Errors
///
/// Rejects non-positive `target_cpk`, `lower_cpk_bound >= target_cpk`, or
/// `confidence` outside `(0, 1)`.
pub fn sample_size_cpk(
    target_cpk: f64,
    lower_cpk_bound: f64,
    confidence: f64,
) -> Result<u64, StatsError> {
    if !target_cpk.is_finite()
        || !lower_cpk_bound.is_finite()
        || target_cpk <= 0.0
        || lower_cpk_bound <= 0.0
        || lower_cpk_bound >= target_cpk
    {
        return Err(StatsError::InvalidParameter);
    }

    if !confidence.is_finite() || confidence <= 0.0 || confidence >= 1.0 {
        return Err(StatsError::InvalidProbability);
    }

    let z = -normal_inv_cdf(1.0 - confidence);
    let margin = target_cpk - lower_cpk_bound;
    let target_var = (margin / z) * (margin / z);

    // Solve 1/(9n) + cpk^2/(2(n-1)) <= target_var directly via closed-form quadratic.
    let a = 1.0 / 9.0;
    let b = 0.5 * target_cpk * target_cpk;
    let mut n = ((a + b) / target_var).ceil().max(2.0) as u64;

    while (a / (n as f64) + b / ((n - 1) as f64)) > target_var {
        n = n.checked_add(1).ok_or(StatsError::InvalidParameter)?;
    }

    Ok(n)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clopper_pearson_wilson_and_agresti_coull_match_exact_references() {
        // Exact 95% Clopper–Pearson for k = 0, n = 100: upper = 1 - 0.025^(1/100) ≈ 0.03621669264517642.
        let cp0 = clopper_pearson(0, 100, 0.95).unwrap();
        assert_eq!(cp0.lower, 0.0);
        assert!((cp0.upper - 0.036_216_692_645_176_42).abs() < 1e-14);

        // Exact 60-digit 95% Clopper–Pearson for k = 7, n = 20:
        let cp = clopper_pearson(7, 20, 0.95).unwrap();
        assert!((cp.lower - 0.153_909_204_784_541_15).abs() < 1e-13);
        assert!((cp.upper - 0.592_188_534_532_828_2).abs() < 1e-13);

        // Wilson and Agresti–Coull bracket point estimate cleanly and are narrower than exact CP.
        let w = wilson_interval(7, 20, 0.95).unwrap();
        let ac = agresti_coull_interval(7, 20, 0.95).unwrap();

        assert!(w.lower > cp.lower && w.upper < cp.upper);
        assert!(w.lower < 0.35 && 0.35 < w.upper);
        assert!(ac.lower < 0.35 && 0.35 < ac.upper);

        // Rule of three: 95% confidence for p < 0.01 requires ceil(ln(0.05)/ln(0.99)) = 299 samples.
        assert_eq!(sample_size_zero_failures(0.01, 0.95).unwrap(), 299);

        // High-sigma Cpk = 1.67 with 95% LCB >= 1.33.
        let n_cpk = sample_size_cpk(1.67, 1.33, 0.95).unwrap();
        assert!((30..=50).contains(&n_cpk), "unexpected n_cpk={n_cpk}");
    }
}

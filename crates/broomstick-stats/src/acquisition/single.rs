#[cfg(feature = "alloc")]
use alloc::vec;
#[cfg(feature = "alloc")]
use alloc::vec::Vec;

use broomstick_core::special::normal_cdf;
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Arithmetic as _, Elementary as _, Float as _};

use crate::StatsError;

#[cfg(feature = "alloc")]
use super::log_normal_cdf_with_deriv;
use super::{AcquisitionValue, HALF_LN_TAU, ObjectiveSense, laplace_tail_cf, normal_pdf};

/// $\text{PI}(\mu, \sigma) = \Phi\!\left(\frac{s(\mu - f^*) - \xi}{\sigma}\right)$.
///
/// # Errors
///
/// Rejects non-finite inputs, negative `std`, or negative `jitter`.
pub fn probability_of_improvement(
    mean: f64,
    std: f64,
    best: f64,
    jitter: f64,
    sense: ObjectiveSense,
) -> Result<AcquisitionValue, StatsError> {
    if !mean.is_finite()
        || !std.is_finite()
        || !best.is_finite()
        || !jitter.is_finite()
        || std < 0.0
        || jitter < 0.0
    {
        return Err(StatsError::InvalidParameter);
    }

    let s = sense.sign();
    let imp = s * (mean - best) - jitter;

    if std == 0.0 {
        let value = if imp > 0.0 { 1.0 } else { 0.0 };
        return Ok(AcquisitionValue {
            value,
            d_mean: 0.0,
            d_std: 0.0,
        });
    }

    let z = imp / std;
    let pdf = normal_pdf(z);

    Ok(AcquisitionValue {
        value: normal_cdf(z),
        d_mean: s * pdf / std,
        d_std: -z * pdf / std,
    })
}

/// Upper / Lower Confidence Bound (`UCB`) oriented for maximization:
/// $\text{UCB}(\mu, \sigma) = s \mu + \kappa \sigma$ where $s = +1$ for
/// [`ObjectiveSense::Maximize`] and $s = -1$ for [`ObjectiveSense::Minimize`].
///
/// # Errors
///
/// Rejects non-finite inputs, negative `std`, or negative exploration weight `kappa`.
pub fn ucb(
    mean: f64,
    std: f64,
    kappa: f64,
    sense: ObjectiveSense,
) -> Result<AcquisitionValue, StatsError> {
    if !mean.is_finite() || !std.is_finite() || !kappa.is_finite() || std < 0.0 || kappa < 0.0 {
        return Err(StatsError::InvalidParameter);
    }

    let s = sense.sign();

    Ok(AcquisitionValue {
        value: s * mean + kappa * std,
        d_mean: s,
        d_std: kappa,
    })
}

/// Expected Improvement (`EI`) with exact analytical derivatives:
/// $\text{EI}(\mu, \sigma) = \sigma (z \Phi(z) + \phi(z))$.
///
/// For optimization far from the incumbent ($z \ll -5$), prefer
/// [`log_expected_improvement`] to avoid floating-point underflow and vanishing
/// gradients.
///
/// # Errors
///
/// Rejects non-finite inputs, negative `std`, or negative `jitter`.
pub fn expected_improvement(
    mean: f64,
    std: f64,
    best: f64,
    jitter: f64,
    sense: ObjectiveSense,
) -> Result<AcquisitionValue, StatsError> {
    if !mean.is_finite()
        || !std.is_finite()
        || !best.is_finite()
        || !jitter.is_finite()
        || std < 0.0
        || jitter < 0.0
    {
        return Err(StatsError::InvalidParameter);
    }

    let s = sense.sign();
    let imp = s * (mean - best) - jitter;

    if std == 0.0 {
        return if imp > 0.0 {
            Ok(AcquisitionValue {
                value: imp,
                d_mean: s,
                d_std: 0.0,
            })
        } else {
            Ok(AcquisitionValue {
                value: 0.0,
                d_mean: 0.0,
                d_std: 0.0,
            })
        };
    }

    let z = imp / std;
    let cdf = normal_cdf(z);
    let pdf = normal_pdf(z);
    let value = (imp * cdf + std * pdf).max(0.0);

    Ok(AcquisitionValue {
        value,
        d_mean: s * cdf,
        d_std: pdf,
    })
}

/// Numerical-underflow-safe Log Expected Improvement (`LogEI`, Ament et al. 2023)
/// with exact analytical gradients across the entire real line ($z \in [-10^6, +10^6]$).
///
/// Uses the all-positive Laplace tail continued fraction $C(t)$ for $z \le -4$ so
/// $\log \text{EI}$ and its derivatives retain full machine precision even where
/// standard `EI` underflows to `0.0` in IEEE-754 `f64`.
///
/// # Errors
///
/// Rejects non-finite inputs, non-positive `std` (`std <= 0`), or negative `jitter`.
pub fn log_expected_improvement(
    mean: f64,
    std: f64,
    best: f64,
    jitter: f64,
    sense: ObjectiveSense,
) -> Result<AcquisitionValue, StatsError> {
    if !mean.is_finite()
        || !std.is_finite()
        || !best.is_finite()
        || !jitter.is_finite()
        || std <= 0.0
        || jitter < 0.0
    {
        return Err(StatsError::InvalidParameter);
    }

    let s = sense.sign();
    let imp = s * (mean - best) - jitter;
    let z = imp / std;

    if z > 40.0 {
        // Tail regime where phi(z) = 0 and Phi(z) = 1 to full f64 precision.
        return Ok(AcquisitionValue {
            value: imp.ln(),
            d_mean: s / imp,
            d_std: 0.0,
        });
    }

    if z > -4.0 {
        let cdf = normal_cdf(z);
        let pdf = normal_pdf(z);
        let h = z * cdf + pdf;

        return Ok(AcquisitionValue {
            value: std.ln() + h.ln(),
            d_mean: s * cdf / (std * h),
            d_std: pdf / (std * h),
        });
    }

    // Deep negative tail (z <= -4): zero-cancellation Laplace continued fraction!
    // h(-t) = phi(t) * C(t) / (t + C(t)), Phi(-t)/h(-t) = 1/C(t), phi(t)/h(-t) = (t + C(t))/C(t).
    let t = -z;
    let cf = laplace_tail_cf(t);
    let log_h = -HALF_LN_TAU - 0.5 * t * t + (cf / (t + cf)).ln();

    Ok(AcquisitionValue {
        value: std.ln() + log_h,
        d_mean: s / (std * cf),
        d_std: (1.0 + t / cf) / std,
    })
}

/// Feasibility direction for a probabilistic constraint in [`constrained_expected_improvement`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ConstraintSense {
    /// Feasible when $c(x) \le \tau$ (e.g. power, settling time, noise).
    LessOrEqual,
    /// Feasible when $c(x) \ge \tau$ (e.g. phase margin $\ge 60^\circ$, DC gain $\ge 80\text{ dB}$).
    GreaterOrEqual,
}

/// Gaussian predictive distribution and threshold for one probabilistic spec constraint.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ConstraintSpec {
    /// Surrogate posterior mean $\mu_c(x)$.
    pub mean: f64,
    /// Surrogate posterior standard deviation $\sigma_c(x) \ge 0$.
    pub std: f64,
    /// Spec limit threshold $\tau$.
    pub threshold: f64,
    /// Direction of feasibility.
    pub sense: ConstraintSense,
}

/// Result of [`constrained_expected_improvement`] or [`log_constrained_expected_improvement`].
#[cfg(feature = "alloc")]
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ConstrainedAcquisitionValue {
    /// Constrained acquisition score (`CEI` or `LogCEI`).
    pub value: f64,
    /// Exact partial derivative w.r.t. objective posterior mean $\mu_f$.
    pub d_obj_mean: f64,
    /// Exact partial derivative w.r.t. objective posterior std $\sigma_f$.
    pub d_obj_std: f64,
    /// Exact partial derivatives w.r.t. each constraint posterior mean $\mu_{c,j}$.
    pub d_constraint_means: Vec<f64>,
    /// Exact partial derivatives w.r.t. each constraint posterior std $\sigma_{c,j}$.
    pub d_constraint_stds: Vec<f64>,
}

/// Constrained Expected Improvement (`CEI`):
/// $\text{CEI}(x) = \text{EI}(x) \prod_{j=1}^K P(c_j(x) \text{ feasible})$
/// with exact derivatives w.r.t. objective and all constraint means/stds.
///
/// # Errors
///
/// Rejects invalid objective or constraint parameters.
#[cfg(feature = "alloc")]
pub fn constrained_expected_improvement(
    mean: f64,
    std: f64,
    best_feasible: f64,
    jitter: f64,
    sense: ObjectiveSense,
    constraints: &[ConstraintSpec],
) -> Result<ConstrainedAcquisitionValue, StatsError> {
    let ei = expected_improvement(mean, std, best_feasible, jitter, sense)?;
    let k = constraints.len();
    let mut probs = Vec::with_capacity(k);
    let mut dp_dm = Vec::with_capacity(k);
    let mut dp_ds = Vec::with_capacity(k);
    let mut total_p = 1.0_f64;

    for c in constraints {
        if !c.mean.is_finite() || !c.std.is_finite() || !c.threshold.is_finite() || c.std < 0.0 {
            return Err(StatsError::InvalidParameter);
        }

        let dir = match c.sense {
            ConstraintSense::LessOrEqual => -1.0,
            ConstraintSense::GreaterOrEqual => 1.0,
        };
        let margin = dir * (c.mean - c.threshold);

        if c.std == 0.0 {
            let p = if margin >= 0.0 { 1.0 } else { 0.0 };
            probs.push(p);
            dp_dm.push(0.0);
            dp_ds.push(0.0);
            total_p *= p;
        } else {
            let z = margin / c.std;
            let p = normal_cdf(z);
            let pdf = normal_pdf(z);
            probs.push(p);
            dp_dm.push(dir * pdf / c.std);
            dp_ds.push(-z * pdf / c.std);
            total_p *= p;
        }
    }

    let mut d_constraint_means = vec![0.0_f64; k];
    let mut d_constraint_stds = vec![0.0_f64; k];

    // Compute product excluding index j safely even if one constraint has probability 0.
    for j in 0..k {
        let mut prod_other = ei.value;

        for (i, &pi) in probs.iter().enumerate() {
            if i != j {
                prod_other *= pi;
            }
        }

        d_constraint_means[j] = prod_other * dp_dm[j];
        d_constraint_stds[j] = prod_other * dp_ds[j];
    }

    Ok(ConstrainedAcquisitionValue {
        value: ei.value * total_p,
        d_obj_mean: ei.d_mean * total_p,
        d_obj_std: ei.d_std * total_p,
        d_constraint_means,
        d_constraint_stds,
    })
}

/// Underflow-safe Log Constrained Expected Improvement (`LogCEI`):
/// $\log \text{CEI}(x) = \log \text{EI}(x) + \sum_{j=1}^K \log P(c_j(x) \text{ feasible})$
/// with exact gradients even deep in infeasible regions.
///
/// # Errors
///
/// Rejects non-finite inputs, non-positive standard deviations (`std <= 0`), or negative `jitter`.
#[cfg(feature = "alloc")]
pub fn log_constrained_expected_improvement(
    mean: f64,
    std: f64,
    best_feasible: f64,
    jitter: f64,
    sense: ObjectiveSense,
    constraints: &[ConstraintSpec],
) -> Result<ConstrainedAcquisitionValue, StatsError> {
    let lei = log_expected_improvement(mean, std, best_feasible, jitter, sense)?;
    let mut total = lei.value;
    let mut d_constraint_means = Vec::with_capacity(constraints.len());
    let mut d_constraint_stds = Vec::with_capacity(constraints.len());

    for c in constraints {
        if !c.mean.is_finite() || !c.std.is_finite() || !c.threshold.is_finite() || c.std <= 0.0 {
            return Err(StatsError::InvalidParameter);
        }

        let dir = match c.sense {
            ConstraintSense::LessOrEqual => -1.0,
            ConstraintSense::GreaterOrEqual => 1.0,
        };
        let z = dir * (c.mean - c.threshold) / c.std;
        let (log_p, dlogp_dz) = log_normal_cdf_with_deriv(z);

        total += log_p;
        d_constraint_means.push(dlogp_dz * dir / c.std);
        d_constraint_stds.push(-dlogp_dz * z / c.std);
    }

    Ok(ConstrainedAcquisitionValue {
        value: total,
        d_obj_mean: lei.d_mean,
        d_obj_std: lei.d_std,
        d_constraint_means,
        d_constraint_stds,
    })
}

// ============================================================================
// Multi-Objective Hypervolume & Exact 2D / 3D EHVI + QMC qNEHVI
// ============================================================================

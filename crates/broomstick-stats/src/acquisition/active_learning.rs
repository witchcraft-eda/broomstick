#[cfg(feature = "alloc")]
use alloc::vec::Vec;

use broomstick_core::special::normal_cdf;
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Arithmetic as _, Elementary as _, Float as _};

use crate::StatsError;

#[cfg(feature = "alloc")]
use super::normal_pdf;
use super::{AcquisitionValue, ObjectiveSense, expected_improvement};

/// Echard's learning function $U(x) = |\mu(x) - t| / \sigma(x)$ (Echard et al. 2011)
/// with exact analytical gradients.
///
/// Lower $U(x)$ indicates higher sign-misclassification risk near the limit-state
/// boundary $g(x) = t$. Echard's standard stopping rule is $\min_{x \in \mathcal{S}} U(x) \ge 2.0$
/// ($\le 2.28\%$ sign misclassification probability).
///
/// # Errors
///
/// Rejects non-finite inputs or non-positive `std` (`std <= 0`).
pub fn echard_u(mean: f64, std: f64, threshold: f64) -> Result<AcquisitionValue, StatsError> {
    if !mean.is_finite() || !std.is_finite() || !threshold.is_finite() || std <= 0.0 {
        return Err(StatsError::InvalidParameter);
    }

    let diff = mean - threshold;
    let abs_diff = diff.abs();
    let u = abs_diff / std;
    let sgn = if diff > 0.0 {
        1.0
    } else if diff < 0.0 {
        -1.0
    } else {
        0.0
    };

    Ok(AcquisitionValue {
        value: u,
        d_mean: sgn / std,
        d_std: -u / std,
    })
}

/// Bichon's Expected Feasibility Function (`EFF`, Bichon et al. 2008) for a fixed
/// half-band $\varepsilon > 0$ around threshold $t$:
///
/// $$\text{EFF}(\mu, \sigma; t, \varepsilon) = \mathbb{E}\big[\max(0, \varepsilon - |Y - t|)\big]$$
///
/// Higher `EFF` indicates greater expected proximity to the failure boundary
/// $g(x) = t$ combined with high surrogate uncertainty.
///
/// # Errors
///
/// Rejects non-finite inputs, negative `std`, or non-positive `half_band`.
pub fn bichon_eff(
    mean: f64,
    std: f64,
    threshold: f64,
    half_band: f64,
) -> Result<AcquisitionValue, StatsError> {
    if !mean.is_finite()
        || !std.is_finite()
        || !threshold.is_finite()
        || !half_band.is_finite()
        || std < 0.0
        || half_band <= 0.0
    {
        return Err(StatsError::InvalidParameter);
    }

    if std == 0.0 {
        let gap = half_band - (mean - threshold).abs();

        return if gap > 0.0 {
            let sgn = if mean > threshold {
                -1.0
            } else if mean < threshold {
                1.0
            } else {
                0.0
            };

            Ok(AcquisitionValue {
                value: gap,
                d_mean: sgn,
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

    // Exact decomposition:
    // max(0, eps - |Y - t|) = max(0, Y - (t - eps)) - 2 max(0, Y - t) + max(0, Y - (t + eps)).
    let e_lo = expected_improvement(
        mean,
        std,
        threshold - half_band,
        0.0,
        ObjectiveSense::Maximize,
    )?;
    let e_mid = expected_improvement(mean, std, threshold, 0.0, ObjectiveSense::Maximize)?;
    let e_hi = expected_improvement(
        mean,
        std,
        threshold + half_band,
        0.0,
        ObjectiveSense::Maximize,
    )?;

    Ok(AcquisitionValue {
        value: (e_lo.value - 2.0 * e_mid.value + e_hi.value).max(0.0),
        d_mean: e_lo.d_mean - 2.0 * e_mid.d_mean + e_hi.d_mean,
        d_std: e_lo.d_std - 2.0 * e_mid.d_std + e_hi.d_std,
    })
}

/// Bichon's Expected Feasibility Function with the standard adaptive band
/// $\varepsilon = \alpha \sigma$ (typically `band_sigma = 2.0`), returning the
/// exact total derivative $d\,\text{EFF}/d\sigma$ including the $\varepsilon(\sigma)$
/// dependence.
///
/// # Errors
///
/// Rejects non-finite inputs, non-positive `std`, or non-positive `band_sigma`.
pub fn bichon_eff_scaled(
    mean: f64,
    std: f64,
    threshold: f64,
    band_sigma: f64,
) -> Result<AcquisitionValue, StatsError> {
    if !mean.is_finite()
        || !std.is_finite()
        || !threshold.is_finite()
        || !band_sigma.is_finite()
        || std <= 0.0
        || band_sigma <= 0.0
    {
        return Err(StatsError::InvalidParameter);
    }

    let eps = band_sigma * std;
    let base = bichon_eff(mean, std, threshold, eps)?;

    // d(EFF)/d(eps) = Phi((mean - (t - eps))/std) - Phi((mean - (t + eps))/std).
    let z_lo = (mean - (threshold - eps)) / std;
    let z_hi = (mean - (threshold + eps)) / std;
    let d_eps = normal_cdf(z_lo) - normal_cdf(z_hi);

    Ok(AcquisitionValue {
        value: base.value,
        d_mean: base.d_mean,
        d_std: base.d_std + band_sigma * d_eps,
    })
}

/// Learning criterion for [`select_ak_mcs_batch`] and [`ak_ss_select_level`].
#[cfg(feature = "alloc")]
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ActiveLearningCriterion {
    /// Echard's $U$-function (selects smallest $|\mu - t| / \sigma$).
    EchardU,
    /// Bichon's Expected Feasibility Function with $\varepsilon = \text{band\_sigma} \cdot \sigma$
    /// (selects largest `EFF`).
    BichonEff {
        /// Half-band multiplier $\alpha > 0$ (standard choice `2.0`).
        band_sigma: f64,
    },
}

/// Convergence diagnostics for an AK-MCS / AK-SS candidate pool against a
/// limit-state threshold $t$ (failure when $g(x) \le t$).
#[cfg(feature = "alloc")]
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AkMcsStatus {
    /// Minimum Echard $U$-value across all pool candidates.
    pub min_u: f64,
    /// Maximum Bichon `EFF` (with $\varepsilon = 2\sigma$) across all pool candidates.
    pub max_eff: f64,
    /// Estimated failure probability $\hat{P}_f = \#\{\mu_i \le t\} / M$.
    pub failure_prob: f64,
    /// Monte Carlo coefficient of variation $\sqrt{(1 - \hat{P}_f) / (M \hat{P}_f)}$
    /// (`f64::INFINITY` when `failure_prob == 0`).
    pub cov: f64,
    /// Whether `min_u >= u_target` (Echard stopping rule).
    pub converged_u: bool,
    /// Index of the most uncertain boundary candidate (minimum $U$).
    pub worst_index: usize,
}

/// Standardized unit-scale expected improvement $\mathbb{E}[\max(0, Z + z)] = z \Phi(z) + \phi(z)$.
#[cfg(feature = "alloc")]
#[inline]
fn ei_unit(z: f64) -> f64 {
    (z * normal_cdf(z) + normal_pdf(z)).max(0.0)
}

/// Exact value-only scaled Bichon `EFF` factor
/// $g_\alpha(u) = \mathbb{E}[\max(0, \alpha - |Z + u|)]$ for $u = |\mu - t|/\sigma \ge 0$,
/// evaluated in the negative tail to avoid catastrophic cancellation at large $u$.
#[cfg(feature = "alloc")]
#[inline]
fn eff_unit_value(u: f64, band_sigma: f64) -> f64 {
    if u - band_sigma >= 40.0 {
        return 0.0;
    }

    (ei_unit(band_sigma - u) - 2.0 * ei_unit(-u) + ei_unit(-band_sigma - u)).max(0.0)
}

/// Rigorous zero-transcendental upper bound on `eff_unit_value(u, band_sigma)` for
/// exact branch-and-bound pruning of `max_eff`.
#[cfg(feature = "alloc")]
#[inline]
fn eff_unit_upper_bound(u: f64, band_sigma: f64, g0_upper: f64) -> f64 {
    if u <= band_sigma {
        return g0_upper;
    }

    let d = u - band_sigma;

    if d >= 40.0 {
        return 0.0;
    }

    // For d >= 0: g_alpha(alpha + d) < alpha * Phi(-d) <= 0.5 * alpha * exp(-d^2 / 2)
    // <= 0.5 * alpha / (1 + x + x^2/2 + x^3/6 + x^4/24) where x = 0.5 * d^2.
    let x = 0.5 * d * d;
    let x2 = x * x;
    let denom = 1.0 + x + 0.5 * x2 + (1.0 / 6.0) * x2 * x + (1.0 / 24.0) * x2 * x2;
    let tail_bound = (0.5 * band_sigma / denom) * (1.0 + 1e-12);

    tail_bound.min(g0_upper)
}

#[cfg(feature = "alloc")]
fn ak_mcs_status_inner(
    means: &[f64],
    stds: &[f64],
    threshold: f64,
    u_target: f64,
    eff_band_sigma: Option<f64>,
) -> Result<AkMcsStatus, StatsError> {
    let m = means.len();

    if m == 0 {
        return Err(StatsError::InvalidSampleCount);
    }

    if stds.len() != m {
        return Err(StatsError::LengthMismatch {
            expected: m,
            actual: stds.len(),
        });
    }

    if !threshold.is_finite() || !u_target.is_finite() || u_target < 0.0 {
        return Err(StatsError::InvalidParameter);
    }

    let g0_upper = if let Some(alpha) = eff_band_sigma {
        if !alpha.is_finite() || alpha <= 0.0 {
            return Err(StatsError::InvalidParameter);
        }

        eff_unit_value(0.0, alpha) * (1.0 + 1e-12)
    } else {
        0.0
    };

    let mut min_u = f64::INFINITY;
    let mut worst_index = 0_usize;
    let mut fail_count = 0_usize;
    let mut best_bound = 0.0_f64;
    let mut best_bound_idx = 0_usize;

    for i in 0..m {
        let mu = means[i];
        let sd = stds[i];

        if !mu.is_finite() || !sd.is_finite() || sd < 0.0 {
            return Err(StatsError::InvalidParameter);
        }

        if mu <= threshold {
            fail_count += 1;
        }

        let u = if sd == 0.0 {
            if (mu - threshold).abs() == 0.0 {
                0.0
            } else {
                f64::INFINITY
            }
        } else {
            (mu - threshold).abs() / sd
        };

        if u < min_u {
            min_u = u;
            worst_index = i;
        }

        if let Some(alpha) = eff_band_sigma
            && sd > 0.0
        {
            let bound = sd * eff_unit_upper_bound(u, alpha, g0_upper);

            if bound > best_bound {
                best_bound = bound;
                best_bound_idx = i;
            }
        }
    }

    let mut max_eff = 0.0_f64;

    if let Some(alpha) = eff_band_sigma
        && best_bound > 0.0
    {
        for &seed_idx in &[worst_index, best_bound_idx] {
            let sd = stds[seed_idx];

            if sd > 0.0 {
                let u = (means[seed_idx] - threshold).abs() / sd;
                let eff = sd * eff_unit_value(u, alpha);

                if eff > max_eff {
                    max_eff = eff;
                }
            }
        }

        if best_bound > max_eff {
            for i in 0..m {
                let sd = stds[i];

                if sd <= 0.0 || sd * g0_upper <= max_eff {
                    continue;
                }

                let u = (means[i] - threshold).abs() / sd;

                if sd * eff_unit_upper_bound(u, alpha, g0_upper) <= max_eff {
                    continue;
                }

                let eff = sd * eff_unit_value(u, alpha);

                if eff > max_eff {
                    max_eff = eff;
                }
            }
        }
    }

    let pf = (fail_count as f64) / (m as f64);
    let cov = if fail_count == 0 {
        f64::INFINITY
    } else if fail_count == m {
        0.0
    } else {
        ((1.0 - pf) / ((m as f64) * pf)).sqrt()
    };

    Ok(AkMcsStatus {
        min_u,
        max_eff,
        failure_prob: pf,
        cov,
        converged_u: min_u >= u_target,
        worst_index,
    })
}

/// Evaluate AK-MCS convergence diagnostics over surrogate predictions `(means, stds)`
/// for a candidate pool of size `M` with failure region $g(x) \le \text{threshold}$.
///
/// Computes exact `max_eff` (with $\varepsilon = 2\sigma$) lazily via exact
/// upper-bound branch-and-bound pruning, skipping `EFF` evaluations for
/// non-competitive pool samples. When using [`ActiveLearningCriterion::EchardU`]
/// and `max_eff` is not needed, prefer [`ak_mcs_status_with_criterion`].
///
/// # Errors
///
/// Rejects empty pools, mismatched lengths, or non-finite / negative `stds`.
#[cfg(feature = "alloc")]
pub fn ak_mcs_status(
    means: &[f64],
    stds: &[f64],
    threshold: f64,
    u_target: f64,
) -> Result<AkMcsStatus, StatsError> {
    ak_mcs_status_inner(means, stds, threshold, u_target, Some(2.0))
}

/// Criterion-aware AK-MCS convergence diagnostics over surrogate predictions
/// `(means, stds)` for a candidate pool of size `M` with failure region
/// $g(x) \le \text{threshold}$.
///
/// Under [`ActiveLearningCriterion::EchardU`], Bichon `EFF` evaluation is skipped
/// completely (`max_eff = 0.0`), keeping the pass pure floating-point arithmetic
/// with zero `normal_cdf` calls. Under [`ActiveLearningCriterion::BichonEff`],
/// exact `max_eff` is computed lazily for the configured `band_sigma` via exact
/// branch-and-bound pruning.
///
/// # Errors
///
/// Rejects empty pools, mismatched lengths, invalid `band_sigma`, or non-finite / negative `stds`.
#[cfg(feature = "alloc")]
pub fn ak_mcs_status_with_criterion(
    means: &[f64],
    stds: &[f64],
    threshold: f64,
    u_target: f64,
    criterion: ActiveLearningCriterion,
) -> Result<AkMcsStatus, StatsError> {
    let band_sigma = match criterion {
        ActiveLearningCriterion::EchardU => None,
        ActiveLearningCriterion::BichonEff { band_sigma } => Some(band_sigma),
    };

    ak_mcs_status_inner(means, stds, threshold, u_target, band_sigma)
}

/// Select a diverse batch of up to `batch_size` candidate indices near the
/// failure boundary $g(x) = \text{threshold}$ for parallel exact evaluation
/// (`AK-MCS` batch enrichment).
///
/// Ranks candidates by `criterion` (lowest `EchardU` or highest `BichonEff`)
/// and greedily enforces minimum Euclidean separation `min_separation >= 0.0`
/// between chosen batch members so parallel circuit simulations cover distinct
/// regions of the limit-state surface.
///
/// # Errors
///
/// Rejects empty pools, zero `batch_size`, mismatched dimensions/lengths, or
/// invalid numerical parameters.
#[cfg(feature = "alloc")]
pub fn select_ak_mcs_batch(
    candidates: &[&[f64]],
    means: &[f64],
    stds: &[f64],
    threshold: f64,
    batch_size: usize,
    min_separation: f64,
    criterion: ActiveLearningCriterion,
) -> Result<Vec<usize>, StatsError> {
    let m = candidates.len();

    if m == 0 || batch_size == 0 {
        return Err(StatsError::InvalidSampleCount);
    }

    if means.len() != m || stds.len() != m {
        return Err(StatsError::LengthMismatch {
            expected: m,
            actual: means.len().min(stds.len()),
        });
    }

    if !threshold.is_finite() || !min_separation.is_finite() || min_separation < 0.0 {
        return Err(StatsError::InvalidParameter);
    }

    let dim = candidates[0].len();

    if dim == 0 {
        return Err(StatsError::InvalidDimension {
            requested: 0,
            max: usize::MAX,
        });
    }

    // Score each candidate so higher score = higher selection priority.
    let mut scored: Vec<(usize, f64)> = Vec::with_capacity(m);

    for i in 0..m {
        if candidates[i].len() != dim {
            return Err(StatsError::LengthMismatch {
                expected: dim,
                actual: candidates[i].len(),
            });
        }

        let mu = means[i];
        let sd = stds[i];

        if !mu.is_finite() || !sd.is_finite() || sd < 0.0 {
            return Err(StatsError::InvalidParameter);
        }

        let priority = match criterion {
            ActiveLearningCriterion::EchardU => {
                if sd == 0.0 {
                    f64::NEG_INFINITY
                } else {
                    -((mu - threshold).abs() / sd)
                }
            }
            ActiveLearningCriterion::BichonEff { band_sigma } => {
                if !band_sigma.is_finite() || band_sigma <= 0.0 {
                    return Err(StatsError::InvalidParameter);
                }

                if sd == 0.0 {
                    0.0
                } else {
                    let u = (mu - threshold).abs() / sd;
                    sd * eff_unit_value(u, band_sigma)
                }
            }
        };

        scored.push((i, priority));
    }

    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let min_sep_sq = min_separation * min_separation;
    let mut chosen: Vec<usize> = Vec::with_capacity(batch_size.min(m));

    for (idx, _) in scored {
        if chosen.len() >= batch_size {
            break;
        }

        let cand = candidates[idx];
        let mut too_close = false;

        if min_sep_sq > 0.0 {
            for &prev in &chosen {
                let mut dist_sq = 0.0_f64;

                for (&a, &b) in cand.iter().zip(candidates[prev].iter()) {
                    let diff = a - b;
                    dist_sq += diff * diff;
                }

                if dist_sq < min_sep_sq {
                    too_close = true;
                    break;
                }
            }
        }

        if !too_close {
            chosen.push(idx);
        }
    }

    Ok(chosen)
}

/// Intermediate subset level selection returned by [`ak_ss_select_level`].
#[cfg(feature = "alloc")]
#[derive(Clone, Debug, PartialEq)]
pub struct AkSsLevelSelection {
    /// Intermediate Subset Simulation threshold $t_k = \max(t_{\text{final}}, q_{p_0}(\hat{\mu}))$.
    pub intermediate_threshold: f64,
    /// Selected batch of candidate indices to evaluate with exact simulation.
    pub next_indices: Vec<usize>,
    /// AK-MCS convergence diagnostics evaluated at `intermediate_threshold`.
    pub status: AkMcsStatus,
}

/// Active-Learning Subset Simulation (`AK-SS`, Huang et al. 2016) level selector:
/// determines the next intermediate subset threshold $t_k$ at conditional
/// probability `p0 ∈ (0, 1)` (clamped below at `final_threshold`), evaluates
/// convergence diagnostics at $t_k$, and selects a diverse enrichment batch.
///
/// # Errors
///
/// Rejects invalid `p0 ∉ (0, 1)`, empty pools, mismatched dimensions/lengths,
/// or invalid numerical parameters.
#[cfg(feature = "alloc")]
#[allow(clippy::too_many_arguments)]
pub fn ak_ss_select_level(
    candidates: &[&[f64]],
    means: &[f64],
    stds: &[f64],
    final_threshold: f64,
    p0: f64,
    batch_size: usize,
    min_separation: f64,
    u_target: f64,
    criterion: ActiveLearningCriterion,
) -> Result<AkSsLevelSelection, StatsError> {
    if !p0.is_finite() || p0 <= 0.0 || p0 >= 1.0 || !final_threshold.is_finite() {
        return Err(StatsError::InvalidParameter);
    }

    if means.is_empty() {
        return Err(StatsError::InvalidSampleCount);
    }

    if !means.iter().all(|v| v.is_finite()) {
        return Err(StatsError::InvalidParameter);
    }

    let mut sorted_means = means.to_vec();
    let k_idx = ((p0 * (sorted_means.len() as f64)).floor() as usize).min(sorted_means.len() - 1);
    let (_, kth_mean, _) = sorted_means.select_nth_unstable_by(k_idx, f64::total_cmp);
    let intermediate_threshold = (*kth_mean).max(final_threshold);

    let status =
        ak_mcs_status_with_criterion(means, stds, intermediate_threshold, u_target, criterion)?;
    let next_indices = select_ak_mcs_batch(
        candidates,
        means,
        stds,
        intermediate_threshold,
        batch_size,
        min_separation,
        criterion,
    )?;

    Ok(AkSsLevelSelection {
        intermediate_threshold,
        next_indices,
        status,
    })
}

//! Bayesian optimization acquisition functions (`EI`, underflow-safe `LogEI`,
//! `UCB`, `PI`, Constrained `CEI` / `LogCEI`, exact 2D/3D `EHVI`, and QMC
//! `qNEHVI`) and Solido-class active-learning high-sigma failure-boundary
//! criteria (Echard `U`-function, Bichon `EFF`, and `AK-MCS` / `AK-SS` batch
//! selectors).
//!
//! Scalar acquisition functions (`expected_improvement`, `log_expected_improvement`,
//! `probability_of_improvement`, `ucb`, `echard_u`, `bichon_eff`, `bichon_eff_scaled`)
//! run in pure `#![no_std]` with zero heap allocation; constrained, multi-objective
//! hypervolume, and batch selectors are available under `alloc`.

#[cfg(feature = "alloc")]
use alloc::vec;
#[cfg(feature = "alloc")]
use alloc::vec::Vec;

use broomstick_core::special::normal_cdf;
#[cfg(feature = "alloc")]
use broomstick_core::special::normal_inv_cdf;
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Arithmetic as _, Elementary as _, Float as _};

use crate::StatsError;
#[cfg(feature = "alloc")]
use crate::qmc::Sobol;

const INV_SQRT_TAU: f64 = 0.398_942_280_401_432_7;
const HALF_LN_TAU: f64 = 0.918_938_533_204_672_7;

/// Optimization direction for scalar and multi-objective acquisition functions.
///
/// Every acquisition function is oriented so that **larger acquisition values
/// correspond to better next candidate points** regardless of whether the
/// underlying objective is minimized or maximized.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ObjectiveSense {
    /// Lower objective values are better (e.g. power, area, noise, settling time).
    Minimize,
    /// Higher objective values are better (e.g. DC gain, UGBW, phase margin, FoM).
    Maximize,
}

impl ObjectiveSense {
    #[inline]
    const fn sign(self) -> f64 {
        match self {
            Self::Minimize => -1.0,
            Self::Maximize => 1.0,
        }
    }
}

/// Scalar acquisition value together with exact analytical partial derivatives
/// with respect to the surrogate posterior mean $\mu(x)$ and standard deviation
/// $\sigma(x)$.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AcquisitionValue {
    /// Acquisition score $\alpha(\mu, \sigma)$.
    pub value: f64,
    /// Exact partial derivative $\partial \alpha / \partial \mu$.
    pub d_mean: f64,
    /// Exact partial derivative $\partial \alpha / \partial \sigma$.
    pub d_std: f64,
}

impl AcquisitionValue {
    /// Propagate $\nabla_x \alpha(x) = \frac{\partial \alpha}{\partial \mu} \nabla_x \mu(x)
    /// + \frac{\partial \alpha}{\partial \sigma} \nabla_x \sigma(x)$ into `out`.
    ///
    /// # Errors
    ///
    /// Rejects mismatched slice lengths.
    pub fn chain_grad(
        self,
        mean_grad: &[f64],
        std_grad: &[f64],
        out: &mut [f64],
    ) -> Result<(), StatsError> {
        if mean_grad.len() != std_grad.len() || out.len() != mean_grad.len() {
            return Err(StatsError::LengthMismatch {
                expected: mean_grad.len(),
                actual: out.len(),
            });
        }

        for i in 0..out.len() {
            out[i] = self.d_mean * mean_grad[i] + self.d_std * std_grad[i];
        }

        Ok(())
    }
}

#[inline]
fn normal_pdf(z: f64) -> f64 {
    INV_SQRT_TAU * (-0.5 * z * z).exp()
}

/// Evaluate the positive tail continued fraction
/// $C(t) = \cfrac{1}{t + \cfrac{2}{t + \cfrac{3}{t + \ddots}}}$
/// via Modified Lentz's algorithm for $t > 0$.
///
/// Relates directly to Mills' ratio $R(t) = \Phi(-t)/\phi(t) = 1 / (t + C(t))$
/// and eliminates catastrophic cancellation in $1 - t R(t) = C(t) / (t + C(t))$.
fn laplace_tail_cf(t: f64) -> f64 {
    let tiny = 1e-300_f64;
    let mut f = tiny;
    let mut c = tiny;
    let mut d = 0.0_f64;

    for k in 1..=200 {
        let a = k as f64;
        d = t + a * d;

        if d.abs() < tiny {
            d = tiny;
        }

        d = 1.0 / d;
        c = t + a / c;

        if c.abs() < tiny {
            c = tiny;
        }

        let delta = c * d;
        f *= delta;

        if (delta - 1.0).abs() <= 1e-16 {
            break;
        }
    }

    f
}

/// Underflow-safe $\log \Phi(z)$ and its exact derivative $\phi(z)/\Phi(z)$.
#[cfg(feature = "alloc")]
#[inline]
fn log_normal_cdf_with_deriv(z: f64) -> (f64, f64) {
    if z >= -4.0 {
        let cdf = normal_cdf(z);
        let pdf = normal_pdf(z);
        (cdf.ln(), pdf / cdf)
    } else {
        let t = -z;
        let cf = laplace_tail_cf(t);
        let denom = t + cf;
        let log_cdf = -HALF_LN_TAU - 0.5 * t * t - denom.ln();
        (log_cdf, denom)
    }
}

/// Probability of Improvement (`PI`) with exact gradients:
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

/// Exact Expected Hypervolume Improvement (`EHVI`) and its analytical gradients
/// with respect to the `M` objective posterior means and standard deviations.
#[cfg(feature = "alloc")]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EhviValue<const M: usize> {
    /// Expected hypervolume improvement $\text{EHVI}(\boldsymbol{\mu}, \boldsymbol{\sigma}) \ge 0$.
    pub value: f64,
    /// Exact partial derivatives $\partial \text{EHVI} / \partial \mu_m$.
    pub d_mean: [f64; M],
    /// Exact partial derivatives $\partial \text{EHVI} / \partial \sigma_m$.
    pub d_std: [f64; M],
}

/// 1D closed-form truncated expected length $\Psi_1(l, u; \mu, \sigma) = \mathbb{E}[\max(0, \min(Y, u) - l)]$
/// and its exact partial derivatives $(\partial_\mu, \partial_\sigma)$ for $Y \sim \mathcal{N}(\mu, \sigma^2)$
/// with $l < u \le +\infty$.
#[cfg(feature = "alloc")]
#[inline]
fn psi_1d(l: f64, u: f64, mean: f64, std: f64) -> (f64, f64, f64) {
    if std == 0.0 {
        let val = if mean <= l {
            0.0
        } else if mean >= u {
            u - l
        } else {
            mean - l
        };
        let dm = if mean > l && mean < u { 1.0 } else { 0.0 };
        return (val, dm, 0.0);
    }

    let zl = (mean - l) / std;
    let cdfl = normal_cdf(zl);
    let pdfl = normal_pdf(zl);
    let ei_l = ((mean - l) * cdfl + std * pdfl).max(0.0);

    if u.is_infinite() {
        return (ei_l, cdfl, pdfl);
    }

    let zu = (mean - u) / std;
    let cdfu = normal_cdf(zu);
    let pdfu = normal_pdf(zu);
    let ei_u = ((mean - u) * cdfu + std * pdfu).max(0.0);

    ((ei_l - ei_u).max(0.0), cdfl - cdfu, pdfl - pdfu)
}

/// Extract the strictly non-dominated 2D Pareto front above `ref_max` in maximization
/// coordinates, sorted by strictly ascending x0 (and strictly descending x1).
#[cfg(feature = "alloc")]
fn pareto_front_2d_max(points: &[[f64; 2]], ref_max: [f64; 2]) -> Vec<[f64; 2]> {
    let mut above: Vec<[f64; 2]> = points
        .iter()
        .copied()
        .filter(|p| p[0] > ref_max[0] && p[1] > ref_max[1])
        .collect();

    // Sort descending by x0, breaking ties descending by x1.
    above.sort_by(|a, b| b[0].total_cmp(&a[0]).then_with(|| b[1].total_cmp(&a[1])));

    let mut front = Vec::with_capacity(above.len());
    let mut best_y = f64::NEG_INFINITY;

    for p in above {
        if p[1] > best_y {
            best_y = p[1];
            front.push(p);
        }
    }

    // Reverse to strictly ascending x0, strictly descending x1.
    front.reverse();
    front
}

/// Exact 2D dominated hypervolume of `points` above `reference` under `senses`.
///
/// # Errors
///
/// Rejects non-finite points or reference coordinates.
#[cfg(feature = "alloc")]
pub fn hypervolume_2d(
    points: &[[f64; 2]],
    reference: [f64; 2],
    senses: [ObjectiveSense; 2],
) -> Result<f64, StatsError> {
    if !reference[0].is_finite() || !reference[1].is_finite() {
        return Err(StatsError::InvalidParameter);
    }

    let s = [senses[0].sign(), senses[1].sign()];
    let r = [s[0] * reference[0], s[1] * reference[1]];
    let mut max_pts = Vec::with_capacity(points.len());

    for &p in points {
        if !p[0].is_finite() || !p[1].is_finite() {
            return Err(StatsError::InvalidParameter);
        }

        max_pts.push([s[0] * p[0], s[1] * p[1]]);
    }

    let front = pareto_front_2d_max(&max_pts, r);
    let mut hv = 0.0_f64;
    let mut prev_x = r[0];

    for p in front {
        hv += (p[0] - prev_x) * (p[1] - r[1]);
        prev_x = p[0];
    }

    Ok(hv)
}

/// Exact 3D dominated hypervolume of `points` above `reference` under `senses`
/// via exact $z$-slab slicing.
///
/// # Errors
///
/// Rejects non-finite points or reference coordinates.
#[cfg(feature = "alloc")]
pub fn hypervolume_3d(
    points: &[[f64; 3]],
    reference: [f64; 3],
    senses: [ObjectiveSense; 3],
) -> Result<f64, StatsError> {
    if !reference.iter().all(|v| v.is_finite()) {
        return Err(StatsError::InvalidParameter);
    }

    let s = [senses[0].sign(), senses[1].sign(), senses[2].sign()];
    let r = [
        s[0] * reference[0],
        s[1] * reference[1],
        s[2] * reference[2],
    ];
    let mut above: Vec<[f64; 3]> = Vec::with_capacity(points.len());

    for &p in points {
        if !p.iter().all(|v| v.is_finite()) {
            return Err(StatsError::InvalidParameter);
        }

        let mp = [s[0] * p[0], s[1] * p[1], s[2] * p[2]];

        if mp[0] > r[0] && mp[1] > r[1] && mp[2] > r[2] {
            above.push(mp);
        }
    }

    if above.is_empty() {
        return Ok(0.0);
    }

    // Collect sorted unique z-levels starting at r[2].
    let mut zs: Vec<f64> = Vec::with_capacity(above.len() + 1);
    zs.push(r[2]);

    for p in &above {
        zs.push(p[2]);
    }

    zs.sort_by(f64::total_cmp);
    zs.dedup();

    let mut hv = 0.0_f64;
    let mut slice_2d: Vec<[f64; 2]> = Vec::new();

    for w in zs.windows(2) {
        let dz = w[1] - w[0];

        if dz <= 0.0 {
            continue;
        }

        slice_2d.clear();

        for p in &above {
            if p[2] >= w[1] {
                slice_2d.push([p[0], p[1]]);
            }
        }

        let front = pareto_front_2d_max(&slice_2d, [r[0], r[1]]);
        let mut area = 0.0_f64;
        let mut prev_x = r[0];

        for p in front {
            area += (p[0] - prev_x) * (p[1] - r[1]);
            prev_x = p[0];
        }

        hv += dz * area;
    }

    Ok(hv)
}

/// Exact analytical 2D Expected Hypervolume Improvement (`EHVI`) with exact
/// partial derivatives $\partial \text{EHVI} / \partial \mu_m$ and
/// $\partial \text{EHVI} / \partial \sigma_m$ via disjoint strip decomposition.
///
/// # Errors
///
/// Rejects non-finite inputs or negative standard deviations.
#[cfg(feature = "alloc")]
pub fn ehvi_2d(
    mean: [f64; 2],
    std: [f64; 2],
    pareto_front: &[[f64; 2]],
    reference: [f64; 2],
    senses: [ObjectiveSense; 2],
) -> Result<EhviValue<2>, StatsError> {
    if !mean.iter().all(|v| v.is_finite())
        || !std.iter().all(|&v| v.is_finite() && v >= 0.0)
        || !reference.iter().all(|v| v.is_finite())
    {
        return Err(StatsError::InvalidParameter);
    }

    let s = [senses[0].sign(), senses[1].sign()];
    let mu = [s[0] * mean[0], s[1] * mean[1]];
    let r = [s[0] * reference[0], s[1] * reference[1]];
    let mut pts = Vec::with_capacity(pareto_front.len());

    for &p in pareto_front {
        if !p[0].is_finite() || !p[1].is_finite() {
            return Err(StatsError::InvalidParameter);
        }

        pts.push([s[0] * p[0], s[1] * p[1]]);
    }

    let front = pareto_front_2d_max(&pts, r);
    let n = front.len();

    let mut total = 0.0_f64;
    let mut d_mu = [0.0_f64; 2];
    let mut d_sd = [0.0_f64; 2];

    for k in 0..=n {
        let lx = if k == 0 { r[0] } else { front[k - 1][0] };
        let ux = if k == n { f64::INFINITY } else { front[k][0] };
        let ly = if k == n { r[1] } else { front[k][1] };
        let uy = f64::INFINITY;

        let (px, dpx_dm, dpx_ds) = psi_1d(lx, ux, mu[0], std[0]);
        let (py, dpy_dm, dpy_ds) = psi_1d(ly, uy, mu[1], std[1]);

        total += px * py;
        d_mu[0] += dpx_dm * py;
        d_mu[1] += px * dpy_dm;
        d_sd[0] += dpx_ds * py;
        d_sd[1] += px * dpy_ds;
    }

    Ok(EhviValue {
        value: total,
        d_mean: [s[0] * d_mu[0], s[1] * d_mu[1]],
        d_std: d_sd,
    })
}

/// Exact analytical 3D Expected Hypervolume Improvement (`EHVI`) with exact
/// partial derivatives $\partial \text{EHVI} / \partial \mu_m$ and
/// $\partial \text{EHVI} / \partial \sigma_m$ via exact $z$-slab box decomposition.
///
/// # Errors
///
/// Rejects non-finite inputs or negative standard deviations.
#[cfg(feature = "alloc")]
pub fn ehvi_3d(
    mean: [f64; 3],
    std: [f64; 3],
    pareto_front: &[[f64; 3]],
    reference: [f64; 3],
    senses: [ObjectiveSense; 3],
) -> Result<EhviValue<3>, StatsError> {
    if !mean.iter().all(|v| v.is_finite())
        || !std.iter().all(|&v| v.is_finite() && v >= 0.0)
        || !reference.iter().all(|v| v.is_finite())
    {
        return Err(StatsError::InvalidParameter);
    }

    let s = [senses[0].sign(), senses[1].sign(), senses[2].sign()];
    let mu = [s[0] * mean[0], s[1] * mean[1], s[2] * mean[2]];
    let r = [
        s[0] * reference[0],
        s[1] * reference[1],
        s[2] * reference[2],
    ];
    let mut above: Vec<[f64; 3]> = Vec::with_capacity(pareto_front.len());

    for &p in pareto_front {
        if !p.iter().all(|v| v.is_finite()) {
            return Err(StatsError::InvalidParameter);
        }

        let mp = [s[0] * p[0], s[1] * p[1], s[2] * p[2]];

        if mp[0] > r[0] && mp[1] > r[1] && mp[2] > r[2] {
            above.push(mp);
        }
    }

    let mut zs: Vec<f64> = Vec::with_capacity(above.len() + 2);
    zs.push(r[2]);

    for p in &above {
        zs.push(p[2]);
    }

    zs.sort_by(f64::total_cmp);
    zs.dedup();
    zs.push(f64::INFINITY);

    let mut total = 0.0_f64;
    let mut d_mu = [0.0_f64; 3];
    let mut d_sd = [0.0_f64; 3];
    let mut slice_2d: Vec<[f64; 2]> = Vec::new();

    for w in zs.windows(2) {
        let (lz, uz) = (w[0], w[1]);
        let (pz, dpz_dm, dpz_ds) = psi_1d(lz, uz, mu[2], std[2]);

        if pz == 0.0 && dpz_dm == 0.0 && dpz_ds == 0.0 {
            continue;
        }

        slice_2d.clear();

        if uz.is_finite() {
            for p in &above {
                if p[2] >= uz {
                    slice_2d.push([p[0], p[1]]);
                }
            }
        }

        let front = pareto_front_2d_max(&slice_2d, [r[0], r[1]]);
        let n = front.len();

        for k in 0..=n {
            let lx = if k == 0 { r[0] } else { front[k - 1][0] };
            let ux = if k == n { f64::INFINITY } else { front[k][0] };
            let ly = if k == n { r[1] } else { front[k][1] };
            let uy = f64::INFINITY;

            let (px, dpx_dm, dpx_ds) = psi_1d(lx, ux, mu[0], std[0]);
            let (py, dpy_dm, dpy_ds) = psi_1d(ly, uy, mu[1], std[1]);

            total += px * py * pz;
            d_mu[0] += dpx_dm * py * pz;
            d_mu[1] += px * dpy_dm * pz;
            d_mu[2] += px * py * dpz_dm;
            d_sd[0] += dpx_ds * py * pz;
            d_sd[1] += px * dpy_ds * pz;
            d_sd[2] += px * py * dpz_ds;
        }
    }

    Ok(EhviValue {
        value: total,
        d_mean: [s[0] * d_mu[0], s[1] * d_mu[1], s[2] * d_mu[2]],
        d_std: d_sd,
    })
}

/// Batched / noisy Expected Hypervolume Improvement (`qNEHVI`) for `M ∈ {2, 3}`
/// objectives and batch size `q >= 1`, estimated via Owen-scrambled Sobol QMC
/// reparameterization.
///
/// Each element of `candidate_means` / `candidate_stds` gives the length-`M`
/// posterior mean and standard deviation for one candidate in the pending batch.
/// For `q = 1` and large `n_samples`, converges directly to exact [`ehvi_2d`]
/// / [`ehvi_3d`].
///
/// # Errors
///
/// Rejects unsupported objective dimensions (`M ∉ {2, 3}`), empty batches,
/// zero sample count, mismatched lengths, or non-finite/negative std parameters.
#[cfg(feature = "alloc")]
pub fn qnehvi(
    candidate_means: &[&[f64]],
    candidate_stds: &[&[f64]],
    pareto_front: &[&[f64]],
    reference: &[f64],
    senses: &[ObjectiveSense],
    n_samples: usize,
    seed: u64,
) -> Result<f64, StatsError> {
    let m = reference.len();

    if m != 2 && m != 3 {
        return Err(StatsError::InvalidDimension {
            requested: m,
            max: 3,
        });
    }

    let q = candidate_means.len();

    if q == 0 || n_samples == 0 {
        return Err(StatsError::InvalidSampleCount);
    }

    if candidate_stds.len() != q || senses.len() != m {
        return Err(StatsError::LengthMismatch {
            expected: q,
            actual: candidate_stds.len(),
        });
    }

    if !reference.iter().all(|v| v.is_finite()) {
        return Err(StatsError::InvalidParameter);
    }

    for (cm, cs) in candidate_means.iter().zip(candidate_stds.iter()) {
        if cm.len() != m || cs.len() != m {
            return Err(StatsError::LengthMismatch {
                expected: m,
                actual: cm.len(),
            });
        }

        if !cm.iter().all(|v| v.is_finite()) || !cs.iter().all(|&v| v.is_finite() && v >= 0.0) {
            return Err(StatsError::InvalidParameter);
        }
    }

    for p in pareto_front {
        if p.len() != m {
            return Err(StatsError::LengthMismatch {
                expected: m,
                actual: p.len(),
            });
        }

        if !p.iter().all(|v| v.is_finite()) {
            return Err(StatsError::InvalidParameter);
        }
    }

    let qmc_dim = q.checked_mul(m).ok_or(StatsError::InvalidSampleCount)?;
    let mut sobol = Sobol::with_scramble(qmc_dim, seed)?;
    let mut u_buf = vec![0.0_f64; qmc_dim];
    let mut sum_hvi = 0.0_f64;

    if m == 2 {
        let r = [reference[0], reference[1]];
        let s = [senses[0], senses[1]];
        let base_pts: Vec<[f64; 2]> = pareto_front.iter().map(|p| [p[0], p[1]]).collect();
        let base_hv = hypervolume_2d(&base_pts, r, s)?;
        let mut combined = Vec::with_capacity(base_pts.len() + q);

        for _ in 0..n_samples {
            sobol.next_into(&mut u_buf)?;
            combined.clear();
            combined.extend_from_slice(&base_pts);

            for b in 0..q {
                let z0 = normal_inv_cdf(u_buf[b * 2].clamp(1e-12, 1.0 - 1e-12));
                let z1 = normal_inv_cdf(u_buf[b * 2 + 1].clamp(1e-12, 1.0 - 1e-12));
                combined.push([
                    candidate_means[b][0] + candidate_stds[b][0] * z0,
                    candidate_means[b][1] + candidate_stds[b][1] * z1,
                ]);
            }

            let hv = hypervolume_2d(&combined, r, s)?;
            sum_hvi += (hv - base_hv).max(0.0);
        }
    } else {
        let r = [reference[0], reference[1], reference[2]];
        let s = [senses[0], senses[1], senses[2]];
        let base_pts: Vec<[f64; 3]> = pareto_front.iter().map(|p| [p[0], p[1], p[2]]).collect();
        let base_hv = hypervolume_3d(&base_pts, r, s)?;
        let mut combined = Vec::with_capacity(base_pts.len() + q);

        for _ in 0..n_samples {
            sobol.next_into(&mut u_buf)?;
            combined.clear();
            combined.extend_from_slice(&base_pts);

            for b in 0..q {
                let z0 = normal_inv_cdf(u_buf[b * 3].clamp(1e-12, 1.0 - 1e-12));
                let z1 = normal_inv_cdf(u_buf[b * 3 + 1].clamp(1e-12, 1.0 - 1e-12));
                let z2 = normal_inv_cdf(u_buf[b * 3 + 2].clamp(1e-12, 1.0 - 1e-12));
                combined.push([
                    candidate_means[b][0] + candidate_stds[b][0] * z0,
                    candidate_means[b][1] + candidate_stds[b][1] * z1,
                    candidate_means[b][2] + candidate_stds[b][2] * z2,
                ]);
            }

            let hv = hypervolume_3d(&combined, r, s)?;
            sum_hvi += (hv - base_hv).max(0.0);
        }
    }

    Ok(sum_hvi / (n_samples as f64))
}

// ============================================================================
// Active-Learning Failure-Boundary Criteria (Echard U, Bichon EFF, AK-MCS / AK-SS)
// ============================================================================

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

/// Evaluate AK-MCS convergence diagnostics over surrogate predictions `(means, stds)`
/// for a candidate pool of size `M` with failure region $g(x) \le \text{threshold}$.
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

    let mut min_u = f64::INFINITY;
    let mut max_eff = 0.0_f64;
    let mut worst_index = 0_usize;
    let mut fail_count = 0_usize;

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

        if sd > 0.0 {
            let eff = bichon_eff_scaled(mu, sd, threshold, 2.0)?.value;

            if eff > max_eff {
                max_eff = eff;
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
                    bichon_eff_scaled(mu, sd, threshold, band_sigma)?.value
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
    sorted_means.sort_by(f64::total_cmp);

    let k_idx = ((p0 * (sorted_means.len() as f64)).floor() as usize).min(sorted_means.len() - 1);
    let intermediate_threshold = sorted_means[k_idx].max(final_threshold);

    let status = ak_mcs_status(means, stds, intermediate_threshold, u_target)?;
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

/// 16-point Gauss–Legendre nodes/weights on `[0, 1]` (positive half; symmetric on `[-1, 1]`).
#[cfg(test)]
const GL16_HALF: [(f64, f64); 8] = [
    (0.095_012_509_837_637_44, 0.189_450_610_455_068_5),
    (0.281_603_550_779_258_9, 0.182_603_415_044_923_58),
    (0.458_016_777_657_227_4, 0.169_156_519_395_002_54),
    (0.617_876_244_402_643_8, 0.149_595_988_816_576_73),
    (0.755_404_408_355_003, 0.124_628_971_255_533_87),
    (0.865_631_202_387_831_8, 0.095_158_511_682_492_78),
    (0.944_575_023_073_232_6, 0.062_253_523_938_647_894),
    (0.989_400_934_991_649_9, 0.027_152_459_411_754_095),
];

/// Integrate a smooth function over `[a, b]` using composite 16-point Gauss–Legendre.
#[cfg(test)]
fn gl16_integrate(a: f64, b: f64, panels: usize, f: impl Fn(f64) -> f64) -> f64 {
    let h = (b - a) / (panels as f64);
    let mut sum = 0.0_f64;

    for p in 0..panels {
        let lo = a + (p as f64) * h;
        let mid = lo + 0.5 * h;
        let half = 0.5 * h;
        let mut local = 0.0_f64;

        for &(node, weight) in &GL16_HALF {
            let dx = half * node;
            local += weight * (f(mid - dx) + f(mid + dx));
        }

        sum += half * local;
    }

    sum
}

/// Helper for tests: composite 16-point Gauss–Legendre integration split at
/// exact kink points `kinks_y` (in `y`-space), achieving `< 1e-14` accuracy.
#[cfg(test)]
fn expected_normal_numeric_piecewise(
    mean: f64,
    std: f64,
    kinks_y: &[f64],
    f: impl Fn(f64) -> f64,
) -> f64 {
    let mut knots = std::vec![-10.0_f64, 10.0_f64];

    for &ky in kinks_y {
        let kz = (ky - mean) / std;

        if kz > -10.0 && kz < 10.0 {
            knots.push(kz);
        }
    }

    knots.sort_by(f64::total_cmp);
    knots.dedup();

    let mut total = 0.0_f64;

    for w in knots.windows(2) {
        if w[1] - w[0] <= 1e-15 {
            continue;
        }

        total += gl16_integrate(w[0], w[1], 4, |z| f(mean + std * z) * normal_pdf(z));
    }

    total
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ei_log_ei_pi_ucb_match_exact_integration_and_finite_diff_gradients() {
        for sense in [ObjectiveSense::Minimize, ObjectiveSense::Maximize] {
            for &(mean, std, best, jitter) in &[
                (1.2, 0.45, 1.0, 0.0),
                (-0.3, 0.8, 0.5, 0.05),
                (3.0, 0.25, 1.0, 0.0),
            ] {
                let ei = expected_improvement(mean, std, best, jitter, sense).unwrap();
                let lei = log_expected_improvement(mean, std, best, jitter, sense).unwrap();
                let pi = probability_of_improvement(mean, std, best, jitter, sense).unwrap();
                let u = ucb(mean, std, 1.96, sense).unwrap();

                // Piecewise smooth numerical quadrature verification of EI.
                let s = sense.sign();
                let kink_y = best + s * jitter;
                let ei_num = expected_normal_numeric_piecewise(mean, std, &[kink_y], |y| {
                    (s * (y - best) - jitter).max(0.0)
                });
                assert!(
                    (ei.value - ei_num).abs() < 1e-12,
                    "EI numerical mismatch: {} vs {ei_num}",
                    ei.value
                );

                assert!(
                    (lei.value.exp() - ei.value).abs() < 1e-12 * ei.value.max(1.0),
                    "exp(LogEI) != EI: {} vs {}",
                    lei.value.exp(),
                    ei.value
                );

                // 4th-order central finite-difference gradient checks to < 1e-11 relative.
                let fd4 = |f: &dyn Fn(f64) -> f64, x: f64, step: f64| -> f64 {
                    (f(x - 2.0 * step) - 8.0 * f(x - step) + 8.0 * f(x + step) - f(x + 2.0 * step))
                        / (12.0 * step)
                };
                let step = 1e-4_f64;

                let fd_ei_m = fd4(
                    &|m| {
                        expected_improvement(m, std, best, jitter, sense)
                            .unwrap()
                            .value
                    },
                    mean,
                    step,
                );
                let fd_ei_s = fd4(
                    &|sd| {
                        expected_improvement(mean, sd, best, jitter, sense)
                            .unwrap()
                            .value
                    },
                    std,
                    step,
                );
                assert!((ei.d_mean - fd_ei_m).abs() < 1e-11 * (1.0 + fd_ei_m.abs()));
                assert!((ei.d_std - fd_ei_s).abs() < 1e-11 * (1.0 + fd_ei_s.abs()));

                let fd_lei_m = fd4(
                    &|m| {
                        log_expected_improvement(m, std, best, jitter, sense)
                            .unwrap()
                            .value
                    },
                    mean,
                    step,
                );
                let fd_lei_s = fd4(
                    &|sd| {
                        log_expected_improvement(mean, sd, best, jitter, sense)
                            .unwrap()
                            .value
                    },
                    std,
                    step,
                );
                assert!(
                    (lei.d_mean - fd_lei_m).abs() < 1e-10 * (1.0 + fd_lei_m.abs()),
                    "LogEI d_mean: {} vs {fd_lei_m}",
                    lei.d_mean
                );
                assert!(
                    (lei.d_std - fd_lei_s).abs() < 1e-10 * (1.0 + fd_lei_s.abs()),
                    "LogEI d_std: {} vs {fd_lei_s}",
                    lei.d_std
                );

                let fd_pi_m = fd4(
                    &|m| {
                        probability_of_improvement(m, std, best, jitter, sense)
                            .unwrap()
                            .value
                    },
                    mean,
                    step,
                );
                let fd_pi_s = fd4(
                    &|sd| {
                        probability_of_improvement(mean, sd, best, jitter, sense)
                            .unwrap()
                            .value
                    },
                    std,
                    step,
                );
                assert!((pi.d_mean - fd_pi_m).abs() < 1e-11 * (1.0 + fd_pi_m.abs()));
                assert!((pi.d_std - fd_pi_s).abs() < 1e-11 * (1.0 + fd_pi_s.abs()));

                assert!((u.d_mean - s).abs() < 1e-15);
                assert!((u.d_std - 1.96).abs() < 1e-15);
            }
        }
    }

    #[test]
    fn log_ei_stays_exact_and_non_underflowing_in_extreme_negative_tails() {
        // At z = -50 and z = -500, standard EI underflows to 0.0 in f64,
        // while LogEI and its derivatives must remain finite and exact!
        let h = 1e-5_f64;

        for &z_neg in &[-4.5_f64, -15.0, -50.0, -200.0] {
            let std = 0.5;
            let mean = z_neg * std;
            let lei =
                log_expected_improvement(mean, std, 0.0, 0.0, ObjectiveSense::Maximize).unwrap();

            assert!(lei.value.is_finite());
            assert!(lei.d_mean.is_finite() && lei.d_mean > 0.0);
            assert!(lei.d_std.is_finite() && lei.d_std > 0.0);

            let fd_m =
                (log_expected_improvement(mean + h, std, 0.0, 0.0, ObjectiveSense::Maximize)
                    .unwrap()
                    .value
                    - log_expected_improvement(mean - h, std, 0.0, 0.0, ObjectiveSense::Maximize)
                        .unwrap()
                        .value)
                    / (2.0 * h);
            let fd_s =
                (log_expected_improvement(mean, std + h, 0.0, 0.0, ObjectiveSense::Maximize)
                    .unwrap()
                    .value
                    - log_expected_improvement(mean, std - h, 0.0, 0.0, ObjectiveSense::Maximize)
                        .unwrap()
                        .value)
                    / (2.0 * h);

            let rel_m = (lei.d_mean - fd_m).abs() / fd_m.abs().max(1.0);
            let rel_s = (lei.d_std - fd_s).abs() / fd_s.abs().max(1.0);
            assert!(
                rel_m < 1e-7,
                "tail z={z_neg} d_mean: {} vs {fd_m}",
                lei.d_mean
            );
            assert!(
                rel_s < 1e-7,
                "tail z={z_neg} d_std: {} vs {fd_s}",
                lei.d_std
            );
        }
    }

    #[cfg(feature = "alloc")]
    #[test]
    fn constrained_ei_and_log_cei_match_gradients() {
        let constraints = [
            ConstraintSpec {
                mean: 64.0,
                std: 4.5,
                threshold: 60.0,
                sense: ConstraintSense::GreaterOrEqual,
            },
            ConstraintSpec {
                mean: 1.8,
                std: 0.4,
                threshold: 2.0,
                sense: ConstraintSense::LessOrEqual,
            },
        ];

        let cei = constrained_expected_improvement(
            1.1,
            0.35,
            1.25,
            0.0,
            ObjectiveSense::Minimize,
            &constraints,
        )
        .unwrap();
        let lcei = log_constrained_expected_improvement(
            1.1,
            0.35,
            1.25,
            0.0,
            ObjectiveSense::Minimize,
            &constraints,
        )
        .unwrap();

        assert!((lcei.value.exp() - cei.value).abs() < 1e-13);

        let h = 1e-6;

        for j in 0..2 {
            let mut cp = constraints;
            let mut cm = constraints;
            cp[j].mean += h;
            cm[j].mean -= h;

            let fd_m = (constrained_expected_improvement(
                1.1,
                0.35,
                1.25,
                0.0,
                ObjectiveSense::Minimize,
                &cp,
            )
            .unwrap()
            .value
                - constrained_expected_improvement(
                    1.1,
                    0.35,
                    1.25,
                    0.0,
                    ObjectiveSense::Minimize,
                    &cm,
                )
                .unwrap()
                .value)
                / (2.0 * h);

            assert!((cei.d_constraint_means[j] - fd_m).abs() < 1e-10);

            let fd_lm = (log_constrained_expected_improvement(
                1.1,
                0.35,
                1.25,
                0.0,
                ObjectiveSense::Minimize,
                &cp,
            )
            .unwrap()
            .value
                - log_constrained_expected_improvement(
                    1.1,
                    0.35,
                    1.25,
                    0.0,
                    ObjectiveSense::Minimize,
                    &cm,
                )
                .unwrap()
                .value)
                / (2.0 * h);

            assert!((lcei.d_constraint_means[j] - fd_lm).abs() < 1e-9);
        }
    }

    #[cfg(feature = "alloc")]
    #[test]
    fn ehvi_2d_and_3d_match_numerical_quadrature_gradients_and_qnehvi() {
        // 2D exact EHVI (mixed minimize / maximize: e.g. minimize power, maximize gain).
        let front_2d = [[1.5, 6.0], [2.5, 8.0], [4.0, 9.5]];
        let ref_2d = [6.0, 2.0];
        let senses_2d = [ObjectiveSense::Minimize, ObjectiveSense::Maximize];
        let mean_2d = [2.2, 8.3];
        let std_2d = [0.6, 0.9];

        let e2 = ehvi_2d(mean_2d, std_2d, &front_2d, ref_2d, senses_2d).unwrap();
        let base_hv2 = hypervolume_2d(&front_2d, ref_2d, senses_2d).unwrap();

        // Direct 2D piecewise-smooth Gauss–Legendre quadrature split along all Pareto & reference lines.
        let kinks_x = [ref_2d[0], front_2d[0][0], front_2d[1][0], front_2d[2][0]];
        let kinks_y = [ref_2d[1], front_2d[0][1], front_2d[1][1], front_2d[2][1]];
        let build_knots = |kinks: &[f64], mean: f64, std: f64| -> Vec<f64> {
            let mut ks = vec![-9.0_f64, 9.0_f64];

            for &ky in kinks {
                let kz = (ky - mean) / std;

                if kz > -9.0 && kz < 9.0 {
                    ks.push(kz);
                }
            }

            ks.sort_by(f64::total_cmp);
            ks.dedup();
            ks
        };
        let kx = build_knots(&kinks_x, mean_2d[0], std_2d[0]);
        let ky = build_knots(&kinks_y, mean_2d[1], std_2d[1]);
        let mut num_2d = 0.0_f64;

        for wx in kx.windows(2) {
            for wy in ky.windows(2) {
                num_2d += gl16_integrate(wx[0], wx[1], 2, |z0| {
                    let p0 = normal_pdf(z0);
                    let y0 = mean_2d[0] + std_2d[0] * z0;

                    p0 * gl16_integrate(wy[0], wy[1], 2, |z1| {
                        let p1 = normal_pdf(z1);
                        let y1 = mean_2d[1] + std_2d[1] * z1;
                        let hv = hypervolume_2d(
                            &[front_2d[0], front_2d[1], front_2d[2], [y0, y1]],
                            ref_2d,
                            senses_2d,
                        )
                        .unwrap();

                        (hv - base_hv2).max(0.0) * p1
                    })
                });
            }
        }

        assert!(
            (e2.value - num_2d).abs() < 1e-12,
            "2D EHVI mismatch: {} vs {num_2d}",
            e2.value
        );

        // Exact gradient checks for 2D EHVI.
        let h = 1e-6;

        for m in 0..2 {
            let mut mp = mean_2d;
            let mut mm = mean_2d;
            mp[m] += h;
            mm[m] -= h;
            let fd_m = (ehvi_2d(mp, std_2d, &front_2d, ref_2d, senses_2d)
                .unwrap()
                .value
                - ehvi_2d(mm, std_2d, &front_2d, ref_2d, senses_2d)
                    .unwrap()
                    .value)
                / (2.0 * h);

            let mut sp = std_2d;
            let mut sm = std_2d;
            sp[m] += h;
            sm[m] -= h;
            let fd_s = (ehvi_2d(mean_2d, sp, &front_2d, ref_2d, senses_2d)
                .unwrap()
                .value
                - ehvi_2d(mean_2d, sm, &front_2d, ref_2d, senses_2d)
                    .unwrap()
                    .value)
                / (2.0 * h);

            assert!(
                (e2.d_mean[m] - fd_m).abs() < 1e-9 * (1.0 + fd_m.abs()),
                "2D EHVI d_mean[{m}]: {} vs {fd_m}",
                e2.d_mean[m]
            );
            assert!(
                (e2.d_std[m] - fd_s).abs() < 1e-9 * (1.0 + fd_s.abs()),
                "2D EHVI d_std[{m}]: {} vs {fd_s}",
                e2.d_std[m]
            );
        }

        // QMC qNEHVI with q = 1 converges tightly to exact 2D EHVI, and q = 2 >= q = 1.
        let f2_slices: Vec<&[f64]> = front_2d.iter().map(|p| p.as_slice()).collect();
        let q1 = qnehvi(
            &[&mean_2d],
            &[&std_2d],
            &f2_slices,
            &ref_2d,
            &senses_2d,
            2048,
            42,
        )
        .unwrap();
        assert!(
            (q1 - e2.value).abs() < 2e-2,
            "qNEHVI(q=1)={q1} vs exact EHVI={}",
            e2.value
        );

        let mean_2d_b = [1.4, 7.2];
        let std_2d_b = [0.5, 0.7];
        let q2 = qnehvi(
            &[&mean_2d, &mean_2d_b],
            &[&std_2d, &std_2d_b],
            &f2_slices,
            &ref_2d,
            &senses_2d,
            1024,
            42,
        )
        .unwrap();
        assert!(q2 >= q1 - 1e-3);

        // 3D exact EHVI + exact finite-difference gradients + QMC agreement.
        let front_3d = [
            [1.0, 3.0, 2.5],
            [2.0, 2.0, 3.2],
            [3.1, 1.2, 1.8],
            [1.5, 1.5, 3.8],
        ];
        let ref_3d = [0.0, 0.0, 0.0];
        let senses_3d = [
            ObjectiveSense::Maximize,
            ObjectiveSense::Maximize,
            ObjectiveSense::Maximize,
        ];
        let mean_3d = [2.4, 2.3, 2.9];
        let std_3d = [0.5, 0.6, 0.4];

        let e3 = ehvi_3d(mean_3d, std_3d, &front_3d, ref_3d, senses_3d).unwrap();
        let f3_slices: Vec<&[f64]> = front_3d.iter().map(|p| p.as_slice()).collect();
        let q1_3d = qnehvi(
            &[&mean_3d],
            &[&std_3d],
            &f3_slices,
            &ref_3d,
            &senses_3d,
            2048,
            7,
        )
        .unwrap();

        assert!(
            (q1_3d - e3.value).abs() < 5e-2,
            "3D qNEHVI(q=1)={q1_3d} vs exact 3D EHVI={}",
            e3.value
        );

        for m in 0..3 {
            let mut mp = mean_3d;
            let mut mm = mean_3d;
            mp[m] += h;
            mm[m] -= h;
            let fd_m = (ehvi_3d(mp, std_3d, &front_3d, ref_3d, senses_3d)
                .unwrap()
                .value
                - ehvi_3d(mm, std_3d, &front_3d, ref_3d, senses_3d)
                    .unwrap()
                    .value)
                / (2.0 * h);

            let mut sp = std_3d;
            let mut sm = std_3d;
            sp[m] += h;
            sm[m] -= h;
            let fd_s = (ehvi_3d(mean_3d, sp, &front_3d, ref_3d, senses_3d)
                .unwrap()
                .value
                - ehvi_3d(mean_3d, sm, &front_3d, ref_3d, senses_3d)
                    .unwrap()
                    .value)
                / (2.0 * h);

            assert!(
                (e3.d_mean[m] - fd_m).abs() < 1e-9,
                "3D EHVI d_mean[{m}]: {} vs {fd_m}",
                e3.d_mean[m]
            );
            assert!(
                (e3.d_std[m] - fd_s).abs() < 1e-9,
                "3D EHVI d_std[{m}]: {} vs {fd_s}",
                e3.d_std[m]
            );
        }
    }

    #[test]
    fn echard_u_bichon_eff_and_ak_mcs_ak_ss_match_exact_formulas_and_gradients() {
        let h = 1e-6;
        let (mean, std, threshold) = (0.35, 0.4, 0.1);

        let u = echard_u(mean, std, threshold).unwrap();
        let fd_um = (echard_u(mean + h, std, threshold).unwrap().value
            - echard_u(mean - h, std, threshold).unwrap().value)
            / (2.0 * h);
        let fd_us = (echard_u(mean, std + h, threshold).unwrap().value
            - echard_u(mean, std - h, threshold).unwrap().value)
            / (2.0 * h);

        assert!((u.d_mean - fd_um).abs() < 1e-10);
        assert!((u.d_std - fd_us).abs() < 1e-10);

        // Bichon EFF exact integration & finite-difference gradients (fixed & scaled band).
        let eps = 0.7;
        let eff = bichon_eff(mean, std, threshold, eps).unwrap();
        let eff_num = expected_normal_numeric_piecewise(
            mean,
            std,
            &[threshold - eps, threshold, threshold + eps],
            |y| (eps - (y - threshold).abs()).max(0.0),
        );
        assert!(
            (eff.value - eff_num).abs() < 1e-12,
            "EFF numerical mismatch: {} vs {eff_num}",
            eff.value
        );

        let fd_em = (bichon_eff(mean + h, std, threshold, eps).unwrap().value
            - bichon_eff(mean - h, std, threshold, eps).unwrap().value)
            / (2.0 * h);
        let fd_es = (bichon_eff(mean, std + h, threshold, eps).unwrap().value
            - bichon_eff(mean, std - h, threshold, eps).unwrap().value)
            / (2.0 * h);
        assert!((eff.d_mean - fd_em).abs() < 1e-10);
        assert!((eff.d_std - fd_es).abs() < 1e-10);

        let eff_s = bichon_eff_scaled(mean, std, threshold, 2.0).unwrap();
        let fd_esm = (bichon_eff_scaled(mean + h, std, threshold, 2.0)
            .unwrap()
            .value
            - bichon_eff_scaled(mean - h, std, threshold, 2.0)
                .unwrap()
                .value)
            / (2.0 * h);
        let fd_ess = (bichon_eff_scaled(mean, std + h, threshold, 2.0)
            .unwrap()
            .value
            - bichon_eff_scaled(mean, std - h, threshold, 2.0)
                .unwrap()
                .value)
            / (2.0 * h);
        assert!((eff_s.d_mean - fd_esm).abs() < 1e-10);
        assert!((eff_s.d_std - fd_ess).abs() < 1e-10);

        // AK-MCS batch selection with diversity + AK-SS level selection.
        #[cfg(feature = "alloc")]
        {
            let pts_owned = [
                [0.0, 0.0],
                [0.01, 0.01], // very close to 0 -> skipped when min_separation = 0.2
                [1.0, 0.0],
                [2.0, 1.0],
                [3.0, 3.0],
            ];
            let pts: Vec<&[f64]> = pts_owned.iter().map(|p| p.as_slice()).collect();
            let means = [0.02, 0.03, -0.05, 0.8, 3.0];
            let stds = [0.5, 0.5, 0.4, 0.2, 0.1];

            let status = ak_mcs_status(&means, &stds, 0.0, 2.0).unwrap();
            assert!(!status.converged_u);
            assert_eq!(status.worst_index, 0);
            assert!((status.failure_prob - 0.2).abs() < 1e-15);

            let batch = select_ak_mcs_batch(
                &pts,
                &means,
                &stds,
                0.0,
                2,
                0.2,
                ActiveLearningCriterion::EchardU,
            )
            .unwrap();
            assert_eq!(batch, vec![0, 2]);

            let level = ak_ss_select_level(
                &pts,
                &means,
                &stds,
                -1.0,
                0.2,
                2,
                0.2,
                2.0,
                ActiveLearningCriterion::BichonEff { band_sigma: 2.0 },
            )
            .unwrap();
            assert!(level.intermediate_threshold >= -1.0);
            assert_eq!(level.next_indices.len(), 2);
        }
    }
}

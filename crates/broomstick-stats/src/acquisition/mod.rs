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
use broomstick_core::special::normal_cdf;
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Arithmetic as _, Elementary as _, Float as _};

use crate::StatsError;

mod active_learning;
#[cfg(feature = "alloc")]
mod multi_objective;
mod single;
#[cfg(test)]
mod tests;

#[cfg(feature = "alloc")]
pub use active_learning::{
    ActiveLearningCriterion, AkMcsStatus, AkSsLevelSelection, ak_mcs_status,
    ak_mcs_status_with_criterion, ak_ss_select_level, select_ak_mcs_batch,
};
pub use active_learning::{bichon_eff, bichon_eff_scaled, echard_u};
#[cfg(feature = "alloc")]
pub use multi_objective::{
    Ehvi2dCache, Ehvi3dCache, EhviValue, QnehviWorkspace, ehvi_2d, ehvi_3d, hypervolume_2d,
    hypervolume_3d, qnehvi,
};
#[cfg(feature = "alloc")]
pub use single::{
    ConstrainedAcquisitionValue, constrained_expected_improvement,
    log_constrained_expected_improvement,
};
pub use single::{
    ConstraintSense, ConstraintSpec, expected_improvement, log_expected_improvement,
    probability_of_improvement, ucb,
};

pub(super) const INV_SQRT_TAU: f64 = 0.398_942_280_401_432_7;
pub(super) const HALF_LN_TAU: f64 = 0.918_938_533_204_672_7;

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
    pub(super) const fn sign(self) -> f64 {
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
pub(super) fn normal_pdf(z: f64) -> f64 {
    INV_SQRT_TAU * (-0.5 * z * z).exp()
}

/// Evaluate the positive tail continued fraction
/// $C(t) = \cfrac{1}{t + \cfrac{2}{t + \cfrac{3}{t + \ddots}}}$
/// via Modified Lentz's algorithm for $t > 0$.
///
/// Relates directly to Mills' ratio $R(t) = \Phi(-t)/\phi(t) = 1 / (t + C(t))$
/// and eliminates catastrophic cancellation in $1 - t R(t) = C(t) / (t + C(t))$.
pub(super) fn laplace_tail_cf(t: f64) -> f64 {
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
pub(super) fn log_normal_cdf_with_deriv(z: f64) -> (f64, f64) {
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

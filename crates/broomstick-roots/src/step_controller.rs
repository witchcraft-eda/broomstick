//! Söderlind (2003/2006) digital-filter adaptive time-step controllers and
//! Hairer–Wanner Gustafsson predictive step control.
//!
//! Models step-size adaptation as a closed-loop linear digital filter in
//! $\log h$ / $\log e$ coordinates:
//!
//! $$\frac{h_{n+1}}{h_n} =
//!   \left(\frac{\theta^k}{e_n}\right)^{\beta_1}
//!   \left(\frac{\theta^k}{e_{n-1}}\right)^{\beta_2}
//!   \left(\frac{\theta^k}{e_{n-2}}\right)^{\beta_3}
//!   \left(\frac{h_n}{h_{n-1}}\right)^{-\alpha_2}
//!   \left(\frac{h_{n-1}}{h_{n-2}}\right)^{-\alpha_3}$$
//!
//! where $k = p + 1$ is the asymptotic error order of an order-$p$ local error
//! estimator and $\theta \in (0, 1)$ is the step safety factor.
//!
//! Pure `#![no_std]`, zero-allocation (`Copy`), `#![forbid(unsafe_code)]`.

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::Elementary as _;

use crate::Error;

/// Digital-filter adaptive step-size control law.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum StepControllerKind {
    /// Classical elementary deadbeat integral (`I`) controller:
    /// $k \beta_1 = 1$.
    I,
    /// Standard Hairer–Wanner / Gustafsson proportional-integral (`PI`)
    /// controller: $k \beta_1 = 0.7$, $k \beta_2 = -0.4$.
    PI,
    /// Three-term `PID` digital controller:
    /// $k \beta_1 = 0.49$, $k \beta_2 = -0.34$, $k \beta_3 = 0.10$.
    PID,
    /// Söderlind (2003) `H211b` low-pass digital filter ($b = 4$):
    /// $k \beta_1 = 1/4$, $k \beta_2 = 1/4$, $\alpha_2 = 1/4$.
    ///
    /// Places a filter zero at $q = -1$ (eliminating alternating step-size
    /// chatter) and real positive poles at $q = 0, 1/2$.
    H211b,
    /// Söderlind (2003) `H312b` 3rd-order low-pass digital filter ($b = 8$):
    /// $k \beta_1 = 1/8$, $k \beta_2 = 1/4$, $k \beta_3 = 1/8$,
    /// $\alpha_2 = 3/8$, $\alpha_3 = 1/8$.
    ///
    /// Places a double filter zero at $q = -1$ and real positive poles at
    /// $q = 0, 0, 1/2$.
    H312b,
    /// Hairer–Wanner / Gustafsson (1991/1994) predictive controller for stiff
    /// implicit integrators (`RADAU5`, `BDF`, `SDIRK`):
    /// $k \beta_1 = 2$, $k \beta_2 = -1$, $\alpha_2 = -1$.
    Gustafsson,
    /// Custom normalized digital-filter coefficients
    /// $(k \beta_1, k \beta_2, k \beta_3, \alpha_2, \alpha_3)$.
    Custom {
        /// Normalized current-error gain $k \beta_1$.
        k_beta1: f64,
        /// Normalized previous-error gain $k \beta_2$.
        k_beta2: f64,
        /// Normalized two-steps-ago error gain $k \beta_3$.
        k_beta3: f64,
        /// Previous step-ratio feedback exponent $\alpha_2$.
        alpha2: f64,
        /// Two-steps-ago step-ratio feedback exponent $\alpha_3$.
        alpha3: f64,
    },
}

impl StepControllerKind {
    /// Construct a parameterized Söderlind `H211b` filter with custom noise-shaping
    /// parameter `b >= 2.0` (default `4.0`).
    #[inline]
    #[must_use]
    pub const fn h211b_with_b(b: f64) -> Self {
        let inv_b = 1.0 / b;

        Self::Custom {
            k_beta1: inv_b,
            k_beta2: inv_b,
            k_beta3: 0.0,
            alpha2: inv_b,
            alpha3: 0.0,
        }
    }

    /// Construct a parameterized Söderlind `H312b` filter with custom noise-shaping
    /// parameter `b >= 4.0` (default `8.0`).
    #[inline]
    #[must_use]
    pub const fn h312b_with_b(b: f64) -> Self {
        let inv_b = 1.0 / b;

        Self::Custom {
            k_beta1: inv_b,
            k_beta2: 2.0 * inv_b,
            k_beta3: inv_b,
            alpha2: 3.0 * inv_b,
            alpha3: inv_b,
        }
    }

    /// Return the normalized filter tuple `(k_beta1, k_beta2, k_beta3, alpha2, alpha3)`.
    #[inline]
    #[must_use]
    pub const fn normalized_coeffs(self) -> (f64, f64, f64, f64, f64) {
        match self {
            Self::I => (1.0, 0.0, 0.0, 0.0, 0.0),
            Self::PI => (0.7, -0.4, 0.0, 0.0, 0.0),
            Self::PID => (0.49, -0.34, 0.10, 0.0, 0.0),
            Self::H211b => (0.25, 0.25, 0.0, 0.25, 0.0),
            Self::H312b => (0.125, 0.25, 0.125, 0.375, 0.125),
            Self::Gustafsson => (2.0, -1.0, 0.0, -1.0, 0.0),
            Self::Custom {
                k_beta1,
                k_beta2,
                k_beta3,
                alpha2,
                alpha3,
            } => (k_beta1, k_beta2, k_beta3, alpha2, alpha3),
        }
    }
}

/// Apply Söderlind's smooth arctangent step-ratio limiter:
/// $\hat{r} = 1 + \kappa \arctan\!\left(\frac{r - 1}{\kappa}\right)$.
///
/// Preserves unit slope at $r = 1$ ($\hat{r}(1) = 1$, $\hat{r}'(1) = 1$) while
/// smoothly bounding extreme growth or cutback ratios without sharp corners.
#[inline]
#[must_use]
pub fn soderlind_smooth_limit(ratio: f64, kappa: f64) -> f64 {
    1.0 + kappa * ((ratio - 1.0) / kappa).atan()
}

/// Configuration for [`StepController`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepControllerConfig {
    /// Selected digital-filter controller law (default [`StepControllerKind::H211b`]).
    pub kind: StepControllerKind,
    /// Order $p \ge 1$ of the embedded error estimator (local error $O(h^{p+1})$,
    /// giving controller exponent $k = p + 1$; default `4`).
    pub order: usize,
    /// Safety factor $\theta \in (0, 1)$ (default `0.9`).
    pub safety: f64,
    /// Minimum allowed step ratio $r_{\min} \in (0, 1)$ (default `0.2`).
    pub r_min: f64,
    /// Maximum allowed step ratio $r_{\max} \ge 1$ (default `5.0`).
    pub r_max: f64,
    /// Minimum positive step size $h_{\min} > 0$ (default `1e-12`).
    pub h_min: f64,
    /// Maximum step size $h_{\max} \ge h_{\min}$ (default `f64::INFINITY`).
    pub h_max: f64,
    /// Optional Söderlind smooth limiter width $\kappa > 0$ applying
    /// `1 + kappa * atan((r - 1) / kappa)` on accepted steps (default `None`).
    pub smooth_kappa: Option<f64>,
    /// Fallback step-cutback ratio when a step is rejected externally with
    /// non-finite or `<= 1.0` error norm (default `0.5`).
    pub reject_fallback: f64,
}

impl Default for StepControllerConfig {
    fn default() -> Self {
        Self {
            kind: StepControllerKind::H211b,
            order: 4,
            safety: 0.9,
            r_min: 0.2,
            r_max: 5.0,
            h_min: 1e-12,
            h_max: f64::INFINITY,
            smooth_kappa: None,
            reject_fallback: 0.5,
        }
    }
}

impl StepControllerConfig {
    /// Construct a configuration for controller `kind` and estimator `order` $p \ge 1$.
    #[inline]
    #[must_use]
    pub const fn new(kind: StepControllerKind, order: usize) -> Self {
        Self {
            kind,
            order,
            safety: 0.9,
            r_min: 0.2,
            r_max: 5.0,
            h_min: 1e-12,
            h_max: f64::INFINITY,
            smooth_kappa: None,
            reject_fallback: 0.5,
        }
    }

    /// Set the controller kind.
    #[inline]
    #[must_use]
    pub const fn with_kind(mut self, kind: StepControllerKind) -> Self {
        self.kind = kind;
        self
    }

    /// Set the error-estimator order $p \ge 1$ ($k = p + 1$).
    #[inline]
    #[must_use]
    pub const fn with_order(mut self, order: usize) -> Self {
        self.order = order;
        self
    }

    /// Set the safety factor $\theta \in (0, 1)$.
    #[inline]
    #[must_use]
    pub const fn with_safety(mut self, safety: f64) -> Self {
        self.safety = safety;
        self
    }

    /// Set the step-ratio clamp bounds `(r_min, r_max)`.
    #[inline]
    #[must_use]
    pub const fn with_ratio_bounds(mut self, r_min: f64, r_max: f64) -> Self {
        self.r_min = r_min;
        self.r_max = r_max;
        self
    }

    /// Set the absolute step-size bounds `(h_min, h_max)`.
    #[inline]
    #[must_use]
    pub const fn with_step_bounds(mut self, h_min: f64, h_max: f64) -> Self {
        self.h_min = h_min;
        self.h_max = h_max;
        self
    }

    /// Enable Söderlind's smooth arctangent limiter with width `kappa > 0`.
    #[inline]
    #[must_use]
    pub const fn with_smooth_limiter(mut self, kappa: f64) -> Self {
        self.smooth_kappa = Some(kappa);
        self
    }

    /// Disable the smooth limiter (use hard `[r_min, r_max]` bounds only).
    #[inline]
    #[must_use]
    pub const fn without_smooth_limiter(mut self) -> Self {
        self.smooth_kappa = None;
        self
    }

    /// Set the external-rejection fallback cutback ratio in `(0, 1)`.
    #[inline]
    #[must_use]
    pub const fn with_reject_fallback(mut self, fallback: f64) -> Self {
        self.reject_fallback = fallback;
        self
    }

    /// Validate all configuration parameters.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidTolerance`] when any parameter is outside its
    /// valid mathematical domain.
    pub fn validate(&self) -> Result<(), Error> {
        if self.order == 0 {
            return Err(Error::InvalidTolerance);
        }

        if !self.safety.is_finite()
            || !self.r_min.is_finite()
            || !self.r_max.is_finite()
            || !self.h_min.is_finite()
            || self.h_max.is_nan()
            || !self.reject_fallback.is_finite()
        {
            return Err(Error::InvalidTolerance);
        }

        if self.safety <= 0.0
            || self.safety >= 1.0
            || self.r_min <= 0.0
            || self.r_min >= 1.0
            || self.r_max < 1.0
            || self.r_min > self.r_max
            || self.h_min <= 0.0
            || self.h_max < self.h_min
            || self.reject_fallback <= 0.0
            || self.reject_fallback >= 1.0
        {
            return Err(Error::InvalidTolerance);
        }

        if let Some(kappa) = self.smooth_kappa
            && (!kappa.is_finite() || kappa <= 0.0)
        {
            return Err(Error::InvalidTolerance);
        }

        let (kb1, kb2, kb3, a2, a3) = self.kind.normalized_coeffs();

        if !kb1.is_finite()
            || !kb2.is_finite()
            || !kb3.is_finite()
            || !a2.is_finite()
            || !a3.is_finite()
        {
            return Err(Error::InvalidTolerance);
        }

        Ok(())
    }
}

/// Decision returned by [`StepController::propose`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepDecision {
    /// Proposed next step size $h_{\text{next}}$, clamped to `[h_min, h_max]`.
    pub next_h: f64,
    /// Whether the current trial step is accepted (`accepted && err_norm <= 1.0`).
    pub accepted: bool,
    /// Applied step-size multiplier `next_h / h`.
    pub ratio: f64,
}

/// Stateful `#![no_std]`, zero-allocation (`Copy`) Söderlind digital-filter
/// adaptive time-step controller.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepController {
    config: StepControllerConfig,
    prev_err: Option<f64>,
    prev_err2: Option<f64>,
    prev_ratio: Option<f64>,
    prev_ratio2: Option<f64>,
    prev_accepted_h: Option<f64>,
    rejected_streak: usize,
    just_rejected: bool,
}

impl StepController {
    /// Construct a validated [`StepController`] with clean initial history.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidTolerance`] if `config` fails validation.
    pub fn new(config: StepControllerConfig) -> Result<Self, Error> {
        config.validate()?;

        Ok(Self {
            config,
            prev_err: None,
            prev_err2: None,
            prev_ratio: None,
            prev_ratio2: None,
            prev_accepted_h: None,
            rejected_streak: 0,
            just_rejected: false,
        })
    }

    /// Borrow the controller configuration.
    #[inline]
    #[must_use]
    pub const fn config(&self) -> &StepControllerConfig {
        &self.config
    }

    /// Consecutive step-rejection count (`0` after any accepted step).
    #[inline]
    #[must_use]
    pub const fn rejected_streak(&self) -> usize {
        self.rejected_streak
    }

    /// Most recently accepted scaled error norm, if any.
    #[inline]
    #[must_use]
    pub const fn prev_err(&self) -> Option<f64> {
        self.prev_err
    }

    /// Most recently accepted step size, if any.
    #[inline]
    #[must_use]
    pub const fn prev_accepted_h(&self) -> Option<f64> {
        self.prev_accepted_h
    }

    /// Most recent step-size ratio from accepted history, if any.
    #[inline]
    #[must_use]
    pub const fn prev_ratio(&self) -> Option<f64> {
        self.prev_ratio
    }

    /// Reset all controller filter history and rejection counters (zero allocs).
    #[inline]
    pub const fn reset(&mut self) {
        self.prev_err = None;
        self.prev_err2 = None;
        self.prev_ratio = None;
        self.prev_ratio2 = None;
        self.prev_accepted_h = None;
        self.rejected_streak = 0;
        self.just_rejected = false;
    }

    /// Evaluate the digital-filter step controller on a trial step of size
    /// `h > 0`, scaled error norm `err_norm` (`<= 1.0` meets error tolerance),
    /// and caller-side acceptance flag `accepted` (pass `false` when an
    /// implicit Newton solve or domain invariant failed).
    ///
    /// Performs strictly zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonFinite`] if `h` is non-finite or `<= 0.0`, or if
    /// `err_norm` is negative.
    pub fn propose(
        &mut self,
        h: f64,
        err_norm: f64,
        accepted: bool,
    ) -> Result<StepDecision, Error> {
        if !h.is_finite() || h <= 0.0 || (err_norm.is_finite() && err_norm < 0.0) {
            return Err(Error::NonFinite);
        }

        let k = (self.config.order + 1) as f64;
        let inv_k = 1.0 / k;
        let is_accepted = accepted && err_norm.is_finite() && err_norm <= 1.0;

        if !is_accepted {
            self.rejected_streak = self.rejected_streak.saturating_add(1);
            self.just_rejected = true;

            let raw_cut = if err_norm.is_finite() && err_norm > 1.0 {
                self.config.safety * err_norm.powf(-inv_k)
            } else {
                self.config.reject_fallback
            };

            // Repeated rejections tighten the upper cutback cap to break stagnation.
            let reject_cap = if self.rejected_streak >= 2 {
                self.config.reject_fallback.min(0.5)
            } else {
                0.9_f64.min(self.config.r_max)
            };

            let bounded_r = raw_cut.clamp(self.config.r_min, reject_cap.max(self.config.r_min));
            let next_h = (h * bounded_r).clamp(self.config.h_min, self.config.h_max);
            let actual_ratio = next_h / h;

            return Ok(StepDecision {
                next_h,
                accepted: false,
                ratio: actual_ratio,
            });
        }

        let e_curr = err_norm.max(1e-16);
        let theta_k = self.config.safety.powf(k);
        let current_step_ratio = self.prev_accepted_h.map(|h_prev| h / h_prev);

        let raw_ratio = if self.just_rejected {
            // Restart cleanly with elementary I control right after a rejection.
            (theta_k / e_curr).powf(inv_k)
        } else {
            self.compute_filter_ratio(e_curr, theta_k, k, current_step_ratio)
        };

        let smoothed = match self.config.smooth_kappa {
            Some(kappa) => soderlind_smooth_limit(raw_ratio, kappa),
            None => raw_ratio,
        };

        let upper_cap = if self.just_rejected {
            1.0_f64.min(self.config.r_max)
        } else {
            self.config.r_max
        };

        let bounded_r = smoothed.clamp(self.config.r_min, upper_cap.max(self.config.r_min));
        let next_h = (h * bounded_r).clamp(self.config.h_min, self.config.h_max);
        let actual_ratio = next_h / h;

        // Shift filter history registers.
        if self.just_rejected {
            self.prev_err2 = None;
            self.prev_ratio2 = None;
            self.prev_ratio = None;
        } else {
            self.prev_err2 = self.prev_err;
            self.prev_ratio2 = self.prev_ratio;
            self.prev_ratio = current_step_ratio;
        }

        self.prev_err = Some(e_curr);
        self.prev_accepted_h = Some(h);
        self.rejected_streak = 0;
        self.just_rejected = false;

        Ok(StepDecision {
            next_h,
            accepted: true,
            ratio: actual_ratio,
        })
    }

    fn compute_filter_ratio(
        &self,
        e_curr: f64,
        theta_k: f64,
        k: f64,
        step_ratio_prev: Option<f64>,
    ) -> f64 {
        let (kb1, kb2, kb3, a2, a3) = self.config.kind.normalized_coeffs();
        let inv_k = 1.0 / k;

        let needs_prev1 = kb2 != 0.0 || a2 != 0.0;
        let needs_prev2 = kb3 != 0.0 || a3 != 0.0;

        // Fall back gracefully when sufficient accepted history is not yet populated.
        if needs_prev1 && self.prev_err.is_none() {
            return (theta_k / e_curr).powf(inv_k);
        }

        if needs_prev2 && self.prev_err2.is_none() {
            // If 1 step of history exists, drop to a consistent 2-tap response or elementary I.
            return (theta_k / e_curr).powf(inv_k);
        }

        let mut ratio = (theta_k / e_curr).powf(kb1 * inv_k);

        if let Some(e1) = self.prev_err
            && kb2 != 0.0
        {
            ratio *= (theta_k / e1).powf(kb2 * inv_k);
        }

        if let Some(e2) = self.prev_err2
            && kb3 != 0.0
        {
            ratio *= (theta_k / e2).powf(kb3 * inv_k);
        }

        if let Some(r1) = step_ratio_prev
            && a2 != 0.0
        {
            ratio *= r1.powf(-a2);
        }

        if let Some(r2) = self.prev_ratio
            && a3 != 0.0
        {
            ratio *= r2.powf(-a3);
        }

        if ratio.is_finite() && ratio > 0.0 {
            ratio
        } else {
            self.config.r_max
        }
    }
}

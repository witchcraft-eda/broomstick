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
    /// Optional ratio deadband `(lo, hi)` (`0 < lo <= 1 <= hi`): when the raw
    /// step ratio falls inside `[lo, hi]`, hold the step size constant
    /// (`ratio = 1.0`) so cached LU factorizations remain valid (default `None`).
    pub hold_band: Option<(f64, f64)>,
    /// Acceptance error threshold (default `1.0`; e.g. `1.35` for SPICE3
    /// `CKTtrunc` hysteresis).
    pub accept_tol: f64,
    /// Optional `h_max` snap threshold `(ratio_thresh, err_thresh)`: when an
    /// accepted non-post-rejection proposal satisfies
    /// `proposed >= ratio_thresh * h_max && err_norm <= err_thresh` (with
    /// finite `h_max`), snap cleanly to `h_max` (default `None`).
    pub snap_to_h_max: Option<(f64, f64)>,
    /// Maximum step-growth ratio on the first accepted step immediately
    /// following a rejection (default `1.0`; e.g. `1.15`).
    pub post_reject_max_ratio: f64,
    /// Optional proactive-shrink guard threshold `guard >= 0`: when
    /// `err_norm < guard`, prevent PI/PID/predictive derivative terms from
    /// shrinking the proposed ratio below `1.0` (default `None`).
    pub proactive_shrink_guard: Option<f64>,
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
            hold_band: None,
            accept_tol: 1.0,
            snap_to_h_max: None,
            post_reject_max_ratio: 1.0,
            proactive_shrink_guard: None,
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
            hold_band: None,
            accept_tol: 1.0,
            snap_to_h_max: None,
            post_reject_max_ratio: 1.0,
            proactive_shrink_guard: None,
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

    /// Enable a constant-step ratio deadband `[lo, hi]` (`0 < lo <= 1 <= hi`)
    /// clamping any raw ratio inside `[lo, hi]` to `1.0`.
    #[inline]
    #[must_use]
    pub const fn with_hold_band(mut self, lo: f64, hi: f64) -> Self {
        self.hold_band = Some((lo, hi));
        self
    }

    /// Disable the constant-step ratio hold band.
    #[inline]
    #[must_use]
    pub const fn without_hold_band(mut self) -> Self {
        self.hold_band = None;
        self
    }

    /// Set the error-norm acceptance tolerance (`> 0`, default `1.0`).
    #[inline]
    #[must_use]
    pub const fn with_accept_tol(mut self, accept_tol: f64) -> Self {
        self.accept_tol = accept_tol;
        self
    }

    /// Enable snapping proposed steps to `h_max` when
    /// `proposed >= ratio_thresh * h_max && err_norm <= err_thresh`.
    #[inline]
    #[must_use]
    pub const fn with_snap_to_h_max(mut self, ratio_thresh: f64, err_thresh: f64) -> Self {
        self.snap_to_h_max = Some((ratio_thresh, err_thresh));
        self
    }

    /// Disable snapping to `h_max`.
    #[inline]
    #[must_use]
    pub const fn without_snap_to_h_max(mut self) -> Self {
        self.snap_to_h_max = None;
        self
    }

    /// Set the post-rejection growth ceiling on the first accepted step after a
    /// rejection (`> 0`, default `1.0`).
    #[inline]
    #[must_use]
    pub const fn with_post_reject_max_ratio(mut self, max_ratio: f64) -> Self {
        self.post_reject_max_ratio = max_ratio;
        self
    }

    /// Prevent PI/PID/predictive derivative terms from shrinking `ratio < 1.0`
    /// whenever `err_norm < guard`.
    #[inline]
    #[must_use]
    pub const fn with_proactive_shrink_guard(mut self, guard: f64) -> Self {
        self.proactive_shrink_guard = Some(guard);
        self
    }

    /// Disable the proactive-shrink guard.
    #[inline]
    #[must_use]
    pub const fn without_proactive_shrink_guard(mut self) -> Self {
        self.proactive_shrink_guard = None;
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
            || !self.accept_tol.is_finite()
            || !self.post_reject_max_ratio.is_finite()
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
            || self.accept_tol <= 0.0
            || self.post_reject_max_ratio <= 0.0
        {
            return Err(Error::InvalidTolerance);
        }

        if let Some(kappa) = self.smooth_kappa
            && (!kappa.is_finite() || kappa <= 0.0)
        {
            return Err(Error::InvalidTolerance);
        }

        if let Some((lo, hi)) = self.hold_band
            && (!lo.is_finite() || !hi.is_finite() || lo <= 0.0 || lo > 1.0 || hi < 1.0)
        {
            return Err(Error::InvalidTolerance);
        }

        if let Some((ratio_thresh, err_thresh)) = self.snap_to_h_max
            && (!ratio_thresh.is_finite()
                || !err_thresh.is_finite()
                || ratio_thresh <= 0.0
                || ratio_thresh > 1.0
                || err_thresh < 0.0)
        {
            return Err(Error::InvalidTolerance);
        }

        if let Some(guard) = self.proactive_shrink_guard
            && (!guard.is_finite() || guard < 0.0)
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
    /// Whether the current trial step is accepted
    /// (`accepted && err_norm <= config.accept_tol`).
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

    /// Dynamically update the estimator order $p \ge 1$ ($k = p + 1$) for
    /// variable-order integrators (e.g. BDF1/BDF2/TR-BDF2) without resetting
    /// filter history.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidTolerance`] if `order == 0`.
    #[inline]
    pub fn set_order(&mut self, order: usize) -> Result<(), Error> {
        if order == 0 {
            return Err(Error::InvalidTolerance);
        }

        self.config.order = order;

        Ok(())
    }

    /// Dynamically update the absolute step-size bounds `(h_min, h_max)` (e.g.
    /// for Verilog-A `$bound_step` constraints) without resetting history.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidTolerance`] if `h_min` is non-finite or `<= 0.0`,
    /// `h_max` is `NaN`, or `h_max < h_min`.
    #[inline]
    pub fn set_step_bounds(&mut self, h_min: f64, h_max: f64) -> Result<(), Error> {
        if !h_min.is_finite() || h_max.is_nan() || h_min <= 0.0 || h_max < h_min {
            return Err(Error::InvalidTolerance);
        }

        self.config.h_min = h_min;
        self.config.h_max = h_max;

        Ok(())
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
    /// `h > 0`, scaled error norm `err_norm` (`<= config.accept_tol` meets
    /// acceptance tolerance), and caller-side acceptance flag `accepted` (pass
    /// `false` when an implicit Newton solve or domain invariant failed).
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
        self.propose_inner(h, h, err_norm, self.config.order, accepted)
    }

    /// Evaluate the digital-filter step controller using an explicit per-step
    /// estimator `order >= 1` ($k = \text{order} + 1$) without mutating
    /// `self.config().order`.
    ///
    /// Performs strictly zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidTolerance`] if `order == 0`, or
    /// [`Error::NonFinite`] if `h` is non-finite or `<= 0.0`, or if `err_norm`
    /// is negative.
    pub fn propose_with_order(
        &mut self,
        h: f64,
        err_norm: f64,
        order: usize,
        accepted: bool,
    ) -> Result<StepDecision, Error> {
        self.propose_inner(h, h, err_norm, order, accepted)
    }

    /// Breakpoint-safe step proposal for a step whose actual width `h_actual`
    /// was truncated below the nominal controller step `h_nominal` (e.g. to
    /// land exactly on a PWL/PULSE source breakpoint or output strobe).
    ///
    /// Uses `h_nominal` rather than breakpoint-shortened `h_actual` when
    /// forming the step-ratio history and updating [`Self::prev_accepted_h`],
    /// so breakpoint hits never corrupt subsequent `h / h_prev` filter ratios.
    ///
    /// Performs strictly zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonFinite`] if `h_actual` or `h_nominal` is non-finite
    /// or `<= 0.0`, or if `err_norm` is negative.
    pub fn propose_truncated(
        &mut self,
        h_actual: f64,
        h_nominal: f64,
        err_norm: f64,
        accepted: bool,
    ) -> Result<StepDecision, Error> {
        self.propose_inner(h_actual, h_nominal, err_norm, self.config.order, accepted)
    }

    fn propose_inner(
        &mut self,
        h_actual: f64,
        h_nominal: f64,
        err_norm: f64,
        order: usize,
        accepted: bool,
    ) -> Result<StepDecision, Error> {
        if order == 0 {
            return Err(Error::InvalidTolerance);
        }

        if !h_actual.is_finite()
            || h_actual <= 0.0
            || !h_nominal.is_finite()
            || h_nominal <= 0.0
            || (err_norm.is_finite() && err_norm < 0.0)
        {
            return Err(Error::NonFinite);
        }

        let k = (order + 1) as f64;
        let inv_k = 1.0 / k;
        let is_accepted = accepted && err_norm.is_finite() && err_norm <= self.config.accept_tol;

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
            let next_h = (h_actual * bounded_r).clamp(self.config.h_min, self.config.h_max);
            let actual_ratio = next_h / h_actual;

            return Ok(StepDecision {
                next_h,
                accepted: false,
                ratio: actual_ratio,
            });
        }

        let e_curr = err_norm.max(1e-16);
        let theta_k = self.config.safety.powf(k);
        let current_step_ratio = self.prev_accepted_h.map(|h_prev| h_nominal / h_prev);

        let raw_ratio = if self.just_rejected {
            // Restart cleanly with elementary I control right after a rejection.
            (theta_k / e_curr).powf(inv_k)
        } else {
            self.compute_filter_ratio(e_curr, theta_k, k, current_step_ratio)
        };

        let guarded_ratio = match self.config.proactive_shrink_guard {
            Some(guard) if err_norm < guard && raw_ratio < 1.0 => 1.0,
            _ => raw_ratio,
        };

        let held_or_smoothed = if let Some((lo, hi)) = self.config.hold_band
            && guarded_ratio >= lo
            && guarded_ratio <= hi
        {
            1.0
        } else {
            match self.config.smooth_kappa {
                Some(kappa) => soderlind_smooth_limit(guarded_ratio, kappa),
                None => guarded_ratio,
            }
        };

        let upper_cap = if self.just_rejected {
            self.config.post_reject_max_ratio.min(self.config.r_max)
        } else {
            self.config.r_max
        };

        let bounded_r = held_or_smoothed.clamp(self.config.r_min, upper_cap.max(self.config.r_min));
        let mut next_h = (h_actual * bounded_r).clamp(self.config.h_min, self.config.h_max);

        if let Some((ratio_thresh, err_thresh)) = self.config.snap_to_h_max
            && self.config.h_max.is_finite()
            && !self.just_rejected
            && next_h >= ratio_thresh * self.config.h_max
            && err_norm <= err_thresh
        {
            next_h = self.config.h_max;
        }

        let actual_ratio = next_h / h_actual;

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
        self.prev_accepted_h = Some(h_nominal);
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

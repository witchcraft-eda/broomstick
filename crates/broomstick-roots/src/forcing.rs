//! Nonlinear forcing-term and pseudo-time-step controllers:
//! - [`EisenstatWalkerForcing`]: Choice 1 and Choice 2 inexact Newton forcing
//!   terms with safeguarding (Eisenstat & Walker, SISC 1996).
//! - [`SwitchedEvolutionRelaxation`]: `SER` pseudo-transient continuation step
//!   controller with stagnation cutback (Mulder & Van Leer 1985; Kelley & Keyes
//!   1998) for `DPTA`/`CEPTA`, `POP`, and `Parareal`.
//!
//! Pure `#![no_std]` (no `alloc` required) with `#![forbid(unsafe_code)]`.

use broomstick_core::math;

use crate::Error;

/// Selection rule for [`EisenstatWalkerForcing`] (Eisenstat & Walker, SISC 1996).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EisenstatWalkerChoice {
    /// Choice 1: compares actual nonlinear residual against the linear model
    /// prediction, yielding Q-superlinear convergence of order
    /// $\varphi = (1 + \sqrt{5})/2 \approx 1.618$ (or quadratic when linear
    /// solves are tight).
    Choice1,
    /// Choice 2: $\eta_k^A = \gamma (\|F_k\| / \|F_{k-1}\|)^\alpha$ with
    /// $\gamma \in (0, 1]$ and $\alpha \in (1, 2]$, yielding Q-order $\alpha$
    /// convergence (Q-quadratic for $\alpha = 2$).
    Choice2,
}

/// Inexact Newton forcing-term controller implementing Eisenstat & Walker
/// (SISC 1996) Choice 1 and Choice 2 with anti-oversolving safeguards.
///
/// At Newton step $k$, the linear solver only needs to satisfy
/// $$\|F(x_k) + J(x_k) s_k\| \le \eta_k \|F(x_k)\|,$$
/// avoiding expensive early linear solves far from the solution while still
/// achieving superlinear or quadratic asymptotic convergence.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EisenstatWalkerForcing {
    /// Forcing-term formula ([`EisenstatWalkerChoice::Choice1`] or
    /// [`EisenstatWalkerChoice::Choice2`]).
    pub choice: EisenstatWalkerChoice,
    /// Upper clamp $\eta_{\max} \in (0, 1)$ (default `0.9`).
    pub eta_max: f64,
    /// Lower clamp $\eta_{\min} \in (0, \eta_{\max}]$ (default `1e-12`).
    pub eta_min: f64,
    /// Multiplier $\gamma \in (0, 1]$ used in Choice 2 and the safeguard
    /// $\gamma \eta_{k-1}^\alpha$ (default `1.0` for Choice 1, `0.9` for Choice 2).
    pub gamma: f64,
    /// Exponent $\alpha \in (1, 2]$ used in Choice 2 and the safeguard
    /// $\gamma \eta_{k-1}^\alpha$ (default $\varphi \approx 1.618$ for Choice 1,
    /// `2.0` for Choice 2).
    pub alpha: f64,
    /// Safeguard activation threshold (default `0.1`): when
    /// $\gamma \eta_{k-1}^\alpha > \text{safeguard\_threshold}$, enforce
    /// $\eta_k \ge \gamma \eta_{k-1}^\alpha$.
    pub safeguard_threshold: f64,
}

impl Default for EisenstatWalkerForcing {
    fn default() -> Self {
        Self::choice2()
    }
}

impl EisenstatWalkerForcing {
    /// Construct Eisenstat–Walker **Choice 1** with standard defaults
    /// (`eta_max = 0.9`, `eta_min = 1e-12`, `gamma = 1.0`,
    /// `alpha = (1 + sqrt(5)) / 2`, `safeguard_threshold = 0.1`).
    #[must_use]
    pub const fn choice1() -> Self {
        Self {
            choice: EisenstatWalkerChoice::Choice1,
            eta_max: 0.9,
            eta_min: 1e-12,
            gamma: 1.0,
            alpha: core::f64::consts::GOLDEN_RATIO,
            safeguard_threshold: 0.1,
        }
    }

    /// Construct Eisenstat–Walker **Choice 2** with standard defaults
    /// (`eta_max = 0.9`, `eta_min = 1e-12`, `gamma = 0.9`, `alpha = 2.0`,
    /// `safeguard_threshold = 0.1`).
    #[must_use]
    pub const fn choice2() -> Self {
        Self {
            choice: EisenstatWalkerChoice::Choice2,
            eta_max: 0.9,
            eta_min: 1e-12,
            gamma: 0.9,
            alpha: 2.0,
            safeguard_threshold: 0.1,
        }
    }

    /// Select Choice 1 or Choice 2.
    #[must_use]
    pub const fn with_choice(mut self, choice: EisenstatWalkerChoice) -> Self {
        self.choice = choice;
        self
    }

    /// Set the upper forcing bound $\eta_{\max} \in (0, 1)$.
    #[must_use]
    pub const fn with_eta_max(mut self, eta_max: f64) -> Self {
        self.eta_max = eta_max;
        self
    }

    /// Set the lower forcing bound $\eta_{\min} \in (0, \eta_{\max}]$.
    #[must_use]
    pub const fn with_eta_min(mut self, eta_min: f64) -> Self {
        self.eta_min = eta_min;
        self
    }

    /// Set the scaling factor $\gamma \in (0, 1]$.
    #[must_use]
    pub const fn with_gamma(mut self, gamma: f64) -> Self {
        self.gamma = gamma;
        self
    }

    /// Set the exponent $\alpha \in (1, 2]$.
    #[must_use]
    pub const fn with_alpha(mut self, alpha: f64) -> Self {
        self.alpha = alpha;
        self
    }

    /// Set the threshold above which the safeguard $\eta_k \ge \gamma \eta_{k-1}^\alpha$
    /// is applied (default `0.1`).
    #[must_use]
    pub const fn with_safeguard_threshold(mut self, threshold: f64) -> Self {
        self.safeguard_threshold = threshold;
        self
    }

    /// Validate all forcing parameters.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidTolerance`] when any parameter is non-finite or
    /// outside its valid mathematical domain.
    pub fn validate(&self) -> Result<(), Error> {
        if !self.eta_max.is_finite()
            || !self.eta_min.is_finite()
            || !self.gamma.is_finite()
            || !self.alpha.is_finite()
            || !self.safeguard_threshold.is_finite()
        {
            return Err(Error::InvalidTolerance);
        }

        if self.eta_min <= 0.0
            || self.eta_max >= 1.0
            || self.eta_min > self.eta_max
            || self.gamma <= 0.0
            || self.gamma > 1.0
            || self.alpha <= 1.0
            || self.safeguard_threshold < 0.0
        {
            return Err(Error::InvalidTolerance);
        }

        Ok(())
    }

    /// Compute the next safeguarded forcing term $\eta_k \in [\eta_{\min}, \eta_{\max}]$
    /// given previous residual norm `res_prev` ($\|F_{k-1}\|$), current residual
    /// norm `res_curr` ($\|F_k\|$), and previous forcing term `eta_prev` ($\eta_{k-1}$).
    ///
    /// For [`EisenstatWalkerChoice::Choice1`], when the exact linear-model residual
    /// $\|F_{k-1} + J_{k-1} s_{k-1}\|$ is available, prefer
    /// [`Self::next_forcing_term_with_linear_residual`]. Without it, Choice 1 bounds
    /// the linear-model residual between `0` and `eta_prev * res_prev`, preserving
    /// superlinear convergence in both exact-solve and boundary-stopped Krylov regimes.
    #[must_use]
    pub fn next_forcing_term(&self, res_prev: f64, res_curr: f64, eta_prev: f64) -> f64 {
        let lo = self.eta_min.min(self.eta_max);
        let hi = self.eta_max;

        if !res_prev.is_finite()
            || !res_curr.is_finite()
            || !eta_prev.is_finite()
            || res_prev <= 0.0
            || res_curr < 0.0
            || eta_prev < 0.0
        {
            return hi;
        }

        let ratio = res_curr / res_prev;

        let eta_raw = match self.choice {
            EisenstatWalkerChoice::Choice1 => {
                if ratio >= 1.0 {
                    ratio
                } else {
                    ratio.min((ratio - eta_prev).abs())
                }
            }
            EisenstatWalkerChoice::Choice2 => {
                if ratio == 0.0 {
                    0.0
                } else {
                    self.gamma * math::pow(ratio, self.alpha)
                }
            }
        };

        self.apply_safeguard_and_clamp(eta_raw, eta_prev, lo, hi)
    }

    /// Compute the next safeguarded forcing term using the exact previous linear
    /// model residual `lin_res_prev` $= \|F(x_{k-1}) + J(x_{k-1}) s_{k-1}\|$.
    ///
    /// For [`EisenstatWalkerChoice::Choice1`], this implements Equation (2.2) of
    /// Eisenstat & Walker (SISC 1996) verbatim:
    /// $$\eta_k^A = \frac{\bigl|\|F(x_k)\| - \|F(x_{k-1}) + J(x_{k-1}) s_{k-1}\|\bigr|}{\|F(x_{k-1})\|}.$$
    /// For [`EisenstatWalkerChoice::Choice2`], this is identical to
    /// [`Self::next_forcing_term`].
    #[must_use]
    pub fn next_forcing_term_with_linear_residual(
        &self,
        res_prev: f64,
        res_curr: f64,
        lin_res_prev: f64,
        eta_prev: f64,
    ) -> f64 {
        let lo = self.eta_min.min(self.eta_max);
        let hi = self.eta_max;

        if !res_prev.is_finite()
            || !res_curr.is_finite()
            || !lin_res_prev.is_finite()
            || !eta_prev.is_finite()
            || res_prev <= 0.0
            || res_curr < 0.0
            || lin_res_prev < 0.0
            || eta_prev < 0.0
        {
            return hi;
        }

        let eta_raw = match self.choice {
            EisenstatWalkerChoice::Choice1 => (res_curr - lin_res_prev).abs() / res_prev,
            EisenstatWalkerChoice::Choice2 => {
                let ratio = res_curr / res_prev;

                if ratio == 0.0 {
                    0.0
                } else {
                    self.gamma * math::pow(ratio, self.alpha)
                }
            }
        };

        self.apply_safeguard_and_clamp(eta_raw, eta_prev, lo, hi)
    }

    /// Prevent final-step oversolving (Eisenstat & Walker 1996, §2.2) by raising
    /// $\eta_k$ to at least $0.5 \cdot \text{target\_tol} / \|F(x_k)\|$ (capped at
    /// `eta_max`) whenever the next step is expected to meet `target_tol`.
    #[must_use]
    pub fn clamp_for_tolerance(&self, eta: f64, res_curr: f64, target_tol: f64) -> f64 {
        if !eta.is_finite()
            || !res_curr.is_finite()
            || !target_tol.is_finite()
            || res_curr <= 0.0
            || target_tol <= 0.0
        {
            return eta.clamp(self.eta_min.min(self.eta_max), self.eta_max);
        }

        let oversolve_floor = 0.5 * target_tol / res_curr;

        eta.max(oversolve_floor)
            .clamp(self.eta_min.min(self.eta_max), self.eta_max)
    }

    #[inline]
    fn apply_safeguard_and_clamp(&self, eta_raw: f64, eta_prev: f64, lo: f64, hi: f64) -> f64 {
        let safeguard = if eta_prev > 0.0 {
            self.gamma * math::pow(eta_prev, self.alpha)
        } else {
            0.0
        };

        let guarded = if safeguard > self.safeguard_threshold {
            eta_raw.max(safeguard)
        } else {
            eta_raw
        };

        if !guarded.is_finite() {
            return hi;
        }

        guarded.clamp(lo, hi)
    }
}

/// Diagnostic summary returned by [`SwitchedEvolutionRelaxation::update`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SerStep {
    /// Updated pseudo-time step size $\Delta t_{k+1}$.
    pub dt: f64,
    /// Residual contraction ratio $\|F_{k-1}\| / \|F_k\|$ (`1.0` on the first sample).
    pub ratio: f64,
    /// Whether stagnation cutback was triggered on this update.
    pub stagnated: bool,
    /// Whether $\Delta t_{k+1}$ is clamped at $\Delta t_{\min}$.
    pub hit_min: bool,
    /// Whether $\Delta t_{k+1}$ is clamped at $\Delta t_{\max}$.
    pub hit_max: bool,
}

/// Switched Evolution Relaxation (`SER`) pseudo-time step-size controller
/// (Mulder & Van Leer 1985; Kelley & Keyes 1998):
/// $$\Delta t_{k+1} = \operatorname{clamp}\!\left(\Delta t_k \left(\frac{\|F_{k-1}\|}{\|F_k\|}\right)^p,\; \Delta t_{\min},\; \Delta t_{\max}\right)$$
/// augmented with automatic stagnation detection and cutback for `DPTA`/`CEPTA`,
/// `POP`, and `Parareal` nonlinear continuation loops.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SwitchedEvolutionRelaxation {
    dt: f64,
    dt_min: f64,
    dt_max: f64,
    power: f64,
    max_growth: f64,
    stagnation_ratio: f64,
    stagnation_cutback: f64,
    stagnation_patience: usize,
    prev_res: Option<f64>,
    stagnant_steps: usize,
}

impl SwitchedEvolutionRelaxation {
    /// Construct a new `SER` controller starting at `dt_initial` bounded within
    /// `[dt_min, dt_max]` with default exponent `p = 1.0`, `stagnation_ratio = 0.99`,
    /// `stagnation_cutback = 0.5`, and `stagnation_patience = 1`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidTolerance`] if any step bound is non-finite,
    /// non-positive, or misordered (`dt_min > dt_initial` or `dt_initial > dt_max`).
    pub fn new(dt_initial: f64, dt_min: f64, dt_max: f64) -> Result<Self, Error> {
        if !dt_initial.is_finite()
            || !dt_min.is_finite()
            || !dt_max.is_finite()
            || dt_min <= 0.0
            || dt_initial < dt_min
            || dt_initial > dt_max
        {
            return Err(Error::InvalidTolerance);
        }

        Ok(Self {
            dt: dt_initial,
            dt_min,
            dt_max,
            power: 1.0,
            max_growth: f64::INFINITY,
            stagnation_ratio: 0.99,
            stagnation_cutback: 0.5,
            stagnation_patience: 1,
            prev_res: None,
            stagnant_steps: 0,
        })
    }

    /// Set the `SER` exponent $p > 0$ (default `1.0`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidTolerance`] when `power` is non-finite or `<= 0.0`.
    pub fn with_power(mut self, power: f64) -> Result<Self, Error> {
        if !power.is_finite() || power <= 0.0 {
            return Err(Error::InvalidTolerance);
        }

        self.power = power;
        Ok(self)
    }

    /// Cap single-step multiplicative step-size growth to at most `max_growth >= 1.0`
    /// (`f64::INFINITY` disables the per-step growth cap).
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidTolerance`] when `max_growth` is NaN or `< 1.0`.
    pub fn with_max_growth(mut self, max_growth: f64) -> Result<Self, Error> {
        if max_growth.is_nan() || max_growth < 1.0 {
            return Err(Error::InvalidTolerance);
        }

        self.max_growth = max_growth;
        Ok(self)
    }

    /// Configure stagnation detection and cutback:
    /// - `stagnation_ratio` $\in (0, 1]$: a step is stagnant when
    ///   $\|F_k\| \ge \text{stagnation\_ratio} \cdot \|F_{k-1}\|$ (default `0.99`),
    /// - `cutback` $\in (0, 1)$: multiplicative shrink factor applied on stagnation
    ///   or explicit [`Self::cutback`] calls (default `0.5`),
    /// - `patience` $\ge 1$: consecutive stagnant steps before cutback engages
    ///   (default `1`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidTolerance`] for invalid bounds or `patience == 0`.
    pub fn with_stagnation_policy(
        mut self,
        stagnation_ratio: f64,
        cutback: f64,
        patience: usize,
    ) -> Result<Self, Error> {
        if !stagnation_ratio.is_finite()
            || !cutback.is_finite()
            || stagnation_ratio <= 0.0
            || stagnation_ratio > 1.0
            || cutback <= 0.0
            || cutback >= 1.0
            || patience == 0
        {
            return Err(Error::InvalidTolerance);
        }

        self.stagnation_ratio = stagnation_ratio;
        self.stagnation_cutback = cutback;
        self.stagnation_patience = patience;
        Ok(self)
    }

    /// Current pseudo-time step size $\Delta t_k$.
    #[inline]
    #[must_use]
    pub const fn dt(&self) -> f64 {
        self.dt
    }

    /// Lower step bound $\Delta t_{\min}$.
    #[inline]
    #[must_use]
    pub const fn dt_min(&self) -> f64 {
        self.dt_min
    }

    /// Upper step bound $\Delta t_{\max}$.
    #[inline]
    #[must_use]
    pub const fn dt_max(&self) -> f64 {
        self.dt_max
    }

    /// Exponent $p$.
    #[inline]
    #[must_use]
    pub const fn power(&self) -> f64 {
        self.power
    }

    /// Last recorded residual norm $\|F_{k-1}\|$, if any.
    #[inline]
    #[must_use]
    pub const fn prev_residual(&self) -> Option<f64> {
        self.prev_res
    }

    /// Number of consecutive stagnant updates observed so far.
    #[inline]
    #[must_use]
    pub const fn stagnant_steps(&self) -> usize {
        self.stagnant_steps
    }

    /// Whether the current step size has reached $\Delta t_{\min}$.
    #[inline]
    #[must_use]
    pub fn is_at_min(&self) -> bool {
        self.dt <= self.dt_min
    }

    /// Reset residual history and set the step size back to `dt_initial`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidTolerance`] if `dt_initial` is outside
    /// `[dt_min, dt_max]` or non-finite.
    pub fn reset(&mut self, dt_initial: f64) -> Result<(), Error> {
        if !dt_initial.is_finite() || dt_initial < self.dt_min || dt_initial > self.dt_max {
            return Err(Error::InvalidTolerance);
        }

        self.dt = dt_initial;
        self.prev_res = None;
        self.stagnant_steps = 0;
        Ok(())
    }

    /// Explicitly cut back $\Delta t$ by `stagnation_cutback` (for example after
    /// a failed inner Newton step), clamped to $\Delta t_{\min}$, without altering
    /// `prev_residual`.
    pub fn cutback(&mut self) -> f64 {
        self.dt = (self.dt * self.stagnation_cutback).clamp(self.dt_min, self.dt_max);
        self.dt
    }

    /// Update the controller with the new residual norm `res_curr` ($\|F_k\|$)
    /// and return the next step size $\Delta t_{k+1}$.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonFinite`] if `res_curr` is negative or non-finite.
    pub fn next_dt(&mut self, res_curr: f64) -> Result<f64, Error> {
        self.update(res_curr).map(|step| step.dt)
    }

    /// Update the controller with the new residual norm `res_curr` ($\|F_k\|$)
    /// and return full step diagnostics.
    ///
    /// On the first call (when no prior residual has been recorded), the initial
    /// $\Delta t_0$ is preserved and `res_curr` is stored as $\|F_0\|$.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonFinite`] if `res_curr` is negative or non-finite.
    pub fn update(&mut self, res_curr: f64) -> Result<SerStep, Error> {
        if !res_curr.is_finite() || res_curr < 0.0 {
            return Err(Error::NonFinite);
        }

        let Some(res_prev) = self.prev_res else {
            self.prev_res = Some(res_curr);

            return Ok(SerStep {
                dt: self.dt,
                ratio: 1.0,
                stagnated: false,
                hit_min: self.dt <= self.dt_min,
                hit_max: self.dt >= self.dt_max,
            });
        };

        if res_curr == 0.0 {
            self.dt = self.dt_max;
            self.prev_res = Some(0.0);
            self.stagnant_steps = 0;

            return Ok(SerStep {
                dt: self.dt,
                ratio: f64::INFINITY,
                stagnated: false,
                hit_min: self.dt <= self.dt_min,
                hit_max: true,
            });
        }

        if res_prev == 0.0 {
            self.stagnant_steps = self.stagnant_steps.saturating_add(1);
            self.dt = (self.dt * self.stagnation_cutback).clamp(self.dt_min, self.dt_max);
            self.prev_res = Some(res_curr);

            return Ok(SerStep {
                dt: self.dt,
                ratio: 0.0,
                stagnated: true,
                hit_min: self.dt <= self.dt_min,
                hit_max: self.dt >= self.dt_max,
            });
        }

        let ratio = res_prev / res_curr;
        let raw_factor = math::pow(ratio, self.power);
        let factor = if raw_factor.is_finite() {
            raw_factor.min(self.max_growth)
        } else {
            self.max_growth
        };

        let mut candidate = self.dt * factor;
        let is_stagnant = res_curr >= self.stagnation_ratio * res_prev;
        let mut stagnated = false;

        if is_stagnant {
            self.stagnant_steps = self.stagnant_steps.saturating_add(1);

            if self.stagnant_steps >= self.stagnation_patience {
                candidate = candidate.min(self.dt * self.stagnation_cutback);
                stagnated = true;
            }
        } else {
            self.stagnant_steps = 0;
        }

        if !candidate.is_finite() {
            candidate = self.dt_max;
        }

        self.dt = candidate.clamp(self.dt_min, self.dt_max);
        self.prev_res = Some(res_curr);

        Ok(SerStep {
            dt: self.dt,
            ratio,
            stagnated,
            hit_min: self.dt <= self.dt_min,
            hit_max: self.dt >= self.dt_max,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::vec::Vec;

    use super::*;

    /// Solve `J * s = -F` inexactly by scaling the exact Newton step with a
    /// controlled orthogonal/collinear perturbation achieving relative linear
    /// residual `eta` (`||F + J * s|| == target_eta * ||F||`).
    fn run_inexact_newton_2d(forcing: EisenstatWalkerForcing) -> (Vec<f64>, Vec<f64>) {
        // Nonlinear system:
        // F0(x, y) = x^2 + y^2 - 4 = 0
        // F1(x, y) = exp(x) + y - 1 = 0
        let f = |x: f64, y: f64| (x * x + y * y - 4.0, x.exp() + y - 1.0);
        let j = |x: f64, y: f64| (2.0 * x, 2.0 * y, x.exp(), 1.0);

        let mut x = 1.5_f64;
        let mut y = -1.2_f64;
        let mut eta = 0.5_f64;

        let mut residuals = Vec::new();
        let mut etas = Vec::new();

        for _ in 0..20 {
            let (f0, f1) = f(x, y);
            let res_prev = (f0 * f0 + f1 * f1).sqrt();
            residuals.push(res_prev);
            etas.push(eta);

            if res_prev < 1e-13 {
                break;
            }

            // Exact Newton step s_exact = -J^{-1} F.
            let (j00, j01, j10, j11) = j(x, y);
            let det = j00 * j11 - j01 * j10;
            let sx_exact = (-j11 * f0 + j01 * f1) / det;
            let sy_exact = (j10 * f0 - j00 * f1) / det;

            // Perturb exact step so linear residual equals `eta * F`:
            // F + J * ((1 - eta) * s_exact) = eta * F, norm = eta * ||F||.
            let scale = 1.0 - eta;
            let sx = scale * sx_exact;
            let sy = scale * sy_exact;
            let lin_res_prev = eta * res_prev;

            x += sx;
            y += sy;

            let (nf0, nf1) = f(x, y);
            let res_curr = (nf0 * nf0 + nf1 * nf1).sqrt();

            eta = match forcing.choice {
                EisenstatWalkerChoice::Choice1 => forcing.next_forcing_term_with_linear_residual(
                    res_prev,
                    res_curr,
                    lin_res_prev,
                    eta,
                ),
                EisenstatWalkerChoice::Choice2 => {
                    forcing.next_forcing_term(res_prev, res_curr, eta)
                }
            };
        }

        (residuals, etas)
    }

    #[test]
    fn eisenstat_walker_choice1_and_choice2_achieve_superlinear_and_quadratic_convergence() {
        let ew1 = EisenstatWalkerForcing::choice1();
        let ew2 = EisenstatWalkerForcing::choice2();

        assert!(ew1.validate().is_ok());
        assert!(ew2.validate().is_ok());

        let (res1, _) = run_inexact_newton_2d(ew1);
        let (res2, _) = run_inexact_newton_2d(ew2);

        assert!(
            *res1.last().unwrap() < 1e-13,
            "Choice 1 did not converge: {res1:?}"
        );
        assert!(
            *res2.last().unwrap() < 1e-13,
            "Choice 2 did not converge: {res2:?}"
        );
        assert!(res1.len() <= 12, "Choice 1 too slow: {} iters", res1.len());
        assert!(res2.len() <= 12, "Choice 2 too slow: {} iters", res2.len());

        // Verify Choice 2 asymptotic quadratic convergence order on the last
        // pre-roundoff triplet (before f64 machine-epsilon saturation).
        let valid: Vec<f64> = res2.iter().copied().filter(|&r| r > 1e-13).collect();
        let m = valid.len();
        let r_prev = valid[m - 3];
        let r_curr = valid[m - 2];
        let r_next = valid[m - 1];
        let order_est = (r_next / r_curr).ln() / (r_curr / r_prev).ln();

        assert!(
            order_est > 1.7,
            "Choice 2 expected near-quadratic order, got {order_est:.3} from {res2:?}"
        );

        // Also verify Choice 1 without explicit linear residual converges quickly.
        let mut x = 1.5_f64;
        let mut y = -1.2_f64;
        let mut eta = 0.5_f64;
        let mut final_res = f64::INFINITY;

        for _ in 0..16 {
            let f0 = x * x + y * y - 4.0;
            let f1 = x.exp() + y - 1.0;
            let res_prev = (f0 * f0 + f1 * f1).sqrt();

            if res_prev < 1e-13 {
                final_res = res_prev;
                break;
            }

            let det = 2.0 * x - 2.0 * y * x.exp();
            let scale = 1.0 - eta;
            x += scale * (-f0 + 2.0 * y * f1) / det;
            y += scale * (x.exp() * f0 - 2.0 * x * f1) / det;

            let nf0 = x * x + y * y - 4.0;
            let nf1 = x.exp() + y - 1.0;
            final_res = (nf0 * nf0 + nf1 * nf1).sqrt();
            eta = ew1.next_forcing_term(res_prev, final_res, eta);
        }

        assert!(
            final_res < 1e-13,
            "Choice 1 (3-arg) failed to converge: {final_res}"
        );
    }

    #[test]
    fn eisenstat_walker_safeguard_prevents_premature_drop_and_disengages_below_threshold() {
        let ew = EisenstatWalkerForcing::choice2()
            .with_gamma(0.9)
            .with_alpha(2.0)
            .with_safeguard_threshold(0.1)
            .with_eta_min(1e-10)
            .with_eta_max(0.9);

        // Above threshold: gamma * eta_prev^alpha = 0.9 * 0.5^2 = 0.225 > 0.1.
        // Even if residual dropped 1000x (eta_raw = 9e-7), safeguard floors eta at 0.225.
        let eta_guarded = ew.next_forcing_term(1.0, 1e-3, 0.5);

        assert!((eta_guarded - 0.225).abs() < 1e-15);

        // Below threshold: gamma * eta_prev^alpha = 0.9 * 0.2^2 = 0.036 <= 0.1.
        // Safeguard disengages so eta drops all the way to gamma * (1e-3)^2 = 9e-7.
        let eta_unguarded = ew.next_forcing_term(1.0, 1e-3, 0.2);

        assert!((eta_unguarded - 9e-7).abs() < 1e-15);

        // Clamps to eta_max on residual growth and eta_min on tiny residual.
        assert_eq!(ew.next_forcing_term(1.0, 5.0, 0.1), 0.9);
        assert_eq!(ew.next_forcing_term(1.0, 1e-8, 0.1), 1e-10);
    }

    #[test]
    fn ser_controller_scales_clamps_and_cuts_back_on_stagnation() {
        let mut ser = SwitchedEvolutionRelaxation::new(0.1, 1e-4, 10.0)
            .unwrap()
            .with_power(1.5)
            .unwrap()
            .with_stagnation_policy(0.98, 0.5, 1)
            .unwrap();

        // First observation seeds prev_res without changing dt.
        let s0 = ser.update(1.0).unwrap();

        assert_eq!(s0.dt, 0.1);
        assert!(!s0.stagnated);

        // 4x residual drop: dt_new = 0.1 * 4^1.5 = 0.8.
        let s1 = ser.update(0.25).unwrap();

        assert!((s1.dt - 0.8).abs() < 1e-14);
        assert!(!s1.stagnated);

        // Stagnation (res_curr = 0.249 >= 0.98 * 0.25): cutback to 0.5 * 0.8 = 0.4.
        let s2 = ser.update(0.249).unwrap();

        assert!(s2.stagnated);
        assert!((s2.dt - 0.4).abs() < 1e-14);

        // Huge drop clamps cleanly at dt_max = 10.0.
        let s3 = ser.update(1e-4).unwrap();

        assert!(s3.hit_max);
        assert_eq!(s3.dt, 10.0);

        // Explicit cutback halves dt cleanly.
        assert_eq!(ser.cutback(), 5.0);
    }
}

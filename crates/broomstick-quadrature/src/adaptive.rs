//! Shared configuration, report, and error types for adaptive callback quadrature.

use core::convert::Infallible;

use crate::{gauss_kronrod_with, tanh_sinh_with, try_gauss_kronrod_with, try_tanh_sinh_with};

/// Configuration for adaptive callback quadrature ([`crate::gauss_kronrod`],
/// [`crate::tanh_sinh`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdaptiveOptions {
    /// Absolute error tolerance (`>= 0.0`, finite).
    pub abs_tol: f64,
    /// Relative error tolerance (`>= 0.0`, finite).
    pub rel_tol: f64,
    /// Maximum number of adaptive subdivisions (for Gauss–Kronrod) or
    /// refinement levels (for tanh-sinh).
    pub max_subdivisions: usize,
}

impl Default for AdaptiveOptions {
    #[inline]
    fn default() -> Self {
        Self {
            abs_tol: 1e-10,
            rel_tol: 1e-10,
            max_subdivisions: 200,
        }
    }
}

impl AdaptiveOptions {
    /// Set the absolute error tolerance.
    #[inline]
    #[must_use]
    pub fn with_abs_tol(mut self, abs_tol: f64) -> Self {
        self.abs_tol = abs_tol;
        self
    }

    /// Set the relative error tolerance.
    #[inline]
    #[must_use]
    pub fn with_rel_tol(mut self, rel_tol: f64) -> Self {
        self.rel_tol = rel_tol;
        self
    }

    /// Set the maximum number of subdivisions or refinement levels.
    #[inline]
    #[must_use]
    pub fn with_max_subdivisions(mut self, max_subdivisions: usize) -> Self {
        self.max_subdivisions = max_subdivisions;
        self
    }

    /// Integrate `f` over `[a, b]` using globally adaptive Gauss–Kronrod `G7-K15`
    /// with these options.
    ///
    /// # Errors
    ///
    /// Rejects negative or nonfinite tolerances and nonfinite bounds, samples, or totals.
    pub fn gauss_kronrod(
        self,
        a: f64,
        b: f64,
        f: impl FnMut(f64) -> f64,
    ) -> Result<AdaptiveReport, CallbackError> {
        gauss_kronrod_with(a, b, self, f)
    }

    /// Integrate a fallible callback `f` over `[a, b]` using globally adaptive
    /// Gauss–Kronrod `G7-K15` with these options.
    ///
    /// # Errors
    ///
    /// Propagates [`CallbackError::Evaluation`] and rejects invalid tolerances or
    /// nonfinite bounds, samples, or totals.
    pub fn try_gauss_kronrod<E>(
        self,
        a: f64,
        b: f64,
        f: impl FnMut(f64) -> Result<f64, E>,
    ) -> Result<AdaptiveReport, CallbackError<E>> {
        try_gauss_kronrod_with(a, b, self, f)
    }

    /// Integrate `f` over `[a, b]` using tanh-sinh (double-exponential) quadrature
    /// with these options.
    ///
    /// # Errors
    ///
    /// Rejects negative or nonfinite tolerances and nonfinite bounds, samples, or totals.
    pub fn tanh_sinh(
        self,
        a: f64,
        b: f64,
        f: impl FnMut(f64) -> f64,
    ) -> Result<AdaptiveReport, CallbackError> {
        tanh_sinh_with(a, b, self, f)
    }

    /// Integrate a fallible callback `f` over `[a, b]` using tanh-sinh
    /// (double-exponential) quadrature with these options.
    ///
    /// # Errors
    ///
    /// Propagates [`CallbackError::Evaluation`] and rejects invalid tolerances or
    /// nonfinite bounds, samples, or totals.
    pub fn try_tanh_sinh<E>(
        self,
        a: f64,
        b: f64,
        f: impl FnMut(f64) -> Result<f64, E>,
    ) -> Result<AdaptiveReport, CallbackError<E>> {
        try_tanh_sinh_with(a, b, self, f)
    }

    pub(crate) fn validate<E>(self) -> Result<(), CallbackError<E>> {
        if !self.abs_tol.is_finite()
            || self.abs_tol < 0.0
            || !self.rel_tol.is_finite()
            || self.rel_tol < 0.0
        {
            return Err(CallbackError::InvalidTolerance);
        }

        Ok(())
    }

    #[inline]
    pub(crate) fn tolerance_for(self, estimate: f64) -> f64 {
        self.abs_tol.max(self.rel_tol * estimate.abs())
    }
}

/// Summary returned by adaptive callback quadrature.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdaptiveReport {
    /// Estimated definite integral over `[a, b]`.
    pub value: f64,
    /// Conservative absolute error estimate (`>= 0.0`).
    pub error: f64,
    /// Total number of integrand evaluations performed.
    pub evaluations: usize,
    /// Number of subdivisions (Gauss–Kronrod) or refinement levels (tanh-sinh) performed.
    pub subdivisions: usize,
    /// Whether `error <= max(abs_tol, rel_tol * |value|)`.
    pub converged: bool,
}

/// Error returned by callback-based quadrature routines.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum CallbackError<E = Infallible> {
    /// A tolerance was negative or nonfinite.
    #[error("quadrature tolerances must be finite and nonnegative")]
    InvalidTolerance,
    /// An integration limit, integrand value, or accumulated result was infinite or NaN.
    #[error("non-finite integration bound, sample, or result")]
    NonFinite,
    /// The integrand callback returned an error.
    #[error("integrand evaluation failed ({0})")]
    Evaluation(#[source] E),
}

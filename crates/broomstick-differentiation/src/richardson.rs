//! Adaptive Richardson extrapolation over central finite differences (Ridders' method).
//!
//! Eliminates $O(h^2)$, $O(h^4)$, $O(h^6)$, ... truncation error terms in a
//! fixed-size stack Neville tableau without heap allocation, returning both the
//! refined derivative and a conservative error estimate.

use broomstick_core::{Float, Scaled, checked::perturb};

use crate::{Error, checked, secant_scaled};

const MAX_TABLEAU: usize = 12;

/// Configuration for [`richardson_with`] and [`try_richardson_with`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RichardsonOptions<F> {
    /// Starting step size `h_0 > 0`. Each refinement level halves `h`.
    pub initial_step: F,
    /// Absolute error tolerance (`>= 0`, finite).
    pub abs_tol: F,
    /// Relative error tolerance (`>= 0`, finite).
    pub rel_tol: F,
    /// Maximum number of halving levels (`1..=12`). Level `k` eliminates up to `O(h^(2k))`.
    pub max_levels: usize,
}

impl<F: Float> Default for RichardsonOptions<F> {
    fn default() -> Self {
        let tol = F::EPSILON.powf(F::from_f64(0.75));

        Self {
            initial_step: F::from_f64(0.0625),
            abs_tol: tol,
            rel_tol: tol,
            max_levels: 8,
        }
    }
}

impl<F: Float> RichardsonOptions<F> {
    /// Set the initial finite-difference step `h_0 > 0`.
    #[must_use]
    pub fn with_initial_step(mut self, step: F) -> Self {
        self.initial_step = step;
        self
    }

    /// Set the absolute error tolerance.
    #[must_use]
    pub fn with_abs_tol(mut self, tol: F) -> Self {
        self.abs_tol = tol;
        self
    }

    /// Set the relative error tolerance.
    #[must_use]
    pub fn with_rel_tol(mut self, tol: F) -> Self {
        self.rel_tol = tol;
        self
    }

    /// Set the maximum number of Richardson refinement levels (`1..=12`).
    #[must_use]
    pub fn with_max_levels(mut self, levels: usize) -> Self {
        self.max_levels = levels;
        self
    }
}

/// Result and diagnostics from Richardson-extrapolated numerical differentiation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RichardsonReport<F> {
    /// Extrapolated first derivative estimate.
    pub value: F,
    /// Conservative absolute error estimate (`>= 0`).
    pub error: F,
    /// Number of callback evaluations performed (`2 * levels`).
    pub evaluations: usize,
    /// Number of step-halving levels completed.
    pub levels: usize,
    /// Whether `error <= max(abs_tol, rel_tol * |value|)`.
    pub converged: bool,
}

/// Estimate `f'(x)` via adaptive Richardson extrapolation over central differences
/// using [`RichardsonOptions::default`].
///
/// # Errors
///
/// Rejects invalid coordinates, unresolved initial steps, or non-finite samples.
pub fn richardson<F: Float>(mut f: impl FnMut(F) -> F, x: F) -> Result<RichardsonReport<F>, Error> {
    try_richardson(|t| Ok(f(t)), x)
}

/// Fallible variant of [`richardson`] with default options.
///
/// # Errors
///
/// Propagates [`Error::Evaluation`] and rejects invalid coordinates or steps.
pub fn try_richardson<F: Float, E>(
    f: impl FnMut(F) -> Result<F, E>,
    x: F,
) -> Result<RichardsonReport<F>, Error<E>> {
    let scale = x.abs().max(F::ONE);
    let mut opts = RichardsonOptions::<F>::default();

    if scale.is_finite() {
        opts.initial_step *= scale;
    }

    try_richardson_with(f, x, opts)
}

/// Estimate `f'(x)` via adaptive Richardson extrapolation with explicit [`RichardsonOptions`].
///
/// # Errors
///
/// Rejects invalid options, non-finite coordinates, or non-finite samples.
pub fn richardson_with<F: Float>(
    mut f: impl FnMut(F) -> F,
    x: F,
    opts: RichardsonOptions<F>,
) -> Result<RichardsonReport<F>, Error> {
    try_richardson_with(|t| Ok(f(t)), x, opts)
}

/// Fallible variant of [`richardson_with`] with explicit [`RichardsonOptions`].
///
/// # Errors
///
/// Propagates [`Error::Evaluation`] and rejects invalid options or non-finite values.
pub fn try_richardson_with<F: Float, E>(
    mut f: impl FnMut(F) -> Result<F, E>,
    x: F,
    opts: RichardsonOptions<F>,
) -> Result<RichardsonReport<F>, Error<E>> {
    if !opts.initial_step.is_finite()
        || opts.initial_step <= F::ZERO
        || !opts.abs_tol.is_finite()
        || opts.abs_tol < F::ZERO
        || !opts.rel_tol.is_finite()
        || opts.rel_tol < F::ZERO
        || opts.max_levels == 0
        || opts.max_levels > MAX_TABLEAU
    {
        return Err(Error::Step);
    }

    if !x.is_finite() {
        return Err(Error::Range);
    }

    let half = F::from_f64(0.5);
    let two = F::from_f64(2.0);
    let four = F::from_f64(4.0);

    // Current and previous rows of the Neville–Richardson tableau.
    let mut prev = [F::ZERO; MAX_TABLEAU];
    let mut curr = [F::ZERO; MAX_TABLEAU];

    let mut h = opts.initial_step;
    let mut evaluations = 0usize;
    let mut levels = 0usize;
    let mut best_val = F::ZERO;
    let mut best_err = F::INFINITY;
    let mut converged = false;

    for i in 0..opts.max_levels {
        let Ok(hi) = perturb(x, h) else {
            if i == 0 {
                return Err(Error::Step);
            }
            break;
        };
        let Ok(lo) = perturb(x, -h) else {
            if i == 0 {
                return Err(Error::Step);
            }
            break;
        };

        let fhi = f(hi).map_err(Error::Evaluation)?;
        let flo = f(lo).map_err(Error::Evaluation)?;
        evaluations += 2;

        if !fhi.is_finite() || !flo.is_finite() {
            return Err(Error::Range);
        }

        let width = Scaled::from(hi) - Scaled::from(lo);
        curr[0] = checked(secant_scaled(flo, fhi, width))?;
        levels = i + 1;

        if i == 0 {
            best_val = curr[0];
        } else {
            let mut factor = four;

            for j in 1..=i {
                let denom = factor - F::ONE;
                let extrap = (factor * curr[j - 1] - prev[j - 1]) / denom;

                if !extrap.is_finite() {
                    break;
                }

                curr[j] = extrap;

                let err = (extrap - curr[j - 1])
                    .abs()
                    .max((extrap - prev[j - 1]).abs());

                if err <= best_err {
                    best_err = err;
                    best_val = extrap;
                }

                factor *= four;
            }

            let tol = opts.abs_tol.max(opts.rel_tol * best_val.abs());

            if best_err <= tol {
                converged = true;
                break;
            }

            // Roundoff-floor guard (Ridders): stop if the highest-order diagonal
            // difference has started growing significantly above the best error.
            if i >= 2 && (curr[i] - prev[i - 1]).abs() >= two * best_err {
                break;
            }
        }

        prev[..=i].copy_from_slice(&curr[..=i]);
        h *= half;
    }

    if !best_err.is_finite() {
        best_err = F::ZERO;
    }

    Ok(RichardsonReport {
        value: best_val,
        error: best_err,
        evaluations,
        levels,
        converged,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn richardson_achieves_high_order_accuracy_with_error_estimate() {
        // f(x) = exp(x) * sin(x), f'(x) = exp(x) * (sin(x) + cos(x))
        let x = 1.2_f64;
        let exact = x.exp() * (x.sin() + x.cos());
        let rep = richardson(|t| t.exp() * t.sin(), x).unwrap();

        assert!(rep.converged, "report: {rep:?}");
        assert!((rep.value - exact).abs() <= 1e-12 * exact.abs());
        assert!(rep.error <= 1e-11 * exact.abs());
        assert!(rep.evaluations <= 16);

        // Works in f32 and propagates callback errors.
        let x32 = 0.7_f32;
        let exact32 = x32.cos();
        let rep32 = richardson(f32::sin, x32).unwrap();

        assert!(rep32.converged, "rep32: {rep32:?}");
        assert!((rep32.value - exact32).abs() <= 1e-5);

        assert_eq!(
            try_richardson(|_: f64| Err("fail"), 1.0),
            Err(Error::Evaluation("fail"))
        );
        assert_eq!(
            richardson_with(
                |t: f64| t,
                1.0,
                RichardsonOptions::default().with_max_levels(0)
            ),
            Err(Error::Step)
        );
    }
}

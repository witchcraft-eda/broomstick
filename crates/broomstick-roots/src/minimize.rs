//! Bounded 1D minimization via Brent's parabolic/golden-section method.

use core::convert::Infallible;

use broomstick_core::{Float, Scaled};

/// Stopping tolerances and iteration limit for 1D bounded minimization.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MinimizeOptions<F> {
    /// Absolute coordinate tolerance (`>= 0`, finite).
    pub x_atol: F,
    /// Relative coordinate tolerance (`>= 0`, finite), combined as
    /// `tol = x_rtol * |x| + x_atol`.
    pub x_rtol: F,
    /// Maximum number of refinement iterations after the initial probe.
    pub max_iterations: usize,
}

impl<F: Float> Default for MinimizeOptions<F> {
    #[inline]
    fn default() -> Self {
        let root_eps = F::EPSILON.sqrt();

        Self {
            x_atol: root_eps,
            x_rtol: root_eps,
            max_iterations: 500,
        }
    }
}

impl<F: Float> MinimizeOptions<F> {
    /// Set the absolute coordinate tolerance.
    #[inline]
    #[must_use]
    pub fn with_x_atol(mut self, x_atol: F) -> Self {
        self.x_atol = x_atol;
        self
    }

    /// Alias for [`Self::with_x_atol`].
    #[inline]
    #[must_use]
    pub fn with_abs_tol(self, tolerance: F) -> Self {
        self.with_x_atol(tolerance)
    }

    /// Set the relative coordinate tolerance.
    #[inline]
    #[must_use]
    pub fn with_x_rtol(mut self, x_rtol: F) -> Self {
        self.x_rtol = x_rtol;
        self
    }

    /// Alias for [`Self::with_x_rtol`].
    #[inline]
    #[must_use]
    pub fn with_rel_tol(self, tolerance: F) -> Self {
        self.with_x_rtol(tolerance)
    }

    /// Set the maximum number of refinement iterations.
    #[inline]
    #[must_use]
    pub fn with_max_iterations(mut self, max_iterations: usize) -> Self {
        self.max_iterations = max_iterations;
        self
    }

    /// Minimize `f` on `[a, b]` using Brent's method with these options.
    ///
    /// # Errors
    ///
    /// Rejects invalid tolerances, reversed or nonfinite bounds, nonfinite objective
    /// values, and exhausted iteration budgets.
    pub fn minimize_brent(
        self,
        a: F,
        b: F,
        f: impl FnMut(F) -> F,
    ) -> Result<MinimizeReport<F>, MinimizeError> {
        minimize_brent_with(a, b, self, f)
    }

    /// Minimize a fallible callback `f` on `[a, b]` using Brent's method with these options.
    ///
    /// # Errors
    ///
    /// Propagates [`MinimizeError::Evaluation`] in addition to bound, tolerance,
    /// nonfinite, and convergence errors.
    pub fn try_minimize_brent<E>(
        self,
        a: F,
        b: F,
        f: impl FnMut(F) -> Result<F, E>,
    ) -> Result<MinimizeReport<F>, MinimizeError<E>> {
        try_minimize_brent_with(a, b, self, f)
    }
}

/// Criterion that accepted the reported minimizer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MinimizeStop {
    /// The bracket around the minimizer satisfied `max(x - lo, hi - x) <= 2 * (x_rtol * |x| + x_atol)`.
    Tolerance,
    /// No representable interior floating-point coordinate remained to refine further.
    Adjacent,
}

/// Summary of a bounded 1D minimization search.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MinimizeReport<F> {
    /// Coordinate of the best minimum found.
    pub x: F,
    /// Objective value `f(x)` at the minimizer.
    pub value: F,
    /// Final ordered enclosing interval `(lo, hi)` containing `x` (`lo <= x <= hi`).
    pub bracket: (F, F),
    /// Number of refinement iterations performed.
    pub iterations: usize,
    /// Total number of callback evaluations performed.
    pub evaluations: usize,
    /// Criterion that stopped the search.
    pub reason: MinimizeStop,
}

/// Failure during 1D bounded minimization.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum MinimizeError<E = Infallible> {
    /// A tolerance was negative or nonfinite.
    #[error("minimization tolerances must be finite and nonnegative")]
    InvalidTolerance,
    /// A coordinate bound or objective value was infinite or NaN.
    #[error("non-finite minimization bound or objective value")]
    NonFinite,
    /// The interval endpoints were reversed (`a > b`).
    #[error("minimization bounds must satisfy a <= b")]
    InvalidBounds,
    /// Iteration limit ended before satisfying the tolerance.
    #[error("minimization stopped after {iterations} iterations at {x} with value {value}")]
    NoConvergence {
        /// Iterations performed.
        iterations: usize,
        /// Evaluations performed.
        evaluations: usize,
        /// Best coordinate found (widened losslessly to `f64`).
        x: f64,
        /// Objective value at `x` (widened losslessly to `f64`).
        value: f64,
    },
    /// The objective callback returned an error.
    #[error("minimization objective failed ({0})")]
    Evaluation(#[source] E),
}

/// Minimize a scalar function `f` on the closed interval `[a, b]` using Brent's
/// combined parabolic interpolation and golden-section search with
/// [`MinimizeOptions::default`].
///
/// The algorithm never evaluates `f` at the boundary endpoints `a` or `b` when
/// `a < b` (supporting open-endpoint singularities such as `x * ln(x)` on
/// `[0, 1]`), and still converges to within `2 * (x_rtol * |x| + x_atol)` of a
/// boundary minimum.
///
/// # Errors
///
/// Rejects reversed or nonfinite bounds, nonfinite objective values, and
/// exhausted iteration budgets.
pub fn minimize_brent<F: Float>(
    a: F,
    b: F,
    f: impl FnMut(F) -> F,
) -> Result<MinimizeReport<F>, MinimizeError> {
    minimize_brent_with(a, b, MinimizeOptions::default(), f)
}

/// Minimize a fallible scalar function `f` on `[a, b]` using Brent's method
/// with [`MinimizeOptions::default`].
///
/// # Errors
///
/// Propagates [`MinimizeError::Evaluation`] in addition to bound, nonfinite,
/// and convergence errors.
pub fn try_minimize_brent<F: Float, E>(
    a: F,
    b: F,
    f: impl FnMut(F) -> Result<F, E>,
) -> Result<MinimizeReport<F>, MinimizeError<E>> {
    try_minimize_brent_with(a, b, MinimizeOptions::default(), f)
}

/// Minimize a scalar function `f` on the closed interval `[a, b]` using Brent's
/// combined parabolic interpolation and golden-section search with explicit
/// [`MinimizeOptions`].
///
/// The algorithm never evaluates `f` at the boundary endpoints `a` or `b` when
/// `a < b` (supporting open-endpoint singularities such as `x * ln(x)` on
/// `[0, 1]`), and still converges to within `2 * (x_rtol * |x| + x_atol)` of a
/// boundary minimum.
///
/// # Errors
///
/// Rejects invalid tolerances, reversed or nonfinite bounds, nonfinite objective
/// values, and exhausted iteration budgets.
pub fn minimize_brent_with<F: Float>(
    a: F,
    b: F,
    options: MinimizeOptions<F>,
    mut f: impl FnMut(F) -> F,
) -> Result<MinimizeReport<F>, MinimizeError> {
    try_minimize_brent_with(a, b, options, |x| Ok(f(x)))
}

/// Minimize a fallible scalar function `f` on `[a, b]` using Brent's method
/// with explicit [`MinimizeOptions`].
///
/// # Errors
///
/// Propagates [`MinimizeError::Evaluation`] in addition to bound, tolerance,
/// nonfinite, and convergence errors.
pub fn try_minimize_brent_with<F: Float, E>(
    a: F,
    b: F,
    options: MinimizeOptions<F>,
    mut f: impl FnMut(F) -> Result<F, E>,
) -> Result<MinimizeReport<F>, MinimizeError<E>> {
    if !options.x_atol.is_finite()
        || options.x_atol < F::ZERO
        || !options.x_rtol.is_finite()
        || options.x_rtol < F::ZERO
    {
        return Err(MinimizeError::InvalidTolerance);
    }

    if !a.is_finite() || !b.is_finite() {
        return Err(MinimizeError::NonFinite);
    }

    if a > b {
        return Err(MinimizeError::InvalidBounds);
    }

    let mut evaluations = 0usize;
    let mut eval = |x: F| -> Result<F, MinimizeError<E>> {
        let y = f(x).map_err(MinimizeError::Evaluation)?;
        evaluations += 1;

        if !y.is_finite() {
            return Err(MinimizeError::NonFinite);
        }

        Ok(y)
    };

    if a == b {
        let value = eval(a)?;

        return Ok(MinimizeReport {
            x: a,
            value,
            bracket: (a, a),
            iterations: 0,
            evaluations,
            reason: MinimizeStop::Tolerance,
        });
    }

    // Golden ratio complement (3 - sqrt(5)) / 2.
    let golden = F::from_f64(0.381_966_011_250_105_1);
    let two = F::from_f64(2.0);
    let half = F::from_f64(0.5);

    let mut lo = a;
    let mut hi = b;

    let mut x =
        (Scaled::from(lo) + Scaled::from(golden) * (Scaled::from(hi) - Scaled::from(lo))).rounded();

    if x <= lo || x >= hi {
        x = lo.midpoint(hi);

        if x <= lo || x >= hi {
            // Adjacent floating-point bounds: pick the better endpoint.
            let flo = eval(lo)?;
            let fhi = eval(hi)?;
            let (best_x, best_f) = if flo <= fhi { (lo, flo) } else { (hi, fhi) };

            return Ok(MinimizeReport {
                x: best_x,
                value: best_f,
                bracket: (lo, hi),
                iterations: 0,
                evaluations,
                reason: MinimizeStop::Adjacent,
            });
        }
    }

    let mut w = x;
    let mut v = x;
    let mut fx = eval(x)?;
    let mut fw = fx;
    let mut fv = fx;

    let mut d = F::ZERO;
    let mut e = F::ZERO;
    let mut iterations = 0usize;

    loop {
        let mid = lo.midpoint(hi);
        let tol1 = options.x_rtol * x.abs() + options.x_atol;
        let tol2 = two * tol1;

        let left_span = Scaled::from(x) - Scaled::from(lo);
        let right_span = Scaled::from(hi) - Scaled::from(x);
        let max_span = if left_span >= right_span {
            left_span
        } else {
            right_span
        };

        if max_span <= Scaled::from(tol2) {
            return Ok(MinimizeReport {
                x,
                value: fx,
                bracket: (lo, hi),
                iterations,
                evaluations,
                reason: MinimizeStop::Tolerance,
            });
        }

        if iterations >= options.max_iterations {
            return Err(MinimizeError::NoConvergence {
                iterations,
                evaluations,
                x: x.to_f64(),
                value: fx.to_f64(),
            });
        }

        let mut use_golden = true;

        if e.abs() > tol1 {
            // Attempt inverse parabolic interpolation through (v, fv), (w, fw), (x, fx).
            let r = (x - w) * (fx - fv);
            let mut q = (x - v) * (fx - fw);
            let mut p = (x - v) * q - (x - w) * r;
            q = two * (q - r);

            if q > F::ZERO {
                p = -p;
            } else {
                q = -q;
            }

            let prev_e = e;
            e = d;

            let step_ok = p.is_finite()
                && q.is_finite()
                && q > F::ZERO
                && p.abs() < (half * q * prev_e).abs()
                && p > q * (lo - x)
                && p < q * (hi - x);

            if step_ok {
                d = p / q;
                let u_try = x + d;

                if (u_try - lo) < tol2 || (hi - u_try) < tol2 {
                    d = if x < mid { tol1 } else { -tol1 };
                }

                use_golden = false;
            }
        }

        if use_golden {
            e = if x < mid {
                (Scaled::from(hi) - Scaled::from(x)).rounded()
            } else {
                (Scaled::from(lo) - Scaled::from(x)).rounded()
            };

            d = (Scaled::from(golden) * Scaled::from(e)).rounded();
        }

        let mut u = if d.abs() >= tol1 && d != F::ZERO {
            x + d
        } else {
            let nudge = tol1.max(F::EPSILON * x.abs());

            if d > F::ZERO || (d == F::ZERO && x < mid) {
                x + nudge
            } else {
                x - nudge
            }
        };

        if !u.is_finite() || u == x || u <= lo || u >= hi {
            u = if x < mid {
                x.midpoint(hi)
            } else {
                lo.midpoint(x)
            };

            if u == x || u <= lo || u >= hi {
                return Ok(MinimizeReport {
                    x,
                    value: fx,
                    bracket: (lo, hi),
                    iterations,
                    evaluations,
                    reason: MinimizeStop::Adjacent,
                });
            }
        }

        let fu = eval(u)?;
        iterations += 1;

        if fu <= fx {
            if u < x {
                hi = x;
            } else {
                lo = x;
            }

            v = w;
            fv = fw;
            w = x;
            fw = fx;
            x = u;
            fx = fu;
        } else {
            if u < x {
                lo = u;
            } else {
                hi = u;
            }

            if fu <= fw || w == x {
                v = w;
                fv = fw;
                w = u;
                fw = fu;
            } else if fu <= fv || v == x || v == w {
                v = u;
                fv = fu;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn brent_minimizes_unimodal_asymmetric_flat_and_boundary_functions_in_f64_and_f32() {
        // 1. Smooth symmetric quadratic in f64.
        let r = minimize_brent(-5.0_f64, 10.0, |x| (x - 2.3).powi(2) + 1.5).unwrap();

        assert_eq!(r.reason, MinimizeStop::Tolerance);
        assert!((r.x - 2.3).abs() <= 1e-7);
        assert!((r.value - 1.5).abs() <= 1e-14);
        assert!(r.bracket.0 <= r.x && r.x <= r.bracket.1);
        assert!(r.evaluations < 20);

        // Top-level default, _with, try_, and builder methods all agree identically.
        assert_eq!(
            r,
            MinimizeOptions::default()
                .minimize_brent(-5.0_f64, 10.0, |x| (x - 2.3).powi(2) + 1.5)
                .unwrap()
        );
        assert_eq!(
            r,
            minimize_brent_with(-5.0_f64, 10.0, MinimizeOptions::default(), |x| (x - 2.3)
                .powi(2)
                + 1.5)
            .unwrap()
        );
        assert_eq!(
            r,
            try_minimize_brent(-5.0_f64, 10.0, |x| Ok::<_, ()>((x - 2.3).powi(2) + 1.5)).unwrap()
        );

        // 2. Asymmetric function: exp(x) - 2*x has minimum at ln(2).
        let r_asym = minimize_brent(-2.0_f64, 5.0, |x| x.exp() - 2.0 * x).unwrap();
        let target = core::f64::consts::LN_2;

        assert!((r_asym.x - target).abs() <= 1e-7);
        assert!((r_asym.value - (2.0 - 2.0 * target)).abs() <= 1e-14);

        // 3. Open-endpoint singularity: x * ln(x) on [0, 1] has minimum at 1/e, never evaluates x=0.
        let r_xlnx = minimize_brent(0.0_f64, 1.0, |x| {
            assert!(x > 0.0 && x < 1.0);
            x * x.ln()
        })
        .unwrap();
        let inv_e = (-1.0_f64).exp();

        assert!((r_xlnx.x - inv_e).abs() <= 1e-7);
        assert!((r_xlnx.value - (-inv_e)).abs() <= 1e-14);

        // 4. Flat constant function converges cleanly without NaN.
        let r_flat = minimize_brent(-3.0_f64, 4.0, |_| 7.0).unwrap();

        assert_eq!(r_flat.value, 7.0);
        assert!(r_flat.bracket.0 <= r_flat.x && r_flat.x <= r_flat.bracket.1);

        // 5. Boundary minima (monotone increasing and decreasing).
        let r_lo = minimize_brent(0.0_f64, 1.0, |x| x).unwrap();

        assert!(r_lo.x <= 1e-7);
        assert_eq!(r_lo.bracket.0, 0.0);

        let r_hi = minimize_brent(0.0_f64, 1.0, |x| -x).unwrap();

        assert!((1.0 - r_hi.x) <= 1e-7);
        assert_eq!(r_hi.bracket.1, 1.0);

        // 6. f32 precision check.
        let r32 = minimize_brent(0.0_f32, 4.0, |x| (x - 1.75).powi(2) - 2.0).unwrap();

        assert!((r32.x - 1.75).abs() <= 1e-3);
        assert!((r32.value - (-2.0)).abs() <= 1e-6);

        // 7. Relative tolerance works across extreme scales (x ~ 1e12).
        let r_big = MinimizeOptions::default()
            .with_abs_tol(0.0)
            .with_rel_tol(1e-8)
            .minimize_brent(0.0_f64, 2e12, |x| ((x - 1e12) / 1e12).powi(2))
            .unwrap();

        assert!((r_big.x - 1e12).abs() / 1e12 <= 1e-7);
    }

    #[test]
    fn brent_error_and_edge_cases() {
        let opts = MinimizeOptions::<f64>::default();

        // Singleton interval [a, a].
        let single = minimize_brent(2.5_f64, 2.5, |x| x * x).unwrap();

        assert_eq!(single.x, 2.5);
        assert_eq!(single.value, 6.25);
        assert_eq!(single.evaluations, 1);
        assert_eq!(single.iterations, 0);

        // Reversed bounds, nonfinite bounds, invalid tolerances, nonfinite value.
        assert_eq!(
            minimize_brent(3.0_f64, 1.0, |x| x),
            Err(MinimizeError::InvalidBounds)
        );
        assert_eq!(
            minimize_brent(f64::NAN, 1.0, |x| x),
            Err(MinimizeError::NonFinite)
        );
        assert_eq!(
            minimize_brent_with(0.0_f64, 1.0, opts.with_x_atol(-1.0), |x| x),
            Err(MinimizeError::InvalidTolerance)
        );
        assert_eq!(
            minimize_brent(0.0_f64, 1.0, |_| f64::NAN),
            Err(MinimizeError::NonFinite)
        );

        // Fallible callback propagation.
        assert_eq!(
            try_minimize_brent(0.0_f64, 1.0, |_| Err::<f64, _>("eval-err")),
            Err(MinimizeError::Evaluation("eval-err"))
        );
        assert_eq!(
            opts.try_minimize_brent(0.0_f64, 1.0, |_| Err::<f64, _>("eval-err")),
            Err(MinimizeError::Evaluation("eval-err"))
        );

        // Exhausted iteration budget.
        assert!(matches!(
            opts.with_max_iterations(1)
                .minimize_brent(0.0_f64, 10.0, |x| (x - 3.0).powi(2)),
            Err(MinimizeError::NoConvergence { iterations: 1, .. })
        ));
    }
}

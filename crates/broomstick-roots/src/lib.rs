#![cfg_attr(not(feature = "std"), no_std)]
#![doc = include_str!("../README.md")]
#![deny(missing_docs)]
#![forbid(unsafe_code)]

#[cfg(feature = "alloc")]
extern crate alloc;

#[cfg(all(test, not(feature = "std")))]
extern crate std;

#[cfg(feature = "alloc")]
mod anderson;
mod bracket;
mod brent;
#[cfg(feature = "alloc")]
mod coloring;
#[cfg(feature = "alloc")]
mod continuation;
mod decision;
#[cfg(feature = "alloc")]
mod deflated;
mod endpoints;
mod forcing;
mod halley;
mod hermite_event;
#[cfg(feature = "interval")]
mod interval_newton;
#[cfg(all(feature = "interval", feature = "alloc"))]
pub mod interval_newton_nd;
#[cfg(kani)]
mod kani_proofs;
#[cfg(feature = "alloc")]
mod lbroyden;
mod minimize;
#[cfg(feature = "alloc")]
mod multidim;
mod newton;
#[cfg(all(feature = "complex", feature = "alloc"))]
mod poly_roots;
#[cfg(feature = "alloc")]
mod qr_anderson;
mod search;
mod step_controller;
mod toms748;

use broomstick_core::Float;

#[cfg(feature = "alloc")]
pub use anderson::{
    AndersonAccelerator, AndersonOptions, AndersonVariant, FixedPointReport, anderson_solve,
};
pub use bracket::{Bracket, bisect, brent, halley, newton, toms748};
#[cfg(feature = "alloc")]
pub use coloring::{ColoredSparseJacobian, distance2_graph_coloring};
#[cfg(feature = "alloc")]
pub use continuation::{
    BorderedLinearSolver, ContinuationOptions, ContinuationStepReport, ContinuationStepper,
};
pub use decision::{Decision, bisect_by, try_bisect_by};
#[cfg(feature = "alloc")]
pub use deflated::{DeflatedNewton, DeflatedNewtonOptions, DeflatedNewtonWorkspace};
pub use forcing::{
    EisenstatWalkerChoice, EisenstatWalkerForcing, SerStep, SwitchedEvolutionRelaxation,
};
#[cfg(feature = "alloc")]
pub use hermite_event::HermiteEventLocator;
pub use hermite_event::{
    CrossingDirection, EventCrossing, hermite_eval_scalar, hermite_eval_with_deriv_scalar,
};
#[cfg(all(feature = "interval", feature = "alloc"))]
pub use interval_newton::interval_newton_all;
#[cfg(feature = "interval")]
pub use interval_newton::{
    IntervalNewtonError, IntervalNewtonOptions, RootStatus, interval_newton,
};
#[cfg(all(feature = "interval", feature = "alloc"))]
pub use interval_newton_nd::{RootBoxStatus, interval_newton_nd_all, interval_newton_nd_taylor};
#[cfg(feature = "alloc")]
pub use lbroyden::{
    LBroydenOptions, LBroydenWorkspace, lbroyden_solve, lbroyden_solve_preconditioned,
    lbroyden_solve_preconditioned_with_workspace, lbroyden_solve_with_workspace,
};
pub use minimize::{
    MinimizeError, MinimizeOptions, MinimizeReport, MinimizeStop, minimize_brent,
    minimize_brent_with, try_minimize_brent, try_minimize_brent_with,
};
#[cfg(feature = "alloc")]
pub use multidim::{
    BroydenOptions, BroydenVariant, DampedNewtonOptions, MultiRootReport, broyden_solve,
    damped_newton_solve,
};
#[cfg(all(feature = "complex", feature = "alloc"))]
pub use poly_roots::{PolyRootsError, poly_roots, poly_roots_complex};
#[cfg(feature = "alloc")]
pub use qr_anderson::{
    QrAndersonAccelerator, QrAndersonOptions, QrAndersonStep, qr_anderson_solve,
};
pub use search::{bracket_outward, try_bracket_outward};
#[cfg(feature = "alloc")]
pub use search::{scan_brackets, try_scan_brackets};
pub use step_controller::{
    StepController, StepControllerConfig, StepControllerKind, StepDecision, soderlind_smooth_limit,
};

/// Absolute tolerances in the independent and dependent coordinates.
/// Defaults continue until an exact zero or two adjacent floats.
///
/// Choose the width tolerance in units of the input and the residual tolerance
/// in units of the function value. Either criterion can terminate the search.
/// Negative or nonfinite tolerances are rejected before the first evaluation.
///
/// # Examples
///
/// ```
#[cfg_attr(
    any(doc, doctest),
    doc = "use broomstick_roots::{Bracket, Error, Options};"
)]
#[cfg_attr(
    not(any(doc, doctest)),
    doc = "use broomstick::roots::{Bracket, Error, Options};"
)]
///
/// fn main() -> Result<(), Error> {
///     let options = Options::<f64>::default()
///         .with_x_tolerance(1e-10)
///         .with_max_iterations(80);
///     let result = Bracket::new(1., 2.).with_options(options).brent(|x| x * x - 2.)?;
///     assert!((result.root - 2_f64.sqrt()).abs() <= 1e-10);
///     Ok(())
/// }
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Options<F> {
    /// Maximum absolute width of a converged bracket.
    pub x_tolerance: F,
    /// Relative width tolerance (`|b - a| <= x_tolerance + x_rtol * max(|a|, |b|)`).
    pub x_rtol: F,
    /// Maximum acceptable absolute function value.
    pub residual_tolerance: F,
    /// Limit on interior evaluations, excluding the two endpoints.
    pub max_iterations: usize,
}

impl<F: Float> Default for Options<F> {
    fn default() -> Self {
        // Sufficient for bisection from near binary64 MAX down to the
        // smallest subnormal after 80 interpolation attempts.
        Self {
            x_tolerance: F::ZERO,
            x_rtol: F::ZERO,
            residual_tolerance: F::ZERO,
            max_iterations: 2180,
        }
    }
}

/// Termination criterion that accepted the reported point.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stop {
    /// The function value met the residual tolerance.
    Residual,
    /// The bracket met the width tolerance.
    Width,
    /// No representable interior point remains.
    Adjacent,
}

/// A root estimate, its enclosing bracket, and the final function value.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Report<F> {
    /// Accepted coordinate.
    pub root: F,
    /// Signed value of the function at the accepted coordinate.
    pub residual: F,
    /// Ordered enclosing interval `(lo, hi)` containing `root` with `lo <= hi`.
    pub bracket: (F, F),
    /// Number of interior evaluations.
    pub iterations: usize,
    /// Criterion that accepted this estimate.
    pub reason: Stop,
}

/// Invalid inputs or failure to locate a zero.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum Error<E = core::convert::Infallible> {
    /// A tolerance was negative or nonfinite.
    #[error("root tolerances must be finite and nonnegative")]
    InvalidTolerance,
    /// A coordinate or function value was infinite or NaN.
    #[error("non-finite root coordinate or function value")]
    NonFinite,
    /// The endpoints do not bracket a solution.
    #[error("distinct endpoints must bracket zero")]
    NotBracketed,
    /// A monotone decision search requires increasing bounds.
    #[error("lower bound must be smaller than upper bound")]
    InvalidBounds,
    /// The iteration budget ended before a stopping criterion was met.
    /// Both coordinates are losslessly widened to `f64` for diagnostics.
    #[error(
        "root search stopped after {iterations} iterations at {estimate} with residual {residual}"
    )]
    NoConvergence {
        /// Number of interior evaluations.
        iterations: usize,
        /// Endpoint of the final bracket with the smaller absolute residual.
        estimate: f64,
        /// Signed function value at the estimate.
        residual: f64,
    },
    /// A monotone decision callback found no match before reaching the
    /// iteration limit or exhausting the representable interior points.
    #[error("no match between {lower} and {upper} after {iterations} evaluations")]
    NoMatch {
        /// Number of callback evaluations.
        iterations: usize,
        /// Final lower bound.
        lower: f64,
        /// Final upper bound.
        upper: f64,
    },
    /// The function returned an error.
    #[error("root evaluation failed ({0})")]
    Evaluation(#[source] E),
}

impl<E> Error<E> {
    fn exhausted<F: Float>(iterations: usize, a: (F, F), b: (F, F)) -> Self {
        let (estimate, residual) = if a.1.abs() < b.1.abs() { a } else { b };

        Self::NoConvergence {
            iterations,
            estimate: estimate.to_f64(),
            residual: residual.to_f64(),
        }
    }
}

impl<F: Float> Options<F> {
    /// Stop once the absolute bracket width is at most `tolerance`.
    #[must_use]
    pub fn with_x_tolerance(mut self, tolerance: F) -> Self {
        self.x_tolerance = tolerance;
        self
    }

    /// Alias for [`Self::with_x_tolerance`].
    #[inline]
    #[must_use]
    pub fn with_abs_tol(self, tolerance: F) -> Self {
        self.with_x_tolerance(tolerance)
    }

    /// Stop once the bracket width is at most `x_tolerance + x_rtol * max(|a|, |b|)`.
    #[must_use]
    pub fn with_x_rtol(mut self, tolerance: F) -> Self {
        self.x_rtol = tolerance;
        self
    }

    /// Alias for [`Self::with_x_rtol`].
    #[inline]
    #[must_use]
    pub fn with_rel_tol(self, tolerance: F) -> Self {
        self.with_x_rtol(tolerance)
    }

    /// Stop once the absolute residual is at most `tolerance`.
    #[must_use]
    pub fn with_residual_tolerance(mut self, tolerance: F) -> Self {
        self.residual_tolerance = tolerance;
        self
    }

    /// Limit interior evaluations. Zero still permits an endpoint solution.
    #[must_use]
    pub fn with_max_iterations(mut self, limit: usize) -> Self {
        self.max_iterations = limit;
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_endpoints_and_iteration_budget() {
        let options = Options {
            max_iterations: 0,
            ..Default::default()
        };

        let report = Bracket::new(0.0, 3.0)
            .with_options(options)
            .try_bisect(|x| {
                assert_eq!(x, 0.);

                Ok::<_, ()>(x)
            })
            .unwrap();

        assert_eq!(report.iterations, 0);

        let x = 1_f64;
        let y = f64::from_bits(x.to_bits() + 1);

        for (start, end) in [(x, y), (y, x)] {
            let r = Bracket::cached((start, -1.), (end, 1.))
                .with_options(options)
                .try_brent(|_| -> Result<_, ()> { panic!("no interior point") })
                .unwrap();

            assert_eq!(r.reason, Stop::Adjacent);
            assert_eq!(r.root, end);
        }

        assert!(matches!(
            Bracket::new(-1., 1.)
                .with_options(options)
                .try_bisect(Ok::<_, ()>),
            Err(Error::NoConvergence { iterations: 0, .. })
        ));
    }

    #[test]
    fn plain_callbacks() {
        let f = |x: f64| x * x - 2.;

        for r in [
            brent(1., 2., f),
            bisect(2., 1., f),
            newton(1., 2., 1.5, |x| (f(x), 2. * x)),
        ] {
            assert!((r.unwrap().root - 2f64.sqrt()).abs() < 1e-14);
        }

        let r = bisect_by(0., 2., 8, Decision::Found).unwrap();

        assert_eq!(r, 1.);

        let r = Bracket::new(0., 2.).try_newton(1., |x: f64| {
            if x == 1. {
                Err("domain")
            } else {
                Ok((f(x), 2. * x))
            }
        });

        assert!(matches!(r, Err(Error::Evaluation("domain"))));
    }

    #[test]
    fn solves_and_reports_errors() {
        let f = |x: f64| Ok::<_, ()>(x * x - 2.);
        let opts = Options::default();

        for r in [
            Bracket::new(0., 2.).with_options(opts).try_brent(f),
            Bracket::new(2., 0.).with_options(opts).try_bisect(f),
            Bracket::cached((2., 2.), (0., -2.))
                .with_options(opts)
                .try_bisect(f),
            Bracket::cached((0., -2.), (2., 2.))
                .with_options(opts)
                .try_newton(0., |x| Ok((x * x - 2., 2. * x))),
        ] {
            assert!((r.unwrap().root - 2f64.sqrt()).abs() < 1e-14);
        }

        assert!(matches!(
            Bracket::new(2., 3.).with_options(opts).try_brent(f),
            Err(Error::NotBracketed)
        ));
        assert!(matches!(
            Bracket::new(0., 3.)
                .with_options(opts)
                .try_brent(|_| Err("domain")),
            Err(Error::Evaluation("domain"))
        ));

        let root = Bracket::new(-f64::MAX, f64::MAX)
            .with_options(opts)
            .try_brent(Ok::<_, ()>)
            .unwrap();

        assert_eq!(root.root, 0.);
    }
}

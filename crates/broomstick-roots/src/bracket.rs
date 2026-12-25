use broomstick_core::Float;

use super::endpoints::Start;
use super::{Error, Options, Report};

// Fall back to pure bisection after this many Brent steps.
const INTERPOLATION_STEPS: usize = 80;

/// Find a zero of a continuous function using Brent's method.
///
/// # Errors
///
/// Returns [`Error::NotBracketed`] for endpoints of like sign unless an
/// endpoint is a root. Nonfinite inputs and exhausted budgets also fail.
#[doc(alias = "brentq")]
pub fn brent<F: Float>(a: F, b: F, f: impl FnMut(F) -> F) -> Result<Report<F>, Error> {
    Bracket::new(a, b).brent(f)
}

/// Find a zero of a continuous function using the Alefeld-Potra-Shi (TOMS 748) method.
///
/// Typically uses fewer callback evaluations than [`brent()`] on smooth functions
/// by combining inverse cubic, quadratic Newton, and double-length secant steps.
///
/// # Errors
///
/// Has the same input and convergence requirements as [`brent()`].
#[doc(alias = "alefeld_potra_shi")]
pub fn toms748<F: Float>(a: F, b: F, f: impl FnMut(F) -> F) -> Result<Report<F>, Error> {
    Bracket::new(a, b).toms748(f)
}

/// Bisect a sign-changing bracket with default tolerances.
///
/// # Errors
///
/// Has the same input and convergence requirements as [`brent()`].
#[doc(alias = "bisection")]
pub fn bisect<F: Float>(a: F, b: F, f: impl FnMut(F) -> F) -> Result<Report<F>, Error> {
    Bracket::new(a, b).bisect(f)
}

/// Safeguarded Newton iteration. Return the value and derivative at each point.
/// An unusable derivative triggers bisection.
///
/// # Errors
///
/// Has the same requirements as [`brent()`] and requires a finite initial guess.
pub fn newton<F: Float>(
    a: F,
    b: F,
    initial: F,
    f: impl FnMut(F) -> (F, F),
) -> Result<Report<F>, Error> {
    Bracket::new(a, b).newton(initial, f)
}

/// Safeguarded bracketed Halley's method with cubic convergence.
///
/// Return `(f(x), f'(x), f''(x))` at each point. Unusable derivatives or steps
/// leaving the bracket fall back cleanly to Newton or bisection.
///
/// # Errors
///
/// Has the same requirements as [`brent()`] and requires a finite initial guess.
pub fn halley<F: Float>(
    a: F,
    b: F,
    initial: F,
    f: impl FnMut(F) -> (F, F, F),
) -> Result<Report<F>, Error> {
    Bracket::new(a, b).halley(initial, f)
}

/// A root search interval, optionally with cached function values.
///
/// Either traversal direction works. If no interior float remains, the
/// destination side of the crossing wins. Solving validates the endpoints
/// and options before evaluating any interior point. Searches allocate no
/// working buffers.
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
///     let interval = Bracket::cached((1.0, -1.0), (2.0, 2.0))
///         .with_options(Options::default().with_x_tolerance(1e-9));
///     let report = interval.brent(|x| {
///         assert!(1.0 < x && x < 2.0);
///         x * x - 2.0
///     })?;
///     assert!((report.root - 2_f64.sqrt()).abs() <= 1e-9);
///     Ok(())
/// }
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[must_use]
pub struct Bracket<F> {
    start: F,
    end: F,
    residuals: Option<(F, F)>,
    options: Options<F>,
}

impl<F: Float> Bracket<F> {
    /// Evaluate the endpoints on demand. A solution at the first skips the second.
    pub fn new(start: F, end: F) -> Self {
        Self {
            start,
            end,
            residuals: None,
            options: Options::default(),
        }
    }

    /// Reuse two `(coordinate, function value)` pairs from the same function.
    /// No solver calls the callback at these endpoints.
    pub fn cached(start: (F, F), end: (F, F)) -> Self {
        Self {
            residuals: Some((start.1, end.1)),
            ..Self::new(start.0, end.0)
        }
    }

    /// Set the stopping tolerances and the interior evaluation budget.
    pub fn with_options(self, options: Options<F>) -> Self {
        Self { options, ..self }
    }

    fn prepare<E>(&self, f: impl FnMut(F) -> Result<F, E>) -> Result<Start<F>, Error<E>> {
        match self.residuals {
            Some((a, b)) => self.options.cached((self.start, a), (self.end, b)),
            None => self.options.evaluate(self.start, self.end, f),
        }
    }

    /// Run [`brent()`] with this bracket and its options.
    ///
    /// # Errors
    ///
    /// Rejects invalid options, nonfinite inputs, missing sign changes and exhausted budgets.
    pub fn brent(self, mut f: impl FnMut(F) -> F) -> Result<Report<F>, Error> {
        self.try_brent(|x| Ok(f(x)))
    }

    /// Run [`brent()`] with a fallible callback.
    ///
    /// # Errors
    ///
    /// Propagates [`Error::Evaluation`] in addition to bracket and convergence errors.
    pub fn try_brent<E>(self, mut f: impl FnMut(F) -> Result<F, E>) -> Result<Report<F>, Error<E>> {
        let start = self.prepare(&mut f)?;

        super::brent::search(start, self.options, INTERPOLATION_STEPS, f)
    }

    /// Run [`toms748()`] with this bracket and its options.
    ///
    /// # Errors
    ///
    /// Rejects invalid options, nonfinite inputs, missing sign changes and exhausted budgets.
    pub fn toms748(self, mut f: impl FnMut(F) -> F) -> Result<Report<F>, Error> {
        self.try_toms748(|x| Ok(f(x)))
    }

    /// Run [`toms748()`] with a fallible callback.
    ///
    /// # Errors
    ///
    /// Propagates [`Error::Evaluation`] in addition to bracket and convergence errors.
    pub fn try_toms748<E>(
        self,
        mut f: impl FnMut(F) -> Result<F, E>,
    ) -> Result<Report<F>, Error<E>> {
        let start = self.prepare(&mut f)?;

        super::toms748::search(start, self.options, f)
    }

    /// Run [`bisect`] with this bracket and its options.
    ///
    /// # Errors
    ///
    /// Rejects invalid options, nonfinite inputs, missing sign changes and exhausted budgets.
    pub fn bisect(self, mut f: impl FnMut(F) -> F) -> Result<Report<F>, Error> {
        self.try_bisect(|x| Ok(f(x)))
    }

    /// Run [`bisect`] with a fallible callback.
    ///
    /// # Errors
    ///
    /// Propagates [`Error::Evaluation`] in addition to bracket and convergence errors.
    pub fn try_bisect<E>(
        self,
        mut f: impl FnMut(F) -> Result<F, E>,
    ) -> Result<Report<F>, Error<E>> {
        let start = self.prepare(&mut f)?;

        super::brent::search(start, self.options, 0, f)
    }

    /// Run [`newton()`] with this bracket and its options.
    ///
    /// # Errors
    ///
    /// Rejects invalid options, nonfinite inputs, missing sign changes and exhausted budgets.
    pub fn newton(self, initial: F, mut f: impl FnMut(F) -> (F, F)) -> Result<Report<F>, Error> {
        self.try_newton(initial, |x| Ok(f(x)))
    }

    /// Run [`newton()`] with a fallible callback returning the residual and derivative.
    ///
    /// # Errors
    ///
    /// Propagates [`Error::Evaluation`] in addition to bracket and convergence errors.
    pub fn try_newton<E>(
        self,
        initial: F,
        mut f: impl FnMut(F) -> Result<(F, F), E>,
    ) -> Result<Report<F>, Error<E>> {
        if !initial.is_finite() {
            return Err(Error::NonFinite);
        }

        let mut evaluated_start = false;
        let mut start_deriv = None;
        let mut end_deriv = None;

        let start = self.prepare(|x| {
            let (value, derivative) = f(x)?;

            if evaluated_start {
                end_deriv = Some(derivative);
            } else {
                start_deriv = Some(derivative);
                evaluated_start = true;
            }

            Ok(value)
        })?;

        let initial_deriv = if initial == self.start {
            start_deriv
        } else if initial == self.end {
            end_deriv
        } else {
            None
        };

        super::newton::search(start, initial, initial_deriv, self.options, f)
    }

    /// Run [`halley()`] with this bracket and its options.
    ///
    /// # Errors
    ///
    /// Rejects invalid options, nonfinite inputs, missing sign changes and exhausted budgets.
    pub fn halley(self, initial: F, mut f: impl FnMut(F) -> (F, F, F)) -> Result<Report<F>, Error> {
        self.try_halley(initial, |x| Ok(f(x)))
    }

    /// Run [`halley()`] with a fallible callback returning `(value, first_deriv, second_deriv)`.
    ///
    /// # Errors
    ///
    /// Propagates [`Error::Evaluation`] in addition to bracket and convergence errors.
    pub fn try_halley<E>(
        self,
        initial: F,
        mut f: impl FnMut(F) -> Result<(F, F, F), E>,
    ) -> Result<Report<F>, Error<E>> {
        if !initial.is_finite() {
            return Err(Error::NonFinite);
        }

        let mut evaluated_start = false;
        let mut start_derivs = None;
        let mut end_derivs = None;

        let start = self.prepare(|x| {
            let (value, d1, d2) = f(x)?;

            if evaluated_start {
                end_derivs = Some((d1, d2));
            } else {
                start_derivs = Some((d1, d2));
                evaluated_start = true;
            }

            Ok(value)
        })?;

        let initial_derivs = if initial == self.start {
            start_derivs
        } else if initial == self.end {
            end_derivs
        } else {
            None
        };

        super::halley::search(start, initial, initial_derivs, self.options, f)
    }
}

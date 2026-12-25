//! Shared entry and termination rules for sign-changing searches.

use core::ops::ControlFlow;

use broomstick_core::{Float, checked::next_toward};

use super::{Error, Options, Report, Stop};

/// Endpoint validation either solves the problem or produces a strict bracket.
/// Keep traversal order even when the search runs from high to low.
pub(super) enum Start<F> {
    Solved(Report<F>),
    Bracket { start: (F, F), end: (F, F) },
}

impl<F: Float> Options<F> {
    fn check<E>(&self, a: F, b: F) -> Result<(), Error<E>> {
        if !a.is_finite() || !b.is_finite() {
            return Err(Error::NonFinite);
        }

        if [self.x_tolerance, self.x_rtol, self.residual_tolerance]
            .iter()
            .any(|&v| !v.is_finite() || v < F::ZERO)
        {
            return Err(Error::InvalidTolerance);
        }

        Ok(())
    }

    pub(super) fn evaluate<E>(
        &self,
        a: F,
        b: F,
        mut f: impl FnMut(F) -> Result<F, E>,
    ) -> Result<Start<F>, Error<E>> {
        self.check(a, b)?;
        let fa = f(a).map_err(Error::Evaluation)?;

        self.bracket((a, fa), || f(b).map(|fb| (b, fb)))
    }

    pub(super) fn cached<E>(&self, start: (F, F), end: (F, F)) -> Result<Start<F>, Error<E>> {
        self.check(start.0, end.0)?;

        // A caller supplying both residuals must provide two finite values,
        // even if the first one already satisfies the requested tolerance.
        if !end.1.is_finite() {
            return Err(Error::NonFinite);
        }

        self.bracket(start, || Ok(end))
    }

    fn bracket<E>(
        &self,
        start: (F, F),
        evaluate_end: impl FnOnce() -> Result<(F, F), E>,
    ) -> Result<Start<F>, Error<E>> {
        if !start.1.is_finite() {
            return Err(Error::NonFinite);
        }

        // Avoid a second callback when the first endpoint already suffices.
        if let Some(report) = self.residual(start.0, start.1, (start.0, start.0), 0) {
            return Ok(Start::Solved(report));
        }

        let end = evaluate_end().map_err(Error::Evaluation)?;

        if !end.1.is_finite() {
            return Err(Error::NonFinite);
        }

        if let Some(report) = self.residual(end.0, end.1, (end.0, end.0), 0) {
            return Ok(Start::Solved(report));
        }

        if start.0 == end.0 || (start.1 > F::ZERO) == (end.1 > F::ZERO) {
            return Err(Error::NotBracketed);
        }

        Ok(Start::Bracket { start, end })
    }

    pub(super) fn residual(
        &self,
        x: F,
        y: F,
        bracket: (F, F),
        iterations: usize,
    ) -> Option<Report<F>> {
        (y.abs() <= self.residual_tolerance).then_some(Report {
            root: x,
            residual: y,
            bracket: (bracket.0.min(bracket.1), bracket.0.max(bracket.1)),
            iterations,
            reason: Stop::Residual,
        })
    }

    // Each residual was checked when evaluated. Only the bracket width
    // and adjacency remain. Return the nearest step if the search continues.
    pub(super) fn step(
        &self,
        (x, y): (F, F),
        other: (F, F),
        destination: F,
        iterations: usize,
    ) -> ControlFlow<Report<F>, F> {
        let bracket = (x.min(other.0), x.max(other.0));
        let width = (x - other.0).abs();
        let scale = x.abs().max(other.0.abs());
        let width_converged = if width.is_finite() {
            width <= self.x_rtol.mul_add(scale, self.x_tolerance)
        } else {
            let half = F::from_f64(0.5);
            let half_width = (half * x - half * other.0).abs();
            let half_tol = self.x_rtol.mul_add(half * scale, half * self.x_tolerance);

            half_width <= half_tol
        };

        if width_converged {
            return ControlFlow::Break(Report {
                root: x,
                residual: y,
                bracket,
                iterations,
                reason: Stop::Width,
            });
        }

        let adjacent = next_toward(x, other.0);

        if adjacent != other.0 {
            return ControlFlow::Continue(adjacent);
        }

        // At machine resolution choose the destination side of the crossing.
        let (root, residual) = if (y > F::ZERO) == (destination > F::ZERO) {
            (x, y)
        } else {
            other
        };

        ControlFlow::Break(Report {
            root,
            residual,
            bracket,
            iterations,
            reason: Stop::Adjacent,
        })
    }
}

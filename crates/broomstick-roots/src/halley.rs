//! Safeguarded bracketed Halley's method (cubic convergence with bisection fallback).

use core::ops::ControlFlow;

use broomstick_core::Float;

use super::endpoints::Start;
use super::{Error, Options, Report};

/// Compute Halley's step `Δx = (y / d1) / (1 - (y / d1) * (d2 / (2 * d1)))`,
/// falling back to the Newton step when `d2` is unusable or would reverse or
/// blow up the denominator.
#[inline]
fn halley_step<F: Float>(y: F, d1: F, d2: F) -> F {
    if !d1.is_finite() || d1 == F::ZERO {
        return F::NAN;
    }

    let newton = y / d1;

    if !newton.is_finite() {
        return F::NAN;
    }

    if d2.is_finite() {
        let half = F::from_f64(0.5);
        let denom = F::ONE - half * newton * (d2 / d1);

        if denom.is_finite() && denom > F::from_f64(0.25) {
            let step = newton / denom;

            if step.is_finite() {
                return step;
            }
        }
    }

    newton
}

pub(super) fn search<F: Float, E>(
    start: Start<F>,
    initial: F,
    initial_derivs: Option<(F, F)>,
    options: Options<F>,
    mut f: impl FnMut(F) -> Result<(F, F, F), E>,
) -> Result<Report<F>, Error<E>> {
    let ((mut a, mut fa), (mut b, mut fb)) = match start {
        Start::Solved(report) => return Ok(report),
        Start::Bracket { start, end } => (start, end),
    };

    let half = F::from_f64(0.5);
    let (mut candidate, mut dx_old, mut dx) = {
        let lo = a.min(b);
        let hi = a.max(b);
        let width = (hi - lo).abs();

        if initial > lo && initial < hi {
            (initial, F::INFINITY, width)
        } else if let Some((d1, d2)) = initial_derivs {
            let y = if initial == a { fa } else { fb };
            let step = halley_step(y, d1, d2);
            let next = initial - step;

            if next > lo && next < hi {
                (next, width, step.abs())
            } else {
                let mid = a.midpoint(b);
                (mid, width, (mid - lo).abs().max((hi - mid).abs()))
            }
        } else {
            let mid = a.midpoint(b);
            (mid, width, (mid - lo).abs().max((hi - mid).abs()))
        }
    };

    for iterations in 0..=options.max_iterations {
        let adjacent = match options.step((b, fb), (a, fa), fb, iterations) {
            ControlFlow::Break(report) => return Ok(report),
            ControlFlow::Continue(adjacent) => adjacent,
        };

        if iterations == options.max_iterations {
            break;
        }

        let lo = a.min(b);
        let hi = a.max(b);
        let x = if candidate > lo && candidate < hi {
            candidate
        } else {
            let mid = a.midpoint(b);

            if mid == lo || mid == hi {
                adjacent
            } else {
                mid
            }
        };

        let (y, d1, d2) = f(x).map_err(Error::Evaluation)?;

        if !y.is_finite() {
            return Err(Error::NonFinite);
        }

        if (y > F::ZERO) == (fa > F::ZERO) {
            a = x;
            fa = y;
        } else {
            b = x;
            fb = y;
        }

        let bracket = if y == F::ZERO { (x, x) } else { (a, b) };

        if let Some(report) = options.residual(x, y, bracket, iterations + 1) {
            return Ok(report);
        }

        let lo = a.min(b);
        let hi = a.max(b);
        let step = halley_step(y, d1, d2);
        let next = x - step;

        // RTSAFE safeguard: accept Halley only while strictly inside the
        // bracket and shrinking faster than half the step two iterations ago.
        if next > lo && next < hi && step.abs() <= half * dx_old {
            dx_old = dx;
            dx = step.abs();
            candidate = next;
        } else {
            let mid = a.midpoint(b);
            dx_old = dx;
            dx = (mid - lo).abs().max((hi - mid).abs());
            candidate = mid;
        }
    }

    Err(Error::exhausted(options.max_iterations, (a, fa), (b, fb)))
}

#[cfg(test)]
mod tests {
    use crate::{Bracket, Error, Options, halley, newton};

    #[test]
    fn halley_achieves_cubic_convergence_and_safeguards_degenerate_derivatives() {
        // x^3 - 2 = 0 on [1, 2], f' = 3x^2, f'' = 6x.
        let h_rep = halley(1.0_f64, 2.0, 1.5, |x| {
            (x * x * x - 2.0, 3.0 * x * x, 6.0 * x)
        })
        .unwrap();
        let n_rep = newton(1.0_f64, 2.0, 1.5, |x| (x * x * x - 2.0, 3.0 * x * x)).unwrap();
        let exact = 2.0_f64.cbrt();

        assert!((h_rep.root - exact).abs() <= 2.0 * f64::EPSILON);
        assert!(
            h_rep.iterations <= n_rep.iterations,
            "expected Halley ({}) <= Newton ({})",
            h_rep.iterations,
            n_rep.iterations
        );

        // Degenerate zero or NaN second/first derivatives fall back cleanly to bisection.
        let deg = Bracket::new(-1.0_f64, 2.0)
            .with_options(Options::default().with_x_tolerance(1e-12))
            .halley(0.0, |x| (x * x * x - 0.125, 0.0, f64::NAN))
            .unwrap();

        assert!((deg.root - 0.5).abs() <= 1e-11);

        // Fallible callback propagates Error::Evaluation.
        let err = Bracket::new(0.0_f64, 2.0).try_halley(1.0, |x| {
            if x == 1.0 {
                Err("boom")
            } else {
                Ok((x * x - 2.0, 2.0 * x, 2.0))
            }
        });

        assert!(matches!(err, Err(Error::Evaluation("boom"))));
    }
}

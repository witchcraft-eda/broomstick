use core::ops::ControlFlow;

use broomstick_core::Float;

use super::endpoints::Start;
use super::{Error, Options, Report};

pub(super) fn search<F: Float, E>(
    start: Start<F>,
    initial: F,
    initial_deriv: Option<F>,
    options: Options<F>,
    mut f: impl FnMut(F) -> Result<(F, F), E>,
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
        } else if let Some(d) = initial_deriv.filter(|d| d.is_finite() && *d != F::ZERO) {
            let y = if initial == a { fa } else { fb };
            let step = y / d;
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

        let (y, d) = f(x).map_err(Error::Evaluation)?;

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
        let step = if d.is_finite() && d != F::ZERO {
            y / d
        } else {
            F::NAN
        };
        let next = x - step;

        // RTSAFE safeguard: accept the Newton iterate only if it stays strictly
        // inside the bracket and decreases faster than half of the step from
        // two iterations ago; otherwise bisect.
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

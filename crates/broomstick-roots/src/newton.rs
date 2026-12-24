use std::ops::ControlFlow;

use broomstick_core::Float;

use super::endpoints::Start;
use super::{Error, Options, Report};

pub(super) fn search<F: Float, E>(
    start: Start<F>,
    mut candidate: F,
    options: Options<F>,
    mut f: impl FnMut(F) -> Result<(F, F), E>,
) -> Result<Report<F>, Error<E>> {
    let ((mut a, mut fa), (mut b, mut fb)) = match start {
        Start::Solved(report) => return Ok(report),
        Start::Bracket { start, end } => (start, end),
    };

    for iterations in 0..=options.max_iterations {
        if let ControlFlow::Break(report) = options.step((b, fb), (a, fa), fb, iterations) {
            return Ok(report);
        }

        if iterations == options.max_iterations {
            break;
        }

        let x = if candidate > a.min(b) && candidate < a.max(b) && iterations % 4 != 3 {
            candidate
        } else {
            a.midpoint(b)
        };

        let (y, d) = f(x).map_err(Error::Evaluation)?;

        if !y.is_finite() {
            return Err(Error::NonFinite);
        }

        if let Some(report) = options.residual(x, y, iterations + 1) {
            return Ok(report);
        }

        if (y > F::ZERO) == (fa > F::ZERO) {
            a = x;
            fa = y;
        } else {
            b = x;
            fb = y;
        }

        candidate = if d.is_finite() && d != F::ZERO {
            x - y / d
        } else {
            a.midpoint(b)
        };
    }

    Err(Error::exhausted(options.max_iterations, (a, fa), (b, fb)))
}

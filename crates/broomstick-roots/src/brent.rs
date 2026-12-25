use core::ops::ControlFlow;

use broomstick_core::Float;

use super::endpoints::Start;
use super::{Error, Options, Report};

pub(super) fn search<F: Float, E>(
    initial: Start<F>,
    options: Options<F>,
    interpolation_steps: usize,
    mut f: impl FnMut(F) -> Result<F, E>,
) -> Result<Report<F>, Error<E>> {
    let ((ta, ga), (tb, gb)) = match initial {
        Start::Solved(report) => return Ok(report),
        Start::Bracket { start, end } => (start, end),
    };

    let zero = F::ZERO;
    let one = F::from_f64(1.0);
    let two = F::from_f64(2.0);
    let three = F::from_f64(3.0);
    let half = F::from_f64(0.5);

    // Brent's notation: b is the current estimate, a the previous estimate,
    // and c the opposite end of the bracket.
    let (mut a, mut fa) = (ta, ga);
    let (mut b, mut fb) = (tb, gb);
    let (mut c, mut fc) = (ta, ga);

    let mut d = b - a;
    let mut e = d;

    for iteration in 0..=options.max_iterations {
        if (fb > zero && fc > zero) || (fb < zero && fc < zero) {
            (c, fc) = (a, fa);
            d = b - a;
            e = d;
        }

        if fc.abs() < fb.abs() {
            // Keep the better estimate at b. The old b becomes both a and c.
            (a, b, c) = (b, c, b);
            (fa, fb, fc) = (fb, fc, fb);
        }

        let adjacent = match options.step((b, fb), (c, fc), gb, iteration) {
            ControlFlow::Break(report) => return Ok(report),
            ControlFlow::Continue(adjacent) => adjacent,
        };

        if iteration == options.max_iterations {
            break;
        }

        let tol = (adjacent - b).abs();
        let m = if (c - b).is_finite() {
            half * (c - b)
        } else {
            half * c - half * b
        };

        if iteration < interpolation_steps && e.abs() >= tol && fa.abs() > fb.abs() {
            let s = fb / fa;
            let (mut p, mut q) = if a == c {
                // Secant interpolation
                (two * m * s, one - s)
            } else {
                // Inverse quadratic interpolation
                let q_val = fa / fc;
                let r_val = fb / fc;

                (
                    s * (two * m * q_val * (q_val - r_val) - (b - a) * (r_val - one)),
                    (q_val - one) * (r_val - one) * (s - one),
                )
            };

            if p > zero {
                q = -q;
            } else {
                p = -p;
            }

            let bound1 = three * m * q - (tol * q).abs();
            let bound2 = (e * q).abs();

            if two * p < bound1.min(bound2) {
                e = d;
                d = p / q;
            } else {
                d = m;
                e = m;
            }
        } else {
            d = m;
            e = m;
        }

        (a, fa) = (b, fb);

        // A rounded interpolation must still move strictly inside the bracket.
        let candidate = b + d;
        b = if candidate > b.min(c) && candidate < b.max(c) {
            candidate
        } else {
            let midpoint = b.midpoint(c);

            if midpoint == b || midpoint == c {
                adjacent
            } else {
                midpoint
            }
        };

        fb = f(b).map_err(Error::Evaluation)?;

        if !fb.is_finite() {
            return Err(Error::NonFinite);
        }

        let bracket = if fb == zero {
            (b, b)
        } else if (fb > zero) == (fc > zero) {
            (a, b)
        } else {
            (b, c)
        };
        if let Some(report) = options.residual(b, fb, bracket, iteration + 1) {
            return Ok(report);
        }
    }

    Err(Error::exhausted(options.max_iterations, (c, fc), (b, fb)))
}

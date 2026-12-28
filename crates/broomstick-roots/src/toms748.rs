//! Alefeld-Potra-Shi (ACM TOMS Algorithm 748) bracketed root finder.

use core::ops::ControlFlow;

use broomstick_core::Float;

use super::endpoints::Start;
use super::{Error, Options, Report};

// Safe secant step strictly inside (a, b), falling back to midpoint.
fn secant_step<F: Float>(a: F, fa: F, b: F, fb: F) -> F {
    let df = fb - fa;
    let candidate = if fa.abs() <= fb.abs() {
        a - (fa / df) * (b - a)
    } else {
        b - (fb / df) * (b - a)
    };

    if candidate > a && candidate < b {
        candidate
    } else {
        a.midpoint(b)
    }
}

// Quadratic Newton interpolation through (a, fa), (b, fb), (d, fd).
fn newton_quadratic<F: Float>(a: F, fa: F, b: F, fb: F, d: F, fd: F, steps: usize) -> F {
    let f_ab = (fb - fa) / (b - a);
    let f_bd = (fd - fb) / (d - b);
    let quad = (f_bd - f_ab) / (d - a);

    if !quad.is_finite() || quad == F::ZERO {
        return secant_step(a, fa, b, fb);
    }

    // Start on the side where quad * f > 0 so Newton steps stay monotone toward the root.
    let mut c = if (quad > F::ZERO) == (fa > F::ZERO) {
        a
    } else {
        b
    };

    let two = F::from_f64(2.0);

    for _ in 0..steps {
        let pc = fa + (c - a) * (f_ab + quad * (c - b));
        let dpc = f_ab + quad * (two * c - a - b);

        if !dpc.is_finite() || dpc == F::ZERO {
            return secant_step(a, fa, b, fb);
        }

        c -= pc / dpc;

        if !c.is_finite() {
            return secant_step(a, fa, b, fb);
        }
    }

    if c > a && c < b {
        c
    } else {
        secant_step(a, fa, b, fb)
    }
}

// Inverse cubic interpolation (Neville form at y = 0) through four distinct points.
fn inverse_cubic<F: Float>(
    (a, fa): (F, F),
    (b, fb): (F, F),
    (d, fd): (F, F),
    (e, fe): (F, F),
) -> Option<F> {
    let q11 = (d - e) * fd / (fe - fd);
    let q21 = (b - d) * fb / (fd - fb);
    let q31 = (a - b) * fa / (fb - fa);
    let d21 = (b - d) * fd / (fd - fb);
    let d31 = (a - b) * fb / (fb - fa);
    let q22 = (d21 - q11) * fb / (fe - fb);
    let q32 = (d31 - q21) * fa / (fd - fa);
    let d32 = (d31 - q21) * fd / (fd - fa);
    let q33 = (d32 - q22) * fa / (fe - fa);
    let c = a + (q31 + q32 + q33);

    (c.is_finite() && c > a && c < b).then_some(c)
}

fn clamp_interior<F: Float>(c: F, a: F, b: F, adjacent: F, margin: F) -> F {
    let lo = a + margin;
    let hi = b - margin;

    let chosen = if lo < hi && c > lo && c < hi {
        c
    } else if lo < hi && c > a && c < b {
        if (c - a) < (b - c) { lo } else { hi }
    } else {
        a.midpoint(b)
    };

    if chosen > a && chosen < b {
        chosen
    } else {
        let mid = a.midpoint(b);

        if mid > a && mid < b { mid } else { adjacent }
    }
}

enum Probe<F> {
    Done(Report<F>),
    Exhausted,
    Continue {
        a: F,
        fa: F,
        b: F,
        fb: F,
        displaced: (F, F),
    },
}

fn evaluate_probe<F: Float, E>(
    (a, fa): (F, F),
    (b, fb): (F, F),
    gb: F,
    candidate: F,
    options: Options<F>,
    evals: &mut usize,
    f: &mut impl FnMut(F) -> Result<F, E>,
) -> Result<Probe<F>, Error<E>> {
    let (best, other) = if fa.abs() < fb.abs() {
        ((a, fa), (b, fb))
    } else {
        ((b, fb), (a, fa))
    };

    let adjacent = match options.step(best, other, gb, *evals) {
        ControlFlow::Break(report) => return Ok(Probe::Done(report)),
        ControlFlow::Continue(adjacent) => adjacent,
    };

    if *evals == options.max_iterations {
        return Ok(Probe::Exhausted);
    }

    let margin = F::from_f64(2.0) * (adjacent - best.0).abs();
    let x = clamp_interior(candidate, a, b, adjacent, margin);

    let y = f(x).map_err(Error::Evaluation)?;
    *evals += 1;

    if !y.is_finite() {
        return Err(Error::NonFinite);
    }

    let (na, nfa, nb, nfb, displaced) = if (y > F::ZERO) == (fa > F::ZERO) {
        (x, y, b, fb, (a, fa))
    } else {
        (a, fa, x, y, (b, fb))
    };

    let bracket = if y == F::ZERO { (x, x) } else { (na, nb) };

    if let Some(report) = options.residual(x, y, bracket, *evals) {
        return Ok(Probe::Done(report));
    }

    Ok(Probe::Continue {
        a: na,
        fa: nfa,
        b: nb,
        fb: nfb,
        displaced,
    })
}

pub(super) fn search<F: Float, E>(
    initial: Start<F>,
    options: Options<F>,
    mut f: impl FnMut(F) -> Result<F, E>,
) -> Result<Report<F>, Error<E>> {
    let ((ta, ga), (tb, gb)) = match initial {
        Start::Solved(report) => return Ok(report),
        Start::Bracket { start, end } => (start, end),
    };

    // Keep a < b internally while retaining `gb` for Stop::Adjacent tie-breaking.
    let (mut a, mut fa, mut b, mut fb) = if ta < tb {
        (ta, ga, tb, gb)
    } else {
        (tb, gb, ta, ga)
    };

    let mut evals = 0usize;

    // Initial secant step to obtain a third distinct point `d`.
    let c0 = secant_step(a, fa, b, fb);
    let (mut d, mut fd) =
        match evaluate_probe((a, fa), (b, fb), gb, c0, options, &mut evals, &mut f)? {
            Probe::Done(report) => return Ok(report),
            Probe::Exhausted => {
                return Err(Error::exhausted(options.max_iterations, (a, fa), (b, fb)));
            }
            Probe::Continue {
                a: na,
                fa: nfa,
                b: nb,
                fb: nfb,
                displaced,
            } => {
                (a, fa, b, fb) = (na, nfa, nb, nfb);
                displaced
            }
        };

    let mut e_point: Option<(F, F)> = None;
    let half = F::from_f64(0.5);
    let two = F::from_f64(2.0);

    loop {
        let prev_width = b - a;

        // Step 1: Cubic interpolation (if 4 distinct residuals), else quadratic.
        let c1 = e_point
            .filter(|&(_, fe)| fa != fb && fa != fd && fa != fe && fb != fd && fb != fe && fd != fe)
            .and_then(|(e, fe)| inverse_cubic((a, fa), (b, fb), (d, fd), (e, fe)))
            .unwrap_or_else(|| {
                let steps = if e_point.is_some() { 3 } else { 2 };
                newton_quadratic(a, fa, b, fb, d, fd, steps)
            });

        match evaluate_probe((a, fa), (b, fb), gb, c1, options, &mut evals, &mut f)? {
            Probe::Done(report) => return Ok(report),
            Probe::Exhausted => break,
            Probe::Continue {
                a: na,
                fa: nfa,
                b: nb,
                fb: nfb,
                displaced,
            } => {
                e_point = Some((d, fd));
                (d, fd) = displaced;
                (a, fa, b, fb) = (na, nfa, nb, nfb);
            }
        }

        // Step 2: Second cubic (or 3-step quadratic) interpolation.
        let c2 = e_point
            .filter(|&(_, fe)| fa != fb && fa != fd && fa != fe && fb != fd && fb != fe && fd != fe)
            .and_then(|(e, fe)| inverse_cubic((a, fa), (b, fb), (d, fd), (e, fe)))
            .unwrap_or_else(|| newton_quadratic(a, fa, b, fb, d, fd, 3));

        match evaluate_probe((a, fa), (b, fb), gb, c2, options, &mut evals, &mut f)? {
            Probe::Done(report) => return Ok(report),
            Probe::Exhausted => break,
            Probe::Continue {
                a: na,
                fa: nfa,
                b: nb,
                fb: nfb,
                displaced,
            } => {
                (d, fd) = displaced;
                (a, fa, b, fb) = (na, nfa, nb, nfb);
            }
        }

        // Step 3: Double-length secant step from the closer endpoint.
        let (u, fu) = if fa.abs() < fb.abs() {
            (a, fa)
        } else {
            (b, fb)
        };
        let sec = (fu / (fb - fa)) * (b - a);
        let double_sec = u - two * sec;

        let c3 = if double_sec > a && double_sec < b && (double_sec - u).abs() <= half * (b - a) {
            double_sec
        } else {
            a.midpoint(b)
        };

        match evaluate_probe((a, fa), (b, fb), gb, c3, options, &mut evals, &mut f)? {
            Probe::Done(report) => return Ok(report),
            Probe::Exhausted => break,
            Probe::Continue {
                a: na,
                fa: nfa,
                b: nb,
                fb: nfb,
                displaced,
            } => {
                e_point = Some((d, fd));
                (d, fd) = displaced;
                (a, fa, b, fb) = (na, nfa, nb, nfb);
            }
        }

        // Step 4: Safeguard bisection if the bracket did not shrink by half.
        let shrunk = if prev_width.is_finite() {
            (b - a) <= half * prev_width
        } else {
            (half * b - half * a) <= half * (half * prev_width)
        };

        if !shrunk {
            let mid = a.midpoint(b);

            match evaluate_probe((a, fa), (b, fb), gb, mid, options, &mut evals, &mut f)? {
                Probe::Done(report) => return Ok(report),
                Probe::Exhausted => break,
                Probe::Continue {
                    a: na,
                    fa: nfa,
                    b: nb,
                    fb: nfb,
                    displaced,
                } => {
                    e_point = Some((d, fd));
                    (d, fd) = displaced;
                    (a, fa, b, fb) = (na, nfa, nb, nfb);
                }
            }
        }
    }

    Err(Error::exhausted(options.max_iterations, (a, fa), (b, fb)))
}

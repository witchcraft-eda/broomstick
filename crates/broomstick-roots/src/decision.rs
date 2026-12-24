use broomstick_core::Float;

use super::Error;

/// Direction supplied by a monotone inversion callback. A match can carry
/// an already evaluated state so expensive models need no final probe.
pub enum Decision<T> {
    /// Search below the current point.
    Lower,
    /// Search above the current point.
    Higher,
    /// Finish and return the supplied result.
    Found(T),
}

/// Search for a match using a monotone decision callback.
///
/// # Errors
///
/// Rejects nonfinite or unordered bounds. Returns [`Error::NoMatch`] if no point matches.
pub fn bisect_by<F: Float, T>(
    lo: F,
    hi: F,
    max_iterations: usize,
    mut f: impl FnMut(F) -> Decision<T>,
) -> Result<T, Error> {
    try_bisect_by(lo, hi, max_iterations, |x| Ok(f(x)))
}

/// Bisect a monotone predicate whose endpoint values can be undefined.
/// Only interior points are evaluated and only a callback match succeeds.
///
/// # Errors
///
/// Propagates callback failures in addition to [`bisect_by`] errors.
pub fn try_bisect_by<F: Float, T, E>(
    mut lo: F,
    mut hi: F,
    max_iterations: usize,
    mut evaluate: impl FnMut(F) -> Result<Decision<T>, E>,
) -> Result<T, Error<E>> {
    if !lo.is_finite() || !hi.is_finite() {
        return Err(Error::NonFinite);
    }
    if hi <= lo {
        return Err(Error::InvalidBounds);
    }

    let mut iterations = 0;

    while iterations < max_iterations {
        let x = lo.midpoint(hi);

        if x == lo || x == hi {
            break;
        }

        iterations += 1;
        match evaluate(x).map_err(Error::Evaluation)? {
            Decision::Lower => hi = x,
            Decision::Higher => lo = x,
            Decision::Found(v) => return Ok(v),
        }
    }

    Err(Error::NoMatch {
        iterations,
        lower: lo.to_f64(),
        upper: hi.to_f64(),
    })
}

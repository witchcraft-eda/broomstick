#[cfg(feature = "alloc")]
use alloc::vec::Vec;

use broomstick_core::Float;

use super::{Bracket, Error};

/// Expand outward from `x0` until a sign change (or exact zero) is found,
/// returning a [`Bracket`] with cached endpoint values.
///
/// Step sizes grow geometrically from `initial_step` by a factor of `1.6`.
///
/// # Errors
///
/// Rejects nonfinite `x0`, nonpositive or nonfinite `initial_step`, nonfinite
/// callback values, or failure to bracket within `max_steps`.
pub fn bracket_outward<F: Float>(
    x0: F,
    initial_step: F,
    max_steps: usize,
    mut f: impl FnMut(F) -> F,
) -> Result<Bracket<F>, Error> {
    try_bracket_outward(x0, initial_step, max_steps, |x| Ok(f(x)))
}

/// Expand outward from `x0` using a fallible callback until a sign change (or
/// exact zero) is found, returning a cached [`Bracket`].
///
/// # Errors
///
/// Propagates callback failures in addition to [`bracket_outward`] errors.
pub fn try_bracket_outward<F: Float, E>(
    x0: F,
    initial_step: F,
    max_steps: usize,
    mut f: impl FnMut(F) -> Result<F, E>,
) -> Result<Bracket<F>, Error<E>> {
    if !x0.is_finite() {
        return Err(Error::NonFinite);
    }

    if !initial_step.is_finite() || initial_step <= F::ZERO {
        return Err(Error::InvalidBounds);
    }

    let y0 = f(x0).map_err(Error::Evaluation)?;

    if !y0.is_finite() {
        return Err(Error::NonFinite);
    }

    if y0 == F::ZERO {
        return Ok(Bracket::cached((x0, y0), (x0, y0)));
    }

    let factor = F::from_f64(1.6);
    let mut step = initial_step;
    let (mut left_x, mut left_y) = (x0, y0);
    let (mut right_x, mut right_y) = (x0, y0);

    for _ in 0..max_steps {
        let mut progressed = false;

        let cand_r = x0 + step;
        if cand_r.is_finite() && cand_r > right_x {
            progressed = true;
            let yr = f(cand_r).map_err(Error::Evaluation)?;

            if !yr.is_finite() {
                return Err(Error::NonFinite);
            }

            if yr == F::ZERO || (yr > F::ZERO) != (right_y > F::ZERO) {
                return Ok(Bracket::cached((right_x, right_y), (cand_r, yr)));
            }

            (right_x, right_y) = (cand_r, yr);
        }

        let cand_l = x0 - step;
        if cand_l.is_finite() && cand_l < left_x {
            progressed = true;
            let yl = f(cand_l).map_err(Error::Evaluation)?;

            if !yl.is_finite() {
                return Err(Error::NonFinite);
            }

            if yl == F::ZERO || (yl > F::ZERO) != (left_y > F::ZERO) {
                return Ok(Bracket::cached((cand_l, yl), (left_x, left_y)));
            }

            (left_x, left_y) = (cand_l, yl);
        }

        let next_step = step * factor;
        if !next_step.is_finite() || (!progressed && next_step == step) {
            break;
        }

        step = if next_step == step {
            step.next_float()
        } else {
            next_step
        };
    }

    Err(Error::NotBracketed)
}

/// Scan sample coordinates for sign changes (and exact zeros), returning one
/// cached [`Bracket`] per detected crossing.
///
/// Exact zeros at a grid knot emit a singleton cached bracket without duplicating
/// the crossing on adjacent subintervals.
///
/// # Errors
///
/// Rejects nonfinite grid coordinates or callback values.
#[cfg(feature = "alloc")]
pub fn scan_brackets<F: Float>(
    grid: &[F],
    mut f: impl FnMut(F) -> F,
) -> Result<Vec<Bracket<F>>, Error> {
    try_scan_brackets(grid, |x| Ok(f(x)))
}

/// Scan sample coordinates with a fallible callback for sign changes and exact zeros.
///
/// # Errors
///
/// Propagates callback failures and rejects nonfinite grid coordinates or values.
#[cfg(feature = "alloc")]
pub fn try_scan_brackets<F: Float, E>(
    grid: &[F],
    mut f: impl FnMut(F) -> Result<F, E>,
) -> Result<Vec<Bracket<F>>, Error<E>> {
    let mut brackets = Vec::new();
    let mut prev: Option<(F, F)> = None;

    for &x in grid {
        if !x.is_finite() {
            return Err(Error::NonFinite);
        }

        let y = f(x).map_err(Error::Evaluation)?;

        if !y.is_finite() {
            return Err(Error::NonFinite);
        }

        if y == F::ZERO {
            brackets.push(Bracket::cached((x, y), (x, y)));
            prev = Some((x, y));
            continue;
        }

        if let Some((px, py)) = prev
            && py != F::ZERO
            && px != x
            && (py > F::ZERO) != (y > F::ZERO)
        {
            brackets.push(Bracket::cached((px, py), (x, y)));
        }

        prev = Some((x, y));
    }

    Ok(brackets)
}

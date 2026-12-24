use super::{Error, finite, lerp};

/// Logarithmic interpolation along both positive axes. The interval may be extrapolated.
///
/// # Errors
///
/// Requires increasing coordinates and positive, finite coordinates, values and target.
pub fn log_log(x: [f64; 2], y: [f64; 2], target: f64) -> Result<f64, Error> {
    logarithmic(x, y, target, true)
}

/// Linear interpolation of signed ordinates on a positive logarithmic axis.
///
/// # Errors
///
/// Requires finite samples, increasing positive coordinates and a positive target.
pub fn log_linear(x: [f64; 2], y: [f64; 2], target: f64) -> Result<f64, Error> {
    logarithmic(x, y, target, false)
}

fn logarithmic(x: [f64; 2], y: [f64; 2], target: f64, log_y: bool) -> Result<f64, Error> {
    super::validate_knots(0, 2, |i| x[i])?;
    if x[0] <= 0. {
        return Err(Error::NonPositiveKnot);
    }

    if target <= 0. || (log_y && (y[0] <= 0. || y[1] <= 0.)) {
        return Err(Error::Outside);
    }
    if !target.is_finite() || !y.iter().all(|v| v.is_finite()) {
        return Err(Error::NonFinite);
    }

    if target == x[0] || y[0] == y[1] {
        return Ok(y[0]);
    }
    if target == x[1] {
        return Ok(y[1]);
    }

    let t = log_ratio(target, x[0]) / log_ratio(x[1], x[0]);

    if !log_y {
        return finite(lerp(y[0], y[1], t));
    }

    // Differences of logarithms can lose the entire slope on close knots.
    // Anchor at the nearer endpoint and use a signed logarithm of the ratio.
    let (base, offset) = if t <= 0.5 {
        (y[0], t)
    } else {
        (y[1], log_ratio(target, x[1]) / log_ratio(x[1], x[0]))
    };

    let change = offset * log_ratio(y[1], y[0]);

    finite(if change.abs() < 1. {
        base * change.exp()
    } else {
        (base.ln() + change).exp()
    })
}

/// Natural log of a positive ratio, including close and extreme operands.
#[must_use]
pub fn log_ratio(a: f64, b: f64) -> f64 {
    let delta = (a - b) / b;

    if delta.abs() < 0.5 {
        delta.ln_1p()
    } else {
        a.ln() - b.ln()
    }
}

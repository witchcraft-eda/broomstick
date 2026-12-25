use broomstick_core::Scaled;
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Magnitude as _};
use broomstick_interpolation::log_ratio;
use broomstick_sum::ScaledSum;

use super::{Error, LengthMismatch, finite};

fn segment(x0: f64, x1: f64, y0: f64, y1: f64, squared: bool) -> Result<Scaled<f64>, Error> {
    if ![x0, x1, y0, y1].iter().all(|v| v.is_finite()) {
        return Err(Error::NonFinite);
    }

    if x0 < 0. || x1 <= x0 || y0 < 0. || y1 < 0. {
        return Err(Error::InvalidDomain);
    }

    let ordinate = |y| {
        let v = Scaled::from(y);

        if squared { v * v } else { v }
    };

    // A flat spectrum has an exact rectangular area. The logarithmic
    // formula can round its effective width just past an overflow boundary.
    if y0 == y1 {
        return Ok(ordinate(y0) * Scaled::from(x1 - x0));
    }

    if x0 == 0. || y0 == 0. || y1 == 0. {
        return Ok((ordinate(y0) + ordinate(y1)).shifted(-1) * Scaled::from(x1 - x0));
    }

    // Integral = log(x1/x0) times the logarithmic mean of x*y at
    // both endpoints. Evaluate from the larger end to keep expm1 bounded.
    let width = log_ratio(x1, x0);
    let change = width + (if squared { 2. } else { 1. }) * log_ratio(y1, y0);
    let (x, y) = if change > 0. { (x1, y1) } else { (x0, y0) };
    let ratio = if change == 0. {
        1.
    } else {
        -(-change.abs()).exp_m1() / change.abs()
    };

    Ok(ordinate(y) * Scaled::from(x) * Scaled::from(width) * Scaled::from(ratio))
}

/// Integral of a power law between two samples. At a zero endpoint use a
/// straight line. The logarithmic antiderivative is continuous through x^-1.
///
/// # Errors
///
/// Rejects nonfinite or negative inputs, nonincreasing coordinates and result overflow.
pub fn power_law_segment(x0: f64, x1: f64, y0: f64, y1: f64) -> Result<f64, Error> {
    finite(segment(x0, x1, y0, y1, false)?.rounded())
}

/// Power-law integral of squared amplitudes. Zero endpoints use a trapezoid
/// in power, so the result agrees with integration of a linear density.
///
/// # Errors
///
/// Rejects nonfinite or negative inputs, nonincreasing coordinates and result overflow.
pub fn squared_power_law_segment(x0: f64, x1: f64, y0: f64, y1: f64) -> Result<f64, Error> {
    finite(segment(x0, x1, y0, y1, true)?.rounded())
}

fn power_sum(x: &[f64], y: &[f64], squared: bool) -> Result<Scaled<f64>, Error> {
    LengthMismatch::check(x.len(), y.len())?;

    if x.len() == 1 && (!x[0].is_finite() || !y[0].is_finite()) {
        return Err(Error::NonFinite);
    }

    if x.len() == 1 && (x[0] < 0. || y[0] < 0.) {
        return Err(Error::InvalidDomain);
    }

    let mut sum = ScaledSum::new();

    for (&[x0, x1], &[y0, y1]) in x.array_windows().zip(y.array_windows()) {
        sum.add(segment(x0, x1, y0, y1, squared)?);
    }

    Ok(sum.total())
}

/// Integrate nonnegative samples with power-law interpolation.
///
/// # Errors
///
/// Requires equal lengths, strictly increasing coordinates and finite, nonnegative inputs.
/// An unrepresentable result returns [`Error::Overflow`].
pub fn power_law(x: &[f64], y: &[f64]) -> Result<f64, Error> {
    finite(power_sum(x, y, false)?.rounded())
}

/// Square, integrate with power-law interpolation and take the square root
/// before rounding. Useful for amplitude spectral densities.
///
/// # Errors
///
/// Requires equal lengths, strictly increasing coordinates and finite, nonnegative inputs.
/// An unrepresentable result returns [`Error::Overflow`].
pub fn integrated_rms(x: &[f64], amplitude: &[f64]) -> Result<f64, Error> {
    finite(power_sum(x, amplitude, true)?.sqrt().rounded())
}

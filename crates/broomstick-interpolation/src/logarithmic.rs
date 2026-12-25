use alloc::vec::Vec;
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Magnitude as _};

use super::{Axis, Boundary, Cursor, Curve, Error, Interpolation, finite, lerp};

/// Axis scaling mode for logarithmic curves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum LogScale {
    /// Linear ordinate axis (e.g. Bode magnitude in dB or phase in degrees).
    Linear,
    /// Logarithmic ordinate axis (e.g. power-law noise spectral density).
    Log,
}

/// 1D curve over a positive logarithmic independent axis (`ln(x)`), supporting
/// either a linear ordinate (Bode plots) or a logarithmic ordinate (power-law
/// spectral densities).
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct LogCurve {
    inner: Curve,
    y_scale: LogScale,
    x_domain: (f64, f64),
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for LogCurve {
    fn deserialize<De: serde::Deserializer<'de>>(deserializer: De) -> Result<Self, De::Error> {
        #[derive(serde::Deserialize)]
        #[serde(rename = "LogCurve")]
        struct LogCurveWire {
            inner: Curve,
            y_scale: LogScale,
            x_domain: (f64, f64),
        }

        let wire = LogCurveWire::deserialize(deserializer)?;

        if !wire.x_domain.0.is_finite() || !wire.x_domain.1.is_finite() {
            return Err(serde::de::Error::custom(Error::NonFinite));
        }

        if wire.x_domain.0 <= 0.0 {
            return Err(serde::de::Error::custom(Error::NonPositiveKnot));
        }

        if wire.x_domain.1 <= wire.x_domain.0 {
            return Err(serde::de::Error::custom(Error::NonIncreasing {
                axis: 0,
                index: 1,
            }));
        }

        Ok(Self {
            inner: wire.inner,
            y_scale: wire.y_scale,
            x_domain: wire.x_domain,
        })
    }
}

impl LogCurve {
    /// Construct a logarithmic-x curve from owned knots and samples.
    ///
    /// # Errors
    ///
    /// Rejects invalid axes, non-positive knots, non-positive samples when
    /// `y_scale == LogScale::Log`, mismatched counts, non-finite inputs, and
    /// open periodic seams.
    pub fn new(
        axis: Axis,
        values: Vec<f64>,
        y_scale: LogScale,
        kind: Interpolation,
    ) -> Result<Self, Error> {
        Self::from_slices(&axis.knots, &values, axis.boundary, y_scale, kind)
    }

    /// Construct a logarithmic-x curve from borrowed slices.
    ///
    /// # Errors
    ///
    /// Rejects invalid axes, non-positive knots, non-positive samples when
    /// `y_scale == LogScale::Log`, mismatched counts, non-finite inputs, and
    /// open periodic seams.
    pub fn from_slices(
        knots: &[f64],
        values: &[f64],
        boundary: Boundary,
        y_scale: LogScale,
        kind: Interpolation,
    ) -> Result<Self, Error> {
        super::validate_knots(0, knots.len(), |i| knots[i])?;

        if knots[0] <= 0.0 {
            return Err(Error::NonPositiveKnot);
        }

        super::validate_values(knots.len(), values.len(), |i| values[i])?;

        let x_domain = (knots[0], knots[knots.len() - 1]);
        let ln_knots: Vec<f64> = knots.iter().map(|&x| x.ln()).collect();

        let transformed_y = match y_scale {
            LogScale::Linear => values.to_vec(),
            LogScale::Log => {
                if values.iter().any(|&v| v <= 0.0) {
                    return Err(Error::Outside);
                }

                values.iter().map(|&v| v.ln()).collect()
            }
        };

        let inner = Curve::new(Axis::new(ln_knots, boundary), transformed_y, kind)?;

        Ok(Self {
            inner,
            y_scale,
            x_domain,
        })
    }

    /// Inclusive `(min, max)` domain of the positive independent axis.
    #[inline]
    pub fn domain(&self) -> (f64, f64) {
        self.x_domain
    }

    /// Scale used for the ordinate (`Linear` or `Log`).
    #[inline]
    pub fn y_scale(&self) -> LogScale {
        self.y_scale
    }

    /// Interpolation mode used in transformed coordinates.
    #[inline]
    pub fn interpolation(&self) -> Interpolation {
        self.inner.interpolation()
    }

    /// Interpolate the curve at a positive coordinate `x`.
    ///
    /// # Errors
    ///
    /// Rejects nonfinite queries, `x <= 0.0`, and out-of-range queries under `Boundary::Reject`.
    #[inline]
    pub fn sample(&self, x: f64) -> Result<f64, Error> {
        self.sample_with_cursor(x, &mut Cursor::default())
    }

    /// Interpolate the curve at a positive coordinate `x`, reusing a segment cursor.
    ///
    /// # Errors
    ///
    /// Rejects nonfinite queries, `x <= 0.0`, and out-of-range queries under `Boundary::Reject`.
    #[inline]
    pub fn sample_with_cursor(&self, x: f64, cursor: &mut Cursor) -> Result<f64, Error> {
        if !x.is_finite() {
            return Err(Error::NonFinite);
        }

        if x <= 0.0 {
            return Err(Error::Outside);
        }

        let y = self.inner.sample_with_cursor(x.ln(), cursor)?;

        match self.y_scale {
            LogScale::Linear => Ok(y),
            LogScale::Log => finite(y.exp()),
        }
    }

    /// Interpolate a batch of positive coordinates into `out`, reusing one cursor.
    ///
    /// # Errors
    ///
    /// Returns [`Error::SampleCount`] if `xs.len() != out.len()`, or any lookup
    /// error from [`Self::sample`].
    pub fn sample_many_into(&self, xs: &[f64], out: &mut [f64]) -> Result<(), Error> {
        if xs.len() != out.len() {
            return Err(Error::SampleCount {
                expected: xs.len(),
                actual: out.len(),
            });
        }

        let mut cursor = Cursor::default();

        for (&x, dst) in xs.iter().zip(out.iter_mut()) {
            *dst = self.sample_with_cursor(x, &mut cursor)?;
        }

        Ok(())
    }

    fn transform_target(&self, target: f64) -> Option<f64> {
        if !target.is_finite() {
            return None;
        }

        match self.y_scale {
            LogScale::Linear => Some(target),
            LogScale::Log => (target > 0.0).then(|| target.ln()),
        }
    }

    /// Return all ascending coordinates `x` in [`Self::domain`] where the curve
    /// equals `target`.
    #[must_use]
    pub fn crossings(&self, target: f64) -> Vec<f64> {
        let Some(t) = self.transform_target(target) else {
            return Vec::new();
        };

        let (lo, hi) = self.x_domain;

        self.inner
            .crossings(t)
            .into_iter()
            .map(|u| u.exp().clamp(lo, hi))
            .collect()
    }

    /// Return the smallest coordinate `x` in [`Self::domain`] where the curve
    /// equals `target`, without heap allocation.
    #[must_use]
    pub fn first_crossing(&self, target: f64) -> Option<f64> {
        let t = self.transform_target(target)?;
        let (lo, hi) = self.x_domain;

        self.inner.first_crossing(t).map(|u| u.exp().clamp(lo, hi))
    }
}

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

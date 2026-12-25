//! Complex-valued curve interpolation (Cartesian and unwrapped Polar modes).

use alloc::vec::Vec;

use broomstick_complex::{Complex64, Magnitude};
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};

use super::{Axis, Boundary, Cursor, Curve, Error, Interpolation, LogScale, finite};

/// Coordinate representation used to interpolate complex-valued curves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ComplexInterpolation {
    /// Interpolate real and imaginary components independently.
    Cartesian,
    /// Interpolate magnitude and continuous unwrapped phase independently, then
    /// reconstruct `mag * exp(i * phase)`.
    Polar,
}

/// 1D curve interpolating complex-valued (`Complex64`) samples on either a
/// linear or logarithmic independent axis.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct ComplexCurve {
    first: Curve,
    second: Curve,
    x_scale: LogScale,
    repr: ComplexInterpolation,
    x_domain: (f64, f64),
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for ComplexCurve {
    fn deserialize<De: serde::Deserializer<'de>>(deserializer: De) -> Result<Self, De::Error> {
        #[derive(serde::Deserialize)]
        #[serde(rename = "ComplexCurve")]
        struct ComplexCurveWire {
            first: Curve,
            second: Curve,
            x_scale: LogScale,
            repr: ComplexInterpolation,
            x_domain: (f64, f64),
        }

        let wire = ComplexCurveWire::deserialize(deserializer)?;

        if !wire.x_domain.0.is_finite() || !wire.x_domain.1.is_finite() {
            return Err(serde::de::Error::custom(Error::NonFinite));
        }

        if wire.x_scale == LogScale::Log && wire.x_domain.0 <= 0.0 {
            return Err(serde::de::Error::custom(Error::NonPositiveKnot));
        }

        if wire.x_domain.1 <= wire.x_domain.0 {
            return Err(serde::de::Error::custom(Error::NonIncreasing {
                axis: 0,
                index: 1,
            }));
        }

        let first_len = wire.first.data().axes[0].knots.len();
        let second_len = wire.second.data().axes[0].knots.len();

        if first_len != second_len {
            return Err(serde::de::Error::custom(Error::SampleCount {
                expected: first_len,
                actual: second_len,
            }));
        }

        Ok(Self {
            first: wire.first,
            second: wire.second,
            x_scale: wire.x_scale,
            repr: wire.repr,
            x_domain: wire.x_domain,
        })
    }
}

impl ComplexCurve {
    /// Construct a complex curve from owned knots and `Complex64` samples.
    ///
    /// # Errors
    ///
    /// Rejects invalid axes, non-positive knots when `x_scale == LogScale::Log`,
    /// mismatched lengths, non-finite samples, and open periodic seams.
    pub fn new(
        axis: Axis,
        values: &[Complex64],
        x_scale: LogScale,
        repr: ComplexInterpolation,
        kind: Interpolation,
    ) -> Result<Self, Error> {
        Self::from_slices(&axis.knots, values, axis.boundary, x_scale, repr, kind)
    }

    /// Construct a complex curve from borrowed knot and `Complex64` slices.
    ///
    /// # Errors
    ///
    /// Rejects invalid axes, non-positive knots when `x_scale == LogScale::Log`,
    /// mismatched lengths, non-finite samples, and open periodic seams.
    pub fn from_slices(
        knots: &[f64],
        values: &[Complex64],
        boundary: Boundary,
        x_scale: LogScale,
        repr: ComplexInterpolation,
        kind: Interpolation,
    ) -> Result<Self, Error> {
        super::validate_knots(0, knots.len(), |i| knots[i])?;

        if values.len() != knots.len() {
            return Err(Error::SampleCount {
                expected: knots.len(),
                actual: values.len(),
            });
        }

        if let Some(index) = values
            .iter()
            .position(|z| !z.re.is_finite() || !z.im.is_finite())
        {
            return Err(Error::NonFiniteSample { index });
        }

        let x_domain = (knots[0], knots[knots.len() - 1]);
        let mapped_knots = match x_scale {
            LogScale::Linear => knots.to_vec(),
            LogScale::Log => {
                if knots[0] <= 0.0 {
                    return Err(Error::NonPositiveKnot);
                }

                knots.iter().map(|&k| k.ln()).collect()
            }
        };

        let (v1, v2): (Vec<f64>, Vec<f64>) = match repr {
            ComplexInterpolation::Cartesian => (
                values.iter().map(|z| z.re).collect(),
                values.iter().map(|z| z.im).collect(),
            ),
            ComplexInterpolation::Polar => {
                let mut mags = Vec::with_capacity(values.len());
                let mut phases = Vec::with_capacity(values.len());
                let mut prev_phase = 0.0_f64;

                for (i, z) in values.iter().enumerate() {
                    mags.push(z.abs());

                    let raw = z.arg();
                    let unwrapped = if i == 0 {
                        raw
                    } else {
                        let mut delta = raw - prev_phase;
                        delta -= (delta / core::f64::consts::TAU).round() * core::f64::consts::TAU;
                        prev_phase + delta
                    };

                    prev_phase = unwrapped;
                    phases.push(unwrapped);
                }

                (mags, phases)
            }
        };

        let first = Curve::new(Axis::new(mapped_knots.clone(), boundary), v1, kind)?;
        let second = Curve::new(Axis::new(mapped_knots, boundary), v2, kind)?;

        Ok(Self {
            first,
            second,
            x_scale,
            repr,
            x_domain,
        })
    }

    /// Inclusive `(min, max)` domain of the independent axis in original coordinates.
    #[inline]
    pub fn domain(&self) -> (f64, f64) {
        self.x_domain
    }

    /// Scale of the independent axis (`Linear` or `Log`).
    #[inline]
    pub fn x_scale(&self) -> LogScale {
        self.x_scale
    }

    /// Complex coordinate representation (`Cartesian` or `Polar`).
    #[inline]
    pub fn representation(&self) -> ComplexInterpolation {
        self.repr
    }

    /// Underlying scalar interpolation mode.
    #[inline]
    pub fn interpolation(&self) -> Interpolation {
        self.first.interpolation()
    }

    /// Interpolate a complex sample at `x`.
    ///
    /// # Errors
    ///
    /// Rejects nonfinite queries, nonpositive queries on a logarithmic axis,
    /// and out-of-range queries under `Boundary::Reject`.
    #[inline]
    pub fn sample(&self, x: f64) -> Result<Complex64, Error> {
        self.sample_with_cursor(x, &mut Cursor::default())
    }

    /// Interpolate a complex sample at `x`, reusing a segment cursor.
    ///
    /// # Errors
    ///
    /// Rejects nonfinite queries, nonpositive queries on a logarithmic axis,
    /// and out-of-range queries under `Boundary::Reject`.
    #[inline]
    pub fn sample_with_cursor(&self, x: f64, cursor: &mut Cursor) -> Result<Complex64, Error> {
        let q = match self.x_scale {
            LogScale::Linear => x,
            LogScale::Log => {
                if !x.is_finite() {
                    return Err(Error::NonFinite);
                }

                if x <= 0.0 {
                    return Err(Error::Outside);
                }

                x.ln()
            }
        };

        let mut second_cursor = *cursor;
        let a = self.first.sample_with_cursor(q, cursor)?;
        let b = self.second.sample_with_cursor(q, &mut second_cursor)?;

        let z = match self.repr {
            ComplexInterpolation::Cartesian => Complex64::new(a, b),
            ComplexInterpolation::Polar => {
                let (s, c) = b.sin_cos();
                Complex64::new(a * c, a * s)
            }
        };

        Ok(Complex64::new(finite(z.re)?, finite(z.im)?))
    }

    /// Interpolate a batch of coordinates into `out`, reusing one segment cursor.
    ///
    /// # Errors
    ///
    /// Returns [`Error::SampleCount`] if `xs.len() != out.len()`, or any lookup
    /// error from [`Self::sample`].
    pub fn sample_many_into(&self, xs: &[f64], out: &mut [Complex64]) -> Result<(), Error> {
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
}

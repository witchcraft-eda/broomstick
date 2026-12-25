use super::cell::locate;
use super::cubic::slopes;
use super::{
    Axis, Boundary, Cursor, Data, Error, Interpolation, Samples, SliceAxis, SliceData, finite,
    secant, validate,
};

/// Linear or shape-preserving piecewise cubic interpolation.
#[derive(Clone, Debug)]
pub struct Curve<D = Data<1>> {
    data: D,
    tangents: Vec<f64>,
}

impl Curve {
    /// Validate the knots and samples, then prepare the requested interpolant.
    ///
    /// # Errors
    ///
    /// Rejects invalid axes, mismatched sample counts, nonfinite values and open periodic seams.
    pub fn new(axis: Axis, values: Vec<f64>, kind: Interpolation) -> Result<Self, Error> {
        Self::from_data(
            Data {
                axes: [axis],
                values,
            },
            kind,
        )
    }
}

impl<'a> Curve<SliceData<'a, 1>> {
    /// Borrow knots and sample values directly without copying them.
    ///
    /// # Errors
    ///
    /// Rejects invalid axes, mismatched sample counts, nonfinite values and open periodic seams.
    pub fn from_slices(
        knots: &'a [f64],
        values: &'a [f64],
        boundary: Boundary,
        kind: Interpolation,
    ) -> Result<Self, Error> {
        Self::from_data(
            SliceData {
                axes: [SliceAxis::new(knots, boundary)],
                values,
            },
            kind,
        )
    }
}

impl<D: Samples<1>> Curve<D> {
    /// Build an interpolant over a custom sample source.
    ///
    /// # Errors
    ///
    /// Rejects invalid axes, mismatched sample counts, nonfinite values and open periodic seams.
    pub fn from_data(data: D, kind: Interpolation) -> Result<Self, Error> {
        validate(&data)?;

        let tangents = match kind {
            Interpolation::Linear => vec![],
            Interpolation::MonotoneCubic => slopes(
                data.count(0),
                |i| data.knot(0, i),
                |i| data.value(i),
                data.boundary(0) == Boundary::Periodic,
            )?,
        };

        Ok(Self { data, tangents })
    }

    /// Borrow the original sample source.
    pub fn data(&self) -> &D {
        &self.data
    }

    /// Inclusive `(min, max)` knot range of the curve.
    #[inline]
    pub fn domain(&self) -> (f64, f64) {
        (
            self.data.knot(0, 0),
            self.data.knot(0, self.data.count(0) - 1),
        )
    }

    /// Interpolation mode used between knots.
    #[inline]
    pub fn interpolation(&self) -> Interpolation {
        if self.tangents.is_empty() {
            Interpolation::Linear
        } else {
            Interpolation::MonotoneCubic
        }
    }

    /// Interpolate a batch of coordinates into `out`, reusing a single segment cursor
    /// without heap allocation. Stops on the first lookup error.
    ///
    /// # Errors
    ///
    /// Returns [`Error::SampleCount`] if `xs.len() != out.len()`, or any lookup error from [`Self::sample`].
    pub fn sample_many(&self, xs: &[f64], out: &mut [f64]) -> Result<(), Error> {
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

    /// Interpolate a value along the curve.
    ///
    /// # Errors
    ///
    /// Rejects nonfinite coordinates or results and out-of-range queries under `Boundary::Reject`.
    #[inline]
    pub fn sample(&self, x: f64) -> Result<f64, Error> {
        self.sample_with_cursor(x, &mut Cursor::default())
    }

    /// Interpolate only the value, reusing the previous segment hint.
    /// A finite value is accepted even if its slope is out of range.
    ///
    /// The cursor is small, caller-owned state. A hit skips the binary search.
    /// Evaluating a prepared curve requires no heap allocations.
    ///
    /// # Errors
    ///
    /// Rejects nonfinite coordinates or results and out-of-range queries under `Boundary::Reject`.
    ///
    /// # Examples
    ///
    /// ```
    #[cfg_attr(
        any(doc, doctest),
        doc = "use broomstick_interpolation::{Axis, Boundary, Cursor, Curve, Error, Interpolation};"
    )]
    #[cfg_attr(
        not(any(doc, doctest)),
        doc = "use broomstick::interpolation::{Axis, Boundary, Cursor, Curve, Error, Interpolation};"
    )]
    ///
    /// fn main() -> Result<(), Error> {
    ///     let rpm = Axis::new(vec![1000., 2000., 3000.], Boundary::Clamp);
    ///     let torque = Curve::new(rpm, vec![120., 160., 150.], Interpolation::Linear)?;
    ///     let mut cursor = Cursor::default();
    ///
    ///     assert_eq!(torque.sample_with_cursor(1250., &mut cursor)?, 130.);
    ///     assert_eq!(torque.sample_with_cursor(1500., &mut cursor)?, 140.);
    ///     Ok(())
    /// }
    /// ```
    #[inline]
    pub fn sample_with_cursor(&self, x: f64, cursor: &mut Cursor) -> Result<f64, Error> {
        finite(self.evaluate::<false>(x, cursor, secant)?.0)
    }

    /// Return the value and first derivative. Interior knots use the right segment.
    ///
    /// # Errors
    ///
    /// In addition to [`Self::sample`] errors, rejects a nonfinite slope.
    #[inline]
    pub fn sample_with_slope(&self, x: f64) -> Result<(f64, f64), Error> {
        self.sample_with_slope_and_cursor(x, &mut Cursor::default())
    }

    /// Return the value and derivative, reusing a segment hint between queries.
    ///
    /// # Errors
    ///
    /// In addition to [`Self::sample`] errors, rejects a nonfinite slope.
    #[inline]
    pub fn sample_with_slope_and_cursor(
        &self,
        x: f64,
        cursor: &mut Cursor,
    ) -> Result<(f64, f64), Error> {
        self.sample_with_slope_by(x, cursor, secant)
    }

    /// Convert a derivative before rounding its quotient. For linear segments
    /// the callback receives both values and the interval width. For cubic
    /// segments it receives `(0, tangent, 1)`.
    ///
    /// # Errors
    /// Rejects invalid queries and nonfinite converted results.
    pub fn sample_with_slope_by(
        &self,
        x: f64,
        cursor: &mut Cursor,
        convert: impl Fn(f64, f64, f64) -> f64,
    ) -> Result<(f64, f64), Error> {
        let (value, slope) = self.evaluate::<true>(x, cursor, convert)?;
        Ok((finite(value)?, finite(slope)?))
    }

    #[inline]
    fn evaluate<const SLOPE: bool>(
        &self,
        x: f64,
        cursor: &mut Cursor,
        convert: impl Fn(f64, f64, f64) -> f64,
    ) -> Result<(f64, f64), Error> {
        let cell = locate(&self.data, 0, x, &mut cursor.0[0])?;
        let i = cell.i;
        let (a, b) = (self.data.value(i), self.data.value(i + 1));

        if self.tangents.is_empty() {
            let slope = if SLOPE && !cell.clamped {
                convert(a, b, cell.h)
            } else {
                0.
            };

            return Ok((cell.linear(a, b), slope));
        }

        let (m, k) = (self.tangents[i], self.tangents[i + 1]);

        let (value, slope) = cell.cubic::<SLOPE>(a, b, m, k);
        Ok((value, if SLOPE { convert(0., slope, 1.) } else { 0. }))
    }

    /// Iterate over the original segments without extrapolation or allocation.
    pub fn segments(&self) -> impl Iterator<Item = Segment> + '_ {
        (0..self.data.count(0) - 1).map(|i| Segment {
            width: self.data.knot(0, i + 1) - self.data.knot(0, i),
            values: [self.data.value(i), self.data.value(i + 1)],
            slopes: if self.tangents.is_empty() {
                None
            } else {
                Some([self.tangents[i], self.tangents[i + 1]])
            },
        })
    }
}

/// One interval of a piecewise linear or Hermite curve.
#[derive(Clone, Copy, Debug)]
pub struct Segment {
    /// Distance between consecutive knots.
    pub width: f64,
    /// Values at the left and right knots.
    pub values: [f64; 2],
    /// Derivatives at the knots for cubic interpolation, absent for lines.
    pub slopes: Option<[f64; 2]>,
}

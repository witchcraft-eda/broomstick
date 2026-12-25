use alloc::vec;
use alloc::vec::Vec;
use core::ops::ControlFlow;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::Arithmetic as _;
use broomstick_core::poly::{cubic_roots, quadratic_roots};

use super::cell::locate;
use super::cubic::{makima_1d, slopes};
use super::spline::spline_slopes;
use super::{
    Axis, Boundary, Cursor, Data, Error, Interpolation, Samples, SliceAxis, SliceData, finite,
    secant, validate,
};

/// Linear, shape-preserving piecewise cubic, or $C^2$ cubic spline interpolation.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct Curve<D = Data<1>> {
    data: D,
    kind: Interpolation,
    tangents: Vec<f64>,
}

#[cfg(feature = "serde")]
impl<'de, D> serde::Deserialize<'de> for Curve<D>
where
    D: Samples<1> + serde::Deserialize<'de>,
{
    fn deserialize<De: serde::Deserializer<'de>>(deserializer: De) -> Result<Self, De::Error> {
        #[derive(serde::Deserialize)]
        #[serde(rename = "Curve")]
        struct CurveWire<D> {
            data: D,
            kind: Interpolation,
            tangents: Vec<f64>,
        }

        let wire = CurveWire::<D>::deserialize(deserializer)?;
        validate(&wire.data).map_err(serde::de::Error::custom)?;

        match wire.kind {
            Interpolation::Linear => {
                if !wire.tangents.is_empty() {
                    return Err(serde::de::Error::custom(
                        "linear curve must not contain tangents",
                    ));
                }
            }
            Interpolation::MonotoneCubic
            | Interpolation::Makima
            | Interpolation::CubicSpline(_) => {
                if let Interpolation::CubicSpline(super::SplineBoundary::Clamped(left, right)) =
                    wire.kind
                    && (!left.is_finite() || !right.is_finite())
                {
                    return Err(serde::de::Error::custom(Error::NonFinite));
                }

                let expected = wire.data.count(0);

                if wire.tangents.len() != expected {
                    return Err(serde::de::Error::custom(Error::SampleCount {
                        expected,
                        actual: wire.tangents.len(),
                    }));
                }

                if let Some(index) = wire.tangents.iter().position(|v| !v.is_finite()) {
                    return Err(serde::de::Error::custom(Error::NonFiniteSample { index }));
                }
            }
        }

        Ok(Self {
            data: wire.data,
            kind: wire.kind,
            tangents: wire.tangents,
        })
    }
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

        let periodic = data.boundary(0) == Boundary::Periodic;
        let tangents = match kind {
            Interpolation::Linear => vec![],
            Interpolation::MonotoneCubic => slopes(
                data.count(0),
                |i| data.knot(0, i),
                |i| data.value(i),
                periodic,
            )?,
            Interpolation::Makima => makima_1d(
                data.count(0),
                |i| data.knot(0, i),
                |i| data.value(i),
                periodic,
            )?,
            Interpolation::CubicSpline(boundary) => spline_slopes(
                data.count(0),
                |i| data.knot(0, i),
                |i| data.value(i),
                boundary,
                periodic,
            )?,
        };

        Ok(Self {
            data,
            kind,
            tangents,
        })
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
        self.kind
    }

    /// Return all ascending coordinates `x` inside [`Self::domain`] where the
    /// curve equals `target`.
    ///
    /// Uses exact linear roots for [`Interpolation::Linear`] and analytic cubic
    /// roots via [`broomstick_core::poly::cubic_roots`] for cubic Hermite
    /// segments. Shared interior knot crossings are deduplicated. Non-finite
    /// targets return an empty vector.
    #[must_use]
    pub fn crossings(&self, target: f64) -> Vec<f64> {
        let mut out = Vec::new();

        let _ = self.for_each_crossing(target, |x| {
            out.push(x);
            ControlFlow::Continue(())
        });

        out
    }

    /// Return the smallest coordinate `x` inside [`Self::domain`] where the
    /// curve equals `target`, without heap allocation.
    #[must_use]
    pub fn first_crossing(&self, target: f64) -> Option<f64> {
        let mut found = None;

        let _ = self.for_each_crossing(target, |x| {
            found = Some(x);
            ControlFlow::Break(())
        });

        found
    }

    fn for_each_crossing(
        &self,
        target: f64,
        mut emit: impl FnMut(f64) -> ControlFlow<()>,
    ) -> ControlFlow<()> {
        if !target.is_finite() {
            return ControlFlow::Continue(());
        }

        let n = self.data.count(0);
        let mut last_emitted: Option<f64> = None;

        let mut push_unique = |x: f64| -> ControlFlow<()> {
            if last_emitted == Some(x) {
                return ControlFlow::Continue(());
            }

            last_emitted = Some(x);
            emit(x)
        };

        for i in 0..n - 1 {
            let x0 = self.data.knot(0, i);
            let x1 = self.data.knot(0, i + 1);
            let h = x1 - x0;
            let a = self.data.value(i);
            let b = self.data.value(i + 1);

            match self.kind {
                Interpolation::Linear => {
                    if a == target {
                        push_unique(x0)?;
                    }

                    if b == target {
                        push_unique(x1)?;
                    } else if a != target && ((a < target) != (b < target)) {
                        let t = (target - a) / (b - a);
                        let x = if t <= 0.5 {
                            t.mul_add(h, x0)
                        } else {
                            let s = (b - target) / (b - a);
                            (-s).mul_add(h, x1)
                        };

                        push_unique(x.clamp(x0, x1))?;
                    }
                }
                Interpolation::MonotoneCubic
                | Interpolation::Makima
                | Interpolation::CubicSpline(_) => {
                    if matches!(self.kind, Interpolation::MonotoneCubic)
                        && (target < a.min(b) || target > a.max(b))
                    {
                        continue;
                    }

                    let m = self.tangents[i];
                    let k = self.tangents[i + 1];

                    if a == target {
                        push_unique(x0)?;
                    }

                    // Expand Hermite(t) - target = c3*t^3 + c2*t^2 + c1*t + c0 on t in [0, 1].
                    let hm = h * m;
                    let hk = h * k;
                    let c0 = a - target;
                    let c1 = hm;
                    let c2 = 3.0 * (b - a) - (2.0 * hm + hk);
                    let c3 = 2.0 * (a - b) + (hm + hk);

                    if a == target && b == target {
                        // Factor out t * (t - 1): remaining linear factor is c3*t + (c3 + c2) = 0.
                        if c3 != 0.0 {
                            let t = -(c3 + c2) / c3;

                            if t > 0.0 && t < 1.0 {
                                let x = map_unit_to_segment(x0, x1, h, t);
                                push_unique(x)?;
                            }
                        }
                    } else if a == target {
                        for t in quadratic_roots(c3, c2, c1) {
                            if t > 0.0 && t < 1.0 {
                                let x = map_unit_to_segment(x0, x1, h, t);
                                push_unique(x)?;
                            }
                        }
                    } else if b == target {
                        // Factor out (t - 1): c3*t^2 + (c3 + c2)*t - c0 = 0.
                        for t in quadratic_roots(c3, c3 + c2, -c0) {
                            if t > 0.0 && t < 1.0 {
                                let x = map_unit_to_segment(x0, x1, h, t);
                                push_unique(x)?;
                            }
                        }
                    } else {
                        for t in cubic_roots(c3, c2, c1, c0) {
                            if t > 0.0 && t < 1.0 {
                                let x = map_unit_to_segment(x0, x1, h, t);
                                push_unique(x)?;
                            }
                        }
                    }

                    if b == target {
                        push_unique(x1)?;
                    }
                }
            }
        }

        ControlFlow::Continue(())
    }

    /// Interpolate a batch of coordinates into `out`, reusing a single segment cursor
    /// without heap allocation so monotone query slices avoid repeated binary searches.
    /// Stops on the first lookup error.
    ///
    /// # Errors
    ///
    /// Returns [`Error::SampleCount`] if `xs.len() != out.len()`, or any lookup error from [`Self::sample`].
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

        let (value, slope) = match self.kind {
            Interpolation::MonotoneCubic => cell.cubic::<SLOPE, true>(a, b, m, k),
            _ => cell.cubic::<SLOPE, false>(a, b, m, k),
        };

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

#[inline]
fn map_unit_to_segment(x0: f64, x1: f64, h: f64, t: f64) -> f64 {
    let x = if t <= 0.5 {
        t.mul_add(h, x0)
    } else {
        (-(1.0 - t)).mul_add(h, x1)
    };

    x.clamp(x0, x1)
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

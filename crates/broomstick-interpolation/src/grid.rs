use alloc::vec::Vec;

use super::cell::{Cell, locate};
use super::{Axis, Cursor, Data, Error, Samples, SliceAxis, SliceData, finite, secant, validate};

/// Multilinear interpolation on a rectilinear grid with analytic partials.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct Grid<const N: usize, D = Data<N>> {
    data: D,
}

#[cfg(feature = "serde")]
impl<'de, const N: usize, D> serde::Deserialize<'de> for Grid<N, D>
where
    D: Samples<N> + serde::Deserialize<'de>,
{
    fn deserialize<De: serde::Deserializer<'de>>(deserializer: De) -> Result<Self, De::Error> {
        #[derive(serde::Deserialize)]
        #[serde(rename = "Grid")]
        struct GridWire<D> {
            data: D,
        }

        let wire = GridWire::<D>::deserialize(deserializer)?;

        Self::from_data(wire.data).map_err(serde::de::Error::custom)
    }
}

impl<const N: usize> Grid<N> {
    /// Validate the axes and take ownership of the flattened samples.
    ///
    /// # Errors
    ///
    /// Rejects invalid axes, mismatched sample counts, nonfinite values and open periodic seams.
    pub fn new(axes: [Axis; N], values: Vec<f64>) -> Result<Self, Error> {
        Self::from_data(Data { axes, values })
    }
}

impl<'a, const N: usize> Grid<N, SliceData<'a, N>> {
    /// Borrow axis knots and flattened sample values directly without copying them.
    ///
    /// # Errors
    ///
    /// Rejects invalid axes, mismatched sample counts, nonfinite values and open periodic seams.
    pub fn from_slices(axes: [SliceAxis<'a>; N], values: &'a [f64]) -> Result<Self, Error> {
        Self::from_data(SliceData { axes, values })
    }
}

impl<const N: usize, D> Grid<N, D> {
    /// Borrow the original sample source.
    pub fn data(&self) -> &D {
        &self.data
    }
}

impl<const N: usize, D: Samples<N>> Grid<N, D> {
    /// Validate a custom sample source without copying it.
    ///
    /// # Errors
    ///
    /// Rejects invalid axes, mismatched sample counts, nonfinite values and open periodic seams.
    pub fn from_data(data: D) -> Result<Self, Error> {
        validate(&data)?;
        Ok(Self { data })
    }

    /// Inclusive `(min, max)` knot range for each axis.
    #[inline]
    pub fn domains(&self) -> [(f64, f64); N] {
        core::array::from_fn(|axis| {
            (
                self.data.knot(axis, 0),
                self.data.knot(axis, self.data.count(axis) - 1),
            )
        })
    }

    /// Interpolate a batch of points into `out`, reusing a single cell cursor
    /// without heap allocation. Stops on the first lookup error.
    ///
    /// # Errors
    ///
    /// Returns [`Error::SampleCount`] if `points.len() != out.len()`, or any lookup error from [`Self::sample`].
    pub fn sample_many_into(&self, points: &[[f64; N]], out: &mut [f64]) -> Result<(), Error> {
        if points.len() != out.len() {
            return Err(Error::SampleCount {
                expected: points.len(),
                actual: out.len(),
            });
        }

        let mut cursor = Cursor::default();

        for (&point, dst) in points.iter().zip(out.iter_mut()) {
            *dst = self.sample_with_cursor(point, &mut cursor)?;
        }

        Ok(())
    }

    /// Interpolate the value at a point.
    ///
    /// # Errors
    ///
    /// Rejects nonfinite coordinates or results and out-of-range queries under `Boundary::Reject`.
    pub fn sample(&self, x: [f64; N]) -> Result<f64, Error> {
        self.sample_with_cursor(x, &mut Cursor::default())
    }

    /// Interpolate only the value, reusing cell hints without computing partials.
    ///
    /// # Errors
    ///
    /// Rejects nonfinite coordinates or results and out-of-range queries under `Boundary::Reject`.
    pub fn sample_with_cursor(&self, x: [f64; N], cursor: &mut Cursor<N>) -> Result<f64, Error> {
        let cells = self.cells(x, cursor)?;
        finite(
            self.interpolate::<false>(&cells, 0, 0, &|_, a, b, h| secant(a, b, h))
                .0,
        )
    }

    /// Return the value and the partial derivative along each axis.
    ///
    /// Values use the last axis as the fastest varying index. For repeated
    /// queries, [`sample_with_gradient_and_cursor`](Self::sample_with_gradient_and_cursor) also accepts a reusable cursor.
    ///
    /// # Errors
    ///
    /// In addition to [`Self::sample`] errors, rejects a nonfinite gradient.
    ///
    /// # Examples
    ///
    /// ```
    #[cfg_attr(
        any(doc, doctest),
        doc = "use broomstick_interpolation::{Axis, Boundary, Error, Grid};"
    )]
    #[cfg_attr(
        not(any(doc, doctest)),
        doc = "use broomstick::interpolation::{Axis, Boundary, Error, Grid};"
    )]
    ///
    /// fn main() -> Result<(), Error> {
    ///     let axis = Axis::new(vec![0., 1.], Boundary::Reject);
    ///     let plane = Grid::new([axis.clone(), axis], vec![0., 3., 2., 5.])?;
    ///     assert_eq!(plane.sample_with_gradient([0.5, 0.25])?, (1.75, [2., 3.]));
    ///     Ok(())
    /// }
    /// ```
    pub fn sample_with_gradient(&self, x: [f64; N]) -> Result<(f64, [f64; N]), Error> {
        self.sample_with_gradient_and_cursor(x, &mut Cursor::default())
    }

    /// Return the value and gradient, updating the cell hint.
    ///
    /// # Errors
    ///
    /// In addition to [`Self::sample`] errors, rejects a nonfinite gradient.
    pub fn sample_with_gradient_and_cursor(
        &self,
        x: [f64; N],
        cursor: &mut Cursor<N>,
    ) -> Result<(f64, [f64; N]), Error> {
        self.sample_with_gradient_by(x, cursor, |_, a, b, h| secant(a, b, h))
    }

    /// Compute partial derivatives using a per-axis difference quotient.
    /// The callback receives the axis index, lower and upper values, and width.
    ///
    /// # Errors
    /// Rejects invalid queries and nonfinite converted results.
    pub fn sample_with_gradient_by(
        &self,
        x: [f64; N],
        cursor: &mut Cursor<N>,
        convert: impl Fn(usize, f64, f64, f64) -> f64,
    ) -> Result<(f64, [f64; N]), Error> {
        let cells = self.cells(x, cursor)?;
        let (value, gradient) = self.interpolate::<true>(&cells, 0, 0, &convert);

        if gradient.iter().any(|g| !g.is_finite()) {
            return Err(Error::NonFinite);
        }

        Ok((finite(value)?, gradient))
    }

    fn cells(&self, x: [f64; N], cursor: &mut Cursor<N>) -> Result<[(Cell, usize); N], Error> {
        let mut axes = [(Cell::default(), 0); N];

        for i in 0..N {
            let cell = locate(&self.data, i, x[i], &mut cursor.0[i])?;
            axes[i] = (cell, self.data.count(i));
        }

        Ok(axes)
    }

    // Collapse one axis at a time. Difference the two face values before
    // dividing by the cell width, so a constant table has zero gradient.
    fn interpolate<const GRAD: bool>(
        &self,
        axes: &[(Cell, usize); N],
        axis: usize,
        prefix: usize,
        convert: &impl Fn(usize, f64, f64, f64) -> f64,
    ) -> (f64, [f64; N]) {
        if axis == N {
            return (self.data.value(prefix), [0.; N]);
        }

        let (cell, count) = axes[axis];
        let index = prefix * count + cell.i;
        let (a, mut gradient) = self.interpolate::<GRAD>(axes, axis + 1, index, convert);
        let (b, right) = self.interpolate::<GRAD>(axes, axis + 1, index + 1, convert);

        if GRAD {
            gradient[axis] = if cell.clamped {
                0.
            } else {
                convert(axis, a, b, cell.h)
            };

            for i in axis + 1..N {
                gradient[i] = cell.linear(gradient[i], right[i]);
            }
        }

        (cell.linear(a, b), gradient)
    }
}

use core::iter::FusedIterator;
use core::ops::{Index, Range};

use super::iter::axis_views;
use super::{MatrixView, VectorView, ViewIter};
use crate::borrow::Shared;
use crate::layout::{Layout, ShapeError};

impl<'a, T> MatrixView<'a, T> {
    #[inline]
    pub(crate) fn from_borrow(borrow: Shared<'a, T>) -> Self {
        Self { borrow }
    }

    #[inline]
    pub(crate) fn into_borrow(self) -> Shared<'a, T> {
        self.borrow
    }

    /// Return the logical origin pointer. Empty views have no dereferenceable origin.
    #[inline]
    pub fn as_ptr(self) -> *const T {
        self.borrow.as_ptr()
    }

    /// Return the dimensions and signed element strides.
    #[inline]
    pub fn layout(self) -> Layout {
        self.borrow.layout()
    }

    /// Return the distance between row starts for a compatible row-major layout.
    #[inline]
    pub fn row_major_leading_dimension(self) -> Option<usize> {
        self.borrow.layout().row_major_ld()
    }

    /// Return the distance between column starts for a compatible column-major layout.
    #[inline]
    pub fn col_major_leading_dimension(self) -> Option<usize> {
        self.borrow.layout().col_major_ld()
    }

    /// Borrow the first `rows * cols` elements in row-major order.
    ///
    /// # Errors
    ///
    /// Rejects an unrepresentable shape or a buffer shorter than `rows * cols`.
    #[inline]
    pub fn from_row_major(data: &'a [T], rows: usize, cols: usize) -> Result<Self, ShapeError> {
        Ok(Self {
            borrow: Shared::from_contiguous(data, rows, cols)?,
        })
    }

    /// Borrow a tightly packed column-major matrix, allowing trailing storage.
    ///
    /// # Errors
    ///
    /// Rejects an unrepresentable shape or a buffer shorter than `rows * cols`.
    #[inline]
    pub fn from_col_major(data: &'a [T], rows: usize, cols: usize) -> Result<Self, ShapeError> {
        Self::from_layout(data, Layout::try_col_major(rows, cols)?)
    }

    /// Borrow strided data starting at index `0`. Shared views may repeat elements
    /// (zero strides) or use negative strides when combined with [`Self::from_strided_with_origin`].
    ///
    /// # Errors
    ///
    /// Rejects out-of-bounds access and offset overflow.
    #[inline]
    pub fn from_strided(
        data: &'a [T],
        rows: usize,
        cols: usize,
        row_stride: isize,
        col_stride: isize,
    ) -> Result<Self, ShapeError> {
        Self::from_layout(data, Layout::strided(rows, cols, row_stride, col_stride)?)
    }

    /// Borrow strided data starting at index `0` with an explicit [`Layout`].
    ///
    /// # Errors
    ///
    /// Rejects out-of-bounds access and offset overflow.
    #[inline]
    pub fn from_layout(data: &'a [T], layout: Layout) -> Result<Self, ShapeError> {
        Ok(Self {
            borrow: Shared::from_slice(data, layout)?,
        })
    }

    /// Borrow strided data starting at logical origin `origin_idx` inside `data`,
    /// validating both positive and negative stride extents against `0..data.len()`.
    ///
    /// # Errors
    ///
    /// Rejects out-of-bounds access and offset overflow.
    #[inline]
    pub fn from_strided_with_origin(
        data: &'a [T],
        origin_idx: usize,
        layout: Layout,
    ) -> Result<Self, ShapeError> {
        Ok(Self {
            borrow: Shared::from_slice_with_origin(data, origin_idx, layout)?,
        })
    }

    /// Number of logical rows.
    #[inline]
    pub fn nrows(self) -> usize {
        self.borrow.layout().rows()
    }

    /// Number of logical columns.
    #[inline]
    pub fn ncols(self) -> usize {
        self.borrow.layout().cols()
    }

    /// Return `(rows, columns)`.
    #[inline]
    pub fn shape(self) -> (usize, usize) {
        (self.nrows(), self.ncols())
    }

    /// Return signed `(row_stride, column_stride)` in elements.
    #[inline]
    pub fn strides(self) -> (isize, isize) {
        let l = self.borrow.layout();
        (l.row_stride(), l.col_stride())
    }

    /// Number of logical elements.
    #[inline]
    pub fn len(self) -> usize {
        self.nrows() * self.ncols()
    }

    /// Return whether there are no logical elements.
    #[inline]
    pub fn is_empty(self) -> bool {
        self.len() == 0
    }

    /// Expose contiguous row-major logical elements without padding.
    #[inline]
    pub fn as_row_major_slice(self) -> Option<&'a [T]> {
        self.borrow.as_slice()
    }

    /// Expose contiguous column-major logical elements without padding.
    #[inline]
    pub fn as_col_major_slice(self) -> Option<&'a [T]> {
        self.transpose().as_row_major_slice()
    }

    /// Borrow an element, returning `None` if the index is outside the view.
    #[inline]
    pub fn get(self, r: usize, c: usize) -> Option<&'a T> {
        self.borrow.get(r, c)
    }

    /// Exchange rows and columns without moving elements.
    #[inline]
    pub fn transpose(self) -> Self {
        Self {
            borrow: self.borrow.transpose(),
        }
    }

    /// View the rows in reverse order.
    #[inline]
    pub fn reverse_rows(self) -> Self {
        Self {
            borrow: self.borrow.reverse_rows(),
        }
    }

    /// View the columns in reverse order.
    #[inline]
    pub fn reverse_cols(self) -> Self {
        Self {
            borrow: self.borrow.reverse_cols(),
        }
    }

    /// Select half-open ranges of rows and columns.
    ///
    /// # Errors
    ///
    /// Rejects reversed or out-of-bounds ranges.
    #[inline]
    pub fn slice(&self, rows: Range<usize>, cols: Range<usize>) -> Result<Self, ShapeError> {
        self.slice_with_step(rows, cols, (1, 1))
    }

    /// Select half-open row and column ranges with a positive step on each axis.
    ///
    /// # Errors
    ///
    /// Rejects invalid ranges, zero steps and stride overflow.
    #[inline]
    pub fn slice_with_step(
        &self,
        rows: Range<usize>,
        cols: Range<usize>,
        steps: (usize, usize),
    ) -> Result<Self, ShapeError> {
        Ok(Self {
            borrow: self.borrow.slice(rows, cols, steps)?,
        })
    }

    /// Borrow the main diagonal without copying elements.
    pub fn diagonal(self) -> VectorView<'a, T> {
        VectorView {
            inner: Self::from_borrow(self.borrow.diagonal()),
        }
    }

    /// Borrow a row by zero-based index.
    ///
    /// # Errors
    ///
    /// The index must be smaller than the row count.
    #[inline]
    pub fn row(&self, index: usize) -> Result<VectorView<'a, T>, ShapeError> {
        self.borrow.layout().check_index(0, index)?;

        Ok(VectorView {
            inner: self.slice(index..index + 1, 0..self.ncols())?.transpose(),
        })
    }

    /// Borrow a column by zero-based index.
    ///
    /// # Errors
    ///
    /// The index must be smaller than the column count.
    #[inline]
    pub fn column(&self, index: usize) -> Result<VectorView<'a, T>, ShapeError> {
        self.borrow.layout().check_index(1, index)?;

        Ok(VectorView {
            inner: self.slice(0..self.nrows(), index..index + 1)?,
        })
    }

    /// Split before row `at`, allowing either half to be empty.
    ///
    /// # Errors
    ///
    /// The split must lie between zero and the row count, inclusive.
    #[inline]
    pub fn split_at_rows(self, at: usize) -> Result<(Self, Self), ShapeError> {
        self.split(0, at)
    }

    /// Split before column `at`, allowing either half to be empty.
    ///
    /// # Errors
    ///
    /// The split must lie between zero and the column count, inclusive.
    #[inline]
    pub fn split_at_columns(self, at: usize) -> Result<(Self, Self), ShapeError> {
        self.split(1, at)
    }

    /// Split into four quadrants `((top_left, top_right), (bottom_left, bottom_right))`
    /// at `(row, col)`, allowing empty quadrants along boundaries.
    ///
    /// # Errors
    ///
    /// Rejects `row > self.nrows()` or `col > self.ncols()`.
    #[inline]
    #[allow(clippy::type_complexity)]
    pub fn split_quadrants(
        self,
        row: usize,
        col: usize,
    ) -> Result<((Self, Self), (Self, Self)), ShapeError> {
        let (top, bottom) = self.split_at_rows(row)?;
        let (top_left, top_right) = top.split_at_columns(col)?;
        let (bottom_left, bottom_right) = bottom.split_at_columns(col)?;

        Ok(((top_left, top_right), (bottom_left, bottom_right)))
    }

    #[inline]
    fn split(self, axis: usize, at: usize) -> Result<(Self, Self), ShapeError> {
        let (left, right) = self.borrow.split(axis, at)?;
        Ok((Self { borrow: left }, Self { borrow: right }))
    }

    /// Iterate over elements in logical row-major order.
    #[inline]
    pub fn iter(&self) -> ViewIter<'a, T> {
        ViewIter {
            inner: self.borrow.elements(),
        }
    }

    /// Iterate over rows as vector views.
    pub fn rows(
        &self,
    ) -> impl DoubleEndedIterator<Item = VectorView<'a, T>>
    + ExactSizeIterator
    + FusedIterator
    + Clone
    + use<'a, T> {
        let view = *self;

        axis_views(0..view.nrows(), move |i| {
            view.row(i).expect("row in bounds")
        })
    }

    /// Iterate over columns as vector views.
    pub fn columns(
        &self,
    ) -> impl DoubleEndedIterator<Item = VectorView<'a, T>>
    + ExactSizeIterator
    + FusedIterator
    + Clone
    + use<'a, T> {
        let view = *self;

        axis_views(0..view.ncols(), move |i| {
            view.column(i).expect("column in bounds")
        })
    }
}

impl<T> Index<(usize, usize)> for MatrixView<'_, T> {
    type Output = T;

    #[inline]
    fn index(&self, (r, c): (usize, usize)) -> &T {
        self.borrow.get(r, c).expect("view index out of bounds")
    }
}

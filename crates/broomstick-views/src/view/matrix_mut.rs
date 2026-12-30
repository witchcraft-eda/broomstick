use core::iter::FusedIterator;
use core::ops::{Index, IndexMut, Range};

use super::iter::axis_views;
use super::{MatrixView, MatrixViewMut, VectorView, VectorViewMut, ViewIter, ViewIterMut};
use crate::borrow::Exclusive;
use crate::layout::{Layout, ShapeError, check_shape};

impl<'a, T> MatrixViewMut<'a, T> {
    #[inline]
    pub(crate) fn from_borrow(borrow: Exclusive<'a, T>) -> Self {
        Self { borrow }
    }

    #[inline]
    pub(crate) fn into_borrow(self) -> Exclusive<'a, T> {
        self.borrow
    }

    /// Return the logical origin pointer. Empty views have no dereferenceable origin.
    #[inline]
    pub fn as_ptr(&self) -> *const T {
        self.borrow.as_ptr()
    }

    /// Return a mutable pointer to the logical origin, which may be dangling for an empty view.
    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.borrow.as_mut_ptr()
    }

    /// Return the dimensions and signed element strides.
    #[inline]
    pub fn layout(&self) -> Layout {
        self.borrow.layout()
    }

    /// Return the distance between row starts for a compatible row-major layout.
    #[inline]
    pub fn row_major_leading_dimension(&self) -> Option<usize> {
        self.borrow.layout().row_major_ld()
    }

    /// Return the distance between column starts for a compatible column-major layout.
    #[inline]
    pub fn col_major_leading_dimension(&self) -> Option<usize> {
        self.borrow.layout().col_major_ld()
    }

    /// Borrow the first `rows * cols` elements in row-major order.
    ///
    /// # Errors
    ///
    /// Rejects an unrepresentable shape or a buffer shorter than `rows * cols`.
    #[inline]
    pub fn from_row_major(data: &'a mut [T], rows: usize, cols: usize) -> Result<Self, ShapeError> {
        Ok(Self {
            borrow: Exclusive::from_contiguous(data, rows, cols)?,
        })
    }

    /// Borrow a tightly packed column-major matrix, allowing trailing storage.
    ///
    /// # Errors
    ///
    /// Rejects an unrepresentable shape or a buffer shorter than `rows * cols`.
    #[inline]
    pub fn from_col_major(data: &'a mut [T], rows: usize, cols: usize) -> Result<Self, ShapeError> {
        Self::from_layout(data, Layout::try_col_major(rows, cols)?)
    }

    /// Borrow strided mutable data starting at index `0`; rejects any aliasing layout.
    ///
    /// # Errors
    ///
    /// Rejects out-of-bounds access and offset overflow. Mutable views also reject aliasing.
    #[inline]
    pub fn from_strided(
        data: &'a mut [T],
        rows: usize,
        cols: usize,
        row_stride: isize,
        col_stride: isize,
    ) -> Result<Self, ShapeError> {
        Self::from_layout(data, Layout::strided(rows, cols, row_stride, col_stride)?)
    }

    /// Borrow from index zero, checking storage bounds and rejecting overlapping elements.
    ///
    /// # Errors
    ///
    /// Rejects out-of-bounds access and offset overflow. Mutable views also reject aliasing.
    #[inline]
    pub fn from_layout(data: &'a mut [T], layout: Layout) -> Result<Self, ShapeError> {
        Ok(Self {
            borrow: Exclusive::from_slice(data, layout)?,
        })
    }

    /// Borrow strided mutable data starting at `origin_idx`; validates bounds and injectivity.
    ///
    /// # Errors
    ///
    /// Rejects out-of-bounds access and offset overflow. Mutable views also reject aliasing.
    #[inline]
    pub fn from_strided_with_origin(
        data: &'a mut [T],
        origin_idx: usize,
        layout: Layout,
    ) -> Result<Self, ShapeError> {
        Ok(Self {
            borrow: Exclusive::from_slice_with_origin(data, origin_idx, layout)?,
        })
    }

    /// Number of logical rows.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.borrow.layout().rows()
    }

    /// Number of logical columns.
    #[inline]
    pub fn ncols(&self) -> usize {
        self.borrow.layout().cols()
    }

    /// Return `(rows, columns)`.
    #[inline]
    pub fn shape(&self) -> (usize, usize) {
        (self.nrows(), self.ncols())
    }

    /// Return signed `(row_stride, column_stride)` in elements.
    #[inline]
    pub fn strides(&self) -> (isize, isize) {
        let l = self.borrow.layout();
        (l.row_stride(), l.col_stride())
    }

    /// Number of logical elements.
    #[inline]
    pub fn len(&self) -> usize {
        self.nrows() * self.ncols()
    }

    /// Return whether there are no logical elements.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Borrow the same elements as a shared view.
    #[inline]
    pub fn as_view(&self) -> MatrixView<'_, T> {
        MatrixView {
            borrow: self.borrow.shared(),
        }
    }

    /// Borrow the view exclusively for a shorter lifetime.
    #[inline]
    pub fn reborrow(&mut self) -> MatrixViewMut<'_, T> {
        MatrixViewMut {
            borrow: self.borrow.reborrow(),
        }
    }

    /// Return the underlying mutable slice if contiguous in forward row-major order.
    #[inline]
    pub fn as_row_major_slice_mut(&mut self) -> Option<&mut [T]> {
        self.borrow.as_mut_slice()
    }

    /// Expose contiguous column-major logical elements without padding.
    #[inline]
    pub fn as_col_major_slice_mut(&mut self) -> Option<&mut [T]> {
        self.borrow.reborrow().transpose().into_mut_slice()
    }

    /// Expose contiguous row-major logical elements without padding.
    pub fn as_row_major_slice(&self) -> Option<&[T]> {
        self.as_view().as_row_major_slice()
    }

    /// Expose contiguous column-major logical elements without padding.
    pub fn as_col_major_slice(&self) -> Option<&[T]> {
        self.as_view().as_col_major_slice()
    }

    /// Borrow an element, returning `None` if the index is outside the view.
    #[inline]
    pub fn get(&self, r: usize, c: usize) -> Option<&T> {
        self.borrow.shared().get(r, c)
    }

    /// Borrow an element mutably, returning `None` for an out-of-bounds index.
    #[inline]
    pub fn get_mut(&mut self, r: usize, c: usize) -> Option<&mut T> {
        self.borrow.get_mut(r, c)
    }

    /// Exchange rows and columns without moving elements.
    #[inline]
    pub fn transpose(&self) -> MatrixView<'_, T> {
        self.as_view().transpose()
    }

    /// Mutably borrow the transposed matrix.
    #[inline]
    pub fn transpose_mut(&mut self) -> MatrixViewMut<'_, T> {
        self.reborrow().into_transpose()
    }

    /// Consume the view and exchange rows and columns.
    #[inline]
    pub fn into_transpose(self) -> Self {
        Self {
            borrow: self.borrow.transpose(),
        }
    }

    /// View the rows in reverse order.
    #[inline]
    pub fn reverse_rows(&self) -> MatrixView<'_, T> {
        self.as_view().reverse_rows()
    }

    /// Mutably borrow the matrix in reverse row order.
    #[inline]
    pub fn reverse_rows_mut(&mut self) -> MatrixViewMut<'_, T> {
        self.reborrow().into_reverse_rows()
    }

    /// Consume the view and reverse the row order.
    #[inline]
    pub fn into_reverse_rows(self) -> Self {
        Self {
            borrow: self.borrow.reverse_rows(),
        }
    }

    /// View the columns in reverse order.
    #[inline]
    pub fn reverse_cols(&self) -> MatrixView<'_, T> {
        self.as_view().reverse_cols()
    }

    /// Mutably borrow the matrix in reverse column order.
    #[inline]
    pub fn reverse_cols_mut(&mut self) -> MatrixViewMut<'_, T> {
        self.reborrow().into_reverse_cols()
    }

    /// Consume the view and reverse the column order.
    #[inline]
    pub fn into_reverse_cols(self) -> Self {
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
    pub fn slice(
        &self,
        rows: Range<usize>,
        cols: Range<usize>,
    ) -> Result<MatrixView<'_, T>, ShapeError> {
        self.as_view().slice(rows, cols)
    }

    /// Mutably borrow the specified half-open row and column ranges.
    ///
    /// # Errors
    ///
    /// Rejects reversed or out-of-bounds ranges.
    #[inline]
    pub fn slice_mut(
        &mut self,
        rows: Range<usize>,
        cols: Range<usize>,
    ) -> Result<MatrixViewMut<'_, T>, ShapeError> {
        self.reborrow().into_slice(rows, cols)
    }

    /// Consume the view and retain only the specified row and column ranges.
    ///
    /// # Errors
    ///
    /// Rejects reversed or out-of-bounds ranges.
    #[inline]
    pub fn into_slice(self, rows: Range<usize>, cols: Range<usize>) -> Result<Self, ShapeError> {
        self.into_slice_with_step(rows, cols, (1, 1))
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
    ) -> Result<MatrixView<'_, T>, ShapeError> {
        self.as_view().slice_with_step(rows, cols, steps)
    }

    /// Mutably borrow row and column ranges with a positive step on each axis.
    ///
    /// # Errors
    ///
    /// Rejects invalid ranges, zero steps and stride overflow.
    #[inline]
    pub fn slice_with_step_mut(
        &mut self,
        rows: Range<usize>,
        cols: Range<usize>,
        steps: (usize, usize),
    ) -> Result<MatrixViewMut<'_, T>, ShapeError> {
        self.reborrow().into_slice_with_step(rows, cols, steps)
    }

    /// Consume the view and select row and column ranges with positive steps.
    ///
    /// # Errors
    ///
    /// Rejects invalid ranges, zero steps and stride overflow.
    #[inline]
    pub fn into_slice_with_step(
        self,
        rows: Range<usize>,
        cols: Range<usize>,
        steps: (usize, usize),
    ) -> Result<Self, ShapeError> {
        Ok(Self {
            borrow: self.borrow.slice(rows, cols, steps)?,
        })
    }

    /// Borrow the main diagonal without copying elements.
    pub fn diagonal(&self) -> VectorView<'_, T> {
        self.as_view().diagonal()
    }

    /// Mutably borrow the main diagonal.
    pub fn diagonal_mut(&mut self) -> VectorViewMut<'_, T> {
        self.reborrow().into_diagonal()
    }

    /// Consume the matrix and retain its diagonal for the original lifetime.
    pub fn into_diagonal(self) -> VectorViewMut<'a, T> {
        VectorViewMut {
            inner: Self::from_borrow(self.borrow.diagonal()),
        }
    }

    /// Borrow a row by zero-based index.
    ///
    /// # Errors
    ///
    /// The index must be smaller than the row count.
    #[inline]
    pub fn row(&self, index: usize) -> Result<VectorView<'_, T>, ShapeError> {
        self.as_view().row(index)
    }

    /// Mutably borrow a row by zero-based index.
    ///
    /// # Errors
    ///
    /// The index must be smaller than the row count.
    #[inline]
    pub fn row_mut(&mut self, index: usize) -> Result<VectorViewMut<'_, T>, ShapeError> {
        self.reborrow().into_row(index)
    }

    /// Consume the matrix view and retain one mutable row.
    ///
    /// # Errors
    ///
    /// The index must be smaller than the row count.
    #[inline]
    pub fn into_row(self, index: usize) -> Result<VectorViewMut<'a, T>, ShapeError> {
        self.borrow.layout().check_index(0, index)?;

        let cols = self.ncols();

        Ok(VectorViewMut {
            inner: self.into_slice(index..index + 1, 0..cols)?.into_transpose(),
        })
    }

    /// Borrow a column by zero-based index.
    ///
    /// # Errors
    ///
    /// The index must be smaller than the column count.
    #[inline]
    pub fn column(&self, index: usize) -> Result<VectorView<'_, T>, ShapeError> {
        self.as_view().column(index)
    }

    /// Mutably borrow a column by zero-based index.
    ///
    /// # Errors
    ///
    /// The index must be smaller than the column count.
    #[inline]
    pub fn column_mut(&mut self, index: usize) -> Result<VectorViewMut<'_, T>, ShapeError> {
        self.reborrow().into_column(index)
    }

    /// Consume the matrix view and retain one mutable column.
    ///
    /// # Errors
    ///
    /// The index must be smaller than the column count.
    #[inline]
    pub fn into_column(self, index: usize) -> Result<VectorViewMut<'a, T>, ShapeError> {
        self.borrow.layout().check_index(1, index)?;

        let rows = self.nrows();

        Ok(VectorViewMut {
            inner: self.into_slice(0..rows, index..index + 1)?,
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

    /// Split into four disjoint mutable quadrants
    /// `((top_left, top_right), (bottom_left, bottom_right))` at `(row, col)`,
    /// allowing empty quadrants along boundaries.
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
    pub fn iter(&self) -> ViewIter<'_, T> {
        self.as_view().iter()
    }

    /// Iterate mutably over elements in logical row-major order.
    #[inline]
    pub fn iter_mut(&mut self) -> ViewIterMut<'_, T> {
        self.reborrow().into_iter()
    }

    /// Iterate over rows as vector views.
    pub fn rows(
        &self,
    ) -> impl DoubleEndedIterator<Item = VectorView<'_, T>> + ExactSizeIterator + FusedIterator + Clone
    {
        self.as_view().rows()
    }

    /// Iterate over columns as vector views.
    pub fn columns(
        &self,
    ) -> impl DoubleEndedIterator<Item = VectorView<'_, T>> + ExactSizeIterator + FusedIterator + Clone
    {
        self.as_view().columns()
    }

    /// Iterate over disjoint mutable rows.
    pub fn rows_mut(
        &mut self,
    ) -> impl DoubleEndedIterator<Item = VectorViewMut<'_, T>> + ExactSizeIterator + FusedIterator
    {
        self.reborrow().into_rows()
    }

    /// Iterate over disjoint mutable columns.
    pub fn columns_mut(
        &mut self,
    ) -> impl DoubleEndedIterator<Item = VectorViewMut<'_, T>> + ExactSizeIterator + FusedIterator
    {
        self.reborrow().into_columns()
    }

    /// Consume the view and yield disjoint rows with the original borrow lifetime.
    pub fn into_rows(
        self,
    ) -> impl DoubleEndedIterator<Item = VectorViewMut<'a, T>>
    + ExactSizeIterator
    + FusedIterator
    + use<'a, T> {
        axis_views(self.borrow.axis(0), |borrow| {
            VectorViewMut::from_matrix(MatrixViewMut { borrow }.into_transpose())
        })
    }

    /// Consume the view and yield disjoint columns with the original borrow lifetime.
    pub fn into_columns(
        self,
    ) -> impl DoubleEndedIterator<Item = VectorViewMut<'a, T>>
    + ExactSizeIterator
    + FusedIterator
    + use<'a, T> {
        axis_views(self.borrow.axis(1), |borrow| {
            VectorViewMut::from_matrix(MatrixViewMut { borrow })
        })
    }

    /// Clone `value` into every logical element.
    pub fn fill(&mut self, value: T)
    where
        T: Clone,
    {
        if let Some(slice) = self.as_row_major_slice_mut() {
            slice.fill(value);
        } else {
            self.iter_mut().for_each(|q| q.clone_from(&value));
        }
    }

    /// Copy from a matrix of the same shape, checking dimensions before writing.
    ///
    /// Uses contiguous `copy_from_slice` fast paths when both views are contiguous
    /// row-major or column-major, per-row/per-column slice copies when minor axes
    /// are unit-strided (e.g., padded-LD matrices and submatrix tiles), and a
    /// cache-blocked copy for orthogonal unit-strided layouts.
    ///
    /// # Errors
    ///
    /// Rejects mismatched dimensions before writing the first element.
    pub fn copy_from(&mut self, source: MatrixView<'_, T>) -> Result<(), ShapeError>
    where
        T: Copy,
    {
        check_shape(self.shape(), source.shape())?;

        if self.is_empty() {
            return Ok(());
        }

        // Fast path 1: both views are contiguous in row-major order.
        if let Some(src) = source.as_row_major_slice()
            && let Some(dst) = self.as_row_major_slice_mut()
        {
            dst.copy_from_slice(src);
            return Ok(());
        }

        // Fast path 2: both views are contiguous in column-major order.
        if let Some(src) = source.as_col_major_slice()
            && let Some(dst) = self.as_col_major_slice_mut()
        {
            dst.copy_from_slice(src);
            return Ok(());
        }

        let (nrows, ncols) = self.shape();
        let (dst_rs, dst_cs) = self.strides();
        let (src_rs, src_cs) = source.strides();

        // Fast path 3: both views have unit column stride (e.g., padded row-major or submatrices).
        if (ncols <= 1 || (dst_cs == 1 && src_cs == 1)) && ncols > 1 {
            for (mut dst_row, src_row) in self.rows_mut().zip(source.rows()) {
                if let (Some(d), Some(s)) = (dst_row.as_mut_slice(), src_row.as_slice()) {
                    d.copy_from_slice(s);
                }
            }

            return Ok(());
        }

        // Fast path 4: both views have unit row stride (e.g., padded LAPACK column-major submatrices).
        if (nrows <= 1 || (dst_rs == 1 && src_rs == 1)) && nrows > 1 {
            for (mut dst_col, src_col) in self.columns_mut().zip(source.columns()) {
                if let (Some(d), Some(s)) = (dst_col.as_mut_slice(), src_col.as_slice()) {
                    d.copy_from_slice(s);
                }
            }

            return Ok(());
        }

        // Fast path 5: cache-blocked transpose copy when one view is row-contiguous and one is col-contiguous.
        if (dst_cs == 1 && src_rs == 1) || (dst_rs == 1 && src_cs == 1) {
            const BLOCK: usize = 16;

            for r0 in (0..nrows).step_by(BLOCK) {
                let r_end = (r0 + BLOCK).min(nrows);

                for c0 in (0..ncols).step_by(BLOCK) {
                    let c_end = (c0 + BLOCK).min(ncols);

                    for r in r0..r_end {
                        for c in c0..c_end {
                            if let (Some(dst), Some(&src)) = (self.get_mut(r, c), source.get(r, c))
                            {
                                *dst = src;
                            }
                        }
                    }
                }
            }

            return Ok(());
        }

        // General strided fallback.
        for (output, input) in self.iter_mut().zip(source.iter()) {
            *output = *input;
        }

        Ok(())
    }

    /// Apply a function to each mutable element in logical row-major order.
    pub fn map_in_place(&mut self, f: impl FnMut(&mut T)) {
        self.iter_mut().for_each(f);
    }
}

impl<T> Index<(usize, usize)> for MatrixViewMut<'_, T> {
    type Output = T;

    #[inline]
    fn index(&self, (r, c): (usize, usize)) -> &T {
        self.borrow
            .shared()
            .get(r, c)
            .expect("view index out of bounds")
    }
}

impl<T> IndexMut<(usize, usize)> for MatrixViewMut<'_, T> {
    #[inline]
    fn index_mut(&mut self, (r, c): (usize, usize)) -> &mut T {
        self.borrow.get_mut(r, c).expect("view index out of bounds")
    }
}

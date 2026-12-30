//! Rank-3 strided batched matrix views (`batch × rows × cols`).

use core::iter::FusedIterator;
use core::ops::{Index, IndexMut, Range};

use super::{MatrixView, MatrixViewMut, TensorView, TensorViewMut};
use crate::layout::{Layout, ShapeError, TensorLayout};

/// Immutable view over a strided batch of `batch` matrices with uniform 2D layout.
#[derive(Debug)]
#[must_use]
pub struct BatchedMatrixView<'a, T> {
    inner: TensorView<'a, T, 3>,
}

impl<T> Copy for BatchedMatrixView<'_, T> {}

impl<T> Clone for BatchedMatrixView<'_, T> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

/// Exclusive view over a strided batch of `batch` matrices with validated non-aliasing.
#[derive(Debug)]
#[must_use]
pub struct BatchedMatrixViewMut<'a, T> {
    inner: TensorViewMut<'a, T, 3>,
}

/// Shared iterator yielding each [`MatrixView`] in a [`BatchedMatrixView`].
#[derive(Clone, Debug)]
#[must_use = "iterators do nothing unless consumed"]
pub struct BatchedMatrices<'a, T> {
    remaining: Option<BatchedMatrixView<'a, T>>,
}

/// Disjoint mutable iterator yielding each [`MatrixViewMut`] in a [`BatchedMatrixViewMut`].
#[derive(Debug)]
#[must_use = "iterators do nothing unless consumed"]
pub struct BatchedMatricesMut<'a, T> {
    remaining: Option<BatchedMatrixViewMut<'a, T>>,
}

impl<'a, T> BatchedMatrixView<'a, T> {
    /// Borrow tightly packed row-major batched matrices (`batch × rows × cols`).
    ///
    /// # Errors
    ///
    /// Rejects overflowing shapes or slices shorter than `batch * rows * cols`.
    #[inline]
    pub fn from_contiguous(
        data: &'a [T],
        batch: usize,
        rows: usize,
        cols: usize,
    ) -> Result<Self, ShapeError> {
        Ok(Self {
            inner: TensorView::from_contiguous(data, [batch, rows, cols])?,
        })
    }

    /// Borrow tightly packed column-major batched matrices (each matrix col-major,
    /// consecutive matrices separated by `rows * cols`).
    ///
    /// # Errors
    ///
    /// Rejects overflowing shapes or short slices.
    #[inline]
    pub fn from_col_major(
        data: &'a [T],
        batch: usize,
        rows: usize,
        cols: usize,
    ) -> Result<Self, ShapeError> {
        let mat_layout = Layout::try_col_major(rows, cols)?;
        let mat_elems = rows
            .checked_mul(cols)
            .ok_or(ShapeError::DimensionOverflow { rows, cols })?;
        let batch_stride = isize::try_from(mat_elems)
            .map_err(|_| ShapeError::Layout(crate::LayoutError::StrideOverflow))?;

        Self::from_strided(data, batch, batch_stride, mat_layout)
    }

    /// Borrow a strided batch of matrices with uniform 2D `matrix_layout` starting at index `0`.
    ///
    /// # Errors
    ///
    /// Rejects out-of-bounds layouts or stride overflow.
    #[inline]
    pub fn from_strided(
        data: &'a [T],
        batch: usize,
        batch_stride: isize,
        matrix_layout: Layout,
    ) -> Result<Self, ShapeError> {
        Self::from_strided_with_origin(data, 0, batch, batch_stride, matrix_layout)
    }

    /// Borrow a strided batch of matrices starting at `origin_idx`.
    ///
    /// # Errors
    ///
    /// Rejects out-of-bounds layouts or stride overflow.
    #[inline]
    pub fn from_strided_with_origin(
        data: &'a [T],
        origin_idx: usize,
        batch: usize,
        batch_stride: isize,
        matrix_layout: Layout,
    ) -> Result<Self, ShapeError> {
        let layout = TensorLayout::strided(
            [batch, matrix_layout.rows(), matrix_layout.cols()],
            [
                batch_stride,
                matrix_layout.row_stride(),
                matrix_layout.col_stride(),
            ],
        )?;

        Ok(Self {
            inner: TensorView::from_strided_with_origin(data, origin_idx, layout)?,
        })
    }

    /// View as a rank-3 [`TensorView`].
    #[inline]
    pub fn as_tensor(self) -> TensorView<'a, T, 3> {
        self.inner
    }

    /// Raw pointer to logical origin `(0, 0, 0)`.
    #[inline]
    pub fn as_ptr(self) -> *const T {
        self.inner.as_ptr()
    }

    /// Number of matrices in the batch.
    #[inline]
    pub fn batch_count(self) -> usize {
        self.inner.shape()[0]
    }

    /// Number of rows per matrix.
    #[inline]
    pub fn nrows(self) -> usize {
        self.inner.shape()[1]
    }

    /// Number of columns per matrix.
    #[inline]
    pub fn ncols(self) -> usize {
        self.inner.shape()[2]
    }

    /// `(batch, rows, cols)` dimensions.
    #[inline]
    pub fn shape(self) -> (usize, usize, usize) {
        let [b, r, c] = self.inner.shape();
        (b, r, c)
    }

    /// Signed `(batch_stride, row_stride, col_stride)` in elements.
    #[inline]
    pub fn strides(self) -> (isize, isize, isize) {
        let [bs, rs, cs] = self.inner.strides();
        (bs, rs, cs)
    }

    /// Total number of logical elements across all batches.
    #[inline]
    pub fn len(self) -> usize {
        self.inner.len()
    }

    /// Whether the batch has zero logical elements.
    #[inline]
    pub fn is_empty(self) -> bool {
        self.inner.is_empty()
    }

    /// Whether all elements are tightly packed in C-contiguous `(batch, row, col)` order.
    #[inline]
    pub fn is_contiguous(self) -> bool {
        self.inner.is_contiguous()
    }

    /// Contiguous flat slice if packed in row-major `(batch, row, col)` order.
    #[inline]
    pub fn as_slice(self) -> Option<&'a [T]> {
        self.inner.as_slice()
    }

    /// Borrow element `(batch, row, col)`, returning `None` if out of bounds.
    #[inline]
    pub fn get(self, batch: usize, row: usize, col: usize) -> Option<&'a T> {
        self.inner.get([batch, row, col])
    }

    /// Borrow matrix `batch` as a 2D [`MatrixView`].
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::IndexOutOfBounds`] if `batch >= self.batch_count()`.
    #[inline]
    pub fn matrix(self, batch: usize) -> Result<MatrixView<'a, T>, ShapeError> {
        self.inner.submatrix(batch)
    }

    /// Slice a sub-range of batches.
    ///
    /// # Errors
    ///
    /// Rejects reversed or out-of-bounds ranges.
    #[inline]
    pub fn slice_batches(self, range: Range<usize>) -> Result<Self, ShapeError> {
        Ok(Self {
            inner: self.inner.slice_axis(0, range)?,
        })
    }

    /// Split before batch `at`.
    ///
    /// # Errors
    ///
    /// Rejects `at > self.batch_count()`.
    #[inline]
    pub fn split_at_batch(self, at: usize) -> Result<(Self, Self), ShapeError> {
        let (left, right) = self.inner.split_axis(0, at)?;
        Ok((Self { inner: left }, Self { inner: right }))
    }

    /// Iterate over all matrices in the batch.
    #[inline]
    pub fn matrices(self) -> BatchedMatrices<'a, T> {
        let remaining = if self.batch_count() == 0 {
            None
        } else {
            Some(self)
        };

        BatchedMatrices { remaining }
    }
}

impl<T> Index<(usize, usize, usize)> for BatchedMatrixView<'_, T> {
    type Output = T;

    #[inline]
    fn index(&self, (b, r, c): (usize, usize, usize)) -> &T {
        match self.get(b, r, c) {
            Some(val) => val,
            None => panic!("batched matrix index out of bounds"),
        }
    }
}

impl<'a, T> BatchedMatrixViewMut<'a, T> {
    /// Mutably borrow tightly packed row-major batched matrices (`batch × rows × cols`).
    ///
    /// # Errors
    ///
    /// Rejects overflowing shapes or slices shorter than `batch * rows * cols`.
    #[inline]
    pub fn from_contiguous(
        data: &'a mut [T],
        batch: usize,
        rows: usize,
        cols: usize,
    ) -> Result<Self, ShapeError> {
        Ok(Self {
            inner: TensorViewMut::from_contiguous(data, [batch, rows, cols])?,
        })
    }

    /// Mutably borrow tightly packed column-major batched matrices.
    ///
    /// # Errors
    ///
    /// Rejects overflowing shapes or short slices.
    #[inline]
    pub fn from_col_major(
        data: &'a mut [T],
        batch: usize,
        rows: usize,
        cols: usize,
    ) -> Result<Self, ShapeError> {
        let mat_layout = Layout::try_col_major(rows, cols)?;
        let mat_elems = rows
            .checked_mul(cols)
            .ok_or(ShapeError::DimensionOverflow { rows, cols })?;
        let batch_stride = isize::try_from(mat_elems)
            .map_err(|_| ShapeError::Layout(crate::LayoutError::StrideOverflow))?;

        Self::from_strided(data, batch, batch_stride, mat_layout)
    }

    /// Mutably borrow a strided batch of matrices starting at index `0`; validates injectivity.
    ///
    /// # Errors
    ///
    /// Rejects out-of-bounds layouts, overflow, or aliasing strides.
    #[inline]
    pub fn from_strided(
        data: &'a mut [T],
        batch: usize,
        batch_stride: isize,
        matrix_layout: Layout,
    ) -> Result<Self, ShapeError> {
        Self::from_strided_with_origin(data, 0, batch, batch_stride, matrix_layout)
    }

    /// Mutably borrow a strided batch of matrices starting at `origin_idx`; validates injectivity.
    ///
    /// # Errors
    ///
    /// Rejects out-of-bounds layouts, overflow, or aliasing strides.
    #[inline]
    pub fn from_strided_with_origin(
        data: &'a mut [T],
        origin_idx: usize,
        batch: usize,
        batch_stride: isize,
        matrix_layout: Layout,
    ) -> Result<Self, ShapeError> {
        let layout = TensorLayout::strided(
            [batch, matrix_layout.rows(), matrix_layout.cols()],
            [
                batch_stride,
                matrix_layout.row_stride(),
                matrix_layout.col_stride(),
            ],
        )?;

        Ok(Self {
            inner: TensorViewMut::from_strided_with_origin(data, origin_idx, layout)?,
        })
    }

    /// Borrow as a shared [`BatchedMatrixView`].
    #[inline]
    pub fn as_view(&self) -> BatchedMatrixView<'_, T> {
        BatchedMatrixView {
            inner: self.inner.as_view(),
        }
    }

    /// Reborrow mutably with a shorter lifetime.
    #[inline]
    pub fn reborrow(&mut self) -> BatchedMatrixViewMut<'_, T> {
        BatchedMatrixViewMut {
            inner: self.inner.reborrow(),
        }
    }

    /// View as a shared rank-3 [`TensorView`].
    #[inline]
    pub fn as_tensor(&self) -> TensorView<'_, T, 3> {
        self.inner.as_view()
    }

    /// Mutably borrow as a rank-3 [`TensorViewMut`].
    #[inline]
    pub fn as_tensor_mut(&mut self) -> TensorViewMut<'_, T, 3> {
        self.inner.reborrow()
    }

    /// Consume and convert into a rank-3 [`TensorViewMut`].
    #[inline]
    pub fn into_tensor(self) -> TensorViewMut<'a, T, 3> {
        self.inner
    }

    /// Raw pointer to logical origin `(0, 0, 0)`.
    #[inline]
    pub fn as_ptr(&self) -> *const T {
        self.inner.as_ptr()
    }

    /// Mutable raw pointer to logical origin `(0, 0, 0)`.
    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.inner.as_mut_ptr()
    }

    /// Number of matrices in the batch.
    #[inline]
    pub fn batch_count(&self) -> usize {
        self.inner.shape()[0]
    }

    /// Number of rows per matrix.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.inner.shape()[1]
    }

    /// Number of columns per matrix.
    #[inline]
    pub fn ncols(&self) -> usize {
        self.inner.shape()[2]
    }

    /// `(batch, rows, cols)` dimensions.
    #[inline]
    pub fn shape(&self) -> (usize, usize, usize) {
        let [b, r, c] = self.inner.shape();
        (b, r, c)
    }

    /// Signed `(batch_stride, row_stride, col_stride)` in elements.
    #[inline]
    pub fn strides(&self) -> (isize, isize, isize) {
        let [bs, rs, cs] = self.inner.strides();
        (bs, rs, cs)
    }

    /// Total logical element count.
    #[inline]
    pub fn len(&self) -> usize {
        self.inner.len()
    }

    /// Whether the batch has zero logical elements.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    /// Whether all elements are tightly packed in C-contiguous order.
    #[inline]
    pub fn is_contiguous(&self) -> bool {
        self.inner.is_contiguous()
    }

    /// Contiguous flat slice if packed in row-major `(batch, row, col)` order.
    #[inline]
    pub fn as_slice(&self) -> Option<&[T]> {
        self.inner.as_slice()
    }

    /// Contiguous flat mutable slice if packed in row-major `(batch, row, col)` order.
    #[inline]
    pub fn as_mut_slice(&mut self) -> Option<&mut [T]> {
        self.inner.as_mut_slice()
    }

    /// Borrow element `(batch, row, col)`.
    #[inline]
    pub fn get(&self, batch: usize, row: usize, col: usize) -> Option<&T> {
        self.inner.get([batch, row, col])
    }

    /// Mutably borrow element `(batch, row, col)`.
    #[inline]
    pub fn get_mut(&mut self, batch: usize, row: usize, col: usize) -> Option<&mut T> {
        self.inner.get_mut([batch, row, col])
    }

    /// Borrow matrix `batch` as a shared [`MatrixView`].
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::IndexOutOfBounds`] if `batch >= self.batch_count()`.
    #[inline]
    pub fn matrix(&self, batch: usize) -> Result<MatrixView<'_, T>, ShapeError> {
        self.as_view().matrix(batch)
    }

    /// Mutably borrow matrix `batch` as a [`MatrixViewMut`].
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::IndexOutOfBounds`] if `batch >= self.batch_count()`.
    #[inline]
    pub fn matrix_mut(&mut self, batch: usize) -> Result<MatrixViewMut<'_, T>, ShapeError> {
        self.inner.submatrix_mut(batch)
    }

    /// Consume the batch and retain exclusive ownership of matrix `batch`.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::IndexOutOfBounds`] if `batch >= self.batch_count()`.
    #[inline]
    pub fn into_matrix(self, batch: usize) -> Result<MatrixViewMut<'a, T>, ShapeError> {
        self.inner.into_submatrix(batch)
    }

    /// Mutably slice a sub-range of batches.
    ///
    /// # Errors
    ///
    /// Rejects reversed or out-of-bounds ranges.
    #[inline]
    pub fn slice_batches_mut(
        &mut self,
        range: Range<usize>,
    ) -> Result<BatchedMatrixViewMut<'_, T>, ShapeError> {
        self.reborrow().into_slice_batches(range)
    }

    /// Consume the view and slice a sub-range of batches.
    ///
    /// # Errors
    ///
    /// Rejects reversed or out-of-bounds ranges.
    #[inline]
    pub fn into_slice_batches(self, range: Range<usize>) -> Result<Self, ShapeError> {
        Ok(Self {
            inner: self.inner.into_slice_axis(0, range)?,
        })
    }

    /// Split into two disjoint mutable batches before `at`.
    ///
    /// # Errors
    ///
    /// Rejects `at > self.batch_count()`.
    #[inline]
    pub fn split_at_batch(self, at: usize) -> Result<(Self, Self), ShapeError> {
        let (left, right) = self.inner.split_axis(0, at)?;
        Ok((Self { inner: left }, Self { inner: right }))
    }

    /// Iterate over shared matrices in the batch.
    #[inline]
    pub fn matrices(&self) -> BatchedMatrices<'_, T> {
        self.as_view().matrices()
    }

    /// Iterate over disjoint mutable matrices in the batch.
    #[inline]
    pub fn matrices_mut(&mut self) -> BatchedMatricesMut<'_, T> {
        self.reborrow().into_matrices()
    }

    /// Consume the batch and yield disjoint mutable [`MatrixViewMut<'a, T>`] handles.
    #[inline]
    pub fn into_matrices(self) -> BatchedMatricesMut<'a, T> {
        let remaining = if self.batch_count() == 0 {
            None
        } else {
            Some(self)
        };

        BatchedMatricesMut { remaining }
    }
}

impl<T> Index<(usize, usize, usize)> for BatchedMatrixViewMut<'_, T> {
    type Output = T;

    #[inline]
    fn index(&self, (b, r, c): (usize, usize, usize)) -> &T {
        match self.get(b, r, c) {
            Some(val) => val,
            None => panic!("batched matrix index out of bounds"),
        }
    }
}

impl<T> IndexMut<(usize, usize, usize)> for BatchedMatrixViewMut<'_, T> {
    #[inline]
    fn index_mut(&mut self, (b, r, c): (usize, usize, usize)) -> &mut T {
        match self.get_mut(b, r, c) {
            Some(val) => val,
            None => panic!("batched matrix index out of bounds"),
        }
    }
}

impl<'a, T> Iterator for BatchedMatrices<'a, T> {
    type Item = MatrixView<'a, T>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        let view = self.remaining.take()?;

        if view.batch_count() == 0 {
            return None;
        }

        let (head, tail) = view.split_at_batch(1).ok()?;

        if tail.batch_count() > 0 {
            self.remaining = Some(tail);
        }

        head.matrix(0).ok()
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = self.len();
        (n, Some(n))
    }

    #[inline]
    fn count(self) -> usize {
        self.len()
    }
}

impl<T> DoubleEndedIterator for BatchedMatrices<'_, T> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        let view = self.remaining.take()?;
        let n = view.batch_count();

        if n == 0 {
            return None;
        }

        let (head, tail) = view.split_at_batch(n - 1).ok()?;

        if head.batch_count() > 0 {
            self.remaining = Some(head);
        }

        tail.matrix(0).ok()
    }
}

impl<T> ExactSizeIterator for BatchedMatrices<'_, T> {
    #[inline]
    fn len(&self) -> usize {
        match &self.remaining {
            Some(v) => v.batch_count(),
            None => 0,
        }
    }
}

impl<T> FusedIterator for BatchedMatrices<'_, T> {}

impl<'a, T> Iterator for BatchedMatricesMut<'a, T> {
    type Item = MatrixViewMut<'a, T>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        let view = self.remaining.take()?;

        if view.batch_count() == 0 {
            return None;
        }

        let (head, tail) = view.split_at_batch(1).ok()?;

        if tail.batch_count() > 0 {
            self.remaining = Some(tail);
        }

        head.into_matrix(0).ok()
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = self.len();
        (n, Some(n))
    }

    #[inline]
    fn count(self) -> usize {
        self.len()
    }
}

impl<T> DoubleEndedIterator for BatchedMatricesMut<'_, T> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        let view = self.remaining.take()?;
        let n = view.batch_count();

        if n == 0 {
            return None;
        }

        let (head, tail) = view.split_at_batch(n - 1).ok()?;

        if head.batch_count() > 0 {
            self.remaining = Some(head);
        }

        tail.into_matrix(0).ok()
    }
}

impl<T> ExactSizeIterator for BatchedMatricesMut<'_, T> {
    #[inline]
    fn len(&self) -> usize {
        match &self.remaining {
            Some(v) => v.batch_count(),
            None => 0,
        }
    }
}

impl<T> FusedIterator for BatchedMatricesMut<'_, T> {}

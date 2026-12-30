use core::ops::{Index, IndexMut, Range};

use super::{MatrixView, MatrixViewMut, VectorView, VectorViewMut, ViewIter, ViewIterMut};
use crate::layout::{Layout, ShapeError};

impl<'a, T> VectorView<'a, T> {
    #[inline]
    pub(crate) fn from_matrix_unchecked(inner: MatrixView<'a, T>) -> Self {
        debug_assert_eq!(inner.ncols(), 1);

        Self { inner }
    }

    /// Return the logical origin pointer. Empty views have no dereferenceable origin.
    #[inline]
    pub fn as_ptr(self) -> *const T {
        self.inner.as_ptr()
    }

    /// View the vector as a single-column matrix.
    #[inline]
    pub fn as_matrix(self) -> MatrixView<'a, T> {
        self.inner
    }

    /// Borrow the entire slice in its original order.
    ///
    /// # Panics
    ///
    /// A slice of zero-sized elements can exceed the signed stride range.
    /// Use [`Self::from_strided`] for a checked alternative in that case.
    #[inline]
    pub fn from_slice(data: &'a [T]) -> Self {
        Self {
            inner: MatrixView::from_row_major(data, data.len(), 1).expect("slice length"),
        }
    }

    /// Borrow `len` elements starting at index zero with a signed element stride.
    ///
    /// # Errors
    ///
    /// Rejects out-of-bounds access and offset overflow. Mutable views also reject aliasing.
    #[inline]
    pub fn from_strided(data: &'a [T], len: usize, stride: isize) -> Result<Self, ShapeError> {
        Ok(Self {
            inner: MatrixView::from_strided(data, len, 1, stride, 0)?,
        })
    }

    /// Borrow `len` elements starting at `origin_idx`. A negative stride walks backwards.
    ///
    /// # Errors
    ///
    /// Rejects out-of-bounds access and offset overflow. Mutable views also reject aliasing.
    #[inline]
    pub fn from_strided_with_origin(
        data: &'a [T],
        origin_idx: usize,
        len: usize,
        stride: isize,
    ) -> Result<Self, ShapeError> {
        Ok(Self {
            inner: MatrixView::from_strided_with_origin(
                data,
                origin_idx,
                Layout::strided(len, 1, stride, 0)?,
            )?,
        })
    }

    /// Number of logical elements.
    #[inline]
    pub fn len(self) -> usize {
        self.inner.nrows()
    }

    /// Return whether there are no logical elements.
    #[inline]
    pub fn is_empty(self) -> bool {
        self.len() == 0
    }

    /// Signed distance between consecutive logical elements.
    #[inline]
    pub fn stride(self) -> isize {
        self.inner.strides().0
    }

    /// Return a slice if the logical elements are contiguous in forward order.
    #[inline]
    pub fn as_slice(self) -> Option<&'a [T]> {
        self.inner.as_row_major_slice()
    }

    /// Borrow an element, returning `None` if the index is outside the view.
    #[inline]
    pub fn get(self, index: usize) -> Option<&'a T> {
        self.inner.get(index, 0)
    }

    /// View the vector in reverse order.
    #[inline]
    pub fn reverse(self) -> Self {
        Self {
            inner: self.inner.reverse_rows(),
        }
    }

    /// Borrow a half-open range of logical indices.
    ///
    /// # Errors
    ///
    /// Rejects reversed or out-of-bounds ranges.
    #[inline]
    pub fn slice(&self, range: Range<usize>) -> Result<Self, ShapeError> {
        self.slice_with_step(range, 1)
    }

    /// Borrow every `step`th element in a range. The step must be positive.
    ///
    /// # Errors
    ///
    /// Rejects invalid ranges, zero steps and stride overflow.
    #[inline]
    pub fn slice_with_step(&self, range: Range<usize>, step: usize) -> Result<Self, ShapeError> {
        Ok(Self {
            inner: self.inner.slice_with_step(range, 0..1, (step, 1))?,
        })
    }

    /// Split before index `at`, allowing either half to be empty.
    ///
    /// # Errors
    ///
    /// The split must lie between zero and the vector length, inclusive.
    #[inline]
    pub fn split_at(self, at: usize) -> Result<(Self, Self), ShapeError> {
        let (left, right) = self.inner.split_at_rows(at)?;
        Ok((Self { inner: left }, Self { inner: right }))
    }

    /// Iterate over elements in logical index order.
    #[inline]
    pub fn iter(&self) -> ViewIter<'a, T> {
        self.inner.iter()
    }
}

impl<'a, T> VectorViewMut<'a, T> {
    #[inline]
    pub(crate) fn from_matrix(inner: MatrixViewMut<'a, T>) -> Self {
        assert_eq!(inner.ncols(), 1, "vector storage must be one column");

        Self { inner }
    }

    /// Return the logical origin pointer. Empty views have no dereferenceable origin.
    #[inline]
    pub fn as_ptr(&self) -> *const T {
        self.inner.as_ptr()
    }

    /// Return a mutable pointer to the logical origin, which may be dangling for an empty view.
    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.inner.as_mut_ptr()
    }

    /// View the vector as a single-column matrix.
    #[inline]
    pub fn as_matrix(&self) -> MatrixView<'_, T> {
        self.inner.as_view()
    }

    /// Mutably borrow the vector as a single-column matrix.
    #[inline]
    pub fn as_matrix_mut(&mut self) -> MatrixViewMut<'_, T> {
        self.inner.reborrow()
    }

    /// Consume the vector view and retain its elements as a mutable column matrix.
    #[inline]
    pub fn into_matrix(self) -> MatrixViewMut<'a, T> {
        self.inner
    }

    /// Borrow the entire slice in its original order.
    ///
    /// # Panics
    ///
    /// A slice of zero-sized elements can exceed the signed stride range.
    /// Use [`Self::from_strided`] for a checked alternative in that case.
    #[inline]
    pub fn from_slice(data: &'a mut [T]) -> Self {
        let len = data.len();

        Self {
            inner: MatrixViewMut::from_row_major(data, len, 1).expect("slice length"),
        }
    }

    /// Borrow `len` elements starting at index zero with a signed element stride.
    ///
    /// # Errors
    ///
    /// Rejects out-of-bounds access and offset overflow. Mutable views also reject aliasing.
    #[inline]
    pub fn from_strided(data: &'a mut [T], len: usize, stride: isize) -> Result<Self, ShapeError> {
        Ok(Self {
            inner: MatrixViewMut::from_strided(data, len, 1, stride, 0)?,
        })
    }

    /// Borrow `len` elements starting at `origin_idx`. A negative stride walks backwards.
    ///
    /// # Errors
    ///
    /// Rejects out-of-bounds access and offset overflow. Mutable views also reject aliasing.
    #[inline]
    pub fn from_strided_with_origin(
        data: &'a mut [T],
        origin_idx: usize,
        len: usize,
        stride: isize,
    ) -> Result<Self, ShapeError> {
        Ok(Self {
            inner: MatrixViewMut::from_strided_with_origin(
                data,
                origin_idx,
                Layout::strided(len, 1, stride, 0)?,
            )?,
        })
    }

    /// Number of logical elements.
    #[inline]
    pub fn len(&self) -> usize {
        self.inner.nrows()
    }

    /// Return whether there are no logical elements.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Signed distance between consecutive logical elements.
    #[inline]
    pub fn stride(&self) -> isize {
        self.inner.strides().0
    }

    /// Borrow the same elements as a shared view.
    #[inline]
    pub fn as_view(&self) -> VectorView<'_, T> {
        VectorView {
            inner: self.inner.as_view(),
        }
    }

    /// Borrow the view exclusively for a shorter lifetime.
    #[inline]
    pub fn reborrow(&mut self) -> VectorViewMut<'_, T> {
        VectorViewMut {
            inner: self.inner.reborrow(),
        }
    }

    /// Return a mutable slice if the elements are contiguous in forward order.
    #[inline]
    pub fn as_mut_slice(&mut self) -> Option<&mut [T]> {
        self.inner.as_row_major_slice_mut()
    }

    /// Borrow an element, returning `None` if the index is outside the view.
    #[inline]
    pub fn get(&self, index: usize) -> Option<&T> {
        self.inner.get(index, 0)
    }

    /// Borrow an element mutably, returning `None` for an out-of-bounds index.
    #[inline]
    pub fn get_mut(&mut self, index: usize) -> Option<&mut T> {
        self.inner.get_mut(index, 0)
    }

    /// View the vector in reverse order.
    #[inline]
    pub fn reverse(&self) -> VectorView<'_, T> {
        self.as_view().reverse()
    }

    /// Mutably borrow the vector in reverse order.
    #[inline]
    pub fn reverse_mut(&mut self) -> VectorViewMut<'_, T> {
        self.reborrow().into_reverse()
    }

    /// Consume the view and reverse its logical order.
    #[inline]
    pub fn into_reverse(self) -> Self {
        Self {
            inner: self.inner.into_reverse_rows(),
        }
    }

    /// Borrow a half-open range of logical indices.
    ///
    /// # Errors
    ///
    /// Rejects reversed or out-of-bounds ranges.
    #[inline]
    pub fn slice(&self, range: Range<usize>) -> Result<VectorView<'_, T>, ShapeError> {
        self.as_view().slice(range)
    }

    /// Mutably borrow a half-open range of logical indices.
    ///
    /// # Errors
    ///
    /// Rejects reversed or out-of-bounds ranges.
    #[inline]
    pub fn slice_mut(&mut self, range: Range<usize>) -> Result<VectorViewMut<'_, T>, ShapeError> {
        self.reborrow().into_slice(range)
    }

    /// Consume the view and retain only the specified range.
    ///
    /// # Errors
    ///
    /// Rejects reversed or out-of-bounds ranges.
    #[inline]
    pub fn into_slice(self, range: Range<usize>) -> Result<Self, ShapeError> {
        self.into_slice_with_step(range, 1)
    }

    /// Borrow every `step`th element in a range. The step must be positive.
    ///
    /// # Errors
    ///
    /// Rejects invalid ranges, zero steps and stride overflow.
    #[inline]
    pub fn slice_with_step(
        &self,
        range: Range<usize>,
        step: usize,
    ) -> Result<VectorView<'_, T>, ShapeError> {
        self.as_view().slice_with_step(range, step)
    }

    /// Mutably borrow every `step`th element in a range using a positive step.
    ///
    /// # Errors
    ///
    /// Rejects invalid ranges, zero steps and stride overflow.
    #[inline]
    pub fn slice_with_step_mut(
        &mut self,
        range: Range<usize>,
        step: usize,
    ) -> Result<VectorViewMut<'_, T>, ShapeError> {
        self.reborrow().into_slice_with_step(range, step)
    }

    /// Consume the view and retain every `step`th element in a range using a positive step.
    ///
    /// # Errors
    ///
    /// Rejects invalid ranges, zero steps and stride overflow.
    #[inline]
    pub fn into_slice_with_step(
        self,
        range: Range<usize>,
        step: usize,
    ) -> Result<Self, ShapeError> {
        Ok(Self {
            inner: self.inner.into_slice_with_step(range, 0..1, (step, 1))?,
        })
    }

    /// Split before index `at`, allowing either half to be empty.
    ///
    /// # Errors
    ///
    /// The split must lie between zero and the vector length, inclusive.
    #[inline]
    pub fn split_at(self, at: usize) -> Result<(Self, Self), ShapeError> {
        let (left, right) = self.inner.split_at_rows(at)?;
        Ok((Self { inner: left }, Self { inner: right }))
    }

    /// Iterate over elements in logical index order.
    #[inline]
    pub fn iter(&self) -> ViewIter<'_, T> {
        self.as_view().iter()
    }

    /// Iterate mutably over elements in logical index order.
    #[inline]
    pub fn iter_mut(&mut self) -> ViewIterMut<'_, T> {
        self.as_matrix_mut().into_iter()
    }

    /// Clone `value` into every logical element.
    pub fn fill(&mut self, value: T)
    where
        T: Clone,
    {
        self.as_matrix_mut().fill(value);
    }

    /// Copy from a vector of the same length, checking the length before writing.
    ///
    /// # Errors
    ///
    /// Rejects mismatched dimensions before writing the first element.
    pub fn copy_from(&mut self, source: VectorView<'_, T>) -> Result<(), ShapeError>
    where
        T: Copy,
    {
        if self.len() != source.len() {
            return Err(ShapeError::LengthMismatch {
                expected: self.len(),
                actual: source.len(),
            });
        }

        if let Some(src) = source.as_slice()
            && let Some(dst) = self.as_mut_slice()
        {
            dst.copy_from_slice(src);
            return Ok(());
        }

        for (output, input) in self.iter_mut().zip(source.iter()) {
            *output = *input;
        }

        Ok(())
    }

    /// Apply a function to each mutable element in logical index order.
    pub fn map_in_place(&mut self, f: impl FnMut(&mut T)) {
        self.iter_mut().for_each(f);
    }
}

impl<'a, T> From<&'a [T]> for VectorView<'a, T> {
    #[inline]
    fn from(data: &'a [T]) -> Self {
        Self::from_slice(data)
    }
}

impl<'a, T> From<&'a mut [T]> for VectorViewMut<'a, T> {
    #[inline]
    fn from(data: &'a mut [T]) -> Self {
        Self::from_slice(data)
    }
}

impl<T> Index<usize> for VectorView<'_, T> {
    type Output = T;

    #[inline]
    fn index(&self, i: usize) -> &T {
        &self.inner[(i, 0)]
    }
}

impl<T> Index<usize> for VectorViewMut<'_, T> {
    type Output = T;

    #[inline]
    fn index(&self, i: usize) -> &T {
        &self.inner[(i, 0)]
    }
}

impl<T> IndexMut<usize> for VectorViewMut<'_, T> {
    #[inline]
    fn index_mut(&mut self, i: usize) -> &mut T {
        &mut self.inner[(i, 0)]
    }
}

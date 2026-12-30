//! Rank-N strided shared and exclusive tensor views.

use core::ops::{Index, IndexMut, Range};

use super::{MatrixView, MatrixViewMut};
use crate::borrow::{TensorExclusive, TensorShared};
use crate::layout::{ShapeError, TensorLayout};

/// Immutable rank-`R` strided tensor view supporting arbitrary signed strides.
#[derive(Debug)]
#[must_use]
pub struct TensorView<'a, T, const R: usize> {
    borrow: TensorShared<'a, T, R>,
}

impl<T, const R: usize> Copy for TensorView<'_, T, R> {}

impl<T, const R: usize> Clone for TensorView<'_, T, R> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

/// Exclusive rank-`R` strided tensor view with validated injectivity.
#[derive(Debug)]
#[must_use]
pub struct TensorViewMut<'a, T, const R: usize> {
    borrow: TensorExclusive<'a, T, R>,
}

impl<'a, T, const R: usize> TensorView<'a, T, R> {
    /// Borrow a C-contiguous (row-major) rank-`R` tensor from `data`.
    ///
    /// # Errors
    ///
    /// Rejects overflowing shapes or backing slices shorter than the element count.
    #[inline]
    pub fn from_contiguous(data: &'a [T], shape: [usize; R]) -> Result<Self, ShapeError> {
        let layout = TensorLayout::row_major(shape)?;
        Self::from_layout(data, layout)
    }

    /// Borrow a Fortran-contiguous (column-major) rank-`R` tensor from `data`.
    ///
    /// # Errors
    ///
    /// Rejects overflowing shapes or backing slices shorter than the element count.
    #[inline]
    pub fn from_col_major(data: &'a [T], shape: [usize; R]) -> Result<Self, ShapeError> {
        let layout = TensorLayout::col_major(shape)?;
        Self::from_layout(data, layout)
    }

    /// Borrow strided rank-`R` data starting at index `0`.
    ///
    /// # Errors
    ///
    /// Rejects out-of-bounds layouts or offset overflow.
    #[inline]
    pub fn from_strided(
        data: &'a [T],
        shape: [usize; R],
        strides: [isize; R],
    ) -> Result<Self, ShapeError> {
        let layout = TensorLayout::strided(shape, strides)?;
        Self::from_layout(data, layout)
    }

    /// Borrow data from index `0` using an explicit [`TensorLayout`].
    ///
    /// # Errors
    ///
    /// Rejects out-of-bounds layouts or offset overflow.
    #[inline]
    pub fn from_layout(data: &'a [T], layout: TensorLayout<R>) -> Result<Self, ShapeError> {
        Self::from_strided_with_origin(data, 0, layout)
    }

    /// Borrow strided data starting at `origin_idx` inside `data`.
    ///
    /// # Errors
    ///
    /// Rejects out-of-bounds layouts or offset overflow.
    #[inline]
    pub fn from_strided_with_origin(
        data: &'a [T],
        origin_idx: usize,
        layout: TensorLayout<R>,
    ) -> Result<Self, ShapeError> {
        Ok(Self {
            borrow: TensorShared::from_slice_with_origin(data, origin_idx, layout)?,
        })
    }

    /// Raw pointer to the logical origin.
    #[inline]
    pub fn as_ptr(self) -> *const T {
        self.borrow.as_ptr()
    }

    /// Layout descriptor (shape and signed strides).
    #[inline]
    pub fn layout(self) -> TensorLayout<R> {
        self.borrow.layout()
    }

    /// Extents along each axis.
    #[inline]
    pub fn shape(self) -> [usize; R] {
        self.borrow.layout().shape()
    }

    /// Signed element strides along each axis.
    #[inline]
    pub fn strides(self) -> [isize; R] {
        self.borrow.layout().strides()
    }

    /// Total number of logical elements.
    #[inline]
    pub fn len(self) -> usize {
        self.borrow.layout().len()
    }

    /// Whether any axis has extent zero.
    #[inline]
    pub fn is_empty(self) -> bool {
        self.borrow.layout().is_empty()
    }

    /// Whether the view is tightly packed in forward C-contiguous order.
    #[inline]
    pub fn is_contiguous(self) -> bool {
        self.borrow.layout().is_contiguous()
    }

    /// Expose contiguous C-order elements as a slice if contiguous.
    #[inline]
    pub fn as_slice(self) -> Option<&'a [T]> {
        self.borrow.as_slice()
    }

    /// Borrow an element by multi-index, returning `None` if out of bounds.
    #[inline]
    pub fn get(self, indices: [usize; R]) -> Option<&'a T> {
        self.borrow.get(indices)
    }

    /// Slice one axis with unit step.
    ///
    /// # Errors
    ///
    /// Rejects invalid axis or out-of-bounds/reversed range.
    #[inline]
    pub fn slice_axis(self, axis: usize, range: Range<usize>) -> Result<Self, ShapeError> {
        self.slice_axis_with_step(axis, range, 1)
    }

    /// Slice one axis with a positive step.
    ///
    /// # Errors
    ///
    /// Rejects invalid axis, range, zero step, or stride overflow.
    #[inline]
    pub fn slice_axis_with_step(
        self,
        axis: usize,
        range: Range<usize>,
        step: usize,
    ) -> Result<Self, ShapeError> {
        Ok(Self {
            borrow: self.borrow.slice_axis(axis, range, step)?,
        })
    }

    /// Slice all axes simultaneously with unit steps.
    ///
    /// # Errors
    ///
    /// Rejects out-of-bounds/reversed ranges or offset overflow.
    #[inline]
    pub fn slice(self, ranges: [Range<usize>; R]) -> Result<Self, ShapeError> {
        Ok(Self {
            borrow: self.borrow.slice(ranges)?,
        })
    }

    /// Permute axes in constant time without copying.
    ///
    /// # Errors
    ///
    /// Rejects invalid or duplicate axis indices.
    #[inline]
    pub fn permute(self, axes: [usize; R]) -> Result<Self, ShapeError> {
        Ok(Self {
            borrow: self.borrow.permute(axes)?,
        })
    }

    /// Reverse one axis in constant time.
    ///
    /// # Errors
    ///
    /// Rejects `axis >= R`.
    #[inline]
    pub fn reverse_axis(self, axis: usize) -> Result<Self, ShapeError> {
        Ok(Self {
            borrow: self.borrow.reverse_axis(axis)?,
        })
    }

    /// Split along `axis` at `at`.
    ///
    /// # Errors
    ///
    /// Rejects `axis >= R` or `at > self.shape()[axis]`.
    #[inline]
    pub fn split_axis(self, axis: usize, at: usize) -> Result<(Self, Self), ShapeError> {
        let (left, right) = self.borrow.split_axis(axis, at)?;
        Ok((Self { borrow: left }, Self { borrow: right }))
    }
}

impl<'a, T> TensorView<'a, T, 2> {
    /// Zero-copy conversion from a rank-2 tensor view to a 2D [`MatrixView`].
    #[inline]
    pub fn as_matrix(self) -> MatrixView<'a, T> {
        MatrixView::from_borrow(self.borrow.as_matrix_borrow())
    }
}

impl<'a, T> TensorView<'a, T, 3> {
    /// Extract slice `index` along axis 0 as a 2D [`MatrixView`].
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::IndexOutOfBounds`] if `index >= self.shape()[0]`.
    #[inline]
    pub fn submatrix(self, index: usize) -> Result<MatrixView<'a, T>, ShapeError> {
        Ok(MatrixView::from_borrow(self.borrow.submatrix(index)?))
    }
}

impl<T, const R: usize> Index<[usize; R]> for TensorView<'_, T, R> {
    type Output = T;

    #[inline]
    fn index(&self, indices: [usize; R]) -> &T {
        match self.get(indices) {
            Some(val) => val,
            None => panic!("tensor index out of bounds"),
        }
    }
}

impl<'a, T, const R: usize> TensorViewMut<'a, T, R> {
    /// Mutably borrow a C-contiguous (row-major) rank-`R` tensor from `data`.
    ///
    /// # Errors
    ///
    /// Rejects overflowing shapes or short backing slices.
    #[inline]
    pub fn from_contiguous(data: &'a mut [T], shape: [usize; R]) -> Result<Self, ShapeError> {
        let layout = TensorLayout::row_major(shape)?;
        Self::from_layout(data, layout)
    }

    /// Mutably borrow a Fortran-contiguous (column-major) rank-`R` tensor from `data`.
    ///
    /// # Errors
    ///
    /// Rejects overflowing shapes or short backing slices.
    #[inline]
    pub fn from_col_major(data: &'a mut [T], shape: [usize; R]) -> Result<Self, ShapeError> {
        let layout = TensorLayout::col_major(shape)?;
        Self::from_layout(data, layout)
    }

    /// Mutably borrow strided rank-`R` data starting at index `0`; rejects aliasing layouts.
    ///
    /// # Errors
    ///
    /// Rejects out-of-bounds layouts, overflow, or aliasing strides.
    #[inline]
    pub fn from_strided(
        data: &'a mut [T],
        shape: [usize; R],
        strides: [isize; R],
    ) -> Result<Self, ShapeError> {
        let layout = TensorLayout::strided(shape, strides)?;
        Self::from_layout(data, layout)
    }

    /// Mutably borrow data from index `0` using an explicit [`TensorLayout`].
    ///
    /// # Errors
    ///
    /// Rejects out-of-bounds layouts, overflow, or aliasing strides.
    #[inline]
    pub fn from_layout(data: &'a mut [T], layout: TensorLayout<R>) -> Result<Self, ShapeError> {
        Self::from_strided_with_origin(data, 0, layout)
    }

    /// Mutably borrow strided data starting at `origin_idx`; validates bounds and injectivity.
    ///
    /// # Errors
    ///
    /// Rejects out-of-bounds layouts, overflow, or aliasing strides.
    #[inline]
    pub fn from_strided_with_origin(
        data: &'a mut [T],
        origin_idx: usize,
        layout: TensorLayout<R>,
    ) -> Result<Self, ShapeError> {
        Ok(Self {
            borrow: TensorExclusive::from_slice_with_origin(data, origin_idx, layout)?,
        })
    }

    /// Raw pointer to the logical origin.
    #[inline]
    pub fn as_ptr(&self) -> *const T {
        self.borrow.as_ptr()
    }

    /// Mutable raw pointer to the logical origin.
    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.borrow.as_mut_ptr()
    }

    /// Layout descriptor (shape and signed strides).
    #[inline]
    pub fn layout(&self) -> TensorLayout<R> {
        self.borrow.layout()
    }

    /// Extents along each axis.
    #[inline]
    pub fn shape(&self) -> [usize; R] {
        self.borrow.layout().shape()
    }

    /// Signed element strides along each axis.
    #[inline]
    pub fn strides(&self) -> [isize; R] {
        self.borrow.layout().strides()
    }

    /// Total number of logical elements.
    #[inline]
    pub fn len(&self) -> usize {
        self.borrow.layout().len()
    }

    /// Whether any axis has extent zero.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.borrow.layout().is_empty()
    }

    /// Whether the view is tightly packed in forward C-contiguous order.
    #[inline]
    pub fn is_contiguous(&self) -> bool {
        self.borrow.layout().is_contiguous()
    }

    /// Borrow as a shared [`TensorView`].
    #[inline]
    pub fn as_view(&self) -> TensorView<'_, T, R> {
        TensorView {
            borrow: self.borrow.shared(),
        }
    }

    /// Reborrow mutably with a shorter lifetime.
    #[inline]
    pub fn reborrow(&mut self) -> TensorViewMut<'_, T, R> {
        TensorViewMut {
            borrow: self.borrow.reborrow(),
        }
    }

    /// Expose contiguous C-order elements as a shared slice if contiguous.
    #[inline]
    pub fn as_slice(&self) -> Option<&[T]> {
        self.as_view().as_slice()
    }

    /// Expose contiguous C-order elements as a mutable slice if contiguous.
    #[inline]
    pub fn as_mut_slice(&mut self) -> Option<&mut [T]> {
        self.borrow.as_mut_slice()
    }

    /// Borrow an element by multi-index, returning `None` if out of bounds.
    #[inline]
    pub fn get(&self, indices: [usize; R]) -> Option<&T> {
        self.borrow.shared().get(indices)
    }

    /// Mutably borrow an element by multi-index, returning `None` if out of bounds.
    #[inline]
    pub fn get_mut(&mut self, indices: [usize; R]) -> Option<&mut T> {
        self.borrow.get_mut(indices)
    }

    /// Mutably slice one axis with unit step.
    ///
    /// # Errors
    ///
    /// Rejects invalid axis or out-of-bounds/reversed range.
    #[inline]
    pub fn slice_axis_mut(
        &mut self,
        axis: usize,
        range: Range<usize>,
    ) -> Result<TensorViewMut<'_, T, R>, ShapeError> {
        self.reborrow().into_slice_axis(axis, range)
    }

    /// Consume the view and slice one axis with unit step.
    ///
    /// # Errors
    ///
    /// Rejects invalid axis or out-of-bounds/reversed range.
    #[inline]
    pub fn into_slice_axis(self, axis: usize, range: Range<usize>) -> Result<Self, ShapeError> {
        self.into_slice_axis_with_step(axis, range, 1)
    }

    /// Consume the view and slice one axis with a positive step.
    ///
    /// # Errors
    ///
    /// Rejects invalid axis, range, zero step, or stride overflow.
    #[inline]
    pub fn into_slice_axis_with_step(
        self,
        axis: usize,
        range: Range<usize>,
        step: usize,
    ) -> Result<Self, ShapeError> {
        Ok(Self {
            borrow: self.borrow.slice_axis(axis, range, step)?,
        })
    }

    /// Mutably slice all axes with unit steps.
    ///
    /// # Errors
    ///
    /// Rejects out-of-bounds/reversed ranges or offset overflow.
    #[inline]
    pub fn slice_mut(
        &mut self,
        ranges: [Range<usize>; R],
    ) -> Result<TensorViewMut<'_, T, R>, ShapeError> {
        self.reborrow().into_slice(ranges)
    }

    /// Consume the view and slice all axes with unit steps.
    ///
    /// # Errors
    ///
    /// Rejects out-of-bounds/reversed ranges or offset overflow.
    #[inline]
    pub fn into_slice(self, ranges: [Range<usize>; R]) -> Result<Self, ShapeError> {
        Ok(Self {
            borrow: self.borrow.slice(ranges)?,
        })
    }

    /// Consume the view and permute axes.
    ///
    /// # Errors
    ///
    /// Rejects invalid or duplicate axis indices.
    #[inline]
    pub fn into_permute(self, axes: [usize; R]) -> Result<Self, ShapeError> {
        Ok(Self {
            borrow: self.borrow.permute(axes)?,
        })
    }

    /// Consume the view and reverse one axis.
    ///
    /// # Errors
    ///
    /// Rejects `axis >= R`.
    #[inline]
    pub fn into_reverse_axis(self, axis: usize) -> Result<Self, ShapeError> {
        Ok(Self {
            borrow: self.borrow.reverse_axis(axis)?,
        })
    }

    /// Split into two disjoint mutable tensors along `axis` at `at`.
    ///
    /// # Errors
    ///
    /// Rejects `axis >= R` or `at > self.shape()[axis]`.
    #[inline]
    pub fn split_axis(self, axis: usize, at: usize) -> Result<(Self, Self), ShapeError> {
        let (left, right) = self.borrow.split_axis(axis, at)?;
        Ok((Self { borrow: left }, Self { borrow: right }))
    }

    /// Fill every logical element with `value`, taking a contiguous slice fast path when possible.
    pub fn fill(&mut self, value: T)
    where
        T: Clone,
    {
        if let Some(slice) = self.as_mut_slice() {
            slice.fill(value);
            return;
        }

        if self.is_empty() {
            return;
        }

        let shape = self.shape();
        let mut idx = [0usize; R];

        loop {
            if let Some(slot) = self.get_mut(idx) {
                slot.clone_from(&value);
            }

            if !advance_index(&mut idx, &shape) {
                break;
            }
        }
    }

    /// Copy from another rank-`R` tensor of identical shape.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::LengthMismatch`] if shapes do not match.
    pub fn copy_from(&mut self, source: TensorView<'_, T, R>) -> Result<(), ShapeError>
    where
        T: Copy,
    {
        if self.shape() != source.shape() {
            return Err(ShapeError::LengthMismatch {
                expected: self.len(),
                actual: source.len(),
            });
        }

        if self.is_empty() {
            return Ok(());
        }

        if let Some(src) = source.as_slice()
            && let Some(dst) = self.as_mut_slice()
        {
            dst.copy_from_slice(src);
            return Ok(());
        }

        let shape = self.shape();
        let mut idx = [0usize; R];

        loop {
            if let (Some(dst), Some(&val)) = (self.get_mut(idx), source.get(idx)) {
                *dst = val;
            }

            if !advance_index(&mut idx, &shape) {
                break;
            }
        }

        Ok(())
    }
}

impl<'a, T> TensorViewMut<'a, T, 2> {
    /// Consume a rank-2 mutable tensor view as a 2D [`MatrixViewMut`].
    #[inline]
    pub fn into_matrix(self) -> MatrixViewMut<'a, T> {
        MatrixViewMut::from_borrow(self.borrow.into_matrix_borrow())
    }
}

impl<'a, T> TensorViewMut<'a, T, 3> {
    /// Mutably borrow slice `index` along axis 0 as a 2D [`MatrixViewMut`].
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::IndexOutOfBounds`] if `index >= self.shape()[0]`.
    #[inline]
    pub fn submatrix_mut(&mut self, index: usize) -> Result<MatrixViewMut<'_, T>, ShapeError> {
        self.reborrow().into_submatrix(index)
    }

    /// Consume the view and retain exclusive access to slice `index` along axis 0 as a 2D [`MatrixViewMut`].
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::IndexOutOfBounds`] if `index >= self.shape()[0]`.
    #[inline]
    pub fn into_submatrix(self, index: usize) -> Result<MatrixViewMut<'a, T>, ShapeError> {
        Ok(MatrixViewMut::from_borrow(
            self.borrow.into_submatrix(index)?,
        ))
    }
}

impl<T, const R: usize> Index<[usize; R]> for TensorViewMut<'_, T, R> {
    type Output = T;

    #[inline]
    fn index(&self, indices: [usize; R]) -> &T {
        match self.get(indices) {
            Some(val) => val,
            None => panic!("tensor index out of bounds"),
        }
    }
}

impl<T, const R: usize> IndexMut<[usize; R]> for TensorViewMut<'_, T, R> {
    #[inline]
    fn index_mut(&mut self, indices: [usize; R]) -> &mut T {
        match self.get_mut(indices) {
            Some(val) => val,
            None => panic!("tensor index out of bounds"),
        }
    }
}

#[inline]
fn advance_index<const R: usize>(idx: &mut [usize; R], shape: &[usize; R]) -> bool {
    for axis in (0..R).rev() {
        idx[axis] += 1;

        if idx[axis] < shape[axis] {
            return true;
        }

        idx[axis] = 0;
    }

    false
}

//! Checked raw-pointer borrow primitives for rank-N tensors.
//!
//! Shares the exact soundness invariants of `borrow.rs`:
//! - All reachable logical cells lie within one live allocation for `'a`.
//! - Signed offset spans are validated against `(origin_idx, len)`.
//! - Exclusive borrows validate injectivity before construction; splits partition
//!   logical coordinates so siblings never alias.
#![deny(unsafe_op_in_unsafe_fn)]

use core::marker::PhantomData;
use core::ops::Range;
use core::ptr::NonNull;
use core::slice;

use super::{Exclusive, Shared};
use crate::layout::{Layout, ShapeError, TensorLayout};

#[derive(Debug)]
pub(crate) struct TensorShared<'a, T, const R: usize> {
    ptr: NonNull<T>,
    layout: TensorLayout<R>,
    marker: PhantomData<&'a T>,
}

impl<T, const R: usize> Copy for TensorShared<'_, T, R> {}

impl<T, const R: usize> Clone for TensorShared<'_, T, R> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

#[derive(Debug)]
pub(crate) struct TensorExclusive<'a, T, const R: usize> {
    ptr: NonNull<T>,
    layout: TensorLayout<R>,
    marker: PhantomData<&'a mut T>,
}

// SAFETY: TensorShared exposes only shared element references; mirrors `&'a [T]`.
unsafe impl<T: Sync, const R: usize> Send for TensorShared<'_, T, R> {}
unsafe impl<T: Sync, const R: usize> Sync for TensorShared<'_, T, R> {}

// SAFETY: TensorExclusive owns disjoint reachable cells and mutates only through `&mut self`.
unsafe impl<T: Send, const R: usize> Send for TensorExclusive<'_, T, R> {}
unsafe impl<T: Sync, const R: usize> Sync for TensorExclusive<'_, T, R> {}

macro_rules! tensor_transforms {
    () => {
        #[inline]
        pub(crate) fn slice_axis(
            self,
            axis: usize,
            range: Range<usize>,
            step: usize,
        ) -> Result<Self, ShapeError> {
            let (shift, layout) = self.layout.slice_axis(axis, range, step)?;

            // SAFETY: consumes self, retaining only a validated logical subset.
            Ok(unsafe { self.part(shift, layout) })
        }

        #[inline]
        pub(crate) fn slice(self, ranges: [Range<usize>; R]) -> Result<Self, ShapeError> {
            let (shift, layout) = self.layout.slice(ranges)?;

            // SAFETY: consumes self, retaining only a validated logical subset.
            Ok(unsafe { self.part(shift, layout) })
        }

        #[inline]
        pub(crate) fn permute(self, axes: [usize; R]) -> Result<Self, ShapeError> {
            let layout = self.layout.permute(axes)?;

            Ok(Self { layout, ..self })
        }

        #[inline]
        pub(crate) fn reverse_axis(self, axis: usize) -> Result<Self, ShapeError> {
            let (shift, layout) = self.layout.reverse_axis(axis)?;

            // SAFETY: consumes self; reversing an axis is a bijection on logical cells.
            Ok(unsafe { self.part(shift, layout) })
        }

        #[inline]
        pub(crate) fn split_axis(self, axis: usize, at: usize) -> Result<(Self, Self), ShapeError> {
            let [(a, left), (b, right)] = self.layout.split_axis(axis, at)?;

            // SAFETY: consumes the parent; partitioning `axis` yields disjoint logical sets.
            Ok(unsafe { (self.part(a, left), self.part(b, right)) })
        }

        #[inline]
        unsafe fn part(&self, offset: isize, layout: TensorLayout<R>) -> Self {
            let ptr = if layout.is_empty() {
                self.ptr
            } else {
                // SAFETY: caller guarantees `offset` stays within the original allocation.
                unsafe { self.ptr.offset(offset) }
            };

            Self {
                ptr,
                layout,
                marker: PhantomData,
            }
        }
    };
}

impl<'a, T, const R: usize> TensorShared<'a, T, R> {
    #[inline]
    pub(crate) fn from_slice_with_origin(
        data: &'a [T],
        origin_idx: usize,
        layout: TensorLayout<R>,
    ) -> Result<Self, ShapeError> {
        layout.validate_with_origin(origin_idx, data.len(), false)?;

        // SAFETY: `validate_with_origin` guarantees `origin_idx <= data.len()`.
        let ptr = unsafe { NonNull::from(data).cast::<T>().add(origin_idx) };

        Ok(Self {
            ptr,
            layout,
            marker: PhantomData,
        })
    }

    #[inline]
    pub(crate) fn as_ptr(self) -> *const T {
        self.ptr.as_ptr().cast_const()
    }

    #[inline]
    pub(crate) fn layout(self) -> TensorLayout<R> {
        self.layout
    }

    #[inline]
    pub(crate) fn get(self, indices: [usize; R]) -> Option<&'a T> {
        let offset = self.layout.index(indices).ok()?;

        // SAFETY: validated layout bounds keep `offset` strictly inside the allocation.
        Some(unsafe { &*self.ptr.as_ptr().offset(offset) })
    }

    #[inline]
    pub(crate) fn as_slice(self) -> Option<&'a [T]> {
        if self.layout.is_empty() {
            return Some(&[]);
        }

        self.layout.is_contiguous().then(|| {
            // SAFETY: non-empty contiguous C-order layout covers `layout.len()` consecutive items.
            unsafe { slice::from_raw_parts(self.ptr.as_ptr(), self.layout.len()) }
        })
    }

    tensor_transforms!();
}

impl<'a, T> TensorShared<'a, T, 3> {
    /// Extract batch slice `b` as a 2D [`Shared`] matrix borrow.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::IndexOutOfBounds`] when `b >= shape[0]`.
    #[inline]
    pub(crate) fn submatrix(self, b: usize) -> Result<Shared<'a, T>, ShapeError> {
        let shape = self.layout.shape();
        let strides = self.layout.strides();

        if b >= shape[0] {
            return Err(ShapeError::IndexOutOfBounds {
                axis: 0,
                index: b,
                len: shape[0],
            });
        }

        let mat_layout = Layout::strided(shape[1], shape[2], strides[1], strides[2])?;

        if mat_layout.is_empty() {
            // SAFETY: empty layout never dereferences `ptr`.
            return Ok(unsafe { Shared::from_raw(self.ptr.as_ptr(), mat_layout) });
        }

        let shift = (b as isize) * strides[0];

        // SAFETY: `b < shape[0]` and `mat_layout` is a validated subset of `self`.
        let ptr = unsafe { self.ptr.as_ptr().offset(shift) };

        // SAFETY: every reachable cell in `(b, r, c)` is valid and live for `'a`.
        Ok(unsafe { Shared::from_raw(ptr, mat_layout) })
    }
}

impl<'a, T> TensorShared<'a, T, 2> {
    /// Convert a rank-2 tensor borrow into a 2D [`Shared`] matrix borrow.
    #[inline]
    pub(crate) fn as_matrix_borrow(self) -> Shared<'a, T> {
        let shape = self.layout.shape();
        let strides = self.layout.strides();
        let mat_layout = match Layout::strided(shape[0], shape[1], strides[0], strides[1]) {
            Ok(l) => l,
            Err(_) => Layout::EMPTY,
        };

        // SAFETY: rank-2 tensor bounds and origin were already validated identically.
        unsafe { Shared::from_raw(self.ptr.as_ptr(), mat_layout) }
    }
}

impl<'a, T, const R: usize> TensorExclusive<'a, T, R> {
    #[inline]
    pub(crate) fn from_slice_with_origin(
        data: &'a mut [T],
        origin_idx: usize,
        layout: TensorLayout<R>,
    ) -> Result<Self, ShapeError> {
        layout.validate_with_origin(origin_idx, data.len(), true)?;

        // SAFETY: `validate_with_origin` guarantees `origin_idx <= data.len()` and injectivity.
        let ptr = unsafe { NonNull::from(data).cast::<T>().add(origin_idx) };

        Ok(Self {
            ptr,
            layout,
            marker: PhantomData,
        })
    }

    #[inline]
    pub(crate) fn as_ptr(&self) -> *const T {
        self.ptr.as_ptr().cast_const()
    }

    #[inline]
    pub(crate) fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr.as_ptr()
    }

    #[inline]
    pub(crate) fn layout(&self) -> TensorLayout<R> {
        self.layout
    }

    #[inline]
    pub(crate) fn shared(&self) -> TensorShared<'_, T, R> {
        TensorShared {
            ptr: self.ptr,
            layout: self.layout,
            marker: PhantomData,
        }
    }

    #[inline]
    pub(crate) fn reborrow(&mut self) -> TensorExclusive<'_, T, R> {
        TensorExclusive {
            ptr: self.ptr,
            layout: self.layout,
            marker: PhantomData,
        }
    }

    #[inline]
    pub(crate) fn get_mut(&mut self, indices: [usize; R]) -> Option<&mut T> {
        let offset = self.layout.index(indices).ok()?;

        // SAFETY: exclusive layout is injective and within validated bounds.
        Some(unsafe { &mut *self.ptr.as_ptr().offset(offset) })
    }

    #[inline]
    pub(crate) fn as_mut_slice(&mut self) -> Option<&mut [T]> {
        self.reborrow().into_mut_slice()
    }

    #[inline]
    pub(crate) fn into_mut_slice(self) -> Option<&'a mut [T]> {
        if self.layout.is_empty() {
            return Some(&mut []);
        }

        self.layout.is_contiguous().then(|| {
            // SAFETY: non-empty contiguous C-order layout is exclusively borrowed for `'a`.
            unsafe { slice::from_raw_parts_mut(self.ptr.as_ptr(), self.layout.len()) }
        })
    }

    tensor_transforms!();
}

impl<'a, T> TensorExclusive<'a, T, 3> {
    /// Consume `self` and retain exclusive access to batch matrix `b`.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::IndexOutOfBounds`] when `b >= shape[0]`.
    #[inline]
    pub(crate) fn into_submatrix(self, b: usize) -> Result<Exclusive<'a, T>, ShapeError> {
        let shape = self.layout.shape();
        let strides = self.layout.strides();

        if b >= shape[0] {
            return Err(ShapeError::IndexOutOfBounds {
                axis: 0,
                index: b,
                len: shape[0],
            });
        }

        let mat_layout = Layout::strided(shape[1], shape[2], strides[1], strides[2])?;

        if mat_layout.is_empty() {
            // SAFETY: empty layout never dereferences `ptr`.
            return Ok(unsafe { Exclusive::from_raw(self.ptr.as_ptr(), mat_layout) });
        }

        let shift = (b as isize) * strides[0];

        // SAFETY: `b < shape[0]` and `mat_layout` is a validated injective subset of `self`.
        let ptr = unsafe { self.ptr.as_ptr().offset(shift) };

        // SAFETY: consumes `self`, transferring exclusive ownership of matrix `b` for `'a`.
        Ok(unsafe { Exclusive::from_raw(ptr, mat_layout) })
    }
}

impl<'a, T> TensorExclusive<'a, T, 2> {
    /// Consume a rank-2 exclusive tensor borrow as an exclusive 2D matrix borrow.
    #[inline]
    pub(crate) fn into_matrix_borrow(self) -> Exclusive<'a, T> {
        let shape = self.layout.shape();
        let strides = self.layout.strides();
        let mat_layout = match Layout::strided(shape[0], shape[1], strides[0], strides[1]) {
            Ok(l) => l,
            Err(_) => Layout::EMPTY,
        };

        // SAFETY: rank-2 exclusive tensor is validated injective and in bounds for `'a`.
        unsafe { Exclusive::from_raw(self.ptr.as_ptr(), mat_layout) }
    }
}

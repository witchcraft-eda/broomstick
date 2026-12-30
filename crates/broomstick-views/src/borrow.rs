//! The sole unsafe boundary for strided matrix/vector views.
//!
//! Invariants:
//! - Every reachable logical cell `(r, c)` lies inside a single live backing allocation for `'a`.
//! - Signed stride offsets `(min_offset, max_offset)` are validated against `(origin_idx, len)`
//!   so `ptr.offset(r * rs + c * cs)` never overflows `isize` and stays in bounds.
//! - Exclusive layouts are injective (`rs.unsigned_abs()`, `cs.unsigned_abs()` GCD check).
//! - Transformations (`slice`, `transpose`, `reverse_rows`, `reverse_cols`) select subsets or
//!   bijections of logical cells; splits partition logical coordinates, never bounding spans.
//! - No reference is ever formed to a stride hole, padding slot, or sibling cell.
#![deny(unsafe_op_in_unsafe_fn)]

mod iter;
mod raw;
mod tensor;

use core::{marker::PhantomData, ops::Range, ptr::NonNull};

use super::layout::{Layout, ShapeError};
pub(crate) use iter::{Elements, ElementsMut};
pub(crate) use tensor::{TensorExclusive, TensorShared};

#[derive(Debug)]
pub(crate) struct Shared<'a, T> {
    ptr: NonNull<T>,
    layout: Layout,
    marker: PhantomData<&'a T>,
}

impl<T> Copy for Shared<'_, T> {}

impl<T> Clone for Shared<'_, T> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

#[derive(Debug)]
pub(crate) struct Exclusive<'a, T> {
    ptr: NonNull<T>,
    layout: Layout,
    marker: PhantomData<&'a mut T>,
}

// SAFETY: Shared handles expose only shared element references;
// Send/Sync bounds mirror Rust's `&'a [T]`.
unsafe impl<T: Sync> Send for Shared<'_, T> {}
unsafe impl<T: Sync> Sync for Shared<'_, T> {}

// SAFETY: Exclusive handles own disjoint reachable elements and mutate only
// through `&mut self`; Send/Sync bounds mirror Rust's `&'a mut [T]`.
unsafe impl<T: Send> Send for Exclusive<'_, T> {}
unsafe impl<T: Sync> Sync for Exclusive<'_, T> {}

// These transformations consume a checked borrow and select logical cells.
// The same disjointness argument covers both shared and exclusive handles.
macro_rules! transformations {
    () => {
        #[inline]
        pub(crate) fn transpose(self) -> Self {
            Self {
                layout: self.layout.transpose(),
                ..self
            }
        }

        /// The diagonal is a subset with the same logical origin.
        pub(crate) fn diagonal(self) -> Self {
            Self {
                layout: self.layout.diagonal(),
                ..self
            }
        }

        #[inline]
        pub(crate) fn reverse_rows(self) -> Self {
            let (shift, layout) = self.layout.reverse_rows();

            // SAFETY: consumes self; reversing rows is a bijection on logical cells.
            unsafe { self.part(shift, layout) }
        }

        #[inline]
        pub(crate) fn reverse_cols(self) -> Self {
            let (shift, layout) = self.layout.reverse_cols();

            // SAFETY: consumes self; reversing columns is a bijection on logical cells.
            unsafe { self.part(shift, layout) }
        }

        pub(crate) fn slice(
            self,
            rows: Range<usize>,
            cols: Range<usize>,
            steps: (usize, usize),
        ) -> Result<Self, ShapeError> {
            let (offset, layout) = self.layout.slice(rows, cols, steps)?;

            // SAFETY: consumes self, retaining only a validated logical subset.
            Ok(unsafe { self.part(offset, layout) })
        }

        pub(crate) fn split(self, axis: usize, at: usize) -> Result<(Self, Self), ShapeError> {
            let [(a, left), (b, right)] = self.layout.split(axis, at)?;

            // SAFETY: consumes the injective parent; partitioning one axis yields
            // disjoint reachable logical cells even when bounding spans overlap.
            Ok(unsafe { (self.part(a, left), self.part(b, right)) })
        }

        /// Caller must consume the parent or prove disjointness with all other handles
        /// created from it; `(offset, layout)` must be a validated subset.
        #[inline]
        unsafe fn part(&self, offset: isize, layout: Layout) -> Self {
            let ptr = if layout.is_empty() {
                self.ptr
            } else {
                // SAFETY: caller guarantees offset is a valid in-bounds logical shift.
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

impl<'a, T> Shared<'a, T> {
    #[inline]
    pub(crate) fn from_contiguous(
        data: &'a [T],
        rows: usize,
        cols: usize,
    ) -> Result<Self, ShapeError> {
        let layout = Layout::for_contiguous(rows, cols, data.len())?;

        Ok(Self {
            ptr: NonNull::from(data).cast(),
            layout,
            marker: PhantomData,
        })
    }

    #[inline]
    pub(crate) fn from_slice(data: &'a [T], layout: Layout) -> Result<Self, ShapeError> {
        Self::from_slice_with_origin(data, 0, layout)
    }

    #[inline]
    pub(crate) fn from_slice_with_origin(
        data: &'a [T],
        origin_idx: usize,
        layout: Layout,
    ) -> Result<Self, ShapeError> {
        layout.validate_with_origin(origin_idx, data.len(), false)?;

        // SAFETY: validate_with_origin guarantees origin_idx <= data.len()
        // (and origin_idx < data.len() whenever non-empty).
        let ptr = unsafe { NonNull::from(data).cast::<T>().add(origin_idx) };

        Ok(Self {
            ptr,
            layout,
            marker: PhantomData,
        })
    }

    /// # Safety
    /// The caller must uphold the full contract of `MatrixView::from_raw`.
    #[inline]
    pub(crate) unsafe fn from_raw(ptr: *const T, layout: Layout) -> Self {
        let ptr = if layout.is_empty() {
            NonNull::new(ptr.cast_mut()).unwrap_or_else(NonNull::dangling)
        } else {
            NonNull::new(ptr.cast_mut()).expect("non-empty view requires non-null pointer")
        };

        Self {
            ptr,
            layout,
            marker: PhantomData,
        }
    }

    /// # Safety
    /// The caller must uphold the full contract of `MatrixView::cast`.
    #[inline]
    pub(crate) unsafe fn cast<U>(self) -> Shared<'a, U> {
        debug_assert_eq!(core::mem::size_of::<T>(), core::mem::size_of::<U>());
        debug_assert_eq!(core::mem::align_of::<T>(), core::mem::align_of::<U>());

        Shared {
            ptr: self.ptr.cast::<U>(),
            layout: self.layout,
            marker: PhantomData,
        }
    }

    #[inline]
    pub(crate) fn as_ptr(self) -> *const T {
        self.ptr.as_ptr().cast_const()
    }

    #[inline]
    pub(crate) fn layout(self) -> Layout {
        self.layout
    }

    #[inline]
    pub(crate) fn get(self, r: usize, c: usize) -> Option<&'a T> {
        let offset = self.layout.index(r, c).ok()?;

        // SAFETY: validated layout bounds ensure offset stays inside the allocation.
        Some(unsafe { &*self.ptr.as_ptr().offset(offset) })
    }

    #[inline]
    pub(crate) fn as_slice(self) -> Option<&'a [T]> {
        if self.layout.is_empty() {
            return Some(&[]);
        }

        self.layout.contiguous().then(|| {
            // SAFETY: non-empty contiguous layout has non-negative unit strides and no holes
            // or sibling cells; ptr is non-null, aligned, and live for `'a`.
            unsafe { core::slice::from_raw_parts(self.ptr.as_ptr(), self.layout.len()) }
        })
    }

    transformations!();
}

impl<'a, T> Exclusive<'a, T> {
    #[inline]
    pub(crate) fn from_contiguous(
        data: &'a mut [T],
        rows: usize,
        cols: usize,
    ) -> Result<Self, ShapeError> {
        let layout = Layout::for_contiguous(rows, cols, data.len())?;

        Ok(Self {
            ptr: NonNull::from(data).cast(),
            layout,
            marker: PhantomData,
        })
    }

    #[inline]
    pub(crate) fn from_slice(data: &'a mut [T], layout: Layout) -> Result<Self, ShapeError> {
        Self::from_slice_with_origin(data, 0, layout)
    }

    #[inline]
    pub(crate) fn from_slice_with_origin(
        data: &'a mut [T],
        origin_idx: usize,
        layout: Layout,
    ) -> Result<Self, ShapeError> {
        layout.validate_with_origin(origin_idx, data.len(), true)?;

        // SAFETY: validate_with_origin guarantees origin_idx <= data.len()
        // and injectivity of all reachable logical cells.
        let ptr = unsafe { NonNull::from(data).cast::<T>().add(origin_idx) };

        Ok(Self {
            ptr,
            layout,
            marker: PhantomData,
        })
    }

    /// # Safety
    /// The caller must uphold the full contract of `MatrixViewMut::from_raw`.
    #[inline]
    pub(crate) unsafe fn from_raw(ptr: *mut T, layout: Layout) -> Self {
        let ptr = if layout.is_empty() {
            NonNull::new(ptr).unwrap_or_else(NonNull::dangling)
        } else {
            NonNull::new(ptr).expect("non-empty view requires non-null pointer")
        };

        Self {
            ptr,
            layout,
            marker: PhantomData,
        }
    }

    /// # Safety
    /// The caller must uphold the full contract of `MatrixViewMut::cast`.
    #[inline]
    pub(crate) unsafe fn cast<U>(self) -> Exclusive<'a, U> {
        debug_assert_eq!(core::mem::size_of::<T>(), core::mem::size_of::<U>());
        debug_assert_eq!(core::mem::align_of::<T>(), core::mem::align_of::<U>());

        Exclusive {
            ptr: self.ptr.cast::<U>(),
            layout: self.layout,
            marker: PhantomData,
        }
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
    pub(crate) fn layout(&self) -> Layout {
        self.layout
    }

    #[inline]
    pub(crate) fn shared(&self) -> Shared<'_, T> {
        Shared {
            ptr: self.ptr,
            layout: self.layout,
            marker: PhantomData,
        }
    }

    #[inline]
    pub(crate) fn reborrow(&mut self) -> Exclusive<'_, T> {
        Exclusive {
            ptr: self.ptr,
            layout: self.layout,
            marker: PhantomData,
        }
    }

    #[inline]
    pub(crate) fn get_mut(&mut self, r: usize, c: usize) -> Option<&mut T> {
        let offset = self.layout.index(r, c).ok()?;

        // SAFETY: exclusive layouts are injective and split siblings are disjoint.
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

        self.layout.contiguous().then(|| {
            // SAFETY: only non-empty contiguous logical elements are borrowed, never holes
            // or sibling cells; &mut self guarantees exclusive access.
            unsafe { core::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.layout.len()) }
        })
    }

    transformations!();
}

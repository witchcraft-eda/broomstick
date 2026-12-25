//! Unsafe construction and casts for public views.

use super::{Exclusive, Shared};
use crate::layout::Layout;
use crate::view::{MatrixView, MatrixViewMut, VectorView, VectorViewMut};

impl<'a, T> MatrixView<'a, T> {
    /// Construct a shared strided view from a raw pointer and layout.
    ///
    /// # Safety
    ///
    /// For a nonempty layout, all reachable cells must be valid for shared
    /// references to `T` for `'a`. They must be initialized and aligned within
    /// one allocation, with valid signed pointer offsets. No mutation is
    /// permitted during the borrow except through [`std::cell::UnsafeCell`].
    /// An empty layout never accesses `ptr`.
    #[inline]
    pub unsafe fn from_raw(ptr: *const T, layout: Layout) -> Self {
        // SAFETY: caller upholds the full `MatrixView::from_raw` validity and aliasing contract.
        Self::from_borrow(unsafe { Shared::from_raw(ptr, layout) })
    }

    /// Zero-cost scalar cast preserving `(rs, cs)` strides.
    ///
    /// # Safety
    ///
    /// `T` and `U` must have identical size and alignment. Each cell must remain
    /// valid as both types for `'a`, including initialization, lifetimes and
    /// aliasing requirements. Shared access through either type must respect
    /// the other's interior mutability and thread safety rules. For example,
    /// casting a shared `u32` to a `Cell<u32>` would allow forbidden writes.
    #[inline]
    pub unsafe fn cast<U>(self) -> MatrixView<'a, U> {
        // SAFETY: caller upholds the `MatrixView::cast` size, alignment, and validity contract.
        MatrixView::from_borrow(unsafe { self.into_borrow().cast::<U>() })
    }
}

impl<'a, T> MatrixViewMut<'a, T> {
    /// Construct an exclusive strided view from a raw pointer and layout.
    ///
    /// # Safety
    ///
    /// For a nonempty layout, all reachable cells must be valid for exclusive
    /// references to `T` for `'a`. They must be distinct, initialized and aligned
    /// within one allocation, with valid signed pointer offsets. All accesses
    /// during the borrow must go through this view or its reborrows.
    /// An empty layout never accesses `ptr`.
    #[inline]
    pub unsafe fn from_raw(ptr: *mut T, layout: Layout) -> Self {
        // SAFETY: caller upholds the full `MatrixViewMut::from_raw` exclusivity and validity contract.
        Self::from_borrow(unsafe { Exclusive::from_raw(ptr, layout) })
    }

    /// Zero-cost mutable scalar cast preserving `(rs, cs)` strides.
    ///
    /// # Safety
    ///
    /// `T` and `U` must have identical size and alignment. Each cell must be a
    /// valid `U` and remain exclusively borrowed through this view for `'a`.
    /// All safe operations on `U`, including replacement, drop and interior
    /// mutation, must preserve the validity and ownership requirements of `T`
    /// when the original storage is used or dropped. This includes padding,
    /// reference lifetimes and thread safety.
    #[inline]
    pub unsafe fn cast<U>(self) -> MatrixViewMut<'a, U> {
        // SAFETY: caller upholds the `MatrixViewMut::cast` size, alignment, and exclusivity contract.
        MatrixViewMut::from_borrow(unsafe { self.into_borrow().cast::<U>() })
    }
}

impl<'a, T> VectorView<'a, T> {
    /// Zero-cost scalar cast preserving vector stride.
    ///
    /// # Safety
    ///
    /// Each element must satisfy [`MatrixView::cast`], including its validity,
    /// aliasing and interior mutability requirements for the entire borrow.
    #[inline]
    pub unsafe fn cast<U>(self) -> VectorView<'a, U> {
        // SAFETY: caller upholds the `MatrixView::cast` contract for every reachable vector element.
        VectorView::from_matrix_unchecked(unsafe { self.as_matrix().cast::<U>() })
    }
}

impl<'a, T> VectorViewMut<'a, T> {
    /// Zero-cost mutable scalar cast preserving vector stride.
    ///
    /// # Safety
    ///
    /// Each element must satisfy [`MatrixViewMut::cast`], including exclusive
    /// access and validity of the original storage after writes through `U`.
    #[inline]
    pub unsafe fn cast<U>(self) -> VectorViewMut<'a, U> {
        // SAFETY: caller upholds the `MatrixViewMut::cast` contract for every reachable vector element.
        VectorViewMut::from_matrix(unsafe { self.into_matrix().cast::<U>() })
    }
}

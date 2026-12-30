//! Cache-line and UMA-page aligned owned buffers for zero-gather SIMD and tiled kernels.
//!
//! Supports arbitrary validated power-of-two alignments `ALIGN >= align_of::<T>()`,
//! including `64 B` (x86-64 / Zen 5 cache lines), `128 B` (Apple Silicon cache lines),
//! `4 KiB`, and `16 KiB` (UMA page boundaries).
#![deny(unsafe_op_in_unsafe_fn)]

#[cfg(feature = "alloc")]
use alloc::alloc::{Layout as AllocLayout, alloc, alloc_zeroed, dealloc};
#[cfg(feature = "alloc")]
use core::fmt;
#[cfg(feature = "alloc")]
use core::marker::PhantomData;
#[cfg(feature = "alloc")]
use core::mem::{align_of, size_of};
#[cfg(feature = "alloc")]
use core::ops::{Deref, DerefMut, Index, IndexMut};
#[cfg(feature = "alloc")]
use core::ptr::{self, NonNull};
#[cfg(feature = "alloc")]
use core::slice;

#[cfg(feature = "alloc")]
use crate::{MatrixLayout, MatrixStorage, ShapeError};

/// Standard 64-byte cache line alignment (x86-64, Zen 5, AVX-512).
pub const CACHE_LINE_64: usize = 64;

/// Standard 128-byte cache line alignment (Apple Silicon M-series / ARM64).
pub const CACHE_LINE_128: usize = 128;

/// Standard 4 KiB virtual memory page alignment.
pub const PAGE_4K: usize = 4096;

/// Standard 16 KiB Apple Silicon / UMA page alignment.
pub const PAGE_16K: usize = 16_384;

/// Errors returned by aligned buffer allocation and resizing operations.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum AlignedAllocError {
    /// Requested alignment is not a power of two, is smaller than `align_of::<T>()`,
    /// or exceeds the allocator's maximum representable alignment.
    #[error("invalid alignment {align} bytes (must be power of two >= {min_align})")]
    InvalidAlignment {
        /// Requested byte alignment.
        align: usize,
        /// Minimum required alignment for `T`.
        min_align: usize,
    },

    /// Requested element capacity overflows byte size or `isize::MAX`.
    #[error("aligned capacity {capacity} elements overflows addressable byte layout")]
    CapacityOverflow {
        /// Requested element capacity.
        capacity: usize,
    },

    /// The global allocator returned null for the requested aligned layout.
    #[error("aligned allocation failed for {capacity} elements at {align}-byte alignment")]
    AllocationFailed {
        /// Requested element capacity.
        capacity: usize,
        /// Requested byte alignment.
        align: usize,
    },
}

mod sealed {
    pub trait Sealed {}
}

/// Marker trait for numeric element types whose all-zero byte pattern is a valid value.
///
/// Sealed so external types cannot violate soundness of [`AlignedBuf::try_zeroed`].
pub trait ZeroInit: sealed::Sealed + Copy {}

macro_rules! impl_zero_init {
    ($($t:ty),* $(,)?) => {
        $(
            impl sealed::Sealed for $t {}
            impl ZeroInit for $t {}
        )*
    };
}

impl_zero_init!(
    u8, i8, u16, i16, u32, i32, u64, i64, u128, i128, usize, isize, f32, f64
);

impl<T: ZeroInit, const N: usize> sealed::Sealed for [T; N] {}
impl<T: ZeroInit, const N: usize> ZeroInit for [T; N] {}

/// Owned contiguous buffer guaranteed to start on an `ALIGN`-byte boundary.
///
/// Works in `#![no_std] + alloc`, implements [`Deref<Target = [T]>`] and [`DerefMut`],
/// integrates directly as backing storage for [`MatrixStorage<T, AlignedBuf<T, ALIGN>>`],
/// and supports zero-allocation reuse via [`Self::clear`], [`Self::try_resize`], and
/// [`Self::try_copy_from_slice`].
#[cfg(feature = "alloc")]
pub struct AlignedBuf<T, const ALIGN: usize> {
    ptr: NonNull<T>,
    len: usize,
    cap: usize,
    _marker: PhantomData<T>,
}

/// 64-byte cache-line-aligned buffer.
#[cfg(feature = "alloc")]
pub type CacheLine64Buf<T> = AlignedBuf<T, CACHE_LINE_64>;

/// 128-byte cache-line-aligned buffer (Apple Silicon).
#[cfg(feature = "alloc")]
pub type CacheLine128Buf<T> = AlignedBuf<T, CACHE_LINE_128>;

/// 4 KiB page-aligned buffer.
#[cfg(feature = "alloc")]
pub type Page4KBuf<T> = AlignedBuf<T, PAGE_4K>;

/// 16 KiB UMA page-aligned buffer.
#[cfg(feature = "alloc")]
pub type Page16KBuf<T> = AlignedBuf<T, PAGE_16K>;

// SAFETY: AlignedBuf owns its heap allocation exclusively; Send/Sync match `Vec<T>`.
#[cfg(feature = "alloc")]
unsafe impl<T: Send, const ALIGN: usize> Send for AlignedBuf<T, ALIGN> {}
#[cfg(feature = "alloc")]
unsafe impl<T: Sync, const ALIGN: usize> Sync for AlignedBuf<T, ALIGN> {}

#[cfg(feature = "alloc")]
struct DeallocGuard {
    ptr: *mut u8,
    layout: AllocLayout,
}

#[cfg(feature = "alloc")]
impl Drop for DeallocGuard {
    fn drop(&mut self) {
        // SAFETY: `ptr` was allocated with the global allocator using `self.layout`.
        unsafe { dealloc(self.ptr, self.layout) };
    }
}

#[cfg(feature = "alloc")]
impl<T, const ALIGN: usize> AlignedBuf<T, ALIGN> {
    #[inline]
    fn check_alignment() -> Result<(), AlignedAllocError> {
        let min_align = align_of::<T>();

        if !ALIGN.is_power_of_two()
            || ALIGN < min_align
            || AllocLayout::from_size_align(0, ALIGN).is_err()
        {
            return Err(AlignedAllocError::InvalidAlignment {
                align: ALIGN,
                min_align,
            });
        }

        Ok(())
    }

    #[inline]
    fn dangling_aligned() -> Result<NonNull<T>, AlignedAllocError> {
        Self::check_alignment()?;

        NonNull::new(ptr::without_provenance_mut(ALIGN)).ok_or(
            AlignedAllocError::InvalidAlignment {
                align: ALIGN,
                min_align: align_of::<T>(),
            },
        )
    }

    #[inline]
    fn alloc_layout(capacity: usize) -> Result<AllocLayout, AlignedAllocError> {
        Self::check_alignment()?;

        let bytes = capacity
            .checked_mul(size_of::<T>())
            .ok_or(AlignedAllocError::CapacityOverflow { capacity })?;

        AllocLayout::from_size_align(bytes, ALIGN)
            .map_err(|_| AlignedAllocError::CapacityOverflow { capacity })
    }

    /// Create an empty aligned buffer without allocating.
    ///
    /// Alignment validity (`ALIGN.is_power_of_two() && ALIGN >= align_of::<T>()`)
    /// is verified at compile time.
    #[inline]
    pub const fn new() -> Self {
        const {
            assert!(
                ALIGN.is_power_of_two(),
                "AlignedBuf ALIGN must be a power of two"
            );
            assert!(
                ALIGN >= align_of::<T>(),
                "AlignedBuf ALIGN must be at least align_of::<T>()"
            );
            assert!(
                ALIGN <= (isize::MAX as usize).div_ceil(2),
                "AlignedBuf ALIGN exceeds maximum representable alignment"
            );
        }

        let ptr = match NonNull::new(ptr::without_provenance_mut(ALIGN)) {
            Some(p) => p,
            None => unreachable!(),
        };

        let cap = if size_of::<T>() == 0 { usize::MAX } else { 0 };

        Self {
            ptr,
            len: 0,
            cap,
            _marker: PhantomData,
        }
    }

    /// Allocate an empty buffer with room for at least `capacity` elements aligned to `ALIGN`.
    ///
    /// # Errors
    ///
    /// Returns [`AlignedAllocError`] if `ALIGN` is invalid, `capacity * size_of::<T>()`
    /// overflows `isize::MAX`, or the global allocator fails.
    pub fn try_with_capacity(capacity: usize) -> Result<Self, AlignedAllocError> {
        let dangling = Self::dangling_aligned()?;

        if size_of::<T>() == 0 {
            return Ok(Self {
                ptr: dangling,
                len: 0,
                cap: usize::MAX,
                _marker: PhantomData,
            });
        }

        if capacity == 0 {
            return Ok(Self {
                ptr: dangling,
                len: 0,
                cap: 0,
                _marker: PhantomData,
            });
        }

        let layout = Self::alloc_layout(capacity)?;

        // SAFETY: `layout.size() > 0` because `capacity > 0` and `size_of::<T>() > 0`.
        let raw = unsafe { alloc(layout) };

        let ptr = NonNull::new(raw.cast::<T>()).ok_or(AlignedAllocError::AllocationFailed {
            capacity,
            align: ALIGN,
        })?;

        Ok(Self {
            ptr,
            len: 0,
            cap: capacity,
            _marker: PhantomData,
        })
    }

    /// Allocate a buffer of `len` zero-initialized elements aligned to `ALIGN`.
    ///
    /// Uses `alloc_zeroed` directly for fast OS-backed zero pages on large buffers.
    ///
    /// # Errors
    ///
    /// Returns [`AlignedAllocError`] on invalid alignment, overflow, or allocation failure.
    pub fn try_zeroed(len: usize) -> Result<Self, AlignedAllocError>
    where
        T: ZeroInit,
    {
        let dangling = Self::dangling_aligned()?;

        if size_of::<T>() == 0 {
            return Ok(Self {
                ptr: dangling,
                len,
                cap: usize::MAX,
                _marker: PhantomData,
            });
        }

        if len == 0 {
            return Ok(Self {
                ptr: dangling,
                len: 0,
                cap: 0,
                _marker: PhantomData,
            });
        }

        let layout = Self::alloc_layout(len)?;

        // SAFETY: `layout.size() > 0` because `len > 0` and `size_of::<T>() > 0`.
        let raw = unsafe { alloc_zeroed(layout) };

        let ptr = NonNull::new(raw.cast::<T>()).ok_or(AlignedAllocError::AllocationFailed {
            capacity: len,
            align: ALIGN,
        })?;

        Ok(Self {
            ptr,
            len,
            cap: len,
            _marker: PhantomData,
        })
    }

    /// Allocate an aligned buffer initialized with `len` copies of `value`.
    ///
    /// # Errors
    ///
    /// Returns [`AlignedAllocError`] on invalid alignment, overflow, or allocation failure.
    pub fn try_from_elem(len: usize, value: T) -> Result<Self, AlignedAllocError>
    where
        T: Clone,
    {
        let mut buf = Self::try_with_capacity(len)?;
        buf.try_resize(len, value)?;

        Ok(buf)
    }

    /// Allocate an aligned buffer by copying `slice`.
    ///
    /// # Errors
    ///
    /// Returns [`AlignedAllocError`] on invalid alignment, overflow, or allocation failure.
    pub fn try_from_slice(slice: &[T]) -> Result<Self, AlignedAllocError>
    where
        T: Copy,
    {
        let mut buf = Self::try_with_capacity(slice.len())?;
        buf.try_copy_from_slice(slice)?;

        Ok(buf)
    }

    /// Allocate an aligned buffer populated by calling `f(index)` for `0..len`.
    ///
    /// # Errors
    ///
    /// Returns [`AlignedAllocError`] on invalid alignment, overflow, or allocation failure.
    pub fn try_from_fn(
        len: usize,
        mut f: impl FnMut(usize) -> T,
    ) -> Result<Self, AlignedAllocError> {
        let mut buf = Self::try_with_capacity(len)?;

        for i in 0..len {
            buf.try_push(f(i))?;
        }

        Ok(buf)
    }

    /// Byte alignment guaranteed for [`Self::as_ptr`].
    #[inline]
    pub const fn alignment(&self) -> usize {
        ALIGN
    }

    /// Number of initialized elements.
    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether the buffer contains zero initialized elements.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Number of elements the buffer can hold without reallocating.
    #[inline]
    pub const fn capacity(&self) -> usize {
        self.cap
    }

    /// Raw pointer to the first element (always aligned to `ALIGN`).
    #[inline]
    pub const fn as_ptr(&self) -> *const T {
        self.ptr.as_ptr().cast_const()
    }

    /// Mutable raw pointer to the first element (always aligned to `ALIGN`).
    #[inline]
    pub const fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr.as_ptr()
    }

    /// Whether the buffer pointer is currently aligned to `ALIGN` bytes (always `true`).
    #[inline]
    pub fn is_aligned(&self) -> bool {
        (self.ptr.as_ptr() as usize).is_multiple_of(ALIGN)
    }

    /// Borrow initialized elements as a slice.
    #[inline]
    pub fn as_slice(&self) -> &[T] {
        // SAFETY: `0..self.len` elements are initialized, properly aligned, and live within one allocation.
        unsafe { slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    /// Mutably borrow initialized elements as a slice.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        // SAFETY: `0..self.len` elements are initialized, properly aligned, and exclusively borrowed.
        unsafe { slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }

    /// Drop all initialized elements while retaining allocated capacity for zero-alloc reuse.
    pub fn clear(&mut self) {
        let old_len = self.len;
        self.len = 0;

        if old_len > 0 {
            let to_drop = ptr::slice_from_raw_parts_mut(self.ptr.as_ptr(), old_len);

            // SAFETY: `0..old_len` were initialized and `self.len` is already set to 0 so
            // panic unwinding cannot double-drop.
            unsafe { ptr::drop_in_place(to_drop) };
        }
    }

    /// Shorten the buffer, keeping the first `new_len` elements and retaining capacity.
    pub fn truncate(&mut self, new_len: usize) {
        if new_len >= self.len {
            return;
        }

        let remaining = self.len - new_len;
        self.len = new_len;

        // SAFETY: `new_len..old_len` were initialized and `self.len` is updated before drop.
        unsafe {
            let tail = ptr::slice_from_raw_parts_mut(self.ptr.as_ptr().add(new_len), remaining);
            ptr::drop_in_place(tail);
        }
    }

    /// Ensure capacity for at least `additional` more elements without allocating if sufficient.
    ///
    /// # Errors
    ///
    /// Returns [`AlignedAllocError`] on overflow or allocation failure, leaving existing
    /// contents untouched.
    pub fn try_reserve(&mut self, additional: usize) -> Result<(), AlignedAllocError> {
        let required =
            self.len
                .checked_add(additional)
                .ok_or(AlignedAllocError::CapacityOverflow {
                    capacity: usize::MAX,
                })?;

        if required <= self.cap {
            return Ok(());
        }

        if size_of::<T>() == 0 {
            return Ok(());
        }

        let new_cap = self.cap.saturating_mul(2).max(required);
        let new_layout = Self::alloc_layout(new_cap)?;

        // SAFETY: `new_cap >= required > self.cap >= 0` and `size_of::<T>() > 0`, so size > 0.
        let raw = unsafe { alloc(new_layout) };

        let new_ptr = NonNull::new(raw.cast::<T>()).ok_or(AlignedAllocError::AllocationFailed {
            capacity: new_cap,
            align: ALIGN,
        })?;

        if self.cap > 0 {
            if self.len > 0 {
                // SAFETY: `new_ptr` and `self.ptr` are distinct non-overlapping allocations of at least `self.len` elements.
                unsafe { ptr::copy_nonoverlapping(self.ptr.as_ptr(), new_ptr.as_ptr(), self.len) };
            }

            if let Ok(old_layout) = Self::alloc_layout(self.cap) {
                // SAFETY: `self.ptr` was allocated with `old_layout` and its contents have been moved.
                unsafe { dealloc(self.ptr.as_ptr().cast::<u8>(), old_layout) };
            }
        }

        self.ptr = new_ptr;
        self.cap = new_cap;

        Ok(())
    }

    /// Append one element, growing capacity only if full.
    ///
    /// # Errors
    ///
    /// Returns [`AlignedAllocError`] if reallocation is needed and fails.
    pub fn try_push(&mut self, value: T) -> Result<(), AlignedAllocError> {
        if self.len == self.cap {
            self.try_reserve(1)?;
        }

        // SAFETY: `self.len < self.cap`, so slot `self.len` is valid and uninitialized.
        unsafe { self.ptr.as_ptr().add(self.len).write(value) };
        self.len += 1;

        Ok(())
    }

    /// Resize the buffer to `new_len`, reusing existing capacity whenever `new_len <= capacity`.
    ///
    /// # Errors
    ///
    /// Returns [`AlignedAllocError`] if growing fails.
    pub fn try_resize(&mut self, new_len: usize, value: T) -> Result<(), AlignedAllocError>
    where
        T: Clone,
    {
        if new_len <= self.len {
            self.truncate(new_len);
            return Ok(());
        }

        let extra = new_len - self.len;
        self.try_reserve(extra)?;

        for _ in 0..extra {
            // SAFETY: `self.len < self.cap` after `try_reserve(extra)`.
            unsafe { self.ptr.as_ptr().add(self.len).write(value.clone()) };
            self.len += 1;
        }

        Ok(())
    }

    /// Resize the buffer to `new_len` using `f`, reusing existing capacity when possible.
    ///
    /// # Errors
    ///
    /// Returns [`AlignedAllocError`] if growing fails.
    pub fn try_resize_with(
        &mut self,
        new_len: usize,
        mut f: impl FnMut() -> T,
    ) -> Result<(), AlignedAllocError> {
        if new_len <= self.len {
            self.truncate(new_len);
            return Ok(());
        }

        let extra = new_len - self.len;
        self.try_reserve(extra)?;

        for _ in 0..extra {
            // SAFETY: `self.len < self.cap` after `try_reserve(extra)`.
            unsafe { self.ptr.as_ptr().add(self.len).write(f()) };
            self.len += 1;
        }

        Ok(())
    }

    /// Replace contents with a copy of `src`, performing zero heap allocations when
    /// `self.capacity() >= src.len()`.
    ///
    /// # Errors
    ///
    /// Returns [`AlignedAllocError`] if growing fails.
    pub fn try_copy_from_slice(&mut self, src: &[T]) -> Result<(), AlignedAllocError>
    where
        T: Copy,
    {
        if src.len() > self.cap {
            self.clear();
            self.try_reserve(src.len())?;
        }

        if !src.is_empty() {
            // SAFETY: `self.ptr` has capacity >= `src.len()`, `T: Copy`, and `&mut self`
            // guarantees `self.ptr` does not overlap `src`.
            unsafe { ptr::copy_nonoverlapping(src.as_ptr(), self.ptr.as_ptr(), src.len()) };
        }

        self.len = src.len();

        Ok(())
    }

    /// Append all elements from `src`, performing zero heap allocations when remaining
    /// capacity suffices.
    ///
    /// # Errors
    ///
    /// Returns [`AlignedAllocError`] if growing fails.
    pub fn try_extend_from_slice(&mut self, src: &[T]) -> Result<(), AlignedAllocError>
    where
        T: Copy,
    {
        if src.is_empty() {
            return Ok(());
        }

        self.try_reserve(src.len())?;

        // SAFETY: `self.len + src.len() <= self.cap`, `T: Copy`, and `&mut self` guarantees non-overlap.
        unsafe {
            ptr::copy_nonoverlapping(src.as_ptr(), self.ptr.as_ptr().add(self.len), src.len());
        }

        self.len += src.len();

        Ok(())
    }

    /// Wrap this aligned buffer in a checked [`MatrixStorage`].
    ///
    /// # Errors
    ///
    /// Rejects a buffer shorter than `layout.buffer_len()`.
    pub fn into_matrix_storage(
        self,
        layout: MatrixLayout,
    ) -> Result<MatrixStorage<T, Self>, ShapeError> {
        MatrixStorage::new(layout, self)
    }
}

#[cfg(feature = "alloc")]
impl<T, const ALIGN: usize> Default for AlignedBuf<T, ALIGN> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(feature = "alloc")]
impl<T, const ALIGN: usize> Drop for AlignedBuf<T, ALIGN> {
    fn drop(&mut self) {
        let cap = self.cap;
        let ptr = self.ptr.as_ptr();
        let old_len = self.len;

        self.len = 0;

        let _guard = if cap > 0 && size_of::<T>() > 0 {
            Self::alloc_layout(cap).ok().map(|layout| DeallocGuard {
                ptr: ptr.cast::<u8>(),
                layout,
            })
        } else {
            None
        };

        if old_len > 0 {
            let to_drop = ptr::slice_from_raw_parts_mut(ptr, old_len);

            // SAFETY: `0..old_len` were initialized; `_guard` guarantees deallocation even if drop panics.
            unsafe { ptr::drop_in_place(to_drop) };
        }
    }
}

#[cfg(feature = "alloc")]
impl<T, const ALIGN: usize> Deref for AlignedBuf<T, ALIGN> {
    type Target = [T];

    #[inline]
    fn deref(&self) -> &[T] {
        self.as_slice()
    }
}

#[cfg(feature = "alloc")]
impl<T, const ALIGN: usize> DerefMut for AlignedBuf<T, ALIGN> {
    #[inline]
    fn deref_mut(&mut self) -> &mut [T] {
        self.as_mut_slice()
    }
}

#[cfg(feature = "alloc")]
impl<T, const ALIGN: usize> AsRef<[T]> for AlignedBuf<T, ALIGN> {
    #[inline]
    fn as_ref(&self) -> &[T] {
        self.as_slice()
    }
}

#[cfg(feature = "alloc")]
impl<T, const ALIGN: usize> AsMut<[T]> for AlignedBuf<T, ALIGN> {
    #[inline]
    fn as_mut(&mut self) -> &mut [T] {
        self.as_mut_slice()
    }
}

#[cfg(feature = "alloc")]
impl<T, I: slice::SliceIndex<[T]>, const ALIGN: usize> Index<I> for AlignedBuf<T, ALIGN> {
    type Output = I::Output;

    #[inline]
    fn index(&self, index: I) -> &Self::Output {
        &self.as_slice()[index]
    }
}

#[cfg(feature = "alloc")]
impl<T, I: slice::SliceIndex<[T]>, const ALIGN: usize> IndexMut<I> for AlignedBuf<T, ALIGN> {
    #[inline]
    fn index_mut(&mut self, index: I) -> &mut Self::Output {
        &mut self.as_mut_slice()[index]
    }
}

#[cfg(feature = "alloc")]
impl<T: Clone, const ALIGN: usize> Clone for AlignedBuf<T, ALIGN> {
    fn clone(&self) -> Self {
        let mut out = match Self::try_with_capacity(self.len) {
            Ok(buf) => buf,
            Err(_) => {
                if let Ok(layout) = Self::alloc_layout(self.len) {
                    alloc::alloc::handle_alloc_error(layout);
                }
                Self::new()
            }
        };

        for item in self.as_slice() {
            if out.try_push(item.clone()).is_err() {
                if let Ok(layout) = Self::alloc_layout(self.len) {
                    alloc::alloc::handle_alloc_error(layout);
                }
                break;
            }
        }

        out
    }
}

#[cfg(feature = "alloc")]
impl<T: PartialEq, const ALIGN: usize> PartialEq for AlignedBuf<T, ALIGN> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

#[cfg(feature = "alloc")]
impl<T: Eq, const ALIGN: usize> Eq for AlignedBuf<T, ALIGN> {}

#[cfg(feature = "alloc")]
impl<T: fmt::Debug, const ALIGN: usize> fmt::Debug for AlignedBuf<T, ALIGN> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AlignedBuf")
            .field("align", &ALIGN)
            .field("len", &self.len)
            .field("cap", &self.cap)
            .field("data", &self.as_slice())
            .finish()
    }
}

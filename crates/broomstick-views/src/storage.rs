//! Checked physical layout for owned matrices, independent of component type.

#[cfg(feature = "alloc")]
use alloc::boxed::Box;
#[cfg(all(feature = "alloc", target_has_atomic = "ptr"))]
use alloc::sync::Arc;
#[cfg(feature = "alloc")]
use alloc::vec::Vec;
#[cfg(feature = "alloc")]
use core::marker::PhantomData;
use core::ops::Range;
#[cfg(feature = "alloc")]
use core::ops::{Deref, DerefMut, Index, IndexMut};

use crate::{Layout, LayoutError, MatrixView, MatrixViewMut, ShapeError, checked_count as count};

/// Matrix dimensions, non-negative element strides, logical origin, and required buffer size.
///
/// Dense constructors include padding after the final row/column. Strided
/// construction requires only the addressable span. Every layout is injective,
/// including when it is later used for mutable access.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MatrixLayout {
    raw: Layout,
    offset: usize,
    buffer_len: usize,
}

impl MatrixLayout {
    /// An owner with no logical elements or physical storage.
    pub const EMPTY: Self = Self {
        raw: Layout::EMPTY,
        offset: 0,
        buffer_len: 0,
    };

    /// Validate a borrowed layout for exclusive ownership with the origin at zero.
    ///
    /// # Errors
    ///
    /// Rejects negative strides, overlapping elements and an unrepresentable span.
    pub fn from_layout(raw: Layout) -> Result<Self, ShapeError> {
        if !raw.is_non_negative_strides() {
            return Err(LayoutError::NegativeOffset.into());
        }

        let buffer_len = raw.required_span()?;
        raw.validate_injective()?;

        Ok(Self {
            raw,
            buffer_len,
            offset: 0,
        })
    }

    /// The logical layout relative to the owner's offset.
    pub const fn layout(self) -> Layout {
        self.raw
    }

    /// Borrow logical entries, excluding prefixes and padding.
    ///
    /// # Errors
    ///
    /// Rejects a backing buffer shorter than the required physical length.
    pub fn view<T>(self, data: &[T]) -> Result<MatrixView<'_, T>, ShapeError> {
        self.validate(data.len())?;
        MatrixView::from_strided_with_origin(data, self.offset, self.raw)
    }

    /// Borrow the logical entries exclusively.
    ///
    /// # Errors
    ///
    /// Rejects a backing buffer shorter than the required physical length.
    pub fn view_mut<T>(self, data: &mut [T]) -> Result<MatrixViewMut<'_, T>, ShapeError> {
        self.validate(data.len())?;
        MatrixViewMut::from_strided_with_origin(data, self.offset, self.raw)
    }

    /// Row-major storage with `leading_dimension` components between row starts.
    ///
    /// # Errors
    ///
    /// Rejects a leading dimension smaller than the minor extent or one, and storage overflow.
    pub fn row_major(
        rows: usize,
        cols: usize,
        leading_dimension: usize,
    ) -> Result<Self, ShapeError> {
        Self::dense(rows, cols, leading_dimension, false)
    }

    /// Column-major storage with `leading_dimension` components between column
    /// starts, corresponding to LAPACK's LDA (at least `max(1, rows)`).
    ///
    /// # Errors
    ///
    /// Rejects a leading dimension smaller than the minor extent or one, and storage overflow.
    pub fn col_major(
        rows: usize,
        cols: usize,
        leading_dimension: usize,
    ) -> Result<Self, ShapeError> {
        Self::dense(rows, cols, leading_dimension, true)
    }

    /// Row-major storage whose leading dimension is padded up to a multiple of `align_elems`.
    ///
    /// Useful for aligning every row start to SIMD vector widths or cache-line multiples
    /// when backed by an [`crate::AlignedBuf`].
    ///
    /// # Errors
    ///
    /// Rejects `align_elems == 0`, overflowing dimensions, or overflowing padded leading dimension.
    pub fn row_major_aligned(
        rows: usize,
        cols: usize,
        align_elems: usize,
    ) -> Result<Self, ShapeError> {
        if align_elems == 0 {
            return Err(ShapeError::Layout(LayoutError::InvalidLeadingDimension {
                minimum: 1,
                actual: 0,
            }));
        }

        let min_ld = cols.max(1);
        let ld = min_ld
            .checked_next_multiple_of(align_elems)
            .ok_or(LayoutError::StrideOverflow)?;

        Self::row_major(rows, cols, ld)
    }

    /// Column-major storage whose leading dimension is padded up to a multiple of `align_elems`.
    ///
    /// # Errors
    ///
    /// Rejects `align_elems == 0`, overflowing dimensions, or overflowing padded leading dimension.
    pub fn col_major_aligned(
        rows: usize,
        cols: usize,
        align_elems: usize,
    ) -> Result<Self, ShapeError> {
        if align_elems == 0 {
            return Err(ShapeError::Layout(LayoutError::InvalidLeadingDimension {
                minimum: 1,
                actual: 0,
            }));
        }

        let min_ld = rows.max(1);
        let ld = min_ld
            .checked_next_multiple_of(align_elems)
            .ok_or(LayoutError::StrideOverflow)?;

        Self::col_major(rows, cols, ld)
    }

    /// Row-major storage whose leading dimension is padded so every row start is aligned
    /// to `align_bytes` for component type `T`.
    ///
    /// # Errors
    ///
    /// Rejects `align_bytes == 0` or overflowing dimensions/strides.
    pub fn row_major_byte_aligned<T>(
        rows: usize,
        cols: usize,
        align_bytes: usize,
    ) -> Result<Self, ShapeError> {
        let align_elems = byte_align_to_elems::<T>(align_bytes)?;
        Self::row_major_aligned(rows, cols, align_elems)
    }

    /// Column-major storage whose leading dimension is padded so every column start is aligned
    /// to `align_bytes` for component type `T`.
    ///
    /// # Errors
    ///
    /// Rejects `align_bytes == 0` or overflowing dimensions/strides.
    pub fn col_major_byte_aligned<T>(
        rows: usize,
        cols: usize,
        align_bytes: usize,
    ) -> Result<Self, ShapeError> {
        let align_elems = byte_align_to_elems::<T>(align_bytes)?;
        Self::col_major_aligned(rows, cols, align_elems)
    }

    fn dense(rows: usize, cols: usize, ld: usize, col_major: bool) -> Result<Self, ShapeError> {
        count(rows, cols)?;

        let (minor, major) = if col_major {
            (rows, cols)
        } else {
            (cols, rows)
        };

        let minimum = minor.max(1);

        if ld < minimum {
            return Err(ShapeError::Layout(LayoutError::InvalidLeadingDimension {
                minimum,
                actual: ld,
            }));
        }

        let (rs, cs) = if col_major { (1, ld) } else { (ld, 1) };
        let mut result = Self::strided(rows, cols, rs, cs)?;

        result.buffer_len = if rows == 0 || cols == 0 {
            0
        } else {
            ld.checked_mul(major).ok_or(LayoutError::StrideOverflow)?
        };

        Ok(result)
    }

    /// General nonnegative strides in components. Repeated logical elements are
    /// rejected; padding and unused backing elements are permitted.
    ///
    /// # Errors
    ///
    /// Rejects overlapping elements and overflowing dimensions, strides or offsets.
    pub fn strided(
        rows: usize,
        cols: usize,
        row_stride: usize,
        col_stride: usize,
    ) -> Result<Self, ShapeError> {
        count(rows, cols)?;

        let rs = isize::try_from(row_stride).map_err(|_| LayoutError::StrideOverflow)?;
        let cs = isize::try_from(col_stride).map_err(|_| LayoutError::StrideOverflow)?;
        let raw = Layout::strided(rows, cols, rs, cs)?;

        Self::from_layout(raw)
    }

    /// A tight row-major layout with no padding between rows.
    ///
    /// # Errors
    ///
    /// Rejects an overflowing element count or unrepresentable stride.
    pub fn packed_row_major(rows: usize, cols: usize) -> Result<Self, ShapeError> {
        let raw = Layout::try_row_major(rows, cols)?;
        let buffer_len = count(rows, cols)?;

        Ok(Self {
            raw,
            offset: 0,
            buffer_len,
        })
    }

    /// A tight column-major layout with no padding between columns.
    ///
    /// # Errors
    ///
    /// Rejects an overflowing element count or unrepresentable stride.
    pub fn packed_col_major(rows: usize, cols: usize) -> Result<Self, ShapeError> {
        let raw = Layout::try_col_major(rows, cols)?;
        let buffer_len = count(rows, cols)?;

        Ok(Self {
            raw,
            offset: 0,
            buffer_len,
        })
    }

    /// Logical rows and columns.
    #[inline]
    pub fn shape(self) -> (usize, usize) {
        (self.raw.rows(), self.raw.cols())
    }

    /// Row and column strides in elements.
    #[inline]
    pub fn strides(self) -> (usize, usize) {
        (
            self.raw.row_stride() as usize,
            self.raw.col_stride() as usize,
        )
    }

    /// Offset of the first logical entry from the backing allocation's start.
    #[inline]
    pub fn offset(self) -> usize {
        self.offset
    }

    /// Minimum complete buffer size for this descriptor, including its origin
    /// and any dense trailing padding. Submatrices retain the parent requirement.
    #[inline]
    pub fn buffer_len(self) -> usize {
        self.buffer_len
    }

    /// Logical element count.
    #[inline]
    pub fn len(self) -> usize {
        self.raw.rows() * self.raw.cols()
    }

    /// Whether either dimension is zero.
    #[inline]
    pub fn is_empty(self) -> bool {
        self.len() == 0
    }

    /// Row-major leading dimension, if applicable.
    #[inline]
    pub fn row_major_leading_dimension(self) -> Option<usize> {
        self.raw.row_major_ld()
    }

    /// Column-major leading dimension, if applicable.
    #[inline]
    pub fn col_major_leading_dimension(self) -> Option<usize> {
        self.raw.col_major_ld()
    }

    /// Physical index in the complete backing allocation.
    ///
    /// # Errors
    ///
    /// Reports the first out-of-bounds row or column.
    #[inline]
    pub fn index(self, r: usize, c: usize) -> Result<usize, ShapeError> {
        // Owner layouts guarantee nonnegative offsets within the allocation.
        Ok(self.offset + self.raw.index(r, c)? as usize)
    }

    /// Check whether a buffer contains the complete allocation.
    ///
    /// # Errors
    ///
    /// Rejects a backing buffer shorter than the required physical length.
    pub fn validate(self, len: usize) -> Result<(), ShapeError> {
        if len < self.buffer_len {
            return Err(ShapeError::Layout(LayoutError::ViewOutOfBounds {
                required: self.buffer_len,
                actual: len,
            }));
        }

        // Layout construction and slicing have already established injectivity
        // and checked every logical offset against buffer_len.
        Ok(())
    }

    /// Select a region without changing the backing allocation.
    ///
    /// # Errors
    ///
    /// Rejects reversed or out-of-bounds ranges and offset overflow.
    pub fn submatrix(self, rows: Range<usize>, cols: Range<usize>) -> Result<Self, ShapeError> {
        let (shift, raw) = self.raw.slice(rows, cols, (1, 1))?;
        let shift = usize::try_from(shift).map_err(|_| LayoutError::StrideOverflow)?;
        let offset = self
            .offset
            .checked_add(shift)
            .ok_or(LayoutError::StrideOverflow)?;

        Ok(Self {
            raw,
            offset,
            buffer_len: self.buffer_len,
        })
    }
}

#[inline]
fn byte_align_to_elems<T>(align_bytes: usize) -> Result<usize, ShapeError> {
    if align_bytes == 0 {
        return Err(ShapeError::Layout(LayoutError::InvalidLeadingDimension {
            minimum: 1,
            actual: 0,
        }));
    }

    let elem_size = core::mem::size_of::<T>();

    if elem_size == 0 {
        return Ok(1);
    }

    let mut a = align_bytes;
    let mut b = elem_size;

    while b != 0 {
        let t = b;
        b = a % b;
        a = t;
    }

    Ok(align_bytes / a)
}

#[cfg(feature = "serde")]
impl serde::Serialize for MatrixLayout {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;

        let (rows, cols) = self.shape();
        let (row_stride, col_stride) = self.strides();
        let mut state = serializer.serialize_struct("MatrixLayout", 6)?;

        state.serialize_field("rows", &rows)?;
        state.serialize_field("cols", &cols)?;
        state.serialize_field("row_stride", &row_stride)?;
        state.serialize_field("col_stride", &col_stride)?;
        state.serialize_field("offset", &self.offset)?;
        state.serialize_field("buffer_len", &self.buffer_len)?;

        state.end()
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for MatrixLayout {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        #[serde(rename = "MatrixLayout")]
        struct MatrixLayoutWire {
            rows: usize,
            cols: usize,
            row_stride: usize,
            col_stride: usize,
            offset: usize,
            buffer_len: usize,
        }

        let wire = MatrixLayoutWire::deserialize(deserializer)?;

        let rs = isize::try_from(wire.row_stride)
            .map_err(|_| serde::de::Error::custom(ShapeError::from(LayoutError::StrideOverflow)))?;
        let cs = isize::try_from(wire.col_stride)
            .map_err(|_| serde::de::Error::custom(ShapeError::from(LayoutError::StrideOverflow)))?;
        let raw =
            Layout::strided(wire.rows, wire.cols, rs, cs).map_err(serde::de::Error::custom)?;

        raw.validate_with_origin(wire.offset, wire.buffer_len, true)
            .map_err(serde::de::Error::custom)?;

        Ok(Self {
            raw,
            offset: wire.offset,
            buffer_len: wire.buffer_len,
        })
    }
}

/// Checked, allocation-independent matrix storage. The buffer may be a
/// `Vec<T>`, a boxed slice, a borrowed slice, or a shared boxed slice.
/// Physical storage includes padding and any prefix before the first entry.
#[cfg(feature = "alloc")]
pub struct MatrixStorage<T, B = Vec<T>> {
    data: B,
    layout: MatrixLayout,
    component: PhantomData<T>,
}

#[cfg(feature = "alloc")]
impl<T, B: Clone> Clone for MatrixStorage<T, B> {
    fn clone(&self) -> Self {
        Self {
            data: self.data.clone(),
            layout: self.layout,
            component: PhantomData,
        }
    }
}

#[cfg(feature = "alloc")]
impl<T, B: core::fmt::Debug> core::fmt::Debug for MatrixStorage<T, B> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("MatrixStorage")
            .field("layout", &self.layout)
            .field("data", &self.data)
            .finish()
    }
}

#[cfg(feature = "alloc")]
impl<T, B> MatrixStorage<T, B> {
    /// Allocation descriptor including the logical origin.
    pub fn layout(&self) -> MatrixLayout {
        self.layout
    }

    /// Transfer the whole buffer and its descriptor without packing.
    pub fn into_parts(self) -> (MatrixLayout, B) {
        (self.layout, self.data)
    }

    /// Borrow the backing container.
    pub fn backing(&self) -> &B {
        &self.data
    }
}

#[cfg(feature = "alloc")]
impl<T, B: Deref> MatrixStorage<T, B>
where
    B::Target: AsRef<[T]>,
{
    /// Check a buffer against the complete layout, including padding.
    ///
    /// # Errors
    ///
    /// Rejects a backing buffer shorter than the required physical length.
    pub fn new(layout: MatrixLayout, data: B) -> Result<Self, ShapeError> {
        layout.validate(data.deref().as_ref().len())?;

        Ok(Self {
            layout,
            data,
            component: PhantomData,
        })
    }

    /// Select logical rows and columns, preserving the original allocation.
    ///
    /// # Errors
    ///
    /// Rejects reversed or out-of-bounds ranges and offset overflow.
    pub fn into_submatrix(
        self,
        rows: Range<usize>,
        cols: Range<usize>,
    ) -> Result<Self, ShapeError> {
        Ok(Self {
            layout: self.layout.submatrix(rows, cols)?,
            ..self
        })
    }

    /// All initialized physical entries.
    pub fn as_buffer(&self) -> &[T] {
        self.data.deref().as_ref()
    }

    /// Borrow contiguous logical entries in row-major order, without padding.
    pub fn as_row_major_slice(&self) -> Option<&[T]> {
        self.view().as_row_major_slice()
    }

    /// Borrow contiguous logical entries in column-major order, without padding.
    pub fn as_col_major_slice(&self) -> Option<&[T]> {
        self.view().as_col_major_slice()
    }

    /// Borrow the logical matrix.
    ///
    /// # Panics
    ///
    /// A custom backing store must continue to expose the validated buffer length.
    pub fn view(&self) -> MatrixView<'_, T> {
        self.layout
            .view(self.as_buffer())
            .expect("validated matrix storage")
    }
}

#[cfg(feature = "alloc")]
impl<T, B: DerefMut> MatrixStorage<T, B>
where
    B::Target: AsMut<[T]>,
{
    /// Mutably borrow the physical entries.
    pub fn as_buffer_mut(&mut self) -> &mut [T] {
        self.data.deref_mut().as_mut()
    }

    /// Mutably borrow the logical matrix.
    ///
    /// # Panics
    ///
    /// A custom backing store must continue to expose the validated buffer length.
    pub fn view_mut(&mut self) -> MatrixViewMut<'_, T> {
        self.layout
            .view_mut(self.as_buffer_mut())
            .expect("validated matrix storage")
    }

    /// Borrow contiguous logical entries in column-major order, without padding.
    pub fn as_col_major_slice_mut(&mut self) -> Option<&mut [T]> {
        let layout = self.layout;

        layout
            .raw
            .transpose()
            .contiguous()
            .then(|| &mut self.as_buffer_mut()[layout.offset..layout.offset + layout.len()])
    }

    /// Borrow contiguous logical entries in row-major order, without padding.
    pub fn as_row_major_slice_mut(&mut self) -> Option<&mut [T]> {
        let layout = self.layout;

        layout
            .raw
            .contiguous()
            .then(|| &mut self.as_buffer_mut()[layout.offset..layout.offset + layout.len()])
    }
}

#[cfg(feature = "alloc")]
impl<T, B: Deref> Index<(usize, usize)> for MatrixStorage<T, B>
where
    B::Target: AsRef<[T]>,
{
    type Output = T;

    fn index(&self, (r, c): (usize, usize)) -> &T {
        &self.as_buffer()[self.layout.index(r, c).expect("matrix index out of bounds")]
    }
}

#[cfg(feature = "alloc")]
impl<T, B: DerefMut> IndexMut<(usize, usize)> for MatrixStorage<T, B>
where
    B::Target: AsRef<[T]> + AsMut<[T]>,
{
    fn index_mut(&mut self, (r, c): (usize, usize)) -> &mut T {
        let i = self.layout.index(r, c).expect("matrix index out of bounds");
        &mut self.as_buffer_mut()[i]
    }
}

#[cfg(feature = "alloc")]
impl<T> MatrixStorage<T> {
    /// Empty reusable storage.
    pub const fn empty() -> Self {
        Self {
            data: Vec::new(),
            layout: MatrixLayout::EMPTY,
            component: PhantomData,
        }
    }

    // Reserve before clearing so a failed allocation leaves the old matrix intact.
    fn prepare_refill(&mut self, elements: usize) -> Result<(), ShapeError> {
        let additional = elements.saturating_sub(self.data.len());
        self.data
            .try_reserve(additional)
            .map_err(|_| ShapeError::AllocationFailed { elements })?;

        self.layout = MatrixLayout::EMPTY;
        self.data.clear();

        Ok(())
    }

    /// Refill a packed row-major matrix, keeping its allocation when possible.
    ///
    /// # Errors
    ///
    /// Invalid dimensions or a failed reservation leave the previous matrix intact.
    ///
    /// # Panics
    ///
    /// If the initializer panics, the logical matrix remains empty.
    pub fn resize_with(
        &mut self,
        rows: usize,
        cols: usize,
        mut f: impl FnMut(usize, usize) -> T,
    ) -> Result<(), ShapeError> {
        let layout = MatrixLayout::packed_row_major(rows, cols)?;
        self.prepare_refill(layout.len())?;

        if !layout.is_empty() {
            for i in 0..rows {
                for j in 0..cols {
                    self.data.push(f(i, j));
                }
            }
        }

        self.layout = layout;

        Ok(())
    }

    /// Refill a packed column-major matrix, keeping its allocation when possible.
    ///
    /// # Errors
    ///
    /// Invalid dimensions or a failed reservation leave the previous matrix intact.
    ///
    /// # Panics
    ///
    /// If the initializer panics, the logical matrix remains empty.
    pub fn resize_col_major_with(
        &mut self,
        rows: usize,
        cols: usize,
        mut f: impl FnMut(usize, usize) -> T,
    ) -> Result<(), ShapeError> {
        let layout = MatrixLayout::packed_col_major(rows, cols)?;
        self.prepare_refill(layout.len())?;

        if !layout.is_empty() {
            for j in 0..cols {
                for i in 0..rows {
                    self.data.push(f(i, j));
                }
            }
        }

        self.layout = layout;

        Ok(())
    }

    /// Copy the logical entries into reusable row-major storage.
    ///
    /// # Errors
    ///
    /// Returns an error if the shape cannot be packed or storage cannot be reserved.
    ///
    /// # Panics
    ///
    /// If cloning an element panics, the logical matrix remains empty.
    pub fn copy_from(&mut self, view: MatrixView<'_, T>) -> Result<(), ShapeError>
    where
        T: Clone,
    {
        let (rows, cols) = view.shape();

        if let Some(slice) = view.as_row_major_slice() {
            let layout = MatrixLayout::packed_row_major(rows, cols)?;
            self.prepare_refill(layout.len())?;
            self.data.extend_from_slice(slice);
            self.layout = layout;

            Ok(())
        } else {
            self.resize_with(rows, cols, |r, c| view[(r, c)].clone())
        }
    }
}

#[cfg(all(feature = "alloc", target_has_atomic = "ptr"))]
impl<T> MatrixStorage<T, Arc<Box<[T]>>> {
    /// Borrow shared storage mutably only when no other handle exists.
    pub fn try_view_mut(&mut self) -> Option<MatrixViewMut<'_, T>> {
        let data = Arc::get_mut(&mut self.data)?;

        Some(
            self.layout
                .view_mut(data)
                .expect("validated matrix storage"),
        )
    }

    /// Copy on write, preserving all padding and offsets.
    pub fn make_view_mut(&mut self) -> MatrixViewMut<'_, T>
    where
        T: Clone,
    {
        self.layout
            .view_mut(Arc::make_mut(&mut self.data).as_mut())
            .expect("validated matrix storage")
    }
}

#[cfg(all(feature = "alloc", feature = "serde"))]
impl<T, B: serde::Serialize> serde::Serialize for MatrixStorage<T, B> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;

        let mut state = serializer.serialize_struct("MatrixStorage", 2)?;
        state.serialize_field("layout", &self.layout)?;
        state.serialize_field("data", &self.data)?;

        state.end()
    }
}

#[cfg(all(feature = "alloc", feature = "serde"))]
impl<'de, T, B> serde::Deserialize<'de> for MatrixStorage<T, B>
where
    B: serde::Deserialize<'de> + Deref,
    B::Target: AsRef<[T]>,
{
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        #[serde(rename = "MatrixStorage")]
        struct MatrixStorageWire<B> {
            layout: MatrixLayout,
            data: B,
        }

        let wire = MatrixStorageWire::<B>::deserialize(deserializer)?;

        Self::new(wire.layout, wire.data).map_err(serde::de::Error::custom)
    }
}

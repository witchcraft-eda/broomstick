//! Rank-N tensor and AoSoA micro-panel layout descriptors.

use core::ops::Range;

use super::{Layout, LayoutError, ShapeError};

/// Strided rank-`R` layout with signed element strides.
///
/// Supports arbitrary axis ordering, negative strides, zero-stride broadcasting
/// for shared views, and checked injectivity for exclusive mutable views.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TensorLayout<const R: usize> {
    shape: [usize; R],
    strides: [isize; R],
}

impl<const R: usize> TensorLayout<R> {
    /// Validate a shape and signed strides.
    ///
    /// # Errors
    ///
    /// Rejects overflowing element counts or signed offset spans exceeding `isize`.
    pub fn strided(shape: [usize; R], strides: [isize; R]) -> Result<Self, ShapeError> {
        checked_product(&shape)?;

        let layout = Self { shape, strides };
        layout.offset_bounds()?;

        Ok(layout)
    }

    /// Construct a tightly packed C-contiguous (row-major) rank-`R` layout.
    ///
    /// # Errors
    ///
    /// Rejects overflowing element counts or strides exceeding `isize::MAX`.
    pub fn row_major(shape: [usize; R]) -> Result<Self, ShapeError> {
        checked_product(&shape)?;

        let mut strides = [0isize; R];
        let mut stride: usize = 1;

        for axis in (0..R).rev() {
            let dim = shape[axis];

            if dim <= 1 {
                strides[axis] = isize::try_from(stride).unwrap_or(0);
            } else {
                strides[axis] = isize::try_from(stride).map_err(|_| LayoutError::StrideOverflow)?;
            }

            stride = stride.saturating_mul(dim);
        }

        let layout = Self { shape, strides };
        layout.offset_bounds()?;

        Ok(layout)
    }

    /// Construct a tightly packed Fortran-contiguous (column-major) rank-`R` layout.
    ///
    /// # Errors
    ///
    /// Rejects overflowing element counts or strides exceeding `isize::MAX`.
    pub fn col_major(shape: [usize; R]) -> Result<Self, ShapeError> {
        checked_product(&shape)?;

        let mut strides = [0isize; R];
        let mut stride: usize = 1;

        for axis in 0..R {
            let dim = shape[axis];

            if dim <= 1 {
                strides[axis] = isize::try_from(stride).unwrap_or(0);
            } else {
                strides[axis] = isize::try_from(stride).map_err(|_| LayoutError::StrideOverflow)?;
            }

            stride = stride.saturating_mul(dim);
        }

        let layout = Self { shape, strides };
        layout.offset_bounds()?;

        Ok(layout)
    }

    /// Number of axes (`R`).
    #[inline]
    pub const fn rank(&self) -> usize {
        R
    }

    /// Extents along each axis.
    #[inline]
    pub const fn shape(&self) -> [usize; R] {
        self.shape
    }

    /// Signed element strides along each axis.
    #[inline]
    pub const fn strides(&self) -> [isize; R] {
        self.strides
    }

    /// Logical element count (product of extents; `1` for rank 0).
    #[inline]
    pub fn len(&self) -> usize {
        let mut total = 1usize;

        for &dim in &self.shape {
            total *= dim;
        }

        total
    }

    /// Whether any axis has extent zero.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.shape.contains(&0)
    }

    /// Returns `true` iff all strides are non-negative.
    #[inline]
    pub fn is_non_negative_strides(&self) -> bool {
        self.strides.iter().all(|&s| s >= 0)
    }

    /// Returns `true` iff elements lie contiguously in forward C-contiguous (row-major) order.
    #[inline]
    pub fn is_contiguous(&self) -> bool {
        if self.is_empty() {
            return true;
        }

        let mut expected: isize = 1;

        for axis in (0..R).rev() {
            let dim = self.shape[axis];

            if dim > 1 {
                if self.strides[axis] != expected {
                    return false;
                }

                match isize::try_from(dim)
                    .ok()
                    .and_then(|d| expected.checked_mul(d))
                {
                    Some(next) => expected = next,
                    None => return false,
                }
            }
        }

        true
    }

    /// Returns `true` iff elements lie contiguously in forward Fortran-contiguous (column-major) order.
    #[inline]
    pub fn is_col_major_contiguous(&self) -> bool {
        if self.is_empty() {
            return true;
        }

        let mut expected: isize = 1;

        for axis in 0..R {
            let dim = self.shape[axis];

            if dim > 1 {
                if self.strides[axis] != expected {
                    return false;
                }

                match isize::try_from(dim)
                    .ok()
                    .and_then(|d| expected.checked_mul(d))
                {
                    Some(next) => expected = next,
                    None => return false,
                }
            }
        }

        true
    }

    /// Compute the signed offset from logical origin for `indices`.
    ///
    /// # Errors
    ///
    /// Reports the first out-of-bounds axis or stride overflow.
    #[inline]
    pub fn index(&self, indices: [usize; R]) -> Result<isize, ShapeError> {
        let mut offset: isize = 0;

        for axis in 0..R {
            let idx = indices[axis];
            let len = self.shape[axis];

            if idx >= len {
                return Err(ShapeError::IndexOutOfBounds {
                    axis,
                    index: idx,
                    len,
                });
            }

            let step = isize::try_from(idx).map_err(|_| LayoutError::StrideOverflow)?;
            let term = step
                .checked_mul(self.strides[axis])
                .ok_or(LayoutError::StrideOverflow)?;

            offset = offset
                .checked_add(term)
                .ok_or(LayoutError::StrideOverflow)?;
        }

        Ok(offset)
    }

    /// Inclusive `(min_offset, max_offset)` reachable from the logical origin.
    ///
    /// # Errors
    ///
    /// Returns [`LayoutError::StrideOverflow`] if any signed displacement overflows `isize`.
    pub fn offset_bounds(&self) -> Result<(isize, isize), LayoutError> {
        if self.is_empty() {
            return Ok((0, 0));
        }

        let mut min_offset: isize = 0;
        let mut max_offset: isize = 0;

        for axis in 0..R {
            let dim = self.shape[axis];

            if dim <= 1 {
                continue;
            }

            let span = isize::try_from(dim - 1).map_err(|_| LayoutError::StrideOverflow)?;
            let ext = span
                .checked_mul(self.strides[axis])
                .ok_or(LayoutError::StrideOverflow)?;

            if ext < 0 {
                min_offset = min_offset
                    .checked_add(ext)
                    .ok_or(LayoutError::StrideOverflow)?;
            } else {
                max_offset = max_offset
                    .checked_add(ext)
                    .ok_or(LayoutError::StrideOverflow)?;
            }
        }

        max_offset
            .checked_sub(min_offset)
            .ok_or(LayoutError::StrideOverflow)?;

        Ok((min_offset, max_offset))
    }

    /// Validate that every logical coordinate maps within `0..len` relative to `origin_idx`,
    /// and (when `mutable == true`) that the coordinate-to-offset mapping is injective.
    ///
    /// # Errors
    ///
    /// Rejects out-of-bounds spans, overflow, and overlapping mutable coordinates.
    pub fn validate_with_origin(
        &self,
        origin_idx: usize,
        len: usize,
        mutable: bool,
    ) -> Result<(), LayoutError> {
        if self.is_empty() {
            if origin_idx > len {
                return Err(LayoutError::ViewOutOfBounds {
                    required: origin_idx,
                    actual: len,
                });
            }

            return Ok(());
        }

        let (min_offset, max_offset) = self.offset_bounds()?;

        let origin = origin_idx as i128;
        let lo = origin + (min_offset as i128);
        let hi = origin + (max_offset as i128);

        if lo < 0 {
            let needed = min_offset
                .unsigned_abs()
                .checked_add(1)
                .ok_or(LayoutError::StrideOverflow)?;

            let available = origin_idx.checked_add(1).map_or(len, |n| n.min(len));

            return Err(LayoutError::ViewOutOfBounds {
                required: needed,
                actual: available,
            });
        }

        let required_end = hi + 1;

        if required_end > (len as i128) {
            let required =
                usize::try_from(required_end).map_err(|_| LayoutError::StrideOverflow)?;

            return Err(LayoutError::ViewOutOfBounds {
                required,
                actual: len,
            });
        }

        if mutable {
            self.validate_injective()?;
        }

        Ok(())
    }

    /// Verify that distinct coordinates map to distinct physical offsets.
    ///
    /// Uses exact GCD verification for up to two active axes, and verifies either
    /// sorted-radix non-overlapping spans or separated inner 2D injectivity for rank >= 3.
    ///
    /// # Errors
    ///
    /// Returns [`LayoutError::OverlappingElements`] if aliasing cannot be ruled out.
    pub fn validate_injective(&self) -> Result<(), LayoutError> {
        if self.is_empty() {
            return Ok(());
        }

        let mut active: [(usize, usize); R] = [(0, 0); R];
        let mut count = 0usize;

        for axis in 0..R {
            let dim = self.shape[axis];

            if dim > 1 {
                let stride = self.strides[axis];

                if stride == 0 {
                    return Err(LayoutError::OverlappingElements);
                }

                active[count] = (stride.unsigned_abs(), dim);
                count += 1;
            }
        }

        if count <= 1 {
            return Ok(());
        }

        if count == 2 {
            let (s0, d0) = active[0];
            let (s1, d1) = active[1];
            let g = gcd(s0, s1);

            if d0 > s1 / g && d1 > s0 / g {
                return Err(LayoutError::OverlappingElements);
            }

            return Ok(());
        }

        // Insertion-sort active axes by |stride| ascending (zero allocation, small R).
        for i in 1..count {
            let key = active[i];
            let mut j = i;

            while j > 0 && active[j - 1].0 > key.0 {
                active[j] = active[j - 1];
                j -= 1;
            }

            active[j] = key;
        }

        // Sufficient sorted-radix non-overlapping span check:
        // sum_{j < i} (d_j - 1) * s_j < s_i guarantees non-zero offset delta on highest differing axis.
        let mut accum_span: u128 = 0;
        let mut radix_ok = true;

        for &(s, d) in &active[..count] {
            if accum_span >= s as u128 {
                radix_ok = false;
                break;
            }

            accum_span = accum_span.saturating_add((d - 1) as u128 * s as u128);
        }

        if radix_ok {
            return Ok(());
        }

        // Fallback for rank-3 batched matrices whose inner 2D layout uses coprime strides
        // separated by an outer stride strictly greater than the inner 2D span.
        if R == 3 {
            let inner = Layout::strided(
                self.shape[1],
                self.shape[2],
                self.strides[1],
                self.strides[2],
            )
            .map_err(|_| LayoutError::StrideOverflow)?;

            if inner.validate_injective().is_ok() {
                let (lo, hi) = inner.offset_bounds()?;
                let inner_span = (hi as i128 - lo as i128).unsigned_abs();
                let batch_abs = self.strides[0].unsigned_abs() as u128;

                if self.shape[0] <= 1 || batch_abs > inner_span {
                    return Ok(());
                }
            }
        }

        Err(LayoutError::OverlappingElements)
    }

    /// Slice a single axis with a positive step, returning `(origin_shift, sliced_layout)`.
    ///
    /// # Errors
    ///
    /// Rejects invalid axis, reversed/out-of-bounds range, zero step, or stride overflow.
    pub fn slice_axis(
        &self,
        axis: usize,
        range: Range<usize>,
        step: usize,
    ) -> Result<(isize, Self), ShapeError> {
        if axis >= R {
            return Err(ShapeError::InvalidSlice {
                axis,
                start: range.start,
                end: range.end,
                len: 0,
            });
        }

        let len = self.shape[axis];

        if range.start > range.end || range.end > len {
            return Err(ShapeError::InvalidSlice {
                axis,
                start: range.start,
                end: range.end,
                len,
            });
        }

        if step == 0 {
            return Err(ShapeError::InvalidStep);
        }

        let new_len = (range.end - range.start).div_ceil(step);
        let mut shape = self.shape;
        let mut strides = self.strides;

        shape[axis] = new_len;

        if shape.contains(&0) {
            return Ok((0, Self { shape, strides }));
        }

        let start = isize::try_from(range.start).map_err(|_| LayoutError::StrideOverflow)?;
        let shift = start
            .checked_mul(self.strides[axis])
            .ok_or(LayoutError::StrideOverflow)?;

        if new_len > 1 {
            let step_isize = isize::try_from(step).map_err(|_| LayoutError::StrideOverflow)?;
            strides[axis] = self.strides[axis]
                .checked_mul(step_isize)
                .ok_or(LayoutError::StrideOverflow)?;
        }

        Ok((shift, Self { shape, strides }))
    }

    /// Slice all axes simultaneously with unit steps, returning `(origin_shift, sliced_layout)`.
    ///
    /// # Errors
    ///
    /// Rejects reversed or out-of-bounds ranges and offset overflow.
    pub fn slice(&self, ranges: [Range<usize>; R]) -> Result<(isize, Self), ShapeError> {
        let mut total_shift: isize = 0;
        let mut current = *self;

        for (axis, range) in ranges.into_iter().enumerate() {
            let (shift, next) = current.slice_axis(axis, range, 1)?;
            total_shift = total_shift
                .checked_add(shift)
                .ok_or(LayoutError::StrideOverflow)?;
            current = next;
        }

        if current.is_empty() {
            Ok((0, current))
        } else {
            Ok((total_shift, current))
        }
    }

    /// Permute axes according to `axes` (must be a permutation of `0..R`).
    ///
    /// # Errors
    ///
    /// Rejects out-of-range or duplicate axis indices.
    pub fn permute(&self, axes: [usize; R]) -> Result<Self, ShapeError> {
        let mut seen = [false; R];
        let mut shape = [0usize; R];
        let mut strides = [0isize; R];

        for (dst, &src) in axes.iter().enumerate() {
            if src >= R || seen[src] {
                return Err(ShapeError::IndexOutOfBounds {
                    axis: dst,
                    index: src,
                    len: R,
                });
            }

            seen[src] = true;
            shape[dst] = self.shape[src];
            strides[dst] = self.strides[src];
        }

        Ok(Self { shape, strides })
    }

    /// Reverse a single axis, returning `(origin_shift, reversed_layout)`.
    ///
    /// # Errors
    ///
    /// Rejects an axis index `>= R`.
    pub fn reverse_axis(&self, axis: usize) -> Result<(isize, Self), ShapeError> {
        if axis >= R {
            return Err(ShapeError::IndexOutOfBounds {
                axis,
                index: axis,
                len: R,
            });
        }

        let mut strides = self.strides;
        let dim = self.shape[axis];
        let stride = self.strides[axis];

        let shift = if self.is_empty() || dim <= 1 {
            0
        } else {
            (dim - 1) as isize * stride
        };

        strides[axis] = stride.checked_neg().unwrap_or(0);

        Ok((
            shift,
            Self {
                shape: self.shape,
                strides,
            },
        ))
    }

    /// Split along `axis` at `at`, returning origin shifts and layouts for both halves.
    ///
    /// # Errors
    ///
    /// Rejects an invalid axis or `at > self.shape[axis]`.
    pub fn split_axis(&self, axis: usize, at: usize) -> Result<[(isize, Self); 2], ShapeError> {
        if axis >= R {
            return Err(ShapeError::InvalidSlice {
                axis,
                start: at,
                end: at,
                len: 0,
            });
        }

        let len = self.shape[axis];

        if at > len {
            return Err(ShapeError::InvalidSlice {
                axis,
                start: at,
                end: at,
                len,
            });
        }

        let left = self.slice_axis(axis, 0..at, 1)?;
        let right = self.slice_axis(axis, at..len, 1)?;

        Ok([left, right])
    }
}

/// Physical layout for zero-gather AoSoA (Array of Structures of Arrays) SIMD/SME2 micro-panels.
///
/// Elements are grouped into blocks of `LANES` SIMD lanes. Within each block, each of the
/// `fields` components occupies `LANES` contiguous elements separated by `field_stride`
/// (`>= LANES`), and consecutive blocks are separated by `block_stride` (`>= fields * field_stride`).
///
/// Logical item `(item, field)` is stored at:
/// `(item / LANES) * block_stride + field * field_stride + (item % LANES)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AoSoALayout<const LANES: usize> {
    len: usize,
    fields: usize,
    block_stride: usize,
    field_stride: usize,
}

impl<const LANES: usize> AoSoALayout<LANES> {
    /// Tightly packed AoSoA layout (`field_stride = LANES`, `block_stride = fields * LANES`).
    ///
    /// # Errors
    ///
    /// Rejects `LANES == 0` or overflowing buffer length.
    pub fn packed(len: usize, fields: usize) -> Result<Self, ShapeError> {
        if LANES == 0 {
            return Err(ShapeError::InvalidStep);
        }

        let block_stride = fields
            .checked_mul(LANES)
            .ok_or(LayoutError::StrideOverflow)?;

        Self::with_strides(len, fields, block_stride, LANES)
    }

    /// AoSoA layout with `block_stride` padded to a multiple of `block_align_elems`.
    ///
    /// # Errors
    ///
    /// Rejects `LANES == 0`, `block_align_elems == 0`, or overflowing strides/buffer size.
    pub fn aligned(
        len: usize,
        fields: usize,
        block_align_elems: usize,
    ) -> Result<Self, ShapeError> {
        if LANES == 0 || block_align_elems == 0 {
            return Err(ShapeError::InvalidStep);
        }

        let min_block = fields
            .checked_mul(LANES)
            .ok_or(LayoutError::StrideOverflow)?;

        let block_stride = if min_block == 0 {
            0
        } else {
            min_block
                .checked_next_multiple_of(block_align_elems)
                .ok_or(LayoutError::StrideOverflow)?
        };

        Self::with_strides(len, fields, block_stride, LANES)
    }

    /// General AoSoA layout with explicit `block_stride` and `field_stride`.
    ///
    /// # Errors
    ///
    /// Rejects `LANES == 0`, `field_stride < LANES`, `block_stride < fields * field_stride`,
    /// or overflowing storage size.
    pub fn with_strides(
        len: usize,
        fields: usize,
        block_stride: usize,
        field_stride: usize,
    ) -> Result<Self, ShapeError> {
        if LANES == 0 {
            return Err(ShapeError::InvalidStep);
        }

        if field_stride < LANES {
            return Err(ShapeError::Layout(LayoutError::InvalidLeadingDimension {
                minimum: LANES,
                actual: field_stride,
            }));
        }

        let min_block = fields
            .checked_mul(field_stride)
            .ok_or(LayoutError::StrideOverflow)?;

        if block_stride < min_block {
            return Err(ShapeError::Layout(LayoutError::InvalidLeadingDimension {
                minimum: min_block,
                actual: block_stride,
            }));
        }

        let num_blocks = len.div_ceil(LANES);
        let required = if num_blocks == 0 || fields == 0 {
            0
        } else {
            num_blocks
                .checked_mul(block_stride)
                .ok_or(LayoutError::StrideOverflow)?
        };

        // Ensure `block_stride`, `field_stride`, and `required` fit in `isize` for view conversions.
        isize::try_from(block_stride).map_err(|_| LayoutError::StrideOverflow)?;
        isize::try_from(field_stride).map_err(|_| LayoutError::StrideOverflow)?;
        isize::try_from(required).map_err(|_| LayoutError::StrideOverflow)?;

        Ok(Self {
            len,
            fields,
            block_stride,
            field_stride,
        })
    }

    /// Number of logical items.
    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Number of fields (struct components) per logical item.
    #[inline]
    pub const fn fields(&self) -> usize {
        self.fields
    }

    /// SIMD lane width (`LANES`).
    #[inline]
    pub const fn lanes(&self) -> usize {
        LANES
    }

    /// Number of SIMD blocks (`ceil(len / LANES)`).
    #[inline]
    pub const fn num_blocks(&self) -> usize {
        if LANES == 0 {
            0
        } else {
            self.len.div_ceil(LANES)
        }
    }

    /// Number of active logical lanes in the final block (`0` when `len == 0`).
    #[inline]
    pub const fn tail_lanes(&self) -> usize {
        if self.len == 0 || LANES == 0 {
            0
        } else {
            let rem = self.len % LANES;
            if rem == 0 { LANES } else { rem }
        }
    }

    /// Element stride between consecutive blocks.
    #[inline]
    pub const fn block_stride(&self) -> usize {
        self.block_stride
    }

    /// Element stride between consecutive fields within a block.
    #[inline]
    pub const fn field_stride(&self) -> usize {
        self.field_stride
    }

    /// Minimum backing slice length in elements (including full final SIMD block padding).
    #[inline]
    pub const fn buffer_len(&self) -> usize {
        if self.len == 0 || self.fields == 0 {
            0
        } else {
            self.num_blocks() * self.block_stride
        }
    }

    /// Whether there are zero logical items or zero fields.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0 || self.fields == 0
    }

    /// Whether there is no inter-field or inter-block padding.
    #[inline]
    pub const fn is_packed(&self) -> bool {
        self.field_stride == LANES && self.block_stride == self.fields * LANES
    }

    /// Validate that a backing buffer is large enough for this AoSoA layout.
    ///
    /// # Errors
    ///
    /// Returns [`LayoutError::ViewOutOfBounds`] when `buf_len < self.buffer_len()`.
    #[inline]
    pub fn validate(&self, buf_len: usize) -> Result<(), ShapeError> {
        let required = self.buffer_len();

        if buf_len < required {
            return Err(ShapeError::Layout(LayoutError::ViewOutOfBounds {
                required,
                actual: buf_len,
            }));
        }

        Ok(())
    }

    /// Physical index of logical `(item, field)`.
    ///
    /// # Errors
    ///
    /// Reports an out-of-bounds item or field index.
    #[inline]
    pub fn index(&self, item: usize, field: usize) -> Result<usize, ShapeError> {
        if item >= self.len {
            return Err(ShapeError::IndexOutOfBounds {
                axis: 0,
                index: item,
                len: self.len,
            });
        }

        if field >= self.fields {
            return Err(ShapeError::IndexOutOfBounds {
                axis: 1,
                index: field,
                len: self.fields,
            });
        }

        let block = item / LANES;
        let lane = item % LANES;

        Ok(block * self.block_stride + field * self.field_stride + lane)
    }

    /// Physical start offset of the contiguous `LANES`-wide slice for `(block, field)`.
    ///
    /// # Errors
    ///
    /// Reports an out-of-bounds block or field index.
    #[inline]
    pub fn block_field_offset(&self, block: usize, field: usize) -> Result<usize, ShapeError> {
        let num_blocks = self.num_blocks();

        if block >= num_blocks {
            return Err(ShapeError::IndexOutOfBounds {
                axis: 0,
                index: block,
                len: num_blocks,
            });
        }

        if field >= self.fields {
            return Err(ShapeError::IndexOutOfBounds {
                axis: 1,
                index: field,
                len: self.fields,
            });
        }

        Ok(block * self.block_stride + field * self.field_stride)
    }
}

fn checked_product<const R: usize>(shape: &[usize; R]) -> Result<usize, ShapeError> {
    let mut product = 1usize;

    for &dim in shape {
        product = product
            .checked_mul(dim)
            .ok_or(ShapeError::DimensionOverflow {
                rows: product,
                cols: dim,
            })?;
    }

    Ok(product)
}

#[inline]
const fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let t = b;
        b = a % b;
        a = t;
    }

    a
}

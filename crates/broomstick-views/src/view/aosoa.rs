//! Zero-gather AoSoA (Array of Structures of Arrays) views for SIMD/SME2/WMMA micro-panels.

use core::iter::FusedIterator;
use core::ops::{Index, IndexMut};

use super::{MatrixView, MatrixViewMut};
use crate::layout::{AoSoALayout, ShapeError, check_shape};

/// Immutable zero-gather AoSoA view grouping `len` items of `fields` components
/// into contiguous `LANES`-wide SIMD blocks.
#[derive(Debug)]
#[must_use]
pub struct AoSoAView<'a, T, const LANES: usize> {
    data: &'a [T],
    layout: AoSoALayout<LANES>,
}

impl<T, const LANES: usize> Copy for AoSoAView<'_, T, LANES> {}

impl<T, const LANES: usize> Clone for AoSoAView<'_, T, LANES> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

/// Exclusive zero-gather AoSoA view supporting disjoint block splitting and
/// direct mutable `&mut [T; LANES]` SIMD lane access.
#[derive(Debug)]
#[must_use]
pub struct AoSoAViewMut<'a, T, const LANES: usize> {
    data: &'a mut [T],
    layout: AoSoALayout<LANES>,
}

/// Shared iterator over each `(fields × LANES)` micro-panel block as a [`MatrixView`].
#[derive(Clone, Debug)]
#[must_use = "iterators do nothing unless consumed"]
pub struct AoSoABlocks<'a, T, const LANES: usize> {
    data: &'a [T],
    layout: AoSoALayout<LANES>,
    front: usize,
    back: usize,
}

/// Disjoint mutable iterator over each `(fields × LANES)` micro-panel block as a [`MatrixViewMut`].
#[derive(Debug)]
#[must_use = "iterators do nothing unless consumed"]
pub struct AoSoABlocksMut<'a, T, const LANES: usize> {
    remaining: Option<AoSoAViewMut<'a, T, LANES>>,
}

impl<'a, T, const LANES: usize> AoSoAView<'a, T, LANES> {
    /// Borrow a tightly packed AoSoA buffer for `len` logical items and `fields` components.
    ///
    /// # Errors
    ///
    /// Rejects `LANES == 0`, overflow, or a backing slice shorter than `ceil(len / LANES) * fields * LANES`.
    #[inline]
    pub fn from_packed(data: &'a [T], len: usize, fields: usize) -> Result<Self, ShapeError> {
        let layout = AoSoALayout::packed(len, fields)?;
        Self::from_layout(data, layout)
    }

    /// Borrow an AoSoA buffer with an explicit [`AoSoALayout`].
    ///
    /// # Errors
    ///
    /// Rejects a backing slice shorter than `layout.buffer_len()`.
    #[inline]
    pub fn from_layout(data: &'a [T], layout: AoSoALayout<LANES>) -> Result<Self, ShapeError> {
        layout.validate(data.len())?;

        Ok(Self {
            data: &data[..layout.buffer_len()],
            layout,
        })
    }

    /// Physical layout descriptor.
    #[inline]
    pub const fn layout(self) -> AoSoALayout<LANES> {
        self.layout
    }

    /// Number of logical items.
    #[inline]
    pub const fn len(self) -> usize {
        self.layout.len()
    }

    /// Number of fields per item.
    #[inline]
    pub const fn fields(self) -> usize {
        self.layout.fields()
    }

    /// Number of `LANES`-wide SIMD blocks.
    #[inline]
    pub const fn num_blocks(self) -> usize {
        self.layout.num_blocks()
    }

    /// Whether there are zero logical items or zero fields.
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.layout.is_empty()
    }

    /// Raw pointer to the backing buffer.
    #[inline]
    pub const fn as_ptr(self) -> *const T {
        self.data.as_ptr()
    }

    /// Backing slice covering all `num_blocks * block_stride` physical elements.
    #[inline]
    pub const fn as_slice(self) -> &'a [T] {
        self.data
    }

    /// Borrow logical element `(item, field)`.
    #[inline]
    pub fn get(self, item: usize, field: usize) -> Option<&'a T> {
        let idx = self.layout.index(item, field).ok()?;
        self.data.get(idx)
    }

    /// Borrow the contiguous `LANES`-wide SIMD lane array for `(block, field)` (zero gather).
    #[inline]
    pub fn block_field(self, block: usize, field: usize) -> Option<&'a [T; LANES]> {
        let off = self.layout.block_field_offset(block, field).ok()?;
        let slice = self.data.get(off..off + LANES)?;
        slice.try_into().ok()
    }

    /// View block `block` as a `(fields × LANES)` row-major [`MatrixView`].
    #[inline]
    pub fn block_as_matrix(self, block: usize) -> Option<MatrixView<'a, T>> {
        if block >= self.num_blocks() {
            return None;
        }

        if self.layout.fields() == 0 {
            return MatrixView::from_row_major(&[], 0, LANES).ok();
        }

        let start = block * self.layout.block_stride();
        let end = start + self.layout.block_stride();
        let chunk = self.data.get(start..end)?;

        MatrixView::from_strided(
            chunk,
            self.layout.fields(),
            LANES,
            self.layout.field_stride() as isize,
            1,
        )
        .ok()
    }

    /// Iterate over all `(fields × LANES)` micro-panel blocks.
    #[inline]
    pub fn blocks(self) -> AoSoABlocks<'a, T, LANES> {
        let back = if self.layout.is_empty() {
            0
        } else {
            self.num_blocks()
        };

        AoSoABlocks {
            data: self.data,
            layout: self.layout,
            front: 0,
            back,
        }
    }

    /// Unpack logical `(item, field)` entries into a `(len × fields)` row-major/strided matrix.
    ///
    /// # Errors
    ///
    /// Rejects a destination matrix whose shape does not equal `(self.len(), self.fields())`.
    pub fn unpack_to_matrix(&self, dst: &mut MatrixViewMut<'_, T>) -> Result<(), ShapeError>
    where
        T: Copy,
    {
        check_shape((self.len(), self.fields()), dst.shape())?;

        if self.is_empty() {
            return Ok(());
        }

        let num_blocks = self.num_blocks();
        let fields = self.fields();
        let total_items = self.len();

        for block in 0..num_blocks {
            let item_base = block * LANES;
            let active = (total_items - item_base).min(LANES);

            for field in 0..fields {
                if let Some(lanes) = self.block_field(block, field) {
                    for (lane, &val) in lanes.iter().enumerate().take(active) {
                        if let Some(slot) = dst.get_mut(item_base + lane, field) {
                            *slot = val;
                        }
                    }
                }
            }
        }

        Ok(())
    }
}

impl<T, const LANES: usize> Index<(usize, usize)> for AoSoAView<'_, T, LANES> {
    type Output = T;

    #[inline]
    fn index(&self, (item, field): (usize, usize)) -> &T {
        match self.get(item, field) {
            Some(val) => val,
            None => panic!("AoSoA index out of bounds"),
        }
    }
}

impl<'a, T, const LANES: usize> AoSoAViewMut<'a, T, LANES> {
    /// Mutably borrow a tightly packed AoSoA buffer for `len` logical items and `fields` components.
    ///
    /// # Errors
    ///
    /// Rejects `LANES == 0`, overflow, or a short backing slice.
    #[inline]
    pub fn from_packed(data: &'a mut [T], len: usize, fields: usize) -> Result<Self, ShapeError> {
        let layout = AoSoALayout::packed(len, fields)?;
        Self::from_layout(data, layout)
    }

    /// Mutably borrow an AoSoA buffer with an explicit [`AoSoALayout`].
    ///
    /// # Errors
    ///
    /// Rejects a backing slice shorter than `layout.buffer_len()`.
    #[inline]
    pub fn from_layout(data: &'a mut [T], layout: AoSoALayout<LANES>) -> Result<Self, ShapeError> {
        layout.validate(data.len())?;

        Ok(Self {
            data: &mut data[..layout.buffer_len()],
            layout,
        })
    }

    /// Borrow as a shared [`AoSoAView`].
    #[inline]
    pub fn as_view(&self) -> AoSoAView<'_, T, LANES> {
        AoSoAView {
            data: self.data,
            layout: self.layout,
        }
    }

    /// Reborrow mutably with a shorter lifetime.
    #[inline]
    pub fn reborrow(&mut self) -> AoSoAViewMut<'_, T, LANES> {
        AoSoAViewMut {
            data: self.data,
            layout: self.layout,
        }
    }

    /// Physical layout descriptor.
    #[inline]
    pub const fn layout(&self) -> AoSoALayout<LANES> {
        self.layout
    }

    /// Number of logical items.
    #[inline]
    pub const fn len(&self) -> usize {
        self.layout.len()
    }

    /// Number of fields per item.
    #[inline]
    pub const fn fields(&self) -> usize {
        self.layout.fields()
    }

    /// Number of `LANES`-wide SIMD blocks.
    #[inline]
    pub const fn num_blocks(&self) -> usize {
        self.layout.num_blocks()
    }

    /// Whether there are zero logical items or zero fields.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.layout.is_empty()
    }

    /// Raw pointer to the backing buffer.
    #[inline]
    pub const fn as_ptr(&self) -> *const T {
        self.data.as_ptr()
    }

    /// Mutable raw pointer to the backing buffer.
    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.data.as_mut_ptr()
    }

    /// Backing slice covering all `num_blocks * block_stride` physical elements.
    #[inline]
    pub fn as_slice(&self) -> &[T] {
        self.data
    }

    /// Mutable backing slice covering all `num_blocks * block_stride` physical elements.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        self.data
    }

    /// Borrow logical element `(item, field)`.
    #[inline]
    pub fn get(&self, item: usize, field: usize) -> Option<&T> {
        let idx = self.layout.index(item, field).ok()?;
        self.data.get(idx)
    }

    /// Mutably borrow logical element `(item, field)`.
    #[inline]
    pub fn get_mut(&mut self, item: usize, field: usize) -> Option<&mut T> {
        let idx = self.layout.index(item, field).ok()?;
        self.data.get_mut(idx)
    }

    /// Borrow the contiguous `LANES`-wide SIMD lane array for `(block, field)`.
    #[inline]
    pub fn block_field(&self, block: usize, field: usize) -> Option<&[T; LANES]> {
        self.as_view().block_field(block, field)
    }

    /// Mutably borrow the contiguous `LANES`-wide SIMD lane array for `(block, field)`.
    #[inline]
    pub fn block_field_mut(&mut self, block: usize, field: usize) -> Option<&mut [T; LANES]> {
        let off = self.layout.block_field_offset(block, field).ok()?;
        let slice = self.data.get_mut(off..off + LANES)?;
        slice.try_into().ok()
    }

    /// Mutably view block `block` as a `(fields × LANES)` row-major [`MatrixViewMut`].
    #[inline]
    pub fn block_as_matrix_mut(&mut self, block: usize) -> Option<MatrixViewMut<'_, T>> {
        if block >= self.num_blocks() {
            return None;
        }

        if self.layout.fields() == 0 {
            return MatrixViewMut::from_row_major(&mut [], 0, LANES).ok();
        }

        let start = block * self.layout.block_stride();
        let end = start + self.layout.block_stride();
        let chunk = self.data.get_mut(start..end)?;

        MatrixViewMut::from_strided(
            chunk,
            self.layout.fields(),
            LANES,
            self.layout.field_stride() as isize,
            1,
        )
        .ok()
    }

    /// Split into two disjoint mutable AoSoA views before SIMD block `block`.
    ///
    /// # Errors
    ///
    /// Rejects `block > self.num_blocks()`.
    pub fn split_at_block(self, block: usize) -> Result<(Self, Self), ShapeError> {
        let total_blocks = self.num_blocks();

        if block > total_blocks {
            return Err(ShapeError::InvalidSlice {
                axis: 0,
                start: block,
                end: block,
                len: total_blocks,
            });
        }

        let left_len = (block * LANES).min(self.layout.len());
        let right_len = self.layout.len().saturating_sub(left_len);

        let left_layout = AoSoALayout::with_strides(
            left_len,
            self.layout.fields(),
            self.layout.block_stride(),
            self.layout.field_stride(),
        )?;

        let right_layout = AoSoALayout::with_strides(
            right_len,
            self.layout.fields(),
            self.layout.block_stride(),
            self.layout.field_stride(),
        )?;

        let split_elem = if self.layout.fields() == 0 {
            0
        } else {
            block * self.layout.block_stride()
        };

        let (left_data, right_data) = self.data.split_at_mut(split_elem);

        Ok((
            Self {
                data: left_data,
                layout: left_layout,
            },
            Self {
                data: right_data,
                layout: right_layout,
            },
        ))
    }

    /// Borrow disjoint mutable `(fields × LANES)` micro-panel blocks.
    #[inline]
    pub fn blocks_mut(&mut self) -> AoSoABlocksMut<'_, T, LANES> {
        self.reborrow().into_blocks_mut()
    }

    /// Consume the view and yield disjoint mutable `(fields × LANES)` micro-panel blocks.
    #[inline]
    pub fn into_blocks_mut(self) -> AoSoABlocksMut<'a, T, LANES> {
        let remaining = if self.is_empty() { None } else { Some(self) };

        AoSoABlocksMut { remaining }
    }

    /// Pack a `(len × fields)` AoS matrix into this AoSoA buffer.
    ///
    /// Inactive padding lanes in a partial final block are left untouched.
    ///
    /// # Errors
    ///
    /// Rejects a source matrix whose shape does not equal `(self.len(), self.fields())`.
    pub fn pack_from_matrix(&mut self, src: MatrixView<'_, T>) -> Result<(), ShapeError>
    where
        T: Copy,
    {
        check_shape((self.len(), self.fields()), src.shape())?;

        if self.is_empty() {
            return Ok(());
        }

        let num_blocks = self.num_blocks();
        let fields = self.fields();
        let total_items = self.len();

        for block in 0..num_blocks {
            let item_base = block * LANES;
            let active = (total_items - item_base).min(LANES);

            for field in 0..fields {
                if let Some(lanes) = self.block_field_mut(block, field) {
                    for (lane, slot) in lanes.iter_mut().enumerate().take(active) {
                        if let Some(&val) = src.get(item_base + lane, field) {
                            *slot = val;
                        }
                    }
                }
            }
        }

        Ok(())
    }

    /// Unpack logical `(item, field)` entries into a `(len × fields)` destination matrix.
    ///
    /// # Errors
    ///
    /// Rejects mismatched matrix dimensions.
    #[inline]
    pub fn unpack_to_matrix(&self, dst: &mut MatrixViewMut<'_, T>) -> Result<(), ShapeError>
    where
        T: Copy,
    {
        self.as_view().unpack_to_matrix(dst)
    }
}

impl<T, const LANES: usize> Index<(usize, usize)> for AoSoAViewMut<'_, T, LANES> {
    type Output = T;

    #[inline]
    fn index(&self, (item, field): (usize, usize)) -> &T {
        match self.get(item, field) {
            Some(val) => val,
            None => panic!("AoSoA index out of bounds"),
        }
    }
}

impl<T, const LANES: usize> IndexMut<(usize, usize)> for AoSoAViewMut<'_, T, LANES> {
    #[inline]
    fn index_mut(&mut self, (item, field): (usize, usize)) -> &mut T {
        match self.get_mut(item, field) {
            Some(val) => val,
            None => panic!("AoSoA index out of bounds"),
        }
    }
}

impl<'a, T, const LANES: usize> Iterator for AoSoABlocks<'a, T, LANES> {
    type Item = MatrixView<'a, T>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.front >= self.back {
            return None;
        }

        let block = self.front;
        self.front += 1;

        let view = AoSoAView {
            data: self.data,
            layout: self.layout,
        };

        view.block_as_matrix(block)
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

impl<T, const LANES: usize> DoubleEndedIterator for AoSoABlocks<'_, T, LANES> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        if self.front >= self.back {
            return None;
        }

        self.back -= 1;
        let block = self.back;

        let view = AoSoAView {
            data: self.data,
            layout: self.layout,
        };

        view.block_as_matrix(block)
    }
}

impl<T, const LANES: usize> ExactSizeIterator for AoSoABlocks<'_, T, LANES> {
    #[inline]
    fn len(&self) -> usize {
        self.back.saturating_sub(self.front)
    }
}

impl<T, const LANES: usize> FusedIterator for AoSoABlocks<'_, T, LANES> {}

impl<'a, T, const LANES: usize> Iterator for AoSoABlocksMut<'a, T, LANES> {
    type Item = MatrixViewMut<'a, T>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        let view = self.remaining.take()?;

        if view.is_empty() {
            return None;
        }

        let (head, tail) = view.split_at_block(1).ok()?;

        if !tail.is_empty() {
            self.remaining = Some(tail);
        }

        let fields = head.layout.fields();
        let field_stride = head.layout.field_stride() as isize;

        MatrixViewMut::from_strided(head.data, fields, LANES, field_stride, 1).ok()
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

impl<T, const LANES: usize> DoubleEndedIterator for AoSoABlocksMut<'_, T, LANES> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        let view = self.remaining.take()?;
        let blocks = view.num_blocks();

        if view.is_empty() || blocks == 0 {
            return None;
        }

        let (head, tail) = view.split_at_block(blocks - 1).ok()?;

        if !head.is_empty() {
            self.remaining = Some(head);
        }

        let fields = tail.layout.fields();
        let field_stride = tail.layout.field_stride() as isize;

        MatrixViewMut::from_strided(tail.data, fields, LANES, field_stride, 1).ok()
    }
}

impl<T, const LANES: usize> ExactSizeIterator for AoSoABlocksMut<'_, T, LANES> {
    #[inline]
    fn len(&self) -> usize {
        match &self.remaining {
            Some(v) if !v.is_empty() => v.num_blocks(),
            _ => 0,
        }
    }
}

impl<T, const LANES: usize> FusedIterator for AoSoABlocksMut<'_, T, LANES> {}

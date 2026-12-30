//! Shared and exclusive views of strided matrices and vectors.
//!
//! The private borrow module handles raw pointers and aliasing.
#![forbid(unsafe_code)]

mod aosoa;
mod batched;
mod chunks;
mod iter;
mod matrix;
mod matrix_mut;
mod tensor;
mod vector;

pub use aosoa::{AoSoABlocks, AoSoABlocksMut, AoSoAView, AoSoAViewMut};
pub use batched::{BatchedMatrices, BatchedMatricesMut, BatchedMatrixView, BatchedMatrixViewMut};
pub use chunks::{ColChunks, ColChunksMut, RowChunks, RowChunksMut, Tiles, TilesMut};
pub use tensor::{TensorView, TensorViewMut};

use super::borrow::{Elements, ElementsMut, Exclusive, Shared};

/// Immutable strided matrix borrow supporting positive, zero, and negative strides.
#[derive(Debug)]
#[must_use]
pub struct MatrixView<'a, T> {
    borrow: Shared<'a, T>,
}

impl<T> Copy for MatrixView<'_, T> {}

impl<T> Clone for MatrixView<'_, T> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

/// Exclusive strided matrix borrow supporting positive and negative injective strides.
#[derive(Debug)]
#[must_use]
pub struct MatrixViewMut<'a, T> {
    borrow: Exclusive<'a, T>,
}

/// Immutable strided 1D vector borrow.
#[derive(Debug)]
#[must_use]
pub struct VectorView<'a, T> {
    inner: MatrixView<'a, T>,
}

impl<T> Copy for VectorView<'_, T> {}

impl<T> Clone for VectorView<'_, T> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

/// Exclusive strided 1D vector borrow.
#[derive(Debug)]
#[must_use]
pub struct VectorViewMut<'a, T> {
    inner: MatrixViewMut<'a, T>,
}

/// Shared components in logical row-major order (vector index order).
#[must_use = "iterators do nothing unless consumed"]
pub struct ViewIter<'a, T> {
    inner: Elements<'a, T>,
}

impl<T> Clone for ViewIter<'_, T> {
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
        }
    }
}

/// Disjoint exclusive components in logical row-major order.
#[must_use = "iterators do nothing unless consumed"]
pub struct ViewIterMut<'a, T> {
    inner: ElementsMut<'a, T>,
}

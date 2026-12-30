#![cfg_attr(not(feature = "std"), no_std)]
#![deny(missing_docs)]
#![doc = include_str!("../README.md")]
#![deny(unsafe_op_in_unsafe_fn)]

#[cfg(feature = "alloc")]
extern crate alloc;

#[cfg(all(test, not(feature = "std")))]
extern crate std;

pub mod aligned;
mod borrow;
#[cfg(kani)]
mod kani_proofs;
pub mod layout;
mod storage;
pub mod view;

pub use aligned::{AlignedAllocError, CACHE_LINE_64, CACHE_LINE_128, PAGE_4K, PAGE_16K, ZeroInit};
#[cfg(feature = "alloc")]
pub use aligned::{AlignedBuf, CacheLine64Buf, CacheLine128Buf, Page4KBuf, Page16KBuf};
pub use layout::{
    AoSoALayout, Layout, LayoutError, Shape, ShapeError, Strides, TensorLayout, check_shape,
    checked_count,
};

/// Uniform error alias for view and storage shape/layout failures.
pub type Error = ShapeError;
pub use storage::MatrixLayout;
#[cfg(feature = "alloc")]
pub use storage::MatrixStorage;
pub use view::{
    AoSoABlocks, AoSoABlocksMut, AoSoAView, AoSoAViewMut, BatchedMatrices, BatchedMatricesMut,
    BatchedMatrixView, BatchedMatrixViewMut, ColChunks, ColChunksMut, MatrixView, MatrixViewMut,
    RowChunks, RowChunksMut, TensorView, TensorViewMut, Tiles, TilesMut, VectorView, VectorViewMut,
    ViewIter, ViewIterMut,
};

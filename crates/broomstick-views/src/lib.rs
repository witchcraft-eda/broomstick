#![cfg_attr(not(feature = "std"), no_std)]
#![deny(missing_docs)]
#![doc = include_str!("../README.md")]
#![deny(unsafe_op_in_unsafe_fn)]

#[cfg(feature = "alloc")]
extern crate alloc;

#[cfg(all(test, not(feature = "std")))]
extern crate std;

mod borrow;
#[cfg(kani)]
mod kani_proofs;
pub mod layout;
mod storage;
pub mod view;

pub use layout::{Layout, LayoutError, Shape, ShapeError, Strides, check_shape, checked_count};

/// Uniform error alias for view and storage shape/layout failures.
pub type Error = ShapeError;
pub use storage::MatrixLayout;
#[cfg(feature = "alloc")]
pub use storage::MatrixStorage;
pub use view::{MatrixView, MatrixViewMut, VectorView, VectorViewMut, ViewIter, ViewIterMut};

#![deny(missing_docs)]
#![doc = include_str!("../README.md")]
#![deny(unsafe_op_in_unsafe_fn)]

mod borrow;
pub mod layout;
mod storage;
pub mod view;

pub use layout::{Layout, LayoutError, Shape, ShapeError, Strides, check_shape, checked_count};
pub use storage::{MatrixLayout, MatrixStorage};
pub use view::{MatrixView, MatrixViewMut, VectorView, VectorViewMut, ViewIter, ViewIterMut};

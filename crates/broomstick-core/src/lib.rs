#![cfg_attr(not(feature = "std"), no_std)]
#![deny(missing_docs)]
#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]

//! ## Choosing a trait bound
//!
//! - [`Scalar`] covers sums and products, including subtraction and negation.
//! - [`Field`] adds division. [`Real`] adds ordering to a field.
//! - [`Arithmetic`] adds magnitude, conjugation, components and scaling for real or complex data.
//! - [`Elementary`] adds functions such as sine, logarithm and square root.
//! - [`Float`] combines real ordering and elementary functions with binary floating-point
//!   constants, classification and conversion through `f64`.

#[cfg(feature = "alloc")]
extern crate alloc;

#[cfg(all(test, not(feature = "std")))]
extern crate std;

pub mod branchless;
pub mod checked;
pub mod compensated;
mod field;
pub mod givens;
mod identity;
#[cfg(kani)]
mod kani_proofs;
pub mod math;
#[cfg_attr(feature = "std", allow(dead_code))]
pub(crate) mod no_std_math;
pub mod poly;
pub mod product;
pub mod scaled;
pub mod smooth;
pub mod special;
#[cfg(feature = "alloc")]
pub mod ticks;

pub use branchless::{BranchlessMask, BranchlessReal};
pub use compensated::{DoubleDouble, DoubleSingle};
pub use field::{Arithmetic, Conjugate, Elementary, Field, Float, Magnitude, Real, Scalar};
pub use givens::GivensRotation;
pub use identity::{One, Zero};
pub use math::{log_add_exp, log_sum_exp};
pub use product::ProductBounds;
pub use scaled::Scaled;

/// A linear coordinate stored in a canonical real representation.
///
/// Both conversions must preserve the stored value without rounding. For
/// multiplication and division the representation of the output must be
/// the product or quotient of the input representations. Implementations
/// may use those scalar operations directly, bypassing overloaded operators.
/// Affine points and nonlinear representations do not satisfy these laws.
pub trait Coordinate: Copy {
    /// Real precision used by the coordinate.
    type Repr: Float;

    /// Extract the canonical scalar.
    fn into_scalar(self) -> Self::Repr;

    /// Reconstruct the coordinate from its canonical scalar.
    fn from_scalar(value: Self::Repr) -> Self;
}

impl<T: Float> Coordinate for T {
    type Repr = T;

    fn into_scalar(self) -> T {
        self
    }

    fn from_scalar(value: T) -> Self {
        value
    }
}

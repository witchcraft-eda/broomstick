#![cfg_attr(not(feature = "std"), no_std)]
#![deny(missing_docs)]
#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]

//! ## Choosing a reduction
//!
//! [`sum`], [`dot`] and [`norm`] use compensated accumulation and allocate no buffers.
//! Use [`Accumulator`] to keep the correction across updates and [`SumExt`] for iterators.
//!
//! | Policy | When to use it |
//! | --- | --- |
//! | [`Neumaier`] | General use, especially cancellation between large terms. |
//! | [`WideNeumaier`] | Accumulate `f32` inputs in `f64`, then round once. |
//! | [`ExactSum`] | Double-double (~106-bit) compensation for condition numbers up to `κ ≈ 10^16`. |
//! | [`BlockedNeumaier`] | Four independent lanes when a different addition order is acceptable. |
//! | [`Kahan`] | Match a Kahan recurrence. It can lose small terms when the next term dominates. |
//! | [`Naive`] | Match ordinary left-to-right addition. |
//!
//! When products may overflow before cancellation, use [`ProductAccumulator`] or
//! [`hermitian_sum`] with [`Accuracy::Extended`].

#[cfg(all(test, not(feature = "std")))]
extern crate std;

mod accumulable;
mod accumulator;
mod algorithm;
mod dot;
mod iterator;
mod normalize;
mod online;
pub mod ozaki;
mod product;
mod reduction;
pub mod repro;
mod scaled;
mod stats;

pub use accumulable::{Accumulable, ProductAccumulable};
pub use accumulator::Accumulator;
pub use algorithm::{
    BlockedNeumaier, ExactSum, Kahan, Naive, Neumaier, SumAlgorithm, WideNeumaier,
};
pub use dot::{DotWithNorms, ScaledDot, adaptive_dot, dot2, scaled_dot_with_norms};
pub use iterator::SumExt;
pub use normalize::{NormalizeError, normalization_factors, normalize};
pub use online::{OnlineCovariance, OnlineStats};
pub use ozaki::{
    MAX_CRT_MODULI, OZAKI_II_MODULI, OzakiCrtMeta, OzakiCrtPlan, OzakiError, OzakiHalfMeta,
    OzakiI8Meta, ozaki_crt_split_i8_into, ozaki_reconstruct_bf16_into, ozaki_reconstruct_f16_into,
    ozaki_reconstruct_i8_into, ozaki_split_bf16_into, ozaki_split_f16_into, ozaki_split_i8_into,
};
pub use product::{ProductAccumulator, ProductElement};
pub use reduction::{Accuracy, dot, hermitian_sum, norm, norm2, sum};
pub use repro::{BinnedAccumulator, acc_dot, acc_sum, acc_sum_f32};
pub use scaled::{ScaledSum, scaled_mean, sum_products};
pub use stats::{rms, scaled_norm, sum_mapped};

/// Uniform error alias for slice length mismatches in this crate.
pub type Error = LengthMismatch;

/// Two inputs that must have the same number of elements differ in length.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("expected {expected} elements, got {actual}")]
pub struct LengthMismatch {
    /// Length of the first input.
    pub expected: usize,
    /// Length of the second input or destination.
    pub actual: usize,
}

impl LengthMismatch {
    /// Check the lengths before reading inputs or modifying a destination.
    ///
    /// # Errors
    ///
    /// Returns [`LengthMismatch`] with both lengths when they differ.
    #[inline]
    pub fn check(expected: usize, actual: usize) -> Result<(), Self> {
        if expected == actual {
            Ok(())
        } else {
            Err(Self { expected, actual })
        }
    }
}

/// SIMD implementations can feed independent lanes and combine them in order.
pub mod lanes {
    pub use crate::algorithm::BlockedCompensated;
}

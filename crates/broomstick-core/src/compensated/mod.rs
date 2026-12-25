//! Rounding corrections shared by the floating-point kernels.
//!
//! These operations extend precision within the exponent range of `f64`
//! ([`DoubleDouble`]) and `f32` ([`DoubleSingle`]). The error-free transforms
//! recover the exact rounding residual whenever both the result and residual
//! fit without overflow or subnormal underflow.

mod double_double;
mod double_single;

pub use double_double::DoubleDouble;
pub(crate) use double_double::{DD_LN_2, DD_PI};
pub use double_single::DoubleSingle;

use crate::Float;

/// Return the rounded sum and its error in either operand order (Knuth's `TwoSum`).
#[inline]
#[must_use]
pub fn two_sum<F: Float>(a: F, b: F) -> (F, F) {
    let sum = a + b;
    let v = sum - a;

    (sum, (a - (sum - v)) + (b - v))
}

/// Shorter form of [`two_sum`] when `|a| >= |b|` (Dekker's `FastTwoSum`).
#[inline]
#[must_use]
pub fn fast_two_sum<F: Float>(a: F, b: F) -> (F, F) {
    let sum = a + b;
    (sum, fast_sum_error(a, b, sum))
}

/// Recover the error of an existing sum with `|large| >= |small|`.
#[inline]
#[must_use]
pub fn fast_sum_error<F: Float>(large: F, small: F, sum: F) -> F {
    (large - sum) + small
}

/// Return the rounded product and the residual from a fused multiply-add.
#[inline]
#[must_use]
pub fn two_prod<F: Float>(a: F, b: F) -> (F, F) {
    let product = a * b;
    let error = if product == F::ZERO {
        product
    } else {
        a.mul_add(b, -product)
    };

    (product, error)
}

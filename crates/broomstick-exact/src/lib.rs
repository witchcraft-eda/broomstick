#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]
#![deny(missing_docs)]
#![doc = include_str!("../README.md")]

#[cfg(all(test, not(feature = "std")))]
extern crate std;

pub mod expansion;
pub mod int256;
#[cfg(kani)]
mod kani_proofs;
pub mod predicates;
pub mod quad_double;

pub use expansion::{
    Expansion, compress, compress_in_place, estimate, expansion_sign, expansion_sum,
    expansion_sum_zeroelim, fast_expansion_sum, fast_expansion_sum_zeroelim, fast_two_diff,
    fast_two_sum, grow_expansion, grow_expansion_zeroelim, negate_expansion, scale_expansion,
    scale_expansion_zeroelim, two_diff, two_prod, two_sum,
};
pub use int256::{
    I256, U256, cmp_rational_i128, det2x2_sign_i64, det2x2_sign_i128, det3x3_sign_i64,
    incircle2d_i64, mul_wide_i64, orient2d_i64, try_cmp_rational_i128,
};
pub use predicates::{
    Orientation, dot_diff_exact, incircle2d_exact, incircle2d_sign, insphere3d_exact,
    insphere3d_sign, orient2d_exact, orient2d_orientation, orient2d_sign, orient3d_exact,
    orient3d_sign, orient3d_vec_exact, triangle_solid_angle,
};
pub use quad_double::QuadDouble;

/// Errors returned by fallible exact arithmetic operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ExactError {
    /// Fixed-capacity stack expansion could not fit the result even after compression.
    #[error("expansion capacity exceeded: required {required}, capacity {capacity}")]
    CapacityExceeded {
        /// Number of components needed.
        required: usize,
        /// Fixed stack capacity available.
        capacity: usize,
    },
    /// Division or rational comparison received a zero denominator.
    #[error("division by zero")]
    DivisionByZero,
    /// Fixed-width integer operation overflowed its 256-bit range.
    #[error("256-bit integer arithmetic overflow")]
    Overflow,
}

#![cfg_attr(not(feature = "std"), no_std)]
#![doc = include_str!("../README.md")]
#![deny(missing_docs)]
#![deny(unsafe_op_in_unsafe_fn)]

//! Transformations write directly to the destination and allocate no buffers.
//! Scaling and affine operations use `f64` intermediates for both input types.
//! Reductions use four lanes, so their rounding order can differ from a serial sum.
//!
//! The separate NEON and portable Rust backends keep this crate usable on
//! stable Rust while `std::simd` remains nightly-only
//! ([rust-lang/rust#86656](https://github.com/rust-lang/rust/issues/86656)).

#[cfg(all(test, not(feature = "std")))]
extern crate std;

use broomstick_core::Float;

#[cfg(target_arch = "aarch64")]
mod neon;

mod portable;

#[cfg(target_arch = "aarch64")]
use neon as backend;
#[cfg(not(target_arch = "aarch64"))]
use portable as backend;

// Positive infinity has all exponent bits set and zero sign and fraction bits.
const F64_EXP_MASK: u64 = f64::INFINITY.to_bits();
const F32_EXP_MASK: u32 = f32::INFINITY.to_bits();

trait Kernels: Sized {
    fn linear(src: &[Self], dst: &mut [Self], scale: f64, divide: bool);
    fn affine(src: &[Self], dst: &mut [Self], scale: f64, offset: f64, inverse: bool);
    fn finite(src: &[Self]) -> bool;
    fn extrema(src: &[Self]) -> Option<(Self, Self)>;
    fn sum(src: &[Self]) -> Self;
    fn dot(a: &[Self], b: &[Self]) -> Self;
}

/// Scalar supported by the four-lane kernels. Implemented for f32 and f64.
#[expect(
    private_bounds,
    reason = "only checked entry points may invoke the kernels"
)]
pub trait SimdScalar: Kernels + Float {}

macro_rules! kernels {
    (
        $f:ty,
        $scale:ident, $affine:ident,
        $finite:ident, $extrema:ident,
        $sum:ident, $dot:ident $(,)?
    ) => {
        impl SimdScalar for $f {}

        impl Kernels for $f {
            #[inline]
            fn linear(src: &[Self], dst: &mut [Self], scale: f64, divide: bool) {
                backend::$scale(src, dst, scale, divide);
            }

            #[inline]
            fn affine(src: &[Self], dst: &mut [Self], scale: f64, offset: f64, inverse: bool) {
                backend::$affine(src, dst, scale, offset, inverse);
            }

            #[inline]
            fn finite(src: &[Self]) -> bool {
                backend::$finite(src)
            }

            #[inline]
            fn extrema(src: &[Self]) -> Option<(Self, Self)> {
                backend::$extrema(src)
            }

            #[inline]
            fn sum(src: &[Self]) -> Self {
                backend::$sum(src)
            }

            #[inline]
            fn dot(a: &[Self], b: &[Self]) -> Self {
                backend::$dot(a, b)
            }
        }
    };
}

kernels!(
    f32,
    linear_scale_f32,
    affine_f32,
    all_finite_f32,
    min_max_f32,
    sum_blocked_neumaier_f32,
    dot_blocked_neumaier_f32,
);

kernels!(
    f64,
    linear_scale_f64,
    affine_f64,
    all_finite_f64,
    min_max_f64,
    sum_blocked_neumaier_f64,
    dot_blocked_neumaier_f64,
);

pub use broomstick_sum::LengthMismatch;

/// Uniform error alias for slice length mismatches in this crate.
pub type Error = LengthMismatch;

/// Multiply each input by the scale with binary64 intermediates.
///
/// # Errors
///
/// A length mismatch leaves the destination unchanged.
#[inline]
pub fn scale_into<F: SimdScalar>(
    src: &[F],
    dst: &mut [F],
    scale: f64,
) -> Result<(), LengthMismatch> {
    LengthMismatch::check(src.len(), dst.len())?;
    F::linear(src, dst, scale, false);
    Ok(())
}

/// Divide by the supplied divisor directly, including IEEE division by zero.
///
/// # Errors
///
/// A length mismatch leaves the destination unchanged.
#[inline]
pub fn divide_into<F: SimdScalar>(
    src: &[F],
    dst: &mut [F],
    divisor: f64,
) -> Result<(), LengthMismatch> {
    LengthMismatch::check(src.len(), dst.len())?;
    F::linear(src, dst, divisor, true);
    Ok(())
}

/// Compute x × scale + offset for each input.
///
/// Reuse the output buffer across calls. No temporary allocation is needed.
///
/// # Errors
///
/// A length mismatch leaves the destination unchanged.
///
/// # Examples
///
/// ```
#[cfg_attr(
    any(doc, doctest),
    doc = "use broomstick_simd::{LengthMismatch, affine_into};"
)]
#[cfg_attr(
    not(any(doc, doctest)),
    doc = "use broomstick::simd::{LengthMismatch, affine_into};"
)]
///
/// fn main() -> Result<(), LengthMismatch> {
///     let mut fahrenheit = [0_f64; 2];
///     affine_into(&[0., 100.], &mut fahrenheit, 1.8, 32.)?;
///     assert_eq!(fahrenheit, [32., 212.]);
///     Ok(())
/// }
/// ```
#[inline]
pub fn affine_into<F: SimdScalar>(
    src: &[F],
    dst: &mut [F],
    scale: f64,
    offset: f64,
) -> Result<(), LengthMismatch> {
    LengthMismatch::check(src.len(), dst.len())?;
    F::affine(src, dst, scale, offset, false);
    Ok(())
}

/// Compute (x − offset) / scale for each input.
///
/// # Errors
///
/// A length mismatch leaves the destination unchanged.
#[inline]
pub fn inverse_affine_into<F: SimdScalar>(
    src: &[F],
    dst: &mut [F],
    scale: f64,
    offset: f64,
) -> Result<(), LengthMismatch> {
    LengthMismatch::check(src.len(), dst.len())?;
    F::affine(src, dst, scale, offset, true);
    Ok(())
}

/// Whether every element is finite.
pub fn all_finite<F: SimdScalar>(x: &[F]) -> bool {
    F::finite(x)
}

/// Extrema, ignoring NaNs unless all elements are NaN. Empty slices return None.
pub fn min_max<F: SimdScalar>(x: &[F]) -> Option<(F, F)> {
    F::extrema(x)
}

/// Sum with four independent compensation lanes.
pub fn sum_blocked_neumaier<F: SimdScalar>(x: &[F]) -> F {
    F::sum(x)
}

/// Four-lane compensated dot product of two equal-length slices.
///
/// # Errors
///
/// Returns [`LengthMismatch`] for unequal input lengths.
pub fn dot_blocked_neumaier<F: SimdScalar>(x: &[F], y: &[F]) -> Result<F, LengthMismatch> {
    LengthMismatch::check(x.len(), y.len())?;
    Ok(F::dot(x, y))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mismatch_is_atomic() {
        let mut y = [42f32; 2];
        let err = LengthMismatch {
            expected: 1,
            actual: 2,
        };

        assert_eq!(scale_into(&[1.], &mut y, 5.), Err(err));
        assert_eq!(divide_into(&[1.], &mut y, 2.), Err(err));
        assert_eq!(affine_into(&[1.], &mut y, 2., 3.), Err(err));
        assert_eq!(inverse_affine_into(&[1.], &mut y, 2., 3.), Err(err));
        assert_eq!(dot_blocked_neumaier(&[1.], &y), Err(err));
        assert_eq!(y, [42.; 2]);
    }

    #[test]
    fn forward_and_inverse() {
        let x = [-1., 0., 1., 2., 3.];
        let mut y = [0.; 5];
        let mut z = [0.; 5];

        affine_into(&x, &mut y, 2., 5.).unwrap();
        inverse_affine_into(&y, &mut z, 2., 5.).unwrap();

        assert_eq!(z, x);
        assert!(all_finite(&z));
        assert_eq!(min_max(&z), Some((-1., 3.)));
        assert_eq!(sum_blocked_neumaier(&z), 5.);
    }
}

#[cfg(all(test, target_arch = "aarch64"))]
mod parity_tests;

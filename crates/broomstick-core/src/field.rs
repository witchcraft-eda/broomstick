//! Arithmetic shared by numerical algorithms.

use core::ops::{AddAssign, Div, DivAssign, MulAssign, Neg, Sub, SubAssign};

use crate::{One, Zero};

pub use elementary::Elementary;
pub use real::Float;

/// Values with closed addition, subtraction, multiplication and negation.
pub trait Scalar: Copy + Zero + One + Sub<Output = Self> + Neg<Output = Self> {}

impl<T> Scalar for T where T: Copy + Zero + One + Sub<Output = T> + Neg<Output = T> {}

/// Closed division. Implement explicitly for field arithmetic. Integer
/// truncating division does not satisfy this contract.
pub trait Field: Scalar + Div<Output = Self> {}

/// Ordered real arithmetic without a machine representation requirement.
pub trait Real: Field + PartialOrd {}

impl<T: Field + PartialOrd> Real for T {}

/// Conjugation is the identity for real scalars.
pub trait Conjugate: Sized {
    /// Return the complex conjugate.
    fn conj(self) -> Self;
}

/// Size of a scalar, measured in its real component type.
pub trait Magnitude: Sized {
    /// Result precision of the magnitude.
    type Real: Float;

    /// Euclidean magnitude.
    fn abs(self) -> Self::Real;

    /// Squared magnitude. Can overflow even for a finite magnitude.
    fn abs_sq(self) -> Self::Real;
}

/// Operations shared by floating-point algorithms over real and complex values.
/// Storage, assignment, and thread-safety requirements live here so that a
/// user-defined field need only supply ordinary arithmetic.
pub trait Arithmetic:
    Field
    + Conjugate
    + Magnitude
    + Default
    + PartialEq
    + core::fmt::Debug
    + Send
    + Sync
    + 'static
    + AddAssign
    + SubAssign
    + MulAssign
    + DivAssign
{
    /// Return whether every component is finite.
    fn is_finite(self) -> bool;

    /// Embed a real value with zero imaginary component.
    fn from_real(re: Self::Real) -> Self;

    /// Extract the real component.
    fn real(self) -> Self::Real;

    /// Extract the imaginary component, or zero for a real number.
    fn imag(self) -> Self::Real;

    /// Multiply each component by the real factor `s`.
    fn scale(self, s: Self::Real) -> Self;

    /// Multiply each component by `factor / divisor` without rounding the
    /// intermediate product or ratio into the scalar's limited exponent range.
    fn scale_ratio(self, factor: Self::Real, divisor: Self::Real) -> Self;

    /// Compute `self * a + b` using fused multiply-add operations on real components.
    fn mul_add(self, a: Self, b: Self) -> Self;
}

// Forward directly to the primitive operation without widening single precision.
macro_rules! forward_unary {
    ($ty:ty, $($method:ident),+ $(,)?) => {
        $(
            #[inline]
            fn $method(self) -> Self {
                <$ty>::$method(self)
            }
        )+
    };
}

// Forward to pure-Rust f64 helpers when `feature = "std"` is disabled.
#[cfg(not(feature = "std"))]
macro_rules! forward_no_std_unary {
    ($ty:ty, $($method:ident => $func:ident),+ $(,)?) => {
        $(
            #[inline]
            fn $method(self) -> Self {
                crate::no_std_math::$func(self as f64) as $ty
            }
        )+
    };
}

mod elementary;
mod real;

macro_rules! impl_scalar_field {
    ($ty:ty, $mul_add_fn:path) => {
        impl Field for $ty {}

        impl Conjugate for $ty {
            #[inline]
            fn conj(self) -> Self {
                self
            }
        }

        impl Magnitude for $ty {
            type Real = $ty;

            #[inline]
            fn abs(self) -> Self::Real {
                <$ty>::abs(self)
            }

            #[inline]
            fn abs_sq(self) -> Self::Real {
                self * self
            }
        }

        impl Arithmetic for $ty {
            #[inline]
            fn is_finite(self) -> bool {
                <$ty>::is_finite(self)
            }

            #[inline]
            fn from_real(re: Self::Real) -> Self {
                re
            }

            #[inline]
            fn real(self) -> Self::Real {
                self
            }

            #[inline]
            fn imag(self) -> Self::Real {
                0.0
            }

            #[inline]
            fn scale_ratio(self, factor: Self, divisor: Self) -> Self {
                use super::scaled::Scaled;

                if divisor.is_finite() && divisor != 0.0 && self.abs() == divisor.abs() {
                    return if self == divisor { factor } else { -factor };
                }

                Scaled::new(self)
                    .product(Scaled::new(factor))
                    .ratio(Scaled::new(divisor))
            }

            #[inline]
            fn scale(self, s: Self::Real) -> Self {
                self * s
            }

            #[inline]
            fn mul_add(self, a: Self, b: Self) -> Self {
                #[cfg(feature = "std")]
                {
                    <$ty>::mul_add(self, a, b)
                }
                #[cfg(not(feature = "std"))]
                {
                    $mul_add_fn(self, a, b)
                }
            }
        }
    };
}

impl_scalar_field!(f32, crate::no_std_math::f32_mul_add);
impl_scalar_field!(f64, crate::no_std_math::f64_mul_add);

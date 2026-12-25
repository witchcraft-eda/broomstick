//! Additive and multiplicative identities for scalars and typed quantities.

use core::ops::{Add, Mul};

/// A value with an additive identity. Affine points have no additive zero.
pub trait Zero: Sized + Add<Output = Self> {
    /// Additive identity, also usable in constants.
    const ZERO: Self;

    /// Return [`Self::ZERO`].
    #[inline]
    fn zero() -> Self {
        Self::ZERO
    }

    /// Tests for exact zero, including any derivative components.
    fn is_zero(&self) -> bool;
}

/// A value with a multiplicative identity and closed multiplication.
pub trait One: Sized + Mul<Output = Self> {
    /// Multiplicative identity, also usable in constants.
    const ONE: Self;

    /// Return [`Self::ONE`].
    #[inline]
    fn one() -> Self {
        Self::ONE
    }

    /// Tests for exact unity, including any derivative components.
    fn is_one(&self) -> bool;
}

macro_rules! identities {
    ($zero:literal, $one:literal; $($ty:ty),+) => {
        $(
            impl Zero for $ty {
                const ZERO: Self = $zero;

                #[inline]
                fn is_zero(&self) -> bool {
                    *self == Self::ZERO
                }
            }

            impl One for $ty {
                const ONE: Self = $one;

                #[inline]
                fn is_one(&self) -> bool {
                    *self == Self::ONE
                }
            }
        )+
    };
}

identities!(0.0, 1.0; f32, f64);
identities!(0, 1; i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize);

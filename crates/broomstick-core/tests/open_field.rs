//! A downstream field can participate without kernel or reduction support.

use std::ops::*;

use broomstick_core::{Arithmetic, Conjugate, Field, Magnitude, One, Zero};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Sample(f64);

macro_rules! binary {
    ($trait:ident, $op:ident, $assign_trait:ident, $assign:ident) => {
        impl $trait for Sample {
            type Output = Self;

            fn $op(self, other: Self) -> Self {
                Self(self.0.$op(other.0))
            }
        }

        impl $assign_trait for Sample {
            fn $assign(&mut self, other: Self) {
                self.0.$assign(other.0);
            }
        }
    };
}

binary!(Add, add, AddAssign, add_assign);
binary!(Sub, sub, SubAssign, sub_assign);
binary!(Mul, mul, MulAssign, mul_assign);
binary!(Div, div, DivAssign, div_assign);

impl Neg for Sample {
    type Output = Self;

    fn neg(self) -> Self {
        Self(-self.0)
    }
}

impl Zero for Sample {
    const ZERO: Self = Self(0.);

    fn is_zero(&self) -> bool {
        *self == Self::ZERO
    }
}

impl One for Sample {
    const ONE: Self = Self(1.);

    fn is_one(&self) -> bool {
        *self == Self::ONE
    }
}

impl Field for Sample {}

impl Conjugate for Sample {
    fn conj(self) -> Self {
        self
    }
}

impl Magnitude for Sample {
    type Real = f64;

    fn abs(self) -> f64 {
        self.0.abs()
    }

    fn abs_sq(self) -> f64 {
        self.0 * self.0
    }
}

impl Arithmetic for Sample {
    fn is_finite(self) -> bool {
        self.0.is_finite()
    }

    fn from_real(x: f64) -> Self {
        Self(x)
    }

    fn real(self) -> f64 {
        self.0
    }

    fn imag(self) -> f64 {
        0.
    }

    fn scale(self, s: f64) -> Self {
        Self(self.0 * s)
    }

    fn scale_ratio(self, s: f64, d: f64) -> Self {
        Self(self.0.scale_ratio(s, d))
    }

    fn mul_add(self, a: Self, b: Self) -> Self {
        Self(self.0.mul_add(a.0, b.0))
    }
}

#[test]
fn field_accepts_a_downstream_scalar() {
    fn energy<T: Magnitude + Copy>(values: &[T]) -> T::Real {
        values.iter().fold(T::Real::ZERO, |sum, x| sum + x.abs_sq())
    }

    assert_eq!(energy(&[Sample(-3.), Sample(4.)]), 25.);
}

#[test]
fn scalar_does_not_require_field_division_or_floating_point_operations() {
    fn difference_of_squares<T: broomstick_core::Scalar>(a: T, b: T) -> T {
        (a - b) * (a + b)
    }

    assert_eq!(difference_of_squares(7_i64, 5), 24);
}

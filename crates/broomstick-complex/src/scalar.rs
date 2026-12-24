//! Mixed real and complex arithmetic. Addition and subtraction apply to
//! dimensionless values. Multiplication also scales quantity coordinates.

use core::ops::{Add, AddAssign, Div, Mul, Sub, SubAssign};

use super::{Complex, ComplexFactor, Float};

impl<T: Float> Add<T> for Complex<T> {
    type Output = Self;

    #[inline]
    fn add(self, rhs: T) -> Self {
        Self::new(self.re + rhs, self.im)
    }
}

impl<T: Float> Sub<T> for Complex<T> {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: T) -> Self {
        Self::new(self.re - rhs, self.im)
    }
}

impl<T: Float> AddAssign<T> for Complex<T> {
    #[inline]
    fn add_assign(&mut self, rhs: T) {
        self.re += rhs;
    }
}

impl<T: Float> SubAssign<T> for Complex<T> {
    #[inline]
    fn sub_assign(&mut self, rhs: T) {
        self.re -= rhs;
    }
}

macro_rules! borrowed_offset {
    ($op:ident, $method:ident, $assign:ident, $assign_method:ident) => {
        impl<T: Float> $op<T> for &Complex<T> {
            type Output = Complex<T>;

            fn $method(self, rhs: T) -> Self::Output {
                (*self).$method(rhs)
            }
        }

        impl<T: Float> $op<&T> for Complex<T> {
            type Output = Self;

            fn $method(self, rhs: &T) -> Self {
                self.$method(*rhs)
            }
        }

        impl<T: Float> $op<&T> for &Complex<T> {
            type Output = Complex<T>;

            fn $method(self, rhs: &T) -> Self::Output {
                (*self).$method(*rhs)
            }
        }

        impl<T: Float> $assign<&T> for Complex<T> {
            fn $assign_method(&mut self, rhs: &T) {
                self.$assign_method(*rhs);
            }
        }
    };
}

borrowed_offset!(Add, add, AddAssign, add_assign);
borrowed_offset!(Sub, sub, SubAssign, sub_assign);

// The scalar on the left must be a concrete primitive under Rust's orphan rules.
macro_rules! borrowed_left {
    ($ty:ty, $op:ident, $method:ident) => {
        impl<Q: Copy> $op<&Complex<Q>> for $ty
        where
            $ty: $op<Complex<Q>>,
        {
            type Output = <$ty as $op<Complex<Q>>>::Output;

            fn $method(self, rhs: &Complex<Q>) -> Self::Output {
                self.$method(*rhs)
            }
        }

        impl<Q> $op<Complex<Q>> for &$ty
        where
            $ty: $op<Complex<Q>>,
        {
            type Output = <$ty as $op<Complex<Q>>>::Output;

            fn $method(self, rhs: Complex<Q>) -> Self::Output {
                (*self).$method(rhs)
            }
        }

        impl<Q: Copy> $op<&Complex<Q>> for &$ty
        where
            $ty: $op<Complex<Q>>,
        {
            type Output = <$ty as $op<Complex<Q>>>::Output;

            fn $method(self, rhs: &Complex<Q>) -> Self::Output {
                (*self).$method(*rhs)
            }
        }
    };
}

macro_rules! scalar_ops {
    ($ty:ty) => {
        // The general scaling operators already handle factors by reference.
        impl ComplexFactor for &$ty {}

        impl Add<Complex<$ty>> for $ty {
            type Output = Complex<$ty>;

            fn add(self, rhs: Complex<$ty>) -> Self::Output {
                rhs + self
            }
        }

        impl Sub<Complex<$ty>> for $ty {
            type Output = Complex<$ty>;

            fn sub(self, rhs: Complex<$ty>) -> Self::Output {
                Complex::new(self - rhs.re, -rhs.im)
            }
        }

        impl<Q> Mul<Complex<Q>> for $ty
        where
            $ty: Mul<Q>,
        {
            type Output = Complex<<$ty as Mul<Q>>::Output>;

            fn mul(self, rhs: Complex<Q>) -> Self::Output {
                rhs.map(|q| self * q)
            }
        }

        impl Div<Complex<$ty>> for $ty {
            type Output = Complex<$ty>;

            fn div(self, rhs: Complex<$ty>) -> Self::Output {
                Complex::from(self) / rhs
            }
        }

        borrowed_left!($ty, Add, add);
        borrowed_left!($ty, Sub, sub);
        borrowed_left!($ty, Mul, mul);
        borrowed_left!($ty, Div, div);
    };
}

scalar_ops!(f32);
scalar_ops!(f64);

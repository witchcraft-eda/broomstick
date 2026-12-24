use broomstick_core::{Arithmetic, Conjugate, Elementary, Field, Float, Magnitude};

use crate::Complex;

impl<T: Float> Field for Complex<T> {}

impl<T: Float> Conjugate for Complex<T> {
    #[inline]
    fn conj(self) -> Self {
        Complex {
            re: self.re,
            im: -self.im,
        }
    }
}

impl<T: Float> Magnitude for Complex<T> {
    type Real = T;

    #[inline]
    fn abs(self) -> Self::Real {
        self.re.hypot(self.im)
    }

    #[inline]
    fn abs_sq(self) -> Self::Real {
        self.re.mul_add(self.re, self.im * self.im)
    }
}

impl<T: Float> Arithmetic for Complex<T> {
    #[inline]
    fn is_finite(self) -> bool {
        self.re.is_finite() && self.im.is_finite()
    }

    #[inline]
    fn from_real(re: Self::Real) -> Self {
        Complex { re, im: T::ZERO }
    }

    #[inline]
    fn real(self) -> Self::Real {
        self.re
    }

    #[inline]
    fn imag(self) -> Self::Real {
        self.im
    }

    #[inline]
    fn scale_ratio(self, factor: Self::Real, divisor: Self::Real) -> Self {
        Complex {
            re: self.re.scale_ratio(factor, divisor),
            im: self.im.scale_ratio(factor, divisor),
        }
    }

    #[inline]
    fn scale(self, s: Self::Real) -> Self {
        Complex {
            re: self.re * s,
            im: self.im * s,
        }
    }

    #[inline]
    fn mul_add(self, a: Self, b: Self) -> Self {
        let re = self.re.mul_add(a.re, (-self.im).mul_add(a.im, b.re));
        let im = self.re.mul_add(a.im, self.im.mul_add(a.re, b.im));

        Complex { re, im }
    }
}

macro_rules! forward_unary {
    ($($method:ident),+ $(,)?) => {
        $(
            #[inline]
            fn $method(self) -> Self {
                Complex::$method(self)
            }
        )+
    };
}

impl<T: Float> Elementary for Complex<T> {
    forward_unary!(sin, cos, tan, asin, acos, atan);
    forward_unary!(sinh, cosh, tanh, asinh, acosh, atanh);
    forward_unary!(exp, exp2, exp_m1, ln, ln_1p, log2, log10);
    forward_unary!(recip, sqrt, cbrt);

    #[inline]
    fn sin_cos(self) -> (Self, Self) {
        self.sin_cos()
    }

    #[inline]
    fn sinh_cosh(self) -> (Self, Self) {
        self.sinh_cosh()
    }

    #[inline]
    fn powi(self, exponent: i32) -> Self {
        self.powi(exponent)
    }

    #[inline]
    fn powf(self, exponent: Self::Real) -> Self {
        self.powf(exponent)
    }

    #[inline]
    fn log(self, base: Self::Real) -> Self {
        self.log(base)
    }
}

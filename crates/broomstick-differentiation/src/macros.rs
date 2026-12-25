//! Internal macros shared across [`crate::dual`], [`crate::jet`], and
//! [`crate::hyper_dual`] to eliminate trait-forwarding and scalar-operator
//! boilerplate.

macro_rules! impl_elementary_forward {
    ([$($gen:tt)*] for $ty:ty => $inherent:ident) => {
        impl<$($gen)*> broomstick_core::Elementary for $ty {
            #[inline]
            fn sin(self) -> Self {
                $inherent::sin(self)
            }

            #[inline]
            fn cos(self) -> Self {
                $inherent::cos(self)
            }

            #[inline]
            fn tan(self) -> Self {
                $inherent::tan(self)
            }

            #[inline]
            fn sin_cos(self) -> (Self, Self) {
                $inherent::sin_cos(self)
            }

            #[inline]
            fn asin(self) -> Self {
                $inherent::asin(self)
            }

            #[inline]
            fn acos(self) -> Self {
                $inherent::acos(self)
            }

            #[inline]
            fn atan(self) -> Self {
                $inherent::atan(self)
            }

            #[inline]
            fn sinh(self) -> Self {
                $inherent::sinh(self)
            }

            #[inline]
            fn cosh(self) -> Self {
                $inherent::cosh(self)
            }

            #[inline]
            fn sinh_cosh(self) -> (Self, Self) {
                $inherent::sinh_cosh(self)
            }

            #[inline]
            fn tanh(self) -> Self {
                $inherent::tanh(self)
            }

            #[inline]
            fn asinh(self) -> Self {
                $inherent::asinh(self)
            }

            #[inline]
            fn acosh(self) -> Self {
                $inherent::acosh(self)
            }

            #[inline]
            fn atanh(self) -> Self {
                $inherent::atanh(self)
            }

            #[inline]
            fn recip(self) -> Self {
                $inherent::recip(self)
            }

            #[inline]
            fn powi(self, exponent: i32) -> Self {
                $inherent::powi(self, exponent)
            }

            #[inline]
            fn powf(self, exponent: Self::Real) -> Self {
                $inherent::powf_real(self, exponent)
            }

            #[inline]
            fn exp(self) -> Self {
                $inherent::exp(self)
            }

            #[inline]
            fn exp2(self) -> Self {
                $inherent::exp2(self)
            }

            #[inline]
            fn exp_m1(self) -> Self {
                $inherent::exp_m1(self)
            }

            #[inline]
            fn ln(self) -> Self {
                $inherent::ln(self)
            }

            #[inline]
            fn ln_1p(self) -> Self {
                $inherent::ln_1p(self)
            }

            #[inline]
            fn log(self, base: Self::Real) -> Self {
                $inherent::log(self, base)
            }

            #[inline]
            fn log2(self) -> Self {
                $inherent::log2(self)
            }

            #[inline]
            fn log10(self) -> Self {
                $inherent::log10(self)
            }

            #[inline]
            fn sqrt(self) -> Self {
                $inherent::sqrt(self)
            }

            #[inline]
            fn cbrt(self) -> Self {
                $inherent::cbrt(self)
            }
        }
    };
}

macro_rules! impl_ad_traits {
    (
        ty = $ty:ty,
        inherent = $inherent:ident,
        real = $f:ident,
        copy_generics = [$($cgen:tt)*],
        float_generics = [$($fgen:tt)*],
        is_finite = |$s_fin:ident| $is_finite:expr,
        scale_ratio = |$s_sr:ident, $num:ident, $den:ident| $scale_ratio:expr $(,)?
    ) => {
        impl<$($cgen)*> broomstick_core::Conjugate for $ty {
            #[inline]
            fn conj(self) -> Self {
                self
            }
        }

        impl<$($fgen)*> broomstick_core::Magnitude for $ty {
            type Real = $f;

            #[inline]
            fn abs(self) -> $f {
                broomstick_core::Magnitude::abs(self.value)
            }

            #[inline]
            fn abs_sq(self) -> $f {
                self.value * self.value
            }
        }

        impl<$($fgen)*> broomstick_core::Arithmetic for $ty {
            #[inline]
            fn is_finite(self) -> bool {
                let $s_fin = self;
                $is_finite
            }

            #[inline]
            fn from_real(re: $f) -> Self {
                Self::constant(re)
            }

            #[inline]
            fn real(self) -> $f {
                self.value
            }

            #[inline]
            fn imag(self) -> $f {
                $f::ZERO
            }

            #[inline]
            fn scale(self, s: $f) -> Self {
                self.scale_scalar(s)
            }

            #[inline]
            fn scale_ratio(self, factor: $f, divisor: $f) -> Self {
                let ($s_sr, $num, $den) = (self, factor, divisor);
                $scale_ratio
            }

            #[inline]
            fn mul_add(self, a: Self, b: Self) -> Self {
                $inherent::mul_add(self, a, b)
            }
        }
    };
}

macro_rules! impl_right_scalar_ops {
    ([$($gen:tt)*] for $ty:ty, scalar = $f:ident) => {
        impl<$($gen)*> core::ops::Add<$f> for $ty {
            type Output = Self;

            #[inline]
            fn add(self, rhs: $f) -> Self {
                Self {
                    value: self.value + rhs,
                    ..self
                }
            }
        }

        impl<$($gen)*> core::ops::Sub<$f> for $ty {
            type Output = Self;

            #[inline]
            fn sub(self, rhs: $f) -> Self {
                Self {
                    value: self.value - rhs,
                    ..self
                }
            }
        }

        impl<$($gen)*> core::ops::Mul<$f> for $ty {
            type Output = Self;

            #[inline]
            fn mul(self, rhs: $f) -> Self {
                self.scale_scalar(rhs)
            }
        }

        impl<$($gen)*> core::ops::Div<$f> for $ty {
            type Output = Self;

            #[inline]
            fn div(self, rhs: $f) -> Self {
                self.div_scalar(rhs)
            }
        }

        impl<$($gen)*> core::ops::AddAssign<$f> for $ty {
            #[inline]
            fn add_assign(&mut self, rhs: $f) {
                self.value += rhs;
            }
        }

        impl<$($gen)*> core::ops::SubAssign<$f> for $ty {
            #[inline]
            fn sub_assign(&mut self, rhs: $f) {
                self.value -= rhs;
            }
        }

        impl<$($gen)*> core::ops::MulAssign<$f> for $ty {
            #[inline]
            fn mul_assign(&mut self, rhs: $f) {
                *self = self.scale_scalar(rhs);
            }
        }

        impl<$($gen)*> core::ops::DivAssign<$f> for $ty {
            #[inline]
            fn div_assign(&mut self, rhs: $f) {
                *self = self.div_scalar(rhs);
            }
        }
    };
}

macro_rules! impl_left_scalar_ops {
    ($($f:ty => [$($gen:tt)*] $ty:ty : $ctor:ident),+ $(,)?) => {
        $(
            impl<$($gen)*> core::ops::Add<$ty> for $f {
                type Output = $ty;

                #[inline]
                fn add(self, rhs: $ty) -> $ty {
                    $ctor {
                        value: self + rhs.value,
                        ..rhs
                    }
                }
            }

            impl<$($gen)*> core::ops::Sub<$ty> for $f {
                type Output = $ty;

                #[inline]
                fn sub(self, rhs: $ty) -> $ty {
                    let neg = -rhs;

                    $ctor {
                        value: self - rhs.value,
                        ..neg
                    }
                }
            }

            impl<$($gen)*> core::ops::Mul<$ty> for $f {
                type Output = $ty;

                #[inline]
                fn mul(self, rhs: $ty) -> $ty {
                    rhs.scale_scalar(self)
                }
            }

            impl<$($gen)*> core::ops::Div<$ty> for $f {
                type Output = $ty;

                #[inline]
                fn div(self, rhs: $ty) -> $ty {
                    rhs.left_div_scalar(self)
                }
            }
        )+
    };
}

pub(crate) use {
    impl_ad_traits, impl_elementary_forward, impl_left_scalar_ops, impl_right_scalar_ops,
};

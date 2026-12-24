//! Elementary functions shared by real and complex scalars.

use super::Arithmetic;

/// Elementary functions on real and complex values.
///
/// Real arguments use real domains. Complex arguments select principal values.
/// For example, the real cube root of -8 is -2, while its principal complex
/// cube root has positive real part. Angles are in radians.
///
/// # Examples
///
/// ```
#[cfg_attr(any(doc, doctest), doc = "use broomstick_core::Elementary;")]
#[cfg_attr(not(any(doc, doctest)), doc = "use broomstick::core::Elementary;")]
///
/// fn saturate<T: Elementary>(x: T) -> T {
///     x.tanh()
/// }
///
/// assert_eq!(saturate(0.0_f32), 0.0);
/// assert_eq!(saturate(0.0_f64), 0.0);
/// ```
pub trait Elementary: Arithmetic {
    /// Compute the sine of an angle in radians.
    fn sin(self) -> Self;

    /// Compute the cosine of an angle in radians.
    fn cos(self) -> Self;

    /// Compute the tangent of an angle in radians.
    fn tan(self) -> Self;

    /// Return the sine and cosine of an angle in radians.
    fn sin_cos(self) -> (Self, Self);

    /// Principal inverse sine. Real inputs outside `[-1, 1]` return NaN.
    fn asin(self) -> Self;

    /// Principal inverse cosine. Real inputs outside `[-1, 1]` return NaN.
    fn acos(self) -> Self;

    /// Principal inverse tangent, with complex poles at ±i.
    fn atan(self) -> Self;

    /// Compute the hyperbolic sine.
    fn sinh(self) -> Self;

    /// Compute the hyperbolic cosine.
    fn cosh(self) -> Self;

    /// Return the hyperbolic sine and cosine, in that order.
    #[inline]
    fn sinh_cosh(self) -> (Self, Self) {
        (self.sinh(), self.cosh())
    }

    /// Compute the hyperbolic tangent.
    fn tanh(self) -> Self;

    /// Compute the inverse hyperbolic sine.
    fn asinh(self) -> Self;

    /// Principal inverse hyperbolic cosine. Real inputs below one return NaN.
    fn acosh(self) -> Self;

    /// Principal inverse hyperbolic tangent. Real inputs outside `[-1, 1]` return NaN.
    fn atanh(self) -> Self;

    /// Compute the reciprocal.
    fn recip(self) -> Self;

    /// Raise this value to an integer power. A zero exponent returns one.
    fn powi(self, exponent: i32) -> Self;

    /// Raise this value to a real power.
    fn powf(self, exponent: Self::Real) -> Self;

    /// Raise Euler's number to this power.
    fn exp(self) -> Self;

    /// Raise two to this power.
    fn exp2(self) -> Self;

    /// Compute `exp(self) - 1` accurately near zero.
    fn exp_m1(self) -> Self;

    /// Compute the natural logarithm.
    fn ln(self) -> Self;

    /// Compute `ln(1 + self)` accurately near zero.
    fn ln_1p(self) -> Self;

    /// Compute the logarithm in the given base.
    fn log(self, base: Self::Real) -> Self;

    /// Compute the base-two logarithm.
    fn log2(self) -> Self;

    /// Compute the base-ten logarithm.
    fn log10(self) -> Self;

    /// Compute the square root, yielding NaN for negative real scalars.
    fn sqrt(self) -> Self;

    /// Compute the real cube root or the principal complex cube root.
    fn cbrt(self) -> Self;
}

/// Forward to the corresponding inherent methods on both scalar families.
macro_rules! elementary_methods {
    ($ty:ty) => {
        forward_unary!($ty, sin, cos, tan, asin, acos, atan);
        forward_unary!($ty, sinh, cosh, tanh, asinh, acosh, atanh);
        forward_unary!($ty, recip);
        forward_unary!($ty, exp, exp2, exp_m1);
        forward_unary!($ty, ln, ln_1p, log2, log10);
        forward_unary!($ty, sqrt, cbrt);

        #[inline]
        fn sin_cos(self) -> (Self, Self) {
            <$ty>::sin_cos(self)
        }

        #[inline]
        fn powf(self, exponent: Self::Real) -> Self {
            <$ty>::powf(self, exponent)
        }

        #[inline]
        fn log(self, base: Self::Real) -> Self {
            <$ty>::log(self, base)
        }
    };
}

macro_rules! real_elementary {
    ($ty:ty) => {
        impl Elementary for $ty {
            elementary_methods!($ty);

            #[inline]
            fn powi(self, exponent: i32) -> Self {
                if exponent.unsigned_abs() <= 4 {
                    let value = self.powi(exponent);
                    // Negative powers can overflow before reciprocation.
                    if exponent >= 0 || value != 0.0 {
                        return value;
                    }
                }

                // Every i32 is exact in f64. Evaluate the signed power directly
                // so repeated squaring cannot amplify early rounding errors.
                f64::from(self).powf(f64::from(exponent)) as $ty
            }
        }
    };
}

real_elementary!(f32);
real_elementary!(f64);

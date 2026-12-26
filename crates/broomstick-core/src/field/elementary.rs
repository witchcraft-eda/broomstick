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
#[cfg(feature = "std")]
macro_rules! elementary_methods {
    (f32) => {
        forward_unary!(f32, sin, cos, tan, asin, acos, atan);
        forward_unary!(f32, sinh, cosh, tanh, asinh, acosh);
        forward_unary!(f32, recip);
        forward_unary!(f32, exp, exp2);
        forward_unary!(f32, ln, ln_1p, log2, log10);
        forward_unary!(f32, sqrt, cbrt);

        #[inline]
        fn exp_m1(self) -> Self {
            // Windows UCRT `expm1f` reaches 2 ULP error around `x = 0.35`; evaluating in
            // `f64` preserves signed zero/special values and guarantees `<= 1 ULP` everywhere.
            f64::from(self).exp_m1() as f32
        }

        #[inline]
        fn atanh(self) -> Self {
            if self.is_nan() {
                self
            } else {
                f32::atanh(self.abs()).copysign(self)
            }
        }

        #[inline]
        fn sin_cos(self) -> (Self, Self) {
            f32::sin_cos(self)
        }

        #[inline]
        fn powf(self, exponent: Self::Real) -> Self {
            f32::powf(self, exponent)
        }

        #[inline]
        fn log(self, base: Self::Real) -> Self {
            f32::log(self, base)
        }
    };
    (f64) => {
        forward_unary!(f64, sin, cos, tan, asin, acos, atan);
        forward_unary!(f64, sinh, cosh, tanh, asinh, acosh);
        forward_unary!(f64, recip);
        forward_unary!(f64, exp, exp2, exp_m1);
        forward_unary!(f64, ln, ln_1p, log2, log10);
        forward_unary!(f64, sqrt, cbrt);

        #[inline]
        fn atanh(self) -> Self {
            // Rust `std` evaluates `0.5 * ((2x)/(1 - x)).ln_1p()` without folding sign,
            // losing a half-ULP in `1 - x` at `x = -1.0.next_up()` (an error of 0.5*ln(2)).
            // Exploiting odd symmetry guarantees full accuracy near both ±1 endpoints.
            if self.is_nan() {
                self
            } else {
                f64::atanh(self.abs()).copysign(self)
            }
        }

        #[inline]
        fn sin_cos(self) -> (Self, Self) {
            f64::sin_cos(self)
        }

        #[inline]
        fn powf(self, exponent: Self::Real) -> Self {
            f64::powf(self, exponent)
        }

        #[inline]
        fn log(self, base: Self::Real) -> Self {
            f64::log(self, base)
        }
    };
}

#[cfg(not(feature = "std"))]
macro_rules! elementary_methods {
    (f32) => {
        forward_no_std_unary!(
            sin => f32_sin,
            cos => f32_cos,
            tan => f32_tan,
            asin => f32_asin,
            acos => f32_acos,
            atan => f32_atan,
            sinh => f32_sinh,
            cosh => f32_cosh,
            tanh => f32_tanh,
            asinh => f32_asinh,
            acosh => f32_acosh,
            atanh => f32_atanh,
            exp => f32_exp,
            exp2 => f32_exp2,
            exp_m1 => f32_exp_m1,
            ln => f32_ln,
            ln_1p => f32_ln_1p,
            log2 => f32_log2,
            log10 => f32_log10,
            sqrt => f32_sqrt,
            cbrt => f32_cbrt,
        );
        forward_unary!(f32, recip);

        #[inline]
        fn sin_cos(self) -> (Self, Self) {
            crate::no_std_math::f32_sin_cos(self)
        }

        #[inline]
        fn powf(self, exponent: Self::Real) -> Self {
            crate::no_std_math::f32_powf(self, exponent)
        }

        #[inline]
        fn log(self, base: Self::Real) -> Self {
            crate::no_std_math::f32_log(self, base)
        }
    };
    (f64) => {
        forward_no_std_unary!(
            sin => f64_sin,
            cos => f64_cos,
            tan => f64_tan,
            asin => f64_asin,
            acos => f64_acos,
            atan => f64_atan,
            sinh => f64_sinh,
            cosh => f64_cosh,
            tanh => f64_tanh,
            asinh => f64_asinh,
            acosh => f64_acosh,
            atanh => f64_atanh,
            exp => f64_exp,
            exp2 => f64_exp2,
            exp_m1 => f64_exp_m1,
            ln => f64_ln,
            ln_1p => f64_ln_1p,
            log2 => f64_log2,
            log10 => f64_log10,
            sqrt => f64_sqrt,
            cbrt => f64_cbrt,
        );
        forward_unary!(f64, recip);

        #[inline]
        fn sin_cos(self) -> (Self, Self) {
            crate::no_std_math::f64_sin_cos(self)
        }

        #[inline]
        fn powf(self, exponent: Self::Real) -> Self {
            crate::no_std_math::f64_powf(self, exponent)
        }

        #[inline]
        fn log(self, base: Self::Real) -> Self {
            crate::no_std_math::f64_log(self, base)
        }
    };
}

macro_rules! real_elementary {
    ($ty:ident, $powi_fn:path) => {
        impl Elementary for $ty {
            elementary_methods!($ty);

            #[inline]
            fn powi(self, exponent: i32) -> Self {
                if exponent.unsigned_abs() <= 4 {
                    #[cfg(feature = "std")]
                    let value = self.powi(exponent);
                    #[cfg(not(feature = "std"))]
                    let value = $powi_fn(self, exponent);

                    // Negative powers can overflow before reciprocation.
                    if exponent >= 0 || value != 0.0 {
                        return value;
                    }
                }

                // Every i32 is exact in f64. Evaluate the signed power directly
                // so repeated squaring cannot amplify early rounding errors.
                Elementary::powf(f64::from(self), f64::from(exponent)) as $ty
            }
        }
    };
}

real_elementary!(f32, crate::no_std_math::f32_powi);
real_elementary!(f64, crate::no_std_math::f64_powi);

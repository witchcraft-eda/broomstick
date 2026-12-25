//! Operations specific to ordered real scalars.

use core::num::FpCategory;

use super::Elementary;

/// Ordered real arithmetic with floating-point classification and constants.
///
/// Binary floating-point formats whose finite values and signed zeros round-trip
/// exactly through `f64`. Extended-range algorithms depend on this guarantee.
/// Wider formats can implement [`super::Real`] independently.
/// Conversions to and from `f64` follow the corresponding primitive cast.
/// In particular, narrowing to `f32` rounds and can overflow to infinity.
pub trait Float: super::Real + Elementary<Real = Self> {
    /// Ratio of a circle's circumference to its diameter.
    const PI: Self;

    /// One full turn in radians (2π).
    const TAU: Self;

    /// π/2.
    const FRAC_PI_2: Self;

    /// π/3.
    const FRAC_PI_3: Self;

    /// π/4.
    const FRAC_PI_4: Self;

    /// π/6.
    const FRAC_PI_6: Self;

    /// π/8.
    const FRAC_PI_8: Self;

    /// 1/π.
    const FRAC_1_PI: Self;

    /// 2/π.
    const FRAC_2_PI: Self;

    /// 2/√π.
    const FRAC_2_SQRT_PI: Self;

    /// √2.
    const SQRT_2: Self;

    /// 1/√2.
    const FRAC_1_SQRT_2: Self;

    /// Euler's number.
    const E: Self;

    /// Natural logarithm of two.
    const LN_2: Self;

    /// Natural logarithm of ten.
    const LN_10: Self;

    /// Base-two logarithm of Euler's number.
    const LOG2_E: Self;

    /// Base-two logarithm of ten.
    const LOG2_10: Self;

    /// Base-ten logarithm of Euler's number.
    const LOG10_E: Self;

    /// Base-ten logarithm of two.
    const LOG10_2: Self;

    /// Most negative finite value.
    const MIN: Self;

    /// Negative infinity.
    const NEG_INFINITY: Self;

    /// A quiet NaN.
    const NAN: Self;

    /// Distance from one to the next larger representable value.
    const EPSILON: Self;

    /// Smallest positive normal value.
    const MIN_POSITIVE: Self;

    /// Largest finite value.
    const MAX: Self;

    /// Positive infinity.
    const INFINITY: Self;

    /// Arithmetic midpoint without overflowing the sum or halving subnormals first.
    #[inline]
    fn midpoint(self, other: Self) -> Self {
        Self::from_f64(self.to_f64().midpoint(other.to_f64()))
    }

    /// Return one with the same sign as the input, or NaN for NaN.
    fn signum(self) -> Self;

    /// Return whether this value is NaN.
    fn is_nan(self) -> bool;

    /// Return whether this value is positive or negative infinity.
    fn is_infinite(self) -> bool;

    /// Return whether this is a nonzero finite value below the normal range in magnitude.
    fn is_subnormal(self) -> bool;

    /// Test for a finite nonzero value in the normal range.
    fn is_normal(self) -> bool;

    /// Classify the value as zero, subnormal, normal, infinite or NaN.
    fn classify(self) -> FpCategory;

    /// Test for a positive sign, including positive zero.
    fn is_sign_positive(self) -> bool;

    /// Test for a negative sign, including negative zero.
    fn is_sign_negative(self) -> bool;

    /// Combine the magnitude of `self` with the sign of `sign`.
    fn copysign(self, sign: Self) -> Self;

    /// Return the signed angle of the point `(x, self)` in radians.
    fn atan2(self, x: Self) -> Self;

    /// Convert radians to degrees.
    fn to_degrees(self) -> Self;

    /// Convert degrees to radians.
    fn to_radians(self) -> Self;

    /// Compute sin(πx), reducing the input before multiplication by π.
    /// Integers give zero with the sign of the input.
    fn sin_pi(self) -> Self {
        self.sin_cos_pi().0
    }

    /// Compute cos(πx), returning positive zero at half-integers.
    fn cos_pi(self) -> Self {
        self.sin_cos_pi().1
    }

    /// Return sin(πx) and cos(πx) with a shared argument reduction.
    fn sin_cos_pi(self) -> (Self, Self) {
        let (s, c) = sin_cos_pi(self.to_f64());
        (Self::from_f64(s), Self::from_f64(c))
    }

    /// Compute tan(πx) following IEEE 754-2019 `tanPi`. Half-integers give
    /// infinity with the sign of `sin(πx)`, and integers give signed zero
    /// matching `sin(πx) / cos(πx)`.
    fn tan_pi(self) -> Self {
        let (s, c) = sin_cos_pi(self.to_f64());
        Self::from_f64(s / c)
    }

    /// Round toward negative infinity.
    fn floor(self) -> Self;

    /// Round toward positive infinity.
    fn ceil(self) -> Self;

    /// Round toward zero.
    fn trunc(self) -> Self;

    /// Round to the nearest integer, breaking ties away from zero.
    fn round(self) -> Self;

    /// Round to the nearest integer, breaking ties toward the even integer.
    fn round_ties_even(self) -> Self;

    /// Return the fractional part after truncation.
    fn fract(self) -> Self;

    /// Euclidean quotient, paired with [`Self::rem_euclid`].
    fn div_euclid(self, rhs: Self) -> Self;

    /// Euclidean remainder, subject to floating-point rounding.
    fn rem_euclid(self, rhs: Self) -> Self;

    /// Bound a value to an inclusive interval. Panics for unordered or inverted bounds.
    fn clamp(self, min: Self, max: Self) -> Self;

    /// Compute the Euclidean length of `(self, other)` with range scaling.
    fn hypot(self, other: Self) -> Self;

    /// Adjacent value toward negative infinity in the original precision.
    fn previous_float(self) -> Self;

    /// Adjacent value toward positive infinity in the original precision.
    fn next_float(self) -> Self;

    /// Return the smaller value, ignoring a single NaN.
    fn min(self, other: Self) -> Self;

    /// Return the larger value, ignoring a single NaN.
    fn max(self, other: Self) -> Self;

    /// Convert a count with possible rounding. Both supported precisions always return `Some`.
    fn from_usize(n: usize) -> Option<Self>;

    /// Convert from double precision, rounding when narrowing to single precision.
    fn from_f64(x: f64) -> Self;

    /// Convert to double precision without losing finite values.
    fn to_f64(self) -> f64;
}

// Reduce in half turns before multiplying by π. In particular, keep the
// small distance to an integer or half-integer even for large inputs.
fn sin_cos_pi(x: f64) -> (f64, f64) {
    use core::f64::consts::{FRAC_1_SQRT_2, PI};

    if !x.is_finite() {
        return (f64::NAN, f64::NAN);
    }

    let r = x.abs() % 2.0;
    let u = if r > 1.0 { 2.0 - r } else { r };
    let v = if u > 0.5 { 1.0 - u } else { u };

    let (s, c) = if v < 0.25 {
        Elementary::sin_cos(PI * v)
    } else if v == 0.25 {
        (FRAC_1_SQRT_2, FRAC_1_SQRT_2)
    } else {
        let (s, c) = Elementary::sin_cos(PI * (0.5 - v));
        (c, s)
    };

    (
        s.copysign(if r > 1.0 { -x } else { x }),
        if u > 0.5 { -c } else { c },
    )
}

macro_rules! real_constants {
    ($ty:ident, $($name:ident),+ $(,)?) => {
        $(
            const $name: Self = core::$ty::consts::$name;
        )+
    };
}

#[cfg(feature = "std")]
macro_rules! real_std_methods {
    ($ty:ident) => {
        forward_unary!($ty, floor, ceil, trunc, round, round_ties_even, fract);

        #[inline]
        fn div_euclid(self, rhs: Self) -> Self {
            <$ty>::div_euclid(self, rhs)
        }

        #[inline]
        fn rem_euclid(self, rhs: Self) -> Self {
            <$ty>::rem_euclid(self, rhs)
        }

        #[inline]
        fn atan2(self, x: Self) -> Self {
            <$ty>::atan2(self, x)
        }

        #[inline]
        fn hypot(self, other: Self) -> Self {
            <$ty>::hypot(self, other)
        }
    };
}

#[cfg(not(feature = "std"))]
macro_rules! real_std_methods {
    (f32) => {
        forward_no_std_unary!(
            floor => f32_floor,
            ceil => f32_ceil,
            trunc => f32_trunc,
            round => f32_round,
            round_ties_even => f32_round_ties_even,
        );

        #[inline]
        fn fract(self) -> Self {
            self - self.trunc()
        }

        #[inline]
        fn div_euclid(self, rhs: Self) -> Self {
            crate::no_std_math::f32_div_euclid(self, rhs)
        }

        #[inline]
        fn rem_euclid(self, rhs: Self) -> Self {
            crate::no_std_math::f32_rem_euclid(self, rhs)
        }

        #[inline]
        fn atan2(self, x: Self) -> Self {
            crate::no_std_math::f32_atan2(self, x)
        }

        #[inline]
        fn hypot(self, other: Self) -> Self {
            crate::no_std_math::f32_hypot(self, other)
        }
    };
    (f64) => {
        forward_no_std_unary!(
            floor => f64_floor,
            ceil => f64_ceil,
            trunc => f64_trunc,
            round => f64_round,
            round_ties_even => f64_round_ties_even,
        );

        #[inline]
        fn fract(self) -> Self {
            self - self.trunc()
        }

        #[inline]
        fn div_euclid(self, rhs: Self) -> Self {
            crate::no_std_math::f64_div_euclid(self, rhs)
        }

        #[inline]
        fn rem_euclid(self, rhs: Self) -> Self {
            crate::no_std_math::f64_rem_euclid(self, rhs)
        }

        #[inline]
        fn atan2(self, x: Self) -> Self {
            crate::no_std_math::f64_atan2(self, x)
        }

        #[inline]
        fn hypot(self, other: Self) -> Self {
            crate::no_std_math::f64_hypot(self, other)
        }
    };
}

macro_rules! impl_real_field {
    ($ty:ident) => {
        impl Float for $ty {
            real_constants!($ty, PI, TAU);
            real_constants!($ty, FRAC_PI_2, FRAC_PI_3, FRAC_PI_4, FRAC_PI_6, FRAC_PI_8);
            real_constants!($ty, FRAC_1_PI, FRAC_2_PI, FRAC_2_SQRT_PI);
            real_constants!($ty, SQRT_2, FRAC_1_SQRT_2);
            real_constants!($ty, E, LN_2, LN_10, LOG2_E, LOG2_10, LOG10_E, LOG10_2);

            const MIN: Self = <$ty>::MIN;
            const NEG_INFINITY: Self = <$ty>::NEG_INFINITY;
            const NAN: Self = <$ty>::NAN;
            const EPSILON: Self = <$ty>::EPSILON;
            const MIN_POSITIVE: Self = <$ty>::MIN_POSITIVE;
            const MAX: Self = <$ty>::MAX;
            const INFINITY: Self = <$ty>::INFINITY;

            forward_unary!($ty, signum);
            forward_unary!($ty, to_degrees, to_radians);
            real_std_methods!($ty);

            #[inline]
            fn is_normal(self) -> bool {
                <$ty>::is_normal(self)
            }

            #[inline]
            fn classify(self) -> FpCategory {
                <$ty>::classify(self)
            }

            #[inline]
            fn clamp(self, min: Self, max: Self) -> Self {
                <$ty>::clamp(self, min, max)
            }

            #[inline]
            fn is_nan(self) -> bool {
                <$ty>::is_nan(self)
            }

            #[inline]
            fn is_infinite(self) -> bool {
                <$ty>::is_infinite(self)
            }

            #[inline]
            fn is_subnormal(self) -> bool {
                <$ty>::is_subnormal(self)
            }

            #[inline]
            fn is_sign_positive(self) -> bool {
                <$ty>::is_sign_positive(self)
            }

            #[inline]
            fn is_sign_negative(self) -> bool {
                <$ty>::is_sign_negative(self)
            }

            #[inline]
            fn copysign(self, sign: Self) -> Self {
                <$ty>::copysign(self, sign)
            }

            #[inline]
            fn previous_float(self) -> Self {
                <$ty>::next_down(self)
            }

            #[inline]
            fn next_float(self) -> Self {
                <$ty>::next_up(self)
            }

            #[inline]
            fn min(self, other: Self) -> Self {
                <$ty>::min(self, other)
            }

            #[inline]
            fn max(self, other: Self) -> Self {
                <$ty>::max(self, other)
            }

            #[inline]
            fn from_usize(n: usize) -> Option<Self> {
                Some(n as $ty)
            }

            #[inline]
            fn from_f64(x: f64) -> Self {
                x as $ty
            }

            #[inline]
            fn to_f64(self) -> f64 {
                self as f64
            }
        }
    };
}

impl_real_field!(f32);

impl_real_field!(f64);

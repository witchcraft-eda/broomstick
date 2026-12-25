//! Conservative magnitude checks for scaled dot products and working-precision kernels.

use crate::{Arithmetic, Float, Magnitude};

/// Operand magnitude range for a scaled dot product in working precision.
///
/// Use the same bounds for **both** inputs. A value outside this range signals
/// that the kernel may need wider intermediates (such as extended-range
/// accumulation). Passing the check prevents intermediate overflow and
/// underflow to subnormals, though it does not guarantee relative accuracy
/// under cancellation.
#[derive(Clone, Copy, Debug, PartialEq)]
#[must_use]
pub struct ProductBounds<R> {
    lower: R,
    upper: R,
}

impl<R: Copy> ProductBounds<R> {
    /// Smallest nonzero component magnitude admitted by the working-precision band.
    ///
    /// When `lower() > upper()`, the band is empty and [`ProductBounds::contains`]
    /// returns `false` for every input, including zero.
    #[inline]
    #[must_use]
    pub const fn lower(&self) -> R {
        self.lower
    }

    /// Largest component magnitude admitted by the working-precision band.
    #[inline]
    #[must_use]
    pub const fn upper(&self) -> R {
        self.upper
    }
}

impl<R: Float> ProductBounds<R> {
    /// Bound both `alpha * dot(a, b)` and `dot(alpha * a, b)` for up to
    /// `depth` products, accounting for the Cartesian terms of complex values.
    ///
    /// Non-finite or subnormal nonzero scale components produce an empty band
    /// (`lower() > upper()`), forcing the extended-range path.
    #[inline]
    pub fn for_dot<T: Arithmetic<Real = R>>(alpha: T, depth: usize) -> Self {
        let mut min_scale = R::ONE;
        let mut max_scale = R::ONE;

        for component in [Magnitude::abs(alpha.real()), Magnitude::abs(alpha.imag())] {
            if component != R::ZERO {
                if !component.is_normal() {
                    return Self {
                        lower: R::ONE,
                        upper: R::ZERO,
                    };
                }

                min_scale = min_scale.min(component);
                max_scale = max_scale.max(component);
            }
        }

        // Each nonzero triple product must remain normal. Reserve headroom
        // for the whole sum, not just one term, before and after scaling.
        Self {
            lower: (R::MIN_POSITIVE / min_scale).sqrt(),
            upper: (R::MAX / R::from_f64(depth.max(1) as f64) / max_scale).sqrt()
                * R::from_f64(0.25),
        }
    }

    /// Test whether both the real and imaginary components of `value` lie in
    /// the working-precision band (zero components are allowed whenever the
    /// band itself is nonempty).
    ///
    /// The real and imaginary checks are independent so contiguous scans can
    /// test multiple elements per instruction.
    #[inline]
    #[must_use]
    pub fn contains<T: Arithmetic<Real = R>>(&self, value: T) -> bool {
        // An empty interval forces the extended-range path, even for zeros.
        if self.lower > self.upper {
            return false;
        }

        // Nonnegative IEEE bits sort as unsigned integers, with infinity and
        // NaNs above every finite upper bound. Subtracting the lower bound
        // folds both comparisons into one. Smaller magnitudes wrap past the
        // span, except that we always allow zero in a valid interval.
        macro_rules! contains_components {
            ($float:ty) => {{
                let bits = |x: R| (x.to_f64() as $float).to_bits();
                let lower = bits(self.lower);
                let span = bits(self.upper).wrapping_sub(lower);
                let inside = |v: R| {
                    let magnitude = bits(Magnitude::abs(v));
                    (magnitude == 0) | (magnitude.wrapping_sub(lower) <= span)
                };
                inside(value.real()) & inside(value.imag())
            }};
        }

        // Use the native IEEE lane width for f32 and f64; finite f32 values
        // round-trip through f64 without rounding.
        if size_of::<R>() == size_of::<f32>() {
            contains_components!(f32)
        } else if size_of::<R>() == size_of::<f64>() {
            contains_components!(f64)
        } else {
            let inside = |v: R| {
                let magnitude = Magnitude::abs(v);
                (v == R::ZERO) || (magnitude >= self.lower && magnitude <= self.upper)
            };

            inside(value.real()) && inside(value.imag())
        }
    }
}

#[cfg(test)]
mod tests {
    use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

    use super::*;
    use crate::{Conjugate, Field, One, Zero};

    #[derive(Clone, Copy, Debug, Default, PartialEq)]
    struct TestComplex<R> {
        re: R,
        im: R,
    }

    impl<R> TestComplex<R> {
        const fn new(re: R, im: R) -> Self {
            Self { re, im }
        }
    }

    impl<R: Float> Zero for TestComplex<R> {
        const ZERO: Self = Self::new(R::ZERO, R::ZERO);

        fn is_zero(&self) -> bool {
            self.re == R::ZERO && self.im == R::ZERO
        }
    }

    impl<R: Float> One for TestComplex<R> {
        const ONE: Self = Self::new(R::ONE, R::ZERO);

        fn is_one(&self) -> bool {
            self.re == R::ONE && self.im == R::ZERO
        }
    }

    impl<R: Float> Add for TestComplex<R> {
        type Output = Self;

        fn add(self, rhs: Self) -> Self {
            Self::new(self.re + rhs.re, self.im + rhs.im)
        }
    }

    impl<R: Float> Sub for TestComplex<R> {
        type Output = Self;

        fn sub(self, rhs: Self) -> Self {
            Self::new(self.re - rhs.re, self.im - rhs.im)
        }
    }

    impl<R: Float> Neg for TestComplex<R> {
        type Output = Self;

        fn neg(self) -> Self {
            Self::new(-self.re, -self.im)
        }
    }

    impl<R: Float> Mul for TestComplex<R> {
        type Output = Self;

        fn mul(self, rhs: Self) -> Self {
            Self::new(
                self.re * rhs.re - self.im * rhs.im,
                self.re * rhs.im + self.im * rhs.re,
            )
        }
    }

    impl<R: Float> Div for TestComplex<R> {
        type Output = Self;

        fn div(self, rhs: Self) -> Self {
            let denom = rhs.re * rhs.re + rhs.im * rhs.im;
            Self::new(
                (self.re * rhs.re + self.im * rhs.im) / denom,
                (self.im * rhs.re - self.re * rhs.im) / denom,
            )
        }
    }

    impl<R: Float> AddAssign for TestComplex<R> {
        fn add_assign(&mut self, rhs: Self) {
            *self = *self + rhs;
        }
    }

    impl<R: Float> SubAssign for TestComplex<R> {
        fn sub_assign(&mut self, rhs: Self) {
            *self = *self - rhs;
        }
    }

    impl<R: Float> MulAssign for TestComplex<R> {
        fn mul_assign(&mut self, rhs: Self) {
            *self = *self * rhs;
        }
    }

    impl<R: Float> DivAssign for TestComplex<R> {
        fn div_assign(&mut self, rhs: Self) {
            *self = *self / rhs;
        }
    }

    impl<R: Float> Field for TestComplex<R> {}

    impl<R: Float> Conjugate for TestComplex<R> {
        fn conj(self) -> Self {
            Self::new(self.re, -self.im)
        }
    }

    impl<R: Float> Magnitude for TestComplex<R> {
        type Real = R;

        fn abs(self) -> R {
            self.re.hypot(self.im)
        }

        fn abs_sq(self) -> R {
            self.re * self.re + self.im * self.im
        }
    }

    impl<R: Float> Arithmetic for TestComplex<R> {
        fn is_finite(self) -> bool {
            self.re.is_finite() && self.im.is_finite()
        }

        fn from_real(re: R) -> Self {
            Self::new(re, R::ZERO)
        }

        fn real(self) -> R {
            self.re
        }

        fn imag(self) -> R {
            self.im
        }

        fn scale(self, s: R) -> Self {
            Self::new(self.re * s, self.im * s)
        }

        fn scale_ratio(self, factor: R, divisor: R) -> Self {
            Self::new(
                self.re.scale_ratio(factor, divisor),
                self.im.scale_ratio(factor, divisor),
            )
        }

        fn mul_add(self, a: Self, b: Self) -> Self {
            self * a + b
        }
    }

    macro_rules! check_boundaries {
        ($name:ident, $float:ty) => {
            #[test]
            fn $name() {
                let tiny = <$float>::from_bits(1);

                for alpha in [
                    0.75,
                    -8.0,
                    <$float>::MIN_POSITIVE,
                    <$float>::MAX,
                    tiny,
                    <$float>::NAN,
                ] {
                    let bounds = ProductBounds::for_dot(alpha, 257);
                    let check = |x: $float| {
                        let expected = bounds.lower() <= bounds.upper()
                            && (x == 0.0 || (bounds.lower()..=bounds.upper()).contains(&x.abs()));

                        assert_eq!(bounds.contains(x), expected, "{alpha:?}, {x:?}");
                        assert_eq!(bounds.contains(TestComplex::new(0.0, x)), expected);
                        assert_eq!(bounds.contains(TestComplex::new(x, 0.0)), expected);
                    };

                    for x in [
                        0.0,
                        tiny,
                        <$float>::MIN_POSITIVE,
                        <$float>::MAX,
                        <$float>::INFINITY,
                        <$float>::NAN,
                    ] {
                        check(x);
                        check(-x);
                    }

                    for limit in [bounds.lower(), bounds.upper()] {
                        for x in [limit.next_down(), limit, limit.next_up()] {
                            check(x);
                            check(-x);
                        }
                    }
                }
            }
        };
    }

    check_boundaries!(f32_matches_float_comparisons_at_boundaries, f32);
    check_boundaries!(f64_matches_float_comparisons_at_boundaries, f64);

    #[test]
    fn scaling_and_depth_change_the_safe_band() {
        let bounds = ProductBounds::for_dot(0.25_f64, 8);

        assert!(bounds.lower() <= bounds.upper());
        assert!(bounds.contains(0.0));
        assert!(bounds.contains(-0.0));
        assert!(bounds.contains(TestComplex::new(-1.0, 0.0)));
        assert!(!bounds.contains(6e153));
        assert!(!bounds.contains(TestComplex::new(1.0, f64::NAN)));

        let tiny = ProductBounds::for_dot(2.0_f64.powi(-76), 4);

        assert!(!tiny.contains(2.0_f64.powi(-500)));

        let complex_scale = ProductBounds::for_dot(TestComplex::new(2.0_f64.powi(-76), 16.0), 4);

        assert!(!complex_scale.contains(2.0_f64.powi(-500)));
        assert!(complex_scale.upper() < bounds.upper());

        let inf_bounds = ProductBounds::for_dot(f32::INFINITY, 1);

        assert!(inf_bounds.lower() > inf_bounds.upper());
        assert!(!inf_bounds.contains(0.0_f32));

        let subnormal_bounds = ProductBounds::for_dot(f32::from_bits(1), 1);

        assert!(subnormal_bounds.lower() > subnormal_bounds.upper());
        assert!(!subnormal_bounds.contains(1.0_f32));
        assert!(!subnormal_bounds.contains(0.0_f32));
    }
}

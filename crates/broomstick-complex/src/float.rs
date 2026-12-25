//! Operations on dimensionless, floating-point complex values.

use broomstick_core::compensated::{DoubleDouble, fast_two_sum, two_prod, two_sum};
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Arithmetic as _, Elementary as _};
use broomstick_sum::ProductAccumulator;

use super::{Complex, Float};

// The residual after rounding ln(2) to binary64.
pub(super) const LN_2_LO: f64 = 2.319_046_813_846_299_6e-17;

impl<T: Float> Complex<T> {
    /// Imaginary unit.
    pub const I: Self = Self::new(T::ZERO, T::ONE);
}

impl<T: Float> From<T> for Complex<T> {
    fn from(re: T) -> Self {
        Self::new(re, T::ZERO)
    }
}

impl<T: Float> Complex<T> {
    /// Magnitude of a numeric complex value.
    #[inline]
    #[must_use]
    #[doc(alias = "magnitude")]
    pub fn norm(self) -> T {
        self.re.hypot(self.im)
    }

    /// Squared magnitude, without a square root.
    #[inline]
    #[must_use]
    pub fn norm_sqr(self) -> T {
        self.re.mul_add(self.re, self.im * self.im)
    }

    /// Compute `self * a + b`, retaining corrections for both products and sums.
    ///
    /// This costs more than [`Arithmetic::mul_add`](broomstick_core::Arithmetic::mul_add) and can
    /// recover small components lost to cancellation. Extreme finite inputs
    /// use extended exponents. Non-finite inputs follow `self * a + b`.
    ///
    /// # Examples
    ///
    /// ```
    #[cfg_attr(any(doc, doctest), doc = "use broomstick_complex::Complex;")]
    #[cfg_attr(not(any(doc, doctest)), doc = "use broomstick::complex::Complex;")]
    ///
    /// let z = Complex::new(1.0_f64, 1.0);
    /// let tiny = f64::EPSILON / 4.0;
    /// let result = z.mul_add_compensated(z, Complex::from(tiny));
    /// assert_eq!(result, Complex::new(tiny, 2.0));
    /// ```
    pub fn mul_add_compensated(self, a: Self, b: Self) -> Self {
        let [x, y] = self.into_parts().map(T::to_f64);
        let [u, v] = a.into_parts().map(T::to_f64);

        if super::product::fits_unscaled([x, y, u, v]) && b.is_finite() {
            let [x, y, u, v] = [x, y, u, v].map(DoubleDouble::from);
            let re = DoubleDouble::product_sum(x, u, -y, v) + DoubleDouble::from(b.re.to_f64());
            let im = DoubleDouble::product_sum(x, v, y, u) + DoubleDouble::from(b.im.to_f64());
            return Self::new(T::from_f64(re.rounded()), T::from_f64(im.rounded()));
        }

        if !self.is_finite() || !a.is_finite() || !b.is_finite() {
            return self * a + b;
        }

        let mut sum = ProductAccumulator::new();
        sum.add_product(self, a);
        sum.add_term(b);

        sum.rounded()
    }

    /// Principal argument in radians.
    #[inline]
    #[must_use]
    #[doc(alias = "phase")]
    pub fn arg(self) -> T {
        // Some atan2 implementations miss the nearest value of π on the cut.
        if self.im.is_zero() && !self.re.is_nan() {
            if self.re.is_sign_negative() {
                T::PI.copysign(self.im)
            } else {
                self.im
            }
        } else if self.re.is_zero() && !self.im.is_nan() {
            T::FRAC_PI_2.copysign(self.im)
        } else {
            self.im.atan2(self.re)
        }
    }

    /// Construct a unit phasor, `cos(angle) + i sin(angle)`, in radians.
    #[inline]
    pub fn cis(angle: T) -> Self {
        let (sin, cos) = angle.sin_cos();
        Self::new(cos, sin)
    }

    /// Construct a phasor from its magnitude and phase in radians.
    #[inline]
    #[doc(alias = "from_polar")]
    pub fn from_polar_radians(radius: T, angle: T) -> Self {
        if angle.is_zero() && !radius.is_nan() {
            let im = if radius.is_sign_negative() {
                -angle
            } else {
                angle
            };
            return Self::new(radius, im);
        }

        let (sin, cos) = angle.sin_cos();
        let scale = |unit: T| {
            if unit.is_zero() && radius.is_infinite() {
                if radius.is_sign_negative() {
                    -unit
                } else {
                    unit
                }
            } else {
                unit * radius
            }
        };

        Self::new(scale(cos), scale(sin))
    }

    /// Return the magnitude and principal argument in radians.
    #[inline]
    #[must_use]
    pub fn to_polar_radians(self) -> (T, T) {
        (self.norm(), self.arg())
    }

    /// Complex exponential.
    pub fn exp(self) -> Self {
        let radius = self.re.exp();

        if self.im.is_zero() {
            return Self::new(radius, self.im);
        }

        if self.re.is_infinite() && !self.im.is_finite() {
            // C99 Annex G.6.3.1:
            // cexp(-inf + i*(±inf|NaN)) = ±0 ± i*0
            // cexp(+inf + i*(±inf|NaN)) = ±inf + i*NaN
            return if self.re.is_sign_negative() {
                Self::new(T::ZERO, T::ZERO)
            } else {
                Self::new(T::INFINITY, T::NAN)
            };
        }

        if radius.is_infinite() && self.im.is_finite() {
            // An overflowing magnitude can still have two finite components.
            let (s, c) = self.im.sin_cos();

            return Self::new(c, s).map(|v| {
                if v.is_zero() {
                    v
                } else {
                    broomstick_core::scaled::exp_product(self.re, v, T::exp)
                }
            });
        }

        Self::from_polar_radians(radius, self.im)
    }

    /// Compute `exp(self) - 1` accurately near zero.
    pub fn exp_m1(self) -> Self {
        if self.im.is_zero() {
            return Self::new(self.re.exp_m1(), self.im);
        }

        if !self.is_finite() {
            return self.exp() - T::ONE;
        }

        let x = self.re.to_f64();
        let y = self.im.to_f64();

        if x > 700.0 {
            return self.exp() - T::ONE;
        }

        if x.abs() <= 1.0 && y.abs() <= 1e-3 {
            // exp(x) cos(y) - 1 = expm1(x + log(cos(y))). A fused
            // subtraction keeps the residual when x nearly equals y²/2.
            // Through y⁸ the neglected terms are below 1e-20 times y⁴.
            let leading = (-0.5 * y).mul_add(y, x);
            let y2 = y * y;
            let correction = 1.0 / 12.0 + y2 * (1.0 / 45.0 + y2 * (17.0 / 2520.0));
            let log_real = (-y2 * y2).mul_add(correction, leading);

            return Self::new(
                T::from_f64(log_real.exp_m1()),
                T::from_f64(x.exp() * y.sin()),
            );
        }

        let (s, c) = y.sin_cos();

        if x >= -1.0 && c > 0.0 {
            // cos(y) - 1 = -2 sin²(y/2) holds across all periodic 2kπ lobes
            // where e^x cos(y) can cancel against 1, including when cos(y) rounds to 1.
            let half_sin = (0.5 * y).sin();
            let (hs2, e_hs2) = two_prod(half_sin, half_sin);
            let (p, ep) = two_prod(x.exp_m1(), c);
            let (sum, es) = two_sum(p, -2.0 * hs2);
            let re = sum + (es + (ep - 2.0 * e_hs2));
            return Self::new(T::from_f64(re), T::from_f64(x.exp() * s));
        }

        let r = x.exp();

        Self::new(T::from_f64(r.mul_add(c, -1.0)), T::from_f64(r * s))
    }

    /// Principal natural logarithm, with its imaginary part in radians.
    pub fn ln(self) -> Self {
        let radius = self.norm();

        let log_radius = if (0.5..=1.5).contains(&radius.to_f64()) {
            let x = self.re.abs().to_f64();
            let y = self.im.abs().to_f64();
            T::from_f64(log_radius_near_one(x, y))
        } else if radius.is_subnormal()
            || (radius.is_infinite() && self.re.is_finite() && self.im.is_finite())
        {
            // Recover the magnitude before rounding to a subnormal or infinity.
            let scale = self.re.abs().max(self.im.abs());
            scale.ln() + (self.re / scale).hypot(self.im / scale).ln()
        } else {
            radius.ln()
        };

        Self::new(log_radius, self.arg())
    }

    /// Principal logarithm of `1 + self`, accurate for small increments.
    pub fn ln_1p(self) -> Self {
        if self.im.is_zero() && self.re >= -T::ONE {
            return Self::new(self.re.ln_1p(), self.im);
        }

        let (x, y) = (self.re.to_f64(), self.im.to_f64());
        let shifted = Complex::new(1.0 + x, y);

        if x <= -0.5 || x > 0.5 || !(0.5..=1.5).contains(&shifted.norm()) {
            // For `-2.0 <= x <= -0.5`, `1.0 + x` is exact by Sterbenz's lemma,
            // so delegating to `Complex<f64>::ln` preserves full unit-circle
            // and `z ≈ -1` precision in both `f32` and `f64`.
            return shifted.ln().map(T::from_f64);
        }

        // Here `-0.5 < x <= 0.5` and `0.5 <= |1 + z| <= 1.5` (covering `z ≈ 0`
        // as well as the `|y| > 0.5` arcs of `|1 + z| = 1` where `1.0 + x`
        // would discard low bits of `x`). Since `|x| <= 0.5 < 2.0`, FastTwoSum
        // on `2.0 + x` is exact.
        let (high, low) = fast_two_sum(2.0, x);
        let (p, ep) = two_prod(x, high);
        let (q, eq) = two_prod(y, y);
        let (s, es) = two_sum(p, q);
        let delta = s + (es + (ep + eq) + x * low);

        Self::new(
            T::from_f64(0.5 * delta.ln_1p()),
            T::from_f64(y.atan2(1.0 + x)),
        )
    }

    /// Principal logarithm in a positive real base other than one.
    #[inline]
    pub fn log(self, base: T) -> Self {
        let divisor = base.ln();
        self.ln().map(|x| x / divisor)
    }

    /// Principal base-two logarithm.
    #[inline]
    pub fn log2(self) -> Self {
        self.ln().map(|x| x / T::LN_2)
    }

    /// Principal base-ten logarithm.
    #[inline]
    pub fn log10(self) -> Self {
        self.ln().map(|x| x / T::LN_10)
    }

    /// Multiplicative inverse, using scaled division for finite nonzero inputs.
    /// On the real axis the real component follows the primitive reciprocal.
    pub fn recip(self) -> Self {
        if self.im.is_zero() {
            return Self::new(self.re.recip(), -self.im);
        }
        if self.re.is_zero() {
            return Self::new(self.re, -self.im.recip());
        }
        if self.is_infinite() {
            return Self::new(T::ZERO.copysign(self.re), T::ZERO.copysign(-self.im));
        }

        Self::ONE / self
    }

    /// Principal cube root, with argument in `[-π/3, π/3]`.
    /// A negative real input has a non-real principal root.
    pub fn cbrt(self) -> Self {
        // Near the positive axis the argument may underflow while the
        // imaginary part of the root is representable. Use the limiting
        // slope there. This also preserves signed zero at positive infinity.
        if self.re > T::ZERO && self.im.is_finite() && self.im.abs() <= self.re * T::EPSILON.sqrt()
        {
            let root = self.re.cbrt();
            return Self::new(root, self.im / (T::from_f64(3.0) * root * root));
        }

        let radius = self.norm();
        let root = if radius.is_subnormal() || (radius.is_infinite() && self.is_finite()) {
            let scale = self.re.abs().max(self.im.abs());
            scale.cbrt() * (self.re / scale).hypot(self.im / scale).cbrt()
        } else {
            radius.cbrt()
        };

        Self::from_polar_radians(root, self.arg() / T::from_f64(3.0))
    }

    /// Principal square root. The imaginary sign selects the side of the
    /// branch cut on the negative real axis, including signed zero.
    ///
    /// # Examples
    ///
    /// ```
    #[cfg_attr(any(doc, doctest), doc = "use broomstick_complex::Complex64;")]
    #[cfg_attr(not(any(doc, doctest)), doc = "use broomstick::complex::Complex64;")]
    ///
    /// let above = Complex64::new(-4., 0.);
    /// let below = Complex64::new(-4., -0.);
    /// assert_eq!(above.sqrt(), Complex64::new(0., 2.));
    /// assert_eq!(below.sqrt(), Complex64::new(0., -2.));
    /// assert_eq!(above.ln().im, std::f64::consts::PI);
    /// assert_eq!(below.ln().im, -std::f64::consts::PI);
    /// ```
    pub fn sqrt(self) -> Self {
        let (x, y) = (self.re, self.im);

        if y.is_zero() {
            if x.is_nan() {
                return Self::new(x, x);
            }
            if x.is_sign_negative() {
                return Self::new(T::ZERO, x.abs().sqrt().copysign(y));
            }

            return Self::new(x.sqrt(), y);
        }

        if y.is_infinite() {
            return Self::new(T::INFINITY, y);
        }

        if x.is_infinite() {
            if y.is_nan() {
                return if x.is_sign_positive() {
                    Self::new(x, y)
                } else {
                    Self::new(y, T::INFINITY.copysign(y))
                };
            }

            return if x.is_sign_positive() {
                Self::new(x, T::ZERO.copysign(y))
            } else {
                Self::new(T::ZERO, T::INFINITY.copysign(y))
            };
        }

        // Compute the larger component first, then recover the smaller one
        // from 2 * re * im = y. Scaling keeps both extremes representable.
        let two = T::ONE + T::ONE;
        let scale = x.abs().max(y.abs());
        let a = x.abs() / scale;
        let t = scale.sqrt() * ((a.hypot(y / scale) + a) / two).sqrt();

        if x >= T::ZERO {
            Self::new(t, y / (two * t))
        } else {
            Self::new(y.abs() / (two * t), t.copysign(y))
        }
    }
}

// Retain the distance from the unit circle even if hypot rounds to exactly one.
pub(super) fn log_radius_near_one(x: f64, y: f64) -> f64 {
    let (a, b) = (x.max(y), x.min(y));
    let (sa, ea) = two_prod(a, a);
    let (sb, eb) = two_prod(b, b);

    // Use two_sum for a² - 1 because a² can be below 0.5 near ±45°.
    let (d1, e1) = two_sum(sa, -1.0);
    let (d2, e2) = two_sum(d1, sb);
    let delta = d2 + ((e1 + e2) + (ea + eb));

    0.5 * delta.ln_1p()
}

#[cfg(test)]
mod tests {
    use super::Complex;
    use core::f64::consts::{FRAC_PI_2, LN_2};

    type C = Complex<f64>;

    fn close(actual: C, expected: C) {
        assert!(
            (actual - expected).norm() <= 8.0 * f64::EPSILON * expected.norm().max(1.0),
            "{actual:?} != {expected:?}"
        );
    }

    #[test]
    fn scalar_arithmetic_preserves_the_imaginary_component() {
        let mut z = Complex::<f32>::I + 3.0;
        z -= 2.0;

        assert_eq!(z, Complex::new(1.0, 1.0));

        z += 1.0;

        assert_eq!(z - 2.0, Complex::I);

        assert_eq!(Complex::<f32>::from(1.0), Complex::ONE);
        assert_eq!(Complex::<f32>::I * Complex::<f32>::I, -Complex::<f32>::ONE);
    }

    #[test]
    fn phasors_and_principal_values() {
        let z = C::new(-3.0, 4.0);

        assert_eq!(z.norm(), 5.0);
        assert_eq!(z.norm_sqr(), 25.0);

        close(C::from_polar_radians(z.norm(), z.arg()), z);

        close(z.ln().exp(), z);
        close(C::I.ln(), C::new(0.0, FRAC_PI_2));
        close(C::I.powc(C::I), C::from((-FRAC_PI_2).exp()));

        assert_eq!(C::ZERO.powc(C::ZERO), C::ONE);
        assert_eq!(C::ZERO.powc(C::ONE), C::ZERO);

        close(z.sinh(), (z.exp() - (-z).exp()) * 0.5);
        close(z.cosh(), (z.exp() + (-z).exp()) * 0.5);
    }

    #[test]
    fn square_root_respects_the_branch_cut() {
        assert_eq!(C::new(-4.0, 0.0).sqrt(), C::new(0.0, 2.0));
        assert_eq!(C::new(-4.0, -0.0).sqrt(), C::new(0.0, -2.0));
        assert!(C::new(4.0, -0.0).sqrt().im.is_sign_negative());

        close(C::new(0.0, -2.0).sqrt(), C::new(1.0, -1.0));
        close(C::new(-3.0, 4.0).sqrt(), C::new(1.0, 2.0));
    }

    #[test]
    fn roots_and_logs_remain_accurate_outside_the_normal_magnitude_range() {
        for x in [f64::MAX, f64::from_bits(1)] {
            let z = C::new(x, x);
            close(z.sqrt() / x.sqrt(), C::new(1.0, 1.0).sqrt());
            close(z.ln(), C::new(x.ln() + LN_2 / 2.0, FRAC_PI_2 / 2.0));
        }
    }

    #[test]
    fn products_and_quotients_retain_the_residual_after_cancellation() {
        // (1 + e)(1 - e) rounds to 1 without compensation.
        let e = f64::EPSILON;
        let z = C::new(1.0 + e, 1.0);
        let w = C::new(1.0 - e, 1.0);

        assert_eq!((z * w).re, -e * e);
        assert_eq!((z / w.conj()).re, -e * e / w.norm_sqr());
    }
}

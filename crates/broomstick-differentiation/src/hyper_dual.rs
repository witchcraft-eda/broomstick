//! Second-order forward-mode hyper-dual numbers `HyperDual<F>`.
//!
//! [`HyperDual<F>`] represents a number of the form
//! `value + eps1 * ε₁ + eps2 * ε₂ + eps12 * ε₁ε₂` where `ε₁² = ε₂² = 0` and
//! `ε₁ε₂ = ε₂ε₁ ≠ 0`. Evaluating a function on hyper-dual inputs computes exact
//! first and second derivatives (including mixed partial derivatives and dense
//! Hessians via [`second_derivative`] and [`hessian_forward`]) with zero
//! subtractive cancellation and zero heap allocation.

use core::fmt::{self, Display};
use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use broomstick_core::{Arithmetic, Conjugate, Elementary, Field, Float, Magnitude, One, Zero};

/// Second-order forward-mode hyper-dual number
/// `value + eps1 * ε₁ + eps2 * ε₂ + eps12 * ε₁ε₂` (`ε₁² = ε₂² = 0`).
///
/// Equality compares all four components; no ordering is implemented so branch
/// decisions remain explicit on `.value`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[must_use]
pub struct HyperDual<F> {
    /// Primal value `f(x)`.
    pub value: F,
    /// First-order tangent along direction `ε₁`.
    pub eps1: F,
    /// First-order tangent along direction `ε₂`.
    pub eps2: F,
    /// Second-order (mixed) derivative component along `ε₁ε₂`.
    pub eps12: F,
}

impl<F> HyperDual<F> {
    /// Construct a hyper-dual number from all four components.
    #[inline]
    pub const fn new(value: F, eps1: F, eps2: F, eps12: F) -> Self {
        Self {
            value,
            eps1,
            eps2,
            eps12,
        }
    }

    /// Lift a constant with all derivative components equal to zero.
    #[inline]
    pub const fn constant(value: F) -> Self
    where
        F: Zero,
    {
        Self {
            value,
            eps1: F::ZERO,
            eps2: F::ZERO,
            eps12: F::ZERO,
        }
    }

    /// Seed a univariate independent variable (`eps1 = 1, eps2 = 1, eps12 = 0`)
    /// so `eps1` (and `eps2`) yields `f'(x)` and `eps12` yields `f''(x)`.
    #[inline]
    pub const fn variable(value: F) -> Self
    where
        F: Zero + One,
    {
        Self {
            value,
            eps1: F::ONE,
            eps2: F::ONE,
            eps12: F::ZERO,
        }
    }

    /// Seed the first differentiation direction (`eps1 = 1, eps2 = 0, eps12 = 0`)
    /// for computing mixed partial derivatives `∂²f / (∂x_i ∂x_j)`.
    #[inline]
    pub const fn partial1(value: F) -> Self
    where
        F: Zero + One,
    {
        Self {
            value,
            eps1: F::ONE,
            eps2: F::ZERO,
            eps12: F::ZERO,
        }
    }

    /// Seed the second differentiation direction (`eps1 = 0, eps2 = 1, eps12 = 0`)
    /// for computing mixed partial derivatives `∂²f / (∂x_i ∂x_j)`.
    #[inline]
    pub const fn partial2(value: F) -> Self
    where
        F: Zero + One,
    {
        Self {
            value,
            eps1: F::ZERO,
            eps2: F::ONE,
            eps12: F::ZERO,
        }
    }

    /// Copy out the primal value.
    #[inline]
    #[must_use]
    pub const fn value(&self) -> F
    where
        F: Copy,
    {
        self.value
    }

    /// Copy out the `ε₁` first-order tangent.
    #[inline]
    #[must_use]
    pub const fn eps1(&self) -> F
    where
        F: Copy,
    {
        self.eps1
    }

    /// Copy out the `ε₂` first-order tangent.
    #[inline]
    #[must_use]
    pub const fn eps2(&self) -> F
    where
        F: Copy,
    {
        self.eps2
    }

    /// Copy out the `ε₁ε₂` second-order derivative component.
    #[inline]
    #[must_use]
    pub const fn eps12(&self) -> F
    where
        F: Copy,
    {
        self.eps12
    }

    /// Deconstruct into `(value, eps1, eps2, eps12)`.
    #[inline]
    #[must_use]
    pub fn into_parts(self) -> (F, F, F, F) {
        (self.value, self.eps1, self.eps2, self.eps12)
    }
}

impl<F: Display> Display for HyperDual<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} + {}ε₁ + {}ε₂ + {}ε₁ε₂",
            self.value, self.eps1, self.eps2, self.eps12
        )
    }
}

impl<F: Zero> From<F> for HyperDual<F> {
    #[inline]
    fn from(value: F) -> Self {
        Self::constant(value)
    }
}

impl<F: Zero> Zero for HyperDual<F> {
    const ZERO: Self = Self {
        value: F::ZERO,
        eps1: F::ZERO,
        eps2: F::ZERO,
        eps12: F::ZERO,
    };

    #[inline]
    fn is_zero(&self) -> bool {
        self.value.is_zero() && self.eps1.is_zero() && self.eps2.is_zero() && self.eps12.is_zero()
    }
}

impl<F: Float> One for HyperDual<F> {
    const ONE: Self = Self {
        value: F::ONE,
        eps1: F::ZERO,
        eps2: F::ZERO,
        eps12: F::ZERO,
    };

    #[inline]
    fn is_one(&self) -> bool {
        self.value.is_one() && self.eps1.is_zero() && self.eps2.is_zero() && self.eps12.is_zero()
    }
}

impl<F: Add<Output = F>> Add for HyperDual<F> {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self::new(
            self.value + rhs.value,
            self.eps1 + rhs.eps1,
            self.eps2 + rhs.eps2,
            self.eps12 + rhs.eps12,
        )
    }
}

impl<F: Sub<Output = F>> Sub for HyperDual<F> {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self::new(
            self.value - rhs.value,
            self.eps1 - rhs.eps1,
            self.eps2 - rhs.eps2,
            self.eps12 - rhs.eps12,
        )
    }
}

impl<F: Neg<Output = F>> Neg for HyperDual<F> {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self {
        Self::new(-self.value, -self.eps1, -self.eps2, -self.eps12)
    }
}

impl<F: Float> Mul for HyperDual<F> {
    type Output = Self;

    #[inline]
    #[allow(clippy::suspicious_arithmetic_impl)]
    fn mul(self, rhs: Self) -> Self {
        let value = self.value * rhs.value;
        let eps1 = self.eps1.mul_add(rhs.value, self.value * rhs.eps1);
        let eps2 = self.eps2.mul_add(rhs.value, self.value * rhs.eps2);
        let eps12 = self.eps12.mul_add(
            rhs.value,
            self.eps1.mul_add(
                rhs.eps2,
                self.eps2.mul_add(rhs.eps1, self.value * rhs.eps12),
            ),
        );

        Self::new(value, eps1, eps2, eps12)
    }
}

impl<F: Float> Div for HyperDual<F> {
    type Output = Self;

    #[inline]
    #[allow(clippy::suspicious_arithmetic_impl)]
    fn div(self, rhs: Self) -> Self {
        let value = self.value / rhs.value;
        let u1 = rhs.eps1 / rhs.value;
        let u2 = rhs.eps2 / rhs.value;
        let u12 = rhs.eps12 / rhs.value;

        let eps1 = self.eps1 / rhs.value - value * u1;
        let eps2 = self.eps2 / rhs.value - value * u2;
        let eps12 = self.eps12 / rhs.value - eps1 * u2 - eps2 * u1 - value * u12;

        Self::new(value, eps1, eps2, eps12)
    }
}

impl<F: AddAssign> AddAssign for HyperDual<F> {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        self.value += rhs.value;
        self.eps1 += rhs.eps1;
        self.eps2 += rhs.eps2;
        self.eps12 += rhs.eps12;
    }
}

impl<F: SubAssign> SubAssign for HyperDual<F> {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        self.value -= rhs.value;
        self.eps1 -= rhs.eps1;
        self.eps2 -= rhs.eps2;
        self.eps12 -= rhs.eps12;
    }
}

impl<F: Float> MulAssign for HyperDual<F> {
    #[inline]
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

impl<F: Float> DivAssign for HyperDual<F> {
    #[inline]
    fn div_assign(&mut self, rhs: Self) {
        *self = *self / rhs;
    }
}

impl<F: Float> Add<F> for HyperDual<F> {
    type Output = Self;

    #[inline]
    fn add(self, rhs: F) -> Self {
        Self::new(self.value + rhs, self.eps1, self.eps2, self.eps12)
    }
}

impl<F: Float> Sub<F> for HyperDual<F> {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: F) -> Self {
        Self::new(self.value - rhs, self.eps1, self.eps2, self.eps12)
    }
}

impl<F: Float> Mul<F> for HyperDual<F> {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: F) -> Self {
        Self::new(
            self.value * rhs,
            self.eps1 * rhs,
            self.eps2 * rhs,
            self.eps12 * rhs,
        )
    }
}

impl<F: Float> Div<F> for HyperDual<F> {
    type Output = Self;

    #[inline]
    fn div(self, rhs: F) -> Self {
        Self::new(
            self.value / rhs,
            self.eps1 / rhs,
            self.eps2 / rhs,
            self.eps12 / rhs,
        )
    }
}

impl<F: Float> AddAssign<F> for HyperDual<F> {
    #[inline]
    fn add_assign(&mut self, rhs: F) {
        self.value += rhs;
    }
}

impl<F: Float> SubAssign<F> for HyperDual<F> {
    #[inline]
    fn sub_assign(&mut self, rhs: F) {
        self.value -= rhs;
    }
}

impl<F: Float> MulAssign<F> for HyperDual<F> {
    #[inline]
    fn mul_assign(&mut self, rhs: F) {
        self.value *= rhs;
        self.eps1 *= rhs;
        self.eps2 *= rhs;
        self.eps12 *= rhs;
    }
}

impl<F: Float> DivAssign<F> for HyperDual<F> {
    #[inline]
    fn div_assign(&mut self, rhs: F) {
        self.value /= rhs;
        self.eps1 /= rhs;
        self.eps2 /= rhs;
        self.eps12 /= rhs;
    }
}

macro_rules! impl_left_scalar_ops {
    ($f:ty) => {
        impl Add<HyperDual<$f>> for $f {
            type Output = HyperDual<$f>;

            #[inline]
            fn add(self, rhs: HyperDual<$f>) -> HyperDual<$f> {
                HyperDual::new(self + rhs.value, rhs.eps1, rhs.eps2, rhs.eps12)
            }
        }

        impl Sub<HyperDual<$f>> for $f {
            type Output = HyperDual<$f>;

            #[inline]
            fn sub(self, rhs: HyperDual<$f>) -> HyperDual<$f> {
                HyperDual::new(self - rhs.value, -rhs.eps1, -rhs.eps2, -rhs.eps12)
            }
        }

        impl Mul<HyperDual<$f>> for $f {
            type Output = HyperDual<$f>;

            #[inline]
            fn mul(self, rhs: HyperDual<$f>) -> HyperDual<$f> {
                HyperDual::new(
                    self * rhs.value,
                    self * rhs.eps1,
                    self * rhs.eps2,
                    self * rhs.eps12,
                )
            }
        }

        impl Div<HyperDual<$f>> for $f {
            type Output = HyperDual<$f>;

            #[inline]
            #[allow(clippy::suspicious_arithmetic_impl)]
            fn div(self, rhs: HyperDual<$f>) -> HyperDual<$f> {
                let value = self / rhs.value;
                let u1 = rhs.eps1 / rhs.value;
                let u2 = rhs.eps2 / rhs.value;
                let u12 = rhs.eps12 / rhs.value;

                let eps1 = -value * u1;
                let eps2 = -value * u2;
                let eps12 = value * (2.0 * u1 * u2 - u12);

                HyperDual::new(value, eps1, eps2, eps12)
            }
        }
    };
}

impl_left_scalar_ops!(f32);
impl_left_scalar_ops!(f64);

impl<F: Float> Field for HyperDual<F> {}

impl<F: Copy> Conjugate for HyperDual<F> {
    #[inline]
    fn conj(self) -> Self {
        self
    }
}

impl<F: Float> Magnitude for HyperDual<F> {
    type Real = F;

    #[inline]
    fn abs(self) -> F {
        Magnitude::abs(self.value)
    }

    #[inline]
    fn abs_sq(self) -> F {
        self.value * self.value
    }
}

impl<F: Float> Arithmetic for HyperDual<F> {
    #[inline]
    fn is_finite(self) -> bool {
        self.value.is_finite()
            && self.eps1.is_finite()
            && self.eps2.is_finite()
            && self.eps12.is_finite()
    }

    #[inline]
    fn from_real(re: F) -> Self {
        Self::constant(re)
    }

    #[inline]
    fn real(self) -> F {
        self.value
    }

    #[inline]
    fn imag(self) -> F {
        F::ZERO
    }

    #[inline]
    fn scale(self, s: F) -> Self {
        self * s
    }

    #[inline]
    fn scale_ratio(self, factor: F, divisor: F) -> Self {
        Self::new(
            self.value.scale_ratio(factor, divisor),
            self.eps1.scale_ratio(factor, divisor),
            self.eps2.scale_ratio(factor, divisor),
            self.eps12.scale_ratio(factor, divisor),
        )
    }

    #[inline]
    fn mul_add(self, a: Self, b: Self) -> Self {
        HyperDual::mul_add(self, a, b)
    }
}

impl<F: Float> HyperDual<F> {
    #[inline]
    fn chain2(self, value: F, d1: F, d2: F) -> Self {
        Self::new(
            value,
            d1 * self.eps1,
            d1 * self.eps2,
            d1.mul_add(self.eps12, d2 * (self.eps1 * self.eps2)),
        )
    }

    /// Absolute value `|self|` with directional sign applied to derivatives.
    #[inline]
    pub fn abs(self) -> Self {
        let s = self.value.signum();

        Self::new(
            Magnitude::abs(self.value),
            self.eps1 * s,
            self.eps2 * s,
            self.eps12 * s,
        )
    }

    /// Multiplicative reciprocal `1 / self`.
    #[inline]
    pub fn recip(self) -> Self {
        let r = self.value.recip();
        let u1 = self.eps1 / self.value;
        let u2 = self.eps2 / self.value;
        let u12 = self.eps12 / self.value;

        let two = F::from_f64(2.0);
        Self::new(r, -r * u1, -r * u2, r * (two * u1 * u2 - u12))
    }

    /// Fused multiply-add `self * a + b` with exact first- and second-order rules.
    #[inline]
    pub fn mul_add(self, a: Self, b: Self) -> Self {
        let value = self.value.mul_add(a.value, b.value);
        let eps1 = self
            .eps1
            .mul_add(a.value, self.value.mul_add(a.eps1, b.eps1));
        let eps2 = self
            .eps2
            .mul_add(a.value, self.value.mul_add(a.eps2, b.eps2));
        let eps12 = self.eps12.mul_add(
            a.value,
            self.eps1.mul_add(
                a.eps2,
                self.eps2
                    .mul_add(a.eps1, self.value.mul_add(a.eps12, b.eps12)),
            ),
        );

        Self::new(value, eps1, eps2, eps12)
    }

    /// Square root `sqrt(self)`.
    #[inline]
    pub fn sqrt(self) -> Self {
        let r = self.value.sqrt();
        let d1 = F::ONE / (r + r);
        let d2 = -d1 / (self.value + self.value);

        self.chain2(r, d1, d2)
    }

    /// Real cube root `cbrt(self)`.
    #[inline]
    pub fn cbrt(self) -> Self {
        let r = self.value.cbrt();
        let three = F::from_f64(3.0);
        let d1 = F::ONE / (three * r * r);
        let d2 = -(F::from_f64(2.0) / three) * (d1 / self.value);

        self.chain2(r, d1, d2)
    }

    /// Natural exponential `e^self`.
    #[inline]
    pub fn exp(self) -> Self {
        let e = self.value.exp();
        self.chain2(e, e, e)
    }

    /// Base-two exponential `2^self`.
    #[inline]
    pub fn exp2(self) -> Self {
        let e = self.value.exp2();
        let d1 = e * F::LN_2;
        let d2 = d1 * F::LN_2;

        self.chain2(e, d1, d2)
    }

    /// `exp(self) - 1`, accurate near zero.
    #[inline]
    pub fn exp_m1(self) -> Self {
        let e = self.value.exp();
        self.chain2(self.value.exp_m1(), e, e)
    }

    /// Natural logarithm `ln(self)`.
    #[inline]
    pub fn ln(self) -> Self {
        let u1 = self.eps1 / self.value;
        let u2 = self.eps2 / self.value;
        let eps12 = self.eps12 / self.value - u1 * u2;

        Self::new(self.value.ln(), u1, u2, eps12)
    }

    /// `ln(1 + self)`, accurate near zero.
    #[inline]
    pub fn ln_1p(self) -> Self {
        let w = F::ONE + self.value;
        let u1 = self.eps1 / w;
        let u2 = self.eps2 / w;
        let eps12 = self.eps12 / w - u1 * u2;

        Self::new(self.value.ln_1p(), u1, u2, eps12)
    }

    /// Base-two logarithm `log2(self)`.
    #[inline]
    pub fn log2(self) -> Self {
        let u1 = self.eps1 / self.value;
        let u2 = self.eps2 / self.value;
        let eps12 = (self.eps12 / self.value - u1 * u2) / F::LN_2;

        Self::new(self.value.log2(), u1 / F::LN_2, u2 / F::LN_2, eps12)
    }

    /// Base-ten logarithm `log10(self)`.
    #[inline]
    pub fn log10(self) -> Self {
        let u1 = self.eps1 / self.value;
        let u2 = self.eps2 / self.value;
        let eps12 = (self.eps12 / self.value - u1 * u2) / F::LN_10;

        Self::new(self.value.log10(), u1 / F::LN_10, u2 / F::LN_10, eps12)
    }

    /// Logarithm in an arbitrary real `base`.
    #[inline]
    pub fn log(self, base: F) -> Self {
        let ln_b = base.ln();
        let u1 = self.eps1 / self.value;
        let u2 = self.eps2 / self.value;
        let eps12 = (self.eps12 / self.value - u1 * u2) / ln_b;

        Self::new(self.value.log(base), u1 / ln_b, u2 / ln_b, eps12)
    }

    /// Sine and cosine in radians, sharing one trig evaluation.
    #[inline]
    pub fn sin_cos(self) -> (Self, Self) {
        let (s, c) = self.value.sin_cos();

        (self.chain2(s, c, -s), self.chain2(c, -s, -c))
    }

    /// Sine of an angle in radians.
    #[inline]
    pub fn sin(self) -> Self {
        let (s, c) = self.value.sin_cos();
        self.chain2(s, c, -s)
    }

    /// Cosine of an angle in radians.
    #[inline]
    pub fn cos(self) -> Self {
        let (s, c) = self.value.sin_cos();
        self.chain2(c, -s, -c)
    }

    /// Tangent of an angle in radians.
    #[inline]
    pub fn tan(self) -> Self {
        let t = self.value.tan();
        let c = self.value.cos();
        let u1 = self.eps1 / c;
        let u2 = self.eps2 / c;
        let eps12 = (self.eps12 / c) / c + F::from_f64(2.0) * t * u1 * u2;

        Self::new(t, u1 / c, u2 / c, eps12)
    }

    /// Principal inverse sine in radians.
    #[inline]
    pub fn asin(self) -> Self {
        let u = (F::ONE - self.value) * (F::ONE + self.value);
        let s = u.sqrt();
        let d1 = F::ONE / s;
        let d2 = (self.value / u) / s;

        self.chain2(self.value.asin(), d1, d2)
    }

    /// Principal inverse cosine in radians.
    #[inline]
    pub fn acos(self) -> Self {
        let u = (F::ONE - self.value) * (F::ONE + self.value);
        let s = u.sqrt();
        let d1 = -F::ONE / s;
        let d2 = -(self.value / u) / s;

        self.chain2(self.value.acos(), d1, d2)
    }

    /// Principal inverse tangent in radians.
    #[inline]
    pub fn atan(self) -> Self {
        let h = F::ONE.hypot(self.value);
        let e1 = (self.eps1 / h) / h;
        let e2 = (self.eps2 / h) / h;
        let eps12 = (self.eps12 / h) / h - F::from_f64(2.0) * self.value * e1 * e2;

        Self::new(self.value.atan(), e1, e2, eps12)
    }

    /// Four-quadrant inverse tangent `atan2(self, x)` in radians.
    #[inline]
    pub fn atan2(self, x: Self) -> Self {
        let r = x.value.hypot(self.value);
        let xn = x.value / r;
        let yn = self.value / r;

        let t1 = (xn * self.eps1 - yn * x.eps1) / r;
        let t2 = (xn * self.eps2 - yn * x.eps2) / r;
        let rho1 = (xn * x.eps1 + yn * self.eps1) / r;
        let rho2 = (xn * x.eps2 + yn * self.eps2) / r;
        let eps12 = (xn * self.eps12 - yn * x.eps12) / r - (rho1 * t2 + rho2 * t1);

        Self::new(self.value.atan2(x.value), t1, t2, eps12)
    }

    /// Hyperbolic sine.
    #[inline]
    pub fn sinh(self) -> Self {
        let (s, c) = self.value.sinh_cosh();
        self.chain2(s, c, s)
    }

    /// Hyperbolic cosine.
    #[inline]
    pub fn cosh(self) -> Self {
        let (s, c) = self.value.sinh_cosh();
        self.chain2(c, s, c)
    }

    /// Hyperbolic sine and cosine.
    #[inline]
    pub fn sinh_cosh(self) -> (Self, Self) {
        let (s, c) = self.value.sinh_cosh();

        (self.chain2(s, c, s), self.chain2(c, s, c))
    }

    /// Hyperbolic tangent.
    #[inline]
    pub fn tanh(self) -> Self {
        let t = self.value.tanh();
        let c = self.value.cosh();
        let u1 = self.eps1 / c;
        let u2 = self.eps2 / c;
        let eps12 = (self.eps12 / c) / c - F::from_f64(2.0) * t * u1 * u2;

        Self::new(t, u1 / c, u2 / c, eps12)
    }

    /// Inverse hyperbolic sine.
    #[inline]
    pub fn asinh(self) -> Self {
        let h = F::ONE.hypot(self.value);
        let e1 = self.eps1 / h;
        let e2 = self.eps2 / h;
        let eps12 = self.eps12 / h - (self.value / h) * e1 * e2;

        Self::new(self.value.asinh(), e1, e2, eps12)
    }

    /// Inverse hyperbolic cosine.
    #[inline]
    pub fn acosh(self) -> Self {
        let s = (self.value - F::ONE).sqrt() * (self.value + F::ONE).sqrt();
        let e1 = self.eps1 / s;
        let e2 = self.eps2 / s;
        let eps12 = self.eps12 / s - (self.value / s) * e1 * e2;

        Self::new(self.value.acosh(), e1, e2, eps12)
    }

    /// Inverse hyperbolic tangent.
    #[inline]
    pub fn atanh(self) -> Self {
        let u = (F::ONE - self.value) * (F::ONE + self.value);
        let e1 = self.eps1 / u;
        let e2 = self.eps2 / u;
        let eps12 = self.eps12 / u + F::from_f64(2.0) * self.value * e1 * e2;

        Self::new(self.value.atanh(), e1, e2, eps12)
    }

    /// Integer power `self^exp`.
    #[inline]
    pub fn powi(self, exp: i32) -> Self {
        if exp == 0 {
            return Self::ONE;
        }

        if exp == 1 {
            return self;
        }

        if exp == 2 {
            return self * self;
        }

        let val = Elementary::powi(self.value, exp);
        let ef = F::from_f64(f64::from(exp));
        let ef_m1 = F::from_f64(f64::from(exp) - 1.0);

        let d1 = match exp.checked_sub(1) {
            Some(prev) => ef * Elementary::powi(self.value, prev),
            None => ef * (val / self.value),
        };
        let d2 = match exp.checked_sub(2) {
            Some(prev2) => ef * ef_m1 * Elementary::powi(self.value, prev2),
            None => ef_m1 * (d1 / self.value),
        };

        self.chain2(val, d1, d2)
    }

    /// Real power `self^exp` for a constant real exponent.
    #[inline]
    pub fn powf_real(self, exp: F) -> Self {
        if exp == F::ZERO {
            return Self::constant(self.value.powf(exp));
        }

        if exp == F::ONE {
            return self;
        }

        let two = F::from_f64(2.0);

        if exp == two {
            return self * self;
        }

        let val = self.value.powf(exp);
        let d1 = exp * self.value.powf(exp - F::ONE);
        let d2 = exp * (exp - F::ONE) * self.value.powf(exp - two);

        self.chain2(val, d1, d2)
    }

    /// Power `self^exp` differentiating both base and exponent.
    #[inline]
    pub fn powf(self, exp: Self) -> Self {
        if exp.eps1 == F::ZERO && exp.eps2 == F::ZERO && exp.eps12 == F::ZERO {
            return self.powf_real(exp.value);
        }

        let val = self.value.powf(exp.value);
        let ln_u = self.value.ln();
        let u1 = self.eps1 / self.value;
        let u2 = self.eps2 / self.value;
        let u12 = self.eps12 / self.value - u1 * u2;

        let w1 = exp.eps1.mul_add(ln_u, exp.value * u1);
        let w2 = exp.eps2.mul_add(ln_u, exp.value * u2);
        let w12 = exp.eps12.mul_add(
            ln_u,
            exp.eps1.mul_add(u2, exp.eps2.mul_add(u1, exp.value * u12)),
        );

        Self::new(val, val * w1, val * w2, val * (w12 + w1 * w2))
    }

    /// Euclidean norm `sqrt(self^2 + other^2)` without intermediate overflow.
    #[inline]
    pub fn hypot(self, other: Self) -> Self {
        let r = self.value.hypot(other.value);

        if r == F::ZERO {
            if self.eps1 == F::ZERO
                && self.eps2 == F::ZERO
                && self.eps12 == F::ZERO
                && other.eps1 == F::ZERO
                && other.eps2 == F::ZERO
                && other.eps12 == F::ZERO
            {
                return Self::ZERO;
            }

            return Self::new(F::ZERO, F::NAN, F::NAN, F::NAN);
        }

        let xn = self.value / r;
        let yn = other.value / r;

        let r1 = xn * self.eps1 + yn * other.eps1;
        let r2 = xn * self.eps2 + yn * other.eps2;
        let p1 = xn * other.eps1 - yn * self.eps1;
        let p2 = xn * other.eps2 - yn * self.eps2;
        let r12 = xn * self.eps12 + yn * other.eps12 + p1 * (p2 / r);

        Self::new(r, r1, r2, r12)
    }
}

impl<F: Float> Elementary for HyperDual<F> {
    #[inline]
    fn sin(self) -> Self {
        HyperDual::sin(self)
    }

    #[inline]
    fn cos(self) -> Self {
        HyperDual::cos(self)
    }

    #[inline]
    fn tan(self) -> Self {
        HyperDual::tan(self)
    }

    #[inline]
    fn sin_cos(self) -> (Self, Self) {
        HyperDual::sin_cos(self)
    }

    #[inline]
    fn asin(self) -> Self {
        HyperDual::asin(self)
    }

    #[inline]
    fn acos(self) -> Self {
        HyperDual::acos(self)
    }

    #[inline]
    fn atan(self) -> Self {
        HyperDual::atan(self)
    }

    #[inline]
    fn sinh(self) -> Self {
        HyperDual::sinh(self)
    }

    #[inline]
    fn cosh(self) -> Self {
        HyperDual::cosh(self)
    }

    #[inline]
    fn sinh_cosh(self) -> (Self, Self) {
        HyperDual::sinh_cosh(self)
    }

    #[inline]
    fn tanh(self) -> Self {
        HyperDual::tanh(self)
    }

    #[inline]
    fn asinh(self) -> Self {
        HyperDual::asinh(self)
    }

    #[inline]
    fn acosh(self) -> Self {
        HyperDual::acosh(self)
    }

    #[inline]
    fn atanh(self) -> Self {
        HyperDual::atanh(self)
    }

    #[inline]
    fn recip(self) -> Self {
        HyperDual::recip(self)
    }

    #[inline]
    fn powi(self, exponent: i32) -> Self {
        HyperDual::powi(self, exponent)
    }

    #[inline]
    fn powf(self, exponent: Self::Real) -> Self {
        HyperDual::powf_real(self, exponent)
    }

    #[inline]
    fn exp(self) -> Self {
        HyperDual::exp(self)
    }

    #[inline]
    fn exp2(self) -> Self {
        HyperDual::exp2(self)
    }

    #[inline]
    fn exp_m1(self) -> Self {
        HyperDual::exp_m1(self)
    }

    #[inline]
    fn ln(self) -> Self {
        HyperDual::ln(self)
    }

    #[inline]
    fn ln_1p(self) -> Self {
        HyperDual::ln_1p(self)
    }

    #[inline]
    fn log(self, base: Self::Real) -> Self {
        HyperDual::log(self, base)
    }

    #[inline]
    fn log2(self) -> Self {
        HyperDual::log2(self)
    }

    #[inline]
    fn log10(self) -> Self {
        HyperDual::log10(self)
    }

    #[inline]
    fn sqrt(self) -> Self {
        HyperDual::sqrt(self)
    }

    #[inline]
    fn cbrt(self) -> Self {
        HyperDual::cbrt(self)
    }
}

/// Evaluate a scalar function together with its exact first and second
/// derivatives `(f(x), f'(x), f''(x))` in a single forward pass using
/// [`HyperDual`].
#[inline]
pub fn second_derivative<F: Float>(
    mut f: impl FnMut(HyperDual<F>) -> HyperDual<F>,
    x: F,
) -> (F, F, F) {
    let out = f(HyperDual::variable(x));

    (out.value, out.eps1, out.eps12)
}

/// Evaluate a scalar function `f: R^N -> R`, its exact gradient `∇f(x)`, and
/// its exact symmetric Hessian matrix `H[i][j] = ∂²f / (∂x_i ∂x_j)` using
/// `N * (N + 1) / 2` forward passes of [`HyperDual`].
#[inline]
pub fn hessian_forward<F: Float, const N: usize>(
    mut f: impl FnMut([HyperDual<F>; N]) -> HyperDual<F>,
    x: [F; N],
) -> (F, [F; N], [[F; N]; N]) {
    if N == 0 {
        let out = f(core::array::from_fn(|_| HyperDual::ZERO));
        return (out.value, [F::ZERO; N], [[F::ZERO; N]; N]);
    }

    let mut value = F::ZERO;
    let mut grad = [F::ZERO; N];
    let mut hess = [[F::ZERO; N]; N];

    for i in 0..N {
        let diag_seeds = core::array::from_fn(|k| {
            if k == i {
                HyperDual::variable(x[k])
            } else {
                HyperDual::constant(x[k])
            }
        });

        let diag = f(diag_seeds);

        if i == 0 {
            value = diag.value;
        }

        grad[i] = diag.eps1;
        hess[i][i] = diag.eps12;

        for j in (i + 1)..N {
            let mixed_seeds = core::array::from_fn(|k| {
                if k == i {
                    HyperDual::partial1(x[k])
                } else if k == j {
                    HyperDual::partial2(x[k])
                } else {
                    HyperDual::constant(x[k])
                }
            });

            let mixed = f(mixed_seeds);

            hess[i][j] = mixed.eps12;
            hess[j][i] = mixed.eps12;
        }
    }

    (value, grad, hess)
}

#[cfg(test)]
mod tests {
    use std::format;

    use super::*;

    #[test]
    fn elementary_second_derivatives_match_analytic_formulas_in_f32_and_f64() {
        fn check<F: Float>(tol: F) {
            let near = |a: F, b: F, name: &str| {
                assert!(
                    (a - b).abs() <= tol * (F::ONE + b.abs()),
                    "{name}: got {}, expected {}",
                    a.to_f64(),
                    b.to_f64()
                );
            };

            let x0 = F::from_f64(0.6);
            let y0 = F::from_f64(1.3);
            let two = F::from_f64(2.0);
            let three = F::from_f64(3.0);

            // abs
            let (v, d1, d2) = second_derivative(HyperDual::abs, -x0);
            near(v, x0, "abs v");
            near(d1, -F::ONE, "abs d1");
            near(d2, F::ZERO, "abs d2");

            // recip: 1/x -> -1/x^2, 2/x^3
            let (_, d1, d2) = second_derivative(HyperDual::recip, x0);
            near(d1, -F::ONE / (x0 * x0), "recip d1");
            near(d2, two / (x0 * x0 * x0), "recip d2");

            // sqrt: x^(1/2) -> 1/(2*sqrt(x)), -1/(4*x^(3/2))
            let (_, d1, d2) = second_derivative(HyperDual::sqrt, x0);
            near(d1, F::from_f64(0.5) / x0.sqrt(), "sqrt d1");
            near(d2, -F::from_f64(0.25) / (x0 * x0.sqrt()), "sqrt d2");

            // cbrt: x^(1/3) -> (1/3)x^(-2/3), -(2/9)x^(-5/3)
            let (_, d1, d2) = second_derivative(HyperDual::cbrt, x0);
            let r = x0.cbrt();
            near(d1, F::ONE / (three * r * r), "cbrt d1");
            near(d2, -two / (F::from_f64(9.0) * x0 * r * r), "cbrt d2");

            // exp, exp2, exp_m1
            let (_, d1, d2) = second_derivative(HyperDual::exp, x0);
            near(d1, x0.exp(), "exp d1");
            near(d2, x0.exp(), "exp d2");

            let (_, d1, d2) = second_derivative(HyperDual::exp2, x0);
            near(d1, x0.exp2() * F::LN_2, "exp2 d1");
            near(d2, x0.exp2() * F::LN_2 * F::LN_2, "exp2 d2");

            let (v, d1, d2) = second_derivative(HyperDual::exp_m1, x0);
            near(v, x0.exp_m1(), "exp_m1 v");
            near(d1, x0.exp(), "exp_m1 d1");
            near(d2, x0.exp(), "exp_m1 d2");

            // ln, ln_1p, log2, log10, log
            let (_, d1, d2) = second_derivative(HyperDual::ln, x0);
            near(d1, F::ONE / x0, "ln d1");
            near(d2, -F::ONE / (x0 * x0), "ln d2");

            let (_, d1, d2) = second_derivative(HyperDual::ln_1p, x0);
            let w = F::ONE + x0;
            near(d1, F::ONE / w, "ln_1p d1");
            near(d2, -F::ONE / (w * w), "ln_1p d2");

            let (_, d1, d2) = second_derivative(HyperDual::log2, x0);
            near(d1, F::ONE / (x0 * F::LN_2), "log2 d1");
            near(d2, -F::ONE / (x0 * x0 * F::LN_2), "log2 d2");

            let (_, d1, d2) = second_derivative(HyperDual::log10, x0);
            near(d1, F::ONE / (x0 * F::LN_10), "log10 d1");
            near(d2, -F::ONE / (x0 * x0 * F::LN_10), "log10 d2");

            let (_, d1, d2) = second_derivative(|t| t.log(three), x0);
            near(d1, F::ONE / (x0 * three.ln()), "log d1");
            near(d2, -F::ONE / (x0 * x0 * three.ln()), "log d2");

            // sin, cos, tan
            let (_, d1, d2) = second_derivative(HyperDual::sin, x0);
            near(d1, x0.cos(), "sin d1");
            near(d2, -x0.sin(), "sin d2");

            let (_, d1, d2) = second_derivative(HyperDual::cos, x0);
            near(d1, -x0.sin(), "cos d1");
            near(d2, -x0.cos(), "cos d2");

            let (_, d1, d2) = second_derivative(HyperDual::tan, x0);
            let sec2 = F::ONE / (x0.cos() * x0.cos());
            near(d1, sec2, "tan d1");
            near(d2, two * x0.tan() * sec2, "tan d2");

            // asin, acos, atan
            let u = F::ONE - x0 * x0;
            let (_, d1, d2) = second_derivative(HyperDual::asin, x0);
            near(d1, F::ONE / u.sqrt(), "asin d1");
            near(d2, x0 / (u * u.sqrt()), "asin d2");

            let (_, d1, d2) = second_derivative(HyperDual::acos, x0);
            near(d1, -F::ONE / u.sqrt(), "acos d1");
            near(d2, -x0 / (u * u.sqrt()), "acos d2");

            let q = F::ONE + x0 * x0;
            let (_, d1, d2) = second_derivative(HyperDual::atan, x0);
            near(d1, F::ONE / q, "atan d1");
            near(d2, -two * x0 / (q * q), "atan d2");

            // sinh, cosh, tanh
            let (_, d1, d2) = second_derivative(HyperDual::sinh, x0);
            near(d1, x0.cosh(), "sinh d1");
            near(d2, x0.sinh(), "sinh d2");

            let (_, d1, d2) = second_derivative(HyperDual::cosh, x0);
            near(d1, x0.sinh(), "cosh d1");
            near(d2, x0.cosh(), "cosh d2");

            let (_, d1, d2) = second_derivative(HyperDual::tanh, x0);
            let sech2 = F::ONE / (x0.cosh() * x0.cosh());
            near(d1, sech2, "tanh d1");
            near(d2, -two * x0.tanh() * sech2, "tanh d2");

            // asinh, acosh, atanh
            let (_, d1, d2) = second_derivative(HyperDual::asinh, x0);
            near(d1, F::ONE / q.sqrt(), "asinh d1");
            near(d2, -x0 / (q * q.sqrt()), "asinh d2");

            let z0 = F::from_f64(2.5);
            let zu = z0 * z0 - F::ONE;
            let (_, d1, d2) = second_derivative(HyperDual::acosh, z0);
            near(d1, F::ONE / zu.sqrt(), "acosh d1");
            near(d2, -z0 / (zu * zu.sqrt()), "acosh d2");

            let (_, d1, d2) = second_derivative(HyperDual::atanh, x0);
            near(d1, F::ONE / u, "atanh d1");
            near(d2, two * x0 / (u * u), "atanh d2");

            // powi & powf
            let (_, d1, d2) = second_derivative(|t| t.powi(4), x0);
            near(d1, F::from_f64(4.0) * x0 * x0 * x0, "powi(4) d1");
            near(d2, F::from_f64(12.0) * x0 * x0, "powi(4) d2");

            let (_, d1, d2) = second_derivative(|t| t.powi(-2), x0);
            near(
                d1,
                F::from_f64(-2.0) * Elementary::powi(x0, -3),
                "powi(-2) d1",
            );
            near(
                d2,
                F::from_f64(6.0) * Elementary::powi(x0, -4),
                "powi(-2) d2",
            );

            // x^2 at x = 0 must give exact (0, 0, 2)
            assert_eq!(
                second_derivative(|t| t.powi(2), F::ZERO),
                (F::ZERO, F::ZERO, two)
            );
            assert_eq!(
                second_derivative(|t| t.powf(HyperDual::constant(two)), F::ZERO),
                (F::ZERO, F::ZERO, two)
            );

            // d²/dx² (x^x) = x^x * ((1 + ln x)^2 + 1/x)
            let (_, d1, d2) = second_derivative(|t| t.powf(t), x0);
            let xx = x0.powf(x0);
            let s = F::ONE + x0.ln();
            near(d1, xx * s, "x^x d1");
            near(d2, xx * (s * s + F::ONE / x0), "x^x d2");

            // Binary hypot and atan2 Hessians at (x0, y0)
            let (_, g_hyp, h_hyp) = hessian_forward(|[x, y]| x.hypot(y), [x0, y0]);
            let r = x0.hypot(y0);
            let r3 = r * r * r;
            near(g_hyp[0], x0 / r, "hypot gx");
            near(g_hyp[1], y0 / r, "hypot gy");
            near(h_hyp[0][0], (y0 * y0) / r3, "hypot Hxx");
            near(h_hyp[0][1], -(x0 * y0) / r3, "hypot Hxy");
            near(h_hyp[1][0], -(x0 * y0) / r3, "hypot Hyx");
            near(h_hyp[1][1], (x0 * x0) / r3, "hypot Hyy");

            let (_, g_at2, h_at2) = hessian_forward(|[x, y]| y.atan2(x), [x0, y0]);
            let r2 = x0 * x0 + y0 * y0;
            let r4 = r2 * r2;
            near(g_at2[0], -y0 / r2, "atan2 gx");
            near(g_at2[1], x0 / r2, "atan2 gy");
            near(h_at2[0][0], two * x0 * y0 / r4, "atan2 Hxx");
            near(h_at2[0][1], (y0 * y0 - x0 * x0) / r4, "atan2 Hxy");
            near(h_at2[1][0], (y0 * y0 - x0 * x0) / r4, "atan2 Hyx");
            near(h_at2[1][1], -two * x0 * y0 / r4, "atan2 Hyy");
        }

        check::<f64>(1e-12);
        check::<f32>(1e-4);
    }

    #[test]
    fn hessian_forward_matches_rosenbrock_and_mixed_transcendentals() {
        // Rosenbrock: f(x, y) = (1 - x)^2 + 100 * (y - x^2)^2
        let (x, y) = (1.2_f64, 1.5_f64);
        let (val, grad, hess) = hessian_forward(
            |[a, b]: [HyperDual<f64>; 2]| {
                let t1 = 1.0 - a;
                let t2 = b - a * a;
                t1 * t1 + 100.0 * t2 * t2
            },
            [x, y],
        );

        let expected_val = (1.0 - x).powi(2) + 100.0 * (y - x * x).powi(2);
        let expected_grad = [
            -2.0 * (1.0 - x) - 400.0 * x * (y - x * x),
            200.0 * (y - x * x),
        ];
        let expected_hess = [
            [2.0 - 400.0 * y + 1200.0 * x * x, -400.0 * x],
            [-400.0 * x, 200.0],
        ];

        assert!((val - expected_val).abs() <= 1e-13);

        for i in 0..2 {
            assert!((grad[i] - expected_grad[i]).abs() <= 1e-12);

            for j in 0..2 {
                assert!((hess[i][j] - expected_hess[i][j]).abs() <= 1e-11);
            }
        }

        // 3D non-separable function: f(x, y, z) = exp(x * y) * sin(z) + x^y / (1 + z^2)
        let p = [1.4_f64, 0.8, -0.5];
        let (_, _, h3) = hessian_forward(
            |[a, b, c]: [HyperDual<f64>; 3]| (a * b).exp() * c.sin() + a.powf(b) / (1.0 + c * c),
            p,
        );

        // Symmetry and exact mixed ∂²f/(∂x∂y) check:
        for i in 0..3 {
            for j in 0..3 {
                assert_eq!(h3[i][j], h3[j][i]);
            }
        }

        let (px, py, pz) = (p[0], p[1], p[2]);
        let expected_hxy = (px * py).exp() * (1.0 + px * py) * pz.sin()
            + px.powf(py - 1.0) * (1.0 + py * px.ln()) / (1.0 + pz * pz);

        assert!((h3[0][1] - expected_hxy).abs() <= 1e-12);

        // Zero-dimensional edge case
        let (z_val, z_grad, z_hess) = hessian_forward(|_: [HyperDual<f64>; 0]| 3.5.into(), []);

        assert_eq!(z_val, 3.5);
        assert_eq!(z_grad, [0.0; 0]);
        assert_eq!(z_hess, [[0.0; 0]; 0]);
    }

    #[test]
    fn display_identities_generic_elementary_and_scalar_ops() {
        fn composite<T: Elementary>(x: T) -> T {
            (x * x + T::ONE).sin().exp()
        }

        let h = HyperDual::new(1.5_f64, 2.0, -3.0, 4.0);

        assert_eq!(format!("{h}"), "1.5 + 2ε₁ + -3ε₂ + 4ε₁ε₂");
        assert!(HyperDual::<f64>::ZERO.is_zero());
        assert!(HyperDual::<f64>::ONE.is_one());

        // Left scalar division: d/dx (6 / x) = -6/x^2, d²/dx² = 12/x^3
        let inv = 6.0 / HyperDual::variable(2.0_f64);

        assert!((inv.value() - 3.0).abs() <= 1e-15);
        assert!((inv.eps1() - (-1.5)).abs() <= 1e-15);
        assert!((inv.eps12() - 1.5).abs() <= 1e-15);

        // Generic Elementary compatibility at x = 0.5
        let x0 = 0.5_f64;
        let out = composite(HyperDual::variable(x0));
        let u = x0 * x0 + 1.0;
        let f = u.sin().exp();
        let fp = f * u.cos() * 2.0 * x0;
        let fpp = fp * u.cos() * 2.0 * x0 + f * (-u.sin() * 4.0 * x0 * x0 + u.cos() * 2.0);

        assert!((out.value() - f).abs() <= 1e-14);
        assert!((out.eps1() - fp).abs() <= 1e-13);
        assert!((out.eps12() - fpp).abs() <= 1e-12);
    }

    #[cfg(feature = "serde")]
    #[test]
    fn hyper_dual_serde_roundtrip() {
        let h = HyperDual::new(1.25_f64, -0.5, 2.0, 3.75);
        let json = serde_json::to_string(&h).unwrap();
        let back: HyperDual<f64> = serde_json::from_str(&json).unwrap();

        assert_eq!(back, h);
    }
}

//! Second-order forward-mode hyper-dual numbers `HyperDual<F>`.
//!
//! [`HyperDual<F>`] represents a number of the form
//! `value + eps1 * ε₁ + eps2 * ε₂ + eps12 * ε₁ε₂` where `ε₁² = ε₂² = 0` and
//! `ε₁ε₂ = ε₂ε₁ ≠ 0`. Evaluating a function on hyper-dual inputs computes exact
//! first and second derivatives (including mixed partial derivatives and dense
//! Hessians via [`second_derivative`] and [`hessian_forward`]) with zero
//! subtractive cancellation and zero heap allocation.

#[cfg(feature = "alloc")]
use alloc::vec;
#[cfg(feature = "alloc")]
use alloc::vec::Vec;
use core::fmt::{self, Display};
use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use broomstick_core::{Elementary, Field, Float, Magnitude, One, Zero};
#[cfg(feature = "alloc")]
use broomstick_views::MatrixViewMut;

#[cfg(feature = "alloc")]
use crate::Error;
use crate::dual::{exp_tangent, exp2_tangent};
use crate::macros::{
    impl_ad_traits, impl_elementary_forward, impl_left_scalar_ops, impl_right_scalar_ops,
};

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

impl_right_scalar_ops!([F: Float] for HyperDual<F>, scalar = F);
impl_left_scalar_ops!(
    f32 => [] HyperDual<f32> : HyperDual,
    f64 => [] HyperDual<f64> : HyperDual,
);

impl<F: Float> Field for HyperDual<F> {}

impl_ad_traits!(
    ty = HyperDual<F>,
    inherent = HyperDual,
    real = F,
    copy_generics = [F: Copy],
    float_generics = [F: Float],
    is_finite = |s| {
        s.value.is_finite() && s.eps1.is_finite() && s.eps2.is_finite() && s.eps12.is_finite()
    },
    scale_ratio = |s, factor, divisor| Self::new(
        s.value.scale_ratio(factor, divisor),
        s.eps1.scale_ratio(factor, divisor),
        s.eps2.scale_ratio(factor, divisor),
        s.eps12.scale_ratio(factor, divisor),
    ),
);

#[inline]
fn exp_ab_term<F: Float>(x: F, e: F, e1: F, e2: F, a: F, b: F) -> F {
    let p1 = e1 * b;

    if p1.is_finite() && (p1 != F::ZERO || a == F::ZERO || b == F::ZERO) {
        return p1;
    }

    let p2 = e2 * a;

    if p2.is_finite() && (p2 != F::ZERO || a == F::ZERO || b == F::ZERO) {
        return p2;
    }

    exp_tangent(x, e, a * b)
}

#[inline]
fn exp2_ab_term<F: Float>(x: F, e: F, e1: F, e2: F, a: F, b: F) -> F {
    let p1 = e1 * (F::LN_2 * b);

    if p1.is_finite() && (p1 != F::ZERO || a == F::ZERO || b == F::ZERO) {
        return p1;
    }

    let p2 = e2 * (F::LN_2 * a);

    if p2.is_finite() && (p2 != F::ZERO || a == F::ZERO || b == F::ZERO) {
        return p2;
    }

    exp2_tangent(x, e, F::LN_2 * (a * b))
}

impl<F: Float> HyperDual<F> {
    #[inline]
    fn scale_scalar(self, rhs: F) -> Self {
        Self::new(
            self.value * rhs,
            self.eps1 * rhs,
            self.eps2 * rhs,
            self.eps12 * rhs,
        )
    }

    #[inline]
    fn div_scalar(self, rhs: F) -> Self {
        Self::new(
            self.value / rhs,
            self.eps1 / rhs,
            self.eps2 / rhs,
            self.eps12 / rhs,
        )
    }

    #[inline]
    fn left_div_scalar(self, lhs: F) -> Self {
        let value = lhs / self.value;
        let u1 = self.eps1 / self.value;
        let u2 = self.eps2 / self.value;
        let u12 = self.eps12 / self.value;

        let eps1 = -value * u1;
        let eps2 = -value * u2;
        let eps12 = value * (F::from_f64(2.0) * u1 * u2 - u12);

        Self::new(value, eps1, eps2, eps12)
    }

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

    #[inline]
    fn exp_with_primal(self, value: F, e: F) -> Self {
        let eps1 = exp_tangent(self.value, e, self.eps1);
        let eps2 = exp_tangent(self.value, e, self.eps2);
        let t_c = exp_tangent(self.value, e, self.eps12);
        let t_ab = exp_ab_term(self.value, e, eps1, eps2, self.eps1, self.eps2);

        Self::new(value, eps1, eps2, t_c + t_ab)
    }

    /// Natural exponential `e^self`.
    #[inline]
    pub fn exp(self) -> Self {
        let e = self.value.exp();
        self.exp_with_primal(e, e)
    }

    /// Base-two exponential `2^self`.
    #[inline]
    pub fn exp2(self) -> Self {
        let e = self.value.exp2();
        let eps1 = exp2_tangent(self.value, e, self.eps1);
        let eps2 = exp2_tangent(self.value, e, self.eps2);
        let t_c = exp2_tangent(self.value, e, self.eps12);
        let t_ab = exp2_ab_term(self.value, e, eps1, eps2, self.eps1, self.eps2);

        Self::new(e, eps1, eps2, t_c + t_ab)
    }

    /// `exp(self) - 1`, accurate near zero.
    #[inline]
    pub fn exp_m1(self) -> Self {
        let e = self.value.exp();
        self.exp_with_primal(self.value.exp_m1(), e)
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

    /// Error function `erf(self)` with exact first and second derivatives.
    #[inline]
    pub fn erf(self) -> Self {
        let val = broomstick_core::special::erf(self.value);
        let d1 = F::FRAC_2_SQRT_PI * (-(self.value * self.value)).exp();
        let d2 = -(F::from_f64(2.0) * self.value) * d1;

        self.chain2(val, d1, d2)
    }

    /// Complementary error function `erfc(self)` with exact first and second derivatives.
    #[inline]
    pub fn erfc(self) -> Self {
        let val = broomstick_core::special::erfc(self.value);
        let d1 = -F::FRAC_2_SQRT_PI * (-(self.value * self.value)).exp();
        let d2 = -(F::from_f64(2.0) * self.value) * d1;

        self.chain2(val, d1, d2)
    }
}

impl_elementary_forward!([F: Float] for HyperDual<F> => HyperDual);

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

/// Evaluate a runtime-sized scalar function `f: R^N -> R`, writing its exact
/// gradient `∇f(x)` into `grad_out` and its exact symmetric Hessian
/// `H[(i, j)] = ∂²f / (∂x_i ∂x_j)` into `hess_out` using `N * (N + 1) / 2`
/// forward passes of [`HyperDual`].
///
/// Neither `grad_out` nor `hess_out` is modified unless all passes produce
/// finite values and derivatives.
///
/// # Errors
/// Returns [`Error::Shape`] if `grad_out.len() != x.len()`,
/// `hess_out.nrows() != x.len()`, or `hess_out.ncols() != x.len()`, or
/// [`Error::Range`] if any evaluated value or derivative is non-finite.
#[cfg(feature = "alloc")]
pub fn hessian_forward_into<F: Float>(
    mut f: impl FnMut(&[HyperDual<F>]) -> HyperDual<F>,
    x: &[F],
    grad_out: &mut [F],
    mut hess_out: MatrixViewMut<'_, F>,
) -> Result<F, Error> {
    let n = x.len();

    if grad_out.len() != n || hess_out.nrows() != n || hess_out.ncols() != n {
        return Err(Error::Shape);
    }

    if n == 0 {
        let out = f(&[]);

        if !out.value.is_finite() {
            return Err(Error::Range);
        }

        return Ok(out.value);
    }

    let mut seeds: Vec<HyperDual<F>> = x.iter().copied().map(HyperDual::constant).collect();
    let mut grad = Vec::with_capacity(n);
    let mut hess = vec![F::ZERO; n * n];
    let mut value = F::ZERO;

    for i in 0..n {
        seeds[i] = HyperDual::variable(x[i]);
        let diag = f(&seeds);

        if !broomstick_core::Arithmetic::is_finite(diag) {
            return Err(Error::Range);
        }

        if i == 0 {
            value = diag.value;
        }

        grad.push(diag.eps1);
        hess[i * n + i] = diag.eps12;

        seeds[i] = HyperDual::partial1(x[i]);

        for j in (i + 1)..n {
            seeds[j] = HyperDual::partial2(x[j]);
            let mixed = f(&seeds);
            seeds[j] = HyperDual::constant(x[j]);

            if !broomstick_core::Arithmetic::is_finite(mixed) {
                return Err(Error::Range);
            }

            hess[i * n + j] = mixed.eps12;
            hess[j * n + i] = mixed.eps12;
        }

        seeds[i] = HyperDual::constant(x[i]);
    }

    grad_out.copy_from_slice(&grad);

    for i in 0..n {
        for j in 0..n {
            hess_out[(i, j)] = hess[i * n + j];
        }
    }

    Ok(value)
}

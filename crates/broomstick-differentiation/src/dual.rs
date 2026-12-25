//! Forward-mode first-order dual numbers `Dual<V, D>`.
//!
//! [`Dual<V, D>`] pairs a primal value of type `V` with a directional tangent
//! of type `D` (defaulting to `V`). Allowing `V` and `D` to differ supports
//! physical unit systems where a value and its rate of change carry distinct
//! types (e.g. `Dual<Length, Velocity>`), while `Dual<f64>` and `Dual<f32>`
//! provide full elementary functions and implement [`Field`] and [`Elementary`].

use core::fmt::{self, Display};
use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use broomstick_core::{Arithmetic, Conjugate, Elementary, Field, Float, Magnitude, One, Zero};

/// First-order forward-mode dual number `value + tangent * ε` (`ε² = 0`).
///
/// The primal value (`V`) and tangent (`D`) may have independent types.
/// Equality compares both `value` and `tangent`; no total or partial ordering
/// is implemented so branch decisions remain explicit on `.value`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[must_use]
pub struct Dual<V, D = V> {
    /// Primal value.
    pub value: V,
    /// Directional derivative (tangent) component.
    pub tangent: D,
}

impl<V, D> Dual<V, D> {
    /// Construct a dual number from its primal value and directional tangent.
    #[inline]
    pub const fn new(value: V, tangent: D) -> Self {
        Self { value, tangent }
    }

    /// Lift a constant with zero tangent.
    #[inline]
    pub const fn constant(value: V) -> Self
    where
        D: Zero,
    {
        Self {
            value,
            tangent: D::ZERO,
        }
    }

    /// Seed an independent variable with unit tangent.
    #[inline]
    pub const fn variable(value: V) -> Self
    where
        D: One,
    {
        Self {
            value,
            tangent: D::ONE,
        }
    }

    /// Copy out the primal value.
    #[inline]
    #[must_use]
    pub const fn value(&self) -> V
    where
        V: Copy,
    {
        self.value
    }

    /// Copy out the directional tangent.
    #[inline]
    #[must_use]
    pub const fn tangent(&self) -> D
    where
        D: Copy,
    {
        self.tangent
    }

    /// Deconstruct into `(value, tangent)`.
    #[inline]
    #[must_use]
    pub fn into_parts(self) -> (V, D) {
        (self.value, self.tangent)
    }

    /// Transform the value and tangent independently.
    #[inline]
    pub fn map<V2, D2>(
        self,
        f_value: impl FnOnce(V) -> V2,
        f_tangent: impl FnOnce(D) -> D2,
    ) -> Dual<V2, D2> {
        Dual::new(f_value(self.value), f_tangent(self.tangent))
    }
}

impl<V: Display, D: Display> Display for Dual<V, D> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} + {}ε", self.value, self.tangent)
    }
}

impl<F: Float> From<F> for Dual<F, F> {
    #[inline]
    fn from(value: F) -> Self {
        Self::constant(value)
    }
}

impl<V: Zero, D: Zero> Zero for Dual<V, D> {
    const ZERO: Self = Self {
        value: V::ZERO,
        tangent: D::ZERO,
    };

    #[inline]
    fn is_zero(&self) -> bool {
        self.value.is_zero() && self.tangent.is_zero()
    }
}

impl<V: One, D: Zero> One for Dual<V, D>
where
    Self: Mul<Output = Self>,
{
    const ONE: Self = Self {
        value: V::ONE,
        tangent: D::ZERO,
    };

    #[inline]
    fn is_one(&self) -> bool {
        self.value.is_one() && self.tangent.is_zero()
    }
}

impl<V, D, W, E> Add<Dual<W, E>> for Dual<V, D>
where
    V: Add<W>,
    D: Add<E>,
{
    type Output = Dual<V::Output, D::Output>;

    #[inline]
    fn add(self, rhs: Dual<W, E>) -> Self::Output {
        Dual::new(self.value + rhs.value, self.tangent + rhs.tangent)
    }
}

impl<V, D, W, E> Sub<Dual<W, E>> for Dual<V, D>
where
    V: Sub<W>,
    D: Sub<E>,
{
    type Output = Dual<V::Output, D::Output>;

    #[inline]
    fn sub(self, rhs: Dual<W, E>) -> Self::Output {
        Dual::new(self.value - rhs.value, self.tangent - rhs.tangent)
    }
}

impl<V: Neg, D: Neg> Neg for Dual<V, D> {
    type Output = Dual<V::Output, D::Output>;

    #[inline]
    fn neg(self) -> Self::Output {
        Dual::new(-self.value, -self.tangent)
    }
}

impl<V, D, W, E> AddAssign<Dual<W, E>> for Dual<V, D>
where
    V: AddAssign<W>,
    D: AddAssign<E>,
{
    #[inline]
    fn add_assign(&mut self, rhs: Dual<W, E>) {
        self.value += rhs.value;
        self.tangent += rhs.tangent;
    }
}

impl<V, D, W, E> SubAssign<Dual<W, E>> for Dual<V, D>
where
    V: SubAssign<W>,
    D: SubAssign<E>,
{
    #[inline]
    fn sub_assign(&mut self, rhs: Dual<W, E>) {
        self.value -= rhs.value;
        self.tangent -= rhs.tangent;
    }
}

impl<V, D, W, E> Mul<Dual<W, E>> for Dual<V, D>
where
    V: Copy + Mul<W> + Mul<E>,
    W: Copy,
    D: Mul<W>,
    <D as Mul<W>>::Output: Add<<V as Mul<E>>::Output>,
{
    type Output = Dual<
        <V as Mul<W>>::Output,
        <<D as Mul<W>>::Output as Add<<V as Mul<E>>::Output>>::Output,
    >;

    #[inline]
    #[allow(clippy::suspicious_arithmetic_impl)]
    fn mul(self, rhs: Dual<W, E>) -> Self::Output {
        Dual::new(
            self.value * rhs.value,
            self.tangent * rhs.value + self.value * rhs.tangent,
        )
    }
}

impl<V, D, W, E> Div<Dual<W, E>> for Dual<V, D>
where
    V: Div<W>,
    W: Copy,
    D: Div<W>,
    E: Div<W>,
    <V as Div<W>>::Output: Copy + Mul<<E as Div<W>>::Output>,
    <D as Div<W>>::Output: Sub<<<V as Div<W>>::Output as Mul<<E as Div<W>>::Output>>::Output>,
{
    type Output = Dual<
        <V as Div<W>>::Output,
        <<D as Div<W>>::Output as Sub<
            <<V as Div<W>>::Output as Mul<<E as Div<W>>::Output>>::Output,
        >>::Output,
    >;

    #[inline]
    #[allow(clippy::suspicious_arithmetic_impl)]
    fn div(self, rhs: Dual<W, E>) -> Self::Output {
        let value = self.value / rhs.value;
        let tangent = self.tangent / rhs.value - value * (rhs.tangent / rhs.value);
        Dual::new(value, tangent)
    }
}

impl<V, D, W, E> MulAssign<Dual<W, E>> for Dual<V, D>
where
    Self: Copy + Mul<Dual<W, E>, Output = Self>,
{
    #[inline]
    fn mul_assign(&mut self, rhs: Dual<W, E>) {
        *self = *self * rhs;
    }
}

impl<V, D, W, E> DivAssign<Dual<W, E>> for Dual<V, D>
where
    Self: Copy + Div<Dual<W, E>, Output = Self>,
{
    #[inline]
    fn div_assign(&mut self, rhs: Dual<W, E>) {
        *self = *self / rhs;
    }
}

macro_rules! impl_scalar_ops {
    ($f:ty) => {
        impl Add<$f> for Dual<$f, $f> {
            type Output = Self;

            #[inline]
            fn add(self, rhs: $f) -> Self {
                Self::new(self.value + rhs, self.tangent)
            }
        }

        impl Add<Dual<$f, $f>> for $f {
            type Output = Dual<$f, $f>;

            #[inline]
            fn add(self, rhs: Dual<$f, $f>) -> Dual<$f, $f> {
                Dual::new(self + rhs.value, rhs.tangent)
            }
        }

        impl Sub<$f> for Dual<$f, $f> {
            type Output = Self;

            #[inline]
            fn sub(self, rhs: $f) -> Self {
                Self::new(self.value - rhs, self.tangent)
            }
        }

        impl Sub<Dual<$f, $f>> for $f {
            type Output = Dual<$f, $f>;

            #[inline]
            fn sub(self, rhs: Dual<$f, $f>) -> Dual<$f, $f> {
                Dual::new(self - rhs.value, -rhs.tangent)
            }
        }

        impl Mul<$f> for Dual<$f, $f> {
            type Output = Self;

            #[inline]
            fn mul(self, rhs: $f) -> Self {
                Self::new(self.value * rhs, self.tangent * rhs)
            }
        }

        impl Mul<Dual<$f, $f>> for $f {
            type Output = Dual<$f, $f>;

            #[inline]
            fn mul(self, rhs: Dual<$f, $f>) -> Dual<$f, $f> {
                Dual::new(self * rhs.value, self * rhs.tangent)
            }
        }

        impl Div<$f> for Dual<$f, $f> {
            type Output = Self;

            #[inline]
            fn div(self, rhs: $f) -> Self {
                Self::new(self.value / rhs, self.tangent / rhs)
            }
        }

        impl Div<Dual<$f, $f>> for $f {
            type Output = Dual<$f, $f>;

            #[inline]
            fn div(self, rhs: Dual<$f, $f>) -> Dual<$f, $f> {
                let value = self / rhs.value;
                Dual::new(value, -value * (rhs.tangent / rhs.value))
            }
        }

        impl AddAssign<$f> for Dual<$f, $f> {
            #[inline]
            fn add_assign(&mut self, rhs: $f) {
                self.value += rhs;
            }
        }

        impl SubAssign<$f> for Dual<$f, $f> {
            #[inline]
            fn sub_assign(&mut self, rhs: $f) {
                self.value -= rhs;
            }
        }

        impl MulAssign<$f> for Dual<$f, $f> {
            #[inline]
            fn mul_assign(&mut self, rhs: $f) {
                self.value *= rhs;
                self.tangent *= rhs;
            }
        }

        impl DivAssign<$f> for Dual<$f, $f> {
            #[inline]
            fn div_assign(&mut self, rhs: $f) {
                self.value /= rhs;
                self.tangent /= rhs;
            }
        }
    };
}

impl_scalar_ops!(f32);
impl_scalar_ops!(f64);

impl<F: Field + Copy> Field for Dual<F, F> {}

impl<F: Copy> Conjugate for Dual<F, F> {
    #[inline]
    fn conj(self) -> Self {
        self
    }
}

impl<F: Float> Magnitude for Dual<F, F> {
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

impl<F: Float> Arithmetic for Dual<F, F> {
    #[inline]
    fn is_finite(self) -> bool {
        self.value.is_finite() && self.tangent.is_finite()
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
        Self::new(self.value * s, self.tangent * s)
    }

    #[inline]
    fn scale_ratio(self, factor: F, divisor: F) -> Self {
        Self::new(
            self.value.scale_ratio(factor, divisor),
            self.tangent.scale_ratio(factor, divisor),
        )
    }

    #[inline]
    fn mul_add(self, a: Self, b: Self) -> Self {
        Dual::mul_add(self, a, b)
    }
}

/// Recover a finite product or quotient derivative when intermediate terms
/// overflow before cancelling, using extended-range compensated products.
#[cold]
pub(crate) fn recover_tangent<F: Float>(
    ordinary: F,
    [x, dx, y, dy]: [f64; 4],
    quotient: bool,
) -> F {
    use broomstick_core::scaled::{Scaled, product_sum};

    if ![x, dx, y, dy].into_iter().all(f64::is_finite) || (quotient && y == 0.0) {
        return ordinary;
    }

    let (mantissa, exponent) = product_sum(dx, y, if quotient { -x } else { x }, dy);
    let mut result = Scaled::normalized(mantissa, exponent);

    if quotient {
        let denominator = Scaled::new(y);
        result = result.quotient(denominator.product(denominator));
    }

    F::from_f64(result.rounded())
}

/// Compute `exp(x) * tangent` with a cold extended-range fallback when `exp(x)`
/// overflows or underflows while the scaled product remains representable.
#[inline]
pub(crate) fn exp_tangent<F: Float>(x: F, exp_x: F, tangent: F) -> F {
    let direct = exp_x * tangent;

    if direct.is_finite() && (direct != F::ZERO || exp_x != F::ZERO || tangent == F::ZERO) {
        direct
    } else {
        broomstick_core::scaled::exp_product(x, tangent, Elementary::exp)
    }
}

/// Compute `2^x * ln(2) * tangent` with a cold extended-range fallback when `2^x`
/// overflows or underflows while the scaled product remains representable.
#[inline]
pub(crate) fn exp2_tangent<F: Float>(x: F, exp2_x: F, tangent: F) -> F {
    let direct = exp2_x * (F::LN_2 * tangent);

    if direct.is_finite() && (direct != F::ZERO || exp2_x != F::ZERO || tangent == F::ZERO) {
        direct
    } else {
        broomstick_core::scaled::exp_product(x * F::LN_2, tangent * F::LN_2, Elementary::exp)
    }
}

impl<F: Float> Dual<F, F> {
    /// Multiply with extended-range recovery when product-rule terms overflow
    /// before cancelling.
    #[inline]
    pub fn mul_recovered(self, rhs: Self) -> Self {
        let value = self.value * rhs.value;
        let tangent = self.tangent * rhs.value + self.value * rhs.tangent;

        if tangent.is_finite() {
            return Self::new(value, tangent);
        }

        Self::new(
            value,
            recover_tangent(
                tangent,
                [
                    self.value.to_f64(),
                    self.tangent.to_f64(),
                    rhs.value.to_f64(),
                    rhs.tangent.to_f64(),
                ],
                false,
            ),
        )
    }

    /// Divide with extended-range recovery when quotient-rule terms overflow
    /// before cancelling.
    #[inline]
    pub fn div_recovered(self, rhs: Self) -> Self {
        let value = self.value / rhs.value;
        let tangent = self.tangent / rhs.value - value * (rhs.tangent / rhs.value);

        if tangent.is_finite() {
            return Self::new(value, tangent);
        }

        Self::new(
            value,
            recover_tangent(
                tangent,
                [
                    self.value.to_f64(),
                    self.tangent.to_f64(),
                    rhs.value.to_f64(),
                    rhs.tangent.to_f64(),
                ],
                true,
            ),
        )
    }

    /// Absolute value `|self|` with directional sign applied to the tangent.
    #[inline]
    pub fn abs(self) -> Self {
        Self::new(Magnitude::abs(self.value), self.tangent * self.value.signum())
    }

    /// Multiplicative reciprocal `1 / self`.
    #[inline]
    pub fn recip(self) -> Self {
        Self::new(self.value.recip(), -(self.tangent / self.value) / self.value)
    }

    /// Fused multiply-add `self * a + b` with exact first-order product rule.
    #[inline]
    pub fn mul_add(self, a: Self, b: Self) -> Self {
        let value = self.value.mul_add(a.value, b.value);
        let tangent = self
            .tangent
            .mul_add(a.value, self.value.mul_add(a.tangent, b.tangent));
        Self::new(value, tangent)
    }

    /// Square root `sqrt(self)`.
    #[inline]
    pub fn sqrt(self) -> Self {
        let r = self.value.sqrt();
        Self::new(r, self.tangent / (r + r))
    }

    /// Real cube root `cbrt(self)`.
    #[inline]
    pub fn cbrt(self) -> Self {
        let r = self.value.cbrt();
        Self::new(r, self.tangent / (F::from_f64(3.0) * r * r))
    }

    /// Natural exponential `e^self`.
    #[inline]
    pub fn exp(self) -> Self {
        let e = self.value.exp();
        Self::new(e, exp_tangent(self.value, e, self.tangent))
    }

    /// Base-two exponential `2^self`.
    #[inline]
    pub fn exp2(self) -> Self {
        let e = self.value.exp2();
        Self::new(e, exp2_tangent(self.value, e, self.tangent))
    }

    /// `exp(self) - 1`, accurate near zero.
    #[inline]
    pub fn exp_m1(self) -> Self {
        let e = self.value.exp();
        Self::new(
            self.value.exp_m1(),
            exp_tangent(self.value, e, self.tangent),
        )
    }

    /// Natural logarithm `ln(self)`.
    #[inline]
    pub fn ln(self) -> Self {
        Self::new(self.value.ln(), self.tangent / self.value)
    }

    /// `ln(1 + self)`, accurate near zero.
    #[inline]
    pub fn ln_1p(self) -> Self {
        Self::new(self.value.ln_1p(), self.tangent / (F::ONE + self.value))
    }

    /// Base-two logarithm `log2(self)`.
    #[inline]
    pub fn log2(self) -> Self {
        Self::new(self.value.log2(), self.tangent / (self.value * F::LN_2))
    }

    /// Base-ten logarithm `log10(self)`.
    #[inline]
    pub fn log10(self) -> Self {
        Self::new(self.value.log10(), self.tangent / (self.value * F::LN_10))
    }

    /// Logarithm in an arbitrary real `base`.
    #[inline]
    pub fn log(self, base: F) -> Self {
        Self::new(
            self.value.log(base),
            self.tangent / (self.value * base.ln()),
        )
    }

    /// Sine and cosine in radians, sharing one trig evaluation.
    #[inline]
    pub fn sin_cos(self) -> (Self, Self) {
        let (s, c) = self.value.sin_cos();
        (Self::new(s, c * self.tangent), Self::new(c, -s * self.tangent))
    }

    /// Sine of an angle in radians.
    #[inline]
    pub fn sin(self) -> Self {
        let (s, c) = self.value.sin_cos();
        Self::new(s, c * self.tangent)
    }

    /// Cosine of an angle in radians.
    #[inline]
    pub fn cos(self) -> Self {
        let (s, c) = self.value.sin_cos();
        Self::new(c, -s * self.tangent)
    }

    /// Tangent of an angle in radians.
    #[inline]
    pub fn tan(self) -> Self {
        let c = self.value.cos();
        Self::new(self.value.tan(), (self.tangent / c) / c)
    }

    /// Principal inverse sine in radians.
    #[inline]
    pub fn asin(self) -> Self {
        let denom = ((F::ONE - self.value) * (F::ONE + self.value)).sqrt();
        Self::new(self.value.asin(), self.tangent / denom)
    }

    /// Principal inverse cosine in radians.
    #[inline]
    pub fn acos(self) -> Self {
        let denom = ((F::ONE - self.value) * (F::ONE + self.value)).sqrt();
        Self::new(self.value.acos(), -self.tangent / denom)
    }

    /// Principal inverse tangent in radians.
    #[inline]
    pub fn atan(self) -> Self {
        let h = F::ONE.hypot(self.value);
        Self::new(self.value.atan(), (self.tangent / h) / h)
    }

    /// Four-quadrant inverse tangent `atan2(self, x)` in radians.
    #[inline]
    pub fn atan2(self, x: Self) -> Self {
        let h = x.value.hypot(self.value);
        let xn = x.value / h;
        let yn = self.value / h;
        let tangent = (xn * self.tangent - yn * x.tangent) / h;
        Self::new(self.value.atan2(x.value), tangent)
    }

    /// Hyperbolic sine.
    #[inline]
    pub fn sinh(self) -> Self {
        Self::new(self.value.sinh(), self.value.cosh() * self.tangent)
    }

    /// Hyperbolic cosine.
    #[inline]
    pub fn cosh(self) -> Self {
        Self::new(self.value.cosh(), self.value.sinh() * self.tangent)
    }

    /// Hyperbolic sine and cosine.
    #[inline]
    pub fn sinh_cosh(self) -> (Self, Self) {
        let (s, c) = self.value.sinh_cosh();
        (Self::new(s, c * self.tangent), Self::new(c, s * self.tangent))
    }

    /// Hyperbolic tangent.
    #[inline]
    pub fn tanh(self) -> Self {
        let c = self.value.cosh();
        Self::new(self.value.tanh(), (self.tangent / c) / c)
    }

    /// Inverse hyperbolic sine.
    #[inline]
    pub fn asinh(self) -> Self {
        Self::new(self.value.asinh(), self.tangent / F::ONE.hypot(self.value))
    }

    /// Inverse hyperbolic cosine.
    #[inline]
    pub fn acosh(self) -> Self {
        let denom = (self.value - F::ONE).sqrt() * (self.value + F::ONE).sqrt();
        Self::new(self.value.acosh(), self.tangent / denom)
    }

    /// Inverse hyperbolic tangent.
    #[inline]
    pub fn atanh(self) -> Self {
        let denom = (F::ONE - self.value) * (F::ONE + self.value);
        Self::new(self.value.atanh(), self.tangent / denom)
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
        let val = Elementary::powi(self.value, exp);
        let deriv_factor = match exp.checked_sub(1) {
            Some(prev) => F::from_f64(f64::from(exp)) * Elementary::powi(self.value, prev),
            None => F::from_f64(f64::from(exp)) * (val / self.value),
        };
        Self::new(val, deriv_factor * self.tangent)
    }

    /// Real power `self^exp` for a constant real exponent.
    #[inline]
    pub fn powf_real(self, exp: F) -> Self {
        let val = self.value.powf(exp);
        let tangent = if exp == F::ZERO {
            F::ZERO
        } else {
            exp * self.value.powf(exp - F::ONE) * self.tangent
        };
        Self::new(val, tangent)
    }

    /// Power `self^exp` differentiating both base and exponent.
    #[inline]
    pub fn powf(self, exp: Self) -> Self {
        if exp.tangent == F::ZERO {
            return self.powf_real(exp.value);
        }
        let val = self.value.powf(exp.value);
        let base_term = if self.tangent == F::ZERO {
            F::ZERO
        } else {
            exp.value * self.value.powf(exp.value - F::ONE) * self.tangent
        };
        let exp_term = val * self.value.ln() * exp.tangent;
        Self::new(val, base_term + exp_term)
    }

    /// Euclidean norm `sqrt(self^2 + other^2)` without intermediate overflow.
    #[inline]
    pub fn hypot(self, other: Self) -> Self {
        let h = self.value.hypot(other.value);
        let tangent = if h == F::ZERO && self.tangent == F::ZERO && other.tangent == F::ZERO {
            F::ZERO
        } else {
            (self.value / h) * self.tangent + (other.value / h) * other.tangent
        };
        Self::new(h, tangent)
    }
}

impl<F: Float> Elementary for Dual<F, F> {
    #[inline]
    fn sin(self) -> Self {
        Dual::sin(self)
    }

    #[inline]
    fn cos(self) -> Self {
        Dual::cos(self)
    }

    #[inline]
    fn tan(self) -> Self {
        Dual::tan(self)
    }

    #[inline]
    fn sin_cos(self) -> (Self, Self) {
        Dual::sin_cos(self)
    }

    #[inline]
    fn asin(self) -> Self {
        Dual::asin(self)
    }

    #[inline]
    fn acos(self) -> Self {
        Dual::acos(self)
    }

    #[inline]
    fn atan(self) -> Self {
        Dual::atan(self)
    }

    #[inline]
    fn sinh(self) -> Self {
        Dual::sinh(self)
    }

    #[inline]
    fn cosh(self) -> Self {
        Dual::cosh(self)
    }

    #[inline]
    fn sinh_cosh(self) -> (Self, Self) {
        Dual::sinh_cosh(self)
    }

    #[inline]
    fn tanh(self) -> Self {
        Dual::tanh(self)
    }

    #[inline]
    fn asinh(self) -> Self {
        Dual::asinh(self)
    }

    #[inline]
    fn acosh(self) -> Self {
        Dual::acosh(self)
    }

    #[inline]
    fn atanh(self) -> Self {
        Dual::atanh(self)
    }

    #[inline]
    fn recip(self) -> Self {
        Dual::recip(self)
    }

    #[inline]
    fn powi(self, exponent: i32) -> Self {
        Dual::powi(self, exponent)
    }

    #[inline]
    fn powf(self, exponent: Self::Real) -> Self {
        Dual::powf_real(self, exponent)
    }

    #[inline]
    fn exp(self) -> Self {
        Dual::exp(self)
    }

    #[inline]
    fn exp2(self) -> Self {
        Dual::exp2(self)
    }

    #[inline]
    fn exp_m1(self) -> Self {
        Dual::exp_m1(self)
    }

    #[inline]
    fn ln(self) -> Self {
        Dual::ln(self)
    }

    #[inline]
    fn ln_1p(self) -> Self {
        Dual::ln_1p(self)
    }

    #[inline]
    fn log(self, base: Self::Real) -> Self {
        Dual::log(self, base)
    }

    #[inline]
    fn log2(self) -> Self {
        Dual::log2(self)
    }

    #[inline]
    fn log10(self) -> Self {
        Dual::log10(self)
    }

    #[inline]
    fn sqrt(self) -> Self {
        Dual::sqrt(self)
    }

    #[inline]
    fn cbrt(self) -> Self {
        Dual::cbrt(self)
    }
}

/// Evaluate a scalar function and its exact first derivative at `x` in one
/// forward pass using [`Dual`].
#[inline]
pub fn derivative<F: Float>(mut f: impl FnMut(Dual<F>) -> Dual<F>, x: F) -> (F, F) {
    f(Dual::variable(x)).into_parts()
}

#[cfg(test)]
mod tests {
    use core::ops::{Add, Div, Mul, Sub};

    use super::*;

    #[derive(Clone, Copy, Debug, PartialEq)]
    struct Meters(f64);
    #[derive(Clone, Copy, Debug, PartialEq)]
    struct Seconds(f64);
    #[derive(Clone, Copy, Debug, PartialEq)]
    struct MetersPerSecond(f64);
    #[derive(Clone, Copy, Debug, PartialEq)]
    struct MetersPerSecondSq(f64);
    #[derive(Clone, Copy, Debug, PartialEq)]
    struct Hertz(f64);

    impl Add for Meters {
        type Output = Self;
        fn add(self, rhs: Self) -> Self {
            Self(self.0 + rhs.0)
        }
    }
    impl Add for MetersPerSecond {
        type Output = Self;
        fn add(self, rhs: Self) -> Self {
            Self(self.0 + rhs.0)
        }
    }
    impl Sub for MetersPerSecondSq {
        type Output = Self;
        fn sub(self, rhs: Self) -> Self {
            Self(self.0 - rhs.0)
        }
    }
    impl Mul<Seconds> for MetersPerSecond {
        type Output = Meters;
        fn mul(self, rhs: Seconds) -> Meters {
            Meters(self.0 * rhs.0)
        }
    }
    impl Mul<f64> for Meters {
        type Output = Meters;
        fn mul(self, rhs: f64) -> Meters {
            Meters(self.0 * rhs)
        }
    }
    impl Div<Seconds> for Meters {
        type Output = MetersPerSecond;
        fn div(self, rhs: Seconds) -> MetersPerSecond {
            MetersPerSecond(self.0 / rhs.0)
        }
    }
    impl Div<Seconds> for MetersPerSecond {
        type Output = MetersPerSecondSq;
        fn div(self, rhs: Seconds) -> MetersPerSecondSq {
            MetersPerSecondSq(self.0 / rhs.0)
        }
    }
    impl Div<Seconds> for f64 {
        type Output = Hertz;
        fn div(self, rhs: Seconds) -> Hertz {
            Hertz(self / rhs.0)
        }
    }
    impl Mul<Hertz> for MetersPerSecond {
        type Output = MetersPerSecondSq;
        fn mul(self, rhs: Hertz) -> MetersPerSecondSq {
            MetersPerSecondSq(self.0 * rhs.0)
        }
    }

    #[test]
    fn mixed_value_and_tangent_types_work_for_mul_and_div() {
        let distance = Dual::new(Meters(10.0), MetersPerSecond(3.0));
        let time = Dual::new(Seconds(2.0), 1.0_f64);

        // d/dt (distance / time) = (3*2 - 10*1) / 4 = -1 m/s^2
        let speed: Dual<MetersPerSecond, MetersPerSecondSq> = distance / time;
        assert_eq!(speed.value(), MetersPerSecond(5.0));
        assert_eq!(speed.tangent(), MetersPerSecondSq(-1.0));

        // d/dt (speed_const * time) via mixed Mul
        let v = Dual::new(MetersPerSecond(4.0), MetersPerSecond(0.0));
        let d_prod: Dual<Meters, Meters> = v * Dual::new(Seconds(3.0), Seconds(1.0));
        assert_eq!(d_prod.into_parts(), (Meters(12.0), Meters(4.0)));

        let mapped = distance.map(|m| m.0 * 2.0, |v| v.0 + 1.0);
        assert_eq!(mapped, Dual::new(20.0, 4.0));
    }

    #[test]
    fn elementary_derivatives_match_analytical_formulas_in_f32_and_f64() {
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
            let x = Dual::variable(x0);
            let y0 = F::from_f64(1.3);
            let y = Dual::new(y0, F::from_f64(2.0));

            near(x.abs().tangent(), F::ONE, "abs(+)");
            near(Dual::variable(-x0).abs().tangent(), -F::ONE, "abs(-x0)");
            near((-x).abs().tangent(), F::ONE, "abs(-x)");
            near(x.recip().tangent(), -F::ONE / (x0 * x0), "recip");
            near(x.sqrt().tangent(), F::from_f64(0.5) / x0.sqrt(), "sqrt");
            near(
                x.cbrt().tangent(),
                F::ONE / (F::from_f64(3.0) * x0.cbrt() * x0.cbrt()),
                "cbrt",
            );
            near(x.exp().tangent(), x0.exp(), "exp");
            near(x.exp2().tangent(), x0.exp2() * F::LN_2, "exp2");
            near(x.exp_m1().tangent(), x0.exp(), "exp_m1");
            near(x.ln().tangent(), F::ONE / x0, "ln");
            near(x.ln_1p().tangent(), F::ONE / (F::ONE + x0), "ln_1p");
            near(x.log2().tangent(), F::ONE / (x0 * F::LN_2), "log2");
            near(x.log10().tangent(), F::ONE / (x0 * F::LN_10), "log10");

            let (s, c) = x.sin_cos();
            near(s.tangent(), x0.cos(), "sin");
            near(c.tangent(), -x0.sin(), "cos");
            near(
                x.tan().tangent(),
                F::ONE / (x0.cos() * x0.cos()),
                "tan",
            );
            near(
                x.asin().tangent(),
                F::ONE / (F::ONE - x0 * x0).sqrt(),
                "asin",
            );
            near(
                x.acos().tangent(),
                -F::ONE / (F::ONE - x0 * x0).sqrt(),
                "acos",
            );
            near(x.atan().tangent(), F::ONE / (F::ONE + x0 * x0), "atan");

            // atan2(y, x) where dy=2, dx=1: (x*2 - y*1) / (x^2 + y^2)
            let a2 = y.atan2(x);
            near(
                a2.tangent(),
                (x0 * F::from_f64(2.0) - y0) / (x0 * x0 + y0 * y0),
                "atan2",
            );

            near(x.sinh().tangent(), x0.cosh(), "sinh");
            near(x.cosh().tangent(), x0.sinh(), "cosh");
            near(
                x.tanh().tangent(),
                F::ONE / (x0.cosh() * x0.cosh()),
                "tanh",
            );
            near(
                x.asinh().tangent(),
                F::ONE / (F::ONE + x0 * x0).sqrt(),
                "asinh",
            );
            let z = Dual::variable(F::from_f64(2.5));
            near(
                z.acosh().tangent(),
                F::ONE / (F::from_f64(2.5) * F::from_f64(2.5) - F::ONE).sqrt(),
                "acosh",
            );
            near(x.atanh().tangent(), F::ONE / (F::ONE - x0 * x0), "atanh");

            // powi (positive, zero, negative)
            near(x.powi(0).tangent(), F::ZERO, "powi(0)");
            near(x.powi(3).tangent(), F::from_f64(3.0) * x0 * x0, "powi(3)");
            near(
                x.powi(-2).tangent(),
                F::from_f64(-2.0) * Elementary::powi(x0, -3),
                "powi(-2)",
            );

            // powf: d/dx (x^x) = x^x * (1 + ln(x))
            let xx = x.powf(x);
            near(xx.tangent(), x0.powf(x0) * (F::ONE + x0.ln()), "powf(x, x)");
            // Constant exponent at 0 must not produce NaN
            let z0 = Dual::variable(F::ZERO).powf(Dual::constant(F::from_f64(2.0)));
            assert_eq!(z0, Dual::new(F::ZERO, F::ZERO));

            // hypot(x, y): (x*dx + y*dy) / hypot(x, y)
            let hyp = x.hypot(y);
            near(
                hyp.tangent(),
                (x0 + y0 * F::from_f64(2.0)) / x0.hypot(y0),
                "hypot",
            );

            // mul_add: d/dt (x * y + x) = dx*y + x*dy + dx = y + 2x + 1
            let ma = x.mul_add(y, x);
            near(
                ma.tangent(),
                y0 + F::from_f64(2.0) * x0 + F::ONE,
                "mul_add",
            );

            // Chain rule through generic Elementary function
            fn poly_trig<T: Elementary>(t: T) -> T {
                (t * t + T::ONE).sin().exp()
            }
            let r = poly_trig(x);
            let expected_val = (x0 * x0 + F::ONE).sin().exp();
            let expected_der =
                expected_val * (x0 * x0 + F::ONE).cos() * F::from_f64(2.0) * x0;
            near(r.value(), expected_val, "chain val");
            near(r.tangent(), expected_der, "chain deriv");
        }

        check::<f64>(1e-13);
        check::<f32>(1e-5);
    }

    #[test]
    fn display_identities_and_scalar_ops() {
        let x = Dual::variable(3.0_f64);
        let y = 2.0 * x * x - 5.0 * x + 1.0;
        assert_eq!(y, Dual::new(4.0, 7.0));
        assert_eq!(format!("{}", Dual::new(1.5_f64, 2.5)), "1.5 + 2.5ε");
        assert!(Dual::<f64>::ZERO.is_zero());
        assert!(Dual::<f64>::ONE.is_one());
        assert_eq!(derivative(|t| t.powi(3) - 2.0 * t, 2.0_f64), (4.0, 10.0));
    }

    #[test]
    fn overflow_and_underflow_tangent_recovery() {
        let huge = 1.0e200_f64;
        let a = Dual::new(huge, huge);
        let b = Dual::new(1.0e200_f64, -1.0e200_f64);

        let p = a.mul_recovered(b);

        assert_eq!(p.tangent(), 0.0);

        let q = Dual::new(huge, 1.0e200).div_recovered(Dual::new(huge, 1.0e200));

        assert_eq!(q.value(), 1.0);
        assert_eq!(q.tangent(), 0.0);

        // exp(-800) underflows primal to 0, yet exp(-800) * 1e300 is finite & nonzero.
        let tiny_exp = Dual::new(-800.0_f64, 1.0e300).exp();

        assert_eq!(tiny_exp.value(), 0.0);
        assert!(tiny_exp.tangent().is_finite() && tiny_exp.tangent() > 0.0);

        // exp(800) overflows primal to inf, yet exp(800) * 1e-300 is finite & nonzero.
        let huge_exp = Dual::new(800.0_f64, 1.0e-300).exp();

        assert!(huge_exp.value().is_infinite());
        assert!(huge_exp.tangent().is_finite() && huge_exp.tangent() > 0.0);
    }

    #[cfg(feature = "serde")]
    #[test]
    fn dual_serde_roundtrip() {
        let d = Dual::new(3.25_f64, -1.5_f64);
        let json = serde_json::to_string(&d).unwrap();
        let back: Dual<f64> = serde_json::from_str(&json).unwrap();
        assert_eq!(back, d);
    }
}

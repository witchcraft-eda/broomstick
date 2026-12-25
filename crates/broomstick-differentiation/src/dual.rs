//! Forward-mode first-order dual numbers `Dual<V, D>`.
//!
//! [`Dual<V, D>`] pairs a primal value of type `V` with a directional tangent
//! of type `D` (defaulting to `V`). Allowing `V` and `D` to differ supports
//! physical unit systems where a value and its rate of change carry distinct
//! types (e.g. `Dual<Length, Velocity>`), while `Dual<f64>` and `Dual<f32>`
//! provide full elementary functions and implement [`Field`] and [`Elementary`].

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
use crate::macros::{
    impl_ad_traits, impl_elementary_forward, impl_left_scalar_ops, impl_right_scalar_ops,
};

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
    type Output =
        Dual<<V as Mul<W>>::Output, <<D as Mul<W>>::Output as Add<<V as Mul<E>>::Output>>::Output>;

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

impl_right_scalar_ops!([F: Float] for Dual<F, F>, scalar = F);
impl_left_scalar_ops!(
    f32 => [] Dual<f32, f32> : Dual,
    f64 => [] Dual<f64, f64> : Dual,
);

impl<F: Field + Copy> Field for Dual<F, F> {}

impl_ad_traits!(
    ty = Dual<F, F>,
    inherent = Dual,
    real = F,
    copy_generics = [F: Copy],
    float_generics = [F: Float],
    is_finite = |s| s.value.is_finite() && s.tangent.is_finite(),
    scale_ratio = |s, factor, divisor| Self::new(
        s.value.scale_ratio(factor, divisor),
        s.tangent.scale_ratio(factor, divisor),
    ),
);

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
    #[inline]
    fn scale_scalar(self, rhs: F) -> Self {
        Self::new(self.value * rhs, self.tangent * rhs)
    }

    #[inline]
    fn div_scalar(self, rhs: F) -> Self {
        Self::new(self.value / rhs, self.tangent / rhs)
    }

    #[inline]
    fn left_div_scalar(self, lhs: F) -> Self {
        let value = lhs / self.value;
        Self::new(value, -value * (self.tangent / self.value))
    }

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
        Self::new(
            Magnitude::abs(self.value),
            self.tangent * self.value.signum(),
        )
    }

    /// Multiplicative reciprocal `1 / self`.
    #[inline]
    pub fn recip(self) -> Self {
        Self::new(
            self.value.recip(),
            -(self.tangent / self.value) / self.value,
        )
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
        (
            Self::new(s, c * self.tangent),
            Self::new(c, -s * self.tangent),
        )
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
        (
            Self::new(s, c * self.tangent),
            Self::new(c, s * self.tangent),
        )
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

    /// Error function `erf(self)` with exact derivative `(2 / sqrt(π)) * exp(-x^2)`.
    #[inline]
    pub fn erf(self) -> Self {
        let val = broomstick_core::special::erf(self.value);
        let d1 = F::FRAC_2_SQRT_PI * (-(self.value * self.value)).exp();

        Self::new(val, d1 * self.tangent)
    }

    /// Complementary error function `erfc(self)` with exact derivative `-(2 / sqrt(π)) * exp(-x^2)`.
    #[inline]
    pub fn erfc(self) -> Self {
        let val = broomstick_core::special::erfc(self.value);
        let d1 = -F::FRAC_2_SQRT_PI * (-(self.value * self.value)).exp();

        Self::new(val, d1 * self.tangent)
    }
}

impl_elementary_forward!([F: Float] for Dual<F, F> => Dual);

/// Evaluate a scalar function and its exact first derivative at `x` in one
/// forward pass using [`Dual`].
#[inline]
pub fn derivative<F: Float>(mut f: impl FnMut(Dual<F>) -> Dual<F>, x: F) -> (F, F) {
    f(Dual::variable(x)).into_parts()
}

/// Evaluate a runtime-sized scalar function `f: R^N -> R` and write its exact
/// gradient `∇f(x)` into `out` using `N` forward passes of [`Dual`].
///
/// `out` is only modified after all `N` passes produce finite values and
/// derivatives.
///
/// # Errors
/// Returns [`Error::Shape`] if `out.len() != x.len()`, or [`Error::Range`] if
/// any evaluated primal value or partial derivative is non-finite.
#[cfg(feature = "alloc")]
pub fn gradient_into<F: Float>(
    mut f: impl FnMut(&[Dual<F>]) -> Dual<F>,
    x: &[F],
    out: &mut [F],
) -> Result<F, Error> {
    let n = x.len();

    if out.len() != n {
        return Err(Error::Shape);
    }

    if n == 0 {
        let res = f(&[]);

        if !res.value.is_finite() {
            return Err(Error::Range);
        }

        return Ok(res.value);
    }

    let mut seeds: Vec<Dual<F>> = x.iter().copied().map(Dual::constant).collect();
    let mut grad = Vec::with_capacity(n);
    let mut value = F::ZERO;

    for i in 0..n {
        seeds[i].tangent = F::ONE;
        let res = f(&seeds);
        seeds[i].tangent = F::ZERO;

        if !res.value.is_finite() || !res.tangent.is_finite() {
            return Err(Error::Range);
        }

        if i == 0 {
            value = res.value;
        }

        grad.push(res.tangent);
    }

    out.copy_from_slice(&grad);

    Ok(value)
}

/// Evaluate a runtime-sized vector function `f: R^N -> R^M` and write its exact
/// dense Jacobian `J[(i, j)] = ∂f_i / ∂x_j` into `out` (`nrows = M`, `ncols = N`)
/// using `N` forward passes of [`Dual`].
///
/// `out` is only modified after all columns produce finite values and
/// derivatives.
///
/// # Errors
/// Returns [`Error::Shape`] if `out.ncols() != x.len()`, or [`Error::Range`] if
/// any evaluated output value or partial derivative is non-finite.
#[cfg(feature = "alloc")]
pub fn jacobian_forward_into<F: Float>(
    mut f: impl FnMut(&[Dual<F>], &mut [Dual<F>]),
    x: &[F],
    mut out: MatrixViewMut<'_, F>,
) -> Result<(), Error> {
    let n = x.len();
    let m = out.nrows();

    if out.ncols() != n {
        return Err(Error::Shape);
    }

    if n == 0 || m == 0 {
        return Ok(());
    }

    let mut seeds: Vec<Dual<F>> = x.iter().copied().map(Dual::constant).collect();
    let mut col_out = vec![Dual::ZERO; m];
    let mut entries = vec![F::ZERO; m * n];

    for j in 0..n {
        seeds[j].tangent = F::ONE;
        col_out.fill(Dual::ZERO);
        f(&seeds, &mut col_out);
        seeds[j].tangent = F::ZERO;

        for (i, &y) in col_out.iter().enumerate() {
            if !y.value.is_finite() || !y.tangent.is_finite() {
                return Err(Error::Range);
            }

            entries[j * m + i] = y.tangent;
        }
    }

    for j in 0..n {
        for i in 0..m {
            out[(i, j)] = entries[j * m + i];
        }
    }

    Ok(())
}

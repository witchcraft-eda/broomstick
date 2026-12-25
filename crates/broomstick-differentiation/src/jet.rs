//! Multi-directional forward-mode automatic differentiation via `Jet<F, N>`.
//!
//! [`Jet<F, N>`] propagates a primal scalar value together with `N` first-order
//! partial derivatives in a single forward pass, enabling exact gradients
//! ([`gradient`]) and Jacobians ([`jacobian_forward`]) with zero heap allocation.

use core::fmt::{self, Display};
use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use broomstick_core::{Arithmetic, Conjugate, Elementary, Field, Float, Magnitude, One, Zero};

/// First-order multi-tangent jet `value + Σ partials[i] * ε_i` (`ε_i * ε_j = 0`).
#[derive(Clone, Copy, Debug, PartialEq)]
#[must_use]
pub struct Jet<F, const N: usize> {
    /// Primal value.
    pub value: F,
    /// First-order partial derivatives with respect to each seed variable.
    pub partials: [F; N],
}

impl<F, const N: usize> Jet<F, N> {
    /// Construct a jet from a primal value and its partial derivative array.
    #[inline]
    pub const fn new(value: F, partials: [F; N]) -> Self {
        Self { value, partials }
    }

    /// Construct a constant jet with all partial derivatives equal to zero.
    #[inline]
    pub const fn constant(value: F) -> Self
    where
        F: Zero + Copy,
    {
        Self {
            value,
            partials: [F::ZERO; N],
        }
    }

    /// Seed the `index`-th independent variable (`partials[index] = 1`, others `0`).
    ///
    /// # Panics
    /// Panics if `index >= N`.
    #[inline]
    pub fn variable(value: F, index: usize) -> Self
    where
        F: Zero + One + Copy,
    {
        let mut partials = [F::ZERO; N];
        partials[index] = F::ONE;
        Self { value, partials }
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

    /// Borrow the array of partial derivatives.
    #[inline]
    #[must_use]
    pub const fn partials(&self) -> &[F; N] {
        &self.partials
    }

    /// Deconstruct into `(value, partials)`.
    #[inline]
    #[must_use]
    pub fn into_parts(self) -> (F, [F; N]) {
        (self.value, self.partials)
    }
}

impl<F: Zero + Copy, const N: usize> Default for Jet<F, N> {
    #[inline]
    fn default() -> Self {
        Self::constant(F::ZERO)
    }
}

impl<F: Zero + Copy, const N: usize> From<F> for Jet<F, N> {
    #[inline]
    fn from(value: F) -> Self {
        Self::constant(value)
    }
}

impl<F: Display, const N: usize> Display for Jet<F, N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} + [", self.value)?;

        for (i, p) in self.partials.iter().enumerate() {
            if i > 0 {
                f.write_str(", ")?;
            }

            write!(f, "{p}")?;
        }

        f.write_str("]")
    }
}

#[cfg(feature = "serde")]
impl<F: serde::Serialize, const N: usize> serde::Serialize for Jet<F, N> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;

        let mut state = serializer.serialize_struct("Jet", 2)?;
        state.serialize_field("value", &self.value)?;
        state.serialize_field("partials", self.partials.as_slice())?;

        state.end()
    }
}

#[cfg(feature = "serde")]
impl<'de, F: serde::Deserialize<'de>, const N: usize> serde::Deserialize<'de> for Jet<F, N> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ArrayVisitor<F, const N: usize>(core::marker::PhantomData<F>);

        impl<'de, F: serde::Deserialize<'de>, const N: usize> serde::de::Visitor<'de>
            for ArrayVisitor<F, N>
        {
            type Value = [F; N];

            fn expecting(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                write!(formatter, "an array of length {N}")
            }

            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<Self::Value, A::Error> {
                let mut items: [Option<F>; N] = core::array::from_fn(|_| None);

                for (index, slot) in items.iter_mut().enumerate() {
                    let Some(value) = seq.next_element()? else {
                        return Err(serde::de::Error::invalid_length(index, &self));
                    };

                    *slot = Some(value);
                }

                if seq.next_element::<serde::de::IgnoredAny>()?.is_some() {
                    return Err(serde::de::Error::invalid_length(N + 1, &self));
                }

                Ok(items.map(|slot| slot.expect("every slot populated above")))
            }
        }

        struct Partials<F, const N: usize>([F; N]);

        impl<'de, F: serde::Deserialize<'de>, const N: usize> serde::Deserialize<'de> for Partials<F, N> {
            fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                deserializer
                    .deserialize_seq(ArrayVisitor::<F, N>(core::marker::PhantomData))
                    .map(Self)
            }
        }

        #[derive(serde::Deserialize)]
        struct JetHelper<F, const N: usize> {
            value: F,
            partials: Partials<F, N>,
        }

        let helper = JetHelper::<F, N>::deserialize(deserializer)?;

        Ok(Self::new(helper.value, helper.partials.0))
    }
}

impl<F: Zero + Copy, const N: usize> Zero for Jet<F, N> {
    const ZERO: Self = Self {
        value: F::ZERO,
        partials: [F::ZERO; N],
    };

    #[inline]
    fn is_zero(&self) -> bool {
        self.value.is_zero() && self.partials.iter().all(Zero::is_zero)
    }
}

impl<F: Float, const N: usize> One for Jet<F, N> {
    const ONE: Self = Self {
        value: F::ONE,
        partials: [F::ZERO; N],
    };

    #[inline]
    fn is_one(&self) -> bool {
        self.value.is_one() && self.partials.iter().all(Zero::is_zero)
    }
}

impl<F: Add<Output = F> + Copy, const N: usize> Add for Jet<F, N> {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self {
            value: self.value + rhs.value,
            partials: core::array::from_fn(|i| self.partials[i] + rhs.partials[i]),
        }
    }
}

impl<F: Sub<Output = F> + Copy, const N: usize> Sub for Jet<F, N> {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self {
            value: self.value - rhs.value,
            partials: core::array::from_fn(|i| self.partials[i] - rhs.partials[i]),
        }
    }
}

impl<F: Neg<Output = F> + Copy, const N: usize> Neg for Jet<F, N> {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self {
        Self {
            value: -self.value,
            partials: core::array::from_fn(|i| -self.partials[i]),
        }
    }
}

impl<F: Float, const N: usize> Mul for Jet<F, N> {
    type Output = Self;

    #[inline]
    #[allow(clippy::suspicious_arithmetic_impl)]
    fn mul(self, rhs: Self) -> Self {
        Self {
            value: self.value * rhs.value,
            partials: core::array::from_fn(|i| {
                let d = self.partials[i].mul_add(rhs.value, self.value * rhs.partials[i]);

                if d.is_finite() {
                    d
                } else {
                    crate::dual::recover_tangent(
                        d,
                        [
                            self.value.to_f64(),
                            self.partials[i].to_f64(),
                            rhs.value.to_f64(),
                            rhs.partials[i].to_f64(),
                        ],
                        false,
                    )
                }
            }),
        }
    }
}

impl<F: Float, const N: usize> Div for Jet<F, N> {
    type Output = Self;

    #[inline]
    #[allow(clippy::suspicious_arithmetic_impl)]
    fn div(self, rhs: Self) -> Self {
        let value = self.value / rhs.value;
        Self {
            value,
            partials: core::array::from_fn(|i| {
                let d = self.partials[i] / rhs.value - value * (rhs.partials[i] / rhs.value);

                if d.is_finite() {
                    d
                } else {
                    crate::dual::recover_tangent(
                        d,
                        [
                            self.value.to_f64(),
                            self.partials[i].to_f64(),
                            rhs.value.to_f64(),
                            rhs.partials[i].to_f64(),
                        ],
                        true,
                    )
                }
            }),
        }
    }
}

impl<F: AddAssign + Copy, const N: usize> AddAssign for Jet<F, N> {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        self.value += rhs.value;
        for (dst, &src) in self.partials.iter_mut().zip(&rhs.partials) {
            *dst += src;
        }
    }
}

impl<F: SubAssign + Copy, const N: usize> SubAssign for Jet<F, N> {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        self.value -= rhs.value;
        for (dst, &src) in self.partials.iter_mut().zip(&rhs.partials) {
            *dst -= src;
        }
    }
}

impl<F: Float, const N: usize> MulAssign for Jet<F, N> {
    #[inline]
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

impl<F: Float, const N: usize> DivAssign for Jet<F, N> {
    #[inline]
    fn div_assign(&mut self, rhs: Self) {
        *self = *self / rhs;
    }
}

impl<F: Float, const N: usize> Add<F> for Jet<F, N> {
    type Output = Self;

    #[inline]
    fn add(self, rhs: F) -> Self {
        Self {
            value: self.value + rhs,
            partials: self.partials,
        }
    }
}

impl<F: Float, const N: usize> Sub<F> for Jet<F, N> {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: F) -> Self {
        Self {
            value: self.value - rhs,
            partials: self.partials,
        }
    }
}

impl<F: Float, const N: usize> Mul<F> for Jet<F, N> {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: F) -> Self {
        Self {
            value: self.value * rhs,
            partials: core::array::from_fn(|i| self.partials[i] * rhs),
        }
    }
}

impl<F: Float, const N: usize> Div<F> for Jet<F, N> {
    type Output = Self;

    #[inline]
    fn div(self, rhs: F) -> Self {
        Self {
            value: self.value / rhs,
            partials: core::array::from_fn(|i| self.partials[i] / rhs),
        }
    }
}

impl<F: Float, const N: usize> AddAssign<F> for Jet<F, N> {
    #[inline]
    fn add_assign(&mut self, rhs: F) {
        self.value += rhs;
    }
}

impl<F: Float, const N: usize> SubAssign<F> for Jet<F, N> {
    #[inline]
    fn sub_assign(&mut self, rhs: F) {
        self.value -= rhs;
    }
}

impl<F: Float, const N: usize> MulAssign<F> for Jet<F, N> {
    #[inline]
    fn mul_assign(&mut self, rhs: F) {
        self.value *= rhs;
        for p in &mut self.partials {
            *p *= rhs;
        }
    }
}

impl<F: Float, const N: usize> DivAssign<F> for Jet<F, N> {
    #[inline]
    fn div_assign(&mut self, rhs: F) {
        self.value /= rhs;
        for p in &mut self.partials {
            *p /= rhs;
        }
    }
}

macro_rules! impl_left_scalar_ops {
    ($f:ty) => {
        impl<const N: usize> Add<Jet<$f, N>> for $f {
            type Output = Jet<$f, N>;

            #[inline]
            fn add(self, rhs: Jet<$f, N>) -> Jet<$f, N> {
                Jet::new(self + rhs.value, rhs.partials)
            }
        }

        impl<const N: usize> Sub<Jet<$f, N>> for $f {
            type Output = Jet<$f, N>;

            #[inline]
            fn sub(self, rhs: Jet<$f, N>) -> Jet<$f, N> {
                Jet::new(self - rhs.value, core::array::from_fn(|i| -rhs.partials[i]))
            }
        }

        impl<const N: usize> Mul<Jet<$f, N>> for $f {
            type Output = Jet<$f, N>;

            #[inline]
            fn mul(self, rhs: Jet<$f, N>) -> Jet<$f, N> {
                Jet::new(
                    self * rhs.value,
                    core::array::from_fn(|i| self * rhs.partials[i]),
                )
            }
        }

        impl<const N: usize> Div<Jet<$f, N>> for $f {
            type Output = Jet<$f, N>;

            #[inline]
            #[allow(clippy::suspicious_arithmetic_impl)]
            fn div(self, rhs: Jet<$f, N>) -> Jet<$f, N> {
                let value = self / rhs.value;
                Jet::new(
                    value,
                    core::array::from_fn(|i| -value * (rhs.partials[i] / rhs.value)),
                )
            }
        }
    };
}

impl_left_scalar_ops!(f32);
impl_left_scalar_ops!(f64);

impl<F: Float, const N: usize> Field for Jet<F, N> {}

impl<F: Copy, const N: usize> Conjugate for Jet<F, N> {
    #[inline]
    fn conj(self) -> Self {
        self
    }
}

impl<F: Float, const N: usize> Magnitude for Jet<F, N> {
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

impl<F: Float, const N: usize> Arithmetic for Jet<F, N> {
    #[inline]
    fn is_finite(self) -> bool {
        self.value.is_finite() && self.partials.iter().all(|p| p.is_finite())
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
            core::array::from_fn(|i| self.partials[i].scale_ratio(factor, divisor)),
        )
    }

    #[inline]
    fn mul_add(self, a: Self, b: Self) -> Self {
        Jet::mul_add(self, a, b)
    }
}

impl<F: Float, const N: usize> Jet<F, N> {
    #[inline]
    fn chain(self, value: F, deriv: F) -> Self {
        Self::new(value, core::array::from_fn(|i| self.partials[i] * deriv))
    }

    #[inline]
    fn chain_div(self, value: F, denom: F) -> Self {
        Self::new(value, core::array::from_fn(|i| self.partials[i] / denom))
    }

    /// Absolute value `|self|` with directional sign applied to every partial.
    #[inline]
    pub fn abs(self) -> Self {
        self.chain(Magnitude::abs(self.value), self.value.signum())
    }

    /// Multiplicative reciprocal `1 / self`.
    #[inline]
    pub fn recip(self) -> Self {
        Self::new(
            self.value.recip(),
            core::array::from_fn(|i| -(self.partials[i] / self.value) / self.value),
        )
    }

    /// Fused multiply-add `self * a + b`.
    #[inline]
    pub fn mul_add(self, a: Self, b: Self) -> Self {
        Self::new(
            self.value.mul_add(a.value, b.value),
            core::array::from_fn(|i| {
                self.partials[i].mul_add(a.value, self.value.mul_add(a.partials[i], b.partials[i]))
            }),
        )
    }

    /// Square root `sqrt(self)`.
    #[inline]
    pub fn sqrt(self) -> Self {
        let r = self.value.sqrt();
        self.chain_div(r, r + r)
    }

    /// Real cube root `cbrt(self)`.
    #[inline]
    pub fn cbrt(self) -> Self {
        let r = self.value.cbrt();
        self.chain_div(r, F::from_f64(3.0) * r * r)
    }

    /// Natural exponential `e^self`.
    #[inline]
    pub fn exp(self) -> Self {
        let e = self.value.exp();
        Self::new(
            e,
            core::array::from_fn(|i| crate::dual::exp_tangent(self.value, e, self.partials[i])),
        )
    }

    /// Base-two exponential `2^self`.
    #[inline]
    pub fn exp2(self) -> Self {
        let e = self.value.exp2();
        Self::new(
            e,
            core::array::from_fn(|i| crate::dual::exp2_tangent(self.value, e, self.partials[i])),
        )
    }

    /// `exp(self) - 1`, accurate near zero.
    #[inline]
    pub fn exp_m1(self) -> Self {
        let e = self.value.exp();
        Self::new(
            self.value.exp_m1(),
            core::array::from_fn(|i| crate::dual::exp_tangent(self.value, e, self.partials[i])),
        )
    }

    /// Natural logarithm `ln(self)`.
    #[inline]
    pub fn ln(self) -> Self {
        self.chain_div(self.value.ln(), self.value)
    }

    /// `ln(1 + self)`, accurate near zero.
    #[inline]
    pub fn ln_1p(self) -> Self {
        self.chain_div(self.value.ln_1p(), F::ONE + self.value)
    }

    /// Base-two logarithm `log2(self)`.
    #[inline]
    pub fn log2(self) -> Self {
        self.chain_div(self.value.log2(), self.value * F::LN_2)
    }

    /// Base-ten logarithm `log10(self)`.
    #[inline]
    pub fn log10(self) -> Self {
        self.chain_div(self.value.log10(), self.value * F::LN_10)
    }

    /// Logarithm in an arbitrary real `base`.
    #[inline]
    pub fn log(self, base: F) -> Self {
        self.chain_div(self.value.log(base), self.value * base.ln())
    }

    /// Sine and cosine in radians, sharing one trig evaluation.
    #[inline]
    pub fn sin_cos(self) -> (Self, Self) {
        let (s, c) = self.value.sin_cos();
        (self.chain(s, c), self.chain(c, -s))
    }

    /// Sine of an angle in radians.
    #[inline]
    pub fn sin(self) -> Self {
        let (s, c) = self.value.sin_cos();
        self.chain(s, c)
    }

    /// Cosine of an angle in radians.
    #[inline]
    pub fn cos(self) -> Self {
        let (s, c) = self.value.sin_cos();
        self.chain(c, -s)
    }

    /// Tangent of an angle in radians.
    #[inline]
    pub fn tan(self) -> Self {
        let c = self.value.cos();
        Self::new(
            self.value.tan(),
            core::array::from_fn(|i| (self.partials[i] / c) / c),
        )
    }

    /// Principal inverse sine in radians.
    #[inline]
    pub fn asin(self) -> Self {
        let denom = ((F::ONE - self.value) * (F::ONE + self.value)).sqrt();
        self.chain_div(self.value.asin(), denom)
    }

    /// Principal inverse cosine in radians.
    #[inline]
    pub fn acos(self) -> Self {
        let denom = ((F::ONE - self.value) * (F::ONE + self.value)).sqrt();
        Self::new(
            self.value.acos(),
            core::array::from_fn(|i| -self.partials[i] / denom),
        )
    }

    /// Principal inverse tangent in radians.
    #[inline]
    pub fn atan(self) -> Self {
        let h = F::ONE.hypot(self.value);
        Self::new(
            self.value.atan(),
            core::array::from_fn(|i| (self.partials[i] / h) / h),
        )
    }

    /// Four-quadrant inverse tangent `atan2(self, x)` in radians.
    #[inline]
    pub fn atan2(self, x: Self) -> Self {
        let h = x.value.hypot(self.value);
        let xn = x.value / h;
        let yn = self.value / h;
        Self::new(
            self.value.atan2(x.value),
            core::array::from_fn(|i| (xn * self.partials[i] - yn * x.partials[i]) / h),
        )
    }

    /// Hyperbolic sine.
    #[inline]
    pub fn sinh(self) -> Self {
        self.chain(self.value.sinh(), self.value.cosh())
    }

    /// Hyperbolic cosine.
    #[inline]
    pub fn cosh(self) -> Self {
        self.chain(self.value.cosh(), self.value.sinh())
    }

    /// Hyperbolic sine and cosine.
    #[inline]
    pub fn sinh_cosh(self) -> (Self, Self) {
        let (s, c) = self.value.sinh_cosh();
        (self.chain(s, c), self.chain(c, s))
    }

    /// Hyperbolic tangent.
    #[inline]
    pub fn tanh(self) -> Self {
        let c = self.value.cosh();
        Self::new(
            self.value.tanh(),
            core::array::from_fn(|i| (self.partials[i] / c) / c),
        )
    }

    /// Inverse hyperbolic sine.
    #[inline]
    pub fn asinh(self) -> Self {
        self.chain_div(self.value.asinh(), F::ONE.hypot(self.value))
    }

    /// Inverse hyperbolic cosine.
    #[inline]
    pub fn acosh(self) -> Self {
        let denom = (self.value - F::ONE).sqrt() * (self.value + F::ONE).sqrt();
        self.chain_div(self.value.acosh(), denom)
    }

    /// Inverse hyperbolic tangent.
    #[inline]
    pub fn atanh(self) -> Self {
        let denom = (F::ONE - self.value) * (F::ONE + self.value);
        self.chain_div(self.value.atanh(), denom)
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
        let deriv = match exp.checked_sub(1) {
            Some(prev) => F::from_f64(f64::from(exp)) * Elementary::powi(self.value, prev),
            None => F::from_f64(f64::from(exp)) * (val / self.value),
        };

        self.chain(val, deriv)
    }

    /// Real power `self^exp` for a constant real exponent.
    #[inline]
    pub fn powf_real(self, exp: F) -> Self {
        let val = self.value.powf(exp);

        if exp == F::ZERO {
            return Self::constant(val);
        }

        let deriv = exp * self.value.powf(exp - F::ONE);
        self.chain(val, deriv)
    }

    /// Power `self^exp` differentiating both base and exponent.
    #[inline]
    pub fn powf(self, exp: Self) -> Self {
        if exp.partials.iter().all(|&p| p == F::ZERO) {
            return self.powf_real(exp.value);
        }

        let val = self.value.powf(exp.value);
        let base_deriv = exp.value * self.value.powf(exp.value - F::ONE);
        let exp_deriv = val * self.value.ln();

        Self::new(
            val,
            core::array::from_fn(|i| {
                let b = if self.partials[i] == F::ZERO {
                    F::ZERO
                } else {
                    base_deriv * self.partials[i]
                };
                let e = if exp.partials[i] == F::ZERO {
                    F::ZERO
                } else {
                    exp_deriv * exp.partials[i]
                };

                b + e
            }),
        )
    }

    /// Euclidean norm `sqrt(self^2 + other^2)` without intermediate overflow.
    #[inline]
    pub fn hypot(self, other: Self) -> Self {
        let h = self.value.hypot(other.value);
        let partials = if h == F::ZERO {
            core::array::from_fn(|i| {
                if self.partials[i] == F::ZERO && other.partials[i] == F::ZERO {
                    F::ZERO
                } else {
                    F::NAN
                }
            })
        } else {
            let sx = self.value / h;
            let sy = other.value / h;
            core::array::from_fn(|i| sx * self.partials[i] + sy * other.partials[i])
        };

        Self::new(h, partials)
    }
}

impl<F: Float, const N: usize> Elementary for Jet<F, N> {
    #[inline]
    fn sin(self) -> Self {
        Jet::sin(self)
    }

    #[inline]
    fn cos(self) -> Self {
        Jet::cos(self)
    }

    #[inline]
    fn tan(self) -> Self {
        Jet::tan(self)
    }

    #[inline]
    fn sin_cos(self) -> (Self, Self) {
        Jet::sin_cos(self)
    }

    #[inline]
    fn asin(self) -> Self {
        Jet::asin(self)
    }

    #[inline]
    fn acos(self) -> Self {
        Jet::acos(self)
    }

    #[inline]
    fn atan(self) -> Self {
        Jet::atan(self)
    }

    #[inline]
    fn sinh(self) -> Self {
        Jet::sinh(self)
    }

    #[inline]
    fn cosh(self) -> Self {
        Jet::cosh(self)
    }

    #[inline]
    fn sinh_cosh(self) -> (Self, Self) {
        Jet::sinh_cosh(self)
    }

    #[inline]
    fn tanh(self) -> Self {
        Jet::tanh(self)
    }

    #[inline]
    fn asinh(self) -> Self {
        Jet::asinh(self)
    }

    #[inline]
    fn acosh(self) -> Self {
        Jet::acosh(self)
    }

    #[inline]
    fn atanh(self) -> Self {
        Jet::atanh(self)
    }

    #[inline]
    fn recip(self) -> Self {
        Jet::recip(self)
    }

    #[inline]
    fn powi(self, exponent: i32) -> Self {
        Jet::powi(self, exponent)
    }

    #[inline]
    fn powf(self, exponent: Self::Real) -> Self {
        Jet::powf_real(self, exponent)
    }

    #[inline]
    fn exp(self) -> Self {
        Jet::exp(self)
    }

    #[inline]
    fn exp2(self) -> Self {
        Jet::exp2(self)
    }

    #[inline]
    fn exp_m1(self) -> Self {
        Jet::exp_m1(self)
    }

    #[inline]
    fn ln(self) -> Self {
        Jet::ln(self)
    }

    #[inline]
    fn ln_1p(self) -> Self {
        Jet::ln_1p(self)
    }

    #[inline]
    fn log(self, base: Self::Real) -> Self {
        Jet::log(self, base)
    }

    #[inline]
    fn log2(self) -> Self {
        Jet::log2(self)
    }

    #[inline]
    fn log10(self) -> Self {
        Jet::log10(self)
    }

    #[inline]
    fn sqrt(self) -> Self {
        Jet::sqrt(self)
    }

    #[inline]
    fn cbrt(self) -> Self {
        Jet::cbrt(self)
    }
}

/// Evaluate a scalar function `f: R^N -> R` and its exact gradient `∇f(x)` in
/// a single forward pass using [`Jet`].
#[inline]
pub fn gradient<F: Float, const N: usize>(
    mut f: impl FnMut([Jet<F, N>; N]) -> Jet<F, N>,
    x: [F; N],
) -> (F, [F; N]) {
    let seeds = core::array::from_fn(|i| Jet::variable(x[i], i));
    f(seeds).into_parts()
}

/// Evaluate a vector function `f: R^N -> R^M` and its exact Jacobian matrix
/// (in output-row, input-column order `J[i][j] = ∂f_i / ∂x_j`) in a single
/// forward pass using [`Jet`].
#[inline]
pub fn jacobian_forward<F: Float, const N: usize, const M: usize>(
    mut f: impl FnMut([Jet<F, N>; N]) -> [Jet<F, N>; M],
    x: [F; N],
) -> ([F; M], [[F; N]; M]) {
    let seeds = core::array::from_fn(|i| Jet::variable(x[i], i));
    let out = f(seeds);

    (
        core::array::from_fn(|i| out[i].value),
        core::array::from_fn(|i| out[i].partials),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gradient_and_jacobian_match_analytical_derivatives_in_f32_and_f64() {
        // f(x, y, z) = x^2 * sin(y) + exp(y * z) - ln(x + 2)
        let (val, grad) = gradient(
            |[x, y, z]: [Jet<f64, 3>; 3]| x.powi(2) * y.sin() + (y * z).exp() - (x + 2.0).ln(),
            [1.5_f64, 0.7, -0.4],
        );

        let (x, y, z) = (1.5_f64, 0.7_f64, -0.4_f64);
        let expected_val = x * x * y.sin() + (y * z).exp() - (x + 2.0).ln();
        let expected_grad = [
            2.0 * x * y.sin() - 1.0 / (x + 2.0),
            x * x * y.cos() + z * (y * z).exp(),
            y * (y * z).exp(),
        ];

        assert!((val - expected_val).abs() <= 1e-14);

        for i in 0..3 {
            assert!((grad[i] - expected_grad[i]).abs() <= 1e-14);
        }

        // Vector map R^2 -> R^3 in f64: [hypot(x, y), atan2(y, x), x^y]
        let (vals, jac) = jacobian_forward(
            |[x, y]: [Jet<f64, 2>; 2]| [x.hypot(y), y.atan2(x), x.powf(y)],
            [3.0_f64, 4.0],
        );

        assert!((vals[0] - 5.0).abs() <= 1e-15);
        assert!((vals[1] - 4.0_f64.atan2(3.0)).abs() <= 1e-15);
        assert!((vals[2] - 81.0).abs() <= 1e-13);

        // Analytical Jacobian at (3, 4):
        // row 0: [3/5, 4/5]
        // row 1: [-4/25, 3/25]
        // row 2: [4 * 3^3 = 108, 81 * ln(3)]
        let expected_jac = [
            [0.6, 0.8],
            [-4.0 / 25.0, 3.0 / 25.0],
            [108.0, 81.0 * 3.0_f64.ln()],
        ];

        for i in 0..3 {
            for j in 0..2 {
                assert!(
                    (jac[i][j] - expected_jac[i][j]).abs() <= 1e-12,
                    "J[{i}][{j}]: got {}, expected {}",
                    jac[i][j],
                    expected_jac[i][j]
                );
            }
        }

        // f32 Rosenbrock gradient: f(x, y) = (1 - x)^2 + 100*(y - x^2)^2
        let (rval, rgrad) = gradient(
            |[x, y]: [Jet<f32, 2>; 2]| {
                let a = 1.0_f32 - x;
                let b = y - x * x;
                a * a + 100.0_f32 * b * b
            },
            [1.2_f32, 1.5],
        );
        let (rx, ry) = (1.2_f32, 1.5_f32);
        let exp_rval = (1.0 - rx).powi(2) + 100.0 * (ry - rx * rx).powi(2);
        let exp_dx = -2.0 * (1.0 - rx) - 400.0 * rx * (ry - rx * rx);
        let exp_dy = 200.0 * (ry - rx * rx);

        assert!((rval - exp_rval).abs() <= 1e-5);
        assert!((rgrad[0] - exp_dx).abs() <= 1e-4);
        assert!((rgrad[1] - exp_dy).abs() <= 1e-4);
    }

    #[test]
    fn jet_elementary_assign_and_scalar_ops() {
        fn generic_fn<T: Elementary>(x: T) -> T {
            x.tanh() + x.exp_m1().ln_1p()
        }

        let mut a = Jet::<f64, 2>::variable(2.0, 0);
        let b = Jet::<f64, 2>::variable(3.0, 1);

        a += 1.0;
        a *= 2.0; // 2*(x + 1) => val=6, partials=[2, 0]
        a -= b; // 2*(x + 1) - y => val=3, partials=[2, -1]

        assert_eq!(a.value(), 3.0);
        assert_eq!(*a.partials(), [2.0, -1.0]);

        let inv = 6.0 / a; // 6 / (2x + 2 - y) => val=2, partials=[-2*(2/3), -2*(-1/3)]

        assert!((inv.value() - 2.0).abs() <= 1e-15);
        assert!((inv.partials()[0] - (-4.0 / 3.0)).abs() <= 1e-15);
        assert!((inv.partials()[1] - (2.0 / 3.0)).abs() <= 1e-15);

        // Generic Elementary compatibility: exp_m1(x).ln_1p() == x, so derivative is sech^2(0.5) + 1.
        let g = generic_fn(Jet::<f64, 1>::variable(0.5, 0));
        let expected_d = 1.0 / (0.5_f64.cosh().powi(2)) + 1.0;

        assert!((g.partials()[0] - expected_d).abs() <= 1e-14);
    }

    #[test]
    fn jet_overflow_and_underflow_recovery() {
        let huge = 1.0e200_f64;
        let a = Jet::new(huge, [huge, 1.0]);
        let b = Jet::new(huge, [-huge, 0.0]);

        let prod = a * b;

        assert_eq!(prod.partials()[0], 0.0);

        let quot = Jet::new(huge, [huge, 0.0]) / Jet::new(huge, [huge, 0.0]);

        assert_eq!(quot.value(), 1.0);
        assert_eq!(quot.partials()[0], 0.0);

        let tiny_exp = Jet::new(-800.0_f64, [1.0e300, 0.0]).exp();

        assert_eq!(tiny_exp.value(), 0.0);
        assert!(tiny_exp.partials()[0].is_finite() && tiny_exp.partials()[0] > 0.0);
    }

    #[cfg(feature = "serde")]
    #[test]
    fn jet_serde_roundtrip() {
        let j = Jet::new(1.25_f64, [0.5, -2.0, 3.0]);
        let json = serde_json::to_string(&j).unwrap();
        let back: Jet<f64, 3> = serde_json::from_str(&json).unwrap();
        assert_eq!(back, j);
    }
}

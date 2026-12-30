//! SIMD-friendly batched forward-mode dual numbers (`DualBatch<F, W>`).
//!
//! [`DualBatch<F, W>`] pairs a single shared primal scalar `value: F` with `W`
//! simultaneous directional tangent lanes (`tangents: [F; W]`). Elementary
//! functions are evaluated once on the shared primal value, and all `W` tangent
//! lanes update via branchless fixed-count loops with precomputed scalar
//! reciprocals so LLVM auto-vectorizes `W = 4` and `W = 8` directly into
//! NEON / AVX2 / AVX-512 SIMD registers.

use core::fmt::{self, Display};
use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use broomstick_core::{Elementary, Field, Float, Magnitude, One, Zero};

use crate::macros::{
    impl_ad_traits, impl_elementary_forward, impl_left_scalar_ops, impl_right_scalar_ops,
};

/// Batched first-order forward-mode dual number `value + Σ tangents[k] * ε_k`
/// (`ε_j * ε_k = 0`) carrying `W` simultaneous tangent lanes.
///
/// Designed for graph-colored sparse Jacobians and multi-directional forward AD
/// where `W = 4` or `W = 8` independent seed directions share a single primal
/// evaluation.
#[derive(Clone, Copy, Debug, PartialEq)]
#[must_use]
pub struct DualBatch<F, const W: usize> {
    /// Shared primal value.
    pub value: F,
    /// `W` simultaneous directional tangent lanes.
    pub tangents: [F; W],
}

impl<F, const W: usize> DualBatch<F, W> {
    /// Construct a batched dual number from a primal value and `W` tangent lanes.
    #[inline]
    pub const fn new(value: F, tangents: [F; W]) -> Self {
        Self { value, tangents }
    }

    /// Lift a real constant with all `W` tangent lanes set to zero.
    #[inline]
    pub const fn constant(value: F) -> Self
    where
        F: Zero + Copy,
    {
        Self {
            value,
            tangents: [F::ZERO; W],
        }
    }

    /// Seed lane `lane` with unit tangent (`1`) and all other lanes with zero.
    ///
    /// # Panics
    ///
    /// Panics if `lane >= W`.
    #[inline]
    pub fn variable(value: F, lane: usize) -> Self
    where
        F: Zero + One + Copy,
    {
        let mut tangents = [F::ZERO; W];
        tangents[lane] = F::ONE;

        Self { value, tangents }
    }

    /// Seed lane `lane` with `1` if `lane < W`, returning a constant otherwise.
    #[inline]
    pub fn try_variable(value: F, lane: usize) -> Self
    where
        F: Zero + One + Copy,
    {
        let mut tangents = [F::ZERO; W];

        if lane < W {
            tangents[lane] = F::ONE;
        }

        Self { value, tangents }
    }

    /// Copy out the shared primal value.
    #[inline]
    #[must_use]
    pub const fn value(&self) -> F
    where
        F: Copy,
    {
        self.value
    }

    /// Borrow the `W` directional tangent lanes.
    #[inline]
    #[must_use]
    pub const fn tangents(&self) -> &[F; W] {
        &self.tangents
    }

    /// Mutably borrow the `W` directional tangent lanes.
    #[inline]
    pub const fn tangents_mut(&mut self) -> &mut [F; W] {
        &mut self.tangents
    }

    /// Deconstruct into `(value, tangents)`.
    #[inline]
    #[must_use]
    pub fn into_parts(self) -> (F, [F; W]) {
        (self.value, self.tangents)
    }
}

impl<F: Zero + Copy, const W: usize> Default for DualBatch<F, W> {
    #[inline]
    fn default() -> Self {
        Self::constant(F::ZERO)
    }
}

impl<F: Zero + Copy, const W: usize> From<F> for DualBatch<F, W> {
    #[inline]
    fn from(value: F) -> Self {
        Self::constant(value)
    }
}

impl<F: Display, const W: usize> Display for DualBatch<F, W> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} + [", self.value)?;

        for (i, t) in self.tangents.iter().enumerate() {
            if i > 0 {
                f.write_str(", ")?;
            }

            write!(f, "{t}")?;
        }

        f.write_str("]")
    }
}

#[cfg(feature = "serde")]
impl<F: serde::Serialize, const W: usize> serde::Serialize for DualBatch<F, W> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;

        let mut state = serializer.serialize_struct("DualBatch", 2)?;
        state.serialize_field("value", &self.value)?;
        state.serialize_field("tangents", self.tangents.as_slice())?;

        state.end()
    }
}

#[cfg(feature = "serde")]
impl<'de, F: serde::Deserialize<'de> + Default, const W: usize> serde::Deserialize<'de>
    for DualBatch<F, W>
{
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ArrayVisitor<F, const W: usize>(core::marker::PhantomData<F>);

        impl<'de, F: serde::Deserialize<'de> + Default, const W: usize> serde::de::Visitor<'de>
            for ArrayVisitor<F, W>
        {
            type Value = [F; W];

            fn expecting(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                write!(formatter, "an array of length {W}")
            }

            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<Self::Value, A::Error> {
                let mut items: [F; W] = core::array::from_fn(|_| F::default());

                for (index, slot) in items.iter_mut().enumerate() {
                    let Some(value) = seq.next_element()? else {
                        return Err(serde::de::Error::invalid_length(index, &self));
                    };

                    *slot = value;
                }

                if seq.next_element::<serde::de::IgnoredAny>()?.is_some() {
                    return Err(serde::de::Error::invalid_length(W + 1, &self));
                }

                Ok(items)
            }
        }

        struct Tangents<F, const W: usize>([F; W]);

        impl<'de, F: serde::Deserialize<'de> + Default, const W: usize> serde::Deserialize<'de>
            for Tangents<F, W>
        {
            fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                deserializer
                    .deserialize_seq(ArrayVisitor::<F, W>(core::marker::PhantomData))
                    .map(Self)
            }
        }

        #[derive(serde::Deserialize)]
        #[serde(bound(deserialize = "F: serde::Deserialize<'de> + Default"))]
        struct Helper<F, const W: usize> {
            value: F,
            tangents: Tangents<F, W>,
        }

        let helper = Helper::<F, W>::deserialize(deserializer)?;

        Ok(Self::new(helper.value, helper.tangents.0))
    }
}

impl<F: Zero + Copy, const W: usize> Zero for DualBatch<F, W> {
    const ZERO: Self = Self {
        value: F::ZERO,
        tangents: [F::ZERO; W],
    };

    #[inline]
    fn is_zero(&self) -> bool {
        self.value.is_zero() && self.tangents.iter().all(Zero::is_zero)
    }
}

impl<F: Float, const W: usize> One for DualBatch<F, W> {
    const ONE: Self = Self {
        value: F::ONE,
        tangents: [F::ZERO; W],
    };

    #[inline]
    fn is_one(&self) -> bool {
        self.value.is_one() && self.tangents.iter().all(Zero::is_zero)
    }
}

impl<F: Zero + Add<Output = F> + Copy, const W: usize> Add for DualBatch<F, W> {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self {
        let mut tangents = [F::ZERO; W];

        for k in 0..W {
            tangents[k] = self.tangents[k] + rhs.tangents[k];
        }

        Self {
            value: self.value + rhs.value,
            tangents,
        }
    }
}

impl<F: Zero + Sub<Output = F> + Copy, const W: usize> Sub for DualBatch<F, W> {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        let mut tangents = [F::ZERO; W];

        for k in 0..W {
            tangents[k] = self.tangents[k] - rhs.tangents[k];
        }

        Self {
            value: self.value - rhs.value,
            tangents,
        }
    }
}

impl<F: Zero + Neg<Output = F> + Copy, const W: usize> Neg for DualBatch<F, W> {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self {
        let mut tangents = [F::ZERO; W];

        for k in 0..W {
            tangents[k] = -self.tangents[k];
        }

        Self {
            value: -self.value,
            tangents,
        }
    }
}

impl<F: Float, const W: usize> Mul for DualBatch<F, W> {
    type Output = Self;

    #[inline]
    #[allow(clippy::suspicious_arithmetic_impl)]
    fn mul(self, rhs: Self) -> Self {
        let a = self.value;
        let b = rhs.value;
        let mut tangents = [F::ZERO; W];

        for k in 0..W {
            tangents[k] = self.tangents[k].mul_add(b, a * rhs.tangents[k]);
        }

        Self {
            value: a * b,
            tangents,
        }
    }
}

impl<F: Float, const W: usize> Div for DualBatch<F, W> {
    type Output = Self;

    #[inline]
    #[allow(clippy::suspicious_arithmetic_impl)]
    fn div(self, rhs: Self) -> Self {
        let inv = F::ONE / rhs.value;
        let value = self.value * inv;
        let neg_val_inv = -value * inv;
        let mut tangents = [F::ZERO; W];

        for k in 0..W {
            tangents[k] = self.tangents[k].mul_add(inv, neg_val_inv * rhs.tangents[k]);
        }

        Self { value, tangents }
    }
}

impl<F: AddAssign + Copy, const W: usize> AddAssign for DualBatch<F, W> {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        self.value += rhs.value;

        for k in 0..W {
            self.tangents[k] += rhs.tangents[k];
        }
    }
}

impl<F: SubAssign + Copy, const W: usize> SubAssign for DualBatch<F, W> {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        self.value -= rhs.value;

        for k in 0..W {
            self.tangents[k] -= rhs.tangents[k];
        }
    }
}

impl<F: Float, const W: usize> MulAssign for DualBatch<F, W> {
    #[inline]
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

impl<F: Float, const W: usize> DivAssign for DualBatch<F, W> {
    #[inline]
    fn div_assign(&mut self, rhs: Self) {
        *self = *self / rhs;
    }
}

impl_right_scalar_ops!([F: Float, const W: usize] for DualBatch<F, W>, scalar = F);
impl_left_scalar_ops!(
    f32 => [const W: usize] DualBatch<f32, W> : DualBatch,
    f64 => [const W: usize] DualBatch<f64, W> : DualBatch,
);

impl<F: Float, const W: usize> Field for DualBatch<F, W> {}

impl_ad_traits!(
    ty = DualBatch<F, W>,
    inherent = DualBatch,
    real = F,
    copy_generics = [F: Copy, const W: usize],
    float_generics = [F: Float, const W: usize],
    is_finite = |s| s.value.is_finite() && s.tangents.iter().all(|t| t.is_finite()),
    scale_ratio = |s, factor, divisor| {
        let mut tangents = [F::ZERO; W];

        for k in 0..W {
            tangents[k] = s.tangents[k].scale_ratio(factor, divisor);
        }

        Self::new(s.value.scale_ratio(factor, divisor), tangents)
    },
);

impl<F: Float, const W: usize> DualBatch<F, W> {
    #[inline]
    fn scale_scalar(self, rhs: F) -> Self {
        let mut tangents = [F::ZERO; W];

        for k in 0..W {
            tangents[k] = self.tangents[k] * rhs;
        }

        Self::new(self.value * rhs, tangents)
    }

    #[inline]
    fn div_scalar(self, rhs: F) -> Self {
        let inv = F::ONE / rhs;
        let mut tangents = [F::ZERO; W];

        for k in 0..W {
            tangents[k] = self.tangents[k] * inv;
        }

        Self::new(self.value * inv, tangents)
    }

    #[inline]
    fn left_div_scalar(self, lhs: F) -> Self {
        let inv = F::ONE / self.value;
        let value = lhs * inv;
        let factor = -value * inv;
        let mut tangents = [F::ZERO; W];

        for k in 0..W {
            tangents[k] = self.tangents[k] * factor;
        }

        Self::new(value, tangents)
    }

    #[inline]
    fn chain(self, value: F, deriv: F) -> Self {
        let mut tangents = [F::ZERO; W];

        for k in 0..W {
            tangents[k] = self.tangents[k] * deriv;
        }

        Self::new(value, tangents)
    }

    /// Absolute value `|self|` with directional sign applied across all lanes.
    #[inline]
    pub fn abs(self) -> Self {
        self.chain(Magnitude::abs(self.value), self.value.signum())
    }

    /// Multiplicative reciprocal `1 / self`.
    #[inline]
    pub fn recip(self) -> Self {
        let inv = self.value.recip();
        self.chain(inv, -(inv * inv))
    }

    /// Fused multiply-add `self * a + b` across all `W` tangent lanes.
    #[inline]
    pub fn mul_add(self, a: Self, b: Self) -> Self {
        let sv = self.value;
        let av = a.value;
        let mut tangents = [F::ZERO; W];

        for k in 0..W {
            tangents[k] = self.tangents[k].mul_add(av, sv.mul_add(a.tangents[k], b.tangents[k]));
        }

        Self::new(sv.mul_add(av, b.value), tangents)
    }

    /// Square root `sqrt(self)`.
    #[inline]
    pub fn sqrt(self) -> Self {
        let r = self.value.sqrt();
        let deriv = F::ONE / (r + r);

        self.chain(r, deriv)
    }

    /// Real cube root `cbrt(self)`.
    #[inline]
    pub fn cbrt(self) -> Self {
        let r = self.value.cbrt();
        let deriv = F::ONE / (F::from_f64(3.0) * r * r);

        self.chain(r, deriv)
    }

    /// Natural exponential `e^self`.
    #[inline]
    pub fn exp(self) -> Self {
        let e = self.value.exp();
        self.chain(e, e)
    }

    /// Base-two exponential `2^self`.
    #[inline]
    pub fn exp2(self) -> Self {
        let e = self.value.exp2();
        self.chain(e, e * F::LN_2)
    }

    /// `exp(self) - 1`, accurate near zero.
    #[inline]
    pub fn exp_m1(self) -> Self {
        let v = self.value.exp_m1();
        self.chain(v, v + F::ONE)
    }

    /// Natural logarithm `ln(self)`.
    #[inline]
    pub fn ln(self) -> Self {
        self.chain(self.value.ln(), F::ONE / self.value)
    }

    /// `ln(1 + self)`, accurate near zero.
    #[inline]
    pub fn ln_1p(self) -> Self {
        self.chain(self.value.ln_1p(), F::ONE / (F::ONE + self.value))
    }

    /// Base-two logarithm `log2(self)`.
    #[inline]
    pub fn log2(self) -> Self {
        self.chain(self.value.log2(), F::ONE / (self.value * F::LN_2))
    }

    /// Base-ten logarithm `log10(self)`.
    #[inline]
    pub fn log10(self) -> Self {
        self.chain(self.value.log10(), F::ONE / (self.value * F::LN_10))
    }

    /// Logarithm in an arbitrary real `base`.
    #[inline]
    pub fn log(self, base: F) -> Self {
        self.chain(self.value.log(base), F::ONE / (self.value * base.ln()))
    }

    /// Sine and cosine in radians, sharing a single trig evaluation.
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
        let (s, c) = self.value.sin_cos();
        let inv_c = F::ONE / c;

        self.chain(s * inv_c, inv_c * inv_c)
    }

    /// Principal inverse sine in radians.
    #[inline]
    pub fn asin(self) -> Self {
        let deriv = F::ONE / ((F::ONE - self.value) * (F::ONE + self.value)).sqrt();
        self.chain(self.value.asin(), deriv)
    }

    /// Principal inverse cosine in radians.
    #[inline]
    pub fn acos(self) -> Self {
        let deriv = -F::ONE / ((F::ONE - self.value) * (F::ONE + self.value)).sqrt();
        self.chain(self.value.acos(), deriv)
    }

    /// Principal inverse tangent in radians.
    #[inline]
    pub fn atan(self) -> Self {
        let inv_h = F::ONE / F::ONE.hypot(self.value);
        self.chain(self.value.atan(), inv_h * inv_h)
    }

    /// Four-quadrant inverse tangent `atan2(self, x)` in radians.
    #[inline]
    pub fn atan2(self, x: Self) -> Self {
        let inv_h = F::ONE / x.value.hypot(self.value);
        let d_y = (x.value * inv_h) * inv_h;
        let d_x = -(self.value * inv_h) * inv_h;
        let mut tangents = [F::ZERO; W];

        for k in 0..W {
            tangents[k] = d_y.mul_add(self.tangents[k], d_x * x.tangents[k]);
        }

        Self::new(self.value.atan2(x.value), tangents)
    }

    /// Hyperbolic sine.
    #[inline]
    pub fn sinh(self) -> Self {
        let (s, c) = self.value.sinh_cosh();
        self.chain(s, c)
    }

    /// Hyperbolic cosine.
    #[inline]
    pub fn cosh(self) -> Self {
        let (s, c) = self.value.sinh_cosh();
        self.chain(c, s)
    }

    /// Hyperbolic sine and cosine, sharing one evaluation.
    #[inline]
    pub fn sinh_cosh(self) -> (Self, Self) {
        let (s, c) = self.value.sinh_cosh();
        (self.chain(s, c), self.chain(c, s))
    }

    /// Hyperbolic tangent.
    #[inline]
    pub fn tanh(self) -> Self {
        let inv_c = F::ONE / self.value.cosh();
        self.chain(self.value.tanh(), inv_c * inv_c)
    }

    /// Inverse hyperbolic sine.
    #[inline]
    pub fn asinh(self) -> Self {
        self.chain(self.value.asinh(), F::ONE / F::ONE.hypot(self.value))
    }

    /// Inverse hyperbolic cosine.
    #[inline]
    pub fn acosh(self) -> Self {
        let denom = (self.value - F::ONE).sqrt() * (self.value + F::ONE).sqrt();
        self.chain(self.value.acosh(), F::ONE / denom)
    }

    /// Inverse hyperbolic tangent.
    #[inline]
    pub fn atanh(self) -> Self {
        let denom = (F::ONE - self.value) * (F::ONE + self.value);
        self.chain(self.value.atanh(), F::ONE / denom)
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
        let deriv = if exp == F::ZERO {
            F::ZERO
        } else {
            exp * self.value.powf(exp - F::ONE)
        };

        self.chain(val, deriv)
    }

    /// General power `self^exp` differentiating both base and exponent.
    #[inline]
    pub fn powf(self, exp: Self) -> Self {
        if exp.tangents.iter().all(|&t| t == F::ZERO) {
            return self.powf_real(exp.value);
        }

        let val = self.value.powf(exp.value);
        let d_base = if exp.value == F::ZERO {
            F::ZERO
        } else {
            exp.value * self.value.powf(exp.value - F::ONE)
        };
        let d_exp = val * self.value.ln();
        let mut tangents = [F::ZERO; W];

        for k in 0..W {
            tangents[k] = d_base.mul_add(self.tangents[k], d_exp * exp.tangents[k]);
        }

        Self::new(val, tangents)
    }

    /// Euclidean hypotenuse `sqrt(self^2 + other^2)` without intermediate overflow.
    #[inline]
    pub fn hypot(self, other: Self) -> Self {
        let h = self.value.hypot(other.value);

        if h == F::ZERO {
            return Self::constant(F::ZERO);
        }

        let inv_h = F::ONE / h;
        let d_a = self.value * inv_h;
        let d_b = other.value * inv_h;
        let mut tangents = [F::ZERO; W];

        for k in 0..W {
            tangents[k] = d_a.mul_add(self.tangents[k], d_b * other.tangents[k]);
        }

        Self::new(h, tangents)
    }

    /// Error function `erf(self)`.
    #[inline]
    pub fn erf(self) -> Self {
        let val = broomstick_core::special::erf(self.value);
        let deriv = F::FRAC_2_SQRT_PI * (-(self.value * self.value)).exp();

        self.chain(val, deriv)
    }

    /// Complementary error function `erfc(self)`.
    #[inline]
    pub fn erfc(self) -> Self {
        let val = broomstick_core::special::erfc(self.value);
        let deriv = -F::FRAC_2_SQRT_PI * (-(self.value * self.value)).exp();

        self.chain(val, deriv)
    }
}

impl_elementary_forward!([F: Float, const W: usize] for DualBatch<F, W> => DualBatch);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Dual;

    #[test]
    fn dual_batch_matches_scalar_dual_across_all_elementary_ops() {
        let xs = [0.65_f64, 1.35, -0.45, 0.25];
        let ys = [1.2_f64, 0.85, 0.75, 1.4];

        let mut xb = DualBatch::<f64, 8>::constant(0.65);
        let mut yb = DualBatch::<f64, 8>::constant(1.2);

        for k in 0..8 {
            xb.tangents[k] = 0.25 * (k as f64 + 1.0) - 1.1;
            yb.tangents[k] = -0.15 * (k as f64) + 0.7;
        }

        let eval_batch = |a: DualBatch<f64, 8>, b: DualBatch<f64, 8>| {
            let p = a * b + (a / b).sin() - (b * b + 1.0).sqrt();
            let q = (a.exp() + b.ln()).tanh() + a.mul_add(b, a.atan2(b));
            let r = (a + 2.0).powf(b) + a.hypot(b) + a.erf() - b.erfc();
            p + q + r
        };

        let eval_scalar = |a: Dual<f64>, b: Dual<f64>| {
            let p = a * b + (a / b).sin() - (b * b + 1.0).sqrt();
            let q = (a.exp() + b.ln()).tanh() + a.mul_add(b, a.atan2(b));
            let r = (a + 2.0).powf(b) + a.hypot(b) + a.erf() - b.erfc();
            p + q + r
        };

        let rb = eval_batch(xb, yb);

        for k in 0..8 {
            let rs = eval_scalar(
                Dual::new(xb.value, xb.tangents[k]),
                Dual::new(yb.value, yb.tangents[k]),
            );

            assert!((rb.value - rs.value).abs() < 1e-13);
            assert!(
                (rb.tangents[k] - rs.tangent).abs() <= 1e-12 * rs.tangent.abs().max(1.0),
                "lane {k}: got {}, expected {}",
                rb.tangents[k],
                rs.tangent
            );
        }

        // Verify unary functions on distinct domains (asin/acos/atanh in (-1, 1), acosh > 1).
        let _ = (xs, ys);
        let u = DualBatch::<f64, 4>::new(0.4, [1.0, -2.0, 0.5, 3.0]);
        let v = DualBatch::<f64, 4>::new(2.2, [-1.0, 0.5, 2.0, -0.25]);
        let ub = u.asin() + u.acos() + u.atan() + u.atanh() + u.exp2() + u.exp_m1() + u.ln_1p();
        let vb = v.acosh() + v.asinh() + v.sinh() + v.cosh() + v.cbrt() + v.recip() + v.powi(3);

        for k in 0..4 {
            let us = Dual::new(u.value, u.tangents[k]);
            let vs = Dual::new(v.value, v.tangents[k]);
            let er_u = us.asin()
                + us.acos()
                + us.atan()
                + us.atanh()
                + us.exp2()
                + us.exp_m1()
                + us.ln_1p();
            let er_v = vs.acosh()
                + vs.asinh()
                + vs.sinh()
                + vs.cosh()
                + vs.cbrt()
                + vs.recip()
                + vs.powi(3);

            assert!((ub.value - er_u.value).abs() < 1e-13);
            assert!((ub.tangents[k] - er_u.tangent).abs() < 1e-12);
            assert!((vb.value - er_v.value).abs() < 1e-13);
            assert!((vb.tangents[k] - er_v.tangent).abs() < 1e-12);
        }
    }
}

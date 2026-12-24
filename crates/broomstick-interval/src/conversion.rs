//! Directed operations on binary endpoints for certified conversions.
//!
//! Use [`crate::Interval`] for interval arithmetic. These operations are for
//! adapters that need to round each intermediate in a specific direction,
//! including when the processor flushes floating-point subnormals to zero.
//!
//! ```
#![cfg_attr(
    any(doc, doctest),
    doc = "use broomstick_interval::{EnclosureError, Interval, conversion::{Endpoint, Rounding}};"
)]
#![cfg_attr(
    not(any(doc, doctest)),
    doc = "use broomstick::interval::{EnclosureError, Interval, conversion::{Endpoint, Rounding}};"
)]
//!
//! fn main() -> Result<(), EnclosureError> {
//!     let tenth = |direction| Endpoint::<f64>::from_ratio(1, 10, 0, false, direction);
//!     let enclosure = Interval::from_endpoints(Some((tenth(Rounding::Down)?, tenth(Rounding::Up)?)))?;
//!     assert_eq!(enclosure, Interval::parse_bounds("0.1", "0.1")?);
//!     Ok(())
//! }
//! ```

use std::cmp::Ordering;

use crate::{EnclosureError, EnclosureScalar, kernel as k};

pub use k::Endpoint;

/// Direction in which an inexact result is rounded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rounding {
    /// Toward negative infinity.
    Down,
    /// Toward positive infinity.
    Up,
}

impl<F: EnclosureScalar> Endpoint<F> {
    /// Positive zero.
    pub const ZERO: Self = Self::ZERO_BOUNDS.1;

    /// True for either sign of zero.
    pub fn is_zero(self) -> bool {
        k::is_zero(self)
    }

    /// True for finite values, including subnormals.
    pub fn is_finite(self) -> bool {
        k::is_finite(self)
    }

    /// True when the sign bit is set.
    pub fn is_sign_negative(self) -> bool {
        k::negative(self)
    }

    /// Absolute value without a floating-point operation.
    pub fn abs(self) -> Self {
        Self::from_bits(self.to_bits() & !F::SIGN_BITS)
    }

    /// Larger endpoint. Returns the other argument if one is NaN.
    pub fn max(self, rhs: Self) -> Self {
        if k::is_nan(self) {
            rhs
        } else if k::is_nan(rhs) {
            self
        } else {
            k::max(self, rhs)
        }
    }

    /// Returns `(n, power)` with `abs(self) = n * 2^power`, or `None` for nonfinite values.
    pub fn binary_parts(self) -> Option<(u128, i32)> {
        self.is_finite().then(|| k::decode(self))
    }

    /// Round the signed magnitude `n / d * 2^power`. A set sign bit means
    /// negative. The calculation uses fixed-size integers when the denominator
    /// leaves enough bits for a full significand, otherwise exact rationals.
    ///
    /// # Errors
    /// Returns [`EnclosureError::DivisionByZero`] for a zero denominator.
    pub fn from_ratio(
        n: u128,
        d: u128,
        power: i32,
        negative: bool,
        direction: Rounding,
    ) -> Result<Self, EnclosureError> {
        if d == 0 {
            return Err(EnclosureError::DivisionByZero);
        }

        let up = direction == Rounding::Up;

        // Beyond these limits every nonzero u128 ratio is already beyond
        // binary64's overflow or underflow threshold.
        let power = power.clamp(-2048, 2048);

        if n == 0 || d.leading_zeros() > F::FRACTION {
            return Ok(k::round_ratio(n, d, power, negative, up));
        }

        let mut exact = k::Rational::new(n.into(), d.into());
        let scale = num_bigint::BigInt::from(1) << power.unsigned_abs() as usize;

        if power >= 0 {
            exact *= scale;
        } else {
            exact /= scale;
        }

        if negative {
            exact = -exact;
        }

        Ok(k::round(&exact, up))
    }

    fn check_operands(self, rhs: Self) -> Result<(), EnclosureError> {
        if k::is_nan(self) || k::is_nan(rhs) {
            return Err(EnclosureError::NaN);
        }

        Ok(())
    }

    /// Directed sum.
    ///
    /// # Errors
    /// Rejects NaN operands and addition of opposite infinities.
    pub fn add_round(self, rhs: Self, direction: Rounding) -> Result<Self, EnclosureError> {
        self.check_operands(rhs)?;

        if !self.is_finite() && !rhs.is_finite() && self != rhs {
            return Err(EnclosureError::Indeterminate);
        }

        Ok(k::add(self, rhs, direction == Rounding::Up))
    }

    /// Directed product. Zero times an unbounded endpoint is zero.
    ///
    /// # Errors
    /// Rejects NaN operands.
    pub fn mul_round(self, rhs: Self, direction: Rounding) -> Result<Self, EnclosureError> {
        self.check_operands(rhs)?;

        Ok(k::multiply(self, rhs, direction == Rounding::Up))
    }

    /// Directed quotient.
    ///
    /// # Errors
    /// Rejects NaN operands, either sign of zero as divisor, and infinity over infinity.
    pub fn div_round(self, rhs: Self, direction: Rounding) -> Result<Self, EnclosureError> {
        self.check_operands(rhs)?;

        if rhs.is_zero() {
            return Err(EnclosureError::DivisionByZero);
        }

        if !self.is_finite() && !rhs.is_finite() {
            return Err(EnclosureError::Indeterminate);
        }

        Ok(k::divide(self, rhs, direction == Rounding::Up))
    }
}

impl<F: EnclosureScalar> std::ops::Neg for Endpoint<F> {
    type Output = Self;

    fn neg(self) -> Self {
        k::negate(self)
    }
}

impl<F: EnclosureScalar> PartialEq for Endpoint<F> {
    fn eq(&self, rhs: &Self) -> bool {
        self.partial_cmp(rhs) == Some(Ordering::Equal)
    }
}

impl<F: EnclosureScalar> PartialOrd for Endpoint<F> {
    fn partial_cmp(&self, rhs: &Self) -> Option<Ordering> {
        (!k::is_nan(*self) && !k::is_nan(*rhs)).then(|| k::cmp(*self, *rhs))
    }
}

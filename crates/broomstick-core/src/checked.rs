//! Range-checked scaling for real and complex values.

use crate::{Arithmetic, Float, Magnitude, One, Scaled, Zero};

/// What to do when a finite product or quotient becomes tiny.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Underflow {
    /// Permit subnormal results and rounding to zero.
    Allow,
    /// Reject a nonzero component that rounded to zero.
    RejectZero,
    /// Also reject a subnormal whose relative error exceeds two machine epsilons.
    CheckPrecision,
}

/// Failure to represent a scaled value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum RangeError {
    /// A supplied operand was infinite or NaN.
    #[error("non-finite operand")]
    NonFinite,
    /// The divisor was zero, including negative zero.
    #[error("division by zero")]
    DivisionByZero,
    /// Finite inputs produced a non-finite result.
    #[error("result exceeds the finite floating-point range")]
    Overflow,
    /// A nonzero component was lost entirely.
    #[error("a nonzero component rounded to zero")]
    Underflow,
    /// A subnormal result exceeded the allowed relative error.
    #[error("subnormal component lost too much precision")]
    PrecisionLoss,
    /// A perturbation was zero or too small to change the value.
    #[error("perturbation leaves the value unchanged")]
    Unchanged,
}

/// Multiply by a real factor.
///
/// # Errors
///
/// Rejects nonfinite operands, overflow and any underflow excluded by `policy`.
#[inline]
pub fn mul<T: Arithmetic>(value: T, factor: T::Real, policy: Underflow) -> Result<T, RangeError> {
    checked_scale(value, factor, T::Real::ONE, policy, || value.scale(factor))
}

/// Divide by a real divisor.
///
/// # Errors
///
/// Rejects a zero divisor, nonfinite operands, overflow and underflow excluded by `policy`.
#[inline]
pub fn div<T: Arithmetic>(value: T, divisor: T::Real, policy: Underflow) -> Result<T, RangeError> {
    checked_scale(value, T::Real::ONE, divisor, policy, || {
        value / T::from_real(divisor)
    })
}

/// Compute `value * factor / divisor` without requiring a representable ratio.
///
/// # Errors
///
/// Rejects a zero divisor, nonfinite operands, overflow and underflow excluded by `policy`.
#[inline]
pub fn rescale<T: Arithmetic>(
    value: T,
    factor: T::Real,
    divisor: T::Real,
    policy: Underflow,
) -> Result<T, RangeError> {
    checked_scale(value, factor, divisor, policy, || {
        let ratio = factor / divisor;

        // At MAX even a single rounding of the ratio can change a boundary
        // result. Preserve exact cancellation against the divisor in that case.
        if ratio.is_normal() && factor.abs() != T::Real::MAX {
            let direct = value.scale(ratio);

            if direct.is_finite() {
                return direct;
            }
        }

        // A rounded-up ratio can tip a representable product over MAX.
        value.scale_ratio(factor, divisor)
    })
}

#[inline]
fn checked_scale<T: Arithmetic>(
    value: T,
    factor: T::Real,
    divisor: T::Real,
    policy: Underflow,
    compute: impl FnOnce() -> T,
) -> Result<T, RangeError> {
    if !value.is_finite() || !factor.is_finite() || !divisor.is_finite() {
        return Err(RangeError::NonFinite);
    }

    if divisor == T::Real::ZERO {
        return Err(RangeError::DivisionByZero);
    }

    let result = compute();
    if !result.is_finite() {
        return Err(RangeError::Overflow);
    }

    if policy != Underflow::Allow && factor != T::Real::ZERO {
        for (before, after) in [(value.real(), result.real()), (value.imag(), result.imag())] {
            if before != T::Real::ZERO && after.abs() < T::Real::MIN_POSITIVE {
                if after == T::Real::ZERO {
                    return Err(RangeError::Underflow);
                }

                if policy == Underflow::CheckPrecision {
                    check_subnormal(
                        Scaled::new(after).product(Scaled::new(divisor)),
                        Scaled::new(before).product(Scaled::new(factor)),
                        2.,
                    )?;
                }
            }
        }
    }

    Ok(result)
}

fn check_subnormal<R: Float>(
    actual: Scaled<R>,
    expected: Scaled<R>,
    tolerance: f64,
) -> Result<(), RangeError> {
    if actual.is_zero() {
        return if expected.is_zero() {
            Ok(())
        } else {
            Err(RangeError::Underflow)
        };
    }

    let error = (actual.ratio(expected) - R::ONE).abs();

    if !error.is_finite() || error > R::from_f64(tolerance) * R::EPSILON {
        return Err(RangeError::PrecisionLoss);
    }

    Ok(())
}

/// Check a computed field quotient for range loss in each component.
/// The caller supplies the result of its own division kernel. Only tiny
/// components need a reverse calculation with separate exponents.
///
/// # Errors
///
/// Rejects nonfinite inputs, a zero divisor, overflow or excessive error in a tiny component.
#[inline]
pub fn validate_quotient<T: Arithmetic>(value: T, divisor: T, result: T) -> Result<T, RangeError> {
    if !value.is_finite() || !divisor.is_finite() {
        return Err(RangeError::NonFinite);
    }

    if divisor == T::ZERO {
        return Err(RangeError::DivisionByZero);
    }

    if !result.is_finite() {
        return Err(RangeError::Overflow);
    }

    let zero = T::Real::ZERO;
    let (a, b) = (value.real(), value.imag());
    let (c, d) = (divisor.real(), divisor.imag());

    // Only check the affected component. In particular a nonzero real part
    // must not mask a lost imaginary part (or vice versa).
    for (q, u, v) in [(result.real(), a, b), (result.imag(), b, -a)] {
        if q.abs() >= T::Real::MIN_POSITIVE
            || ((u == zero || c == zero) && (v == zero || d == zero))
        {
            continue;
        }

        // Compare q * |divisor|² to one component of value * conj(divisor)
        // with separate exponents so the check itself cannot underflow.
        // The products can nearly cancel. Retain their low words before
        // rounding to the component precision, even when q itself is zero.
        let (fraction, exponent) =
            crate::scaled::product_sum(u.to_f64(), c.to_f64(), v.to_f64(), d.to_f64());
        let expected = Scaled::normalized(T::Real::from_f64(fraction), exponent);

        let c = Scaled::new(c);
        let d = Scaled::new(d);
        let actual = Scaled::new(q).product(c.product(c).plus(d.product(d)));
        check_subnormal(actual, expected, 4.)?;
    }

    Ok(result)
}

/// Adjacent floating-point value in the direction of a target.
/// Equal arguments return the target including its zero sign.
#[must_use]
pub fn next_toward<F: Float>(x: F, target: F) -> F {
    if x.is_nan() || target.is_nan() {
        x + target
    } else if target > x {
        x.next_float()
    } else if target < x {
        x.previous_float()
    } else {
        target
    }
}

/// Try a nonzero finite perturbation, rejecting steps lost to rounding.
///
/// # Errors
///
/// Rejects nonfinite inputs, overflow and steps too small to change the value.
pub fn perturb<F: Float>(x: F, step: F) -> Result<F, RangeError> {
    if !x.is_finite() || !step.is_finite() {
        return Err(RangeError::NonFinite);
    }

    let y = x + step;

    if !y.is_finite() {
        Err(RangeError::Overflow)
    } else if y == x {
        Err(RangeError::Unchanged)
    } else {
        Ok(y)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_inputs_are_rejected_before_computation() {
        for divisor in [-0.0_f64, 0.0] {
            let result = checked_scale(1., 1., divisor, Underflow::Allow, || {
                panic!("invalid division")
            });
            assert_eq!(result, Err(RangeError::DivisionByZero));
            assert_eq!(
                validate_quotient(1., divisor, f64::INFINITY),
                Err(RangeError::DivisionByZero)
            );
        }

        assert_eq!(
            rescale(1., f64::INFINITY, 0., Underflow::Allow),
            Err(RangeError::NonFinite)
        );
        assert_eq!(
            mul(f64::MAX, 2., Underflow::Allow),
            Err(RangeError::Overflow)
        );
    }

    #[test]
    fn scaling_policies() {
        let x = f64::from_bits(1);

        assert_eq!(div(x, 2., Underflow::Allow), Ok(0.));
        assert_eq!(
            div(x, 2., Underflow::RejectZero),
            Err(RangeError::Underflow)
        );
        assert_eq!(div(2. * x, 2., Underflow::CheckPrecision), Ok(x));
        assert_eq!(
            div(3. * x, 2., Underflow::CheckPrecision),
            Err(RangeError::PrecisionLoss)
        );
        assert_eq!(
            rescale(x, f64::MAX, x, Underflow::CheckPrecision),
            Ok(f64::MAX)
        );
        assert_eq!(perturb(1., x), Err(RangeError::Unchanged));
        assert_eq!(next_toward(0., 1.), x);
    }
}

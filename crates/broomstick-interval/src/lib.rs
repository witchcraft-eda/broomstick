#![cfg_attr(not(feature = "std"), no_std)]
#![doc = include_str!("../README.md")]
#![deny(missing_docs)]
#![deny(unsafe_code)]

//! Basic arithmetic works on fixed-size binary endpoints. Decimal parsing,
//! formatting and trigonometric range reduction can allocate for exact arithmetic.
//! Use [`Interval::square`] for a repeated factor whose two occurrences must agree.

#[cfg(feature = "alloc")]
extern crate alloc;

#[cfg(all(test, not(feature = "std")))]
extern crate std;

#[cfg(feature = "alloc")]
pub mod affine;
mod batch;
pub mod conversion;
#[cfg(feature = "exact")]
mod decimal;
#[cfg(feature = "exact")]
mod functions;
#[cfg(feature = "alloc")]
pub mod global_opt;
#[allow(unsafe_code)]
mod hardware;
#[cfg(kani)]
mod kani_proofs;
mod kernel;
#[cfg(feature = "alloc")]
pub mod multi_taylor;
#[cfg(feature = "alloc")]
pub mod ode_flowpipe;
pub mod taylor_model;

use core::fmt::{self, Display};
use core::hash::{Hash, Hasher};
use core::iter::Sum;
use core::ops::{Add, AddAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use kernel as k;

#[cfg(feature = "alloc")]
pub use affine::{AffineApprox, AffineForm, NoiseAllocator, NoiseId};
pub use batch::{
    BatchError, add_into, checked_div_into, dot, dot_view, gemm, mul_into, sub_into, sum,
};
#[cfg(feature = "alloc")]
pub use global_opt::{
    GlobalExtrema, GlobalOptOptions, GlobalOptimum, certified_global_extrema, certified_global_max,
    certified_global_min, certified_global_min_krawczyk,
};
pub use hardware::with_nearest;
pub use kernel::EnclosureScalar;
#[cfg(feature = "alloc")]
pub use multi_taylor::{
    HyperbolicCrossTaylorModel, MultiTaylorModel, TruncationPolicy, hyperbolic_cross_count,
    hyperbolic_cross_index,
};
#[cfg(feature = "alloc")]
pub use ode_flowpipe::{
    FlowCoeff, FlowJet, FlowpipeOptions, FlowpipeResult, FlowpipeSegment, OdeVectorField,
    PreconditionedFlowpipeOptions, PreconditioningMode, integrate_flowpipe,
    integrate_flowpipe_preconditioned, integrate_flowpipe_qr, shrink_wrap_models,
};
pub use taylor_model::TaylorModel;

/// Errors in construction or arithmetic on closed intervals.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum EnclosureError {
    /// A binary endpoint was NaN.
    #[error("NaN cannot be an enclosure endpoint")]
    NaN,
    /// The lower endpoint exceeded the upper endpoint.
    #[error("enclosure bounds are reversed")]
    ReversedBounds,
    /// An infinite singleton cannot represent a real point.
    #[error("infinity cannot represent a real point")]
    InfinitePoint,
    /// The requested operation requires a nonempty interval.
    #[error("an empty enclosure has no possible values")]
    Empty,
    /// A divisor contains zero.
    #[error("divisor contains zero")]
    DivisionByZero,
    /// Part of the interval lies outside the function domain.
    #[error("nonempty enclosure extends outside the function domain")]
    OutsideDomain,
    /// An endpoint operation would add opposite infinities or divide two infinities.
    #[error("indeterminate arithmetic on infinite endpoints")]
    Indeterminate,
    /// A decimal was malformed or exceeded the parsing limits.
    #[error("invalid decimal or decimal resource limit exceeded")]
    InvalidDecimal,
}

/// Alias for [`EnclosureError`], matching the uniform `broomstick::<module>::Error` convention.
pub type Error = EnclosureError;

/// Closed real interval. Infinities denote unbounded directions.
/// The empty interval propagates through arithmetic. Repeated occurrences
/// of the same interval are independent, except in [Interval::square].
#[derive(Clone, Copy, Debug)]
#[must_use]
pub struct Interval<F: EnclosureScalar> {
    bounds: StoredBounds<F>,
}

type StoredBounds<F> = Option<(k::Endpoint<F>, k::Endpoint<F>)>;

impl<F: EnclosureScalar> PartialEq for Interval<F> {
    fn eq(&self, other: &Self) -> bool {
        match (self.bounds, other.bounds) {
            (None, None) => true,
            (Some((a, b)), Some((c, d))) => k::cmp(a, c).is_eq() && k::cmp(b, d).is_eq(),
            _ => false,
        }
    }
}

impl<F: EnclosureScalar> Eq for Interval<F> {}

impl<F: EnclosureScalar> Hash for Interval<F> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        match self.bounds {
            None => 0u8.hash(state),
            Some((a, b)) => {
                1u8.hash(state);
                let norm = |e: k::Endpoint<F>| if k::is_zero(e) { 0u64 } else { e.to_bits() };
                norm(a).hash(state);
                norm(b).hash(state);
            }
        }
    }
}

/// Result of extended interval division, which may produce zero, one, or two
/// disjoint enclosing intervals when the divisor contains zero.
#[derive(Clone, Copy, Debug)]
pub enum Split<F: EnclosureScalar> {
    /// No real quotient exists (empty operand or nonzero divided by `[0, 0]`).
    Empty,
    /// A single enclosing interval.
    One(Interval<F>),
    /// Two disjoint enclosing intervals `(lower, upper)`.
    Two(Interval<F>, Interval<F>),
}

impl<F: EnclosureScalar> PartialEq for Split<F> {
    fn eq(&self, other: &Self) -> bool {
        match (*self, *other) {
            (Self::Empty, Self::Empty) => true,
            (Self::One(a), Self::One(b)) => a == b,
            (Self::Two(a1, a2), Self::Two(b1, b2)) => a1 == b1 && a2 == b2,
            _ => false,
        }
    }
}

impl<F: EnclosureScalar> Eq for Split<F> {}

impl<F: EnclosureScalar> Hash for Split<F> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        core::mem::discriminant(self).hash(state);

        match self {
            Self::Empty => {}
            Self::One(a) => a.hash(state),
            Self::Two(a, b) => {
                a.hash(state);
                b.hash(state);
            }
        }
    }
}

impl<F: EnclosureScalar> Interval<F> {
    /// Singleton containing zero.
    pub const ZERO: Self = Self {
        bounds: Some(k::Endpoint::<F>::ZERO_BOUNDS),
    };

    /// Singleton containing one.
    pub const ONE: Self = Self {
        bounds: Some(k::Endpoint::<F>::ONE_BOUNDS),
    };

    /// Access integer encodings for certified conversions.
    /// Empty intervals return `None`.
    pub fn endpoints(self) -> Option<(conversion::Endpoint<F>, conversion::Endpoint<F>)> {
        self.bounds
    }

    fn raw(bounds: StoredBounds<F>) -> Self {
        let bounds = bounds.map(|(lo, hi)| {
            (
                if k::is_zero(lo) {
                    k::Endpoint::from_bits(F::SIGN_BITS)
                } else {
                    lo
                },
                if k::is_zero(hi) { k::zero() } else { hi },
            )
        });

        Self { bounds }
    }

    /// Set containing no real numbers.
    pub fn empty() -> Self {
        Self::raw(None)
    }

    /// Set of all real numbers.
    pub fn entire() -> Self {
        Self::raw(Some((k::infinity(true), k::infinity(false))))
    }

    /// Construct from ordered binary endpoints.
    ///
    /// # Errors
    ///
    /// Rejects NaN, reversed bounds and singleton infinities.
    pub fn from_bounds(lower: F, upper: F) -> Result<Self, EnclosureError> {
        let (lo, hi) = (
            k::Endpoint::from_float(lower),
            k::Endpoint::from_float(upper),
        );

        Self::from_endpoints(Some((lo, hi)))
    }

    /// Validate certified endpoints, mapping `None` to the empty interval.
    ///
    /// # Errors
    ///
    /// Rejects NaN, reversed bounds and singleton infinities.
    pub fn from_endpoints(
        bounds: Option<(conversion::Endpoint<F>, conversion::Endpoint<F>)>,
    ) -> Result<Self, EnclosureError> {
        let Some((lo, hi)) = bounds else {
            return Ok(Self::empty());
        };

        if k::is_nan(lo) || k::is_nan(hi) {
            return Err(EnclosureError::NaN);
        }

        if k::cmp(lo, hi).is_gt() {
            return Err(EnclosureError::ReversedBounds);
        }

        if k::cmp(lo, k::infinity(false)).is_eq() || k::cmp(hi, k::infinity(true)).is_eq() {
            return Err(EnclosureError::InfinitePoint);
        }

        Ok(Self::raw(Some((lo, hi))))
    }

    /// Construct a singleton from a finite stored value.
    ///
    /// # Errors
    ///
    /// Rejects NaN and infinity.
    pub fn point(value: F) -> Result<Self, EnclosureError> {
        Self::from_bounds(value, value)
    }

    /// Whether the set contains no values.
    pub fn is_empty(self) -> bool {
        self.bounds.is_none()
    }

    /// Whether both endpoints exist and are finite.
    pub fn is_bounded(self) -> bool {
        self.bounds
            .is_some_and(|(a, b)| k::is_finite(a) && k::is_finite(b))
    }

    /// Reject an empty set.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::Empty`] for the empty interval.
    pub fn require_nonempty(self) -> Result<Self, EnclosureError> {
        if self.is_empty() {
            Err(EnclosureError::Empty)
        } else {
            Ok(self)
        }
    }

    /// Endpoints, with infinities indicating rays. Empty sets return `None`.
    /// For outward-rounded decimal output, use [`Self::decimal_bounds`].
    pub fn bounds(self) -> Option<(F, F)> {
        self.bounds.map(|(a, b)| (a.to_float(), b.to_float()))
    }

    /// Lower endpoint if present.
    pub fn lower(self) -> Option<F> {
        self.bounds.map(|(a, _)| a.to_float())
    }

    /// Upper endpoint if present.
    pub fn upper(self) -> Option<F> {
        self.bounds.map(|(_, b)| b.to_float())
    }

    /// Only finite real values can belong to the represented set.
    pub fn contains(self, value: F) -> bool {
        let x = k::Endpoint::from_float(value);

        k::is_finite(x)
            && self
                .bounds
                .is_some_and(|(lo, hi)| k::cmp(lo, x).is_le() && k::cmp(x, hi).is_le())
    }

    /// Whether zero belongs to the represented set.
    pub fn contains_zero(self) -> bool {
        self.bounds
            .is_some_and(|(lo, hi)| k::cmp(lo, k::zero()).is_le() && k::cmp(hi, k::zero()).is_ge())
    }

    /// Split a bounded interval at its [`midpoint`](Self::midpoint) into two
    /// strictly narrower sub-intervals `(lower_half, upper_half)` whose hull
    /// equals `self`.
    ///
    /// Returns `None` for empty, unbounded, point, or adjacent-float intervals
    /// where no strictly interior representable midpoint exists.
    pub fn bisect(self) -> Option<(Self, Self)> {
        let (lo, hi) = self.bounds?;

        if !k::is_finite(lo) || !k::is_finite(hi) || !k::cmp(lo, hi).is_lt() {
            return None;
        }

        let mid = k::midpoint(lo, hi);

        if !k::cmp(lo, mid).is_lt() || !k::cmp(mid, hi).is_lt() {
            return None;
        }

        Some((Self::raw(Some((lo, mid))), Self::raw(Some((mid, hi)))))
    }

    /// Compare the represented sets, including any outward rounding.
    /// Empty is a subset of every set, including itself.
    pub fn is_subset_of(self, other: Self) -> bool {
        match (self.bounds, other.bounds) {
            (None, _) => true,
            (Some(_), None) => false,
            (Some((a, b)), Some((c, d))) => k::cmp(c, a).is_le() && k::cmp(b, d).is_le(),
        }
    }

    /// Whether the intersection is nonempty.
    pub fn overlaps(self, other: Self) -> bool {
        !self.intersection(other).is_empty()
    }

    /// Set of points common to both intervals.
    pub fn intersection(self, other: Self) -> Self {
        match (self.bounds, other.bounds) {
            (Some((a, b)), Some((c, d))) => {
                let (lo, hi) = (k::max(a, c), k::min(b, d));
                Self::raw(k::cmp(lo, hi).is_le().then_some((lo, hi)))
            }
            _ => Self::empty(),
        }
    }

    /// Smallest enclosure containing both sets. Empty is the identity.
    pub fn hull(self, other: Self) -> Self {
        match (self.bounds, other.bounds) {
            (None, _) => other,
            (_, None) => self,
            (Some((a, b)), Some((c, d))) => Self::raw(Some((k::min(a, c), k::max(b, d)))),
        }
    }

    /// An explicit approximation rounded downward from the exact midpoint.
    /// Uses allocation-free integer arithmetic. Unavailable for empty or
    /// unbounded sets; no implicit conversion exists.
    pub fn midpoint(self) -> Option<F> {
        self.bounds
            .filter(|(a, b)| k::is_finite(*a) && k::is_finite(*b))
            .map(|(a, b)| k::midpoint(a, b).to_float())
    }

    /// Upward-rounded width. Empty intervals have no width.
    pub fn width(self) -> Option<F> {
        self.bounds
            .map(|(a, b)| k::add(b, k::negate(a), true).to_float())
    }

    /// Upward-rounded radius `(upper - lower) / 2` without overflowing `upper - lower`.
    /// Empty intervals return `None`; unbounded intervals return `+inf`.
    pub fn radius(self) -> Option<F> {
        self.bounds.map(|(a, b)| k::radius(a, b).to_float())
    }

    /// Smallest absolute value attained in the interval (`min {|x| : x ∈ self}`).
    /// Returns `None` if empty.
    pub fn mignitude(self) -> Option<F> {
        self.bounds.map(|(a, b)| {
            if k::cmp(a, k::zero()).is_le() && k::cmp(b, k::zero()).is_ge() {
                k::zero()
            } else {
                k::min(k::abs_bits(a), k::abs_bits(b))
            }
            .to_float()
        })
    }

    /// Largest absolute value attained in the interval (`max {|x| : x ∈ self}`).
    /// Returns `None` if empty.
    pub fn magnitude(self) -> Option<F> {
        self.bounds
            .map(|(a, b)| k::max(k::abs_bits(a), k::abs_bits(b)).to_float())
    }

    /// Enclosure of `|x|` for `x ∈ self`.
    pub fn abs(self) -> Self {
        Self::raw(self.bounds.map(|(a, b)| {
            let hi = k::max(k::abs_bits(a), k::abs_bits(b));
            let lo = if k::cmp(a, k::zero()).is_le() && k::cmp(b, k::zero()).is_ge() {
                k::zero()
            } else {
                k::min(k::abs_bits(a), k::abs_bits(b))
            };

            (lo, hi)
        }))
    }

    /// Enclosure of `min(x, y)` for `x ∈ self, y ∈ other`.
    pub fn min(self, other: Self) -> Self {
        Self::raw(
            self.bounds
                .zip(other.bounds)
                .map(|((a, b), (c, d))| (k::min(a, c), k::min(b, d))),
        )
    }

    /// Enclosure of `max(x, y)` for `x ∈ self, y ∈ other`.
    pub fn max(self, other: Self) -> Self {
        Self::raw(
            self.bounds
                .zip(other.bounds)
                .map(|((a, b), (c, d))| (k::max(a, c), k::max(b, d))),
        )
    }

    /// Enclosure of `self * factor + addend`.
    pub fn mul_add(self, factor: Self, addend: Self) -> Self {
        (self * factor) + addend
    }

    /// Multiplicative inverse `1 / self`. Rejects a nonempty interval containing zero.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::DivisionByZero`] when `self` is nonempty and contains zero.
    pub fn recip(self) -> Result<Self, EnclosureError> {
        Self::ONE.checked_div(self)
    }

    /// Divide by an interval excluding zero. Empty operands propagate first.
    ///
    /// # Errors
    ///
    /// If both operands are nonempty, rejects a divisor containing zero.
    pub fn checked_div(self, rhs: Self) -> Result<Self, EnclosureError> {
        let (Some(a), Some(b)) = (self.bounds, rhs.bounds) else {
            return Ok(Self::empty());
        };

        if k::cmp(b.0, k::zero()).is_le() && k::cmp(b.1, k::zero()).is_ge() {
            return Err(EnclosureError::DivisionByZero);
        }

        Ok(Self::raw(Some(corners(a, b, k::divide))))
    }

    /// Extended IEEE 1788 interval division returning 0, 1, or 2 disjoint intervals.
    ///
    /// Enables Interval Newton steps when the derivative enclosure straddles zero.
    pub fn div_split(self, rhs: Self) -> Split<F> {
        let (Some((a_lo, a_hi)), Some((b_lo, b_hi))) = (self.bounds, rhs.bounds) else {
            return Split::Empty;
        };

        let zero = k::zero();
        let b_contains_zero = k::cmp(b_lo, zero).is_le() && k::cmp(b_hi, zero).is_ge();

        if !b_contains_zero {
            return Split::One(Self::raw(Some(corners(
                (a_lo, a_hi),
                (b_lo, b_hi),
                k::divide,
            ))));
        }

        let a_contains_zero = k::cmp(a_lo, zero).is_le() && k::cmp(a_hi, zero).is_ge();

        if a_contains_zero {
            return Split::One(Self::entire());
        }

        let b_is_zero = k::is_zero(b_lo) && k::is_zero(b_hi);

        if b_is_zero {
            return Split::Empty;
        }

        let neg_inf = k::infinity(true);
        let pos_inf = k::infinity(false);
        let a_pos = k::cmp(a_lo, zero).is_gt();

        let (left_upper, right_lower) = if a_pos {
            (
                (!k::is_zero(b_lo)).then(|| k::divide(a_lo, b_lo, true)),
                (!k::is_zero(b_hi)).then(|| k::divide(a_lo, b_hi, false)),
            )
        } else {
            (
                (!k::is_zero(b_hi)).then(|| k::divide(a_hi, b_hi, true)),
                (!k::is_zero(b_lo)).then(|| k::divide(a_hi, b_lo, false)),
            )
        };

        match (left_upper, right_lower) {
            (Some(lu), Some(rl)) => {
                if k::cmp(lu, rl).is_ge() {
                    Split::One(Self::entire())
                } else {
                    Split::Two(
                        Self::raw(Some((neg_inf, lu))),
                        Self::raw(Some((rl, pos_inf))),
                    )
                }
            }
            (Some(lu), None) => Split::One(Self::raw(Some((neg_inf, lu)))),
            (None, Some(rl)) => Split::One(Self::raw(Some((rl, pos_inf)))),
            (None, None) => Split::Empty,
        }
    }

    /// Integer power `self^exp`.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::DivisionByZero`] for negative `exp` when a nonempty
    /// interval contains zero.
    pub fn powi(self, exp: i32) -> Result<Self, EnclosureError> {
        let Some((a, b)) = self.bounds else {
            return Ok(Self::empty());
        };

        if exp == 0 {
            return Ok(Self::ONE);
        }

        if exp == 1 {
            return Ok(self);
        }

        let n = exp.unsigned_abs();
        let positive_power = if n.is_multiple_of(2) {
            let hi = k::pow_u32(k::max(k::abs_bits(a), k::abs_bits(b)), n, true);
            let lo = if k::cmp(a, k::zero()).is_le() && k::cmp(b, k::zero()).is_ge() {
                k::zero()
            } else {
                k::pow_u32(k::min(k::abs_bits(a), k::abs_bits(b)), n, false)
            };

            Self::raw(Some((lo, hi)))
        } else {
            Self::raw(Some((k::pow_u32(a, n, false), k::pow_u32(b, n, true))))
        };

        if exp > 0 {
            Ok(positive_power)
        } else {
            if k::cmp(a, k::zero()).is_le() && k::cmp(b, k::zero()).is_ge() {
                return Err(EnclosureError::DivisionByZero);
            }

            Self::ONE.checked_div(positive_power)
        }
    }

    /// Square the represented set, preserving a zero minimum across zero.
    pub fn square(self) -> Self {
        Self::raw(self.bounds.map(|(a, b)| {
            let upper = k::max(k::multiply(a, a, true), k::multiply(b, b, true));
            let lower = if k::cmp(a, k::zero()).is_le() && k::cmp(b, k::zero()).is_ge() {
                k::zero()
            } else {
                k::min(k::multiply(a, a, false), k::multiply(b, b, false))
            };

            (lower, upper)
        }))
    }

    /// Square root. Any negative portion of the domain is an error.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::OutsideDomain`] if any part is negative.
    pub fn sqrt(self) -> Result<Self, EnclosureError> {
        let Some((a, b)) = self.bounds else {
            return Ok(Self::empty());
        };

        if k::cmp(a, k::zero()).is_lt() {
            return Err(EnclosureError::OutsideDomain);
        }

        Ok(Self::raw(Some((k::sqrt(a, false), k::sqrt(b, true)))))
    }

    /// Enclosure of `sqrt(x^2 + y^2)` without intermediate overflow or underflow.
    pub fn hypot(self, other: Self) -> Self {
        let (Some((al, ah)), Some((bl, bh))) = (self.abs().bounds, other.abs().bounds) else {
            return Self::empty();
        };

        Self::raw(Some((
            k::hypot_point(al, bl, false),
            k::hypot_point(ah, bh, true),
        )))
    }

    /// Sine of an interval in radians.
    #[cfg(feature = "exact")]
    pub fn sin(self) -> Self {
        Self::raw(functions::trig(self.bounds, false))
    }

    /// Cosine of an interval in radians.
    #[cfg(feature = "exact")]
    pub fn cos(self) -> Self {
        Self::raw(functions::trig(self.bounds, true))
    }

    /// Tangent of an interval in radians.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::OutsideDomain`] if the interval contains a pole `π/2 + kπ` or is unbounded.
    #[cfg(feature = "exact")]
    pub fn tan(self) -> Result<Self, EnclosureError> {
        Ok(Self::raw(functions::tan(self.bounds)?))
    }

    /// Natural exponential `e^x`.
    #[cfg(feature = "exact")]
    pub fn exp(self) -> Self {
        Self::raw(functions::exp(self.bounds))
    }

    /// `e^x - 1`, preserving relative accuracy near zero without cancellation.
    #[cfg(feature = "exact")]
    pub fn exp_m1(self) -> Self {
        Self::raw(functions::exp_m1(self.bounds))
    }

    /// Base-two exponential `2^x`.
    #[cfg(feature = "exact")]
    pub fn exp2(self) -> Self {
        Self::raw(functions::exp2(self.bounds))
    }

    /// Natural logarithm `ln(x)`.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::OutsideDomain`] if any part of a nonempty interval is `<= 0`.
    #[cfg(feature = "exact")]
    pub fn ln(self) -> Result<Self, EnclosureError> {
        Ok(Self::raw(functions::ln(self.bounds)?))
    }

    /// `ln(1 + x)`, preserving relative accuracy near zero without cancellation.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::OutsideDomain`] if any part of a nonempty interval is `<= -1`.
    #[cfg(feature = "exact")]
    pub fn ln_1p(self) -> Result<Self, EnclosureError> {
        Ok(Self::raw(functions::ln_1p(self.bounds)?))
    }

    /// Real cube root `x^(1/3)` across negative, zero, and positive intervals.
    #[cfg(feature = "exact")]
    pub fn cbrt(self) -> Self {
        Self::raw(functions::cbrt(self.bounds))
    }

    /// Base-two logarithm `log2(x)`.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::OutsideDomain`] if any part of a nonempty interval is `<= 0`.
    #[cfg(feature = "exact")]
    pub fn log2(self) -> Result<Self, EnclosureError> {
        Ok(Self::raw(functions::log2(self.bounds)?))
    }

    /// Base-ten logarithm `log10(x)`.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::OutsideDomain`] if any part of a nonempty interval is `<= 0`.
    #[cfg(feature = "exact")]
    pub fn log10(self) -> Result<Self, EnclosureError> {
        Ok(Self::raw(functions::log10(self.bounds)?))
    }

    /// General real power `self^exp` for strictly positive bases (`self > 0`).
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::OutsideDomain`] if `self` is nonempty and contains values `<= 0`.
    #[cfg(feature = "exact")]
    pub fn powf(self, exp: Self) -> Result<Self, EnclosureError> {
        Ok(Self::raw(functions::powf(self.bounds, exp.bounds)?))
    }

    /// Principal inverse sine `asin(x)` in radians.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::OutsideDomain`] if any part of a nonempty interval lies outside `[-1, 1]`.
    #[cfg(feature = "exact")]
    pub fn asin(self) -> Result<Self, EnclosureError> {
        Ok(Self::raw(functions::asin(self.bounds)?))
    }

    /// Principal inverse cosine `acos(x)` in radians.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::OutsideDomain`] if any part of a nonempty interval lies outside `[-1, 1]`.
    #[cfg(feature = "exact")]
    pub fn acos(self) -> Result<Self, EnclosureError> {
        Ok(Self::raw(functions::acos(self.bounds)?))
    }

    /// Principal inverse tangent `atan(x)` in radians.
    #[cfg(feature = "exact")]
    pub fn atan(self) -> Self {
        Self::raw(functions::atan(self.bounds))
    }

    /// Four-quadrant inverse tangent `atan2(self, x)` in radians.
    ///
    /// Returns empty when either operand is empty or both operands are `[0, 0]`.
    /// Boxes crossing the negative real branch cut or containing the origin enclose `[-π, π]`.
    #[cfg(feature = "exact")]
    pub fn atan2(self, x: Self) -> Self {
        Self::raw(functions::atan2(self.bounds, x.bounds))
    }

    /// Hyperbolic sine `sinh(x)`.
    #[cfg(feature = "exact")]
    pub fn sinh(self) -> Self {
        Self::raw(functions::sinh(self.bounds))
    }

    /// Hyperbolic cosine `cosh(x)`.
    #[cfg(feature = "exact")]
    pub fn cosh(self) -> Self {
        Self::raw(functions::cosh(self.bounds))
    }

    /// Hyperbolic tangent `tanh(x)`.
    #[cfg(feature = "exact")]
    pub fn tanh(self) -> Self {
        Self::raw(functions::tanh(self.bounds))
    }

    /// Inverse hyperbolic sine `asinh(x)`.
    #[cfg(feature = "exact")]
    pub fn asinh(self) -> Self {
        Self::raw(functions::asinh(self.bounds))
    }

    /// Inverse hyperbolic cosine `acosh(x)`.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::OutsideDomain`] if any part of a nonempty interval is `< 1`.
    #[cfg(feature = "exact")]
    pub fn acosh(self) -> Result<Self, EnclosureError> {
        Ok(Self::raw(functions::acosh(self.bounds)?))
    }

    /// Inverse hyperbolic tangent `atanh(x)`.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::OutsideDomain`] if any part of a nonempty interval lies outside `(-1, 1)`.
    #[cfg(feature = "exact")]
    pub fn atanh(self) -> Result<Self, EnclosureError> {
        Ok(Self::raw(functions::atanh(self.bounds)?))
    }
}

fn corners<F: k::Binary>(a: (F, F), b: (F, F), op: fn(F, F, bool) -> F) -> (F, F) {
    let pairs = [(a.0, b.0), (a.0, b.1), (a.1, b.0), (a.1, b.1)];
    let lo = pairs
        .map(|(x, y)| op(x, y, false))
        .into_iter()
        .reduce(k::min)
        .unwrap();

    let hi = pairs
        .map(|(x, y)| op(x, y, true))
        .into_iter()
        .reduce(k::max)
        .unwrap();

    (lo, hi)
}

impl<F: EnclosureScalar> Add for Interval<F> {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        Self::raw(
            self.bounds
                .zip(rhs.bounds)
                .map(|((a, b), (c, d))| (k::add(a, c, false), k::add(b, d, true))),
        )
    }
}

impl<F: EnclosureScalar> Sub for Interval<F> {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self::Output {
        Self::raw(self.bounds.zip(rhs.bounds).map(|((a, b), (c, d))| {
            (
                k::add(a, k::negate(d), false),
                k::add(b, k::negate(c), true),
            )
        }))
    }
}

impl<F: EnclosureScalar> Mul for Interval<F> {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self::Output {
        Self::raw(
            self.bounds
                .zip(rhs.bounds)
                .map(|(a, b)| corners(a, b, k::multiply)),
        )
    }
}

impl<F: EnclosureScalar> Neg for Interval<F> {
    type Output = Self;

    fn neg(self) -> Self::Output {
        Self::raw(self.bounds.map(|(a, b)| (k::negate(b), k::negate(a))))
    }
}

impl<F: EnclosureScalar> AddAssign for Interval<F> {
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

impl<F: EnclosureScalar> SubAssign for Interval<F> {
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}

impl<F: EnclosureScalar> MulAssign for Interval<F> {
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

impl<F: EnclosureScalar> Sum for Interval<F> {
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::ZERO, Add::add)
    }
}

impl<'a, F: EnclosureScalar> Sum<&'a Self> for Interval<F> {
    fn sum<I: Iterator<Item = &'a Self>>(iter: I) -> Self {
        iter.copied().sum()
    }
}

impl TryFrom<f32> for Interval<f32> {
    type Error = EnclosureError;

    fn try_from(value: f32) -> Result<Self, Self::Error> {
        Self::point(value)
    }
}

impl TryFrom<f64> for Interval<f64> {
    type Error = EnclosureError;

    fn try_from(value: f64) -> Result<Self, Self::Error> {
        Self::point(value)
    }
}

impl<F: EnclosureScalar> Display for Interval<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.bounds() {
            Some((lo, hi)) => write!(f, "[{lo}, {hi}]"),
            None => f.write_str("empty"),
        }
    }
}

#[cfg(feature = "serde")]
impl<F> serde::Serialize for Interval<F>
where
    F: EnclosureScalar + serde::Serialize,
{
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.bounds().serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de, F> serde::Deserialize<'de> for Interval<F>
where
    F: EnclosureScalar + serde::Deserialize<'de>,
{
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        match Option::<(F, F)>::deserialize(deserializer)? {
            None => Ok(Self::empty()),
            Some((lo, hi)) => Self::from_bounds(lo, hi).map_err(serde::de::Error::custom),
        }
    }
}

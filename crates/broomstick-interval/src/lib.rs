#![doc = include_str!("../README.md")]
#![deny(missing_docs)]
#![deny(unsafe_code)]

//! Basic arithmetic works on fixed-size binary endpoints. Decimal parsing,
//! formatting and trigonometric range reduction can allocate for exact arithmetic.
//! Use [`Interval::square`] for a repeated factor whose two occurrences must agree.

mod batch;
pub mod conversion;
mod decimal;
mod functions;
#[allow(unsafe_code)]
mod hardware;
mod kernel;

use std::ops::{Add, Mul, Neg, Sub};

use kernel as k;

pub use batch::{
    BatchError, add_into, checked_div_into, dot, dot_view, gemm, mul_into, sub_into, sum,
};
pub use kernel::EnclosureScalar;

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

impl<F: EnclosureScalar> Interval<F> {
    /// Singleton containing zero.
    pub const ZERO: Self = Self {
        bounds: Some(k::Endpoint::<F>::ZERO_BOUNDS),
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

    /// Sine of an interval in radians.
    pub fn sin(self) -> Self {
        Self::raw(functions::trig(self.bounds, false))
    }

    /// Cosine of an interval in radians.
    pub fn cos(self) -> Self {
        Self::raw(functions::trig(self.bounds, true))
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

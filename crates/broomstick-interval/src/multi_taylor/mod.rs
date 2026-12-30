//! Certified multivariate Taylor Models (`MultiTaylorModel<F, const D: usize, const ORD: usize>`).
//!
//! Extends [`crate::TaylorModel`] from 1D intervals to $D$-dimensional boxes
//! $\mathbf{B} = \prod_{j=0}^{D-1} [a_j, b_j]$ mapped to normalized coordinates
//! $\mathbf{t} \in [-1, 1]^D$:
//!
//! $$\forall \mathbf{t} \in [-1, 1]^D, \qquad f(\mathbf{m} + \mathbf{r} \odot \mathbf{t}) \in \sum_{|\alpha|_1 \le \mathrm{ORD}} c_\alpha \mathbf{t}^\alpha + I_{\mathrm{rem}}$$
//!
//! Every arithmetic rounding error, truncated polynomial term ($|\alpha|_1 > \mathrm{ORD}$),
//! and multivariate Lagrange composition remainder is enclosed with outward-rounded
//! [`Interval<F>`] arithmetic and swept into `remainder`. This eliminates the
//! multivariate interval dependency problem and enables **rigorous Worst-Case Corner
//! Analysis (WCA)** across correlated parameter boxes (e.g., PVT corners
//! $(V_{DD}, T, \Delta V_{th}, \Delta L)$) without Monte Carlo sampling error.
//!
//! Pure `#![no_std]` (`alloc`-backed) with `#![forbid(unsafe_code)]`.
#![forbid(unsafe_code)]

mod elem;
pub mod hyperbolic;
#[cfg(feature = "serde")]
mod serde_impl;
pub(crate) mod table;
#[cfg(test)]
mod tests;

use alloc::vec;
use alloc::vec::Vec;
use core::ops::{Add, Mul, Neg, Sub};

use crate::hardware::Batch;
use crate::{EnclosureError, EnclosureScalar, Interval, kernel as k};

use elem::int_interval;
pub use hyperbolic::{
    HyperbolicCrossTaylorModel, TruncationPolicy, hyperbolic_cross_count, hyperbolic_cross_index,
};
pub use table::monomial_count;
use table::{
    MonomialTable, monomial_index, scale_by_monomial_unit, scale_unit_even, scale_unit_odd,
    with_interval_buf,
};

/// Split an interval coefficient `iv` into a finite midpoint `c` and a certified
/// residual `delta = iv - point(c)` satisfying `iv ⊆ c + delta`.
#[inline]
fn split_coeff<F: EnclosureScalar>(iv: Interval<F>) -> (F, Interval<F>) {
    if let Some(mid) = iv.midpoint()
        && let Ok(pt) = Interval::point(mid)
    {
        return (mid, iv - pt);
    }

    (Interval::<F>::ZERO.lower().unwrap(), iv)
}

/// Same as [`split_coeff`], using the active hardware upward-rounding [`Batch`].
#[inline]
fn split_coeff_in_batch<F: EnclosureScalar>(batch: &Batch, iv: Interval<F>) -> (F, Interval<F>) {
    if let Some(mid) = iv.midpoint()
        && let Ok(pt) = Interval::point(mid)
    {
        return (mid, batch.sub(iv, pt));
    }

    (Interval::<F>::ZERO.lower().unwrap(), iv)
}

/// Certified multivariate Taylor Model over a $D$-dimensional normalized box
/// $\mathbf{t} \in [-1, 1]^D$ storing a total-degree-`ORD` polynomial
/// $\sum_{|\alpha|_1 \le \mathrm{ORD}} c_\alpha \mathbf{t}^\alpha$ plus an
/// outward-rounded remainder [`Interval<F>`].
///
/// Recommended for small-dimension parameter boxes (`D ∈ 1..=6`, `ORD ∈ 1..=6`).
/// Construct independent coordinate variables via [`Self::variable`] or
/// [`Self::variables`], constants via [`Self::constant`] or [`Self::from_interval`],
/// and extract guaranteed enclosures via [`Self::enclosure`] or
/// [`Self::enclosure_subdivided`].
///
/// Monomial basis tables and packed multiplication schedules are precomputed at
/// compile time for common `(D, ORD)` pairs (all `D <= 8, ORD <= 6`), so
/// [`Self::poly_enclosure`], [`Self::enclosure`], [`Self::eval_point`], and
/// the destination methods [`Self::add_into`], [`Self::sub_into`],
/// [`Self::mul_into`], [`Self::scale_into`], and [`Self::neg_into`] perform
/// zero heap allocations.
#[derive(Clone, Debug)]
#[must_use]
pub struct MultiTaylorModel<F: EnclosureScalar, const D: usize, const ORD: usize> {
    pub(super) coeffs: Vec<F>,
    pub(super) remainder: Interval<F>,
    /// True whenever every non-constant coefficient `coeffs[1..]` is known to be zero,
    /// enabling $O(1)$ point-interval evaluation and $O(T)$ constant scaling.
    pub(super) is_constant: bool,
}

impl<F: EnclosureScalar, const D: usize, const ORD: usize> PartialEq
    for MultiTaylorModel<F, D, ORD>
{
    fn eq(&self, other: &Self) -> bool {
        self.remainder == other.remainder
            && self.coeffs.len() == other.coeffs.len()
            && self.coeffs.iter().zip(&other.coeffs).all(|(&a, &b)| {
                k::cmp(k::Endpoint::from_float(a), k::Endpoint::from_float(b)).is_eq()
            })
    }
}

impl<F: EnclosureScalar, const D: usize, const ORD: usize> Eq for MultiTaylorModel<F, D, ORD> {}

/// Separable quadratic decomposition of a multivariate Taylor Model over `[-1, 1]^D`:
/// `P(t) + I_rem = c0 + sum_j (c1[j] t_j + c2[j] t_j^2) + rest`,
/// where `axis_iv[j]` certifies the 1D range of `c1[j] t_j + c2[j] t_j^2` on `[-1, 1]`,
/// `rest_iv` certifies the range of all cross/higher-order terms plus `remainder`,
/// and `enclosure` is the exact certified [`MultiTaylorModel::enclosure`] computed in the same pass.
pub(crate) struct SeparableQuadratic<F: EnclosureScalar, const D: usize> {
    pub(crate) c0: F,
    pub(crate) c1: [F; D],
    pub(crate) c2: [F; D],
    pub(crate) axis_iv: [Interval<F>; D],
    pub(crate) rest_iv: Interval<F>,
    pub(crate) enclosure: Interval<F>,
}

impl<F: EnclosureScalar, const D: usize, const ORD: usize> MultiTaylorModel<F, D, ORD> {
    #[inline]
    fn zero_scalar() -> F {
        Interval::<F>::ZERO.upper().unwrap()
    }

    #[inline]
    fn term_count() -> usize {
        monomial_count(D, ORD)
    }

    #[inline]
    fn ensure_len(&mut self, count: usize) {
        if self.coeffs.len() != count {
            self.coeffs.resize(count, Self::zero_scalar());
        }
    }

    #[inline]
    fn set_empty(&mut self) {
        let zero = Self::zero_scalar();
        self.coeffs[0] = zero;

        if !self.is_constant {
            self.coeffs[1..].fill(zero);
            self.is_constant = true;
        }

        self.remainder = Interval::empty();
    }

    #[inline]
    fn set_entire(&mut self) {
        let zero = Self::zero_scalar();
        self.coeffs[0] = zero;

        if !self.is_constant {
            self.coeffs[1..].fill(zero);
            self.is_constant = true;
        }

        self.remainder = Interval::entire();
    }

    /// Number of monomial coefficients stored (`C(D + ORD, ORD)`).
    #[inline]
    #[must_use]
    pub const fn monomial_count() -> usize {
        monomial_count(D, ORD)
    }

    /// Construct a certified constant multivariate Taylor Model from an exact finite scalar `c`.
    ///
    /// # Errors
    ///
    /// Rejects `D == 0` or non-finite scalars via [`Interval::point`].
    pub fn constant(value: F) -> Result<Self, EnclosureError> {
        if D == 0 {
            return Err(EnclosureError::OutsideDomain);
        }

        let pt = Interval::point(value)?;
        Ok(Self::from_interval(pt))
    }

    /// Construct a certified constant multivariate Taylor Model enclosing an arbitrary [`Interval<F>`].
    pub fn from_interval(value: Interval<F>) -> Self {
        let count = Self::term_count();
        let mut coeffs = vec![Self::zero_scalar(); count];
        let (mid, delta) = split_coeff(value);

        if count > 0 {
            coeffs[0] = mid;
        }

        Self {
            coeffs,
            remainder: delta,
            is_constant: true,
        }
    }

    /// Construct the coordinate variable $x_{\mathrm{axis}}(t) = m + r \, t_{\mathrm{axis}}$
    /// over a bounded, nonempty interval `domain = [a, b]` along coordinate `axis < D`.
    ///
    /// For `ORD >= 1`, sets $c_{\mathbf{0}} = m$, $c_{e_{\mathrm{axis}}} = r$, and
    /// `remainder = [0, 0]`, achieving exact zero-remainder representation of `domain`.
    ///
    /// # Errors
    ///
    /// Rejects `D == 0`, `axis >= D`, empty domains, or unbounded domains.
    pub fn variable(axis: usize, domain: Interval<F>) -> Result<Self, EnclosureError> {
        if D == 0 || axis >= D {
            return Err(EnclosureError::OutsideDomain);
        }

        if domain.is_empty() {
            return Err(EnclosureError::Empty);
        }

        if !domain.is_bounded() {
            return Err(EnclosureError::OutsideDomain);
        }

        let mid = domain.midpoint().ok_or(EnclosureError::OutsideDomain)?;
        let centered = domain - Interval::point(mid)?;
        let mut coeffs = vec![Self::zero_scalar(); Self::term_count()];
        coeffs[0] = mid;

        if ORD == 0 {
            return Ok(Self {
                coeffs,
                remainder: centered,
                is_constant: true,
            });
        }

        let radius = centered.magnitude().ok_or(EnclosureError::OutsideDomain)?;

        if Interval::point(radius).is_err() {
            return Err(EnclosureError::OutsideDomain);
        }

        if k::is_zero(k::Endpoint::from_float(radius)) {
            return Ok(Self {
                coeffs,
                remainder: Interval::ZERO,
                is_constant: true,
            });
        }

        let table = MonomialTable::for_shape::<D, ORD>();
        coeffs[table.axis_linear()[axis]] = radius;

        Ok(Self {
            coeffs,
            remainder: Interval::ZERO,
            is_constant: false,
        })
    }

    /// Construct all `D` independent coordinate variables over a box `domains` at once.
    ///
    /// # Errors
    ///
    /// Rejects `D == 0` or any empty/unbounded axis domain.
    pub fn variables(domains: [Interval<F>; D]) -> Result<[Self; D], EnclosureError> {
        let mut out: Vec<Self> = Vec::with_capacity(D);

        for (axis, &dom) in domains.iter().enumerate() {
            out.push(Self::variable(axis, dom)?);
        }

        out.try_into().map_err(|_| EnclosureError::OutsideDomain)
    }

    /// Borrow raw polynomial coefficients in graded-lexicographic monomial order.
    #[inline]
    #[must_use]
    pub fn coeffs(&self) -> &[F] {
        &self.coeffs
    }

    /// Read the polynomial coefficient for multi-index `exponents` (returns `0` if
    /// `sum(exponents) > ORD`).
    #[inline]
    #[must_use]
    pub fn coeff(&self, exponents: [u8; D]) -> F {
        let deg: usize = exponents.iter().map(|&e| e as usize).sum();

        if deg > ORD {
            Self::zero_scalar()
        } else {
            self.coeffs[monomial_index(&exponents)]
        }
    }

    /// Certified remainder interval enclosure $I_{\mathrm{rem}}$.
    #[inline]
    pub const fn remainder(&self) -> Interval<F> {
        self.remainder
    }

    #[inline]
    pub(crate) fn coeffs_mut(&mut self) -> &mut [F] {
        &mut self.coeffs
    }

    #[inline]
    pub(crate) fn set_remainder(&mut self, remainder: Interval<F>) {
        self.remainder = remainder;
    }

    /// Whether every coefficient and the remainder are identically zero.
    #[inline]
    pub(crate) fn is_exact_zero(&self) -> bool {
        if self.remainder != Interval::ZERO {
            return false;
        }

        if self.is_constant {
            return k::is_zero(k::Endpoint::from_float(self.coeffs[0]));
        }

        self.coeffs
            .iter()
            .all(|&c| k::is_zero(k::Endpoint::from_float(c)))
    }

    /// Add an interval offset directly into the remainder enclosure.
    #[inline]
    pub fn add_remainder(&self, delta: Interval<F>) -> Self {
        Self {
            coeffs: self.coeffs.clone(),
            remainder: self.remainder + delta,
            is_constant: self.is_constant,
        }
    }

    /// Negate `self` directly into `out`, reusing `out`'s coefficient buffer
    /// with zero heap allocations.
    pub fn neg_into(&self, out: &mut Self) {
        let count = Self::term_count();
        out.ensure_len(count);

        let flip = |c: F| -> F {
            let ep = k::Endpoint::from_float(c);

            if k::is_finite(ep) {
                k::negate(ep).to_float()
            } else {
                c
            }
        };

        out.coeffs[0] = flip(self.coeffs[0]);

        if self.is_constant {
            if !out.is_constant {
                out.coeffs[1..].fill(Self::zero_scalar());
                out.is_constant = true;
            }
        } else {
            for (dst, &src) in out.coeffs[1..].iter_mut().zip(&self.coeffs[1..]) {
                *dst = flip(src);
            }

            out.is_constant = false;
        }

        out.remainder = -self.remainder;
    }

    /// Scale `self` by `factor` directly into `out`, reusing `out`'s buffer
    /// with zero heap allocations for all precomputed `(D, ORD)` shapes.
    pub fn scale_into(&self, factor: Interval<F>, out: &mut Self) {
        let count = Self::term_count();
        out.ensure_len(count);

        if factor.is_empty() || self.remainder.is_empty() {
            out.set_empty();
            return;
        }

        if self.is_constant {
            let Ok(pt) = Interval::point(self.coeffs[0]) else {
                out.set_entire();
                return;
            };

            let (mid, rem) = Batch::run(|batch| {
                let prod = batch.mul(pt, factor);
                let (m, delta) = split_coeff_in_batch(batch, prod);
                let r = batch.add(batch.mul(self.remainder, factor), delta);
                (m, r)
            });

            out.coeffs[0] = mid;

            if !out.is_constant {
                out.coeffs[1..].fill(Self::zero_scalar());
                out.is_constant = true;
            }

            out.remainder = rem;
            return;
        }

        let table = MonomialTable::for_shape::<D, ORD>();

        let ok = Batch::run(|batch| {
            let mut rem = batch.mul(self.remainder, factor);

            for idx in 0..count {
                let Ok(pt) = Interval::point(self.coeffs[idx]) else {
                    return None;
                };

                let prod = batch.mul(pt, factor);
                let (mid, delta) = split_coeff_in_batch(batch, prod);
                out.coeffs[idx] = mid;
                rem = batch.add(rem, scale_by_monomial_unit(&table, idx, delta));
            }

            Some(rem)
        });

        match ok {
            Some(rem) => {
                out.remainder = rem;
                out.is_constant = false;
            }
            None => out.set_entire(),
        }
    }

    /// Scale this multivariate Taylor Model by an [`Interval<F>`] factor, sweeping
    /// every coefficient rounding residual into `remainder`.
    pub fn scale(&self, factor: Interval<F>) -> Self {
        let mut out = Self {
            coeffs: vec![Self::zero_scalar(); Self::term_count()],
            remainder: Interval::ZERO,
            is_constant: true,
        };
        self.scale_into(factor, &mut out);
        out
    }

    /// Add `self + rhs` directly into `out`, reusing `out`'s buffer with zero
    /// heap allocations for all precomputed `(D, ORD)` shapes.
    pub fn add_into(&self, rhs: &Self, out: &mut Self) {
        let count = Self::term_count();
        out.ensure_len(count);

        if self.remainder.is_empty() || rhs.remainder.is_empty() {
            out.set_empty();
            return;
        }

        if self.is_constant && rhs.is_constant {
            let (Ok(a0), Ok(b0)) = (
                Interval::point(self.coeffs[0]),
                Interval::point(rhs.coeffs[0]),
            ) else {
                out.set_entire();
                return;
            };

            let (mid, rem) = Batch::run(|batch| {
                let (m, delta) = split_coeff_in_batch(batch, batch.add(a0, b0));
                let r = batch.add(batch.add(self.remainder, rhs.remainder), delta);
                (m, r)
            });

            out.coeffs[0] = mid;

            if !out.is_constant {
                out.coeffs[1..].fill(Self::zero_scalar());
                out.is_constant = true;
            }

            out.remainder = rem;
            return;
        }

        if rhs.is_constant || self.is_constant {
            let (full, cnst) = if rhs.is_constant {
                (self, rhs)
            } else {
                (rhs, self)
            };

            let (Ok(a0), Ok(b0)) = (
                Interval::point(full.coeffs[0]),
                Interval::point(cnst.coeffs[0]),
            ) else {
                out.set_entire();
                return;
            };

            let (mid, rem) = Batch::run(|batch| {
                let (m, delta) = split_coeff_in_batch(batch, batch.add(a0, b0));
                let r = batch.add(batch.add(self.remainder, rhs.remainder), delta);
                (m, r)
            });

            out.coeffs[0] = mid;
            out.coeffs[1..].copy_from_slice(&full.coeffs[1..]);
            out.remainder = rem;
            out.is_constant = false;
            return;
        }

        let table = MonomialTable::for_shape::<D, ORD>();

        let ok = Batch::run(|batch| {
            let mut rem = batch.add(self.remainder, rhs.remainder);

            for idx in 0..count {
                let (Ok(a), Ok(b)) = (
                    Interval::point(self.coeffs[idx]),
                    Interval::point(rhs.coeffs[idx]),
                ) else {
                    return None;
                };

                let (mid, delta) = split_coeff_in_batch(batch, batch.add(a, b));
                out.coeffs[idx] = mid;
                rem = batch.add(rem, scale_by_monomial_unit(&table, idx, delta));
            }

            Some(rem)
        });

        match ok {
            Some(rem) => {
                out.remainder = rem;
                out.is_constant = false;
            }
            None => out.set_entire(),
        }
    }

    /// Subtract `self - rhs` directly into `out`, reusing `out`'s buffer with
    /// zero heap allocations for all precomputed `(D, ORD)` shapes.
    pub fn sub_into(&self, rhs: &Self, out: &mut Self) {
        let count = Self::term_count();
        out.ensure_len(count);

        if self.remainder.is_empty() || rhs.remainder.is_empty() {
            out.set_empty();
            return;
        }

        if self.is_constant && rhs.is_constant {
            let (Ok(a0), Ok(b0)) = (
                Interval::point(self.coeffs[0]),
                Interval::point(rhs.coeffs[0]),
            ) else {
                out.set_entire();
                return;
            };

            let (mid, rem) = Batch::run(|batch| {
                let (m, delta) = split_coeff_in_batch(batch, batch.sub(a0, b0));
                let r = batch.add(batch.sub(self.remainder, rhs.remainder), delta);
                (m, r)
            });

            out.coeffs[0] = mid;

            if !out.is_constant {
                out.coeffs[1..].fill(Self::zero_scalar());
                out.is_constant = true;
            }

            out.remainder = rem;
            return;
        }

        if rhs.is_constant {
            let (Ok(a0), Ok(b0)) = (
                Interval::point(self.coeffs[0]),
                Interval::point(rhs.coeffs[0]),
            ) else {
                out.set_entire();
                return;
            };

            let (mid, rem) = Batch::run(|batch| {
                let (m, delta) = split_coeff_in_batch(batch, batch.sub(a0, b0));
                let r = batch.add(batch.sub(self.remainder, rhs.remainder), delta);
                (m, r)
            });

            out.coeffs[0] = mid;
            out.coeffs[1..].copy_from_slice(&self.coeffs[1..]);
            out.remainder = rem;
            out.is_constant = false;
            return;
        }

        let table = MonomialTable::for_shape::<D, ORD>();

        let ok = Batch::run(|batch| {
            let mut rem = batch.sub(self.remainder, rhs.remainder);

            for idx in 0..count {
                let (Ok(a), Ok(b)) = (
                    Interval::point(self.coeffs[idx]),
                    Interval::point(rhs.coeffs[idx]),
                ) else {
                    return None;
                };

                let (mid, delta) = split_coeff_in_batch(batch, batch.sub(a, b));
                out.coeffs[idx] = mid;
                rem = batch.add(rem, scale_by_monomial_unit(&table, idx, delta));
            }

            Some(rem)
        });

        match ok {
            Some(rem) => {
                out.remainder = rem;
                out.is_constant = false;
            }
            None => out.set_entire(),
        }
    }

    /// Multiply `self * rhs` directly into `out`, reusing `out`'s buffer with
    /// zero heap allocations for all precomputed `(D, ORD)` shapes (`T <= 512`).
    pub fn mul_into(&self, rhs: &Self, out: &mut Self) {
        let count = Self::term_count();
        out.ensure_len(count);

        if self.remainder.is_empty() || rhs.remainder.is_empty() {
            out.set_empty();
            return;
        }

        // O(1) fast path when both operands are constant Taylor Models.
        if self.is_constant && rhs.is_constant {
            let (Ok(a0), Ok(b0)) = (
                Interval::point(self.coeffs[0]),
                Interval::point(rhs.coeffs[0]),
            ) else {
                out.set_entire();
                return;
            };

            let (mid, rem) = Batch::run(|batch| {
                let (m, delta) = split_coeff_in_batch(batch, batch.mul(a0, b0));
                let mut r = delta;

                if rhs.remainder != Interval::ZERO {
                    r = batch.add(r, batch.mul(a0, rhs.remainder));
                }

                if self.remainder != Interval::ZERO {
                    r = batch.add(r, batch.mul(b0, self.remainder));

                    if rhs.remainder != Interval::ZERO {
                        r = batch.add(r, batch.mul(self.remainder, rhs.remainder));
                    }
                }

                (m, r)
            });

            out.coeffs[0] = mid;

            if !out.is_constant {
                out.coeffs[1..].fill(Self::zero_scalar());
                out.is_constant = true;
            }

            out.remainder = rem;
            return;
        }

        // O(T) fast path when exactly one operand is a constant Taylor Model.
        if self.is_constant || rhs.is_constant {
            let (cnst, poly) = if self.is_constant {
                (self, rhs)
            } else {
                (rhs, self)
            };

            let Ok(c0) = Interval::point(cnst.coeffs[0]) else {
                out.set_entire();
                return;
            };

            let table = MonomialTable::for_shape::<D, ORD>();

            let ok = Batch::run(|batch| {
                let mut rem = Interval::ZERO;

                if poly.remainder != Interval::ZERO {
                    rem = batch.add(rem, batch.mul(c0, poly.remainder));
                }

                if cnst.remainder != Interval::ZERO {
                    let pb = poly.poly_enclosure_in_batch(batch, &table);
                    rem = batch.add(rem, batch.mul(pb, cnst.remainder));

                    if poly.remainder != Interval::ZERO {
                        rem = batch.add(rem, batch.mul(cnst.remainder, poly.remainder));
                    }
                }

                for idx in 0..count {
                    let Ok(bj) = Interval::point(poly.coeffs[idx]) else {
                        return None;
                    };

                    let (mid, delta) = split_coeff_in_batch(batch, batch.mul(c0, bj));
                    out.coeffs[idx] = mid;
                    rem = batch.add(rem, scale_by_monomial_unit(&table, idx, delta));
                }

                Some(rem)
            });

            match ok {
                Some(rem) => {
                    out.remainder = rem;
                    out.is_constant = false;
                }
                None => out.set_entire(),
            }

            return;
        }

        let table = MonomialTable::for_shape::<D, ORD>();

        let ok = Batch::run(|batch| {
            // Skip unnecessary poly_enclosure() calls when the opposite remainder is zero.
            let mut rem = Interval::ZERO;

            if rhs.remainder != Interval::ZERO {
                let pa = self.poly_enclosure_in_batch(batch, &table);
                rem = batch.add(rem, batch.mul(pa, rhs.remainder));
            }

            if self.remainder != Interval::ZERO {
                let pb = rhs.poly_enclosure_in_batch(batch, &table);
                rem = batch.add(rem, batch.mul(pb, self.remainder));

                if rhs.remainder != Interval::ZERO {
                    rem = batch.add(rem, batch.mul(self.remainder, rhs.remainder));
                }
            }

            // Pre-convert rhs coefficients once into a stack buffer to avoid O(T^2) float-to-bits calls.
            with_interval_buf(count, Interval::<F>::ZERO, |b_ivs| {
                for (slot, &c) in b_ivs.iter_mut().zip(&rhs.coeffs) {
                    let Ok(bj) = Interval::point(c) else {
                        return None;
                    };
                    *slot = bj;
                }

                with_interval_buf(count, Interval::<F>::ZERO, |acc| {
                    let deg_offsets = table.deg_offsets();

                    for d_i in 0..=ORD {
                        let i_start = deg_offsets[d_i];
                        let i_end = deg_offsets[d_i + 1];
                        let j_in_bounds_end = deg_offsets[ORD - d_i + 1];

                        for (i, &c_i) in self.coeffs.iter().enumerate().take(i_end).skip(i_start) {
                            let Ok(ai) = Interval::point(c_i) else {
                                return None;
                            };

                            if ai == Interval::ZERO {
                                continue;
                            }

                            let row_start = table.mul_row_start(i);

                            // In-bounds products: d_i + d_j <= ORD -> O(1) packed target lookup.
                            for (j, &bj) in b_ivs[..j_in_bounds_end].iter().enumerate() {
                                if bj == Interval::ZERO {
                                    continue;
                                }

                                let k_idx = table.mul_target(row_start + j);
                                acc[k_idx] = batch.add(acc[k_idx], batch.mul(ai, bj));
                            }

                            // Truncated products: d_i + d_j > ORD -> O(1) parity enclosure.
                            for (offset, &bj) in b_ivs[j_in_bounds_end..count].iter().enumerate() {
                                if bj == Interval::ZERO {
                                    continue;
                                }

                                let j = j_in_bounds_end + offset;
                                let prod = batch.mul(ai, bj);
                                let scaled = if table.sum_is_all_even::<D>(i, j) {
                                    scale_unit_even(prod)
                                } else {
                                    scale_unit_odd(prod)
                                };

                                rem = batch.add(rem, scaled);
                            }
                        }
                    }

                    for (idx, &a_iv) in acc.iter().enumerate() {
                        let (mid, delta) = split_coeff_in_batch(batch, a_iv);
                        out.coeffs[idx] = mid;
                        rem = batch.add(rem, scale_by_monomial_unit(&table, idx, delta));
                    }

                    Some(rem)
                })
            })
        });

        match ok {
            Some(rem) => {
                out.remainder = rem;
                out.is_constant = false;
            }
            None => out.set_entire(),
        }
    }

    /// Compute the certified 1D range of `c1 * t + c2 * t^2` over `t in [-1, 1]`.
    #[inline]
    fn axis_quadratic_interval(
        batch: &Batch,
        c1: Interval<F>,
        c2: Interval<F>,
        two: Interval<F>,
        four: Interval<F>,
        unit: Interval<F>,
    ) -> Interval<F> {
        let mut axis_iv = batch.sub(c2, c1).hull(batch.add(c2, c1));

        if !c2.contains_zero()
            && let Ok(t_star) = (-c1).checked_div(batch.mul(two, c2))
            && t_star.overlaps(unit)
            && let Ok(vertex) = (-(c1.square())).checked_div(batch.mul(four, c2))
        {
            axis_iv = axis_iv.hull(vertex);
        }

        axis_iv
    }

    /// Internal polynomial enclosure using an already-open [`Batch`] and cached [`MonomialTable`].
    fn poly_enclosure_in_batch(&self, batch: &Batch, table: &MonomialTable) -> Interval<F> {
        if self.remainder.is_empty() {
            return Interval::empty();
        }

        let Ok(c0) = Interval::point(self.coeffs[0]) else {
            return Interval::entire();
        };

        if self.is_constant {
            return c0;
        }

        let count = table.count();

        // Bound 1: direct monomial-wise enclosure.
        let mut direct = c0;

        for (idx, &c) in self.coeffs.iter().enumerate().take(count).skip(1) {
            let Ok(ci) = Interval::point(c) else {
                return Interval::entire();
            };

            direct = batch.add(direct, scale_by_monomial_unit(table, idx, ci));
        }

        if ORD < 2 {
            return direct;
        }

        // Bound 2: exact 1D vertex tightening on each separable axis quadratic
        // q_j(t_j) = c_{e_j} t_j + c_{2 e_j} t_j^2 over t_j in [-1, 1], plus cross/higher terms.
        // In graded-lex order:
        //   deg 0 -> idx 0 (handled)
        //   deg 1 -> all D indices (handled by axis loop)
        //   deg 2 -> pure squares have parity == 0 (handled); cross terms have parity != 0 (unhandled)
        //   deg >= 3 -> all unhandled.
        let mut quad_bound = c0;
        let two = int_interval::<F>(2);
        let four = int_interval::<F>(4);
        let unit = (-Interval::<F>::ONE).hull(Interval::ONE);
        let axis_lin = table.axis_linear();
        let axis_q = table.axis_quad();

        for axis in 0..D {
            let (Ok(c1), Ok(c2)) = (
                Interval::point(self.coeffs[axis_lin[axis]]),
                Interval::point(self.coeffs[axis_q[axis]]),
            ) else {
                return direct;
            };

            let axis_iv = Self::axis_quadratic_interval(batch, c1, c2, two, four, unit);
            quad_bound = batch.add(quad_bound, axis_iv);
        }

        let deg_offsets = table.deg_offsets();

        // Degree-2 cross terms: any degree-2 monomial that is not all-even (i.e. t_a * t_b, a != b).
        for (idx, &c) in self
            .coeffs
            .iter()
            .enumerate()
            .take(deg_offsets[3])
            .skip(deg_offsets[2])
        {
            if table.is_all_even(idx) {
                continue;
            }

            let Ok(ci) = Interval::point(c) else {
                return direct;
            };

            quad_bound = batch.add(quad_bound, scale_unit_odd(ci));
        }

        // All degree >= 3 terms.
        for (idx, &c) in self
            .coeffs
            .iter()
            .enumerate()
            .take(count)
            .skip(deg_offsets[3])
        {
            let Ok(ci) = Interval::point(c) else {
                return direct;
            };

            quad_bound = batch.add(quad_bound, scale_by_monomial_unit(table, idx, ci));
        }

        direct.intersection(quad_bound)
    }

    /// Certified range enclosure of the polynomial part alone over $\mathbf{t} \in [-1, 1]^D$.
    ///
    /// Intersects the direct monomial-range bound with an exact separable-quadratic
    /// bound (combining each axis's linear $c_{e_j} t_j$ and pure quadratic
    /// $c_{2 e_j} t_j^2$ via exact vertex extremization on $[-1, 1]$).
    /// Performs zero heap allocations for all precomputed `(D, ORD)` shapes.
    pub fn poly_enclosure(&self) -> Interval<F> {
        if self.remainder.is_empty() {
            return Interval::empty();
        }

        if self.is_constant {
            return Interval::point(self.coeffs[0]).unwrap_or_else(|_| Interval::entire());
        }

        let table = MonomialTable::for_shape::<D, ORD>();

        Batch::run(|batch| self.poly_enclosure_in_batch(batch, &table))
    }

    /// Certified global range enclosure over the full $D$-dimensional box $\mathbf{t} \in [-1, 1]^D$:
    /// $\operatorname{poly\_enclosure}() \oplus I_{\mathrm{rem}}$.
    #[inline]
    pub fn enclosure(&self) -> Interval<F> {
        if self.remainder.is_empty() {
            return Interval::empty();
        }

        self.poly_enclosure() + self.remainder
    }

    /// Extract the separable linear + pure-quadratic decomposition AND full certified
    /// enclosure in a single $O(T)$ pass for `global_opt`.
    pub(crate) fn separable_quadratic_parts(&self) -> Option<SeparableQuadratic<F, D>> {
        if self.remainder.is_empty() || D == 0 {
            return None;
        }

        let zero = Self::zero_scalar();
        let c0 = self.coeffs[0];
        let c0_iv = Interval::point(c0).ok()?;
        let mut c1 = [zero; D];
        let mut c2 = [zero; D];
        let mut axis_iv = [Interval::<F>::ZERO; D];

        if self.is_constant || ORD == 0 {
            return Some(SeparableQuadratic {
                c0,
                c1,
                c2,
                axis_iv,
                rest_iv: self.remainder,
                enclosure: c0_iv + self.remainder,
            });
        }

        let table = MonomialTable::for_shape::<D, ORD>();
        let axis_lin = table.axis_linear();
        let axis_q = table.axis_quad();
        let deg_offsets = table.deg_offsets();
        let count = table.count();

        let (rest_iv, poly_enc) = Batch::run(|batch| {
            let two = int_interval::<F>(2);
            let four = int_interval::<F>(4);
            let unit = (-Interval::<F>::ONE).hull(Interval::ONE);

            // Accumulate direct monomial bound and separable-quadratic bound simultaneously!
            let mut direct = c0_iv;
            let mut quad_bound = c0_iv;

            for axis in 0..D {
                let f1 = self.coeffs[axis_lin[axis]];
                c1[axis] = f1;
                let c1_iv = Interval::point(f1).ok()?;
                direct = batch.add(direct, scale_unit_odd(c1_iv));

                if ORD >= 2 {
                    let f2 = self.coeffs[axis_q[axis]];
                    c2[axis] = f2;
                    let c2_iv = Interval::point(f2).ok()?;
                    direct = batch.add(direct, scale_unit_even(c2_iv));

                    let ax_iv = Self::axis_quadratic_interval(batch, c1_iv, c2_iv, two, four, unit);
                    axis_iv[axis] = ax_iv;
                    quad_bound = batch.add(quad_bound, ax_iv);
                } else {
                    let ax_iv = scale_unit_odd(c1_iv);
                    axis_iv[axis] = ax_iv;
                    quad_bound = batch.add(quad_bound, ax_iv);
                }
            }

            let mut rest_poly = Interval::<F>::ZERO;

            if ORD >= 2 {
                for (idx, &c) in self
                    .coeffs
                    .iter()
                    .enumerate()
                    .take(deg_offsets[3])
                    .skip(deg_offsets[2])
                {
                    if table.is_all_even(idx) {
                        continue;
                    }

                    let ci = Interval::point(c).ok()?;
                    let scaled = scale_unit_odd(ci);
                    direct = batch.add(direct, scaled);
                    rest_poly = batch.add(rest_poly, scaled);
                }

                for (idx, &c) in self
                    .coeffs
                    .iter()
                    .enumerate()
                    .take(count)
                    .skip(deg_offsets[3])
                {
                    let ci = Interval::point(c).ok()?;
                    let scaled = scale_by_monomial_unit(&table, idx, ci);
                    direct = batch.add(direct, scaled);
                    rest_poly = batch.add(rest_poly, scaled);
                }
            }

            quad_bound = batch.add(quad_bound, rest_poly);
            let poly_enc = if ORD >= 2 {
                direct.intersection(quad_bound)
            } else {
                direct
            };
            let rest_iv = batch.add(rest_poly, self.remainder);

            Some((rest_iv, poly_enc))
        })?;

        Some(SeparableQuadratic {
            c0,
            c1,
            c2,
            axis_iv,
            rest_iv,
            enclosure: poly_enc + self.remainder,
        })
    }

    /// Evaluate the polynomial part on a sub-box `sub_box ⊆ [-1, 1]^D` in outward-rounded
    /// interval arithmetic, tightening even powers `t_j^{2k}` via [`Interval::powi`].
    fn eval_poly_on_box(
        &self,
        batch: &Batch,
        sub_box: &[Interval<F>; D],
        table: &MonomialTable,
    ) -> Interval<F> {
        let Ok(c0) = Interval::point(self.coeffs[0]) else {
            return Interval::entire();
        };

        if self.is_constant || ORD == 0 {
            return c0;
        }

        let stride = ORD + 1;
        let count = table.count();
        let exps_flat = table.exponents_flat();

        with_interval_buf(D * stride, Interval::<F>::ONE, |pows| {
            for (axis, &iv) in sub_box.iter().enumerate() {
                let row = axis * stride;
                pows[row + 1] = iv;

                if ORD >= 2 {
                    pows[row + 2] = iv.square();
                }

                for p in 3..=ORD {
                    pows[row + p] = iv.powi(p as i32).unwrap_or_else(|_| Interval::entire());
                }
            }

            let mut acc = c0;

            for (idx, &c) in self.coeffs.iter().enumerate().take(count).skip(1) {
                let Ok(ci) = Interval::point(c) else {
                    return Interval::entire();
                };

                if ci == Interval::ZERO {
                    continue;
                }

                let mut term = ci;
                let exp_base = idx * D;

                for axis in 0..D {
                    let e = exps_flat[exp_base + axis] as usize;

                    if e > 0 {
                        term = batch.mul(term, pows[axis * stride + e]);
                    }
                }

                acc = batch.add(acc, term);
            }

            acc
        })
    }

    /// Tighter certified enclosure obtained by subdividing each coordinate of
    /// $[-1, 1]^D$ into `per_axis >= 1` uniform sub-intervals (`per_axis^D` sub-boxes),
    /// taking the hull of polynomial evaluations, adding `remainder`, and intersecting
    /// with [`Self::enclosure`].
    ///
    /// Recommended for small `per_axis` (e.g., `2..=4` in 3D–4D) when cross-terms
    /// like $t_0 t_1$ dominate the range width.
    pub fn enclosure_subdivided(&self, per_axis: usize) -> Interval<F> {
        let base = self.enclosure();

        if per_axis <= 1 || self.remainder.is_empty() || base.is_empty() || self.is_constant {
            return base;
        }

        let total_boxes = per_axis.checked_pow(D as u32);

        if total_boxes.is_none_or(|c| c > 65_536) {
            return base;
        }

        let table = MonomialTable::for_shape::<D, ORD>();
        let n_iv = int_interval::<F>(per_axis);
        let two = int_interval::<F>(2);

        // Precompute 1D sub-intervals covering [-1, 1] with exact outward-rounded edges.
        let mut slices = Vec::with_capacity(per_axis);

        for k in 0..per_axis {
            let lo = if k == 0 {
                -Interval::<F>::ONE
            } else {
                let Ok(frac) = (two * int_interval::<F>(k)).checked_div(n_iv) else {
                    return base;
                };
                -Interval::<F>::ONE + frac
            };
            let hi = if k + 1 == per_axis {
                Interval::<F>::ONE
            } else {
                let Ok(frac) = (two * int_interval::<F>(k + 1)).checked_div(n_iv) else {
                    return base;
                };
                -Interval::<F>::ONE + frac
            };
            slices.push(lo.hull(hi));
        }

        let count = total_boxes.unwrap();
        let stride = ORD + 1;
        let term_count = table.count();
        let exps_flat = table.exponents_flat();

        // Precompute slice powers slices[k]^p ONCE (per_axis * (ORD + 1)) and coefficient
        // point-intervals ONCE instead of repeating across all per_axis^D sub-boxes.
        let mut slice_pows = vec![Interval::<F>::ONE; per_axis * stride];

        for (k, &iv) in slices.iter().enumerate() {
            let row = k * stride;

            if ORD >= 1 {
                slice_pows[row + 1] = iv;
            }

            if ORD >= 2 {
                slice_pows[row + 2] = iv.square();
            }

            for p in 3..=ORD {
                slice_pows[row + p] = iv.powi(p as i32).unwrap_or_else(|_| Interval::entire());
            }
        }

        let Ok(c0) = Interval::point(self.coeffs[0]) else {
            return base;
        };

        let mut nonzero_terms: Vec<(usize, Interval<F>)> = Vec::with_capacity(term_count);

        for (idx, &c) in self.coeffs.iter().enumerate().take(term_count).skip(1) {
            let Ok(ci) = Interval::point(c) else {
                return base;
            };

            if ci != Interval::ZERO {
                nonzero_terms.push((idx, ci));
            }
        }

        let hull = Batch::run(|batch| {
            let mut acc_hull = Interval::empty();
            let mut slice_idx = [0_usize; D];

            for flat in 0..count {
                let mut rem = flat;

                for axis in (0..D).rev() {
                    slice_idx[axis] = rem % per_axis;
                    rem /= per_axis;
                }

                let mut acc = c0;

                for &(idx, ci) in &nonzero_terms {
                    let mut term = ci;
                    let exp_base = idx * D;

                    for (axis, &s_idx) in slice_idx.iter().enumerate() {
                        let e = exps_flat[exp_base + axis] as usize;

                        if e > 0 {
                            term = batch.mul(term, slice_pows[s_idx * stride + e]);
                        }
                    }

                    acc = batch.add(acc, term);
                }

                acc_hull = acc_hull.hull(acc);
            }

            acc_hull
        });

        (hull + self.remainder).intersection(base)
    }

    /// Certified enclosure at a specific normalized coordinate $\mathbf{t} \in [-1, 1]^D$.
    /// Performs zero heap allocations for all precomputed `(D, ORD)` shapes.
    ///
    /// # Errors
    ///
    /// Rejects any non-finite coordinate or coordinate outside `[-1, 1]`.
    pub fn eval_point(&self, t: [F; D]) -> Result<Interval<F>, EnclosureError> {
        let unit = (-Interval::<F>::ONE).hull(Interval::ONE);
        let mut pts = [Interval::<F>::ZERO; D];

        for (axis, &coord) in t.iter().enumerate() {
            let pt = Interval::point(coord)?;

            if !pt.is_subset_of(unit) {
                return Err(EnclosureError::OutsideDomain);
            }

            pts[axis] = pt;
        }

        if self.remainder.is_empty() {
            return Ok(Interval::empty());
        }

        if self.is_constant || ORD == 0 {
            let c0 = Interval::point(self.coeffs[0]).unwrap_or_else(|_| Interval::entire());
            return Ok(c0 + self.remainder);
        }

        let table = MonomialTable::for_shape::<D, ORD>();

        Ok(Batch::run(|batch| {
            let poly = self.eval_poly_on_box(batch, &pts, &table);
            batch.add(poly, self.remainder)
        }))
    }

    /// Certified square `self * self`.
    #[inline]
    pub fn square(&self) -> Self {
        self * self
    }

    /// Certified integer power `self^exp` via binary exponentiation.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::DivisionByZero`] if `exp < 0` and `self.enclosure()` contains zero.
    pub fn powi(&self, exp: i32) -> Result<Self, EnclosureError> {
        if exp == 0 {
            return Ok(Self::from_interval(Interval::ONE));
        }

        let mut base = if exp < 0 { self.recip()? } else { self.clone() };
        let mut n = exp.unsigned_abs();
        let mut acc = Self::from_interval(Interval::ONE);
        let mut scratch = Self::from_interval(Interval::ZERO);

        while n > 0 {
            if n & 1 == 1 {
                acc.mul_into(&base, &mut scratch);
                core::mem::swap(&mut acc, &mut scratch);
            }

            n >>= 1;

            if n > 0 {
                base.mul_into(&base, &mut scratch);
                core::mem::swap(&mut base, &mut scratch);
            }
        }

        Ok(acc)
    }
}

impl<F: EnclosureScalar, const D: usize, const ORD: usize> Neg for &MultiTaylorModel<F, D, ORD> {
    type Output = MultiTaylorModel<F, D, ORD>;

    fn neg(self) -> Self::Output {
        let mut out = MultiTaylorModel {
            coeffs: vec![MultiTaylorModel::<F, D, ORD>::zero_scalar(); Self::Output::term_count()],
            remainder: Interval::ZERO,
            is_constant: true,
        };
        self.neg_into(&mut out);
        out
    }
}

impl<F: EnclosureScalar, const D: usize, const ORD: usize> Neg for MultiTaylorModel<F, D, ORD> {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self {
        -&self
    }
}

impl<F: EnclosureScalar, const D: usize, const ORD: usize> Add for &MultiTaylorModel<F, D, ORD> {
    type Output = MultiTaylorModel<F, D, ORD>;

    fn add(self, rhs: Self) -> Self::Output {
        let mut out = MultiTaylorModel {
            coeffs: vec![MultiTaylorModel::<F, D, ORD>::zero_scalar(); Self::Output::term_count()],
            remainder: Interval::ZERO,
            is_constant: true,
        };
        self.add_into(rhs, &mut out);
        out
    }
}

impl<F: EnclosureScalar, const D: usize, const ORD: usize> Add for MultiTaylorModel<F, D, ORD> {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self {
        &self + &rhs
    }
}

impl<F: EnclosureScalar, const D: usize, const ORD: usize> Sub for &MultiTaylorModel<F, D, ORD> {
    type Output = MultiTaylorModel<F, D, ORD>;

    fn sub(self, rhs: Self) -> Self::Output {
        let mut out = MultiTaylorModel {
            coeffs: vec![MultiTaylorModel::<F, D, ORD>::zero_scalar(); Self::Output::term_count()],
            remainder: Interval::ZERO,
            is_constant: true,
        };
        self.sub_into(rhs, &mut out);
        out
    }
}

impl<F: EnclosureScalar, const D: usize, const ORD: usize> Sub for MultiTaylorModel<F, D, ORD> {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        &self - &rhs
    }
}

impl<F: EnclosureScalar, const D: usize, const ORD: usize> Mul for &MultiTaylorModel<F, D, ORD> {
    type Output = MultiTaylorModel<F, D, ORD>;

    fn mul(self, rhs: Self) -> Self::Output {
        let mut out = MultiTaylorModel {
            coeffs: vec![MultiTaylorModel::<F, D, ORD>::zero_scalar(); Self::Output::term_count()],
            remainder: Interval::ZERO,
            is_constant: true,
        };
        self.mul_into(rhs, &mut out);
        out
    }
}

impl<F: EnclosureScalar, const D: usize, const ORD: usize> Mul for MultiTaylorModel<F, D, ORD> {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        &self * &rhs
    }
}

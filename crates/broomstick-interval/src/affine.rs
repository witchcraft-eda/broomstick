//! Rigorous outward-rounded Affine Arithmetic (`AffineForm<F>`).
//!
//! Represents a real quantity over correlated noise symbols
//! $\varepsilon_i \in [-1, 1]$ using the Revised Affine Arithmetic (RAA)
//! zonotope representation:
//!
//! $$\hat{x} = x_0 + \sum_{(i, x_i) \in \mathrm{terms}} x_i \, \varepsilon_i + r \, \varepsilon_{\mathrm{err}}, \qquad \varepsilon_i, \varepsilon_{\mathrm{err}} \in [-1, 1], \quad r \ge 0$$
//!
//! Every arithmetic rounding error, quadratic cross-term bound, and Chebyshev /
//! MinRange univariate linearization residual is computed in outward-rounded
//! interval arithmetic and accumulated upward into `r`, guaranteeing that the
//! exact real range is always enclosed by [`AffineForm::interval_bounds`].
//!
//! Because correlated linear dependencies are stored in a compact sparse sorted
//! vector indexed by [`NoiseId`], `AffineForm<F>` scales cleanly to
//! $D = 500+$ correlated parameter boxes without the combinatorial explosion of
//! multivariate polynomial bases.
//!
//! Pure `#![no_std]` (`alloc`-backed) with `#![forbid(unsafe_code)]`.
#![forbid(unsafe_code)]

use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;
use core::ops::{Add, Mul, Neg, Sub};

use crate::hardware::{Batch, Operation};
use crate::{EnclosureError, EnclosureScalar, Interval, kernel as k};

/// Identifier for an independent noise symbol $\varepsilon_i \in [-1, 1]$.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct NoiseId(pub u32);

/// Linearization strategy for univariate elementary functions on [`AffineForm`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum AffineApprox {
    /// Minimax Chebyshev affine approximation minimizing total approximation
    /// error width $\delta$ over the domain interval.
    #[default]
    Chebyshev,
    /// Minimum-range affine approximation using the shallowest endpoint slope,
    /// guaranteeing that the linearized bounds never overshoot endpoint values
    /// on monotone convex/concave functions.
    MinRange,
}

/// Monotonic allocator of fresh [`NoiseId`] symbols for building correlated
/// [`AffineForm`] systems.
#[derive(Clone, Debug, Default)]
pub struct NoiseAllocator {
    next: u32,
}

impl NoiseAllocator {
    /// Create a fresh noise-symbol allocator starting at `NoiseId(0)`.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self { next: 0 }
    }

    /// Allocate the next distinct [`NoiseId`].
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::OutsideDomain`] if all `u32::MAX` symbols are exhausted.
    #[inline]
    pub fn next_id(&mut self) -> Result<NoiseId, EnclosureError> {
        let id = NoiseId(self.next);
        self.next = self
            .next
            .checked_add(1)
            .ok_or(EnclosureError::OutsideDomain)?;

        Ok(id)
    }

    /// Construct a correlated [`AffineForm`] representing `domain` with a fresh [`NoiseId`].
    ///
    /// # Errors
    ///
    /// Rejects empty or unbounded domains, or exhausted symbol space.
    pub fn variable<F: EnclosureScalar>(
        &mut self,
        domain: Interval<F>,
    ) -> Result<AffineForm<F>, EnclosureError> {
        let id = self.next_id()?;

        AffineForm::from_interval_with_id(id, domain)
    }

    /// Construct a correlated vector of [`AffineForm`] variables over a box `domains`.
    ///
    /// # Errors
    ///
    /// Rejects any empty or unbounded axis domain, or exhausted symbol space.
    pub fn variables<F: EnclosureScalar>(
        &mut self,
        domains: &[Interval<F>],
    ) -> Result<Vec<AffineForm<F>>, EnclosureError> {
        let mut out = Vec::with_capacity(domains.len());

        for &dom in domains {
            out.push(self.variable(dom)?);
        }

        Ok(out)
    }
}

/// Convert a small positive integer `n` into an exact singleton `Interval<F>`.
#[inline]
fn int_interval<F: EnclosureScalar>(n: usize) -> Interval<F> {
    let mut acc = Interval::<F>::ZERO;
    let mut base = Interval::<F>::ONE;
    let mut m = n;

    while m > 0 {
        if m & 1 == 1 {
            acc += base;
        }

        m >>= 1;

        if m > 0 {
            base += base;
        }
    }

    acc
}

#[inline(always)]
fn ep<F: EnclosureScalar>(x: F) -> k::Endpoint<F> {
    k::Endpoint::from_float(x)
}

#[inline(always)]
fn ep_is_zero<F: EnclosureScalar>(x: F) -> bool {
    k::is_zero(ep(x))
}

#[inline(always)]
fn ep_is_finite<F: EnclosureScalar>(x: F) -> bool {
    k::is_finite(ep(x))
}

#[inline(always)]
fn ep_abs<F: EnclosureScalar>(x: F) -> F {
    k::abs_bits(ep(x)).to_float()
}

#[inline(always)]
fn ep_neg<F: EnclosureScalar>(x: F) -> F {
    k::negate(ep(x)).to_float()
}

/// Upward-rounded sum of two non-negative scalars `a, b >= 0` inside an active [`Batch`].
#[inline(always)]
fn add_up<F: EnclosureScalar>(batch: &Batch, a: F, b: F) -> F {
    let ea = ep(a);
    let eb = ep(b);

    if k::is_zero(ea) {
        return b;
    }

    if k::is_zero(eb) {
        return a;
    }

    if !k::is_finite(ea) || !k::is_finite(eb) {
        return k::infinity::<F>(false);
    }

    batch
        .calculate((ea, ea), (eb, eb), Operation::Add)
        .1
        .to_float()
}

/// Upward-rounded product of two non-negative scalars `a, b >= 0` inside an active [`Batch`].
#[inline(always)]
fn mul_up<F: EnclosureScalar>(batch: &Batch, a: F, b: F) -> F {
    let ea = ep(a);
    let eb = ep(b);

    if k::is_zero(ea) || k::is_zero(eb) {
        return k::zero::<F>();
    }

    if !k::is_finite(ea) || !k::is_finite(eb) {
        return k::infinity::<F>(false);
    }

    batch
        .calculate((ea, ea), (eb, eb), Operation::Mul)
        .1
        .to_float()
}

/// Split an outward-rounded pair `(lo, hi)` into `(center, radius)` satisfying
/// `[lo, hi] ⊆ [center - radius, center + radius]` with `radius >= 0`.
/// Returns `None` if either endpoint is non-finite.
#[inline(always)]
fn split_endpoints_in_batch<F: EnclosureScalar>(
    batch: &Batch,
    lo: k::Endpoint<F>,
    hi: k::Endpoint<F>,
) -> Option<(F, F)> {
    if !k::is_finite(lo) || !k::is_finite(hi) {
        return None;
    }

    if k::cmp(lo, hi).is_eq() {
        return Some((lo.to_float(), k::zero::<F>()));
    }

    let mid = k::midpoint(lo, hi);
    let diff = batch.calculate((lo, hi), (mid, mid), Operation::Sub);
    let rad = k::max(k::abs_bits(diff.0), k::abs_bits(diff.1)).to_float();

    Some((mid.to_float(), rad))
}

/// Split an [`Interval<F>`] into `(center, radius)` satisfying
/// `iv ⊆ [center - radius, center + radius]` using outward rounding.
fn split_interval<F: EnclosureScalar>(iv: Interval<F>) -> Option<(F, F)> {
    let (lo, hi) = iv.endpoints()?;

    if !k::is_finite(lo) || !k::is_finite(hi) {
        return None;
    }

    if k::cmp(lo, hi).is_eq() {
        return Some((lo.to_float(), k::zero::<F>()));
    }

    let mid = k::midpoint(lo, hi);
    let err_lo = k::add(mid, k::negate(lo), true);
    let err_hi = k::add(hi, k::negate(mid), true);
    let rad = k::max(err_lo, err_hi).to_float();

    Some((mid.to_float(), rad))
}

/// Outward-rounded affine form representing a zonotope over correlated noise
/// symbols $\varepsilon_i \in [-1, 1]$ plus a non-negative lumped error radius:
///
/// $$\hat{x} = x_0 + \sum_{(i, x_i)} x_i \, \varepsilon_i + r \, \varepsilon_{\mathrm{err}}$$
///
/// Guarantees strict containment: for every assignment of noise symbols
/// $\varepsilon_i \in [-1, 1]$, the exact real expression value lies inside
/// [`Self::interval_bounds`].
#[derive(Clone, Debug)]
#[must_use]
pub struct AffineForm<F: EnclosureScalar> {
    center: F,
    /// Strictly ascending by [`NoiseId`]; zero coefficients are omitted.
    terms: Vec<(NoiseId, F)>,
    /// Non-negative outward-rounded lumped error radius (`+inf` denotes unbounded).
    err: F,
    /// True iff this form represents the empty set.
    empty: bool,
}

impl<F: EnclosureScalar> PartialEq for AffineForm<F> {
    fn eq(&self, other: &Self) -> bool {
        if self.empty || other.empty {
            return self.empty && other.empty;
        }

        k::cmp(ep(self.center), ep(other.center)).is_eq()
            && k::cmp(ep(self.err), ep(other.err)).is_eq()
            && self.terms.len() == other.terms.len()
            && self
                .terms
                .iter()
                .zip(&other.terms)
                .all(|(&(id_a, ca), &(id_b, cb))| id_a == id_b && k::cmp(ep(ca), ep(cb)).is_eq())
    }
}

impl<F: EnclosureScalar> Eq for AffineForm<F> {}

impl<F: EnclosureScalar> AffineForm<F> {
    /// Construct an empty affine form representing the empty set $\emptyset$.
    #[inline]
    pub fn empty() -> Self {
        Self {
            center: k::zero::<F>(),
            terms: Vec::new(),
            err: k::zero::<F>(),
            empty: true,
        }
    }

    /// Construct an unbounded affine form enclosing $(-\infty, +\infty)$.
    #[inline]
    pub fn entire() -> Self {
        Self {
            center: k::zero::<F>(),
            terms: Vec::new(),
            err: k::infinity::<F>(false),
            empty: false,
        }
    }

    /// Construct an exact constant affine form with zero noise terms and zero error.
    ///
    /// # Errors
    ///
    /// Rejects NaN and infinite values via [`Interval::point`].
    pub fn constant(value: F) -> Result<Self, EnclosureError> {
        let _ = Interval::point(value)?;

        Ok(Self {
            center: value,
            terms: Vec::new(),
            err: k::zero::<F>(),
            empty: false,
        })
    }

    /// Construct an uncorrelated affine form enclosing `interval` with its
    /// half-width placed in the lumped error radius.
    pub fn from_interval(interval: Interval<F>) -> Self {
        if interval.is_empty() {
            return Self::empty();
        }

        match split_interval(interval) {
            Some((mid, rad)) => Self {
                center: mid,
                terms: Vec::new(),
                err: rad,
                empty: false,
            },
            None => Self::entire(),
        }
    }

    /// Construct a correlated affine form representing a bounded `interval`
    /// along noise symbol `id`: `mid + rad * eps_id + residual_err`.
    ///
    /// Because `mid` and `rad` are representable floats satisfying
    /// `interval ⊆ [mid - rad, mid + rad]`, any 0.5-ULP rounding slack is
    /// already absorbed upward into `rad`, giving zero residual `err`.
    ///
    /// # Errors
    ///
    /// Rejects empty or unbounded intervals.
    pub fn from_interval_with_id(
        id: NoiseId,
        interval: Interval<F>,
    ) -> Result<Self, EnclosureError> {
        if interval.is_empty() {
            return Err(EnclosureError::Empty);
        }

        let (mid, rad) = split_interval(interval).ok_or(EnclosureError::OutsideDomain)?;

        if !ep_is_finite(mid) || !ep_is_finite(rad) {
            return Err(EnclosureError::OutsideDomain);
        }

        let terms = if ep_is_zero(rad) {
            Vec::new()
        } else {
            vec![(id, rad)]
        };

        Ok(Self {
            center: mid,
            terms,
            err: k::zero::<F>(),
            empty: false,
        })
    }

    /// Construct `domains.len()` independent correlated affine forms assigned
    /// sequential symbols `NoiseId(0)..NoiseId(domains.len() as u32)`.
    ///
    /// # Errors
    ///
    /// Rejects any empty or unbounded axis domain, or more than `u32::MAX` dimensions.
    pub fn from_box(domains: &[Interval<F>]) -> Result<Vec<Self>, EnclosureError> {
        let mut alloc = NoiseAllocator::new();

        alloc.variables(domains)
    }

    /// Whether this form represents the empty set.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.empty
    }

    /// Whether this form has a finite center and finite error radius.
    #[inline]
    #[must_use]
    pub fn is_bounded(&self) -> bool {
        !self.empty && ep_is_finite(self.center) && ep_is_finite(self.err)
    }

    /// Central value $x_0$.
    #[inline]
    #[must_use]
    pub const fn center(&self) -> F {
        self.center
    }

    /// Borrow the sparse sorted slice of correlated noise terms `(NoiseId, coeff)`.
    #[inline]
    #[must_use]
    pub fn terms(&self) -> &[(NoiseId, F)] {
        &self.terms
    }

    /// Number of active correlated noise symbols currently stored.
    #[inline]
    #[must_use]
    pub fn term_count(&self) -> usize {
        self.terms.len()
    }

    /// Non-negative lumped outward-rounded error radius $r \ge 0$.
    #[inline]
    #[must_use]
    pub const fn error_radius(&self) -> F {
        self.err
    }

    /// Upward-rounded total deviation radius $R = r + \sum_i |x_i|$ inside an active [`Batch`].
    #[inline]
    fn total_radius_in_batch(&self, batch: &Batch) -> F {
        let mut rad = self.err;

        for &(_, coeff) in &self.terms {
            rad = add_up(batch, rad, ep_abs(coeff));
        }

        rad
    }

    /// Upward-rounded total deviation radius $R = r + \sum_i |x_i|$.
    #[inline]
    #[must_use]
    pub fn total_radius(&self) -> F {
        if self.empty {
            return k::zero::<F>();
        }

        Batch::run(|batch| self.total_radius_in_batch(batch))
    }

    /// Certified outward-rounded interval enclosure $[x_0 - R, x_0 + R]$
    /// where $R = r + \sum_i |x_i|$.
    pub fn interval_bounds(&self) -> Interval<F> {
        if self.empty {
            return Interval::empty();
        }

        if !ep_is_finite(self.center) || !ep_is_finite(self.err) {
            return Interval::entire();
        }

        Batch::run(|batch| {
            let rad = self.total_radius_in_batch(batch);

            if !ep_is_finite(rad) {
                return Interval::entire();
            }

            let c = ep(self.center);
            let r = ep(rad);
            let lo = batch.calculate((c, c), (r, r), Operation::Sub).0;
            let hi = batch.calculate((c, c), (r, r), Operation::Add).1;

            Interval::from_endpoints(Some((lo, hi))).unwrap_or_else(|_| Interval::entire())
        })
    }

    /// Alias for [`Self::interval_bounds`].
    #[inline]
    pub fn enclosure(&self) -> Interval<F> {
        self.interval_bounds()
    }

    /// Evaluate the affine form at an explicit assignment of noise symbols
    /// `eps` (entries `(id, val)` with `val ∈ [-1, 1]`). Any noise symbol
    /// present in `self` but absent from `eps` ranges over `[-1, 1]`.
    ///
    /// # Errors
    ///
    /// Rejects non-finite values or noise assignments outside `[-1, 1]`.
    pub fn eval_at(&self, eps: &[(NoiseId, F)]) -> Result<Interval<F>, EnclosureError> {
        let unit = (-Interval::<F>::ONE).hull(Interval::ONE);

        for &(_, val) in eps {
            let pt = Interval::point(val)?;

            if !pt.is_subset_of(unit) {
                return Err(EnclosureError::OutsideDomain);
            }
        }

        if self.empty {
            return Ok(Interval::empty());
        }

        if !self.is_bounded() {
            return Ok(Interval::entire());
        }

        Ok(Batch::run(|batch| {
            let mut acc = Interval::point(self.center).unwrap_or_else(|_| Interval::entire());

            for &(id, coeff) in &self.terms {
                let c_iv = Interval::point(coeff).unwrap_or_else(|_| Interval::entire());

                if let Some(&(_, v)) = eps.iter().find(|&&(eid, _)| eid == id) {
                    let v_iv = Interval::point(v).unwrap_or_else(|_| Interval::entire());
                    acc = batch.add(acc, batch.mul(c_iv, v_iv));
                } else {
                    let mag = ep_abs(coeff);
                    let sym = Interval::from_endpoints(Some((ep(ep_neg(mag)), ep(mag))))
                        .unwrap_or_else(|_| Interval::entire());
                    acc = batch.add(acc, sym);
                }
            }

            if !ep_is_zero(self.err) {
                let e_iv = Interval::from_endpoints(Some((ep(ep_neg(self.err)), ep(self.err))))
                    .unwrap_or_else(|_| Interval::entire());
                acc = batch.add(acc, e_iv);
            }

            acc
        }))
    }

    /// Condense the noise representation to at most `max_terms` correlated
    /// symbols by folding the smallest-magnitude terms upward into `err`.
    ///
    /// Preserves strict soundness (`old_range ⊆ new_range`) and ascending
    /// [`NoiseId`] order.
    pub fn condense(&mut self, max_terms: usize) {
        if self.empty || self.terms.len() <= max_terms {
            return;
        }

        if max_terms == 0 {
            let total = self.total_radius();
            self.terms.clear();
            self.err = total;
            return;
        }

        // Find the `max_terms` largest magnitudes via index sorting.
        let mut order: Vec<usize> = (0..self.terms.len()).collect();
        order.sort_unstable_by(|&a, &b| {
            k::cmp(
                k::abs_bits(ep(self.terms[b].1)),
                k::abs_bits(ep(self.terms[a].1)),
            )
        });

        let mut keep = vec![false; self.terms.len()];

        for &idx in &order[..max_terms] {
            keep[idx] = true;
        }

        Batch::run(|batch| {
            let mut err = self.err;
            let mut write = 0_usize;

            for read in 0..self.terms.len() {
                if keep[read] {
                    self.terms[write] = self.terms[read];
                    write += 1;
                } else {
                    err = add_up(batch, err, ep_abs(self.terms[read].1));
                }
            }

            self.terms.truncate(write);
            self.err = err;
        });
    }

    /// Fold every noise term with `|coeff| <= threshold` upward into `err`.
    pub fn condense_below(&mut self, threshold: F) {
        if self.empty || !ep_is_finite(threshold) {
            return;
        }

        let thresh_ep = k::abs_bits(ep(threshold));

        Batch::run(|batch| {
            let mut err = self.err;
            let mut write = 0_usize;

            for read in 0..self.terms.len() {
                let (_, coeff) = self.terms[read];

                if k::cmp(k::abs_bits(ep(coeff)), thresh_ep).is_le() {
                    err = add_up(batch, err, ep_abs(coeff));
                } else {
                    self.terms[write] = self.terms[read];
                    write += 1;
                }
            }

            self.terms.truncate(write);
            self.err = err;
        });
    }

    /// Promote the lumped error radius `self.err` into a fresh correlated symbol
    /// `id` (resetting `self.err` to zero) if `self.err` is finite and positive
    /// and `id` is not already present in `self.terms`.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::OutsideDomain`] if `id` already exists in
    /// `self.terms` or `self` is unbounded.
    pub fn promote_error_to_symbol(&mut self, id: NoiseId) -> Result<(), EnclosureError> {
        if self.empty || ep_is_zero(self.err) {
            return Ok(());
        }

        if !ep_is_finite(self.err) {
            return Err(EnclosureError::OutsideDomain);
        }

        match self.terms.binary_search_by_key(&id, |&(tid, _)| tid) {
            Ok(_) => Err(EnclosureError::OutsideDomain),
            Err(pos) => {
                let r = self.err;
                self.terms.insert(pos, (id, r));
                self.err = k::zero::<F>();
                Ok(())
            }
        }
    }

    #[inline]
    fn set_empty(&mut self) {
        self.center = k::zero::<F>();
        self.terms.clear();
        self.err = k::zero::<F>();
        self.empty = true;
    }

    #[inline]
    fn set_entire(&mut self) {
        self.center = k::zero::<F>();
        self.terms.clear();
        self.err = k::infinity::<F>(false);
        self.empty = false;
    }

    /// Add an uncorrelated interval perturbation directly into this form.
    pub fn add_interval(&self, delta: Interval<F>) -> Self {
        if self.empty || delta.is_empty() {
            return Self::empty();
        }

        if !self.is_bounded() {
            return Self::entire();
        }

        let Some((d_mid, d_rad)) = split_interval(delta) else {
            return Self::entire();
        };

        Batch::run(|batch| {
            let sum = batch.calculate(
                (ep(self.center), ep(self.center)),
                (ep(d_mid), ep(d_mid)),
                Operation::Add,
            );
            let Some((c_new, c_err)) = split_endpoints_in_batch(batch, sum.0, sum.1) else {
                return Self::entire();
            };
            let err = add_up(batch, add_up(batch, self.err, d_rad), c_err);

            Self {
                center: c_new,
                terms: self.terms.clone(),
                err,
                empty: false,
            }
        })
    }

    /// Exact negation `-self` (zero rounding error).
    pub fn neg_into(&self, out: &mut Self) {
        if self.empty {
            out.set_empty();
            return;
        }

        out.empty = false;
        out.center = if ep_is_finite(self.center) {
            ep_neg(self.center)
        } else {
            self.center
        };
        out.err = self.err;
        out.terms.clear();
        out.terms
            .extend(self.terms.iter().map(|&(id, c)| (id, ep_neg(c))));
    }

    /// Scale `self` by a finite scalar `factor` into `out`, reusing `out`'s
    /// term storage for zero warm-loop heap allocations.
    ///
    /// # Errors
    ///
    /// Rejects NaN or infinite `factor`.
    pub fn scale_into(&self, factor: F, out: &mut Self) -> Result<(), EnclosureError> {
        let _ = Interval::point(factor)?;

        if self.empty {
            out.set_empty();
            return Ok(());
        }

        if !self.is_bounded() {
            if ep_is_zero(factor) {
                out.empty = false;
                out.center = k::zero::<F>();
                out.terms.clear();
                out.err = k::zero::<F>();
            } else {
                out.set_entire();
            }

            return Ok(());
        }

        if ep_is_zero(factor) {
            out.empty = false;
            out.center = k::zero::<F>();
            out.terms.clear();
            out.err = k::zero::<F>();
            return Ok(());
        }

        let abs_f = ep_abs(factor);

        Batch::run(|batch| {
            let ef = (ep(factor), ep(factor));
            let c_prod = batch.calculate((ep(self.center), ep(self.center)), ef, Operation::Mul);
            let Some((c_new, c_err)) = split_endpoints_in_batch(batch, c_prod.0, c_prod.1) else {
                out.set_entire();
                return;
            };

            let mut err = add_up(batch, mul_up(batch, abs_f, self.err), c_err);
            out.terms.clear();

            for &(id, coeff) in &self.terms {
                let prod = batch.calculate((ep(coeff), ep(coeff)), ef, Operation::Mul);
                let Some((m, d)) = split_endpoints_in_batch(batch, prod.0, prod.1) else {
                    out.set_entire();
                    return;
                };

                err = add_up(batch, err, d);

                if !ep_is_zero(m) {
                    out.terms.push((id, m));
                }
            }

            out.empty = false;
            out.center = c_new;
            out.err = err;
        });

        Ok(())
    }

    /// Scale `self` by a finite scalar `factor`.
    ///
    /// # Errors
    ///
    /// Rejects NaN or infinite `factor`.
    pub fn scale(&self, factor: F) -> Result<Self, EnclosureError> {
        let mut out = Self {
            center: k::zero::<F>(),
            terms: Vec::with_capacity(self.terms.len()),
            err: k::zero::<F>(),
            empty: false,
        };
        self.scale_into(factor, &mut out)?;

        Ok(out)
    }

    /// Scale `self` by an [`Interval<F>`] factor, folding the interval width
    /// contribution outward into `err`.
    pub fn scale_interval(&self, factor: Interval<F>) -> Self {
        if self.empty || factor.is_empty() {
            return Self::empty();
        }

        if !self.is_bounded() {
            return if factor == Interval::ZERO {
                Self {
                    center: k::zero::<F>(),
                    terms: Vec::new(),
                    err: k::zero::<F>(),
                    empty: false,
                }
            } else {
                Self::entire()
            };
        }

        let Some((f_mid, f_rad)) = split_interval(factor) else {
            return Self::entire();
        };

        let Ok(mut scaled) = self.scale(f_mid) else {
            return Self::entire();
        };

        if !ep_is_zero(f_rad) {
            let x_mag = self
                .interval_bounds()
                .magnitude()
                .unwrap_or_else(|| k::infinity::<F>(false));

            Batch::run(|batch| {
                scaled.err = add_up(batch, scaled.err, mul_up(batch, f_rad, x_mag));
            });
        }

        scaled
    }

    /// Outward-rounded sum or difference `self +/- rhs` into `out`, reusing
    /// `out`'s term buffer for zero warm-loop heap allocations.
    fn add_sub_into(&self, rhs: &Self, sub: bool, out: &mut Self) {
        if self.empty || rhs.empty {
            out.set_empty();
            return;
        }

        if !self.is_bounded() || !rhs.is_bounded() {
            out.set_entire();
            return;
        }

        let op = if sub { Operation::Sub } else { Operation::Add };

        Batch::run(|batch| {
            let c_iv = batch.calculate(
                (ep(self.center), ep(self.center)),
                (ep(rhs.center), ep(rhs.center)),
                op,
            );
            let Some((c_new, c_err)) = split_endpoints_in_batch(batch, c_iv.0, c_iv.1) else {
                out.set_entire();
                return;
            };

            let mut err = add_up(batch, add_up(batch, self.err, rhs.err), c_err);
            out.terms.clear();

            let mut i = 0_usize;
            let mut j = 0_usize;
            let a = &self.terms;
            let b = &rhs.terms;

            while i < a.len() && j < b.len() {
                match a[i].0.cmp(&b[j].0) {
                    Ordering::Less => {
                        out.terms.push(a[i]);
                        i += 1;
                    }
                    Ordering::Greater => {
                        let (id, coeff) = b[j];
                        out.terms
                            .push((id, if sub { ep_neg(coeff) } else { coeff }));
                        j += 1;
                    }
                    Ordering::Equal => {
                        let id = a[i].0;
                        let iv =
                            batch.calculate((ep(a[i].1), ep(a[i].1)), (ep(b[j].1), ep(b[j].1)), op);
                        let Some((m, d)) = split_endpoints_in_batch(batch, iv.0, iv.1) else {
                            out.set_entire();
                            return;
                        };

                        err = add_up(batch, err, d);

                        if !ep_is_zero(m) {
                            out.terms.push((id, m));
                        }

                        i += 1;
                        j += 1;
                    }
                }
            }

            if i < a.len() {
                out.terms.extend_from_slice(&a[i..]);
            }

            if j < b.len() {
                if sub {
                    out.terms
                        .extend(b[j..].iter().map(|&(id, c)| (id, ep_neg(c))));
                } else {
                    out.terms.extend_from_slice(&b[j..]);
                }
            }

            out.empty = false;
            out.center = c_new;
            out.err = err;
        });
    }

    /// Outward-rounded addition `self + rhs` into `out` (reusing `out`'s buffer).
    pub fn add_into(&self, rhs: &Self, out: &mut Self) {
        self.add_sub_into(rhs, false, out);
    }

    /// Outward-rounded subtraction `self - rhs` into `out` (reusing `out`'s buffer).
    pub fn sub_into(&self, rhs: &Self, out: &mut Self) {
        self.add_sub_into(rhs, true, out);
    }

    /// Outward-rounded affine multiplication `self * rhs` into `out` (reusing
    /// `out`'s term storage for zero warm-loop heap allocations).
    pub fn mul_into(&self, rhs: &Self, out: &mut Self) {
        if self.empty || rhs.empty {
            out.set_empty();
            return;
        }

        if !self.is_bounded() || !rhs.is_bounded() {
            out.set_entire();
            return;
        }

        Batch::run(|batch| {
            let x0 = ep(self.center);
            let y0 = ep(rhs.center);
            let c_prod = batch.calculate((x0, x0), (y0, y0), Operation::Mul);
            let Some((c_new, c_err)) = split_endpoints_in_batch(batch, c_prod.0, c_prod.1) else {
                out.set_entire();
                return;
            };

            let rx = self.total_radius_in_batch(batch);
            let ry = rhs.total_radius_in_batch(batch);
            let quad = mul_up(batch, rx, ry);
            let lin_err = add_up(
                batch,
                mul_up(batch, ep_abs(self.center), rhs.err),
                mul_up(batch, ep_abs(rhs.center), self.err),
            );
            let mut err = add_up(batch, add_up(batch, c_err, lin_err), quad);

            out.terms.clear();

            let mut i = 0_usize;
            let mut j = 0_usize;
            let a = &self.terms;
            let b = &rhs.terms;

            while i < a.len() && j < b.len() {
                match a[i].0.cmp(&b[j].0) {
                    Ordering::Less => {
                        let (id, xi) = a[i];
                        let prod = batch.calculate((ep(xi), ep(xi)), (y0, y0), Operation::Mul);
                        let Some((m, d)) = split_endpoints_in_batch(batch, prod.0, prod.1) else {
                            out.set_entire();
                            return;
                        };

                        err = add_up(batch, err, d);

                        if !ep_is_zero(m) {
                            out.terms.push((id, m));
                        }

                        i += 1;
                    }
                    Ordering::Greater => {
                        let (id, yj) = b[j];
                        let prod = batch.calculate((x0, x0), (ep(yj), ep(yj)), Operation::Mul);
                        let Some((m, d)) = split_endpoints_in_batch(batch, prod.0, prod.1) else {
                            out.set_entire();
                            return;
                        };

                        err = add_up(batch, err, d);

                        if !ep_is_zero(m) {
                            out.terms.push((id, m));
                        }

                        j += 1;
                    }
                    Ordering::Equal => {
                        let id = a[i].0;
                        let xi = ep(a[i].1);
                        let yj = ep(b[j].1);
                        let p1 = batch.calculate((x0, x0), (yj, yj), Operation::Mul);
                        let p2 = batch.calculate((y0, y0), (xi, xi), Operation::Mul);
                        let sum = batch.calculate(p1, p2, Operation::Add);
                        let Some((m, d)) = split_endpoints_in_batch(batch, sum.0, sum.1) else {
                            out.set_entire();
                            return;
                        };

                        err = add_up(batch, err, d);

                        if !ep_is_zero(m) {
                            out.terms.push((id, m));
                        }

                        i += 1;
                        j += 1;
                    }
                }
            }

            while i < a.len() {
                let (id, xi) = a[i];
                let prod = batch.calculate((ep(xi), ep(xi)), (y0, y0), Operation::Mul);
                let Some((m, d)) = split_endpoints_in_batch(batch, prod.0, prod.1) else {
                    out.set_entire();
                    return;
                };

                err = add_up(batch, err, d);

                if !ep_is_zero(m) {
                    out.terms.push((id, m));
                }

                i += 1;
            }

            while j < b.len() {
                let (id, yj) = b[j];
                let prod = batch.calculate((x0, x0), (ep(yj), ep(yj)), Operation::Mul);
                let Some((m, d)) = split_endpoints_in_batch(batch, prod.0, prod.1) else {
                    out.set_entire();
                    return;
                };

                err = add_up(batch, err, d);

                if !ep_is_zero(m) {
                    out.terms.push((id, m));
                }

                j += 1;
            }

            out.empty = false;
            out.center = c_new;
            out.err = err;
        });
    }

    /// Outward-rounded squaring `self^2` exploiting $u^2 \in [0, R_x^2]$, which
    /// halves the quadratic error radius relative to general `self * self`.
    pub fn sqr(&self) -> Self {
        if self.empty {
            return Self::empty();
        }

        if !self.is_bounded() {
            return Self::entire();
        }

        Batch::run(|batch| {
            let x0 = ep(self.center);
            let rx = self.total_radius_in_batch(batch);
            let r2_hi = mul_up(batch, rx, rx);

            if !ep_is_finite(r2_hi) {
                return Self::entire();
            }

            // u^2 lies in [0, r2_hi] = u2_mid + [-u2_rad, +u2_rad].
            let u2_iv = Interval::from_endpoints(Some((k::zero(), ep(r2_hi))))
                .unwrap_or_else(|_| Interval::entire());
            let Some((u2_mid, u2_rad)) = split_interval(u2_iv) else {
                return Self::entire();
            };

            let x0_sq = batch.calculate((x0, x0), (x0, x0), Operation::Mul);
            let c_iv = batch.calculate(x0_sq, (ep(u2_mid), ep(u2_mid)), Operation::Add);
            let Some((c_new, c_err)) = split_endpoints_in_batch(batch, c_iv.0, c_iv.1) else {
                return Self::entire();
            };

            let two = ep(int_interval::<F>(2).lower().unwrap_or_else(k::zero));
            let two_x0 = batch.calculate((two, two), (x0, x0), Operation::Mul);
            let two_abs_x0 = mul_up(batch, two.to_float(), ep_abs(self.center));
            let mut err = add_up(
                batch,
                add_up(batch, c_err, u2_rad),
                mul_up(batch, two_abs_x0, self.err),
            );

            let mut terms = Vec::with_capacity(self.terms.len());

            for &(id, xi) in &self.terms {
                let prod = batch.calculate(two_x0, (ep(xi), ep(xi)), Operation::Mul);
                let Some((m, d)) = split_endpoints_in_batch(batch, prod.0, prod.1) else {
                    return Self::entire();
                };

                err = add_up(batch, err, d);

                if !ep_is_zero(m) {
                    terms.push((id, m));
                }
            }

            Self {
                center: c_new,
                terms,
                err,
                empty: false,
            }
        })
    }

    /// Alias for [`Self::sqr`].
    #[inline]
    pub fn square(&self) -> Self {
        self.sqr()
    }

    /// Apply a certified univariate affine linearization
    /// `f(x) ∈ alpha * x + zeta + [-delta, +delta]` (valid for all `x ∈ self.interval_bounds()`)
    /// to `self` with outward-rounded accumulation of all coefficient rounding errors.
    fn apply_affine(&self, alpha: F, zeta: F, delta: F) -> Self {
        if self.empty {
            return Self::empty();
        }

        if !self.is_bounded() || !ep_is_finite(alpha) || !ep_is_finite(zeta) || !ep_is_finite(delta)
        {
            return Self::entire();
        }

        let abs_alpha = ep_abs(alpha);

        Batch::run(|batch| {
            let ea = (ep(alpha), ep(alpha));
            let ax0 = batch.calculate(ea, (ep(self.center), ep(self.center)), Operation::Mul);
            let c_iv = batch.calculate(ax0, (ep(zeta), ep(zeta)), Operation::Add);
            let Some((c_new, c_err)) = split_endpoints_in_batch(batch, c_iv.0, c_iv.1) else {
                return Self::entire();
            };

            let mut err = add_up(
                batch,
                add_up(batch, c_err, delta),
                mul_up(batch, abs_alpha, self.err),
            );
            let mut terms = Vec::with_capacity(self.terms.len());

            for &(id, xi) in &self.terms {
                let prod = batch.calculate(ea, (ep(xi), ep(xi)), Operation::Mul);
                let Some((m, d)) = split_endpoints_in_batch(batch, prod.0, prod.1) else {
                    return Self::entire();
                };

                err = add_up(batch, err, d);

                if !ep_is_zero(m) {
                    terms.push((id, m));
                }
            }

            Self {
                center: c_new,
                terms,
                err,
                empty: false,
            }
        })
    }

    /// Outward-rounded multiplicative inverse `1 / self` using the specified
    /// [`AffineApprox`] linearization mode.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::DivisionByZero`] if `self.interval_bounds()`
    /// contains zero, or [`EnclosureError::OutsideDomain`] if unbounded.
    pub fn inv_with_mode(&self, mode: AffineApprox) -> Result<Self, EnclosureError> {
        if self.empty {
            return Ok(Self::empty());
        }

        let x_iv = self.interval_bounds();

        if x_iv.contains_zero() {
            return Err(EnclosureError::DivisionByZero);
        }

        let (a, b) = x_iv.bounds().ok_or(EnclosureError::Empty)?;

        if !ep_is_finite(a) || !ep_is_finite(b) {
            return Err(EnclosureError::OutsideDomain);
        }

        if k::cmp(ep(a), ep(b)).is_eq() {
            return Ok(Self::from_interval(x_iv.recip()?));
        }

        // Reduce negative intervals to positive via 1/(-x) = -(1/x).
        if k::negative(ep(b)) {
            let neg_self = -self;
            let inv_pos = neg_self.inv_with_mode(mode)?;

            return Ok(-inv_pos);
        }

        let a_pt = Interval::point(a)?;
        let b_pt = Interval::point(b)?;
        let inv_a = a_pt.recip()?;
        let inv_b = b_pt.recip()?;

        // Secant slope -1 / (a * b) for Chebyshev, or -1 / b^2 for MinRange.
        let alpha_iv = match mode {
            AffineApprox::Chebyshev => (-Interval::<F>::ONE).checked_div(a_pt * b_pt)?,
            AffineApprox::MinRange => (-Interval::<F>::ONE).checked_div(b_pt.square())?,
        };
        let alpha = alpha_iv.midpoint().ok_or(EnclosureError::OutsideDomain)?;
        let alpha_pt = Interval::point(alpha)?;

        // Residual g(x) = 1/x - alpha * x is strictly convex on [a, b] > 0.
        // Its extrema on [a, b] occur at a, b, and u* = sqrt(-1 / alpha) if in [a, b].
        let mut g_iv = (inv_a - alpha_pt * a_pt).hull(inv_b - alpha_pt * b_pt);

        if k::negative(ep(alpha)) {
            let u_cand = (-Interval::<F>::ONE).checked_div(alpha_pt)?.sqrt()?;
            let u_iv = u_cand.intersection(x_iv);

            if !u_iv.is_empty() {
                g_iv = g_iv.hull(u_iv.recip()? - alpha_pt * u_iv);
            }
        }

        let (zeta, delta) = split_interval(g_iv).ok_or(EnclosureError::OutsideDomain)?;

        Ok(self.apply_affine(alpha, zeta, delta))
    }

    /// Outward-rounded multiplicative inverse `1 / self` using Chebyshev linearization.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::DivisionByZero`] if `self.interval_bounds()`
    /// contains zero, or [`EnclosureError::OutsideDomain`] if unbounded.
    #[inline]
    pub fn inv(&self) -> Result<Self, EnclosureError> {
        self.inv_with_mode(AffineApprox::Chebyshev)
    }

    /// Alias for [`Self::inv`].
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::DivisionByZero`] if `self.interval_bounds()`
    /// contains zero, or [`EnclosureError::OutsideDomain`] if unbounded.
    #[inline]
    pub fn recip(&self) -> Result<Self, EnclosureError> {
        self.inv()
    }

    /// Outward-rounded division `self / rhs` exploiting the exact residual
    /// decomposition `x / y = q + (x - q * y) * (1 / y)` with `q = mid(x0 / y0)`.
    ///
    /// This preserves linear correlation cancellation whenever `self` and `rhs`
    /// share noise symbols (yielding exact `1` for `x / x`).
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::DivisionByZero`] if `rhs.interval_bounds()`
    /// contains zero, or [`EnclosureError::OutsideDomain`] if unbounded.
    pub fn div(&self, rhs: &Self) -> Result<Self, EnclosureError> {
        if self.empty || rhs.empty {
            return Ok(Self::empty());
        }

        let inv_y = rhs.inv()?;

        if !self.is_bounded() || !rhs.is_bounded() {
            return Ok(self * &inv_y);
        }

        let y0_pt = Interval::point(rhs.center)?;

        if y0_pt.contains_zero() {
            return Ok(self * &inv_y);
        }

        let x0_pt = Interval::point(self.center)?;
        let q_iv = x0_pt.checked_div(y0_pt)?;

        if let Some(q) = q_iv.midpoint()
            && ep_is_finite(q)
        {
            let qy = rhs.scale(q)?;
            let rem = self - &qy;
            let prod = &rem * &inv_y;

            return Ok(prod.add_interval(Interval::point(q)?));
        }

        Ok(self * &inv_y)
    }

    /// Alias for [`Self::div`].
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::DivisionByZero`] if `rhs.interval_bounds()`
    /// contains zero, or [`EnclosureError::OutsideDomain`] if unbounded.
    #[inline]
    pub fn checked_div(&self, rhs: &Self) -> Result<Self, EnclosureError> {
        self.div(rhs)
    }

    /// Outward-rounded square root `sqrt(self)` using the specified
    /// [`AffineApprox`] linearization mode.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::OutsideDomain`] if any enclosed value is
    /// negative or unbounded.
    pub fn sqrt_with_mode(&self, mode: AffineApprox) -> Result<Self, EnclosureError> {
        if self.empty {
            return Ok(Self::empty());
        }

        let x_iv = self.interval_bounds();
        let sqrt_x = x_iv.sqrt()?;
        let (a, b) = x_iv.bounds().ok_or(EnclosureError::Empty)?;

        if !ep_is_finite(a) || !ep_is_finite(b) {
            return Err(EnclosureError::OutsideDomain);
        }

        if k::cmp(ep(a), ep(b)).is_eq() {
            return Ok(Self::from_interval(sqrt_x));
        }

        let a_pt = Interval::point(a)?;
        let b_pt = Interval::point(b)?;
        let sq_a = a_pt.sqrt()?;
        let sq_b = b_pt.sqrt()?;
        let two = int_interval::<F>(2);
        let four = int_interval::<F>(4);

        // Cancellation-free secant slope 1 / (sqrt(a) + sqrt(b)), or MinRange slope 1 / (2 sqrt(b)).
        let alpha_iv = match mode {
            AffineApprox::Chebyshev => Interval::<F>::ONE.checked_div(sq_a + sq_b)?,
            AffineApprox::MinRange => Interval::<F>::ONE.checked_div(two * sq_b)?,
        };
        let alpha = alpha_iv.midpoint().ok_or(EnclosureError::OutsideDomain)?;
        let alpha_pt = Interval::point(alpha)?;

        // Residual g(x) = sqrt(x) - alpha * x is strictly concave on [a, b] >= 0.
        // Stationary point: 1 / (2 sqrt(u)) = alpha => u = 1 / (4 alpha^2).
        let mut g_iv = (sq_a - alpha_pt * a_pt).hull(sq_b - alpha_pt * b_pt);

        if !ep_is_zero(alpha) && !k::negative(ep(alpha)) {
            let u_cand = Interval::<F>::ONE.checked_div(four * alpha_pt.square())?;
            let u_iv = u_cand.intersection(x_iv);

            if !u_iv.is_empty() {
                g_iv = g_iv.hull(u_iv.sqrt()? - alpha_pt * u_iv);
            }
        }

        let (zeta, delta) = split_interval(g_iv).ok_or(EnclosureError::OutsideDomain)?;

        Ok(self.apply_affine(alpha, zeta, delta))
    }

    /// Outward-rounded square root `sqrt(self)` using Chebyshev linearization.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::OutsideDomain`] if any enclosed value is
    /// negative or unbounded.
    #[inline]
    pub fn sqrt(&self) -> Result<Self, EnclosureError> {
        self.sqrt_with_mode(AffineApprox::Chebyshev)
    }

    /// Outward-rounded natural exponential `exp(self)` using the specified
    /// [`AffineApprox`] linearization mode.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::OutsideDomain`] if unbounded or if the
    /// exponential range overflows to infinity.
    #[cfg(feature = "exact")]
    pub fn exp_with_mode(&self, mode: AffineApprox) -> Result<Self, EnclosureError> {
        if self.empty {
            return Ok(Self::empty());
        }

        let x_iv = self.interval_bounds();
        let (a, b) = x_iv.bounds().ok_or(EnclosureError::Empty)?;

        if !ep_is_finite(a) || !ep_is_finite(b) {
            return Err(EnclosureError::OutsideDomain);
        }

        let exp_x = x_iv.exp();

        if !exp_x.is_bounded() {
            return Ok(Self::from_interval(exp_x));
        }

        if k::cmp(ep(a), ep(b)).is_eq() {
            return Ok(Self::from_interval(exp_x));
        }

        let a_pt = Interval::point(a)?;
        let b_pt = Interval::point(b)?;
        let exp_a = a_pt.exp();
        let exp_b = b_pt.exp();
        let width_iv = b_pt - a_pt;

        // Cancellation-free secant slope e^a * expm1(b - a) / (b - a), or MinRange slope e^a.
        let alpha_iv = match mode {
            AffineApprox::Chebyshev => (exp_a * width_iv.exp_m1()).checked_div(width_iv)?,
            AffineApprox::MinRange => exp_a,
        };
        let alpha = alpha_iv.midpoint().ok_or(EnclosureError::OutsideDomain)?;
        let alpha_pt = Interval::point(alpha)?;

        // Residual g(x) = exp(x) - alpha * x is strictly convex everywhere.
        // Stationary point: exp(u) = alpha => u = ln(alpha).
        let mut g_iv = (exp_a - alpha_pt * a_pt).hull(exp_b - alpha_pt * b_pt);

        if !ep_is_zero(alpha) && !k::negative(ep(alpha)) {
            let u_cand = alpha_pt.ln()?;
            let u_iv = u_cand.intersection(x_iv);

            if !u_iv.is_empty() {
                g_iv = g_iv.hull(u_iv.exp() - alpha_pt * u_iv);
            }
        }

        let (zeta, delta) = split_interval(g_iv).ok_or(EnclosureError::OutsideDomain)?;

        Ok(self.apply_affine(alpha, zeta, delta))
    }

    /// Outward-rounded natural exponential `exp(self)` using Chebyshev linearization.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::OutsideDomain`] if unbounded.
    #[cfg(feature = "exact")]
    #[inline]
    pub fn exp(&self) -> Result<Self, EnclosureError> {
        self.exp_with_mode(AffineApprox::Chebyshev)
    }

    /// Outward-rounded natural logarithm `ln(self)` using the specified
    /// [`AffineApprox`] linearization mode.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::OutsideDomain`] if any enclosed value is
    /// `<= 0` or unbounded.
    #[cfg(feature = "exact")]
    pub fn ln_with_mode(&self, mode: AffineApprox) -> Result<Self, EnclosureError> {
        if self.empty {
            return Ok(Self::empty());
        }

        let x_iv = self.interval_bounds();
        let ln_x = x_iv.ln()?;
        let (a, b) = x_iv.bounds().ok_or(EnclosureError::Empty)?;

        if !ep_is_finite(a) || !ep_is_finite(b) {
            return Err(EnclosureError::OutsideDomain);
        }

        if k::cmp(ep(a), ep(b)).is_eq() {
            return Ok(Self::from_interval(ln_x));
        }

        let a_pt = Interval::point(a)?;
        let b_pt = Interval::point(b)?;
        let ln_a = a_pt.ln()?;
        let ln_b = b_pt.ln()?;
        let width_iv = b_pt - a_pt;

        // Cancellation-free secant slope ln1p((b - a) / a) / (b - a), or MinRange slope 1 / b.
        let alpha_iv = match mode {
            AffineApprox::Chebyshev => {
                let ratio = width_iv.checked_div(a_pt)?;
                ratio.ln_1p()?.checked_div(width_iv)?
            }
            AffineApprox::MinRange => b_pt.recip()?,
        };
        let alpha = alpha_iv.midpoint().ok_or(EnclosureError::OutsideDomain)?;
        let alpha_pt = Interval::point(alpha)?;

        // Residual g(x) = ln(x) - alpha * x is strictly concave on (0, +inf).
        // Stationary point: 1 / u = alpha => u = 1 / alpha.
        let mut g_iv = (ln_a - alpha_pt * a_pt).hull(ln_b - alpha_pt * b_pt);

        if !ep_is_zero(alpha) && !k::negative(ep(alpha)) {
            let u_cand = alpha_pt.recip()?;
            let u_iv = u_cand.intersection(x_iv);

            if !u_iv.is_empty() {
                g_iv = g_iv.hull(u_iv.ln()? - alpha_pt * u_iv);
            }
        }

        let (zeta, delta) = split_interval(g_iv).ok_or(EnclosureError::OutsideDomain)?;

        Ok(self.apply_affine(alpha, zeta, delta))
    }

    /// Outward-rounded natural logarithm `ln(self)` using Chebyshev linearization.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::OutsideDomain`] if any enclosed value is
    /// `<= 0` or unbounded.
    #[cfg(feature = "exact")]
    #[inline]
    pub fn ln(&self) -> Result<Self, EnclosureError> {
        self.ln_with_mode(AffineApprox::Chebyshev)
    }

    /// Outward-rounded sine `sin(self)` using exact Chebyshev linearization on
    /// strictly convex/concave intervals (with certified Interval Newton root
    /// isolation for the interior extremum) and 3rd-order certified Taylor
    /// linearization across inflection points.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::OutsideDomain`] if unbounded.
    #[cfg(feature = "exact")]
    pub fn sin(&self) -> Result<Self, EnclosureError> {
        if self.empty {
            return Ok(Self::empty());
        }

        let x_iv = self.interval_bounds();
        let (a, b) = x_iv.bounds().ok_or(EnclosureError::Empty)?;

        if !ep_is_finite(a) || !ep_is_finite(b) {
            return Err(EnclosureError::OutsideDomain);
        }

        let sin_x = x_iv.sin();

        if k::cmp(ep(a), ep(b)).is_eq() {
            return Ok(Self::from_interval(sin_x));
        }

        let candidate = if !sin_x.contains_zero() {
            // sin''(x) = -sin(x) has constant sign on [a, b]: exact Chebyshev secant!
            let a_pt = Interval::point(a)?;
            let b_pt = Interval::point(b)?;
            let sa = a_pt.sin();
            let sb = b_pt.sin();
            let alpha_iv = (sb - sa).checked_div(b_pt - a_pt)?;
            let alpha = alpha_iv.midpoint().ok_or(EnclosureError::OutsideDomain)?;
            let alpha_pt = Interval::point(alpha)?;

            // Isolate any stationary point cos(u) - alpha = 0 via certified Interval Newton.
            let mut u_iv = x_iv;

            if (u_iv.cos() - alpha_pt).contains_zero() {
                for _ in 0..10 {
                    let Some(m) = u_iv.midpoint() else {
                        break;
                    };
                    let m_pt = Interval::point(m)?;
                    let num = m_pt.cos() - alpha_pt;
                    let den = -u_iv.sin();
                    let Ok(step) = num.checked_div(den) else {
                        break;
                    };
                    let next = u_iv.intersection(m_pt - step);

                    if next.is_empty() || next == u_iv {
                        u_iv = next;
                        break;
                    }

                    u_iv = next;
                }
            } else {
                u_iv = Interval::empty();
            }

            let mut g_iv = (sa - alpha_pt * a_pt).hull(sb - alpha_pt * b_pt);

            if !u_iv.is_empty() {
                g_iv = g_iv.hull(u_iv.sin() - alpha_pt * u_iv);
            }

            let (zeta, delta) = split_interval(g_iv).ok_or(EnclosureError::OutsideDomain)?;

            self.apply_affine(alpha, zeta, delta)
        } else {
            // Inflection point lies inside [a, b]: 3rd-order centered Lagrange bound.
            let m = x_iv.midpoint().ok_or(EnclosureError::OutsideDomain)?;
            let m_pt = Interval::point(m)?;
            let delta_iv = x_iv - m_pt;
            let sm = m_pt.sin();
            let cm = m_pt.cos();
            let alpha = cm.midpoint().ok_or(EnclosureError::OutsideDomain)?;
            let alpha_pt = Interval::point(alpha)?;
            let half = Interval::<F>::ONE.checked_div(int_interval(2))?;
            let sixth = Interval::<F>::ONE.checked_div(int_interval(6))?;

            let g_iv = (sm - alpha_pt * m_pt) + (cm - alpha_pt) * delta_iv
                - (half * sm) * delta_iv.square()
                - (sixth * x_iv.cos()) * delta_iv.powi(3)?;

            let (zeta, delta) = split_interval(g_iv).ok_or(EnclosureError::OutsideDomain)?;

            self.apply_affine(alpha, zeta, delta)
        };

        // For wide domains where linearization exceeds the exact range width, fall back cleanly.
        let const_form = Self::from_interval(sin_x);

        if k::cmp(ep(candidate.total_radius()), ep(const_form.total_radius())).is_le() {
            Ok(candidate)
        } else {
            Ok(const_form)
        }
    }

    /// Outward-rounded cosine `cos(self)` using exact Chebyshev linearization
    /// on strictly convex/concave intervals (with certified Interval Newton
    /// root isolation) and 3rd-order certified Taylor linearization across
    /// inflection points.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::OutsideDomain`] if unbounded.
    #[cfg(feature = "exact")]
    pub fn cos(&self) -> Result<Self, EnclosureError> {
        if self.empty {
            return Ok(Self::empty());
        }

        let x_iv = self.interval_bounds();
        let (a, b) = x_iv.bounds().ok_or(EnclosureError::Empty)?;

        if !ep_is_finite(a) || !ep_is_finite(b) {
            return Err(EnclosureError::OutsideDomain);
        }

        let cos_x = x_iv.cos();

        if k::cmp(ep(a), ep(b)).is_eq() {
            return Ok(Self::from_interval(cos_x));
        }

        let candidate = if !cos_x.contains_zero() {
            // cos''(x) = -cos(x) has constant sign on [a, b]: exact Chebyshev secant!
            let a_pt = Interval::point(a)?;
            let b_pt = Interval::point(b)?;
            let ca = a_pt.cos();
            let cb = b_pt.cos();
            let alpha_iv = (cb - ca).checked_div(b_pt - a_pt)?;
            let alpha = alpha_iv.midpoint().ok_or(EnclosureError::OutsideDomain)?;
            let alpha_pt = Interval::point(alpha)?;

            // Isolate any stationary point -sin(u) - alpha = 0 via certified Interval Newton.
            let mut u_iv = x_iv;

            if (-u_iv.sin() - alpha_pt).contains_zero() {
                for _ in 0..10 {
                    let Some(m) = u_iv.midpoint() else {
                        break;
                    };
                    let m_pt = Interval::point(m)?;
                    let num = -m_pt.sin() - alpha_pt;
                    let den = -u_iv.cos();
                    let Ok(step) = num.checked_div(den) else {
                        break;
                    };
                    let next = u_iv.intersection(m_pt - step);

                    if next.is_empty() || next == u_iv {
                        u_iv = next;
                        break;
                    }

                    u_iv = next;
                }
            } else {
                u_iv = Interval::empty();
            }

            let mut g_iv = (ca - alpha_pt * a_pt).hull(cb - alpha_pt * b_pt);

            if !u_iv.is_empty() {
                g_iv = g_iv.hull(u_iv.cos() - alpha_pt * u_iv);
            }

            let (zeta, delta) = split_interval(g_iv).ok_or(EnclosureError::OutsideDomain)?;

            self.apply_affine(alpha, zeta, delta)
        } else {
            // Inflection point lies inside [a, b]: 3rd-order centered Lagrange bound.
            let m = x_iv.midpoint().ok_or(EnclosureError::OutsideDomain)?;
            let m_pt = Interval::point(m)?;
            let delta_iv = x_iv - m_pt;
            let sm = m_pt.sin();
            let cm = m_pt.cos();
            let neg_sm = -sm;
            let alpha = neg_sm.midpoint().ok_or(EnclosureError::OutsideDomain)?;
            let alpha_pt = Interval::point(alpha)?;
            let half = Interval::<F>::ONE.checked_div(int_interval(2))?;
            let sixth = Interval::<F>::ONE.checked_div(int_interval(6))?;

            let g_iv = (cm - alpha_pt * m_pt) + (neg_sm - alpha_pt) * delta_iv
                - (half * cm) * delta_iv.square()
                + (sixth * x_iv.sin()) * delta_iv.powi(3)?;

            let (zeta, delta) = split_interval(g_iv).ok_or(EnclosureError::OutsideDomain)?;

            self.apply_affine(alpha, zeta, delta)
        };

        let const_form = Self::from_interval(cos_x);

        if k::cmp(ep(candidate.total_radius()), ep(const_form.total_radius())).is_le() {
            Ok(candidate)
        } else {
            Ok(const_form)
        }
    }
}

impl<F: EnclosureScalar> Neg for &AffineForm<F> {
    type Output = AffineForm<F>;

    fn neg(self) -> Self::Output {
        let mut out = AffineForm {
            center: k::zero::<F>(),
            terms: Vec::with_capacity(self.terms.len()),
            err: k::zero::<F>(),
            empty: false,
        };
        self.neg_into(&mut out);

        out
    }
}

impl<F: EnclosureScalar> Neg for AffineForm<F> {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self {
        -&self
    }
}

impl<F: EnclosureScalar> Add for &AffineForm<F> {
    type Output = AffineForm<F>;

    fn add(self, rhs: Self) -> Self::Output {
        let mut out = AffineForm {
            center: k::zero::<F>(),
            terms: Vec::with_capacity(self.terms.len().max(rhs.terms.len())),
            err: k::zero::<F>(),
            empty: false,
        };
        self.add_into(rhs, &mut out);

        out
    }
}

impl<F: EnclosureScalar> Add for AffineForm<F> {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self {
        &self + &rhs
    }
}

impl<F: EnclosureScalar> Sub for &AffineForm<F> {
    type Output = AffineForm<F>;

    fn sub(self, rhs: Self) -> Self::Output {
        let mut out = AffineForm {
            center: k::zero::<F>(),
            terms: Vec::with_capacity(self.terms.len().max(rhs.terms.len())),
            err: k::zero::<F>(),
            empty: false,
        };
        self.sub_into(rhs, &mut out);

        out
    }
}

impl<F: EnclosureScalar> Sub for AffineForm<F> {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        &self - &rhs
    }
}

impl<F: EnclosureScalar> Mul for &AffineForm<F> {
    type Output = AffineForm<F>;

    fn mul(self, rhs: Self) -> Self::Output {
        let mut out = AffineForm {
            center: k::zero::<F>(),
            terms: Vec::with_capacity(self.terms.len().max(rhs.terms.len())),
            err: k::zero::<F>(),
            empty: false,
        };
        self.mul_into(rhs, &mut out);

        out
    }
}

impl<F: EnclosureScalar> Mul for AffineForm<F> {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        &self * &rhs
    }
}

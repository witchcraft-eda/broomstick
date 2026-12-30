//! Hyperbolic-cross sparse multi-index truncation for multivariate Taylor models.
//!
//! Total-degree truncation $|\alpha|_1 \le q$ grows combinatorially as
//! $\binom{D + q}{q}$ with dimension $D$. Hyperbolic-cross truncation retains
//! only monomials satisfying:
//!
//! $$\prod_{j=0}^{D-1} (\alpha_j + 1) \le q + 1$$
//!
//! preserving full 1D degree-$q$ terms along every axis and low-order
//! interactions while discarding high-order cross terms rigorously into the
//! outward-rounded interval remainder. Because any multi-index with $s$ active
//! axes has $\prod (\alpha_j + 1) \ge 2^s$, at most $\lfloor \log_2(q + 1) \rfloor$
//! coordinates are ever nonzero simultaneously, enabling compact sparse
//! evaluation at moderate-to-high dimensions ($D = 10..100+$).
//!
//! Pure `#![no_std]` (`alloc`-backed) with `#![forbid(unsafe_code)]`.
#![forbid(unsafe_code)]

use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;
use core::ops::{Add, Mul, Neg, Sub};

use crate::hardware::Batch;
use crate::{EnclosureError, EnclosureScalar, Interval, kernel as k};

use super::table::{
    MonomialTable, binom_usize, scale_by_monomial_unit, scale_unit_even, scale_unit_odd,
    with_interval_buf,
};
use super::{MultiTaylorModel, split_coeff, split_coeff_in_batch};

/// Compute the hyperbolic-cross index $\prod_{j} (\alpha_j + 1)$ of an
/// exponent vector, returning `None` on `usize` overflow.
#[inline]
#[must_use]
pub fn hyperbolic_cross_index(exponents: &[u8]) -> Option<usize> {
    let mut prod = 1_usize;

    for &e in exponents {
        if e > 0 {
            prod = prod.checked_mul(usize::from(e) + 1)?;
        }
    }

    Some(prod)
}

/// Exact number of $D$-dimensional multi-indices satisfying
/// $\prod_{j=0}^{D-1} (\alpha_j + 1) \le \mathrm{level} + 1$.
#[must_use]
pub fn hyperbolic_cross_count(dim: usize, level: usize) -> usize {
    let limit = match level.checked_add(1) {
        Some(v) => v,
        None => return usize::MAX,
    };

    if dim == 0 || level == 0 {
        return 1;
    }

    // Count ordered s-tuples (e_1, ..., e_s) with e_r >= 1 and prod (e_r + 1) <= limit.
    let mut total = 1_usize; // s = 0 (constant term)
    let mut max_s = 0_usize;
    let mut pow2 = 1_usize;

    while pow2 <= limit / 2 && max_s < dim {
        pow2 *= 2;
        max_s += 1;
    }

    // dp[p] = count of s-tuples with exact product p (p in 1..=limit).
    let mut dp = vec![0_usize; limit + 1];
    dp[1] = 1;

    for s in 1..=max_s {
        let mut next = vec![0_usize; limit + 1];
        let mut sum_s = 0_usize;

        for (p, &cnt) in dp.iter().enumerate() {
            if cnt == 0 {
                continue;
            }

            let max_f = limit / p;

            for f in 2..=max_f {
                next[p * f] = next[p * f].saturating_add(cnt);
                sum_s = sum_s.saturating_add(cnt);
            }
        }

        let choose = binom_usize(dim, s);
        total = total.saturating_add(choose.saturating_mul(sum_s));
        dp = next;
    }

    total
}

/// Truncation policy for multivariate Taylor model operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum TruncationPolicy {
    /// Classical total-degree truncation $|\alpha|_1 \le \mathrm{ORD}$.
    #[default]
    TotalDegree,
    /// Hyperbolic-cross truncation $\prod_j (\alpha_j + 1) \le \mathrm{level} + 1$.
    HyperbolicCross(usize),
}

impl<F: EnclosureScalar, const D: usize, const ORD: usize> MultiTaylorModel<F, D, ORD> {
    /// Prune every monomial whose hyperbolic-cross index
    /// $\prod_{j=0}^{D-1} (\alpha_j + 1)$ exceeds `level + 1`, sweeping its
    /// certified unit-box contribution outward into `remainder`.
    pub fn truncate_hyperbolic_cross(&mut self, level: usize) {
        if self.is_constant || self.remainder.is_empty() {
            return;
        }

        let Some(limit) = level.checked_add(1) else {
            return;
        };

        let table = MonomialTable::for_shape::<D, ORD>();
        let count = table.count();
        let exps_flat = table.exponents_flat();
        let zero = k::zero::<F>();

        let rem_opt = Batch::run(|batch| {
            let mut rem = self.remainder;

            for (idx, coeff_slot) in self.coeffs.iter_mut().enumerate().take(count).skip(1) {
                let c = *coeff_slot;

                if k::is_zero(k::Endpoint::from_float(c)) {
                    continue;
                }

                let base = idx * D;
                let hc = hyperbolic_cross_index(&exps_flat[base..base + D]);

                if hc.is_none_or(|v| v > limit) {
                    let Ok(ci) = Interval::point(c) else {
                        return None;
                    };

                    rem = batch.add(rem, scale_by_monomial_unit(&table, idx, ci));
                    *coeff_slot = zero;
                }
            }

            Some(rem)
        });

        match rem_opt {
            Some(rem) => {
                self.remainder = rem;

                if self.coeffs[1..]
                    .iter()
                    .all(|&c| k::is_zero(k::Endpoint::from_float(c)))
                {
                    self.is_constant = true;
                }
            }
            None => {
                self.coeffs.fill(zero);
                self.remainder = Interval::entire();
                self.is_constant = true;
            }
        }
    }

    /// Multiply `self * rhs` directly into `out` under hyperbolic-cross
    /// truncation $\prod_j (\alpha_j + \beta_j + 1) \le \mathrm{level} + 1$
    /// (in addition to $|\alpha + \beta|_1 \le \mathrm{ORD}$).
    ///
    /// Discarded cross-monomials are swept rigorously outward into `out.remainder`
    /// with zero heap allocations for all precomputed `(D, ORD)` shapes (`T <= 512`).
    pub fn mul_hyperbolic_cross_into(&self, rhs: &Self, level: usize, out: &mut Self) {
        let count = Self::monomial_count();

        if out.coeffs.len() != count {
            out.coeffs.resize(count, k::zero::<F>());
        }

        if self.remainder.is_empty() || rhs.remainder.is_empty() {
            out.coeffs.fill(k::zero::<F>());
            out.remainder = Interval::empty();
            out.is_constant = true;
            return;
        }

        if self.is_constant || rhs.is_constant {
            self.mul_into(rhs, out);
            out.truncate_hyperbolic_cross(level);
            return;
        }

        let Some(limit) = level.checked_add(1) else {
            self.mul_into(rhs, out);
            return;
        };

        let table = MonomialTable::for_shape::<D, ORD>();
        let exps_flat = table.exponents_flat();

        let ok = Batch::run(|batch| {
            let mut rem = Interval::ZERO;

            if rhs.remainder != Interval::ZERO {
                let pa = self.poly_enclosure();
                rem = batch.add(rem, batch.mul(pa, rhs.remainder));
            }

            if self.remainder != Interval::ZERO {
                let pb = rhs.poly_enclosure();
                rem = batch.add(rem, batch.mul(pb, self.remainder));

                if rhs.remainder != Interval::ZERO {
                    rem = batch.add(rem, batch.mul(self.remainder, rhs.remainder));
                }
            }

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
                            let base_i = i * D;

                            for (j, &bj) in b_ivs[..j_in_bounds_end].iter().enumerate() {
                                if bj == Interval::ZERO {
                                    continue;
                                }

                                let base_j = j * D;
                                let mut hc = 1_usize;
                                let mut kept = true;

                                for axis in 0..D {
                                    let sum_e = usize::from(exps_flat[base_i + axis])
                                        + usize::from(exps_flat[base_j + axis]);

                                    if sum_e > 0 {
                                        match hc.checked_mul(sum_e + 1) {
                                            Some(v) if v <= limit => hc = v,
                                            _ => {
                                                kept = false;
                                                break;
                                            }
                                        }
                                    }
                                }

                                let prod = batch.mul(ai, bj);

                                if kept {
                                    let k_idx = table.mul_target(row_start + j);
                                    acc[k_idx] = batch.add(acc[k_idx], prod);
                                } else {
                                    let scaled = if table.sum_is_all_even::<D>(i, j) {
                                        scale_unit_even(prod)
                                    } else {
                                        scale_unit_odd(prod)
                                    };
                                    rem = batch.add(rem, scaled);
                                }
                            }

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
                out.is_constant = out.coeffs[1..]
                    .iter()
                    .all(|&c| k::is_zero(k::Endpoint::from_float(c)));
            }
            None => {
                out.coeffs.fill(k::zero::<F>());
                out.remainder = Interval::entire();
                out.is_constant = true;
            }
        }
    }

    /// Multiply `self * rhs` under hyperbolic-cross truncation
    /// $\prod_j (\alpha_j + \beta_j + 1) \le \mathrm{level} + 1$.
    pub fn mul_hyperbolic_cross(&self, rhs: &Self, level: usize) -> Self {
        let mut out = Self {
            coeffs: vec![k::zero::<F>(); Self::monomial_count()],
            remainder: Interval::ZERO,
            is_constant: true,
        };
        self.mul_hyperbolic_cross_into(rhs, level, &mut out);

        out
    }
}

/// Compact sparse multi-index storing nonzero `(axis, exponent)` pairs sorted
/// strictly by `axis`. Uses inline storage for up to 4 active axes (covering
/// every hyperbolic-cross multi-index with `level <= 30` with zero heap
/// allocation per monomial).
#[derive(Clone, Debug, PartialEq, Eq)]
enum SparseExponents {
    Inline { len: u8, entries: [(u16, u8); 4] },
    Heap(Vec<(u16, u8)>),
}

impl SparseExponents {
    #[inline]
    const fn constant() -> Self {
        Self::Inline {
            len: 0,
            entries: [(0, 0); 4],
        }
    }

    #[inline]
    const fn linear(axis: u16) -> Self {
        Self::Inline {
            len: 1,
            entries: [(axis, 1), (0, 0), (0, 0), (0, 0)],
        }
    }

    #[inline]
    fn as_slice(&self) -> &[(u16, u8)] {
        match self {
            Self::Inline { len, entries } => &entries[..usize::from(*len)],
            Self::Heap(v) => v.as_slice(),
        }
    }

    #[inline]
    fn is_constant(&self) -> bool {
        self.as_slice().is_empty()
    }

    #[inline]
    fn is_all_even(&self) -> bool {
        self.as_slice().iter().all(|&(_, e)| (e & 1) == 0)
    }

    /// Add two sparse multi-indices and return `(sum, hc_index, all_even)`.
    /// Returns `Err(all_even)` if the combined hyperbolic-cross index exceeds
    /// `limit` or any exponent overflows `u8`.
    fn add_checked(&self, rhs: &Self, limit: usize) -> Result<Self, bool> {
        let a = self.as_slice();
        let b = rhs.as_slice();
        let mut i = 0_usize;
        let mut j = 0_usize;
        let mut hc = 1_usize;
        let mut all_even = true;
        let mut within_limit = true;

        let mut inline_buf = [(0_u16, 0_u8); 4];
        let mut inline_len = 0_usize;
        let mut heap_buf: Option<Vec<(u16, u8)>> = None;

        macro_rules! push_entry {
            ($axis:expr, $exp:expr) => {
                if let Some(ref mut v) = heap_buf {
                    v.push(($axis, $exp));
                } else if inline_len < 4 {
                    inline_buf[inline_len] = ($axis, $exp);
                    inline_len += 1;
                } else {
                    let mut v = Vec::with_capacity(8);
                    v.extend_from_slice(&inline_buf);
                    v.push(($axis, $exp));
                    heap_buf = Some(v);
                }
            };
        }

        while i < a.len() && j < b.len() {
            let (axis, sum_e) = match a[i].0.cmp(&b[j].0) {
                Ordering::Less => {
                    let (ax, e) = a[i];
                    i += 1;
                    (ax, usize::from(e))
                }
                Ordering::Greater => {
                    let (ax, e) = b[j];
                    j += 1;
                    (ax, usize::from(e))
                }
                Ordering::Equal => {
                    let ax = a[i].0;
                    let s = usize::from(a[i].1) + usize::from(b[j].1);
                    i += 1;
                    j += 1;
                    (ax, s)
                }
            };

            if (sum_e & 1) != 0 {
                all_even = false;
            }

            if within_limit {
                if sum_e > usize::from(u8::MAX) {
                    within_limit = false;
                } else {
                    match hc.checked_mul(sum_e + 1) {
                        Some(v) if v <= limit => {
                            hc = v;
                            push_entry!(axis, sum_e as u8);
                        }
                        _ => within_limit = false,
                    }
                }
            }
        }

        while i < a.len() {
            let (axis, e) = a[i];
            let sum_e = usize::from(e);
            i += 1;

            if (sum_e & 1) != 0 {
                all_even = false;
            }

            if within_limit {
                match hc.checked_mul(sum_e + 1) {
                    Some(v) if v <= limit => {
                        hc = v;
                        push_entry!(axis, e);
                    }
                    _ => within_limit = false,
                }
            }
        }

        while j < b.len() {
            let (axis, e) = b[j];
            let sum_e = usize::from(e);
            j += 1;

            if (sum_e & 1) != 0 {
                all_even = false;
            }

            if within_limit {
                match hc.checked_mul(sum_e + 1) {
                    Some(v) if v <= limit => {
                        hc = v;
                        push_entry!(axis, e);
                    }
                    _ => within_limit = false,
                }
            }
        }

        if !within_limit {
            return Err(all_even);
        }

        Ok(match heap_buf {
            Some(v) => Self::Heap(v),
            None => Self::Inline {
                len: inline_len as u8,
                entries: inline_buf,
            },
        })
    }
}

impl Ord for SparseExponents {
    fn cmp(&self, other: &Self) -> Ordering {
        self.as_slice().cmp(other.as_slice())
    }
}

impl PartialOrd for SparseExponents {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Sparse certified multivariate Taylor model truncated to the hyperbolic-cross
/// multi-index set $\prod_{j=0}^{D-1} (\alpha_j + 1) \le \mathrm{level} + 1$.
///
/// Unlike dense [`MultiTaylorModel`], `HyperbolicCrossTaylorModel` allocates
/// storage only for active nonzero monomials, enabling moderate-to-high
/// dimensional polynomial models ($D = 10..500+$) without the $\binom{D+q}{q}$
/// combinatorial explosion.
#[derive(Clone, Debug)]
#[must_use]
pub struct HyperbolicCrossTaylorModel<F: EnclosureScalar> {
    dim: usize,
    level: usize,
    /// Strictly ascending by [`SparseExponents`]; zero coefficients omitted.
    terms: Vec<(SparseExponents, F)>,
    remainder: Interval<F>,
}

impl<F: EnclosureScalar> HyperbolicCrossTaylorModel<F> {
    /// Dimension $D$ of the normalized box $[-1, 1]^D$.
    #[inline]
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Hyperbolic-cross level $q$ (monomials satisfy $\prod (\alpha_j + 1) \le q + 1$).
    #[inline]
    #[must_use]
    pub const fn level(&self) -> usize {
        self.level
    }

    /// Number of active nonzero monomials currently stored.
    #[inline]
    #[must_use]
    pub fn term_count(&self) -> usize {
        self.terms.len()
    }

    /// Certified interval remainder $I_{\mathrm{rem}}$.
    #[inline]
    pub const fn remainder(&self) -> Interval<F> {
        self.remainder
    }

    /// Construct a constant sparse hyperbolic-cross Taylor model enclosing `value`.
    pub fn from_interval(dim: usize, level: usize, value: Interval<F>) -> Self {
        let (mid, delta) = split_coeff(value);
        let terms = if k::is_zero(k::Endpoint::from_float(mid)) {
            Vec::new()
        } else {
            vec![(SparseExponents::constant(), mid)]
        };

        Self {
            dim,
            level,
            terms,
            remainder: delta,
        }
    }

    /// Construct a constant sparse hyperbolic-cross Taylor model from a finite scalar.
    ///
    /// # Errors
    ///
    /// Rejects `dim == 0`, `dim > u16::MAX`, or non-finite `value`.
    pub fn constant(dim: usize, level: usize, value: F) -> Result<Self, EnclosureError> {
        if dim == 0 || dim > usize::from(u16::MAX) {
            return Err(EnclosureError::OutsideDomain);
        }

        let pt = Interval::point(value)?;

        Ok(Self::from_interval(dim, level, pt))
    }

    /// Construct coordinate variable `axis < dim` over a bounded `domain`.
    ///
    /// # Errors
    ///
    /// Rejects invalid dimensions/axes, empty domains, or unbounded domains.
    pub fn variable(
        dim: usize,
        level: usize,
        axis: usize,
        domain: Interval<F>,
    ) -> Result<Self, EnclosureError> {
        if dim == 0 || dim > usize::from(u16::MAX) || axis >= dim {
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
        let mut terms = Vec::with_capacity(2);

        if !k::is_zero(k::Endpoint::from_float(mid)) {
            terms.push((SparseExponents::constant(), mid));
        }

        if level == 0 {
            return Ok(Self {
                dim,
                level,
                terms,
                remainder: centered,
            });
        }

        let radius = centered.magnitude().ok_or(EnclosureError::OutsideDomain)?;
        let _ = Interval::point(radius)?;

        if !k::is_zero(k::Endpoint::from_float(radius)) {
            terms.push((SparseExponents::linear(axis as u16), radius));
        }

        Ok(Self {
            dim,
            level,
            terms,
            remainder: Interval::ZERO,
        })
    }

    /// Construct all `domains.len()` independent coordinate variables at once.
    ///
    /// # Errors
    ///
    /// Rejects empty slice, `domains.len() > u16::MAX`, or any empty/unbounded axis.
    pub fn variables(level: usize, domains: &[Interval<F>]) -> Result<Vec<Self>, EnclosureError> {
        let dim = domains.len();
        let mut out = Vec::with_capacity(dim);

        for (axis, &dom) in domains.iter().enumerate() {
            out.push(Self::variable(dim, level, axis, dom)?);
        }

        Ok(out)
    }

    /// Add an interval offset directly into the certified remainder.
    #[inline]
    pub fn add_remainder(&self, delta: Interval<F>) -> Self {
        Self {
            dim: self.dim,
            level: self.level,
            terms: self.terms.clone(),
            remainder: self.remainder + delta,
        }
    }

    #[inline]
    fn scale_term_unit(exp: &SparseExponents, iv: Interval<F>) -> Interval<F> {
        if exp.is_constant() {
            iv
        } else if exp.is_all_even() {
            scale_unit_even(iv)
        } else {
            scale_unit_odd(iv)
        }
    }

    /// Certified range enclosure of the polynomial part over $[-1, 1]^D$.
    pub fn poly_enclosure(&self) -> Interval<F> {
        if self.remainder.is_empty() {
            return Interval::empty();
        }

        Batch::run(|batch| {
            let mut acc = Interval::<F>::ZERO;

            for (exp, c) in &self.terms {
                let Ok(ci) = Interval::point(*c) else {
                    return Interval::entire();
                };

                acc = batch.add(acc, Self::scale_term_unit(exp, ci));
            }

            acc
        })
    }

    /// Certified global range enclosure over $[-1, 1]^D$.
    #[inline]
    pub fn enclosure(&self) -> Interval<F> {
        if self.remainder.is_empty() {
            return Interval::empty();
        }

        self.poly_enclosure() + self.remainder
    }

    /// Certified enclosure at a specific normalized coordinate `t ∈ [-1, 1]^D`.
    ///
    /// # Errors
    ///
    /// Rejects wrong dimension, non-finite coordinates, or coordinates outside `[-1, 1]`.
    pub fn eval_point(&self, t: &[F]) -> Result<Interval<F>, EnclosureError> {
        if t.len() != self.dim {
            return Err(EnclosureError::OutsideDomain);
        }

        let unit = (-Interval::<F>::ONE).hull(Interval::ONE);
        let mut pts = Vec::with_capacity(self.dim);

        for &coord in t {
            let pt = Interval::point(coord)?;

            if !pt.is_subset_of(unit) {
                return Err(EnclosureError::OutsideDomain);
            }

            pts.push(pt);
        }

        if self.remainder.is_empty() {
            return Ok(Interval::empty());
        }

        Ok(Batch::run(|batch| {
            let mut acc = self.remainder;

            for (exp, c) in &self.terms {
                let Ok(ci) = Interval::point(*c) else {
                    return Interval::entire();
                };

                let mut term = ci;

                for &(axis, power) in exp.as_slice() {
                    let p_iv = pts[usize::from(axis)]
                        .powi(i32::from(power))
                        .unwrap_or_else(|_| Interval::entire());
                    term = batch.mul(term, p_iv);
                }

                acc = batch.add(acc, term);
            }

            acc
        }))
    }

    /// Scale this sparse Taylor model by an [`Interval<F>`] factor.
    pub fn scale(&self, factor: Interval<F>) -> Self {
        if self.remainder.is_empty() || factor.is_empty() {
            return Self {
                dim: self.dim,
                level: self.level,
                terms: Vec::new(),
                remainder: Interval::empty(),
            };
        }

        let ok = Batch::run(|batch| {
            let mut rem = batch.mul(self.remainder, factor);
            let mut terms = Vec::with_capacity(self.terms.len());

            for (exp, c) in &self.terms {
                let Ok(ci) = Interval::point(*c) else {
                    return None;
                };

                let prod = batch.mul(ci, factor);
                let (mid, delta) = split_coeff_in_batch(batch, prod);
                rem = batch.add(rem, Self::scale_term_unit(exp, delta));

                if !k::is_zero(k::Endpoint::from_float(mid)) {
                    terms.push((exp.clone(), mid));
                }
            }

            Some((terms, rem))
        });

        match ok {
            Some((terms, remainder)) => Self {
                dim: self.dim,
                level: self.level,
                terms,
                remainder,
            },
            None => Self {
                dim: self.dim,
                level: self.level,
                terms: Vec::new(),
                remainder: Interval::entire(),
            },
        }
    }

    fn add_sub(&self, rhs: &Self, sub: bool) -> Self {
        let dim = self.dim.max(rhs.dim);
        let level = self.level.min(rhs.level);

        if self.remainder.is_empty() || rhs.remainder.is_empty() {
            return Self {
                dim,
                level,
                terms: Vec::new(),
                remainder: Interval::empty(),
            };
        }

        let ok = Batch::run(|batch| {
            let mut rem = if sub {
                batch.sub(self.remainder, rhs.remainder)
            } else {
                batch.add(self.remainder, rhs.remainder)
            };
            let mut terms = Vec::with_capacity(self.terms.len().max(rhs.terms.len()));
            let mut i = 0_usize;
            let mut j = 0_usize;

            while i < self.terms.len() && j < rhs.terms.len() {
                match self.terms[i].0.cmp(&rhs.terms[j].0) {
                    Ordering::Less => {
                        terms.push(self.terms[i].clone());
                        i += 1;
                    }
                    Ordering::Greater => {
                        let (ref exp, c) = rhs.terms[j];
                        let val = if sub {
                            k::negate(k::Endpoint::from_float(c)).to_float()
                        } else {
                            c
                        };
                        terms.push((exp.clone(), val));
                        j += 1;
                    }
                    Ordering::Equal => {
                        let exp = &self.terms[i].0;
                        let (Ok(a), Ok(b)) = (
                            Interval::point(self.terms[i].1),
                            Interval::point(rhs.terms[j].1),
                        ) else {
                            return None;
                        };
                        let iv = if sub {
                            batch.sub(a, b)
                        } else {
                            batch.add(a, b)
                        };
                        let (mid, delta) = split_coeff_in_batch(batch, iv);
                        rem = batch.add(rem, Self::scale_term_unit(exp, delta));

                        if !k::is_zero(k::Endpoint::from_float(mid)) {
                            terms.push((exp.clone(), mid));
                        }

                        i += 1;
                        j += 1;
                    }
                }
            }

            if i < self.terms.len() {
                terms.extend_from_slice(&self.terms[i..]);
            }

            if j < rhs.terms.len() {
                if sub {
                    terms.extend(rhs.terms[j..].iter().map(|(e, c)| {
                        (e.clone(), k::negate(k::Endpoint::from_float(*c)).to_float())
                    }));
                } else {
                    terms.extend_from_slice(&rhs.terms[j..]);
                }
            }

            Some((terms, rem))
        });

        match ok {
            Some((terms, remainder)) => Self {
                dim,
                level,
                terms,
                remainder,
            },
            None => Self {
                dim,
                level,
                terms: Vec::new(),
                remainder: Interval::entire(),
            },
        }
    }

    /// Certified sparse hyperbolic-cross multiplication `self * rhs`.
    pub fn mul_sparse(&self, rhs: &Self) -> Self {
        let dim = self.dim.max(rhs.dim);
        let level = self.level.min(rhs.level);

        if self.remainder.is_empty() || rhs.remainder.is_empty() {
            return Self {
                dim,
                level,
                terms: Vec::new(),
                remainder: Interval::empty(),
            };
        }

        let limit = level.saturating_add(1);

        let ok = Batch::run(|batch| {
            let mut rem = Interval::<F>::ZERO;

            if rhs.remainder != Interval::ZERO {
                rem = batch.add(rem, batch.mul(self.poly_enclosure(), rhs.remainder));
            }

            if self.remainder != Interval::ZERO {
                rem = batch.add(rem, batch.mul(rhs.poly_enclosure(), self.remainder));

                if rhs.remainder != Interval::ZERO {
                    rem = batch.add(rem, batch.mul(self.remainder, rhs.remainder));
                }
            }

            let mut raw_products: Vec<(SparseExponents, Interval<F>)> = Vec::new();

            for (exp_a, ca) in &self.terms {
                let Ok(ai) = Interval::point(*ca) else {
                    return None;
                };

                for (exp_b, cb) in &rhs.terms {
                    let Ok(bj) = Interval::point(*cb) else {
                        return None;
                    };

                    let prod = batch.mul(ai, bj);

                    match exp_a.add_checked(exp_b, limit) {
                        Ok(sum_exp) => raw_products.push((sum_exp, prod)),
                        Err(all_even) => {
                            let scaled = if all_even {
                                scale_unit_even(prod)
                            } else {
                                scale_unit_odd(prod)
                            };
                            rem = batch.add(rem, scaled);
                        }
                    }
                }
            }

            raw_products.sort_by(|a, b| a.0.cmp(&b.0));

            let mut terms = Vec::with_capacity(raw_products.len());
            let mut idx = 0_usize;

            while idx < raw_products.len() {
                let exp = raw_products[idx].0.clone();
                let mut acc = raw_products[idx].1;
                idx += 1;

                while idx < raw_products.len() && raw_products[idx].0 == exp {
                    acc = batch.add(acc, raw_products[idx].1);
                    idx += 1;
                }

                let (mid, delta) = split_coeff_in_batch(batch, acc);
                rem = batch.add(rem, Self::scale_term_unit(&exp, delta));

                if !k::is_zero(k::Endpoint::from_float(mid)) {
                    terms.push((exp, mid));
                }
            }

            Some((terms, rem))
        });

        match ok {
            Some((terms, remainder)) => Self {
                dim,
                level,
                terms,
                remainder,
            },
            None => Self {
                dim,
                level,
                terms: Vec::new(),
                remainder: Interval::entire(),
            },
        }
    }

    /// Certified square `self * self`.
    #[inline]
    pub fn square(&self) -> Self {
        self.mul_sparse(self)
    }
}

impl<F: EnclosureScalar> Neg for &HyperbolicCrossTaylorModel<F> {
    type Output = HyperbolicCrossTaylorModel<F>;

    fn neg(self) -> Self::Output {
        let terms = self
            .terms
            .iter()
            .map(|(exp, c)| {
                let ep = k::Endpoint::from_float(*c);
                let neg_c = if k::is_finite(ep) {
                    k::negate(ep).to_float()
                } else {
                    *c
                };
                (exp.clone(), neg_c)
            })
            .collect();

        HyperbolicCrossTaylorModel {
            dim: self.dim,
            level: self.level,
            terms,
            remainder: -self.remainder,
        }
    }
}

impl<F: EnclosureScalar> Neg for HyperbolicCrossTaylorModel<F> {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self {
        -&self
    }
}

impl<F: EnclosureScalar> Add for &HyperbolicCrossTaylorModel<F> {
    type Output = HyperbolicCrossTaylorModel<F>;

    #[inline]
    fn add(self, rhs: Self) -> Self::Output {
        self.add_sub(rhs, false)
    }
}

impl<F: EnclosureScalar> Add for HyperbolicCrossTaylorModel<F> {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self {
        &self + &rhs
    }
}

impl<F: EnclosureScalar> Sub for &HyperbolicCrossTaylorModel<F> {
    type Output = HyperbolicCrossTaylorModel<F>;

    #[inline]
    fn sub(self, rhs: Self) -> Self::Output {
        self.add_sub(rhs, true)
    }
}

impl<F: EnclosureScalar> Sub for HyperbolicCrossTaylorModel<F> {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        &self - &rhs
    }
}

impl<F: EnclosureScalar> Mul for &HyperbolicCrossTaylorModel<F> {
    type Output = HyperbolicCrossTaylorModel<F>;

    #[inline]
    fn mul(self, rhs: Self) -> Self::Output {
        self.mul_sparse(rhs)
    }
}

impl<F: EnclosureScalar> Mul for HyperbolicCrossTaylorModel<F> {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        &self * &rhs
    }
}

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

use alloc::vec;
use alloc::vec::Vec;
use core::ops::{Add, Mul, Neg, Sub};

use crate::{EnclosureError, EnclosureScalar, Interval};

/// Exact binomial coefficient $\binom{n}{k}$ for small multivariate dimensions
/// and orders (`D + ORD <= 20`).
#[inline]
pub(crate) const fn binom_usize(n: usize, k: usize) -> usize {
    if k > n {
        return 0;
    }

    let k = if k > n - k { n - k } else { k };
    let mut num = 1_usize;
    let mut i = 0_usize;

    while i < k {
        num = num * (n - i) / (i + 1);
        i += 1;
    }

    num
}

/// Total number of $D$-variate monomials of total degree at most `ord`:
/// $\binom{D + \mathrm{ord}}{\mathrm{ord}}$.
#[inline]
#[must_use]
pub const fn monomial_count(dim: usize, ord: usize) -> usize {
    binom_usize(dim + ord, ord)
}

/// Closed-form $O(D)$ combinatorial bijection mapping a multi-index
/// $\alpha = (\alpha_0, \dots, \alpha_{D-1})$ with total degree $k = \sum \alpha_j \le \mathrm{ORD}$
/// to its unique graded-lexicographic slot in `0..monomial_count(D, ORD)`.
#[inline]
fn monomial_index<const D: usize>(alpha: &[u8; D]) -> usize {
    let mut deg = 0_usize;

    for &a in alpha {
        deg += a as usize;
    }

    if deg == 0 {
        return 0;
    }

    // Offset for all monomials of strictly smaller total degree: C(D + deg - 1, D).
    let mut idx = binom_usize(D + deg - 1, D);

    // Within fixed total degree `deg`, count lexicographically smaller tuples via hockey-stick identity.
    let mut rem = deg;

    for (j, &aj_u8) in alpha.iter().enumerate().take(D.saturating_sub(1)) {
        let aj = aj_u8 as usize;

        if aj > 0 {
            let s = D - 2 - j;
            idx += binom_usize(rem + s + 1, s + 1) - binom_usize(rem - aj + s + 1, s + 1);
            rem -= aj;
        }
    }

    idx
}

/// Enumerate all multi-indices $\alpha \in \mathbb{N}^D$ with $|\alpha|_1 \le \mathrm{ORD}$
/// in exact [`monomial_index`] order.
fn enumerate_monomials<const D: usize>(max_ord: usize) -> Vec<[u8; D]> {
    let total = monomial_count(D, max_ord);
    let mut out = Vec::with_capacity(total);
    let mut cur = [0_u8; D];

    for deg in 0..=max_ord {
        enumerate_degree_lex(0, deg, &mut cur, &mut out);
    }

    debug_assert_eq!(out.len(), total);
    out
}

fn enumerate_degree_lex<const D: usize>(
    axis: usize,
    rem: usize,
    cur: &mut [u8; D],
    out: &mut Vec<[u8; D]>,
) {
    if axis + 1 == D {
        cur[axis] = rem as u8;
        out.push(*cur);
        return;
    }

    for v in 0..=rem {
        cur[axis] = v as u8;
        enumerate_degree_lex(axis + 1, rem - v, cur, out);
    }
}

/// Exact image of a multivariate monomial $\mathbf{t}^\alpha$ over $\mathbf{t} \in [-1, 1]^D$:
/// - `[1, 1]` when $\alpha = \mathbf{0}$,
/// - `[0, 1]` when every $\alpha_j$ is even (and at least one is nonzero),
/// - `[-1, 1]` when any $\alpha_j$ is odd.
#[inline]
fn unit_monomial_enclosure_nd<F: EnclosureScalar, const D: usize>(alpha: &[u8; D]) -> Interval<F> {
    let mut all_zero = true;
    let mut all_even = true;

    for &a in alpha {
        if a != 0 {
            all_zero = false;
        }

        if (a & 1) != 0 {
            all_even = false;
        }
    }

    if all_zero {
        Interval::ONE
    } else if all_even {
        Interval::ZERO.hull(Interval::ONE)
    } else {
        (-Interval::ONE).hull(Interval::ONE)
    }
}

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

/// Convert a small positive integer `n` into an exact singleton `Interval<F>`.
#[inline]
fn int_interval<F: EnclosureScalar>(n: usize) -> Interval<F> {
    let mut acc = Interval::<F>::ZERO;
    let mut base = Interval::<F>::ONE;
    let mut k = n;

    while k > 0 {
        if k & 1 == 1 {
            acc += base;
        }

        k >>= 1;

        if k > 0 {
            base += base;
        }
    }

    acc
}

/// Exact outward-rounded factorial `k!` as an `Interval<F>`.
#[cfg(feature = "exact")]
fn factorial_interval<F: EnclosureScalar>(k: usize) -> Interval<F> {
    let mut acc = Interval::<F>::ONE;

    for i in 2..=k {
        acc *= int_interval(i);
    }

    acc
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
#[derive(Clone, Debug, PartialEq, Eq)]
#[must_use]
pub struct MultiTaylorModel<F: EnclosureScalar, const D: usize, const ORD: usize> {
    coeffs: Vec<F>,
    remainder: Interval<F>,
}

#[cfg(feature = "serde")]
impl<F, const D: usize, const ORD: usize> serde::Serialize for MultiTaylorModel<F, D, ORD>
where
    F: EnclosureScalar + serde::Serialize,
{
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;

        let mut state = serializer.serialize_struct("MultiTaylorModel", 2)?;
        state.serialize_field("coeffs", &self.coeffs)?;
        state.serialize_field("remainder", &self.remainder)?;
        state.end()
    }
}

#[cfg(feature = "serde")]
impl<'de, F, const D: usize, const ORD: usize> serde::Deserialize<'de>
    for MultiTaylorModel<F, D, ORD>
where
    F: EnclosureScalar + serde::Deserialize<'de>,
{
    fn deserialize<De: serde::Deserializer<'de>>(deserializer: De) -> Result<Self, De::Error> {
        use core::fmt;
        use core::marker::PhantomData;

        use serde::de::{MapAccess, Visitor};

        enum Field {
            Coeffs,
            Remainder,
        }

        impl<'de> serde::Deserialize<'de> for Field {
            fn deserialize<D2: serde::Deserializer<'de>>(
                deserializer: D2,
            ) -> Result<Self, D2::Error> {
                struct FieldVisitor;

                impl Visitor<'_> for FieldVisitor {
                    type Value = Field;

                    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                        formatter.write_str("`coeffs` or `remainder`")
                    }

                    fn visit_str<E: serde::de::Error>(self, value: &str) -> Result<Field, E> {
                        match value {
                            "coeffs" => Ok(Field::Coeffs),
                            "remainder" => Ok(Field::Remainder),
                            _ => Err(serde::de::Error::unknown_field(
                                value,
                                &["coeffs", "remainder"],
                            )),
                        }
                    }
                }

                deserializer.deserialize_identifier(FieldVisitor)
            }
        }

        struct MtmVisitor<T, const DIM: usize, const ORDER: usize>(PhantomData<T>);

        impl<'de, T, const DIM: usize, const ORDER: usize> Visitor<'de> for MtmVisitor<T, DIM, ORDER>
        where
            T: EnclosureScalar + serde::Deserialize<'de>,
        {
            type Value = MultiTaylorModel<T, DIM, ORDER>;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("struct MultiTaylorModel")
            }

            fn visit_map<V: MapAccess<'de>>(self, mut map: V) -> Result<Self::Value, V::Error> {
                let mut coeffs: Option<Vec<T>> = None;
                let mut remainder: Option<Interval<T>> = None;

                while let Some(key) = map.next_key()? {
                    match key {
                        Field::Coeffs => {
                            if coeffs.is_some() {
                                return Err(serde::de::Error::duplicate_field("coeffs"));
                            }
                            coeffs = Some(map.next_value()?);
                        }
                        Field::Remainder => {
                            if remainder.is_some() {
                                return Err(serde::de::Error::duplicate_field("remainder"));
                            }
                            remainder = Some(map.next_value()?);
                        }
                    }
                }

                let coeffs = coeffs.ok_or_else(|| serde::de::Error::missing_field("coeffs"))?;
                let remainder =
                    remainder.ok_or_else(|| serde::de::Error::missing_field("remainder"))?;
                let expected = monomial_count(DIM, ORDER);

                if DIM == 0 || coeffs.len() != expected {
                    return Err(serde::de::Error::custom(
                        "MultiTaylorModel coefficient length does not match C(D + ORD, ORD)",
                    ));
                }

                if coeffs.iter().any(|&c| Interval::point(c).is_err()) {
                    return Err(serde::de::Error::custom(
                        "MultiTaylorModel contains non-finite polynomial coefficient",
                    ));
                }

                Ok(MultiTaylorModel { coeffs, remainder })
            }
        }

        deserializer.deserialize_struct(
            "MultiTaylorModel",
            &["coeffs", "remainder"],
            MtmVisitor::<F, D, ORD>(PhantomData),
        )
    }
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
            });
        }

        let radius = centered.magnitude().ok_or(EnclosureError::OutsideDomain)?;

        if Interval::point(radius).is_err() {
            return Err(EnclosureError::OutsideDomain);
        }

        let mut exp = [0_u8; D];
        exp[axis] = 1;
        coeffs[monomial_index(&exp)] = radius;

        Ok(Self {
            coeffs,
            remainder: Interval::ZERO,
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

        // Convert Vec<Self> of exact length D into [Self; D].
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

    /// Add an interval offset directly into the remainder enclosure.
    #[inline]
    pub fn add_remainder(&self, delta: Interval<F>) -> Self {
        Self {
            coeffs: self.coeffs.clone(),
            remainder: self.remainder + delta,
        }
    }

    /// Scale this multivariate Taylor Model by an [`Interval<F>`] factor, sweeping
    /// every coefficient rounding residual into `remainder`.
    pub fn scale(&self, factor: Interval<F>) -> Self {
        if factor.is_empty() || self.remainder.is_empty() {
            return Self {
                coeffs: vec![Self::zero_scalar(); Self::term_count()],
                remainder: Interval::empty(),
            };
        }

        let exps = enumerate_monomials::<D>(ORD);
        let mut coeffs = vec![Self::zero_scalar(); exps.len()];
        let mut rem = self.remainder * factor;

        for (idx, exp) in exps.iter().enumerate() {
            let Ok(pt) = Interval::point(self.coeffs[idx]) else {
                return Self {
                    coeffs: vec![Self::zero_scalar(); exps.len()],
                    remainder: Interval::entire(),
                };
            };

            let prod = pt * factor;
            let (mid, delta) = split_coeff(prod);
            coeffs[idx] = mid;
            rem += delta * unit_monomial_enclosure_nd::<F, D>(exp);
        }

        Self {
            coeffs,
            remainder: rem,
        }
    }

    /// Certified range enclosure of the polynomial part alone over $\mathbf{t} \in [-1, 1]^D$.
    ///
    /// Intersects the direct monomial-range bound with an exact separable-quadratic
    /// bound (combining each axis's linear $c_{e_j} t_j$ and pure quadratic
    /// $c_{2 e_j} t_j^2$ via exact vertex extremization on $[-1, 1]$).
    pub fn poly_enclosure(&self) -> Interval<F> {
        if self.remainder.is_empty() {
            return Interval::empty();
        }

        let exps = enumerate_monomials::<D>(ORD);

        // Bound 1: direct monomial-wise enclosure.
        let mut direct = Interval::ZERO;

        for (idx, exp) in exps.iter().enumerate() {
            let Ok(ci) = Interval::point(self.coeffs[idx]) else {
                return Interval::entire();
            };

            direct += ci * unit_monomial_enclosure_nd::<F, D>(exp);
        }

        if ORD < 2 {
            return direct;
        }

        // Bound 2: exact 1D vertex tightening on each separable axis quadratic
        // q_j(t_j) = c_{e_j} t_j + c_{2 e_j} t_j^2 over t_j in [-1, 1], plus remaining terms.
        let Ok(mut quad_bound) = Interval::point(self.coeffs[0]) else {
            return direct;
        };

        let mut handled = vec![false; exps.len()];
        handled[0] = true;

        let two = int_interval::<F>(2);
        let four = int_interval::<F>(4);
        let unit = (-Interval::<F>::ONE).hull(Interval::ONE);

        for axis in 0..D {
            let mut e1 = [0_u8; D];
            e1[axis] = 1;
            let mut e2 = [0_u8; D];
            e2[axis] = 2;

            let i1 = monomial_index(&e1);
            let i2 = monomial_index(&e2);
            handled[i1] = true;
            handled[i2] = true;

            let (Ok(c1), Ok(c2)) = (
                Interval::point(self.coeffs[i1]),
                Interval::point(self.coeffs[i2]),
            ) else {
                return direct;
            };

            // Endpoints t_j = -1 and t_j = +1: c2 - c1 and c2 + c1.
            let mut axis_iv = (c2 - c1).hull(c2 + c1);

            if !c2.contains_zero()
                && let Ok(t_star) = (-c1).checked_div(two * c2)
                && t_star.overlaps(unit)
                && let Ok(vertex) = (-(c1.square())).checked_div(four * c2)
            {
                axis_iv = axis_iv.hull(vertex);
            }

            quad_bound += axis_iv;
        }

        for (idx, exp) in exps.iter().enumerate() {
            if handled[idx] {
                continue;
            }

            let Ok(ci) = Interval::point(self.coeffs[idx]) else {
                return direct;
            };

            quad_bound += ci * unit_monomial_enclosure_nd::<F, D>(exp);
        }

        direct.intersection(quad_bound)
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

    /// Evaluate the polynomial part on a sub-box `sub_box ⊆ [-1, 1]^D` in outward-rounded
    /// interval arithmetic, tightening even powers `t_j^{2k}` via [`Interval::powi`].
    fn eval_poly_on_box(&self, sub_box: &[Interval<F>; D], exps: &[[u8; D]]) -> Interval<F> {
        // Precompute powers sub_box[axis]^p for p = 0..=ORD.
        let mut pows = vec![Interval::<F>::ONE; D * (ORD + 1)];

        for (axis, &iv) in sub_box.iter().enumerate() {
            for p in 1..=ORD {
                let val = iv.powi(p as i32).unwrap_or_else(|_| Interval::entire());
                pows[axis * (ORD + 1) + p] = val;
            }
        }

        let mut acc = Interval::ZERO;

        for (idx, exp) in exps.iter().enumerate() {
            let Ok(ci) = Interval::point(self.coeffs[idx]) else {
                return Interval::entire();
            };

            if ci == Interval::ZERO {
                continue;
            }

            let mut term = ci;

            for (axis, &e) in exp.iter().enumerate() {
                if e > 0 {
                    term *= pows[axis * (ORD + 1) + (e as usize)];
                }
            }

            acc += term;
        }

        acc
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

        if per_axis <= 1 || self.remainder.is_empty() || base.is_empty() {
            return base;
        }

        let total_boxes = per_axis.checked_pow(D as u32);

        if total_boxes.is_none_or(|c| c > 65_536) {
            return base;
        }

        let exps = enumerate_monomials::<D>(ORD);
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

        let mut hull = Interval::empty();
        let mut sub_box = [Interval::<F>::ZERO; D];
        let count = total_boxes.unwrap();

        for flat in 0..count {
            let mut rem = flat;

            for axis in (0..D).rev() {
                sub_box[axis] = slices[rem % per_axis];
                rem /= per_axis;
            }

            let val = self.eval_poly_on_box(&sub_box, &exps);
            hull = hull.hull(val);
        }

        (hull + self.remainder).intersection(base)
    }

    /// Certified enclosure at a specific normalized coordinate $\mathbf{t} \in [-1, 1]^D$.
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

        let exps = enumerate_monomials::<D>(ORD);
        Ok(self.eval_poly_on_box(&pts, &exps) + self.remainder)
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

        while n > 0 {
            if n & 1 == 1 {
                acc = &acc * &base;
            }

            n >>= 1;

            if n > 0 {
                base = base.square();
            }
        }

        Ok(acc)
    }

    /// Compose an analytic outer function $g$ with `self` via centered Taylor expansion
    /// of degree `ORD` plus a certified Lagrange remainder term:
    ///
    /// $$g(c_0 + \delta) \in \sum_{k=0}^{\mathrm{ORD}} a_k \delta^k + R_{\mathrm{ORD}+1}(X) \cdot \Delta^{\mathrm{ORD}+1}$$
    ///
    /// where $c_0 = \operatorname{mid}(X)$, $X = \operatorname{enclosure}(\mathrm{self})$,
    /// and $\Delta = \operatorname{enclosure}(\mathrm{self} - c_0)$.
    fn compose_taylor(
        &self,
        c0: F,
        delta_tm: &Self,
        taylor_coeffs: &[Interval<F>],
        lagrange_coeff: Interval<F>,
    ) -> Self {
        let _ = c0;
        let delta_enclosure = delta_tm.enclosure();
        let rem_pow = delta_enclosure
            .powi((ORD + 1) as i32)
            .unwrap_or_else(|_| Interval::entire());
        let lagrange_rem = lagrange_coeff * rem_pow;

        let mut acc = Self::from_interval(taylor_coeffs[0]);

        if ORD >= 1 {
            let mut pow = delta_tm.clone();
            acc = &acc + &pow.scale(taylor_coeffs[1]);

            for &ak in taylor_coeffs.iter().skip(2).take(ORD - 1) {
                pow = &pow * delta_tm;
                acc = &acc + &pow.scale(ak);
            }
        }

        acc.add_remainder(lagrange_rem)
    }

    /// Certified multiplicative reciprocal `1 / self`.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::DivisionByZero`] if `self.enclosure()` contains zero,
    /// or [`EnclosureError::OutsideDomain`] if unbounded.
    pub fn recip(&self) -> Result<Self, EnclosureError> {
        let x = self.enclosure();

        if x.is_empty() {
            return Ok(Self::from_interval(Interval::empty()));
        }

        if x.contains_zero() {
            return Err(EnclosureError::DivisionByZero);
        }

        let c0 = x.midpoint().ok_or(EnclosureError::OutsideDomain)?;
        let c0_iv = Interval::point(c0)?;
        let delta_tm = self - &Self::from_interval(c0_iv);

        // g(u) = 1 / u => g^(k)(c0) / k! = (-1)^k / c0^{k+1}.
        let inv_c0 = c0_iv.recip()?;
        let neg_inv_c0 = -inv_c0;
        let mut coeffs = Vec::with_capacity(ORD + 1);
        let mut term = inv_c0;

        for _k in 0..=ORD {
            coeffs.push(term);
            term *= neg_inv_c0;
        }

        // Lagrange remainder coefficient: (-1)^{ORD+1} / X^{ORD+2}.
        let x_pow = x.powi((ORD + 2) as i32)?;
        let inv_x_pow = x_pow.recip()?;
        let lagrange = if (ORD + 1).is_multiple_of(2) {
            inv_x_pow
        } else {
            -inv_x_pow
        };

        Ok(self.compose_taylor(c0, &delta_tm, &coeffs, lagrange))
    }

    /// Certified division `self / rhs`.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::DivisionByZero`] if `rhs.enclosure()` contains zero.
    pub fn checked_div(&self, rhs: &Self) -> Result<Self, EnclosureError> {
        let inv = rhs.recip()?;
        Ok(self * &inv)
    }

    /// Certified square root `sqrt(self)` for strictly positive models (`self.enclosure() > 0`).
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::OutsideDomain`] if `self.enclosure()` is non-positive or unbounded.
    pub fn sqrt(&self) -> Result<Self, EnclosureError> {
        let x = self.enclosure();

        if x.is_empty() {
            return Ok(Self::from_interval(Interval::empty()));
        }

        if x.contains_zero() {
            return Err(EnclosureError::OutsideDomain);
        }

        let sqrt_x = x.sqrt()?;
        let c0 = x.midpoint().ok_or(EnclosureError::OutsideDomain)?;
        let c0_iv = Interval::point(c0)?;
        let delta_tm = self - &Self::from_interval(c0_iv);

        // Generalized binomial series for sqrt(c0 + d) = sqrt(c0) * sum C(1/2, k) (d / c0)^k.
        let half = Interval::<F>::ONE.checked_div(int_interval(2))?;
        let inv_c0 = c0_iv.recip()?;
        let mut coeffs = Vec::with_capacity(ORD + 1);
        let mut binom_k = Interval::<F>::ONE;
        let sqrt_c0 = c0_iv.sqrt()?;
        let mut inv_c0_pow = Interval::<F>::ONE;

        coeffs.push(sqrt_c0);

        for k in 1..=ORD {
            let km1 = int_interval::<F>(k - 1);
            let k_iv = int_interval::<F>(k);
            binom_k = (binom_k * (half - km1)).checked_div(k_iv)?;
            inv_c0_pow *= inv_c0;
            coeffs.push(sqrt_c0 * binom_k * inv_c0_pow);
        }

        // Next binomial term C(1/2, ORD+1) * X^{1/2 - (ORD+1)}.
        let ord_iv = int_interval::<F>(ORD);
        let ord1_iv = int_interval::<F>(ORD + 1);
        let binom_next = (binom_k * (half - ord_iv)).checked_div(ord1_iv)?;
        let x_pow = x.powi((ORD + 1) as i32)?;
        let lagrange = binom_next * sqrt_x.checked_div(x_pow)?;

        Ok(self.compose_taylor(c0, &delta_tm, &coeffs, lagrange))
    }

    /// Certified natural exponential `exp(self)`.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::OutsideDomain`] if `self.enclosure()` is unbounded.
    #[cfg(feature = "exact")]
    pub fn exp(&self) -> Result<Self, EnclosureError> {
        let x = self.enclosure();

        if x.is_empty() {
            return Ok(Self::from_interval(Interval::empty()));
        }

        let c0 = x.midpoint().ok_or(EnclosureError::OutsideDomain)?;
        let c0_iv = Interval::point(c0)?;
        let delta_tm = self - &Self::from_interval(c0_iv);
        let exp_c0 = c0_iv.exp();

        let mut coeffs = Vec::with_capacity(ORD + 1);

        for k in 0..=ORD {
            coeffs.push(exp_c0.checked_div(factorial_interval(k))?);
        }

        let lagrange = x.exp().checked_div(factorial_interval(ORD + 1))?;

        Ok(self.compose_taylor(c0, &delta_tm, &coeffs, lagrange))
    }

    /// Certified natural logarithm `ln(self)` for strictly positive models.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::OutsideDomain`] if `self.enclosure()` contains non-positive values.
    #[cfg(feature = "exact")]
    pub fn ln(&self) -> Result<Self, EnclosureError> {
        let x = self.enclosure();

        if x.is_empty() {
            return Ok(Self::from_interval(Interval::empty()));
        }

        let _ = x.ln()?;
        let c0 = x.midpoint().ok_or(EnclosureError::OutsideDomain)?;
        let c0_iv = Interval::point(c0)?;
        let delta_tm = self - &Self::from_interval(c0_iv);

        let inv_c0 = c0_iv.recip()?;
        let mut coeffs = Vec::with_capacity(ORD + 1);
        coeffs.push(c0_iv.ln()?);

        let mut inv_pow = inv_c0;

        for k in 1..=ORD {
            let term = inv_pow.checked_div(int_interval(k))?;
            coeffs.push(if k.is_multiple_of(2) { -term } else { term });
            inv_pow *= inv_c0;
        }

        // Lagrange remainder: (-1)^ORD / ((ORD + 1) * X^{ORD + 1}).
        let x_pow = x.powi((ORD + 1) as i32)?;
        let mag = (int_interval::<F>(ORD + 1) * x_pow).recip()?;
        let lagrange = if ORD.is_multiple_of(2) { mag } else { -mag };

        Ok(self.compose_taylor(c0, &delta_tm, &coeffs, lagrange))
    }

    /// Certified sine `sin(self)` in radians.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::OutsideDomain`] if `self.enclosure()` is unbounded.
    #[cfg(feature = "exact")]
    pub fn sin(&self) -> Result<Self, EnclosureError> {
        let x = self.enclosure();

        if x.is_empty() {
            return Ok(Self::from_interval(Interval::empty()));
        }

        let c0 = x.midpoint().ok_or(EnclosureError::OutsideDomain)?;
        let c0_iv = Interval::point(c0)?;
        let delta_tm = self - &Self::from_interval(c0_iv);
        let s0 = c0_iv.sin();
        let c0_cos = c0_iv.cos();

        let mut coeffs = Vec::with_capacity(ORD + 1);

        for k in 0..=ORD {
            let deriv = match k % 4 {
                0 => s0,
                1 => c0_cos,
                2 => -s0,
                _ => -c0_cos,
            };
            coeffs.push(deriv.checked_div(factorial_interval(k))?);
        }

        let rem_deriv = match (ORD + 1) % 4 {
            0 => x.sin(),
            1 => x.cos(),
            2 => -x.sin(),
            _ => -x.cos(),
        };
        let lagrange = rem_deriv.checked_div(factorial_interval(ORD + 1))?;

        Ok(self.compose_taylor(c0, &delta_tm, &coeffs, lagrange))
    }

    /// Certified cosine `cos(self)` in radians.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::OutsideDomain`] if `self.enclosure()` is unbounded.
    #[cfg(feature = "exact")]
    pub fn cos(&self) -> Result<Self, EnclosureError> {
        let x = self.enclosure();

        if x.is_empty() {
            return Ok(Self::from_interval(Interval::empty()));
        }

        let c0 = x.midpoint().ok_or(EnclosureError::OutsideDomain)?;
        let c0_iv = Interval::point(c0)?;
        let delta_tm = self - &Self::from_interval(c0_iv);
        let s0 = c0_iv.sin();
        let c0_cos = c0_iv.cos();

        let mut coeffs = Vec::with_capacity(ORD + 1);

        for k in 0..=ORD {
            let deriv = match k % 4 {
                0 => c0_cos,
                1 => -s0,
                2 => -c0_cos,
                _ => s0,
            };
            coeffs.push(deriv.checked_div(factorial_interval(k))?);
        }

        let rem_deriv = match (ORD + 1) % 4 {
            0 => x.cos(),
            1 => -x.sin(),
            2 => -x.cos(),
            _ => x.sin(),
        };
        let lagrange = rem_deriv.checked_div(factorial_interval(ORD + 1))?;

        Ok(self.compose_taylor(c0, &delta_tm, &coeffs, lagrange))
    }
}

impl<F: EnclosureScalar, const D: usize, const ORD: usize> Neg for &MultiTaylorModel<F, D, ORD> {
    type Output = MultiTaylorModel<F, D, ORD>;

    fn neg(self) -> Self::Output {
        let coeffs = self
            .coeffs
            .iter()
            .map(|&c| {
                Interval::point(c)
                    .map(|iv| (-iv).lower().unwrap())
                    .unwrap_or(c)
            })
            .collect();

        MultiTaylorModel {
            coeffs,
            remainder: -self.remainder,
        }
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
        if self.remainder.is_empty() || rhs.remainder.is_empty() {
            return MultiTaylorModel::from_interval(Interval::empty());
        }

        let exps = enumerate_monomials::<D>(ORD);
        let mut coeffs = vec![MultiTaylorModel::<F, D, ORD>::zero_scalar(); exps.len()];
        let mut rem = self.remainder + rhs.remainder;

        for (idx, exp) in exps.iter().enumerate() {
            let (Ok(a), Ok(b)) = (
                Interval::point(self.coeffs[idx]),
                Interval::point(rhs.coeffs[idx]),
            ) else {
                return MultiTaylorModel::from_interval(Interval::entire());
            };

            let (mid, delta) = split_coeff(a + b);
            coeffs[idx] = mid;
            rem += delta * unit_monomial_enclosure_nd::<F, D>(exp);
        }

        MultiTaylorModel {
            coeffs,
            remainder: rem,
        }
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
        if self.remainder.is_empty() || rhs.remainder.is_empty() {
            return MultiTaylorModel::from_interval(Interval::empty());
        }

        let exps = enumerate_monomials::<D>(ORD);
        let mut coeffs = vec![MultiTaylorModel::<F, D, ORD>::zero_scalar(); exps.len()];
        let mut rem = self.remainder - rhs.remainder;

        for (idx, exp) in exps.iter().enumerate() {
            let (Ok(a), Ok(b)) = (
                Interval::point(self.coeffs[idx]),
                Interval::point(rhs.coeffs[idx]),
            ) else {
                return MultiTaylorModel::from_interval(Interval::entire());
            };

            let (mid, delta) = split_coeff(a - b);
            coeffs[idx] = mid;
            rem += delta * unit_monomial_enclosure_nd::<F, D>(exp);
        }

        MultiTaylorModel {
            coeffs,
            remainder: rem,
        }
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
        if self.remainder.is_empty() || rhs.remainder.is_empty() {
            return MultiTaylorModel::from_interval(Interval::empty());
        }

        let exps = enumerate_monomials::<D>(ORD);
        let count = exps.len();
        let mut acc = vec![Interval::<F>::ZERO; count];

        // Certified remainder cross-terms: B(P_a) * I_b + B(P_b) * I_a + I_a * I_b.
        let pa_bound = self.poly_enclosure();
        let pb_bound = rhs.poly_enclosure();
        let mut rem =
            pa_bound * rhs.remainder + pb_bound * self.remainder + self.remainder * rhs.remainder;

        let mut sum_exp = [0_u8; D];

        for (i, ei) in exps.iter().enumerate() {
            let Ok(ai) = Interval::point(self.coeffs[i]) else {
                return MultiTaylorModel::from_interval(Interval::entire());
            };

            if ai == Interval::ZERO {
                continue;
            }

            let deg_i: usize = ei.iter().map(|&e| e as usize).sum();

            for (j, ej) in exps.iter().enumerate() {
                let Ok(bj) = Interval::point(rhs.coeffs[j]) else {
                    return MultiTaylorModel::from_interval(Interval::entire());
                };

                if bj == Interval::ZERO {
                    continue;
                }

                let deg_j: usize = ej.iter().map(|&e| e as usize).sum();
                let deg_sum = deg_i + deg_j;

                for axis in 0..D {
                    sum_exp[axis] = ei[axis] + ej[axis];
                }

                let prod = ai * bj;

                if deg_sum <= ORD {
                    acc[monomial_index(&sum_exp)] += prod;
                } else {
                    rem += prod * unit_monomial_enclosure_nd::<F, D>(&sum_exp);
                }
            }
        }

        let mut coeffs = vec![MultiTaylorModel::<F, D, ORD>::zero_scalar(); count];

        for (idx, exp) in exps.iter().enumerate() {
            let (mid, delta) = split_coeff(acc[idx]);
            coeffs[idx] = mid;
            rem += delta * unit_monomial_enclosure_nd::<F, D>(exp);
        }

        MultiTaylorModel {
            coeffs,
            remainder: rem,
        }
    }
}

impl<F: EnclosureScalar, const D: usize, const ORD: usize> Mul for MultiTaylorModel<F, D, ORD> {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        &self * &rhs
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multi_taylor_monomial_index_is_exact_bijection_across_dimensions() {
        for (d, ord) in [(1, 4), (2, 4), (3, 3), (4, 3), (6, 2)] {
            match d {
                1 => {
                    let list = enumerate_monomials::<1>(ord);
                    for (idx, exp) in list.iter().enumerate() {
                        assert_eq!(monomial_index(exp), idx);
                    }
                }
                2 => {
                    let list = enumerate_monomials::<2>(ord);
                    for (idx, exp) in list.iter().enumerate() {
                        assert_eq!(monomial_index(exp), idx);
                    }
                }
                3 => {
                    let list = enumerate_monomials::<3>(ord);
                    for (idx, exp) in list.iter().enumerate() {
                        assert_eq!(monomial_index(exp), idx);
                    }
                }
                4 => {
                    let list = enumerate_monomials::<4>(ord);
                    for (idx, exp) in list.iter().enumerate() {
                        assert_eq!(monomial_index(exp), idx);
                    }
                }
                _ => {
                    let list = enumerate_monomials::<6>(ord);
                    for (idx, exp) in list.iter().enumerate() {
                        assert_eq!(monomial_index(exp), idx);
                    }
                }
            }
        }
    }

    #[test]
    fn multi_taylor_eliminates_multivariate_dependency_and_encloses_algebraic_identities() {
        let dom_x = Interval::from_bounds(-1.0_f64, 2.0).unwrap();
        let dom_y = Interval::from_bounds(0.5_f64, 3.0).unwrap();
        let [x, y] = MultiTaylorModel::<f64, 2, 3>::variables([dom_x, dom_y]).unwrap();

        // Exact cancellation: (x + y) * (x - y) - (x^2 - y^2) == 0!
        let lhs = (&x + &y) * (&x - &y);
        let rhs = x.square() - y.square();
        let diff = (lhs - rhs).enclosure();

        assert!(diff.contains(0.0));
        assert!(diff.width().unwrap() <= 1e-13, "diff={diff:?}");

        // Separable quadratic x*(1 - x) + y*(3 - y): exact vertex enclosure!
        let one = MultiTaylorModel::<f64, 2, 3>::constant(1.0).unwrap();
        let three = MultiTaylorModel::<f64, 2, 3>::constant(3.0).unwrap();
        let quad = &(&x * &(&one - &x)) + &(&y * &(&three - &y));
        let enc = quad.enclosure();

        // x(1 - x) on [-1, 2] has range [-2, 0.25]; y(3 - y) on [0.5, 3] has range [0, 2.25].
        // Exact sum range: [-2, 2.5].
        assert!(enc.contains(-2.0) && enc.contains(2.5));
        assert!(enc.width().unwrap() <= 4.5 + 1e-12, "enc={enc:?}");
    }

    #[cfg(feature = "exact")]
    #[test]
    fn multi_taylor_4d_pvt_worst_case_corner_analysis_beats_naive_interval_and_encloses_all_corners()
     {
        // Rigorous 4D PVT Worst-Case Corner Analysis (WCA) for CMOS gate delay:
        //   t_pd(Vdd, T, dVth, dL) = Vdd / (Vdd - (0.35 + dVth - 0.0008 * T))^1.5 * (1 + dL) * exp(0.002 * T)
        // Over correlated box:
        //   Vdd  in [0.85, 0.95] V
        //   T    in [-20.0, 100.0] C  (normalized in model via scaled T)
        //   dVth in [-0.03, +0.03] V
        //   dL   in [-0.08, +0.08] (relative gate-length variation)
        let b_vdd = Interval::from_bounds(0.85_f64, 0.95).unwrap();
        let b_t = Interval::from_bounds(-20.0_f64, 100.0).unwrap();
        let b_dvth = Interval::from_bounds(-0.03_f64, 0.03).unwrap();
        let b_dl = Interval::from_bounds(-0.08_f64, 0.08).unwrap();

        let eval_exact = |vdd: f64, temp: f64, dvth: f64, dl: f64| -> f64 {
            let vov = vdd - (0.35 + dvth - 0.0008 * temp);
            let inv_vov15 = 1.0 / (vov * vov.sqrt());
            vdd * inv_vov15 * (1.0 + dl) * (0.002 * temp).exp()
        };

        // 1. Naive multivariate interval arithmetic (suffers severe Vdd dependency blow-up!).
        let iv_vov = b_vdd
            - (Interval::point(0.35).unwrap() + b_dvth - Interval::point(0.0008).unwrap() * b_t);
        let iv_tpd = b_vdd.checked_div(iv_vov * iv_vov.sqrt().unwrap()).unwrap()
            * (Interval::ONE + b_dl)
            * (Interval::point(0.002).unwrap() * b_t).exp();

        // 2. Certified 4D order-4 Multivariate Taylor Model!
        let [vdd, temp, dvth, dl] =
            MultiTaylorModel::<f64, 4, 4>::variables([b_vdd, b_t, b_dvth, b_dl]).unwrap();

        let c_035 = MultiTaylorModel::<f64, 4, 4>::constant(0.35).unwrap();
        let c_1 = MultiTaylorModel::<f64, 4, 4>::constant(1.0).unwrap();
        let vth = &(&c_035 + &dvth) - &temp.scale(Interval::point(0.0008).unwrap());
        let vov = &vdd - &vth;
        let vov15 = &vov * &vov.sqrt().unwrap();
        let temp_fac = temp.scale(Interval::point(0.002).unwrap()).exp().unwrap();
        let tm_tpd = &(&vdd.checked_div(&vov15).unwrap() * &(&c_1 + &dl)) * &temp_fac;

        let tm_enc = tm_tpd.enclosure();
        let tm_sub = tm_tpd.enclosure_subdivided(4);

        // Verify strict containment of all 16 corners + 5^4 = 625 grid points!
        let mut true_min = f64::INFINITY;
        let mut true_max = f64::NEG_INFINITY;

        for i0 in 0..5 {
            let v = 0.85 + 0.10 * (i0 as f64) / 4.0;
            for i1 in 0..5 {
                let t = -20.0 + 120.0 * (i1 as f64) / 4.0;
                for i2 in 0..5 {
                    let dv = -0.03 + 0.06 * (i2 as f64) / 4.0;
                    for i3 in 0..5 {
                        let d = -0.08 + 0.16 * (i3 as f64) / 4.0;
                        let exact = eval_exact(v, t, dv, d);
                        true_min = true_min.min(exact);
                        true_max = true_max.max(exact);

                        assert!(
                            tm_enc.contains(exact),
                            "tm_enc {tm_enc:?} missed exact={exact} at ({v},{t},{dv},{d})"
                        );
                        assert!(
                            tm_sub.contains(exact),
                            "tm_sub {tm_sub:?} missed exact={exact} at ({v},{t},{dv},{d})"
                        );
                    }
                }
            }
        }

        let naive_w = iv_tpd.width().unwrap();
        let tm_w = tm_enc.width().unwrap();
        let sub_w = tm_sub.width().unwrap();
        let true_w = true_max - true_min;

        // Taylor Model enclosure is strictly tighter than naive interval arithmetic and
        // subdivided Taylor Model cuts width by nearly 2x while enclosing all 625 corners!
        assert!(
            tm_w < 0.75 * naive_w,
            "tm_w={tm_w} vs naive_w={naive_w}, true_w={true_w}"
        );
        assert!(
            sub_w < 0.60 * naive_w && sub_w < 1.45 * true_w,
            "sub_w={sub_w} vs true_w={true_w}, naive_w={naive_w}"
        );

        // Also verify point evaluation and transcendental identity sin^2(x + y) + cos^2(x + y) == 1.
        let center_pt = tm_tpd.eval_point([0.0, 0.0, 0.0, 0.0]).unwrap();
        assert!(center_pt.contains(eval_exact(0.90, 40.0, 0.0, 0.0)));

        let [ax, ay] = MultiTaylorModel::<f64, 2, 5>::variables([
            Interval::from_bounds(0.1, 0.4).unwrap(),
            Interval::from_bounds(-0.2, 0.3).unwrap(),
        ])
        .unwrap();
        let sum = &ax + &ay;
        let pyth = (sum.sin().unwrap().square() + sum.cos().unwrap().square()).enclosure();
        assert!(pyth.contains(1.0), "pyth={pyth:?}");
        assert!(pyth.width().unwrap() < 1e-3, "pyth={pyth:?}");

        let exp_ln = ax.exp().unwrap().ln().unwrap();
        let diff_ln = (&exp_ln - &ax).enclosure();
        assert!(diff_ln.contains(0.0), "diff_ln={diff_ln:?}");
        assert!(diff_ln.width().unwrap() < 1e-3, "diff_ln={diff_ln:?}");
    }
}

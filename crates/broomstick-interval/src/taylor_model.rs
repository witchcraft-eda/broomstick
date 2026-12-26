//! Certified univariate Taylor Models (`TaylorModel<F, const N: usize>`).
//!
//! A `TaylorModel<F, N>` represents a smooth function $f(x)$ over a bounded
//! domain $D = [a, b]$ mapped to the canonical normalized parameter $t \in [-1, 1]$
//! as a floating-point polynomial of degree at most $N - 1$ plus an
//! outward-rounded interval remainder enclosure $I_{\mathrm{rem}}$:
//!
//! $$\forall t \in [-1, 1], \qquad f(m + r t) \in \sum_{k=0}^{N-1} c_k t^k + I_{\mathrm{rem}}$$
//!
//! Every arithmetic rounding error, truncated product term ($k \ge N$), and
//! elementary Lagrange remainder is rigorously enclosed using [`Interval<F>`]
//! and swept into `remainder`, eliminating the classic interval dependency
//! problem on tightly coupled nonlinear expressions (`x - x`, `x * (1 - x)`,
//! `sin²(x) + cos²(x)`, rational functions, and certified Picard ODE steps).
//!
//! Pure `#![no_std]` with `#![forbid(unsafe_code)]`.
#![forbid(unsafe_code)]

use core::ops::{Add, Neg, Sub};

use crate::{EnclosureError, EnclosureScalar, Interval};

/// Certified univariate Taylor Model storing `N` polynomial coefficients
/// `[c_0, c_1, ..., c_{N-1}]` over normalized parameter $t \in [-1, 1]$ and
/// an outward-rounded remainder [`Interval<F>`].
///
/// The polynomial degree is `N - 1` (`N >= 1`). Construct independent variables
/// via [`TaylorModel::variable`] and constants via [`TaylorModel::constant`] or
/// [`TaylorModel::from_interval`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[must_use]
pub struct TaylorModel<F: EnclosureScalar, const N: usize> {
    coeffs: [F; N],
    remainder: Interval<F>,
}

#[cfg(feature = "serde")]
mod taylor_serde {
    use core::fmt;
    use core::marker::PhantomData;

    use serde::de::{IgnoredAny, MapAccess, SeqAccess, Visitor};
    use serde::ser::{SerializeSeq, SerializeStruct};
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    use super::{EnclosureScalar, Interval, TaylorModel};

    struct ArrayRef<'a, F, const N: usize>(&'a [F; N]);

    impl<F: Serialize, const N: usize> Serialize for ArrayRef<'_, F, N> {
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            let mut seq = serializer.serialize_seq(Some(N))?;

            for item in self.0 {
                seq.serialize_element(item)?;
            }

            seq.end()
        }
    }

    struct ArrayOwned<F, const N: usize>([F; N]);

    impl<'de, F: Deserialize<'de> + Copy, const N: usize> Deserialize<'de> for ArrayOwned<F, N> {
        fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
            struct ArrayVisitor<F, const N: usize>(PhantomData<F>);

            impl<'de, F: Deserialize<'de> + Copy, const N: usize> Visitor<'de> for ArrayVisitor<F, N> {
                type Value = [F; N];

                fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                    write!(formatter, "an array of {N} coefficients")
                }

                fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                    let mut slots: [Option<F>; N] = [None; N];

                    for (index, slot) in slots.iter_mut().enumerate() {
                        let Some(val) = seq.next_element()? else {
                            return Err(serde::de::Error::invalid_length(index, &self));
                        };
                        *slot = Some(val);
                    }

                    if seq.next_element::<IgnoredAny>()?.is_some() {
                        return Err(serde::de::Error::invalid_length(N + 1, &self));
                    }

                    Ok(slots.map(|slot| slot.expect("every slot populated above")))
                }
            }

            deserializer
                .deserialize_seq(ArrayVisitor::<F, N>(PhantomData))
                .map(Self)
        }
    }

    impl<F, const N: usize> Serialize for TaylorModel<F, N>
    where
        F: EnclosureScalar + Serialize,
    {
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            let mut state = serializer.serialize_struct("TaylorModel", 2)?;
            state.serialize_field("coeffs", &ArrayRef(&self.coeffs))?;
            state.serialize_field("remainder", &self.remainder)?;
            state.end()
        }
    }

    impl<'de, F, const N: usize> Deserialize<'de> for TaylorModel<F, N>
    where
        F: EnclosureScalar + Deserialize<'de>,
    {
        fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
            enum Field {
                Coeffs,
                Remainder,
            }

            impl<'de> Deserialize<'de> for Field {
                fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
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

            struct TmVisitor<F, const N: usize>(PhantomData<F>);

            impl<'de, F, const N: usize> Visitor<'de> for TmVisitor<F, N>
            where
                F: EnclosureScalar + Deserialize<'de>,
            {
                type Value = TaylorModel<F, N>;

                fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                    formatter.write_str("struct TaylorModel")
                }

                fn visit_map<V: MapAccess<'de>>(self, mut map: V) -> Result<Self::Value, V::Error> {
                    let mut coeffs: Option<ArrayOwned<F, N>> = None;
                    let mut remainder: Option<Interval<F>> = None;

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

                    let coeffs = coeffs
                        .ok_or_else(|| serde::de::Error::missing_field("coeffs"))?
                        .0;
                    let remainder =
                        remainder.ok_or_else(|| serde::de::Error::missing_field("remainder"))?;

                    if coeffs.iter().any(|&c| Interval::point(c).is_err()) {
                        return Err(serde::de::Error::custom(
                            "TaylorModel contains non-finite polynomial coefficient",
                        ));
                    }

                    Ok(TaylorModel { coeffs, remainder })
                }
            }

            deserializer.deserialize_struct(
                "TaylorModel",
                &["coeffs", "remainder"],
                TmVisitor::<F, N>(PhantomData),
            )
        }
    }
}

/// Exact monomial enclosure $T_k = \{ t^k : t \in [-1, 1] \}$:
/// `[1, 1]` for `k == 0`, `[0, 1]` for even `k >= 2`, `[-1, 1]` for odd `k`.
#[inline]
fn unit_monomial_enclosure<F: EnclosureScalar>(k: usize) -> Interval<F> {
    if k == 0 {
        Interval::ONE
    } else if k.is_multiple_of(2) {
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

impl<F: EnclosureScalar, const N: usize> TaylorModel<F, N> {
    #[inline]
    fn zero_scalar() -> F {
        Interval::<F>::ZERO.upper().unwrap()
    }

    /// Construct a certified constant Taylor Model from an exact finite scalar `c`.
    ///
    /// # Errors
    ///
    /// Rejects NaN and infinite values via [`Interval::point`].
    pub fn constant(value: F) -> Result<Self, EnclosureError> {
        let pt = Interval::point(value)?;
        Ok(Self::from_interval(pt))
    }

    /// Construct a certified constant Taylor Model enclosing an arbitrary [`Interval<F>`].
    pub fn from_interval(value: Interval<F>) -> Self {
        let mut coeffs = [Self::zero_scalar(); N];

        if N == 0 {
            return Self {
                coeffs,
                remainder: value,
            };
        }

        let (mid, delta) = split_coeff(value);
        coeffs[0] = mid;

        Self {
            coeffs,
            remainder: delta,
        }
    }

    /// Construct the identity variable $x(t) = m + r t$ over a bounded, nonempty
    /// interval `domain = [a, b]`.
    ///
    /// Sets $c_0 = m$ (midpoint of `domain`) and $c_1 = r = \max(|a - m|, |b - m|)$
    /// computed with outward rounding, so for every $x \in [a, b]$ there exists
    /// $t \in [-1, 1]$ with $x = m + r t$ **exactly** in $\mathbb{R}$ and zero
    /// remainder width. For `N == 1`, the centered variation `domain - m` is
    /// placed directly into `remainder`.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::Empty`] for an empty domain or
    /// [`EnclosureError::OutsideDomain`] for an unbounded domain.
    pub fn variable(domain: Interval<F>) -> Result<Self, EnclosureError> {
        if domain.is_empty() {
            return Err(EnclosureError::Empty);
        }

        if !domain.is_bounded() {
            return Err(EnclosureError::OutsideDomain);
        }

        let mid = domain.midpoint().ok_or(EnclosureError::OutsideDomain)?;
        let centered = domain - Interval::point(mid)?;
        let mut coeffs = [Self::zero_scalar(); N];

        if N == 0 {
            return Ok(Self {
                coeffs,
                remainder: domain,
            });
        }

        coeffs[0] = mid;

        if N == 1 {
            return Ok(Self {
                coeffs,
                remainder: centered,
            });
        }

        let radius = centered.magnitude().ok_or(EnclosureError::OutsideDomain)?;

        if Interval::point(radius).is_err() {
            return Err(EnclosureError::OutsideDomain);
        }

        coeffs[1] = radius;

        Ok(Self {
            coeffs,
            remainder: Interval::ZERO,
        })
    }

    /// Construct a Taylor Model directly from explicit polynomial coefficients
    /// and a certified remainder enclosure.
    ///
    /// # Errors
    ///
    /// Rejects non-finite polynomial coefficients.
    pub fn from_parts(coeffs: [F; N], remainder: Interval<F>) -> Result<Self, EnclosureError> {
        for &c in &coeffs {
            let _ = Interval::point(c)?;
        }

        Ok(Self { coeffs, remainder })
    }

    /// Polynomial coefficients `[c_0, c_1, ..., c_{N-1}]` on $t \in [-1, 1]$.
    #[inline]
    #[must_use]
    pub const fn coeffs(&self) -> &[F; N] {
        &self.coeffs
    }

    /// Certified outward-rounded remainder interval $I_{\mathrm{rem}}$.
    #[inline]
    pub const fn remainder(&self) -> Interval<F> {
        self.remainder
    }

    /// Certified enclosure of the polynomial part $P(t) = \sum_{k=0}^{N-1} c_k t^k$
    /// over $t \in [-1, 1]$, using exact quadratic extremum bounding on
    /// $c_0 + c_1 t + c_2 t^2$ combined with intersected Horner and monomial
    /// enclosures for higher-degree terms $k \ge 3$.
    pub fn poly_enclosure(&self) -> Interval<F> {
        if N == 0 {
            return Interval::ZERO;
        }

        let unit = (-Interval::ONE).hull(Interval::ONE);

        // 1. Direct monomial + exact quadratic bound.
        let c0 = Interval::point(self.coeffs[0]).unwrap_or_else(|_| Interval::entire());
        let mut quad = c0;

        if N == 2 {
            let c1 = Interval::point(self.coeffs[1]).unwrap_or_else(|_| Interval::entire());
            quad = c0 + c1 * unit;
        } else if N >= 3 {
            let c1 = Interval::point(self.coeffs[1]).unwrap_or_else(|_| Interval::entire());
            let c2 = Interval::point(self.coeffs[2]).unwrap_or_else(|_| Interval::entire());

            // Exact endpoints q(-1) and q(+1).
            let q_minus = c0 - c1 + c2;
            let q_plus = c0 + c1 + c2;
            quad = q_minus.hull(q_plus);

            // Include interior stationary point t* = -c1 / (2 c2) whenever it can lie in [-1, 1].
            if !c2.contains_zero() {
                let two_c2 = int_interval::<F>(2) * c2;

                if let Ok(t_star) = (-c1).checked_div(two_c2)
                    && t_star.overlaps(unit)
                {
                    let four_c2 = int_interval::<F>(4) * c2;

                    if let Ok(delta) = c1.square().checked_div(four_c2) {
                        quad = quad.hull(c0 - delta);
                    } else {
                        quad =
                            (c0 + c1 * unit + c2 * unit_monomial_enclosure(2)).intersection(quad);
                    }
                }
            }
        }

        // Higher-order tail k >= 3: bound by intersection of monomial sum and Horner on [-1, 1].
        let mut tail_direct = Interval::ZERO;

        for (k, &c) in self.coeffs.iter().enumerate().skip(3) {
            let ck = Interval::point(c).unwrap_or_else(|_| Interval::entire());
            tail_direct += ck * unit_monomial_enclosure(k);
        }

        let quad_plus_tail = quad + tail_direct;

        // 2. Full Horner evaluation over [-1, 1]; intersecting two sound enclosures is strictly sound.
        let mut horner = Interval::ZERO;

        for k in (0..N).rev() {
            let ck = Interval::point(self.coeffs[k]).unwrap_or_else(|_| Interval::entire());
            horner = horner * unit + ck;
        }

        quad_plus_tail.intersection(horner)
    }

    /// Certified enclosure of $P(t) + I_{\mathrm{rem}}$ over all $t \in [-1, 1]$.
    #[inline]
    pub fn enclosure(&self) -> Interval<F> {
        self.poly_enclosure() + self.remainder
    }

    /// Tighter certified enclosure obtained by subdividing $t \in [-1, 1]$ into
    /// `subdivisions` equal subintervals (`subdivisions >= 1`) and taking the
    /// hull of Horner interval evaluations plus `remainder`.
    pub fn enclosure_subdivided(&self, subdivisions: usize) -> Interval<F> {
        if subdivisions <= 1 || N <= 2 {
            return self.enclosure();
        }

        let n_iv = int_interval::<F>(subdivisions);
        let two = int_interval::<F>(2);
        let mut hull = Interval::empty();

        for i in 0..subdivisions {
            let i0 = int_interval::<F>(i);
            let i1 = int_interval::<F>(i + 1);
            let lo = (two * i0)
                .checked_div(n_iv)
                .unwrap_or_else(|_| Interval::entire())
                - Interval::ONE;
            let hi = (two * i1)
                .checked_div(n_iv)
                .unwrap_or_else(|_| Interval::entire())
                - Interval::ONE;
            let t_sub = lo.hull(hi);

            let mut val = Interval::ZERO;

            for k in (0..N).rev() {
                let ck = Interval::point(self.coeffs[k]).unwrap_or_else(|_| Interval::entire());
                val = val * t_sub + ck;
            }

            hull = hull.hull(val);
        }

        (hull + self.remainder).intersection(self.enclosure())
    }

    /// Certified evaluation at a specific parameter $t \in [-1, 1]$ (or sub-interval $t \subseteq [-1, 1]$).
    pub fn eval_interval(&self, t: Interval<F>) -> Interval<F> {
        let mut val = Interval::ZERO;

        for k in (0..N).rev() {
            let ck = Interval::point(self.coeffs[k]).unwrap_or_else(|_| Interval::entire());
            val = val * t + ck;
        }

        val + self.remainder
    }

    /// Strip a finite center `c0` (the midpoint of `self.enclosure()` when bounded,
    /// minimizing `|delta|` symmetrically across `[-1, 1]`), returning `(c0_interval, delta_model)`
    /// such that `self == c0 + delta_model` strictly in $\mathbb{R}$.
    fn split_centered(&self) -> (Interval<F>, Self) {
        if N == 0 {
            return (Interval::ZERO, *self);
        }

        let enc = self.enclosure();
        let center = enc.midpoint().unwrap_or(self.coeffs[0]);
        let c0 = Interval::point(center).unwrap_or_else(|_| Interval::entire());
        let old_c0 = Interval::point(self.coeffs[0]).unwrap_or_else(|_| Interval::entire());
        let (d0, d0_rem) = split_coeff(old_c0 - c0);

        let mut delta_coeffs = self.coeffs;
        delta_coeffs[0] = d0;

        (
            c0,
            Self {
                coeffs: delta_coeffs,
                remainder: self.remainder + d0_rem,
            },
        )
    }

    /// Certified multiplication `self * rhs`, sweeping both coefficient rounding
    /// residuals and truncated degree `>= N` cross-terms into `remainder`.
    fn mul_model(self, rhs: Self) -> Self {
        let mut coeffs = [Self::zero_scalar(); N];
        let mut rem = Interval::ZERO;

        for (k, slot) in coeffs.iter_mut().enumerate() {
            let mut sum = Interval::ZERO;

            for i in 0..=k {
                let a = Interval::point(self.coeffs[i]).unwrap_or_else(|_| Interval::entire());
                let b = Interval::point(rhs.coeffs[k - i]).unwrap_or_else(|_| Interval::entire());
                sum += a * b;
            }

            let (mid, delta) = split_coeff(sum);
            *slot = mid;
            rem += delta * unit_monomial_enclosure(k);
        }

        // Sweep truncated high-order cross terms k = N..=2*(N-1).
        if N > 0 {
            for k in N..=(2 * N - 2) {
                let mut sum = Interval::ZERO;
                let i_start = k + 1 - N;

                for i in i_start..N {
                    let a = Interval::point(self.coeffs[i]).unwrap_or_else(|_| Interval::entire());
                    let b =
                        Interval::point(rhs.coeffs[k - i]).unwrap_or_else(|_| Interval::entire());
                    sum += a * b;
                }

                rem += sum * unit_monomial_enclosure(k);
            }
        }

        // Remainder cross-terms: P_a(T) * I_b + P_b(T) * I_a + I_a * I_b.
        if !rhs.remainder.is_empty() && rhs.remainder != Interval::ZERO {
            rem += self.poly_enclosure() * rhs.remainder;
        }

        if !self.remainder.is_empty() && self.remainder != Interval::ZERO {
            rem += rhs.poly_enclosure() * self.remainder;
            rem += self.remainder * rhs.remainder;
        }

        Self {
            coeffs,
            remainder: rem,
        }
    }

    /// Certified square `self * self` exploiting even-power symmetry.
    #[inline]
    pub fn square(self) -> Self {
        self.mul_model(self)
    }

    /// Certified non-negative integer power `self^exp` via binary exponentiation.
    pub fn powi(self, mut exp: u32) -> Self {
        let mut acc = Self::from_interval(Interval::ONE);
        let mut base = self;

        while exp > 0 {
            if exp & 1 == 1 {
                acc = acc.mul_model(base);
            }

            exp >>= 1;

            if exp > 0 {
                base = base.square();
            }
        }

        acc
    }

    /// Certified scalar multiplication by an exact `Interval<F>` factor.
    pub fn scale_interval(self, factor: Interval<F>) -> Self {
        let mut coeffs = [Self::zero_scalar(); N];
        let mut rem = self.remainder * factor;

        for (k, slot) in coeffs.iter_mut().enumerate() {
            let ck = Interval::point(self.coeffs[k]).unwrap_or_else(|_| Interval::entire());
            let prod = ck * factor;
            let (mid, delta) = split_coeff(prod);
            *slot = mid;
            rem += delta * unit_monomial_enclosure(k);
        }

        Self {
            coeffs,
            remainder: rem,
        }
    }

    /// Evaluate the degree-`(N - 1)` Taylor polynomial $\sum_{k=0}^{N-1} A_k \delta^k$
    /// in certified Taylor Model arithmetic and add `lagrange_rem` into the remainder.
    fn compose_series(
        delta: Self,
        series_coeffs: &[Interval<F>; N],
        lagrange_rem: Interval<F>,
    ) -> Self {
        if N == 0 {
            return Self {
                coeffs: [Self::zero_scalar(); N],
                remainder: lagrange_rem,
            };
        }

        let mut acc = Self::from_interval(series_coeffs[N - 1]);

        for k in (0..(N - 1)).rev() {
            acc = acc.mul_model(delta) + Self::from_interval(series_coeffs[k]);
        }

        acc.remainder += lagrange_rem;
        acc
    }

    /// Certified reciprocal $1 / M(t)$ via centered geometric expansion around
    /// $c_0 = \mathrm{mid}(X)$ and exact algebraic remainder $(-1)^N \Delta^N / (c_0^N X)$.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::DivisionByZero`] if the enclosure $X = M([-1, 1])$
    /// contains zero or is unbounded.
    pub fn recip(self) -> Result<Self, EnclosureError> {
        let x_enc = self.enclosure();

        if x_enc.is_empty() {
            return Err(EnclosureError::Empty);
        }

        if x_enc.contains_zero() || !x_enc.is_bounded() {
            return Err(EnclosureError::DivisionByZero);
        }

        let (c0, delta) = self.split_centered();

        if c0.contains_zero() {
            return Err(EnclosureError::DivisionByZero);
        }

        let inv_c0 = Interval::ONE.checked_div(c0)?;
        let mut a = [Interval::<F>::ZERO; N];

        if N > 0 {
            let mut term = inv_c0;
            a[0] = term;

            for slot in a.iter_mut().skip(1) {
                term = -term * inv_c0;
                *slot = term;
            }
        }

        // Exact identity: 1/(c0 + d) = sum_{k=0}^{N-1} (-1)^k d^k / c0^{k+1} + (-1)^N d^N / (c0^N (c0 + d)).
        let delta_enc = delta.enclosure();
        let inv_x = Interval::ONE.checked_div(x_enc)?;
        let sign = if N.is_multiple_of(2) {
            Interval::ONE
        } else {
            -Interval::ONE
        };
        let lagrange = sign * inv_c0.powi(N as i32)? * inv_x * delta_enc.powi(N as i32)?;

        Ok(Self::compose_series(delta, &a, lagrange))
    }

    /// Certified division `self / rhs`.
    ///
    /// # Errors
    ///
    /// Propagates [`EnclosureError::DivisionByZero`] if `rhs.enclosure()` contains zero.
    pub fn checked_div(self, rhs: Self) -> Result<Self, EnclosureError> {
        Ok(self.mul_model(rhs.recip()?))
    }

    /// Certified square root $\sqrt{M(t)}$ via generalized binomial Taylor series
    /// around $c_0 > 0$ and Lagrange remainder.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::OutsideDomain`] if $M([-1, 1])$ is not strictly positive.
    pub fn sqrt(self) -> Result<Self, EnclosureError> {
        let x_enc = self.enclosure();

        if x_enc.is_empty() {
            return Err(EnclosureError::Empty);
        }

        if !x_enc.is_bounded() || x_enc.contains_zero() || x_enc.sqrt().is_err() {
            return Err(EnclosureError::OutsideDomain);
        }

        let (c0, delta) = self.split_centered();
        let sqrt_c0 = c0.sqrt()?;
        let inv_c0 = Interval::ONE.checked_div(c0)?;
        let mut a = [Interval::<F>::ZERO; N];

        // Recurrence for generalized binomial coefficient binom(1/2, k):
        // b_0 = 1, b_k = b_{k-1} * (3 - 2k) / (2k).
        let mut binom = Interval::ONE;

        if N > 0 {
            a[0] = sqrt_c0;
            let mut pow_inv_c0 = Interval::ONE;

            for (k, slot) in a.iter_mut().enumerate().skip(1) {
                binom = if k == 1 {
                    Interval::ONE.checked_div(int_interval::<F>(2))?
                } else {
                    let num = int_interval::<F>(2 * k - 3);
                    let den = int_interval::<F>(2 * k);
                    -binom * num.checked_div(den)?
                };
                pow_inv_c0 *= inv_c0;
                *slot = binom * sqrt_c0 * pow_inv_c0;
            }
        }

        // Next binomial coefficient binom(1/2, N) for Lagrange remainder.
        let binom_n = if N == 0 {
            Interval::ONE
        } else if N == 1 {
            Interval::ONE.checked_div(int_interval::<F>(2))?
        } else {
            let num = int_interval::<F>(2 * N - 3);
            let den = int_interval::<F>(2 * N);
            -binom * num.checked_div(den)?
        };

        let delta_enc = delta.enclosure();
        let sqrt_x = x_enc.sqrt()?;
        let inv_x = Interval::ONE.checked_div(x_enc)?;
        let lagrange = binom_n * sqrt_x * inv_x.powi(N as i32)? * delta_enc.powi(N as i32)?;

        Ok(Self::compose_series(delta, &a, lagrange))
    }

    /// Certified antiderivative $\int_0^t M(s) \cdot r \, ds$ for Picard–Lindelöf
    /// verified ODE integration on a domain of half-width `radius` ($x = m + r t$).
    ///
    /// Sweeps the degree-$N$ integrated term $r \frac{c_{N-1}}{N} t^N$ and the
    /// integrated remainder $r \cdot I_{\mathrm{rem}} \cdot [-1, 1]$ rigorously
    /// into `remainder`.
    ///
    /// # Errors
    ///
    /// Rejects non-finite `radius`.
    pub fn integrate(self, radius: F) -> Result<Self, EnclosureError> {
        let r_iv = Interval::point(radius)?;
        let unit = (-Interval::ONE).hull(Interval::ONE);
        let mut coeffs = [Self::zero_scalar(); N];
        let mut rem = r_iv * self.remainder * unit;

        if N > 0 {
            for k in 0..(N - 1) {
                let ck = Interval::point(self.coeffs[k])?;
                let term = (r_iv * ck).checked_div(int_interval::<F>(k + 1))?;
                let (mid, delta) = split_coeff(term);
                coeffs[k + 1] = mid;
                rem += delta * unit_monomial_enclosure(k + 1);
            }

            // Highest-order coefficient integrates to degree N -> sweep into remainder.
            let c_last = Interval::point(self.coeffs[N - 1])?;
            let tail = (r_iv * c_last).checked_div(int_interval::<F>(N))?;
            rem += tail * unit_monomial_enclosure(N);
        }

        Ok(Self {
            coeffs,
            remainder: rem,
        })
    }

    /// Certified exponential $\exp(M(t))$ using [`Interval::exp`] for the expansion
    /// point $c_0$ and Lagrange remainder $e^X \Delta^N / N!$.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::Empty`] for an empty model.
    #[cfg(feature = "exact")]
    pub fn exp(self) -> Result<Self, EnclosureError> {
        let x_enc = self.enclosure();

        if x_enc.is_empty() {
            return Err(EnclosureError::Empty);
        }

        let (c0, delta) = self.split_centered();
        let exp_c0 = c0.exp();
        let mut a = [Interval::<F>::ZERO; N];

        for (k, slot) in a.iter_mut().enumerate() {
            *slot = exp_c0.checked_div(factorial_interval(k))?;
        }

        let delta_enc = delta.enclosure();
        let lagrange =
            x_enc.exp().checked_div(factorial_interval(N))? * delta_enc.powi(N as i32)?;

        Ok(Self::compose_series(delta, &a, lagrange))
    }

    /// Certified natural logarithm $\ln(M(t))$ around $c_0 > 0$ with Lagrange
    /// remainder $(-1)^{N-1} \Delta^N / (N X^N)$.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::OutsideDomain`] if $M([-1, 1])$ is not strictly positive.
    #[cfg(feature = "exact")]
    pub fn ln(self) -> Result<Self, EnclosureError> {
        let x_enc = self.enclosure();

        if x_enc.is_empty() {
            return Err(EnclosureError::Empty);
        }

        if !x_enc.is_bounded() || x_enc.contains_zero() || x_enc.sqrt().is_err() {
            return Err(EnclosureError::OutsideDomain);
        }

        let (c0, delta) = self.split_centered();
        let ln_c0 = c0.ln()?;
        let inv_c0 = Interval::ONE.checked_div(c0)?;
        let mut a = [Interval::<F>::ZERO; N];

        if N > 0 {
            a[0] = ln_c0;
            let mut pow_neg_inv = -Interval::ONE;

            for (k, slot) in a.iter_mut().enumerate().skip(1) {
                pow_neg_inv = -pow_neg_inv * inv_c0;
                *slot = pow_neg_inv.checked_div(int_interval::<F>(k))?;
            }
        }

        // Exact MVT integral remainder: (-1)^{N-1} / c0^{N-1} * int_0^d s^{N-1}/(c0+s) ds
        // lies strictly in (-1)^{N-1} * d^N / (N * c0^{N-1} * X).
        let delta_enc = delta.enclosure();
        let inv_x = Interval::ONE.checked_div(x_enc)?;
        let sign = if N == 0 || N % 2 == 1 {
            Interval::ONE
        } else {
            -Interval::ONE
        };
        let lagrange = if N == 0 {
            x_enc.ln()?
        } else {
            (sign * inv_c0.powi((N - 1) as i32)? * inv_x * delta_enc.powi(N as i32)?)
                .checked_div(int_interval::<F>(N))?
        };

        Ok(Self::compose_series(delta, &a, lagrange))
    }

    /// Certified sine $\sin(M(t))$ via cyclic derivatives at $c_0$ and Lagrange remainder.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::Empty`] for an empty model.
    #[cfg(feature = "exact")]
    pub fn sin(self) -> Result<Self, EnclosureError> {
        self.trig_impl(false)
    }

    /// Certified cosine $\cos(M(t))$ via cyclic derivatives at $c_0$ and Lagrange remainder.
    ///
    /// # Errors
    ///
    /// Returns [`EnclosureError::Empty`] for an empty model.
    #[cfg(feature = "exact")]
    pub fn cos(self) -> Result<Self, EnclosureError> {
        self.trig_impl(true)
    }

    #[cfg(feature = "exact")]
    fn trig_impl(self, is_cos: bool) -> Result<Self, EnclosureError> {
        let x_enc = self.enclosure();

        if x_enc.is_empty() {
            return Err(EnclosureError::Empty);
        }

        let (c0, delta) = self.split_centered();
        let s0 = c0.sin();
        let k0 = c0.cos();
        let cycle = if is_cos {
            [k0, -s0, -k0, s0]
        } else {
            [s0, k0, -s0, -k0]
        };

        let mut a = [Interval::<F>::ZERO; N];

        for (k, slot) in a.iter_mut().enumerate() {
            *slot = cycle[k & 3].checked_div(factorial_interval(k))?;
        }

        let sx = x_enc.sin();
        let cx = x_enc.cos();
        let deriv_n = match (is_cos, N & 3) {
            (false, 0) | (true, 3) => sx,
            (false, 1) | (true, 0) => cx,
            (false, 2) | (true, 1) => -sx,
            _ => -cx,
        };

        let delta_enc = delta.enclosure();
        let lagrange = deriv_n.checked_div(factorial_interval(N))? * delta_enc.powi(N as i32)?;

        Ok(Self::compose_series(delta, &a, lagrange))
    }
}

impl<F: EnclosureScalar, const N: usize> Neg for TaylorModel<F, N> {
    type Output = Self;

    fn neg(self) -> Self::Output {
        let mut coeffs = [Self::zero_scalar(); N];

        for (i, slot) in coeffs.iter_mut().enumerate() {
            let neg_c = -Interval::point(self.coeffs[i]).unwrap_or_else(|_| Interval::entire());
            *slot = neg_c.lower().unwrap_or_else(Self::zero_scalar);
        }

        Self {
            coeffs,
            remainder: -self.remainder,
        }
    }
}

impl<F: EnclosureScalar, const N: usize> Add for TaylorModel<F, N> {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        let mut coeffs = [Self::zero_scalar(); N];
        let mut rem = self.remainder + rhs.remainder;

        for (k, slot) in coeffs.iter_mut().enumerate() {
            let a = Interval::point(self.coeffs[k]).unwrap_or_else(|_| Interval::entire());
            let b = Interval::point(rhs.coeffs[k]).unwrap_or_else(|_| Interval::entire());
            let (mid, delta) = split_coeff(a + b);
            *slot = mid;
            rem += delta * unit_monomial_enclosure(k);
        }

        Self {
            coeffs,
            remainder: rem,
        }
    }
}

impl<F: EnclosureScalar, const N: usize> Sub for TaylorModel<F, N> {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self::Output {
        let mut coeffs = [Self::zero_scalar(); N];
        let mut rem = self.remainder - rhs.remainder;

        for (k, slot) in coeffs.iter_mut().enumerate() {
            let a = Interval::point(self.coeffs[k]).unwrap_or_else(|_| Interval::entire());
            let b = Interval::point(rhs.coeffs[k]).unwrap_or_else(|_| Interval::entire());
            let (mid, delta) = split_coeff(a - b);
            *slot = mid;
            rem += delta * unit_monomial_enclosure(k);
        }

        Self {
            coeffs,
            remainder: rem,
        }
    }
}

impl<F: EnclosureScalar, const N: usize> core::ops::Mul for TaylorModel<F, N> {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: Self) -> Self::Output {
        self.mul_model(rhs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn taylor_model_eliminates_interval_dependency_on_polynomials_and_rationals() {
        let dom = Interval::from_bounds(0.0_f64, 1.0).unwrap();
        let x = TaylorModel::<f64, 6>::variable(dom).unwrap();
        let one = TaylorModel::<f64, 6>::constant(1.0).unwrap();

        // 1. x - x == [0, 0] with zero width (naive interval gives [-1, 1] width 2!).
        let zero = (x - x).enclosure();
        assert_eq!(zero, Interval::ZERO);

        // 2. x * (1 - x) on [0, 1] has exact range [0, 0.25] (naive interval gives [0, 1]!).
        let quad_tm = (x * (one - x)).enclosure();
        let quad_naive = dom * (Interval::ONE - dom);

        assert!(quad_tm.contains(0.0));
        assert!(quad_tm.contains(0.25));
        assert!(quad_tm.width().unwrap() <= 0.25 + 1e-14);
        assert!(quad_tm.width().unwrap() * 3.9 < quad_naive.width().unwrap());

        // 3. Rational x / (1 + x^2) on [0.5, 1.5]: exact range is [0.4, 0.5] (width 0.10).
        let dom_r = Interval::from_bounds(0.5_f64, 1.5).unwrap();
        let xr = TaylorModel::<f64, 8>::variable(dom_r).unwrap();
        let one8 = TaylorModel::<f64, 8>::constant(1.0).unwrap();
        let rat_tm = xr.checked_div(one8 + xr.square()).unwrap();
        let rat_enc = rat_tm.enclosure_subdivided(16);
        let rat_naive = dom_r.checked_div(Interval::ONE + dom_r.square()).unwrap();

        for k in 0..=100 {
            let xv = 0.5 + (k as f64) / 100.0;
            let exact = xv / (1.0 + xv * xv);

            assert!(rat_enc.contains(exact), "missed x={xv}, f={exact}");
        }

        // Within ~8% of the exact range width 0.10, and ~10x tighter than naive intervals!
        assert!(
            rat_enc.width().unwrap() <= 0.115
                && rat_enc.width().unwrap() * 9.0 < rat_naive.width().unwrap(),
            "tm width {} vs naive {}",
            rat_enc.width().unwrap(),
            rat_naive.width().unwrap()
        );
    }

    #[cfg(feature = "exact")]
    #[test]
    fn taylor_model_pythagorean_identity_and_transcendental_enclosures() {
        // sin^2(x) + cos^2(x) == 1 over [0.5, 1.5] (width 1.0)!
        let dom = Interval::from_bounds(0.5_f64, 1.5).unwrap();
        let x = TaylorModel::<f64, 10>::variable(dom).unwrap();

        let pyth_tm = (x.sin().unwrap().square() + x.cos().unwrap().square()).enclosure();
        let pyth_naive = dom.sin().square() + dom.cos().square();

        assert!(pyth_tm.contains(1.0));
        assert!(
            pyth_tm.width().unwrap() < 1e-5,
            "pythagorean width too large: {}",
            pyth_tm.width().unwrap()
        );
        assert!(pyth_tm.width().unwrap() * 100_000.0 < pyth_naive.width().unwrap());

        // exp(ln(x)) == x on [1.5, 2.5]: naive width is 2.0; TaylorModel<f64, 10> is < 2e-6!
        let dom_p = Interval::from_bounds(1.5_f64, 2.5).unwrap();
        let xp = TaylorModel::<f64, 10>::variable(dom_p).unwrap();
        let diff = (xp.ln().unwrap().exp().unwrap() - xp).enclosure();

        assert!(diff.contains(0.0));
        assert!(
            diff.width().unwrap() < 2e-6,
            "exp(ln(x)) - x width too large: {}",
            diff.width().unwrap()
        );

        // sqrt(x)^2 - x == 0 on [2.0, 3.0]: naive width is 2.0; TaylorModel<f64, 10> is < 1e-6!
        let dom_s = Interval::from_bounds(2.0_f64, 3.0).unwrap();
        let xs = TaylorModel::<f64, 10>::variable(dom_s).unwrap();
        let sq_diff = (xs.sqrt().unwrap().square() - xs).enclosure();

        assert!(sq_diff.contains(0.0));
        assert!(
            sq_diff.width().unwrap() < 1e-6,
            "sqrt(x)^2 - x width too large: {}",
            sq_diff.width().unwrap()
        );
    }

    #[cfg(feature = "exact")]
    #[test]
    fn certified_picard_ode_flowpipe_for_exponential_decay() {
        // Verify y'(x) = -y(x), y(0) = 1 over x ∈ [0, 0.25], exact solution y(x) = exp(-x).
        // Shift variable to x = 0.125 + 0.125 * t (t ∈ [-1, 1]):
        // Exact integral from x = 0 (t = -1): y(t) = 1 - int_{-1}^{t} y(s) * 0.125 ds.
        let r = 0.125_f64;
        let dom = Interval::from_bounds(0.0_f64, 0.25).unwrap();
        let x = TaylorModel::<f64, 8>::variable(dom).unwrap();

        // Start from degree-7 Taylor polynomial of exp(-x) around m = 0.125 with initial remainder enclosure.
        let exact_tm = (-x).exp().unwrap();

        // Check Picard contraction on the shifted model y(t) = y(m) - int_0^t y(s) * r ds:
        // Evaluating y at t = 0 gives y(m) = exact_tm.eval_interval(0).
        let ym = TaylorModel::<f64, 8>::from_interval(exact_tm.eval_interval(Interval::ZERO));
        let picard = ym - exact_tm.integrate(r).unwrap();

        // Certified Picard operator encloses exact exp(-x) at every sample point in [0, 0.25]!
        for k in 0..=25 {
            let t = -1.0 + 2.0 * (k as f64) / 25.0;
            let xv = 0.125 + 0.125 * t;
            let flow_enc = picard.eval_interval(Interval::point(t).unwrap());
            let truth = Interval::point(-xv).unwrap().exp();

            assert!(
                truth.is_subset_of(flow_enc),
                "ODE flowpipe missed truth at x={xv}: truth={truth:?}, flow={flow_enc:?}"
            );
            assert!(flow_enc.width().unwrap() < 1e-10);
        }
    }
}

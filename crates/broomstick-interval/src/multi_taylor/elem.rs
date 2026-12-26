//! Elementary transcendental and algebraic compositions for [`super::MultiTaylorModel`].
#![forbid(unsafe_code)]

use alloc::vec::Vec;

use crate::{EnclosureError, EnclosureScalar, Interval};

use super::MultiTaylorModel;

/// Convert a small positive integer `n` into an exact singleton `Interval<F>`.
#[inline]
pub(super) fn int_interval<F: EnclosureScalar>(n: usize) -> Interval<F> {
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

impl<F: EnclosureScalar, const D: usize, const ORD: usize> MultiTaylorModel<F, D, ORD> {
    /// Compose an analytic outer function $g$ with `self` via centered Taylor expansion
    /// of degree `ORD` plus a certified Lagrange remainder term:
    ///
    /// $$g(c_0 + \delta) \in \sum_{k=0}^{\mathrm{ORD}} a_k \delta^k + R_{\mathrm{ORD}+1}(X) \cdot \Delta^{\mathrm{ORD}+1}$$
    ///
    /// where $c_0 = \operatorname{mid}(X)$, $X = \operatorname{enclosure}(\mathrm{self})$,
    /// and $\Delta = \operatorname{enclosure}(\mathrm{self} - c_0)$.
    fn compose_taylor(
        &self,
        delta_tm: &Self,
        taylor_coeffs: &[Interval<F>],
        lagrange_coeff: Interval<F>,
    ) -> Self {
        let delta_enclosure = delta_tm.enclosure();
        let rem_pow = delta_enclosure
            .powi((ORD + 1) as i32)
            .unwrap_or_else(|_| Interval::entire());
        let lagrange_rem = lagrange_coeff * rem_pow;

        let mut acc = Self::from_interval(taylor_coeffs[0]);

        if ORD >= 1 {
            let mut pow = delta_tm.clone();
            let mut next_pow = Self::from_interval(Interval::ZERO);
            let mut scaled = Self::from_interval(Interval::ZERO);
            let mut next_acc = Self::from_interval(Interval::ZERO);

            pow.scale_into(taylor_coeffs[1], &mut scaled);
            acc.add_into(&scaled, &mut next_acc);
            core::mem::swap(&mut acc, &mut next_acc);

            for &ak in taylor_coeffs.iter().skip(2).take(ORD - 1) {
                pow.mul_into(delta_tm, &mut next_pow);
                core::mem::swap(&mut pow, &mut next_pow);

                pow.scale_into(ak, &mut scaled);
                acc.add_into(&scaled, &mut next_acc);
                core::mem::swap(&mut acc, &mut next_acc);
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

        if self.is_constant {
            return Ok(Self::from_interval(x.recip()?));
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

        Ok(self.compose_taylor(&delta_tm, &coeffs, lagrange))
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

        if self.is_constant {
            return Ok(Self::from_interval(sqrt_x));
        }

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

        Ok(self.compose_taylor(&delta_tm, &coeffs, lagrange))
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

        if self.is_constant {
            return Ok(Self::from_interval(x.exp()));
        }

        let c0_iv = Interval::point(c0)?;
        let delta_tm = self - &Self::from_interval(c0_iv);
        let exp_c0 = c0_iv.exp();

        let mut coeffs = Vec::with_capacity(ORD + 1);

        for k in 0..=ORD {
            coeffs.push(exp_c0.checked_div(factorial_interval(k))?);
        }

        let lagrange = x.exp().checked_div(factorial_interval(ORD + 1))?;

        Ok(self.compose_taylor(&delta_tm, &coeffs, lagrange))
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

        let ln_x = x.ln()?;

        if self.is_constant {
            return Ok(Self::from_interval(ln_x));
        }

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

        Ok(self.compose_taylor(&delta_tm, &coeffs, lagrange))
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

        if self.is_constant {
            return Ok(Self::from_interval(x.sin()));
        }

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

        Ok(self.compose_taylor(&delta_tm, &coeffs, lagrange))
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

        if self.is_constant {
            return Ok(Self::from_interval(x.cos()));
        }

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

        Ok(self.compose_taylor(&delta_tm, &coeffs, lagrange))
    }
}

use alloc::vec;
use alloc::vec::Vec;

use broomstick_core::poly::{chebyshev_eval_on, chebyshev_eval_with_deriv_on};
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Arithmetic as _, Elementary as _, Float as _};

use crate::Error;

use super::linalg::{
    chop_cheb_tail, is_cheb_resolved, lobatto_unit_node, map_unit_to_domain,
    real_eigenvalues_from_schur, real_schur_decomposition, validate_interval,
    values_to_cheb_coeffs,
};

/// Adaptive 1D Chebyshev spectral function $f(x) = \sum_{k=0}^{n-1} c_k T_k(t)$
/// over a finite closed interval $[a, b]$ (`Chebfun`-class representation).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct ChebFun1D {
    domain: (f64, f64),
    pub(super) coeffs: Vec<f64>,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for ChebFun1D {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        struct Raw {
            domain: (f64, f64),
            pub(super) coeffs: Vec<f64>,
        }

        let raw = Raw::deserialize(deserializer)?;

        Self::from_coeffs(raw.domain.0, raw.domain.1, raw.coeffs).map_err(serde::de::Error::custom)
    }
}

impl ChebFun1D {
    /// Construct a constant `ChebFun1D` over `[a, b]`.
    ///
    /// # Errors
    ///
    /// Rejects invalid domains or non-finite values.
    pub fn constant(a: f64, b: f64, value: f64) -> Result<Self, Error> {
        validate_interval(a, b)?;

        if !value.is_finite() {
            return Err(Error::NonFinite);
        }

        Ok(Self {
            domain: (a, b),
            coeffs: vec![value],
        })
    }

    /// Construct the identity function $f(x) = x$ on `[a, b]`.
    ///
    /// # Errors
    ///
    /// Rejects invalid domains.
    pub fn identity(a: f64, b: f64) -> Result<Self, Error> {
        validate_interval(a, b)?;

        let mid = a.midpoint(b);
        let half = 0.5 * (b - a);

        Ok(Self {
            domain: (a, b),
            coeffs: vec![mid, half],
        })
    }

    /// Construct directly from Chebyshev series coefficients `[c_0, ..., c_{n-1}]` on `[a, b]`.
    ///
    /// # Errors
    ///
    /// Rejects invalid domains, empty coefficients, or non-finite coefficients.
    pub fn from_coeffs(a: f64, b: f64, coeffs: Vec<f64>) -> Result<Self, Error> {
        validate_interval(a, b)?;

        if coeffs.is_empty() {
            return Err(Error::Shape);
        }

        if let Some(index) = coeffs.iter().position(|c| !c.is_finite()) {
            return Err(Error::NonFiniteSample { index });
        }

        Ok(Self {
            domain: (a, b),
            coeffs,
        })
    }

    /// Adaptively construct a `ChebFun1D` approximating `f` on `[a, b]` to relative
    /// tolerance `tol` (typically `1e-14`), automatically doubling the nested
    /// Chebyshev–Lobatto grid up to `max_degree = 2048` and chopping trailing noise.
    ///
    /// # Errors
    ///
    /// Rejects invalid domains, invalid tolerances (`<= 0`), or non-finite samples.
    pub fn from_fn(a: f64, b: f64, tol: f64, f: impl FnMut(f64) -> f64) -> Result<Self, Error> {
        Self::from_fn_with_max_degree(a, b, tol, 2_048, f)
    }

    /// Adaptively construct a `ChebFun1D` with an explicit upper bound on polynomial degree.
    ///
    /// # Errors
    ///
    /// Rejects invalid domains, `tol <= 0`, `max_degree < 2`, or non-finite samples.
    pub fn from_fn_with_max_degree(
        a: f64,
        b: f64,
        tol: f64,
        max_degree: usize,
        mut f: impl FnMut(f64) -> f64,
    ) -> Result<Self, Error> {
        validate_interval(a, b)?;

        if !tol.is_finite() || tol <= 0.0 || max_degree < 2 {
            return Err(Error::NonFinite);
        }

        // Start at m = 16 (n = 17 nested Chebyshev-Lobatto points) and double m each pass,
        // reusing all previous function evaluations!
        let mut m = 16_usize.min(max_degree.next_power_of_two());
        let mut values = Vec::with_capacity(m + 1);

        for j in 0..=m {
            let x = map_unit_to_domain(a, b, lobatto_unit_node(j, m + 1));
            let y = f(x);

            if !y.is_finite() {
                return Err(Error::NonFiniteSample { index: j });
            }

            values.push(y);
        }

        let mut coeffs = values_to_cheb_coeffs(&values);

        while !is_cheb_resolved(&coeffs, tol) && m * 2 <= max_degree {
            let next_m = m * 2;
            let mut next_vals = vec![0.0_f64; next_m + 1];

            // Even indices reuse exact existing grid samples!
            for j in 0..=m {
                next_vals[2 * j] = values[j];
            }

            // Odd indices are the newly interleaved Chebyshev-Lobatto nodes.
            for j in (1..next_m).step_by(2) {
                let x = map_unit_to_domain(a, b, lobatto_unit_node(j, next_m + 1));
                let y = f(x);

                if !y.is_finite() {
                    return Err(Error::NonFiniteSample { index: j });
                }

                next_vals[j] = y;
            }

            m = next_m;
            values = next_vals;
            coeffs = values_to_cheb_coeffs(&values);
        }

        chop_cheb_tail(&mut coeffs, tol);

        Ok(Self {
            domain: (a, b),
            coeffs,
        })
    }

    /// Domain interval `(a, b)`.
    #[inline]
    #[must_use]
    pub const fn domain(&self) -> (f64, f64) {
        self.domain
    }

    /// Polynomial degree `coeffs.len() - 1`.
    #[inline]
    #[must_use]
    pub fn degree(&self) -> usize {
        self.coeffs.len().saturating_sub(1)
    }

    /// Borrow the Chebyshev coefficients `[c_0, ..., c_{n-1}]`.
    #[inline]
    #[must_use]
    pub fn coefficients(&self) -> &[f64] {
        &self.coeffs
    }

    /// Evaluate $f(x)$ at `x ∈ [a, b]` using exact Clenshaw recurrence.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonFinite`] for non-finite `x` and [`Error::Outside`] if `x ∉ [a, b]`.
    pub fn eval(&self, x: f64) -> Result<f64, Error> {
        let (a, b) = self.domain;

        if !x.is_finite() {
            return Err(Error::NonFinite);
        }

        if x < a || x > b {
            return Err(Error::Outside);
        }

        Ok(chebyshev_eval_on(&self.coeffs, a, b, x))
    }

    /// Evaluate `(f(x), f'(x))` simultaneously at `x ∈ [a, b]`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonFinite`] for non-finite `x` and [`Error::Outside`] if `x ∉ [a, b]`.
    pub fn eval_with_deriv(&self, x: f64) -> Result<(f64, f64), Error> {
        let (a, b) = self.domain;

        if !x.is_finite() {
            return Err(Error::NonFinite);
        }

        if x < a || x > b {
            return Err(Error::Outside);
        }

        Ok(chebyshev_eval_with_deriv_on(&self.coeffs, a, b, x))
    }

    /// Scale by a finite constant `c * self`.
    ///
    /// # Errors
    ///
    /// Rejects non-finite scalars.
    pub fn scale(&self, factor: f64) -> Result<Self, Error> {
        if !factor.is_finite() {
            return Err(Error::NonFinite);
        }

        let mut coeffs: Vec<f64> = self.coeffs.iter().map(|&c| c * factor).collect();
        chop_cheb_tail(&mut coeffs, 1e-15);

        Ok(Self {
            domain: self.domain,
            coeffs,
        })
    }

    /// Pointwise sum `self + other` on matching domains.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Shape`] if domains differ.
    pub fn add(&self, other: &Self) -> Result<Self, Error> {
        if self.domain != other.domain {
            return Err(Error::Shape);
        }

        let len = self.coeffs.len().max(other.coeffs.len());
        let mut coeffs = vec![0.0_f64; len];

        for (i, &c) in self.coeffs.iter().enumerate() {
            coeffs[i] += c;
        }

        for (i, &c) in other.coeffs.iter().enumerate() {
            coeffs[i] += c;
        }

        chop_cheb_tail(&mut coeffs, 1e-15);

        Ok(Self {
            domain: self.domain,
            coeffs,
        })
    }

    /// Pointwise difference `self - other` on matching domains.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Shape`] if domains differ.
    pub fn sub(&self, other: &Self) -> Result<Self, Error> {
        if self.domain != other.domain {
            return Err(Error::Shape);
        }

        let len = self.coeffs.len().max(other.coeffs.len());
        let mut coeffs = vec![0.0_f64; len];

        for (i, &c) in self.coeffs.iter().enumerate() {
            coeffs[i] += c;
        }

        for (i, &c) in other.coeffs.iter().enumerate() {
            coeffs[i] -= c;
        }

        chop_cheb_tail(&mut coeffs, 1e-15);

        Ok(Self {
            domain: self.domain,
            coeffs,
        })
    }

    /// Exact algebraic product `self * other` via Chebyshev product identity
    /// $T_j T_k = \frac{1}{2}(T_{j+k} + T_{|j-k|})$ with tail chopping.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Shape`] if domains differ.
    pub fn mul(&self, other: &Self) -> Result<Self, Error> {
        if self.domain != other.domain {
            return Err(Error::Shape);
        }

        let n1 = self.coeffs.len();
        let n2 = other.coeffs.len();
        let mut coeffs = vec![0.0_f64; n1 + n2 - 1];

        for (j, &a) in self.coeffs.iter().enumerate() {
            if a == 0.0 {
                continue;
            }

            for (k, &b) in other.coeffs.iter().enumerate() {
                if b == 0.0 {
                    continue;
                }

                let p = 0.5 * a * b;
                coeffs[j + k] += p;
                coeffs[j.abs_diff(k)] += p;
            }
        }

        chop_cheb_tail(&mut coeffs, 1e-15);

        Ok(Self {
            domain: self.domain,
            coeffs,
        })
    }

    /// Adaptively compose `g(self(x))` on `self.domain()` to tolerance `tol`.
    ///
    /// # Errors
    ///
    /// Propagates sampling or tolerance errors from [`Self::from_fn`].
    pub fn map(&self, tol: f64, mut g: impl FnMut(f64) -> f64) -> Result<Self, Error> {
        let (a, b) = self.domain;
        Self::from_fn(a, b, tol, |x| g(chebyshev_eval_on(&self.coeffs, a, b, x)))
    }

    /// Exact spectral derivative $f'(x)$ via the three-term Chebyshev derivative recurrence.
    #[must_use]
    pub fn diff(&self) -> Self {
        let n = self.coeffs.len();

        if n <= 1 {
            return Self {
                domain: self.domain,
                coeffs: vec![0.0],
            };
        }

        let (a, b) = self.domain;
        let scale = 2.0 / (b - a);
        let mut d = vec![0.0_f64; n - 1];

        d[n - 2] = 2.0 * ((n - 1) as f64) * self.coeffs[n - 1];

        for k in (1..=(n - 2)).rev() {
            let next2 = if k + 1 < n - 1 { d[k + 1] } else { 0.0 };
            d[k - 1] = next2 + 2.0 * (k as f64) * self.coeffs[k];
        }

        d[0] *= 0.5;

        for c in &mut d {
            *c *= scale;
        }

        chop_cheb_tail(&mut d, 1e-15);

        Self {
            domain: self.domain,
            coeffs: d,
        }
    }

    /// Exact definite integral $\int_a^b f(x) \, dx$ via exact Chebyshev-series quadrature.
    #[inline]
    #[must_use]
    pub fn integrate(&self) -> f64 {
        let (a, b) = self.domain;
        let half = 0.5 * (b - a);
        let mut sum = 0.0_f64;

        for (k, &ck) in self.coeffs.iter().enumerate().step_by(2) {
            let kf = k as f64;
            sum += ck * (2.0 / (1.0 - kf * kf));
        }

        half * sum
    }

    /// Exact spectral indefinite antiderivative $F(x) = \int_a^x f(s) \, ds$ with $F(a) = 0$.
    #[must_use]
    pub fn cumsum(&self) -> Self {
        let n = self.coeffs.len();
        let (a, b) = self.domain;
        let half = 0.5 * (b - a);
        let mut big_c = vec![0.0_f64; n + 1];

        if n == 1 {
            big_c[1] = half * self.coeffs[0];
        } else {
            let c2 = if n > 2 { self.coeffs[2] } else { 0.0 };
            big_c[1] = half * (self.coeffs[0] - 0.5 * c2);

            for k in 2..=n {
                let cm1 = self.coeffs[k - 1];
                let cp1 = if k + 1 < n { self.coeffs[k + 1] } else { 0.0 };
                big_c[k] = half * (cm1 - cp1) / (2.0 * (k as f64));
            }
        }

        // Enforce F(a) = F(t = -1) = sum_k (-1)^k C_k = 0.
        let mut val_at_neg1 = 0.0_f64;

        for (k, &ck) in big_c.iter().enumerate().skip(1) {
            val_at_neg1 += if k % 2 == 0 { ck } else { -ck };
        }

        big_c[0] = -val_at_neg1;
        chop_cheb_tail(&mut big_c, 1e-15);

        Self {
            domain: self.domain,
            coeffs: big_c,
        }
    }

    /// Find ALL real roots of $f(x) = 0$ inside $[a, b]$ using Boyd / Chebfun
    /// recursive subdivision paired with Good–Specht colleague-matrix eigenvalues
    /// and safeguarded Newton polishing to machine precision.
    ///
    /// # Errors
    ///
    /// Propagates Schur eigenvalue or numerical errors.
    pub fn roots(&self) -> Result<Vec<f64>, Error> {
        let mut raw_roots = Vec::new();
        self.roots_recursive(
            self.domain.0,
            self.domain.1,
            &self.coeffs,
            0,
            &mut raw_roots,
        )?;

        raw_roots.sort_by(f64::total_cmp);

        // Polish every candidate root with safeguarded Newton on the full ChebFun1D and deduplicate.
        let (a, b) = self.domain;
        let span = b - a;
        let mut polished: Vec<f64> = Vec::with_capacity(raw_roots.len());

        for mut r in raw_roots {
            r = r.clamp(a, b);

            for _ in 0..5 {
                let (fv, dfv) = chebyshev_eval_with_deriv_on(&self.coeffs, a, b, r);

                if fv.abs() <= 1e-15 * span.max(1.0) || dfv.abs() <= 1e-15 {
                    break;
                }

                let step = fv / dfv;
                let cand = (r - step).clamp(a, b);

                if (cand - r).abs() <= 1e-15 * (1.0 + r.abs()) {
                    r = cand;
                    break;
                }

                r = cand;
            }

            let fv = chebyshev_eval_on(&self.coeffs, a, b, r);
            let scale = self
                .coeffs
                .iter()
                .fold(0.0_f64, |acc, &c| acc.max(c.abs()))
                .max(1.0);

            if fv.abs() <= 1e-7 * scale {
                if let Some(&prev) = polished.last()
                    && (r - prev).abs() <= 1e-9 * span.max(1.0)
                {
                    continue;
                }

                polished.push(r);
            }
        }

        Ok(polished)
    }

    fn roots_recursive(
        &self,
        a: f64,
        b: f64,
        coeffs: &[f64],
        depth: usize,
        out: &mut Vec<f64>,
    ) -> Result<(), Error> {
        let vscale = coeffs.iter().fold(0.0_f64, |acc, &c| acc.max(c.abs()));

        if vscale == 0.0 {
            return Ok(());
        }

        // Trim tiny leading coefficients relative to vscale.
        let mut d = coeffs.len() - 1;

        while d > 0 && coeffs[d].abs() <= 1e-14 * vscale {
            d -= 1;
        }

        if d == 0 {
            return Ok(());
        }

        if d == 1 {
            let t = -coeffs[0] / coeffs[1];

            if (-1.0 - 1e-9..=1.0 + 1e-9).contains(&t) {
                out.push(map_unit_to_domain(a, b, t.clamp(-1.0, 1.0)));
            }

            return Ok(());
        }

        // Boyd/Chebfun asymmetric subdivision for high-degree polynomials (keeps
        // colleague matrices <= 40x40 and avoids splitting symmetric roots on the
        // exact midpoint). Check endpoints & split point as exact-boundary candidates.
        for &xb in &[a, b] {
            if chebyshev_eval_on(coeffs, a, b, xb).abs() <= 1e-12 * vscale {
                out.push(xb);
            }
        }

        if d > 40 && depth < 12 {
            // Chebfun standard asymmetric split parameter avoids landing on symmetric zeros.
            let split = map_unit_to_domain(a, b, -0.004_849_834_917_525);

            if chebyshev_eval_on(coeffs, a, b, split).abs() <= 1e-12 * vscale {
                out.push(split);
            }

            for &(sub_a, sub_b) in &[(a, split), (split, b)] {
                let sub =
                    ChebFun1D::from_fn_with_max_degree(sub_a, sub_b, 1e-14, d.max(32), |x| {
                        chebyshev_eval_on(coeffs, a, b, x)
                    })?;
                self.roots_recursive(sub_a, sub_b, &sub.coeffs, depth + 1, out)?;
            }

            return Ok(());
        }

        // Build Good–Specht d x d colleague matrix in row-major order.
        let mut col_mat = vec![0.0_f64; d * d];
        col_mat[1] = 1.0; // row 0, col 1

        for row in 1..(d - 1) {
            col_mat[row * d + (row - 1)] = 0.5;
            col_mat[row * d + (row + 1)] = 0.5;
        }

        col_mat[(d - 1) * d + (d - 2)] = 0.5;

        let inv_2cd = 0.5 / coeffs[d];

        for j in 0..d {
            col_mat[(d - 1) * d + j] -= coeffs[j] * inv_2cd;
        }

        let (schur_t, _) = real_schur_decomposition(d, &col_mat)?;
        let eigs = real_eigenvalues_from_schur(d, &schur_t);

        for t in eigs {
            if (-1.0 - 1e-5..=1.0 + 1e-5).contains(&t) {
                out.push(map_unit_to_domain(a, b, t.clamp(-1.0, 1.0)));
            }
        }

        Ok(())
    }
}

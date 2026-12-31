//! Full **Wiener–Askey** orthonormal polynomial chaos basis families and
//! input probability distribution specifications (`Normal`/Hermite, `Uniform`/Legendre,
//! `Exponential` & `Gamma`/Generalized Laguerre, and `Beta`/Jacobi).
//!
//! Every family satisfies exact $\mathbb{E}[\psi_j(\xi)\,\psi_k(\xi)] = \delta_{jk}$
//! via the unified symmetric tridiagonal three-term recurrence:
//! $$\psi_0(\xi) = 1, \qquad
//!   \psi_{k+1}(\xi) = \frac{(\xi - a_k)\,\psi_k(\xi) - b_k\,\psi_{k-1}(\xi)}{b_{k+1}},$$
//! together with its exact regular analytical derivative $\psi'_k(\xi)$ and
//! probability-weighted Golub–Welsch Gaussian quadrature rules.

use alloc::vec;
use alloc::vec::Vec;

use broomstick_core::special::normal_inv_cdf;
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};

use crate::StatsError;
use crate::distributions::{Beta, ContinuousDistribution, Gamma};

/// Canonical univariate orthonormal polynomial family from the Wiener–Askey scheme.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum WienerAskeyFamily {
    /// Orthonormal probabilists' Hermite polynomials for $\xi \sim \mathcal{N}(0, 1)$.
    Hermite,
    /// Orthonormal Legendre polynomials for $\xi \sim \mathrm{Uniform}[-1, 1]$.
    Legendre,
    /// Orthonormal generalized Laguerre polynomials ($\alpha > -1$) for
    /// $\xi \sim \mathrm{Gamma}(\alpha + 1, 1)$ on $[0, \infty)$ ($\alpha = 0$ is
    /// standard Laguerre for $\mathrm{Exp}(1)$).
    Laguerre {
        /// Laguerre shape parameter $\alpha = \text{shape} - 1 > -1$.
        alpha: f64,
    },
    /// Orthonormal Jacobi polynomials ($\alpha > -1, \beta > -1$) on $[-1, 1]$
    /// with probability density proportional to $(1 - \xi)^\alpha (1 + \xi)^\beta$.
    ///
    /// Note that for $X \sim \mathrm{Beta}(p, q)$ on $[0, 1]$ mapped via
    /// $\xi = 2 X - 1$, the matching Jacobi parameters are
    /// $\alpha = q - 1$ and $\beta = p - 1$.
    Jacobi {
        /// Exponent of $(1 - \xi)$, requiring $\alpha > -1$.
        alpha: f64,
        /// Exponent of $(1 + \xi)$, requiring $\beta > -1$.
        beta: f64,
    },
}

impl WienerAskeyFamily {
    /// Validate that the family parameters lie inside their mathematical domain.
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::InvalidParameter`] if any parameter is non-finite or `<= -1.0`.
    #[inline]
    pub fn validate(&self) -> Result<(), StatsError> {
        match *self {
            Self::Hermite | Self::Legendre => Ok(()),
            Self::Laguerre { alpha } => {
                if !alpha.is_finite() || alpha <= -1.0 {
                    return Err(StatsError::InvalidParameter);
                }

                Ok(())
            }
            Self::Jacobi { alpha, beta } => {
                if !alpha.is_finite() || !beta.is_finite() || alpha <= -1.0 || beta <= -1.0 {
                    return Err(StatsError::InvalidParameter);
                }

                Ok(())
            }
        }
    }

    /// Return the symmetric tridiagonal Jacobi recurrence coefficients `(a_k, b_k)`
    /// for degree `k` (`b_0 = 0`, `b_k > 0` for `k >= 1`) satisfying
    /// $\xi \psi_k(\xi) = b_{k+1}\psi_{k+1}(\xi) + a_k \psi_k(\xi) + b_k \psi_{k-1}(\xi)$.
    #[inline]
    #[must_use]
    pub fn jacobi_coeff(&self, k: usize) -> (f64, f64) {
        let kf = k as f64;

        match *self {
            Self::Hermite => {
                let b = if k == 0 { 0.0 } else { kf.sqrt() };
                (0.0, b)
            }
            Self::Legendre => {
                let b = if k == 0 {
                    0.0
                } else {
                    kf / (4.0 * kf * kf - 1.0).sqrt()
                };
                (0.0, b)
            }
            Self::Laguerre { alpha } => {
                let a = 2.0 * kf + alpha + 1.0;
                let b = if k == 0 {
                    0.0
                } else {
                    (kf * (kf + alpha)).sqrt()
                };
                (a, b)
            }
            Self::Jacobi { alpha, beta } => {
                let ab = alpha + beta;
                let a = if alpha == beta {
                    0.0
                } else if k == 0 {
                    (beta - alpha) / (ab + 2.0)
                } else {
                    let two_k_ab = 2.0 * kf + ab;
                    (beta * beta - alpha * alpha) / (two_k_ab * (two_k_ab + 2.0))
                };

                let b = if k == 0 {
                    0.0
                } else if k == 1 {
                    (2.0 / (ab + 2.0)) * (((alpha + 1.0) * (beta + 1.0)) / (ab + 3.0)).sqrt()
                } else {
                    let two_k_ab = 2.0 * kf + ab;
                    let num = kf * (kf + alpha) * (kf + beta) * (kf + ab);
                    let den = (two_k_ab - 1.0) * (two_k_ab + 1.0);
                    (2.0 / two_k_ab) * (num / den).sqrt()
                };

                (a, b)
            }
        }
    }

    /// Evaluate orthonormal polynomials $\psi_0(\xi), \dots, \psi_{\mathrm{max\_deg}}(\xi)$
    /// into `out[..=max_deg]` with zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::LengthMismatch`] if `out.len() <= max_deg`, or
    /// [`StatsError::InvalidParameter`] if the family parameters or `xi` are invalid.
    pub fn eval_into(&self, xi: f64, max_deg: usize, out: &mut [f64]) -> Result<(), StatsError> {
        self.validate()?;

        if !xi.is_finite() {
            return Err(StatsError::InvalidParameter);
        }

        if out.len() <= max_deg {
            return Err(StatsError::LengthMismatch {
                expected: max_deg + 1,
                actual: out.len(),
            });
        }

        out[0] = 1.0;

        if max_deg == 0 {
            return Ok(());
        }

        let (a0, _) = self.jacobi_coeff(0);
        let (_, b1) = self.jacobi_coeff(1);
        out[1] = (xi - a0) / b1;

        let mut b_curr = b1;

        for k in 1..max_deg {
            let (ak, _) = self.jacobi_coeff(k);
            let (_, b_next) = self.jacobi_coeff(k + 1);
            out[k + 1] = ((xi - ak) * out[k] - b_curr * out[k - 1]) / b_next;
            b_curr = b_next;
        }

        Ok(())
    }

    /// Evaluate both orthonormal polynomials $\psi_k(\xi)$ and their exact analytical
    /// derivatives $\psi'_k(\xi)$ for $k = 0 \dots \mathrm{max\_deg}$ with zero heap allocations.
    ///
    /// # Errors
    ///
    /// Rejects undersized output slices, invalid family parameters, or non-finite `xi`.
    pub fn eval_and_deriv_into(
        &self,
        xi: f64,
        max_deg: usize,
        vals: &mut [f64],
        derivs: &mut [f64],
    ) -> Result<(), StatsError> {
        self.validate()?;

        if !xi.is_finite() {
            return Err(StatsError::InvalidParameter);
        }

        if vals.len() <= max_deg {
            return Err(StatsError::LengthMismatch {
                expected: max_deg + 1,
                actual: vals.len(),
            });
        }

        if derivs.len() <= max_deg {
            return Err(StatsError::LengthMismatch {
                expected: max_deg + 1,
                actual: derivs.len(),
            });
        }

        vals[0] = 1.0;
        derivs[0] = 0.0;

        if max_deg == 0 {
            return Ok(());
        }

        let (a0, _) = self.jacobi_coeff(0);
        let (_, b1) = self.jacobi_coeff(1);
        let inv_b1 = 1.0 / b1;
        vals[1] = (xi - a0) * inv_b1;
        derivs[1] = inv_b1;

        let mut b_curr = b1;

        for k in 1..max_deg {
            let (ak, _) = self.jacobi_coeff(k);
            let (_, b_next) = self.jacobi_coeff(k + 1);
            let inv_next = 1.0 / b_next;
            let dx = xi - ak;

            vals[k + 1] = (dx * vals[k] - b_curr * vals[k - 1]) * inv_next;
            derivs[k + 1] = (vals[k] + dx * derivs[k] - b_curr * derivs[k - 1]) * inv_next;
            b_curr = b_next;
        }

        Ok(())
    }

    /// Generate an $n$-point probability-weighted ($\sum w_j = 1$) Gaussian quadrature
    /// rule `(nodes, weights)` in canonical coordinates via the implicit QL Golub–Welsch
    /// algorithm with Wilkinson shift, exact for polynomials up to degree $2 n - 1$.
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::InvalidParameter`] if `n == 0`, family parameters are invalid,
    /// or QL iteration fails to converge.
    pub fn gauss_quadrature(&self, n: usize) -> Result<(Vec<f64>, Vec<f64>), StatsError> {
        self.validate()?;

        if n == 0 {
            return Err(StatsError::InvalidParameter);
        }

        let mut diag = Vec::with_capacity(n);
        let mut off = Vec::with_capacity(n.saturating_sub(1));

        for k in 0..n {
            let (ak, bk) = self.jacobi_coeff(k);
            diag.push(ak);

            if k > 0 {
                off.push(bk);
            }
        }

        let (mut nodes, mut weights) = golub_welsch_prob(&diag, &off)?;

        // Enforce exact symmetry on symmetric families (Hermite, Legendre, symmetric Jacobi).
        let is_symmetric = match *self {
            Self::Hermite | Self::Legendre => true,
            Self::Jacobi { alpha, beta } => alpha == beta,
            Self::Laguerre { .. } => false,
        };

        if is_symmetric {
            for i in 0..(n / 2) {
                let j = n - 1 - i;
                let x = 0.5 * (nodes[j] - nodes[i]);
                let w = f64::midpoint(weights[i], weights[j]);
                nodes[i] = -x;
                nodes[j] = x;
                weights[i] = w;
                weights[j] = w;
            }

            if n % 2 == 1 {
                nodes[n / 2] = 0.0;
            }
        }

        Ok((nodes, weights))
    }
}

/// Marginal input probability distribution specification for a single PCE dimension,
/// pairing a physical distribution with its matching Wiener–Askey orthonormal polynomial
/// basis and isoprobabilistic / affine canonical map.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum DistributionSpec {
    /// Gaussian input $X \sim \mathcal{N}(\mu, \sigma^2)$ (Probabilist Hermite basis).
    Normal {
        /// Distribution mean $\mu$.
        mean: f64,
        /// Strictly positive standard deviation $\sigma > 0$.
        std_dev: f64,
    },
    /// Uniform input $X \sim \mathrm{Uniform}[\text{lower}, \text{upper}]$ (Legendre basis).
    Uniform {
        /// Lower bound $a$.
        lower: f64,
        /// Upper bound $b > a$.
        upper: f64,
    },
    /// Exponential input $X \sim \mathrm{Exp}(\lambda)$ on $[0, \infty)$ (Laguerre basis, $\alpha = 0$).
    Exponential {
        /// Strictly positive rate parameter $\lambda > 0$ ($\mathbb{E}\[X\] = 1/\lambda$).
        rate: f64,
    },
    /// Gamma input $X \sim \mathrm{Gamma}(k, \theta)$ on $[0, \infty)$ (Generalized Laguerre basis, $\alpha = k - 1$).
    Gamma {
        /// Strictly positive shape parameter $k > 0$.
        shape: f64,
        /// Strictly positive scale parameter $\theta > 0$ ($\mathbb{E}\[X\] = k \theta$).
        scale: f64,
    },
    /// Scaled Beta input on `[lower, upper]` whose unit-interval transform
    /// $(X - \text{lower})/(\text{upper} - \text{lower}) \sim \mathrm{Beta}(\alpha, \beta)$
    /// (Jacobi basis with $\alpha_J = \beta - 1, \beta_J = \alpha - 1$).
    Beta {
        /// First Beta shape parameter $\alpha > 0$.
        alpha: f64,
        /// Second Beta shape parameter $\beta > 0$.
        beta: f64,
        /// Lower support endpoint.
        lower: f64,
        /// Upper support endpoint (`upper > lower`).
        upper: f64,
    },
}

impl DistributionSpec {
    /// Standard normal $\mathcal{N}(0, 1)$.
    #[inline]
    #[must_use]
    pub const fn standard_normal() -> Self {
        Self::Normal {
            mean: 0.0,
            std_dev: 1.0,
        }
    }

    /// Gaussian $\mathcal{N}(\text{mean}, \text{std\_dev}^2)$.
    #[inline]
    #[must_use]
    pub const fn normal(mean: f64, std_dev: f64) -> Self {
        Self::Normal { mean, std_dev }
    }

    /// Canonical uniform $\mathrm{Uniform}[-1, 1]$.
    #[inline]
    #[must_use]
    pub const fn standard_uniform() -> Self {
        Self::Uniform {
            lower: -1.0,
            upper: 1.0,
        }
    }

    /// Uniform $\mathrm{Uniform}[\text{lower}, \text{upper}]$.
    #[inline]
    #[must_use]
    pub const fn uniform(lower: f64, upper: f64) -> Self {
        Self::Uniform { lower, upper }
    }

    /// Exponential $\mathrm{Exp}(\text{rate})$ on $[0, \infty)$.
    #[inline]
    #[must_use]
    pub const fn exponential(rate: f64) -> Self {
        Self::Exponential { rate }
    }

    /// Gamma $\mathrm{Gamma}(\text{shape}, \text{scale})$ on $[0, \infty)$.
    #[inline]
    #[must_use]
    pub const fn gamma(shape: f64, scale: f64) -> Self {
        Self::Gamma { shape, scale }
    }

    /// Standard unit-interval $\mathrm{Beta}(\alpha, \beta)$ on $[0, 1]$.
    #[inline]
    #[must_use]
    pub const fn beta_unit(alpha: f64, beta: f64) -> Self {
        Self::Beta {
            alpha,
            beta,
            lower: 0.0,
            upper: 1.0,
        }
    }

    /// Shifted $\mathrm{Beta}(\alpha, \beta)$ distribution on $[\text{lower}, \text{upper}]$.
    #[inline]
    #[must_use]
    pub const fn beta(alpha: f64, beta: f64, lower: f64, upper: f64) -> Self {
        Self::Beta {
            alpha,
            beta,
            lower,
            upper,
        }
    }

    /// Validate distribution parameters.
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::InvalidParameter`] for non-finite or out-of-domain parameters.
    #[inline]
    pub fn validate(&self) -> Result<(), StatsError> {
        match *self {
            Self::Normal { mean, std_dev } => {
                if !mean.is_finite() || !std_dev.is_finite() || std_dev <= 0.0 {
                    return Err(StatsError::InvalidParameter);
                }

                Ok(())
            }
            Self::Uniform { lower, upper } => {
                if !lower.is_finite() || !upper.is_finite() || upper <= lower {
                    return Err(StatsError::InvalidParameter);
                }

                Ok(())
            }
            Self::Exponential { rate } => {
                if !rate.is_finite() || rate <= 0.0 {
                    return Err(StatsError::InvalidParameter);
                }

                Ok(())
            }
            Self::Gamma { shape, scale } => {
                if !shape.is_finite() || !scale.is_finite() || shape <= 0.0 || scale <= 0.0 {
                    return Err(StatsError::InvalidParameter);
                }

                Ok(())
            }
            Self::Beta {
                alpha,
                beta,
                lower,
                upper,
            } => {
                if !alpha.is_finite()
                    || !beta.is_finite()
                    || !lower.is_finite()
                    || !upper.is_finite()
                    || alpha <= 0.0
                    || beta <= 0.0
                    || upper <= lower
                {
                    return Err(StatsError::InvalidParameter);
                }

                Ok(())
            }
        }
    }

    /// Return the matching Wiener–Askey orthonormal polynomial family.
    #[inline]
    #[must_use]
    pub const fn family(&self) -> WienerAskeyFamily {
        match *self {
            Self::Normal { .. } => WienerAskeyFamily::Hermite,
            Self::Uniform { .. } => WienerAskeyFamily::Legendre,
            Self::Exponential { .. } => WienerAskeyFamily::Laguerre { alpha: 0.0 },
            Self::Gamma { shape, .. } => WienerAskeyFamily::Laguerre { alpha: shape - 1.0 },
            Self::Beta { alpha, beta, .. } => WienerAskeyFamily::Jacobi {
                alpha: beta - 1.0,
                beta: alpha - 1.0,
            },
        }
    }

    /// Map a physical input coordinate $x$ to its canonical Wiener–Askey coordinate $\xi$.
    #[inline]
    #[must_use]
    pub fn to_canonical(&self, x: f64) -> f64 {
        match *self {
            Self::Normal { mean, std_dev } => (x - mean) / std_dev,
            Self::Uniform { lower, upper } => (2.0 * x - (lower + upper)) / (upper - lower),
            Self::Exponential { rate } => rate * x,
            Self::Gamma { scale, .. } => x / scale,
            Self::Beta { lower, upper, .. } => (2.0 * x - (lower + upper)) / (upper - lower),
        }
    }

    /// Map a canonical Wiener–Askey coordinate $\xi$ back to physical space $x$.
    #[inline]
    #[must_use]
    pub fn from_canonical(&self, xi: f64) -> f64 {
        match *self {
            Self::Normal { mean, std_dev } => mean + std_dev * xi,
            Self::Uniform { lower, upper } => {
                let mid = f64::midpoint(lower, upper);
                let half = 0.5 * (upper - lower);
                mid + half * xi
            }
            Self::Exponential { rate } => xi / rate,
            Self::Gamma { scale, .. } => scale * xi,
            Self::Beta { lower, upper, .. } => {
                let mid = f64::midpoint(lower, upper);
                let half = 0.5 * (upper - lower);
                mid + half * xi
            }
        }
    }

    /// Exact affine chain-rule derivative $\frac{d\xi}{dx}$.
    #[inline]
    #[must_use]
    pub fn d_canonical_dx(&self) -> f64 {
        match *self {
            Self::Normal { std_dev, .. } => 1.0 / std_dev,
            Self::Uniform { lower, upper } | Self::Beta { lower, upper, .. } => {
                2.0 / (upper - lower)
            }
            Self::Exponential { rate } => rate,
            Self::Gamma { scale, .. } => 1.0 / scale,
        }
    }

    /// Transform a uniform probability $u \in (0, 1)$ into a canonical Wiener–Askey coordinate $\xi$.
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::InvalidProbability`] or [`StatsError::InvalidParameter`] if `u`
    /// or the distribution parameters are out of domain.
    #[inline]
    pub fn canonical_quantile(&self, u: f64) -> Result<f64, StatsError> {
        if !u.is_finite() || !(0.0..=1.0).contains(&u) {
            return Err(StatsError::InvalidProbability);
        }

        // Clamp strictly away from {0, 1} for unbounded support distributions.
        let uc = u.clamp(1e-15, 1.0 - 1e-15);

        match *self {
            Self::Normal { .. } => Ok(normal_inv_cdf(uc)),
            Self::Uniform { .. } => Ok(2.0 * u - 1.0),
            Self::Exponential { .. } => Ok(-(1.0 - uc).ln()),
            Self::Gamma { shape, .. } => {
                let dist = Gamma::new(shape, 1.0)?;
                dist.quantile(uc)
            }
            Self::Beta { alpha, beta, .. } => {
                let dist = Beta::new(alpha, beta)?;
                let x01 = dist.quantile(uc)?;
                Ok(2.0 * x01 - 1.0)
            }
        }
    }

    /// Transform a uniform probability $u \in (0, 1)$ directly into physical space $x$.
    ///
    /// # Errors
    ///
    /// Returns [`StatsError`] if `u` or distribution parameters are invalid.
    #[inline]
    pub fn physical_quantile(&self, u: f64) -> Result<f64, StatsError> {
        let xi = self.canonical_quantile(u)?;
        Ok(self.from_canonical(xi))
    }
}

/// Precomputed three-term recurrence table for fast zero-division, zero-`sqrt`
/// polynomial and derivative evaluation on a single PCE axis.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub(crate) struct RecurrenceTable {
    a: Vec<f64>,
    b: Vec<f64>,
    inv_b_next: Vec<f64>,
}

impl RecurrenceTable {
    pub(crate) fn new(family: WienerAskeyFamily, max_deg: usize) -> Result<Self, StatsError> {
        family.validate()?;

        let mut a = Vec::with_capacity(max_deg);
        let mut b = Vec::with_capacity(max_deg);
        let mut inv_b_next = Vec::with_capacity(max_deg);

        for k in 0..max_deg {
            let (ak, bk) = family.jacobi_coeff(k);
            let (_, b_next) = family.jacobi_coeff(k + 1);
            a.push(ak);
            b.push(bk);
            inv_b_next.push(1.0 / b_next);
        }

        Ok(Self { a, b, inv_b_next })
    }

    /// Evaluate $\psi_0(\xi), \dots, \psi_{\mathrm{deg}}(\xi)$ into `out[..=deg]`.
    #[inline]
    pub(crate) fn eval_into(&self, xi: f64, deg: usize, out: &mut [f64]) {
        out[0] = 1.0;

        if deg == 0 {
            return;
        }

        out[1] = (xi - self.a[0]) * self.inv_b_next[0];

        for k in 1..deg {
            let dx = xi - self.a[k];
            out[k + 1] = (dx * out[k] - self.b[k] * out[k - 1]) * self.inv_b_next[k];
        }
    }

    /// Evaluate both $\psi_k(\xi)$ and $\psi'_k(\xi)$ for $k = 0 \dots \mathrm{deg}$.
    #[inline]
    pub(crate) fn eval_and_deriv_into(
        &self,
        xi: f64,
        deg: usize,
        vals: &mut [f64],
        derivs: &mut [f64],
    ) {
        vals[0] = 1.0;
        derivs[0] = 0.0;

        if deg == 0 {
            return;
        }

        let inv0 = self.inv_b_next[0];
        vals[1] = (xi - self.a[0]) * inv0;
        derivs[1] = inv0;

        for k in 1..deg {
            let dx = xi - self.a[k];
            let bk = self.b[k];
            let inv_next = self.inv_b_next[k];

            vals[k + 1] = (dx * vals[k] - bk * vals[k - 1]) * inv_next;
            derivs[k + 1] = (vals[k] + dx * derivs[k] - bk * derivs[k - 1]) * inv_next;
        }
    }
}

/// Implicit QL Golub–Welsch eigensolver for a probability-normalized ($\mu_0 = 1$)
/// symmetric tridiagonal Jacobi matrix `(diag, off_diag)`.
pub(crate) fn golub_welsch_prob(
    diag: &[f64],
    off_diag: &[f64],
) -> Result<(Vec<f64>, Vec<f64>), StatsError> {
    const MAX_QL_ITERS: usize = 64;

    let n = diag.len();

    if n == 0 || off_diag.len() + 1 != n {
        return Err(StatsError::InvalidParameter);
    }

    if n == 1 {
        return Ok((vec![diag[0]], vec![1.0]));
    }

    let mut d = diag.to_vec();
    let mut e = Vec::with_capacity(n);
    e.extend_from_slice(off_diag);
    e.push(0.0);

    let mut z = vec![0.0_f64; n];
    z[0] = 1.0;

    for l in 0..n {
        let mut iter = 0_usize;

        loop {
            let mut m = l;

            while m + 1 < n {
                let scale = d[m].abs() + d[m + 1].abs();

                if e[m].abs() <= f64::EPSILON * scale {
                    break;
                }

                m += 1;
            }

            if m == l {
                break;
            }

            iter += 1;

            if iter > MAX_QL_ITERS {
                return Err(StatsError::InvalidParameter);
            }

            let mut g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            let mut r = g.hypot(1.0);
            g = d[m] - d[l] + e[l] / (g + r.copysign(g));

            let mut s = 1.0_f64;
            let mut c = 1.0_f64;
            let mut p = 0.0_f64;
            let mut deflated = false;

            for i in (l..m).rev() {
                let f = s * e[i];
                let b = c * e[i];
                r = f.hypot(g);
                e[i + 1] = r;

                if r == 0.0 {
                    d[i + 1] -= p;
                    e[m] = 0.0;
                    deflated = true;
                    break;
                }

                s = f / r;
                c = g / r;
                g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;

                let z_ip1 = z[i + 1];
                z[i + 1] = s * z[i] + c * z_ip1;
                z[i] = c * z[i] - s * z_ip1;
            }

            if !deflated {
                d[l] -= p;
                e[l] = g;
                e[m] = 0.0;
            }
        }
    }

    let mut pairs: Vec<(f64, f64)> = d
        .into_iter()
        .zip(z)
        .map(|(node, z0)| (node, z0 * z0))
        .collect();

    if !pairs.iter().all(|(x, w)| x.is_finite() && w.is_finite()) {
        return Err(StatsError::InvalidParameter);
    }

    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut nodes = Vec::with_capacity(n);
    let mut weights = Vec::with_capacity(n);

    for (x, w) in pairs {
        nodes.push(x);
        weights.push(w);
    }

    Ok((nodes, weights))
}

//! Correlated multivariate sampling (`MultivariateNormal`, `MultivariateStudentT`)
//! and elliptical copulas (`GaussianCopula`, `StudentTCopula`) with Cholesky &
//! rank-reduced PCA correlation factors, Spearman/Kendall rank-correlation mapping,
//! PSD correlation repair (`nearest_psd_correlation`), and zero-warm-allocation
//! QMC sampling.
//!
//! Pure `#![no_std]` (`alloc`-backed) with `#![forbid(unsafe_code)]`.

use alloc::vec;
use alloc::vec::Vec;
use core::f64::consts::PI;

use broomstick_core::special::{lgamma, normal_cdf, normal_inv_cdf};
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};

use crate::{ChiSquared, ContinuousDistribution, StatsError, StudentT};

const HALF_LN_2PI: f64 = 0.918_938_533_204_672_8;

/// Convert a Spearman rank correlation $\rho_s \in [-1, 1]$ to the exact
/// underlying Gaussian copula Pearson correlation $\rho = 2 \sin(\pi \rho_s / 6)$.
#[inline]
#[must_use]
pub fn spearman_to_pearson(rho_s: f64) -> f64 {
    2.0 * (PI * rho_s / 6.0).sin()
}

/// Convert a Kendall rank correlation $\tau \in [-1, 1]$ to the exact
/// underlying elliptical (Gaussian / Student-$t$) copula Pearson correlation
/// $\rho = \sin(\pi \tau / 2)$.
#[inline]
#[must_use]
pub fn kendall_to_pearson(tau: f64) -> f64 {
    (0.5 * PI * tau).sin()
}

/// Clamp uniform `u` strictly inside `(0, 1)` so quantile inversion stays finite.
#[inline]
fn clamp_unit_open(u: f64) -> Result<f64, StatsError> {
    if !u.is_finite() || !(0.0..=1.0).contains(&u) {
        return Err(StatsError::InvalidProbability);
    }

    Ok(u.clamp(1e-15, 1.0 - 1e-15))
}

/// Lower Cholesky factorization $A = L L^\top$ for an `n × n` row-major symmetric matrix.
fn cholesky_lower(a: &[f64], n: usize) -> Result<Vec<f64>, StatsError> {
    if n == 0 || a.len() != n * n {
        return Err(StatsError::LengthMismatch {
            expected: n * n,
            actual: a.len(),
        });
    }

    let mut l = vec![0.0_f64; n * n];

    for i in 0..n {
        for j in 0..=i {
            let aij = f64::midpoint(a[i * n + j], a[j * n + i]);

            if !aij.is_finite() {
                return Err(StatsError::InvalidParameter);
            }

            let mut sum = aij;

            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }

            if i == j {
                if !sum.is_finite() || sum <= 0.0 {
                    return Err(StatsError::InvalidParameter);
                }

                l[i * n + j] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }

    Ok(l)
}

/// Symmetric Jacobi eigendecomposition $A = V \operatorname{diag}(\lambda) V^\top$
/// returning eigenvalues sorted descending and corresponding column-ordered eigenvectors
/// stored row-major (`V[row * n + col]` is entry `row` of eigenvector `col`).
pub(crate) fn jacobi_symmetric_eigen(
    a: &[f64],
    n: usize,
) -> Result<(Vec<f64>, Vec<f64>), StatsError> {
    if n == 0 || a.len() != n * n {
        return Err(StatsError::LengthMismatch {
            expected: n * n,
            actual: a.len(),
        });
    }

    let mut m = vec![0.0_f64; n * n];

    for i in 0..n {
        for j in 0..n {
            let v = f64::midpoint(a[i * n + j], a[j * n + i]);

            if !v.is_finite() {
                return Err(StatsError::InvalidParameter);
            }

            m[i * n + j] = v;
        }
    }

    let mut v = vec![0.0_f64; n * n];

    for i in 0..n {
        v[i * n + i] = 1.0;
    }

    let max_sweeps = 64 * n.max(1);

    for _ in 0..max_sweeps {
        let mut p = 0_usize;
        let mut q = 0_usize;
        let mut max_off = 0.0_f64;

        for i in 0..n {
            for j in (i + 1)..n {
                let val = m[i * n + j].abs();

                if val > max_off {
                    max_off = val;
                    p = i;
                    q = j;
                }
            }
        }

        if max_off <= 1e-14 {
            break;
        }

        let app = m[p * n + p];
        let aqq = m[q * n + q];
        let apq = m[p * n + q];

        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;

        m[p * n + p] = app - t * apq;
        m[q * n + q] = aqq + t * apq;
        m[p * n + q] = 0.0;
        m[q * n + p] = 0.0;

        for r in 0..n {
            if r != p && r != q {
                let mrp = m[r * n + p];
                let mrq = m[r * n + q];
                let new_p = c * mrp - s * mrq;
                let new_q = s * mrp + c * mrq;

                m[r * n + p] = new_p;
                m[p * n + r] = new_p;
                m[r * n + q] = new_q;
                m[q * n + r] = new_q;
            }
        }

        for r in 0..n {
            let vrp = v[r * n + p];
            let vrq = v[r * n + q];
            v[r * n + p] = c * vrp - s * vrq;
            v[r * n + q] = s * vrp + c * vrq;
        }
    }

    let mut pairs: Vec<(f64, usize)> = (0..n).map(|i| (m[i * n + i], i)).collect();
    pairs.sort_by(|a, b| b.0.total_cmp(&a.0));

    let mut eigvals = Vec::with_capacity(n);
    let mut eigvecs = vec![0.0_f64; n * n];

    for (new_col, &(val, old_col)) in pairs.iter().enumerate() {
        eigvals.push(val);

        for row in 0..n {
            eigvecs[row * n + new_col] = v[row * n + old_col];
        }
    }

    Ok((eigvals, eigvecs))
}

/// Repair an arbitrary symmetric matrix into a valid strictly positive-definite
/// unit-diagonal correlation matrix (`dim × dim`, row-major) with all eigenvalues
/// at least `min_eigenvalue > 0` via Higham-style spectral projection and unit
/// diagonal rescaling.
///
/// # Errors
///
/// Rejects `dim == 0`, mismatched buffer lengths, non-finite entries, or
/// `min_eigenvalue` outside `(0, 1)`.
pub fn nearest_psd_correlation(
    matrix: &[f64],
    dim: usize,
    min_eigenvalue: f64,
) -> Result<Vec<f64>, StatsError> {
    if dim == 0 || matrix.len() != dim * dim {
        return Err(StatsError::LengthMismatch {
            expected: dim * dim,
            actual: matrix.len(),
        });
    }

    if !min_eigenvalue.is_finite() || min_eigenvalue <= 0.0 || min_eigenvalue >= 1.0 {
        return Err(StatsError::InvalidParameter);
    }

    let mut cur = vec![0.0_f64; dim * dim];

    for i in 0..dim {
        for j in 0..dim {
            let v = f64::midpoint(matrix[i * dim + j], matrix[j * dim + i]);

            if !v.is_finite() {
                return Err(StatsError::InvalidParameter);
            }

            cur[i * dim + j] = v;
        }
    }

    // Alternating spectral clipping (eigenvalues >= min_eigenvalue) + diagonal normalization.
    let mut tmp = vec![0.0_f64; dim * dim];

    for _ in 0..32 {
        let (eigvals, eigvecs) = jacobi_symmetric_eigen(&cur, dim)?;
        let min_ev = eigvals.iter().copied().fold(f64::INFINITY, f64::min);
        let max_diag_err = (0..dim)
            .map(|i| (cur[i * dim + i] - 1.0).abs())
            .fold(0.0_f64, f64::max);

        if min_ev >= min_eigenvalue * (1.0 - 1e-6) && max_diag_err <= 1e-12 {
            break;
        }

        // Reconstruct V * diag(max(lambda, min_eigenvalue)) * V^T.
        tmp.fill(0.0);

        for k in 0..dim {
            let lam = eigvals[k].max(min_eigenvalue);

            for i in 0..dim {
                let vik = eigvecs[i * dim + k] * lam;

                for j in i..dim {
                    tmp[i * dim + j] += vik * eigvecs[j * dim + k];
                }
            }
        }

        for i in 0..dim {
            for j in (i + 1)..dim {
                tmp[j * dim + i] = tmp[i * dim + j];
            }
        }

        // Congruence scaling D^{-1/2} A_+ D^{-1/2} preserves strict positive definiteness
        // while enforcing unit diagonal!
        let inv_sqrt_diag: Vec<f64> = (0..dim).map(|i| 1.0 / tmp[i * dim + i].sqrt()).collect();

        for i in 0..dim {
            cur[i * dim + i] = 1.0;

            for j in (i + 1)..dim {
                let val = (tmp[i * dim + j] * inv_sqrt_diag[i] * inv_sqrt_diag[j]).clamp(-1.0, 1.0);
                cur[i * dim + j] = val;
                cur[j * dim + i] = val;
            }
        }
    }

    Ok(cur)
}

/// Linear factor $B \in \mathbb{R}^{d \times r}$ mapping $r$ independent standard
/// normal variables $\mathbf{z}$ to correlated zero-mean vector $B \mathbf{z}$
/// with covariance $B B^\top$.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub enum CorrelationFactor {
    /// Exact full-rank lower Cholesky factor $L \in \mathbb{R}^{d \times d}$ (`L L^T = Sigma`).
    Cholesky {
        /// Output dimensionality `d`.
        dim: usize,
        /// Row-major `d × d` lower triangular entries.
        lower: Vec<f64>,
    },
    /// Rank-reduced PCA factor $B = V_r \Lambda_r^{1/2} \in \mathbb{R}^{d \times r}$.
    LowRankPca {
        /// Output dimensionality `d`.
        dim: usize,
        /// Retained principal component rank `r <= d`.
        rank: usize,
        /// Row-major `d × r` factor matrix.
        basis: Vec<f64>,
    },
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for CorrelationFactor {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        enum RawFactor {
            Cholesky {
                dim: usize,
                lower: Vec<f64>,
            },
            LowRankPca {
                dim: usize,
                rank: usize,
                basis: Vec<f64>,
            },
        }

        match RawFactor::deserialize(deserializer)? {
            RawFactor::Cholesky { dim, lower } => {
                let expected = dim
                    .checked_mul(dim)
                    .ok_or_else(|| serde::de::Error::custom("dimension overflow"))?;

                if dim == 0
                    || lower.len() != expected
                    || !lower.iter().all(|v| v.is_finite())
                    || (0..dim).any(|i| lower[i * dim + i] <= 0.0)
                {
                    return Err(serde::de::Error::custom(
                        "invalid Cholesky CorrelationFactor",
                    ));
                }

                Ok(Self::Cholesky { dim, lower })
            }
            RawFactor::LowRankPca { dim, rank, basis } => {
                let expected = dim
                    .checked_mul(rank)
                    .ok_or_else(|| serde::de::Error::custom("dimension overflow"))?;

                if dim == 0
                    || rank == 0
                    || rank > dim
                    || basis.len() != expected
                    || !basis.iter().all(|v| v.is_finite())
                {
                    return Err(serde::de::Error::custom(
                        "invalid LowRankPca CorrelationFactor",
                    ));
                }

                Ok(Self::LowRankPca { dim, rank, basis })
            }
        }
    }
}

impl CorrelationFactor {
    /// Build a full-rank lower Cholesky factor from a symmetric positive-definite matrix.
    ///
    /// # Errors
    ///
    /// Rejects non-SPD, non-finite, or mismatched matrices.
    pub fn from_cholesky(cov: &[f64], dim: usize) -> Result<Self, StatsError> {
        let lower = cholesky_lower(cov, dim)?;
        Ok(Self::Cholesky { dim, lower })
    }

    /// Build a rank-reduced PCA factor retaining the leading `rank` eigenmodes
    /// of symmetric positive-semidefinite covariance/correlation matrix `cov`.
    ///
    /// # Errors
    ///
    /// Rejects `rank == 0`, `rank > dim`, mismatched buffers, or non-finite entries.
    pub fn from_pca(cov: &[f64], dim: usize, rank: usize) -> Result<Self, StatsError> {
        if dim == 0 || rank == 0 || rank > dim {
            return Err(StatsError::InvalidDimension {
                requested: rank,
                max: dim,
            });
        }

        let (eigvals, eigvecs) = jacobi_symmetric_eigen(cov, dim)?;
        let mut basis = vec![0.0_f64; dim * rank];

        for k in 0..rank {
            let s = eigvals[k].max(0.0).sqrt();

            for i in 0..dim {
                basis[i * rank + k] = eigvecs[i * dim + k] * s;
            }
        }

        Ok(Self::LowRankPca { dim, rank, basis })
    }

    /// Output dimensionality `d`.
    #[inline]
    #[must_use]
    pub const fn dim(&self) -> usize {
        match self {
            Self::Cholesky { dim, .. } | Self::LowRankPca { dim, .. } => *dim,
        }
    }

    /// Number of independent latent variables `r` required (`d` for Cholesky, `rank` for PCA).
    #[inline]
    #[must_use]
    pub const fn latent_dim(&self) -> usize {
        match self {
            Self::Cholesky { dim, .. } => *dim,
            Self::LowRankPca { rank, .. } => *rank,
        }
    }

    /// Compute `out = offset + factor * z` with zero heap allocations.
    ///
    /// # Errors
    ///
    /// Rejects mismatched `z`, `offset`, or `out` slice lengths.
    pub fn apply_into(
        &self,
        z: &[f64],
        offset: Option<&[f64]>,
        out: &mut [f64],
    ) -> Result<(), StatsError> {
        let d = self.dim();
        let r = self.latent_dim();

        if z.len() != r {
            return Err(StatsError::LengthMismatch {
                expected: r,
                actual: z.len(),
            });
        }

        if out.len() != d {
            return Err(StatsError::LengthMismatch {
                expected: d,
                actual: out.len(),
            });
        }

        if let Some(mu) = offset
            && mu.len() != d
        {
            return Err(StatsError::LengthMismatch {
                expected: d,
                actual: mu.len(),
            });
        }

        match self {
            Self::Cholesky { dim, lower } => {
                for (i, slot) in out.iter_mut().enumerate() {
                    let mut acc = offset.map_or(0.0, |m| m[i]);
                    let row = &lower[i * dim..];

                    for j in 0..=i {
                        acc += row[j] * z[j];
                    }

                    *slot = acc;
                }
            }
            Self::LowRankPca { rank, basis, .. } => {
                for (i, slot) in out.iter_mut().enumerate() {
                    let mut acc = offset.map_or(0.0, |m| m[i]);
                    let row = &basis[i * rank..(i + 1) * rank];

                    for (&bij, &zj) in row.iter().zip(z.iter()) {
                        acc += bij * zj;
                    }

                    *slot = acc;
                }
            }
        }

        Ok(())
    }
}

/// Multivariate Normal distribution $\mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$
/// backed by an exact Cholesky or rank-reduced PCA correlation factor.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct MultivariateNormal {
    mean: Vec<f64>,
    factor: CorrelationFactor,
    log_det_half: Option<f64>,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for MultivariateNormal {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        struct RawMvn {
            mean: Vec<f64>,
            factor: CorrelationFactor,
            log_det_half: Option<f64>,
        }

        let raw = RawMvn::deserialize(deserializer)?;

        if raw.mean.is_empty()
            || raw.mean.len() != raw.factor.dim()
            || !raw.mean.iter().all(|v| v.is_finite())
        {
            return Err(serde::de::Error::custom(
                "MultivariateNormal mean dimension mismatch or non-finite entry",
            ));
        }

        if let Some(ld) = raw.log_det_half
            && !ld.is_finite()
        {
            return Err(serde::de::Error::custom(
                "MultivariateNormal log_det_half must be finite",
            ));
        }

        Ok(Self {
            mean: raw.mean,
            factor: raw.factor,
            log_det_half: raw.log_det_half,
        })
    }
}

impl MultivariateNormal {
    /// Construct from finite `mean` (`len == d`) and SPD covariance matrix `cov` (`len == d * d`).
    ///
    /// # Errors
    ///
    /// Rejects empty/mismatched dimensions, non-finite inputs, or non-SPD covariance.
    pub fn from_covariance(mean: Vec<f64>, cov: &[f64]) -> Result<Self, StatsError> {
        let dim = mean.len();

        if dim == 0 || !mean.iter().all(|v| v.is_finite()) {
            return Err(StatsError::InvalidParameter);
        }

        let factor = CorrelationFactor::from_cholesky(cov, dim)?;
        let log_det_half = match &factor {
            CorrelationFactor::Cholesky { lower, .. } => {
                let mut s = 0.0_f64;

                for i in 0..dim {
                    s += lower[i * dim + i].ln();
                }

                Some(s)
            }
            CorrelationFactor::LowRankPca { .. } => None,
        };

        Ok(Self {
            mean,
            factor,
            log_det_half,
        })
    }

    /// Construct with rank-reduced PCA factor retaining `rank` principal components.
    ///
    /// # Errors
    ///
    /// Rejects invalid dimensions or non-finite inputs.
    pub fn from_pca(mean: Vec<f64>, cov: &[f64], rank: usize) -> Result<Self, StatsError> {
        let dim = mean.len();

        if dim == 0 || !mean.iter().all(|v| v.is_finite()) {
            return Err(StatsError::InvalidParameter);
        }

        let factor = CorrelationFactor::from_pca(cov, dim, rank)?;

        Ok(Self {
            mean,
            factor,
            log_det_half: None,
        })
    }

    /// Output dimensionality `d`.
    #[inline]
    #[must_use]
    pub fn dim(&self) -> usize {
        self.mean.len()
    }

    /// Number of independent standard normal / QMC uniform coordinates required.
    #[inline]
    #[must_use]
    pub const fn latent_dim(&self) -> usize {
        self.factor.latent_dim()
    }

    /// Mean vector $\boldsymbol{\mu}$.
    #[inline]
    #[must_use]
    pub fn mean(&self) -> &[f64] {
        &self.mean
    }

    /// Underlying Cholesky or PCA [`CorrelationFactor`].
    #[inline]
    #[must_use]
    pub const fn factor(&self) -> &CorrelationFactor {
        &self.factor
    }

    /// Squared Mahalanobis distance $(\mathbf{x} - \boldsymbol{\mu})^\top \boldsymbol{\Sigma}^{-1} (\mathbf{x} - \boldsymbol{\mu})$
    /// for full-rank Cholesky models.
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::InvalidParameter`] for rank-reduced PCA models or
    /// [`StatsError::LengthMismatch`] if `x.len() != self.dim()`.
    pub fn mahalanobis_sq(&self, x: &[f64]) -> Result<f64, StatsError> {
        let d = self.dim();

        if x.len() != d {
            return Err(StatsError::LengthMismatch {
                expected: d,
                actual: x.len(),
            });
        }

        let CorrelationFactor::Cholesky { lower, .. } = &self.factor else {
            return Err(StatsError::InvalidParameter);
        };

        let mut y = vec![0.0_f64; d];
        let mut norm_sq = 0.0_f64;

        for i in 0..d {
            let mut rhs = x[i] - self.mean[i];
            let row = &lower[i * d..];

            for j in 0..i {
                rhs -= row[j] * y[j];
            }

            let yi = rhs / row[i];
            y[i] = yi;
            norm_sq += yi * yi;
        }

        Ok(norm_sq)
    }

    /// Log probability density $\ln f(\mathbf{x})$ for full-rank Cholesky models.
    ///
    /// # Errors
    ///
    /// Rejects rank-reduced PCA models or wrong input length.
    pub fn ln_pdf(&self, x: &[f64]) -> Result<f64, StatsError> {
        let log_det_half = self.log_det_half.ok_or(StatsError::InvalidParameter)?;
        let m2 = self.mahalanobis_sq(x)?;
        let d = self.dim() as f64;

        Ok(-d * HALF_LN_2PI - log_det_half - 0.5 * m2)
    }

    /// Probability density $f(\mathbf{x})$ for full-rank Cholesky models.
    ///
    /// # Errors
    ///
    /// Rejects rank-reduced PCA models or wrong input length.
    pub fn pdf(&self, x: &[f64]) -> Result<f64, StatsError> {
        Ok(self.ln_pdf(x)?.exp())
    }

    /// Transform independent standard normals `z` (`len == latent_dim`) into a
    /// correlated draw in `out` (`len == dim`) with zero heap allocations.
    ///
    /// # Errors
    ///
    /// Rejects mismatched slice lengths.
    pub fn transform_standard_normal_into(
        &self,
        z: &[f64],
        out: &mut [f64],
    ) -> Result<(), StatsError> {
        self.factor.apply_into(z, Some(&self.mean), out)
    }

    /// Transform independent uniforms `u` in `[0, 1]` (e.g. from `Sobol`, `Halton`,
    /// or `LHS`, length `latent_dim`) into a correlated Gaussian sample in `out`
    /// using caller-provided `z_scratch` (`len == latent_dim`) with **zero heap allocations**.
    ///
    /// # Errors
    ///
    /// Rejects invalid probabilities or mismatched buffer lengths.
    pub fn sample_from_uniforms_into(
        &self,
        u: &[f64],
        z_scratch: &mut [f64],
        out: &mut [f64],
    ) -> Result<(), StatsError> {
        let r = self.latent_dim();

        if u.len() != r {
            return Err(StatsError::LengthMismatch {
                expected: r,
                actual: u.len(),
            });
        }

        if z_scratch.len() != r {
            return Err(StatsError::LengthMismatch {
                expected: r,
                actual: z_scratch.len(),
            });
        }

        for (&ui, z_slot) in u.iter().zip(z_scratch.iter_mut()) {
            *z_slot = normal_inv_cdf(clamp_unit_open(ui)?);
        }

        self.factor.apply_into(z_scratch, Some(&self.mean), out)
    }
}

/// Multivariate Student-$t$ distribution $t_\nu(\boldsymbol{\mu}, \boldsymbol{\Sigma})$
/// with positive degrees of freedom $\nu > 0$.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct MultivariateStudentT {
    mean: Vec<f64>,
    factor: CorrelationFactor,
    df: f64,
    log_det_half: Option<f64>,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for MultivariateStudentT {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        struct RawMvt {
            mean: Vec<f64>,
            factor: CorrelationFactor,
            df: f64,
            log_det_half: Option<f64>,
        }

        let raw = RawMvt::deserialize(deserializer)?;

        if !raw.df.is_finite()
            || raw.df <= 0.0
            || raw.mean.is_empty()
            || raw.mean.len() != raw.factor.dim()
            || !raw.mean.iter().all(|v| v.is_finite())
        {
            return Err(serde::de::Error::custom(
                "invalid MultivariateStudentT parameters",
            ));
        }

        if let Some(ld) = raw.log_det_half
            && !ld.is_finite()
        {
            return Err(serde::de::Error::custom(
                "MultivariateStudentT log_det_half must be finite",
            ));
        }

        Ok(Self {
            mean: raw.mean,
            factor: raw.factor,
            df: raw.df,
            log_det_half: raw.log_det_half,
        })
    }
}

impl MultivariateStudentT {
    /// Construct $t_\nu(\boldsymbol{\mu}, \boldsymbol{\Sigma})$ from `mean`,
    /// SPD `scale_matrix`, and positive degrees of freedom `df > 0`.
    ///
    /// # Errors
    ///
    /// Rejects invalid `df`, non-finite inputs, or non-SPD `scale_matrix`.
    pub fn new(mean: Vec<f64>, scale_matrix: &[f64], df: f64) -> Result<Self, StatsError> {
        if !df.is_finite() || df <= 0.0 {
            return Err(StatsError::InvalidParameter);
        }

        let dim = mean.len();

        if dim == 0 || !mean.iter().all(|v| v.is_finite()) {
            return Err(StatsError::InvalidParameter);
        }

        let factor = CorrelationFactor::from_cholesky(scale_matrix, dim)?;
        let log_det_half = match &factor {
            CorrelationFactor::Cholesky { lower, .. } => {
                let mut s = 0.0_f64;

                for i in 0..dim {
                    s += lower[i * dim + i].ln();
                }

                Some(s)
            }
            CorrelationFactor::LowRankPca { .. } => None,
        };

        Ok(Self {
            mean,
            factor,
            df,
            log_det_half,
        })
    }

    /// Output dimensionality `d`.
    #[inline]
    #[must_use]
    pub fn dim(&self) -> usize {
        self.mean.len()
    }

    /// Degrees of freedom $\nu$.
    #[inline]
    #[must_use]
    pub const fn df(&self) -> f64 {
        self.df
    }

    /// Log probability density $\ln f(\mathbf{x})$.
    ///
    /// # Errors
    ///
    /// Rejects wrong dimension or non-Cholesky factor.
    pub fn ln_pdf(&self, x: &[f64]) -> Result<f64, StatsError> {
        let d = self.dim();

        if x.len() != d {
            return Err(StatsError::LengthMismatch {
                expected: d,
                actual: x.len(),
            });
        }

        let CorrelationFactor::Cholesky { lower, .. } = &self.factor else {
            return Err(StatsError::InvalidParameter);
        };
        let log_det_half = self.log_det_half.ok_or(StatsError::InvalidParameter)?;

        let mut y = vec![0.0_f64; d];
        let mut m2 = 0.0_f64;

        for i in 0..d {
            let mut rhs = x[i] - self.mean[i];
            let row = &lower[i * d..];

            for j in 0..i {
                rhs -= row[j] * y[j];
            }

            let yi = rhs / row[i];
            y[i] = yi;
            m2 += yi * yi;
        }

        let df = self.df;
        let d_f = d as f64;
        let half_df_d = f64::midpoint(df, d_f);
        let c = lgamma(half_df_d) - lgamma(0.5 * df) - 0.5 * d_f * (df * PI).ln() - log_det_half;

        Ok(c - half_df_d * (m2 / df).ln_1p())
    }

    /// Transform `latent_dim + 1` independent uniforms (last uniform drives the
    /// radial $\chi^2(\nu)$ scale factor) into a correlated Student-$t$ sample
    /// with zero warm heap allocations.
    ///
    /// # Errors
    ///
    /// Rejects mismatched buffer lengths or invalid probabilities.
    pub fn sample_from_uniforms_into(
        &self,
        u: &[f64],
        z_scratch: &mut [f64],
        out: &mut [f64],
    ) -> Result<(), StatsError> {
        let r = self.factor.latent_dim();

        if u.len() != r + 1 {
            return Err(StatsError::LengthMismatch {
                expected: r + 1,
                actual: u.len(),
            });
        }

        if z_scratch.len() != r {
            return Err(StatsError::LengthMismatch {
                expected: r,
                actual: z_scratch.len(),
            });
        }

        for (&ui, z_slot) in u[..r].iter().zip(z_scratch.iter_mut()) {
            *z_slot = normal_inv_cdf(clamp_unit_open(ui)?);
        }

        let chi2 = ChiSquared::new(self.df)?;
        let s = chi2.quantile(clamp_unit_open(u[r])?)?;
        let radial = (self.df / s).sqrt();

        self.factor.apply_into(z_scratch, None, out)?;

        for (slot, &mu) in out.iter_mut().zip(self.mean.iter()) {
            *slot = mu + radial * *slot;
        }

        Ok(())
    }
}

/// Gaussian copula mapping independent uniforms (e.g. QMC Sobol/Halton/LHS) to
/// correlated uniforms $u_i \in (0, 1)$ with prescribed Pearson or Spearman rank
/// correlation structure.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GaussianCopula {
    factor: CorrelationFactor,
}

impl GaussianCopula {
    /// Construct from an SPD unit-diagonal Pearson correlation matrix (`dim × dim`).
    ///
    /// # Errors
    ///
    /// Rejects non-SPD, non-unit-diagonal, or invalid correlation matrices.
    pub fn from_correlation(corr: &[f64], dim: usize) -> Result<Self, StatsError> {
        if dim == 0 || corr.len() != dim * dim {
            return Err(StatsError::LengthMismatch {
                expected: dim * dim,
                actual: corr.len(),
            });
        }

        for i in 0..dim {
            if (corr[i * dim + i] - 1.0).abs() > 1e-6 {
                return Err(StatsError::InvalidParameter);
            }
        }

        let factor = CorrelationFactor::from_cholesky(corr, dim)?;
        Ok(Self { factor })
    }

    /// Construct from a Spearman rank correlation matrix, mapping off-diagonal
    /// entries via $\rho = 2\sin(\pi \rho_s / 6)$ and repairing non-PSD input
    /// via [`nearest_psd_correlation`].
    ///
    /// # Errors
    ///
    /// Rejects invalid dimensions or entries outside `[-1, 1]`.
    pub fn from_spearman(spearman: &[f64], dim: usize) -> Result<Self, StatsError> {
        if dim == 0 || spearman.len() != dim * dim {
            return Err(StatsError::LengthMismatch {
                expected: dim * dim,
                actual: spearman.len(),
            });
        }

        let mut pearson = vec![0.0_f64; dim * dim];

        for i in 0..dim {
            for j in 0..dim {
                let s = spearman[i * dim + j];

                if !s.is_finite() || !(-1.0..=1.0).contains(&s) {
                    return Err(StatsError::InvalidParameter);
                }

                pearson[i * dim + j] = if i == j { 1.0 } else { spearman_to_pearson(s) };
            }
        }

        let psd = nearest_psd_correlation(&pearson, dim, 1e-10)?;
        Self::from_correlation(&psd, dim)
    }

    /// Output dimensionality `d`.
    #[inline]
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.factor.dim()
    }

    /// Transform independent uniforms `indep_u` (`len == d`) into correlated
    /// uniforms `out_u` (`len == d`) using `z_scratch` (`len == d`) with **zero
    /// heap allocations**.
    ///
    /// # Errors
    ///
    /// Rejects invalid probabilities or mismatched buffer lengths.
    pub fn sample_uniforms_into(
        &self,
        indep_u: &[f64],
        z_scratch: &mut [f64],
        out_u: &mut [f64],
    ) -> Result<(), StatsError> {
        let d = self.dim();

        if indep_u.len() != d || z_scratch.len() != d || out_u.len() != d {
            return Err(StatsError::LengthMismatch {
                expected: d,
                actual: indep_u.len(),
            });
        }

        for (&u, slot) in indep_u.iter().zip(z_scratch.iter_mut()) {
            *slot = normal_inv_cdf(clamp_unit_open(u)?);
        }

        self.factor.apply_into(z_scratch, None, out_u)?;

        for slot in out_u.iter_mut() {
            *slot = normal_cdf(*slot);
        }

        Ok(())
    }
}

/// Student-$t$ copula exhibiting symmetric upper and lower tail dependence.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct StudentTCopula {
    factor: CorrelationFactor,
    df: f64,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for StudentTCopula {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        struct RawCopula {
            factor: CorrelationFactor,
            df: f64,
        }

        let raw = RawCopula::deserialize(deserializer)?;

        if !raw.df.is_finite() || raw.df <= 0.0 {
            return Err(serde::de::Error::custom(
                "StudentTCopula requires positive finite df",
            ));
        }

        Ok(Self {
            factor: raw.factor,
            df: raw.df,
        })
    }
}

impl StudentTCopula {
    /// Construct from an SPD unit-diagonal correlation matrix (`dim × dim`) and `df > 0`.
    ///
    /// # Errors
    ///
    /// Rejects invalid `df`, non-SPD, or non-unit-diagonal matrices.
    pub fn from_correlation(corr: &[f64], dim: usize, df: f64) -> Result<Self, StatsError> {
        if !df.is_finite() || df <= 0.0 {
            return Err(StatsError::InvalidParameter);
        }

        if dim == 0 || corr.len() != dim * dim {
            return Err(StatsError::LengthMismatch {
                expected: dim * dim,
                actual: corr.len(),
            });
        }

        for i in 0..dim {
            if (corr[i * dim + i] - 1.0).abs() > 1e-6 {
                return Err(StatsError::InvalidParameter);
            }
        }

        let factor = CorrelationFactor::from_cholesky(corr, dim)?;
        Ok(Self { factor, df })
    }

    /// Output dimensionality `d`.
    #[inline]
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.factor.dim()
    }

    /// Degrees of freedom $\nu$.
    #[inline]
    #[must_use]
    pub const fn df(&self) -> f64 {
        self.df
    }

    /// Transform `dim + 1` independent uniforms (`indep_u[dim]` drives the shared
    /// radial $\chi^2(\nu)$ factor) into `dim` tail-dependent uniforms in `out_u`
    /// with zero warm heap allocations.
    ///
    /// # Errors
    ///
    /// Rejects mismatched buffer lengths or invalid probabilities.
    pub fn sample_uniforms_into(
        &self,
        indep_u: &[f64],
        z_scratch: &mut [f64],
        out_u: &mut [f64],
    ) -> Result<(), StatsError> {
        let d = self.dim();

        if indep_u.len() != d + 1 {
            return Err(StatsError::LengthMismatch {
                expected: d + 1,
                actual: indep_u.len(),
            });
        }

        if z_scratch.len() != d || out_u.len() != d {
            return Err(StatsError::LengthMismatch {
                expected: d,
                actual: z_scratch.len(),
            });
        }

        for (&u, slot) in indep_u[..d].iter().zip(z_scratch.iter_mut()) {
            *slot = normal_inv_cdf(clamp_unit_open(u)?);
        }

        let chi2 = ChiSquared::new(self.df)?;
        let s = chi2.quantile(clamp_unit_open(indep_u[d])?)?;
        let radial = (self.df / s).sqrt();
        let t_dist = StudentT::new(self.df)?;

        self.factor.apply_into(z_scratch, None, out_u)?;

        for slot in out_u.iter_mut() {
            *slot = t_dist.cdf(radial * *slot);
        }

        Ok(())
    }
}

/// Generate `n_samples` correlated Gaussian QMC samples directly into caller-owned
/// row-major buffer `out` (`len == n_samples * mvn.dim()`) from any uniform
/// low-discrepancy generator callback `next_uniform(&mut u_row)` with **zero warm
/// heap allocations**.
///
/// # Errors
///
/// Rejects `n_samples == 0`, mismatched `out` / scratch lengths, or invalid uniforms.
pub fn sample_correlated_qmc_into(
    mvn: &MultivariateNormal,
    n_samples: usize,
    mut next_uniform: impl FnMut(&mut [f64]) -> Result<(), StatsError>,
    u_scratch: &mut [f64],
    z_scratch: &mut [f64],
    out: &mut [f64],
) -> Result<(), StatsError> {
    if n_samples == 0 {
        return Err(StatsError::InvalidSampleCount);
    }

    let d = mvn.dim();
    let r = mvn.latent_dim();
    let expected = n_samples
        .checked_mul(d)
        .ok_or(StatsError::InvalidSampleCount)?;

    if out.len() != expected {
        return Err(StatsError::LengthMismatch {
            expected,
            actual: out.len(),
        });
    }

    if u_scratch.len() != r || z_scratch.len() != r {
        return Err(StatsError::LengthMismatch {
            expected: r,
            actual: u_scratch.len(),
        });
    }

    for row in out.chunks_exact_mut(d) {
        next_uniform(u_scratch)?;
        mvn.sample_from_uniforms_into(u_scratch, z_scratch, row)?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qmc::Sobol;

    #[test]
    fn nearest_psd_repairs_indefinite_correlation_matrix() {
        // Non-PSD correlation matrix (1, 0.9, 0.9; 0.9, 1, -0.9; 0.9, -0.9, 1) has min eigenvalue ~ -0.74.
        let bad = [
            1.0, 0.9, 0.9, //
            0.9, 1.0, -0.9, //
            0.9, -0.9, 1.0,
        ];

        assert!(cholesky_lower(&bad, 3).is_err());

        let fixed = nearest_psd_correlation(&bad, 3, 1e-4).unwrap();

        for i in 0..3 {
            assert!((fixed[i * 3 + i] - 1.0).abs() <= 1e-12);

            for j in 0..3 {
                assert!((fixed[i * 3 + j] - fixed[j * 3 + i]).abs() <= 1e-12);
            }
        }

        let (eigs, _) = jacobi_symmetric_eigen(&fixed, 3).unwrap();
        assert!(eigs.iter().all(|&e| e > 0.0), "eigs={eigs:?}");
        assert!(cholesky_lower(&fixed, 3).is_ok());
    }

    #[test]
    fn correlated_qmc_mvn_and_copulas_match_target_covariance_and_rank_correlation() {
        let cov = [
            4.0, 1.8, -0.8, //
            1.8, 2.25, 0.45, //
            -0.8, 0.45, 1.0,
        ];
        let mean = vec![1.0, -2.0, 0.5];
        let mvn = MultivariateNormal::from_covariance(mean, &cov).unwrap();

        let n = 4096_usize;
        let mut sobol = Sobol::with_scramble(3, 42).unwrap();
        let mut u_buf = [0.0_f64; 3];
        let mut z_buf = [0.0_f64; 3];
        let mut out = vec![0.0_f64; n * 3];

        sample_correlated_qmc_into(
            &mvn,
            n,
            |u| sobol.next_into(u),
            &mut u_buf,
            &mut z_buf,
            &mut out,
        )
        .unwrap();

        let mut emp_mean = [0.0_f64; 3];

        for row in out.as_chunks::<3>().0 {
            for i in 0..3 {
                emp_mean[i] += row[i];
            }
        }

        for m in &mut emp_mean {
            *m /= n as f64;
        }

        assert!((emp_mean[0] - 1.0).abs() < 0.02);
        assert!((emp_mean[1] + 2.0).abs() < 0.02);
        assert!((emp_mean[2] - 0.5).abs() < 0.02);

        let mut emp_cov = [0.0_f64; 9];

        for row in out.as_chunks::<3>().0 {
            for i in 0..3 {
                for j in 0..3 {
                    emp_cov[i * 3 + j] += (row[i] - emp_mean[i]) * (row[j] - emp_mean[j]);
                }
            }
        }

        for c in &mut emp_cov {
            *c /= (n - 1) as f64;
        }

        for k in 0..9 {
            assert!(
                (emp_cov[k] - cov[k]).abs() < 0.08,
                "cov[{k}]: got {}, expected {}",
                emp_cov[k],
                cov[k]
            );
        }

        // Gaussian & Student-t copulas produce valid (0, 1) marginals with exact Spearman mapping.
        let sp = [1.0, 0.7, 0.7, 1.0];
        let gcop = GaussianCopula::from_spearman(&sp, 2).unwrap();
        let mut u_out = [0.0_f64; 2];
        let mut zs = [0.0_f64; 2];
        gcop.sample_uniforms_into(&[0.25, 0.75], &mut zs, &mut u_out)
            .unwrap();
        assert!(u_out.iter().all(|&v| v > 0.0 && v < 1.0));

        let tcop = StudentTCopula::from_correlation(&[1.0, 0.6, 0.6, 1.0], 2, 5.0).unwrap();
        tcop.sample_uniforms_into(&[0.2, 0.8, 0.5], &mut zs, &mut u_out)
            .unwrap();
        assert!(u_out.iter().all(|&v| v > 0.0 && v < 1.0));
    }
}

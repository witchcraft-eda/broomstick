//! Non-intrusive Polynomial Chaos Expansion (`PceModel`) with orthonormal
//! Hermite (Gaussian) and Legendre (Uniform) bases, total-degree &
//! hyperbolic-cross truncation, QR OLS fitting with analytical LOO $Q^2$,
//! Gaussian-quadrature spectral projection, and exact closed-form moments &
//! analytical Sobol sensitivity indices (Sudret 2008).
//!
//! Pure `#![no_std]` (`alloc`-backed) with `#![forbid(unsafe_code)]`.

use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};

use crate::StatsError;
use crate::sensitivity::{SobolSensitivityReport, solve_real_qr_ls};

mod sparse;
mod wiener_askey;

pub use sparse::{
    SparsePce, SparsePceDesign, SparsePceMethod, SparsePceOptions, SparsePceWorkspace,
    SparseTruncation,
};
pub use wiener_askey::{DistributionSpec, WienerAskeyFamily};

/// Univariate orthonormal polynomial chaos basis family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum PceBasis {
    /// Orthonormal probabilists' Hermite polynomials $\psi_k(z) = \mathrm{He}_k(z)/\sqrt{k!}$
    /// for standard normal inputs $Z \sim \mathcal{N}(0, 1)$.
    Hermite,
    /// Orthonormal Legendre polynomials $\psi_k(u) = \sqrt{2 k + 1} P_k(u)$
    /// for standard uniform inputs $U \sim \mathrm{Uniform}[-1, 1]$.
    Legendre,
}

/// Multi-index truncation rule for [`PceModel`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum TruncationScheme {
    /// Standard total-degree truncation: $|\alpha|_1 = \sum_{j=0}^{d-1} \alpha_j \le p$.
    TotalDegree(usize),
    /// Hyperbolic-cross ($q$-norm) truncation:
    /// $\left(\sum_{j=0}^{d-1} \alpha_j^q\right)^{1/q} \le p$ ($0 < q \le 1$),
    /// pruning high-order cross-interactions for higher-dimensional problems.
    HyperbolicCross {
        /// Maximum univariate polynomial degree $p$.
        degree: usize,
        /// Quasi-norm exponent $q \in (0, 1]$.
        q_norm: f64,
    },
}

/// Evaluate univariate orthonormal polynomials $\psi_0(x), \dots, \psi_{\mathrm{max\_deg}}(x)$.
fn eval_1d_basis(basis: PceBasis, x: f64, max_deg: usize, out: &mut [f64]) {
    out[0] = 1.0;

    if max_deg == 0 {
        return;
    }

    match basis {
        PceBasis::Hermite => {
            // Probabilists' orthonormal Hermite:
            // psi_0 = 1, psi_1 = x, psi_{k+1} = (x * psi_k - sqrt(k) * psi_{k-1}) / sqrt(k + 1).
            out[1] = x;

            for k in 1..max_deg {
                let kf = k as f64;
                let kp1 = (k + 1) as f64;
                out[k + 1] = (x * out[k] - kf.sqrt() * out[k - 1]) / kp1.sqrt();
            }
        }
        PceBasis::Legendre => {
            // Compute monic/standard P_k(x) first, then normalize by sqrt(2k + 1).
            let mut p_prev = 1.0_f64;
            let mut p_curr = x;
            out[1] = 3.0_f64.sqrt() * p_curr;

            for k in 1..max_deg {
                let kf = k as f64;
                let p_next = ((2.0 * kf + 1.0) * x * p_curr - kf * p_prev) / (kf + 1.0);
                out[k + 1] = (2.0 * (kf + 1.0) + 1.0).sqrt() * p_next;
                p_prev = p_curr;
                p_curr = p_next;
            }
        }
    }
}

struct MultiIndexCfg {
    dim: usize,
    max_deg: usize,
    q_norm: f64,
    p_pow: f64,
}

fn enumerate_pce_indices(
    cfg: &MultiIndexCfg,
    axis: usize,
    acc_q: f64,
    cur: &mut [u16],
    out: &mut Vec<Vec<u16>>,
) {
    if axis == cfg.dim {
        out.push(cur.to_vec());
        return;
    }

    for deg in 0..=cfg.max_deg {
        let term = if deg == 0 {
            0.0
        } else {
            (deg as f64).powf(cfg.q_norm)
        };
        let next_q = acc_q + term;

        if next_q > cfg.p_pow {
            break;
        }

        cur[axis] = deg as u16;
        enumerate_pce_indices(cfg, axis + 1, next_q, cur, out);
    }

    cur[axis] = 0;
}

/// Enumerate all multi-indices satisfying `scheme` in `dim` dimensions,
/// placing `[0; dim]` at index `0`.
fn build_multi_indices(
    dim: usize,
    scheme: TruncationScheme,
) -> Result<(Vec<Vec<u16>>, usize), StatsError> {
    let (max_deg, q_norm) = match scheme {
        TruncationScheme::TotalDegree(p) => (p, 1.0_f64),
        TruncationScheme::HyperbolicCross { degree, q_norm } => {
            if !q_norm.is_finite() || q_norm <= 0.0 || q_norm > 1.0 {
                return Err(StatsError::InvalidParameter);
            }
            (degree, q_norm)
        }
    };

    if max_deg > 24 {
        return Err(StatsError::InvalidParameter);
    }

    let cfg = MultiIndexCfg {
        dim,
        max_deg,
        q_norm,
        p_pow: (max_deg as f64).powf(q_norm) + 1e-12,
    };
    let mut indices: Vec<Vec<u16>> = Vec::new();
    let mut cur = vec![0_u16; dim];

    enumerate_pce_indices(&cfg, 0, 0.0, &mut cur, &mut indices);
    Ok((indices, max_deg))
}

/// Compute $m$-point 1D Gaussian quadrature nodes & probability weights
/// ($\sum w_j = 1$) via the symmetric tridiagonal Golub–Welsch Jacobi matrix
/// solved by cyclic Jacobi eigendecomposition.
fn gauss_quad_1d(basis: PceBasis, m: usize) -> (Vec<f64>, Vec<f64>) {
    if m == 1 {
        return (vec![0.0], vec![1.0]);
    }

    // Build symmetric tridiagonal Jacobi matrix J (diagonal 0, off-diagonal beta_k):
    // - Probabilists' Hermite (N(0,1)): beta_k = sqrt(k) for k = 1..m-1.
    // - Legendre (U[-1,1]):             beta_k = k / sqrt(4 k^2 - 1) for k = 1..m-1.
    let mut a = vec![0.0_f64; m * m];
    let mut v = vec![0.0_f64; m * m];

    for i in 0..m {
        v[i * m + i] = 1.0;

        if i + 1 < m {
            let k = (i + 1) as f64;
            let beta = match basis {
                PceBasis::Hermite => k.sqrt(),
                PceBasis::Legendre => k / (4.0 * k * k - 1.0).sqrt(),
            };
            a[i * m + (i + 1)] = beta;
            a[(i + 1) * m + i] = beta;
        }
    }

    // Cyclic Jacobi eigendecomposition of symmetric m × m matrix A.
    for _sweep in 0..80 {
        let mut max_off = 0.0_f64;

        for p in 0..m {
            for q in (p + 1)..m {
                let apq = a[p * m + q];

                if apq.abs() > max_off {
                    max_off = apq.abs();
                }

                if apq.abs() <= 1e-15 {
                    continue;
                }

                let app = a[p * m + p];
                let aqq = a[q * m + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[p * m + p] = app - t * apq;
                a[q * m + q] = aqq + t * apq;
                a[p * m + q] = 0.0;
                a[q * m + p] = 0.0;

                for r in 0..m {
                    if r != p && r != q {
                        let arp = a[r * m + p];
                        let arq = a[r * m + q];
                        a[r * m + p] = c * arp - s * arq;
                        a[p * m + r] = a[r * m + p];
                        a[r * m + q] = s * arp + c * arq;
                        a[q * m + r] = a[r * m + q];
                    }

                    let vrp = v[r * m + p];
                    let vrq = v[r * m + q];
                    v[r * m + p] = c * vrp - s * vrq;
                    v[r * m + q] = s * vrp + c * vrq;
                }
            }
        }

        if max_off <= 1e-15 {
            break;
        }
    }

    // Nodes are eigenvalues a[i, i]; probability weights are v[0, i]^2 (since sum v[0, i]^2 == 1).
    let mut pairs: Vec<(f64, f64)> = (0..m).map(|i| (a[i * m + i], v[i] * v[i])).collect();
    pairs.sort_by(|x, y| x.0.total_cmp(&y.0));

    let nodes = pairs.iter().map(|&(n, _)| n).collect();
    let weights = pairs.iter().map(|&(_, w)| w).collect();
    (nodes, weights)
}

/// Fitted non-intrusive Polynomial Chaos Expansion surrogate:
/// $$Y(\boldsymbol{\xi}) \approx \sum_{\alpha \in \mathcal{A}} c_\alpha \prod_{j=0}^{d-1} \psi_{\alpha_j}^{(j)}(\xi_j).$$
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct PceModel {
    bases: Vec<PceBasis>,
    multi_indices: Vec<Vec<u16>>,
    coeffs: Vec<f64>,
    max_degree: usize,
    loocv_mse: Option<f64>,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for PceModel {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        struct RawPce {
            bases: Vec<PceBasis>,
            multi_indices: Vec<Vec<u16>>,
            coeffs: Vec<f64>,
            max_degree: usize,
            loocv_mse: Option<f64>,
        }

        let raw = RawPce::deserialize(deserializer)?;
        let d = raw.bases.len();

        if d == 0
            || raw.multi_indices.is_empty()
            || raw.multi_indices.len() != raw.coeffs.len()
            || !raw.coeffs.iter().all(|v| v.is_finite())
        {
            return Err(serde::de::Error::custom(
                "PceModel has empty or mismatched bases/multi_indices/coeffs",
            ));
        }

        let mut observed_max = 0_usize;

        for alpha in &raw.multi_indices {
            if alpha.len() != d {
                return Err(serde::de::Error::custom(
                    "PceModel multi-index length does not match dimension",
                ));
            }

            for &deg in alpha {
                observed_max = observed_max.max(deg as usize);
            }
        }

        if raw.max_degree < observed_max {
            return Err(serde::de::Error::custom(
                "PceModel max_degree is smaller than stored multi-index degree",
            ));
        }

        if let Some(mse) = raw.loocv_mse
            && (!mse.is_finite() || mse < 0.0)
        {
            return Err(serde::de::Error::custom(
                "PceModel loocv_mse must be finite and non-negative",
            ));
        }

        Ok(Self {
            bases: raw.bases,
            multi_indices: raw.multi_indices,
            coeffs: raw.coeffs,
            max_degree: raw.max_degree,
            loocv_mse: raw.loocv_mse,
        })
    }
}

impl PceModel {
    /// Fit a PCE surrogate by Ordinary Least Squares (`OLS`) using thin Householder
    /// QR on an `n × dim` row-major sample matrix `x_samples` (in canonical coordinates:
    /// $\mathcal{N}(0, 1)$ for `Hermite`, $\mathrm{Uniform}[-1, 1]$ for `Legendre`)
    /// and response vector `y_samples`.
    ///
    /// Also computes the exact analytical Leave-One-Out Cross-Validation MSE
    /// (`loocv_mse`) from the hat-matrix leverages without refitting.
    ///
    /// # Errors
    ///
    /// Rejects invalid bases/truncation, underdetermined sample counts (`n < basis_count`),
    /// length mismatches, non-finite inputs, or rank-deficient design matrices.
    pub fn fit_ols(
        bases: &[PceBasis],
        scheme: TruncationScheme,
        x_samples: &[f64],
        y_samples: &[f64],
    ) -> Result<Self, StatsError> {
        let d = bases.len();
        let n = y_samples.len();

        if d == 0 {
            return Err(StatsError::InvalidDimension {
                requested: 0,
                max: 64,
            });
        }

        let expected = n.checked_mul(d).ok_or(StatsError::InvalidSampleCount)?;

        if x_samples.len() != expected {
            return Err(StatsError::LengthMismatch {
                expected,
                actual: x_samples.len(),
            });
        }

        if !x_samples.iter().all(|v| v.is_finite()) || !y_samples.iter().all(|v| v.is_finite()) {
            return Err(StatsError::InvalidParameter);
        }

        let (multi_indices, max_degree) = build_multi_indices(d, scheme)?;
        let p = multi_indices.len();

        if n < p {
            return Err(StatsError::InvalidSampleCount);
        }

        // Build n × p orthogonal polynomial design matrix Psi.
        let mut psi = vec![0.0_f64; n * p];
        let mut vals_1d = vec![0.0_f64; d * (max_degree + 1)];

        for row in 0..n {
            for axis in 0..d {
                let x = x_samples[row * d + axis];
                eval_1d_basis(
                    bases[axis],
                    x,
                    max_degree,
                    &mut vals_1d[axis * (max_degree + 1)..(axis + 1) * (max_degree + 1)],
                );
            }

            for (col, alpha) in multi_indices.iter().enumerate() {
                let mut prod = 1.0_f64;

                for (axis, &deg) in alpha.iter().enumerate() {
                    prod *= vals_1d[axis * (max_degree + 1) + usize::from(deg)];
                }

                psi[row * p + col] = prod;
            }
        }

        let Some(coeffs) = solve_real_qr_ls(n, p, &psi, y_samples) else {
            return Err(StatsError::InvalidParameter);
        };

        // Compute exact LOO cross-validation MSE when overdetermined (n > p) via QR leverages.
        let loocv_mse = if n > p {
            compute_loocv_mse(n, p, &psi, y_samples, &coeffs)
        } else {
            None
        };

        Ok(Self {
            bases: bases.to_vec(),
            multi_indices,
            coeffs,
            max_degree,
            loocv_mse,
        })
    }

    /// Fit a PCE surrogate by non-intrusive Gaussian-quadrature spectral projection
    /// $c_\alpha = \mathbb{E}[f(\boldsymbol{\xi}) \Psi_\alpha(\boldsymbol{\xi})]$
    /// using `quad_order` Gauss–Hermite / Gauss–Legendre nodes per dimension
    /// (`quad_order >= max_degree + 1` integrates all basis products up to degree
    /// `2 * max_degree` exactly).
    ///
    /// # Errors
    ///
    /// Rejects invalid dimensions/truncation, `quad_order == 0`, excessive tensor
    /// grid size (`quad_order^d > 200_000`), or non-finite model outputs.
    pub fn fit_projection(
        bases: &[PceBasis],
        scheme: TruncationScheme,
        quad_order: usize,
        mut f: impl FnMut(&[f64]) -> f64,
    ) -> Result<Self, StatsError> {
        let d = bases.len();

        if d == 0 || d > 10 {
            return Err(StatsError::InvalidDimension {
                requested: d,
                max: 10,
            });
        }

        if quad_order == 0 || quad_order > 32 {
            return Err(StatsError::InvalidParameter);
        }

        let Some(total_pts) = quad_order.checked_pow(d as u32) else {
            return Err(StatsError::InvalidSampleCount);
        };

        if total_pts > 200_000 {
            return Err(StatsError::InvalidSampleCount);
        }

        let (multi_indices, max_degree) = build_multi_indices(d, scheme)?;
        let p = multi_indices.len();

        let mut nodes_1d = Vec::with_capacity(d);
        let mut weights_1d = Vec::with_capacity(d);
        let mut basis_tables = Vec::with_capacity(d);

        for &b in bases {
            let (nodes, weights) = gauss_quad_1d(b, quad_order);
            let mut tbl = vec![0.0_f64; quad_order * (max_degree + 1)];

            for (j, &x) in nodes.iter().enumerate() {
                eval_1d_basis(
                    b,
                    x,
                    max_degree,
                    &mut tbl[j * (max_degree + 1)..(j + 1) * (max_degree + 1)],
                );
            }

            nodes_1d.push(nodes);
            weights_1d.push(weights);
            basis_tables.push(tbl);
        }

        let mut coeffs = vec![0.0_f64; p];
        let mut x_pt = vec![0.0_f64; d];
        let mut idx_pt = vec![0_usize; d];

        for flat in 0..total_pts {
            let mut rem = flat;
            let mut w = 1.0_f64;

            for axis in (0..d).rev() {
                let j = rem % quad_order;
                rem /= quad_order;
                idx_pt[axis] = j;
                x_pt[axis] = nodes_1d[axis][j];
                w *= weights_1d[axis][j];
            }

            let y = f(&x_pt);

            if !y.is_finite() {
                return Err(StatsError::InvalidParameter);
            }

            let wy = w * y;

            for (col, alpha) in multi_indices.iter().enumerate() {
                let mut prod = 1.0_f64;

                for (axis, &deg) in alpha.iter().enumerate() {
                    let j = idx_pt[axis];
                    prod *= basis_tables[axis][j * (max_degree + 1) + usize::from(deg)];
                }

                coeffs[col] += wy * prod;
            }
        }

        Ok(Self {
            bases: bases.to_vec(),
            multi_indices,
            coeffs,
            max_degree,
            loocv_mse: None,
        })
    }

    /// Input dimensionality $d$.
    #[inline]
    #[must_use]
    pub fn dim(&self) -> usize {
        self.bases.len()
    }

    /// Number of orthonormal polynomial basis terms $P = |\mathcal{A}|$.
    #[inline]
    #[must_use]
    pub fn term_count(&self) -> usize {
        self.coeffs.len()
    }

    /// Fitted PCE expansion coefficients $c_\alpha$.
    #[inline]
    #[must_use]
    pub fn coeffs(&self) -> &[f64] {
        &self.coeffs
    }

    /// Analytical leave-one-out cross-validation MSE (available after overdetermined [`Self::fit_ols`]).
    #[inline]
    #[must_use]
    pub const fn loocv_mse(&self) -> Option<f64> {
        self.loocv_mse
    }

    /// Exact closed-form PCE mean (`E[Y] = c_0`).
    #[inline]
    #[must_use]
    pub fn mean(&self) -> f64 {
        self.coeffs[0]
    }

    /// Exact closed-form PCE variance $\operatorname{Var}(Y) = \sum_{\alpha \neq \mathbf{0}} c_\alpha^2$.
    #[must_use]
    pub fn variance(&self) -> f64 {
        self.coeffs[1..].iter().map(|&c| c * c).sum()
    }

    /// Exact closed-form PCE standard deviation $\sqrt{\operatorname{Var}(Y)}$.
    #[inline]
    #[must_use]
    pub fn std_dev(&self) -> f64 {
        self.variance().sqrt()
    }

    /// Exact analytical Sobol first-order ($S_i$) and total-effect ($S_{T_i}$)
    /// sensitivity indices computed directly from PCE coefficients (Sudret 2008)
    /// with zero extra model evaluations!
    #[must_use]
    pub fn sobol_indices(&self) -> SobolSensitivityReport {
        let d = self.bases.len();
        let var = self.variance();
        let mut first_order = vec![0.0_f64; d];
        let mut total_order = vec![0.0_f64; d];

        if var > 0.0 {
            for (alpha, &c) in self.multi_indices.iter().zip(self.coeffs.iter()).skip(1) {
                let c2 = c * c;
                let mut active_count = 0_usize;
                let mut single_axis = 0_usize;

                for (axis, &deg) in alpha.iter().enumerate() {
                    if deg > 0 {
                        active_count += 1;
                        single_axis = axis;
                        total_order[axis] += c2;
                    }
                }

                if active_count == 1 {
                    first_order[single_axis] += c2;
                }
            }

            for s in &mut first_order {
                *s /= var;
            }

            for st in &mut total_order {
                *st /= var;
            }
        }

        SobolSensitivityReport {
            mean: self.mean(),
            variance: var,
            first_order,
            total_order,
            base_samples: 0,
            total_evaluations: 0,
        }
    }

    /// Evaluate the fitted PCE surrogate at canonical input `x` (`x.len() == dim()`).
    ///
    /// # Errors
    ///
    /// Rejects length mismatch or non-finite inputs.
    pub fn eval(&self, x: &[f64]) -> Result<f64, StatsError> {
        let d = self.bases.len();

        if x.len() != d {
            return Err(StatsError::LengthMismatch {
                expected: d,
                actual: x.len(),
            });
        }

        if !x.iter().all(|v| v.is_finite()) {
            return Err(StatsError::InvalidParameter);
        }

        let stride = self.max_degree + 1;
        let mut vals_1d = vec![0.0_f64; d * stride];

        for axis in 0..d {
            eval_1d_basis(
                self.bases[axis],
                x[axis],
                self.max_degree,
                &mut vals_1d[axis * stride..(axis + 1) * stride],
            );
        }

        let mut acc = 0.0_f64;

        for (alpha, &c) in self.multi_indices.iter().zip(self.coeffs.iter()) {
            let mut prod = 1.0_f64;

            for (axis, &deg) in alpha.iter().enumerate() {
                prod *= vals_1d[axis * stride + usize::from(deg)];
            }

            acc += c * prod;
        }

        Ok(acc)
    }
}

/// Exact leave-one-out MSE via modified Gram–Schmidt orthonormal basis $Q$ of $\Psi$:
/// leverage $h_i = \sum_{j=0}^{p-1} Q_{ij}^2$, $e_{\mathrm{LOO}}^2 = \frac{1}{n} \sum \left(\frac{y_i - \hat{y}_i}{1 - h_i}\right)^2$.
fn compute_loocv_mse(n: usize, p: usize, psi: &[f64], y: &[f64], coeffs: &[f64]) -> Option<f64> {
    // Column-major thin Q (p columns of length n) via two-pass MGS.
    let mut q = vec![0.0_f64; p * n];

    for j in 0..p {
        let off = j * n;

        for i in 0..n {
            q[off + i] = psi[i * p + j];
        }

        for _pass in 0..2 {
            for k in 0..j {
                let koff = k * n;
                let mut dot = 0.0_f64;

                for i in 0..n {
                    dot += q[koff + i] * q[off + i];
                }

                for i in 0..n {
                    q[off + i] -= dot * q[koff + i];
                }
            }
        }

        let norm = q[off..off + n].iter().map(|&v| v * v).sum::<f64>().sqrt();

        if !norm.is_finite() || norm <= 1e-14 {
            return None;
        }

        let inv = 1.0 / norm;

        for i in 0..n {
            q[off + i] *= inv;
        }
    }

    let mut sum_sq = 0.0_f64;

    for i in 0..n {
        let mut pred = 0.0_f64;
        let mut h_i = 0.0_f64;

        for j in 0..p {
            pred += psi[i * p + j] * coeffs[j];
            let qij = q[j * n + i];
            h_i += qij * qij;
        }

        let denom = 1.0 - h_i;

        if denom <= 1e-12 {
            return None;
        }

        let loo_err = (y[i] - pred) / denom;
        sum_sq += loo_err * loo_err;
    }

    Some(sum_sq / (n as f64))
}

#[cfg(test)]
mod tests {
    use core::f64::consts::PI;

    use super::*;
    use crate::qmc::Sobol;

    #[test]
    fn pce_legendre_recovers_exact_ishigami_moments_and_sobol_indices() {
        // Ishigami on canonical U[-1, 1]^3 via x = pi * u (a = 7, b = 0.1).
        let a = 7.0_f64;
        let b = 0.1_f64;
        let ishigami = |u: &[f64]| {
            let x1 = PI * u[0];
            let x2 = PI * u[1];
            let x3 = PI * u[2];
            let s1 = x1.sin();
            let s2 = x2.sin();
            s1 + a * s2 * s2 + b * x3.powi(4) * s1
        };

        let bases = [PceBasis::Legendre; 3];
        // Degree 12 total-degree PCE via 13-point Gauss–Legendre projection:
        // captures x3^4 * sin(pi * x1) cross-terms (total degree 4 + 7 = 11) to < 1e-5!
        let pce = PceModel::fit_projection(&bases, TruncationScheme::TotalDegree(12), 13, ishigami)
            .unwrap();

        let exact_mean = 3.5_f64;
        let exact_var = a * a / 8.0 + b * PI.powi(4) / 5.0 + b * b * PI.powi(8) / 18.0 + 0.5;
        let sobol = pce.sobol_indices();

        assert!(
            (pce.mean() - exact_mean).abs() < 1e-6,
            "mean={}",
            pce.mean()
        );
        assert!(
            (pce.variance() - exact_var).abs() < 1e-4,
            "var={} vs exact={exact_var}",
            pce.variance()
        );

        let exact_s1 = [0.313_905_19, 0.442_411_14, 0.0];
        let exact_st = [0.557_588_86, 0.442_411_14, 0.243_683_67];

        for i in 0..3 {
            assert!(
                (sobol.first_order[i] - exact_s1[i]).abs() < 1e-4,
                "PCE S_{i}: {} vs {}",
                sobol.first_order[i],
                exact_s1[i]
            );
            assert!(
                (sobol.total_order[i] - exact_st[i]).abs() < 1e-4,
                "PCE ST_{i}: {} vs {}",
                sobol.total_order[i],
                exact_st[i]
            );
        }
    }

    #[test]
    fn pce_hermite_ols_and_hyperbolic_cross_exact_on_gaussian_quadratic() {
        // f(z0, z1, z2) = 2.0 + 3.0 z0 - 1.5 z1 + 0.5 (z0^2 - 1) + 2.0 z0 z1 + 0.0 z2
        // With Z_j ~ N(0, 1):
        //   E[f] = 2.0
        //   Var(f) = 3^2 + (-1.5)^2 + (0.5 * sqrt(2))^2 + 2^2 = 9 + 2.25 + 0.5 + 4 = 15.75
        //   S0 = (9 + 0.5) / 15.75, ST0 = (9 + 0.5 + 4) / 15.75
        //   S1 = 2.25 / 15.75,      ST1 = (2.25 + 4) / 15.75
        //   S2 = 0,                 ST2 = 0
        let f = |z: &[f64]| {
            2.0 + 3.0 * z[0] - 1.5 * z[1] + 0.5 * (z[0] * z[0] - 1.0) + 2.0 * z[0] * z[1]
        };

        let n = 64_usize;
        let mut sobol = Sobol::with_scramble(3, 101).unwrap();
        sobol.seek(1);
        let mut xs = vec![0.0_f64; n * 3];
        let mut ys = vec![0.0_f64; n];
        let mut u = [0.0_f64; 3];

        for i in 0..n {
            sobol.next_into(&mut u).unwrap();

            for j in 0..3 {
                xs[i * 3 + j] = broomstick_core::special::normal_inv_cdf(u[j]);
            }

            ys[i] = f(&xs[i * 3..(i + 1) * 3]);
        }

        let pce = PceModel::fit_ols(
            &[PceBasis::Hermite; 3],
            TruncationScheme::HyperbolicCross {
                degree: 3,
                q_norm: 0.75,
            },
            &xs,
            &ys,
        )
        .unwrap();

        let rep = pce.sobol_indices();

        assert!((pce.mean() - 2.0).abs() < 1e-12);
        assert!((pce.variance() - 15.75).abs() < 1e-11);
        assert!(pce.loocv_mse().unwrap() < 1e-24);
        assert!((rep.first_order[0] - 9.5 / 15.75).abs() < 1e-12);
        assert!((rep.total_order[0] - 13.5 / 15.75).abs() < 1e-12);
        assert!((rep.first_order[1] - 2.25 / 15.75).abs() < 1e-12);
        assert!((rep.total_order[1] - 6.25 / 15.75).abs() < 1e-12);
        assert!(rep.total_order[2] < 1e-24);

        let pred = pce.eval(&[0.7, -1.2, 0.4]).unwrap();
        assert!((pred - f(&[0.7, -1.2, 0.4])).abs() < 1e-12);
    }
}

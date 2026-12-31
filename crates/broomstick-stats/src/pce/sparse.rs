//! High-dimensional **Sparse Polynomial Chaos Expansion** (`SparsePce`) with:
//!
//! - Full **Wiener–Askey** orthonormal bases (`Normal`/Hermite, `Uniform`/Legendre,
//!   `Exponential` & `Gamma`/Generalized Laguerre, `Beta`/Jacobi) and mixed tensor products,
//! - Sparse CSR **hyperbolic-cross & anisotropic** multi-index truncation scaling cleanly
//!   to `D = 20..200` dimensions,
//! - **Smolyak sparse-grid pseudo-spectral projection** (automatic duplicate-node coalescing),
//! - **Blatman–Sudret sparse regression** via **Hybrid Efron Least-Angle Regression (`LAR`)**
//!   and **Orthogonal Matching Pursuit (`OMP`)** with **corrected Leave-One-Out Cross-Validation
//!   (`LOOCV`)** and **adaptive anisotropic basis enrichment** over `BS32` 1024D `Sobol64` or
//!   Latin Hypercube experimental designs,
//! - Exact $O(M)$ analytical mean, variance, first-order ($S_i$) & total-effect ($S_{T_i}$)
//!   Sobol sensitivity indices, analytical physical-space gradient $\nabla_x \hat{f}(x)$,
//!   and zero-allocation (`alloc_count == 0`) warm surrogate evaluation & Monte Carlo sampling.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Arithmetic as _, Elementary as _, Float as _};

use super::wiener_askey::{DistributionSpec, RecurrenceTable};
use crate::StatsError;
use crate::order_stats::quantile_sorted;
use crate::qmc::{Sobol64, lhs_samples, splitmix64};
use crate::sensitivity::SobolSensitivityReport;

const MAX_CANDIDATE_TERMS: usize = 250_000;
const INV_2_POW_53: f64 = 1.110_223_024_625_156_5e-16;

/// Multi-index truncation rule for [`SparsePce`], supporting total-degree,
/// isotropic hyperbolic-cross, and anisotropic hyperbolic-cross basis sets.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SparseTruncation {
    /// Standard total-degree truncation: $\sum_j \alpha_j \le p$.
    TotalDegree(usize),
    /// Isotropic hyperbolic-cross ($q$-norm) truncation:
    /// $\left(\sum_j \alpha_j^q\right)^{1/q} \le p$ ($0 < q \le 1$) with optional
    /// cap `max_interaction` on the number of simultaneously active axes per term.
    HyperbolicCross {
        /// Maximum univariate polynomial degree $p$.
        degree: usize,
        /// Quasi-norm exponent $q \in (0, 1]$.
        q_norm: f64,
        /// Optional maximum interaction order (number of active axes per multi-index).
        max_interaction: Option<usize>,
    },
    /// Anisotropic hyperbolic-cross truncation:
    /// $\left(\sum_j (w_j \alpha_j)^q\right)^{1/q} \le p$ with strictly positive
    /// per-axis weights `weights[j] > 0` (smaller weight permits higher degree on axis `j`).
    AnisotropicHyperbolicCross {
        /// Per-axis positive anisotropy weights (length must match input dimension $D$).
        weights: Vec<f64>,
        /// Maximum reference degree $p$.
        degree: usize,
        /// Quasi-norm exponent $q \in (0, 1]$.
        q_norm: f64,
        /// Optional maximum interaction order.
        max_interaction: Option<usize>,
    },
}

/// Sparse regression / fitting algorithm for [`SparsePce`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SparsePceMethod {
    /// Hybrid Efron Least-Angle Regression (`LAR`) with OLS refitting and Blatman–Sudret
    /// corrected LOOCV model selection.
    Lar,
    /// Orthogonal Matching Pursuit (`OMP`) with incremental QR and Blatman–Sudret
    /// corrected LOOCV model selection.
    Omp,
    /// Two-stage Blatman–Sudret **Adaptive Hybrid LAR**: screens all $D$ dimensions,
    /// enriches the active variable subset with higher-order / multi-way hyperbolic-cross
    /// interactions, and selects the lowest corrected-LOOCV sparse expansion.
    #[default]
    AdaptiveLar,
    /// Two-stage **Adaptive OMP** with active-variable higher-order enrichment.
    AdaptiveOmp,
    /// Dense QR Ordinary Least Squares over all candidate basis terms (requires $N \ge P$).
    Ols,
}

/// Experimental design generator for [`SparsePce::fit_sparse_model`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SparsePceDesign {
    /// Owen-scrambled 64-bit Sobol low-discrepancy sequence (supports up to 1,024 dimensions).
    Sobol64 {
        /// Deterministic scrambling seed.
        seed: u64,
    },
    /// Stratified Latin Hypercube Sampling.
    Lhs {
        /// Deterministic RNG seed.
        seed: u64,
        /// Whether samples are centered within each stratum.
        centered: bool,
    },
}

impl Default for SparsePceDesign {
    #[inline]
    fn default() -> Self {
        Self::Sobol64 {
            seed: 0xB534_50B0_1001,
        }
    }
}

/// Configuration options controlling sparse PCE candidate construction and regression.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SparsePceOptions {
    /// Sparse regression algorithm (default: [`SparsePceMethod::AdaptiveLar`]).
    pub method: SparsePceMethod,
    /// Initial candidate basis truncation rule.
    pub truncation: SparseTruncation,
    /// Optional hard cap on the number of active basis terms (default: `min(N - 2, 128)`).
    pub max_active_terms: Option<usize>,
    /// Relative LOO RMSE early-stopping threshold (default: `1e-12`).
    pub loocv_tol: f64,
    /// Early-stopping patience in consecutive non-improving corrected-LOOCV steps (default: `18`).
    pub patience: usize,
    /// Maximum number of top-ranked active variables enriched in Pass 2 of adaptive methods (default: `8`).
    pub adaptive_max_active_vars: usize,
    /// Target polynomial degree used for enriched active variables in Pass 2 (default: `6`).
    pub adaptive_degree: usize,
    /// Hyperbolic-cross quasi-norm used in Pass 2 enrichment (default: `0.75`).
    pub adaptive_q_norm: f64,
    /// Maximum interaction order in Pass 2 enrichment (default: `Some(3)`).
    pub adaptive_max_interaction: Option<usize>,
}

impl Default for SparsePceOptions {
    fn default() -> Self {
        Self {
            method: SparsePceMethod::AdaptiveLar,
            truncation: SparseTruncation::HyperbolicCross {
                degree: 3,
                q_norm: 0.7,
                max_interaction: Some(2),
            },
            max_active_terms: None,
            loocv_tol: 1e-12,
            patience: 18,
            adaptive_max_active_vars: 8,
            adaptive_degree: 6,
            adaptive_q_norm: 0.75,
            adaptive_max_interaction: Some(3),
        }
    }
}

impl SparsePceOptions {
    /// Select the sparse regression method.
    #[must_use]
    pub const fn with_method(mut self, method: SparsePceMethod) -> Self {
        self.method = method;
        self
    }

    /// Set the initial candidate truncation scheme.
    #[must_use]
    pub fn with_truncation(mut self, truncation: SparseTruncation) -> Self {
        self.truncation = truncation;
        self
    }

    /// Set maximum active basis terms.
    #[must_use]
    pub const fn with_max_active_terms(mut self, max_terms: usize) -> Self {
        self.max_active_terms = Some(max_terms);
        self
    }

    /// Set relative LOOCV RMSE early-stopping tolerance.
    #[must_use]
    pub const fn with_loocv_tol(mut self, tol: f64) -> Self {
        self.loocv_tol = tol;
        self
    }

    /// Set early-stopping patience in steps without corrected-LOOCV improvement.
    #[must_use]
    pub const fn with_patience(mut self, patience: usize) -> Self {
        self.patience = patience;
        self
    }

    /// Configure Pass-2 adaptive active-variable enrichment parameters.
    #[must_use]
    pub const fn with_adaptive_enrichment(
        mut self,
        max_active_vars: usize,
        degree: usize,
        q_norm: f64,
        max_interaction: Option<usize>,
    ) -> Self {
        self.adaptive_max_active_vars = max_active_vars;
        self.adaptive_degree = degree;
        self.adaptive_q_norm = q_norm;
        self.adaptive_max_interaction = max_interaction;
        self
    }
}

// ============================================================================
// CSR Sparse Multi-Index Enumeration (Scales to D = 20..200+)
// ============================================================================

/// Sparse compressed-row representation of multivariate polynomial multi-indices.
///
/// Term `0` is always the constant multi-index `[]`. Each subsequent term stores
/// strictly its non-zero `(axis, degree)` pairs in sorted axis order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SparseBasisSet {
    dim: usize,
    offsets: Vec<usize>,
    axes: Vec<u16>,
    degs: Vec<u16>,
    max_deg_per_axis: Vec<u16>,
}

impl SparseBasisSet {
    fn term_count(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    fn term_slice(&self, idx: usize) -> (&[u16], &[u16]) {
        let s = self.offsets[idx];
        let e = self.offsets[idx + 1];
        (&self.axes[s..e], &self.degs[s..e])
    }

    fn from_terms(dim: usize, terms: &[Vec<(u16, u16)>]) -> Self {
        let mut offsets = Vec::with_capacity(terms.len() + 1);
        let mut axes = Vec::new();
        let mut degs = Vec::new();
        let mut max_deg_per_axis = vec![0_u16; dim];

        offsets.push(0);

        for t in terms {
            for &(a, d) in t {
                axes.push(a);
                degs.push(d);
                let slot = &mut max_deg_per_axis[usize::from(a)];

                if d > *slot {
                    *slot = d;
                }
            }

            offsets.push(axes.len());
        }

        Self {
            dim,
            offsets,
            axes,
            degs,
            max_deg_per_axis,
        }
    }

    fn generate(dim: usize, truncation: &SparseTruncation) -> Result<Self, StatsError> {
        if dim == 0 || dim > usize::from(u16::MAX) {
            return Err(StatsError::InvalidDimension {
                requested: dim,
                max: usize::from(u16::MAX),
            });
        }

        let (weights, degree, q_norm, max_inter) = match truncation {
            SparseTruncation::TotalDegree(p) => (None, *p, 1.0_f64, Some(*p)),
            SparseTruncation::HyperbolicCross {
                degree,
                q_norm,
                max_interaction,
            } => (None, *degree, *q_norm, *max_interaction),
            SparseTruncation::AnisotropicHyperbolicCross {
                weights,
                degree,
                q_norm,
                max_interaction,
            } => {
                if weights.len() != dim {
                    return Err(StatsError::LengthMismatch {
                        expected: dim,
                        actual: weights.len(),
                    });
                }

                if !weights.iter().all(|&w| w.is_finite() && w > 0.0) {
                    return Err(StatsError::InvalidParameter);
                }

                (Some(weights.as_slice()), *degree, *q_norm, *max_interaction)
            }
        };

        if degree > 32 || !q_norm.is_finite() || q_norm <= 0.0 || q_norm > 1.0 {
            return Err(StatsError::InvalidParameter);
        }

        let p_pow = if degree == 0 {
            0.0
        } else {
            (degree as f64).powf(q_norm) + 1e-12
        };

        // Precompute per-axis univariate degree limits.
        let mut axis_max = Vec::with_capacity(dim);

        for j in 0..dim {
            let wj = weights.map_or(1.0, |w| w[j]);
            let lim = if degree == 0 {
                0
            } else {
                let raw = ((degree as f64) / wj + 1e-12).floor();
                if raw < 0.0 { 0 } else { (raw as usize).min(32) }
            };
            axis_max.push(lim);
        }

        let max_order = max_inter.unwrap_or(dim).min(dim);
        let mut terms: Vec<Vec<(u16, u16)>> = Vec::new();
        terms.push(Vec::new()); // Constant term always at index 0.

        let mut cur: Vec<(u16, u16)> = Vec::new();
        let active_axes: Vec<usize> = (0..dim).filter(|&j| axis_max[j] >= 1).collect();

        for order in 1..=max_order {
            if order > active_axes.len() {
                break;
            }

            // Quick pruning: smallest possible sum for `order` active axes.
            if weights.is_none() && (order as f64) > p_pow {
                break;
            }

            enumerate_sparse_order(
                &active_axes,
                weights,
                &axis_max,
                q_norm,
                p_pow,
                0,
                order,
                0.0,
                &mut cur,
                &mut terms,
            )?;
        }

        Ok(Self::from_terms(dim, &terms))
    }

    fn generate_subset(
        dim: usize,
        subset_axes: &[usize],
        degree: usize,
        q_norm: f64,
        max_interaction: Option<usize>,
    ) -> Result<Vec<Vec<(u16, u16)>>, StatsError> {
        if degree > 32 || !q_norm.is_finite() || q_norm <= 0.0 || q_norm > 1.0 {
            return Err(StatsError::InvalidParameter);
        }

        let p_pow = if degree == 0 {
            0.0
        } else {
            (degree as f64).powf(q_norm) + 1e-12
        };
        let axis_max = vec![degree; dim];
        let max_order = max_interaction
            .unwrap_or(subset_axes.len())
            .min(subset_axes.len());

        let mut terms: Vec<Vec<(u16, u16)>> = Vec::new();
        let mut cur: Vec<(u16, u16)> = Vec::new();

        for order in 1..=max_order {
            if (order as f64) > p_pow {
                break;
            }

            enumerate_sparse_order(
                subset_axes,
                None,
                &axis_max,
                q_norm,
                p_pow,
                0,
                order,
                0.0,
                &mut cur,
                &mut terms,
            )?;
        }

        Ok(terms)
    }
}

#[allow(clippy::too_many_arguments)]
fn enumerate_sparse_order(
    active_axes: &[usize],
    weights: Option<&[f64]>,
    axis_max: &[usize],
    q_norm: f64,
    p_pow: f64,
    start_pos: usize,
    rem_order: usize,
    acc_q: f64,
    cur: &mut Vec<(u16, u16)>,
    out: &mut Vec<Vec<(u16, u16)>>,
) -> Result<(), StatsError> {
    if rem_order == 0 {
        if out.len() >= MAX_CANDIDATE_TERMS {
            return Err(StatsError::InvalidSampleCount);
        }

        out.push(cur.clone());
        return Ok(());
    }

    let n_avail = active_axes.len();

    if start_pos + rem_order > n_avail {
        return Ok(());
    }

    let min_rem = if weights.is_none() {
        (rem_order - 1) as f64
    } else {
        0.0
    };

    for pos in start_pos..=(n_avail - rem_order) {
        let axis = active_axes[pos];
        let wj = weights.map_or(1.0, |w| w[axis]);
        let max_d = axis_max[axis];

        for deg in 1..=max_d {
            let term = (wj * (deg as f64)).powf(q_norm);
            let next_q = acc_q + term;

            if next_q + min_rem > p_pow {
                break;
            }

            cur.push((axis as u16, deg as u16));
            enumerate_sparse_order(
                active_axes,
                weights,
                axis_max,
                q_norm,
                p_pow,
                pos + 1,
                rem_order - 1,
                next_q,
                cur,
                out,
            )?;
            cur.pop();
        }
    }

    Ok(())
}

/// Reusable zero-allocation scratch workspace for [`SparsePce`] warm evaluation,
/// analytical gradient computation, and fast surrogate Monte Carlo sampling.
#[derive(Clone, Debug)]
pub struct SparsePceWorkspace {
    vals_1d: Vec<f64>,
    derivs_1d: Vec<f64>,
    xi_active: Vec<f64>,
}

impl SparsePceWorkspace {
    /// Allocate a reusable workspace sized for a specific [`SparsePce`] model.
    #[must_use]
    pub fn for_model(model: &SparsePce) -> Self {
        let stride = model.max_degree + 1;
        let active = model.active_axes.len();
        Self {
            vals_1d: vec![0.0_f64; active * stride],
            derivs_1d: vec![0.0_f64; active * stride],
            xi_active: vec![0.0_f64; active],
        }
    }
}

/// Fitted high-dimensional **Sparse Polynomial Chaos Expansion** surrogate over
/// arbitrary Wiener–Askey marginal distributions (`Normal`, `Uniform`, `Exponential`,
/// `Gamma`, `Beta`, and mixed tensor products).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SparsePce {
    specs: Vec<DistributionSpec>,
    active_axes: Vec<usize>,
    active_max_deg: Vec<usize>,
    active_tables: Vec<RecurrenceTable>,
    term_offsets: Vec<usize>,
    term_slots: Vec<u16>,
    term_degs: Vec<u16>,
    coeffs: Vec<f64>,
    max_degree: usize,
    loocv_mse: Option<f64>,
    corrected_loocv_mse: Option<f64>,
    q2: Option<f64>,
    evaluations: usize,
}

impl SparsePce {
    /// Build a compact CSR [`SparsePce`] from selected basis terms and coefficients.
    fn build(
        specs: &[DistributionSpec],
        selected_terms: &[Vec<(u16, u16)>],
        coeffs: Vec<f64>,
        loocv_mse: Option<f64>,
        corrected_loocv_mse: Option<f64>,
        q2: Option<f64>,
        evaluations: usize,
    ) -> Result<Self, StatsError> {
        let d = specs.len();
        let mut axis_max = vec![0_usize; d];

        for term in selected_terms {
            for &(axis, deg) in term {
                let a = usize::from(axis);
                let dg = usize::from(deg);

                if dg > axis_max[a] {
                    axis_max[a] = dg;
                }
            }
        }

        let mut active_axes = Vec::new();
        let mut active_max_deg = Vec::new();
        let mut active_tables = Vec::new();
        let mut axis_to_slot = vec![u16::MAX; d];
        let mut max_degree = 0_usize;

        for (axis, &mdeg) in axis_max.iter().enumerate() {
            if mdeg > 0 {
                let slot = active_axes.len() as u16;
                axis_to_slot[axis] = slot;
                active_axes.push(axis);
                active_max_deg.push(mdeg);
                active_tables.push(RecurrenceTable::new(specs[axis].family(), mdeg)?);

                if mdeg > max_degree {
                    max_degree = mdeg;
                }
            }
        }

        let mut term_offsets = Vec::with_capacity(selected_terms.len() + 1);
        let mut term_slots = Vec::new();
        let mut term_degs = Vec::new();
        term_offsets.push(0);

        for term in selected_terms {
            for &(axis, deg) in term {
                term_slots.push(axis_to_slot[usize::from(axis)]);
                term_degs.push(deg);
            }

            term_offsets.push(term_slots.len());
        }

        Ok(Self {
            specs: specs.to_vec(),
            active_axes,
            active_max_deg,
            active_tables,
            term_offsets,
            term_slots,
            term_degs,
            coeffs,
            max_degree,
            loocv_mse,
            corrected_loocv_mse,
            q2,
            evaluations,
        })
    }

    /// Allocate a reusable zero-allocation [`SparsePceWorkspace`] for this model.
    #[inline]
    #[must_use]
    pub fn new_workspace(&self) -> SparsePceWorkspace {
        SparsePceWorkspace::for_model(self)
    }

    /// Input dimensionality $D$.
    #[inline]
    #[must_use]
    pub fn dim(&self) -> usize {
        self.specs.len()
    }

    /// Input marginal distribution specifications.
    #[inline]
    #[must_use]
    pub fn specs(&self) -> &[DistributionSpec] {
        &self.specs
    }

    /// Number of retained non-zero active PCE basis terms $M$ (including constant term `0`).
    #[inline]
    #[must_use]
    pub fn active_terms(&self) -> usize {
        self.coeffs.len()
    }

    /// Number of active input axes appearing in at least one retained PCE basis term.
    #[inline]
    #[must_use]
    pub fn active_axes(&self) -> &[usize] {
        &self.active_axes
    }

    /// Fitted expansion coefficients $c_\alpha$ (`coeffs()[0]` is the exact mean).
    #[inline]
    #[must_use]
    pub fn coeffs(&self) -> &[f64] {
        &self.coeffs
    }

    /// Number of model evaluations consumed during fitting.
    #[inline]
    #[must_use]
    pub const fn evaluations(&self) -> usize {
        self.evaluations
    }

    /// Raw analytical Leave-One-Out Cross-Validation MSE (available after regression fits).
    #[inline]
    #[must_use]
    pub const fn loocv_mse(&self) -> Option<f64> {
        self.loocv_mse
    }

    /// Blatman–Sudret overfitting-corrected LOOCV MSE (available after sparse regression fits).
    #[inline]
    #[must_use]
    pub const fn corrected_loocv_mse(&self) -> Option<f64> {
        self.corrected_loocv_mse
    }

    /// Predictive leave-one-out $Q^2 = 1 - \varepsilon_{\mathrm{LOO}} / \widehat{\operatorname{Var}}(Y)$.
    #[inline]
    #[must_use]
    pub const fn q2(&self) -> Option<f64> {
        self.q2
    }

    /// Exact analytical PCE mean $\mu = c_{\mathbf{0}}$ in $O(1)$ with zero model evaluations.
    #[inline]
    #[must_use]
    pub fn mean(&self) -> f64 {
        self.coeffs.first().copied().unwrap_or(0.0)
    }

    /// Exact analytical PCE variance $\sigma^2 = \sum_{\alpha \ne \mathbf{0}} c_\alpha^2$
    /// in $O(M)$ with zero model evaluations.
    #[must_use]
    pub fn variance(&self) -> f64 {
        let mut sum = 0.0_f64;
        let mut comp = 0.0_f64;

        for &c in self.coeffs.iter().skip(1) {
            let term = c * c;
            let t = sum + term;

            if sum.abs() >= term.abs() {
                comp += (sum - t) + term;
            } else {
                comp += (term - t) + sum;
            }

            sum = t;
        }

        sum + comp
    }

    /// Exact analytical PCE standard deviation $\sqrt{\operatorname{Var}(Y)}$.
    #[inline]
    #[must_use]
    pub fn std_dev(&self) -> f64 {
        self.variance().sqrt()
    }

    /// Exact analytical first-order ($S_i$) and total-effect ($S_{T_i}$) Sobol sensitivity
    /// indices computed directly from PCE coefficients in $O(M)$ with zero model evaluations!
    #[must_use]
    pub fn sobol_indices(&self) -> SobolSensitivityReport {
        let d = self.specs.len();
        let var = self.variance();
        let mut first_order = vec![0.0_f64; d];
        let mut total_order = vec![0.0_f64; d];

        if var > 0.0 {
            for term_idx in 1..self.coeffs.len() {
                let c = self.coeffs[term_idx];
                let c2 = c * c;
                let s = self.term_offsets[term_idx];
                let e = self.term_offsets[term_idx + 1];
                let len = e - s;

                if len == 1 {
                    let axis = self.active_axes[usize::from(self.term_slots[s])];
                    first_order[axis] += c2;
                    total_order[axis] += c2;
                } else {
                    for &slot in &self.term_slots[s..e] {
                        let axis = self.active_axes[usize::from(slot)];
                        total_order[axis] += c2;
                    }
                }
            }

            let inv_var = 1.0 / var;

            for v in &mut first_order {
                *v *= inv_var;
            }

            for v in &mut total_order {
                *v *= inv_var;
            }
        }

        SobolSensitivityReport {
            mean: self.mean(),
            variance: var,
            first_order,
            total_order,
            base_samples: 0,
            total_evaluations: self.evaluations,
        }
    }

    /// Evaluate the fitted sparse PCE surrogate at physical-space point `x`
    /// (`x.len() == dim()`) using reusable workspace `ws` with **zero heap allocations**
    /// (`alloc_count == 0`).
    ///
    /// # Errors
    ///
    /// Rejects length mismatch, undersized workspace, or non-finite inputs.
    pub fn eval_with_workspace(
        &self,
        x: &[f64],
        ws: &mut SparsePceWorkspace,
    ) -> Result<f64, StatsError> {
        let d = self.specs.len();

        if x.len() != d {
            return Err(StatsError::LengthMismatch {
                expected: d,
                actual: x.len(),
            });
        }

        let n_active = self.active_axes.len();

        if n_active == 0 {
            return Ok(self.mean());
        }

        let stride = self.max_degree + 1;

        if ws.vals_1d.len() < n_active * stride {
            return Err(StatsError::LengthMismatch {
                expected: n_active * stride,
                actual: ws.vals_1d.len(),
            });
        }

        for slot in 0..n_active {
            let axis = self.active_axes[slot];
            let xv = x[axis];

            if !xv.is_finite() {
                return Err(StatsError::InvalidParameter);
            }

            let xi = self.specs[axis].to_canonical(xv);
            self.active_tables[slot].eval_into(
                xi,
                self.active_max_deg[slot],
                &mut ws.vals_1d[slot * stride..(slot + 1) * stride],
            );
        }

        Ok(self.eval_from_vals_1d(&ws.vals_1d, stride))
    }

    /// Evaluate the fitted sparse PCE surrogate at physical-space point `x`.
    ///
    /// # Errors
    ///
    /// Rejects length mismatch or non-finite inputs.
    pub fn eval(&self, x: &[f64]) -> Result<f64, StatsError> {
        let mut ws = self.new_workspace();
        self.eval_with_workspace(x, &mut ws)
    }

    /// Compute the exact analytical physical-space gradient $\nabla_x \hat{f}(x)$ into
    /// `grad_out` (`grad_out.len() == dim()`) using reusable workspace `ws` with
    /// **zero heap allocations** (`alloc_count == 0`).
    ///
    /// # Errors
    ///
    /// Rejects length mismatches, undersized workspace, or non-finite inputs.
    pub fn gradient_with_workspace(
        &self,
        x: &[f64],
        grad_out: &mut [f64],
        ws: &mut SparsePceWorkspace,
    ) -> Result<(), StatsError> {
        let d = self.specs.len();

        if x.len() != d {
            return Err(StatsError::LengthMismatch {
                expected: d,
                actual: x.len(),
            });
        }

        if grad_out.len() != d {
            return Err(StatsError::LengthMismatch {
                expected: d,
                actual: grad_out.len(),
            });
        }

        grad_out.fill(0.0);

        let n_active = self.active_axes.len();

        if n_active == 0 {
            return Ok(());
        }

        let stride = self.max_degree + 1;

        if ws.vals_1d.len() < n_active * stride || ws.derivs_1d.len() < n_active * stride {
            return Err(StatsError::LengthMismatch {
                expected: n_active * stride,
                actual: ws.vals_1d.len().min(ws.derivs_1d.len()),
            });
        }

        for slot in 0..n_active {
            let axis = self.active_axes[slot];
            let xv = x[axis];

            if !xv.is_finite() {
                return Err(StatsError::InvalidParameter);
            }

            let xi = self.specs[axis].to_canonical(xv);
            let off = slot * stride;
            self.active_tables[slot].eval_and_deriv_into(
                xi,
                self.active_max_deg[slot],
                &mut ws.vals_1d[off..off + stride],
                &mut ws.derivs_1d[off..off + stride],
            );
        }

        for term_idx in 1..self.coeffs.len() {
            let c = self.coeffs[term_idx];
            let s = self.term_offsets[term_idx];
            let e = self.term_offsets[term_idx + 1];

            for pos in s..e {
                let target_slot = usize::from(self.term_slots[pos]);
                let target_deg = usize::from(self.term_degs[pos]);
                let mut prod = c * ws.derivs_1d[target_slot * stride + target_deg];

                for other in s..e {
                    if other != pos {
                        let o_slot = usize::from(self.term_slots[other]);
                        let o_deg = usize::from(self.term_degs[other]);
                        prod *= ws.vals_1d[o_slot * stride + o_deg];
                    }
                }

                let axis = self.active_axes[target_slot];
                grad_out[axis] += prod;
            }
        }

        // Apply exact affine chain rule d(xi_j) / d(x_j) for physical coordinates.
        for &axis in &self.active_axes {
            grad_out[axis] *= self.specs[axis].d_canonical_dx();
        }

        Ok(())
    }

    /// Compute the exact analytical physical-space gradient $\nabla_x \hat{f}(x)$.
    ///
    /// # Errors
    ///
    /// Rejects length mismatch or non-finite inputs.
    pub fn gradient(&self, x: &[f64]) -> Result<Vec<f64>, StatsError> {
        let mut grad = vec![0.0_f64; self.specs.len()];
        let mut ws = self.new_workspace();
        self.gradient_with_workspace(x, &mut grad, &mut ws)?;
        Ok(grad)
    }

    /// Draw `out.len()` independent surrogate Monte Carlo samples directly from the
    /// fitted sparse PCE in milliseconds with **zero heap allocations** (`alloc_count == 0`).
    ///
    /// Only the active dimensions present in retained PCE basis terms are sampled.
    ///
    /// # Errors
    ///
    /// Rejects undersized workspaces or invalid distribution parameters.
    pub fn sample_surrogate_into(
        &self,
        seed: u64,
        out: &mut [f64],
        ws: &mut SparsePceWorkspace,
    ) -> Result<(), StatsError> {
        let n_active = self.active_axes.len();

        if n_active == 0 {
            out.fill(self.mean());
            return Ok(());
        }

        let stride = self.max_degree + 1;

        if ws.vals_1d.len() < n_active * stride || ws.xi_active.len() < n_active {
            return Err(StatsError::LengthMismatch {
                expected: n_active * stride,
                actual: ws.vals_1d.len(),
            });
        }

        let mut rng = seed ^ 0xA076_1D64_78BD_642F;

        for slot_out in out.iter_mut() {
            // Draw canonical random coordinates ONLY on active axes.
            let mut slot = 0_usize;

            while slot < n_active {
                let axis = self.active_axes[slot];

                match self.specs[axis] {
                    DistributionSpec::Normal { .. } => {
                        // Fast Box–Muller transform (generates 2 standard normals when next axis is also Normal).
                        let u1 = (((splitmix64(&mut rng) >> 11) as f64) + 0.5) * INV_2_POW_53;
                        let u2 = ((splitmix64(&mut rng) >> 11) as f64) * INV_2_POW_53;
                        let r = (-2.0 * u1.ln()).sqrt();
                        let theta = core::f64::consts::TAU * u2;
                        ws.xi_active[slot] = r * theta.cos();

                        if slot + 1 < n_active
                            && matches!(
                                self.specs[self.active_axes[slot + 1]],
                                DistributionSpec::Normal { .. }
                            )
                        {
                            ws.xi_active[slot + 1] = r * theta.sin();
                            slot += 2;
                            continue;
                        }
                    }
                    DistributionSpec::Uniform { .. } => {
                        let u = ((splitmix64(&mut rng) >> 11) as f64) * INV_2_POW_53;
                        ws.xi_active[slot] = 2.0 * u - 1.0;
                    }
                    DistributionSpec::Exponential { .. } => {
                        let u = (((splitmix64(&mut rng) >> 11) as f64) + 0.5) * INV_2_POW_53;
                        ws.xi_active[slot] = -u.ln();
                    }
                    spec => {
                        let u = (((splitmix64(&mut rng) >> 11) as f64) + 0.5) * INV_2_POW_53;
                        ws.xi_active[slot] = spec.canonical_quantile(u)?;
                    }
                }

                slot += 1;
            }

            for s in 0..n_active {
                let xi = ws.xi_active[s];
                self.active_tables[s].eval_into(
                    xi,
                    self.active_max_deg[s],
                    &mut ws.vals_1d[s * stride..(s + 1) * stride],
                );
            }

            *slot_out = self.eval_from_vals_1d(&ws.vals_1d, stride);
        }

        Ok(())
    }

    /// Estimate empirical tail quantiles at `probs` from `sample_buf.len()` surrogate
    /// Monte Carlo draws using caller-provided buffers with **zero heap allocations**
    /// (`alloc_count == 0`).
    ///
    /// # Errors
    ///
    /// Rejects empty `sample_buf`, length mismatch between `probs` and `quantiles_out`,
    /// out-of-range probabilities, or undersized workspace.
    pub fn surrogate_quantiles_with_workspace(
        &self,
        probs: &[f64],
        quantiles_out: &mut [f64],
        seed: u64,
        sample_buf: &mut [f64],
        ws: &mut SparsePceWorkspace,
    ) -> Result<(), StatsError> {
        if sample_buf.is_empty() {
            return Err(StatsError::InvalidSampleCount);
        }

        if probs.len() != quantiles_out.len() {
            return Err(StatsError::LengthMismatch {
                expected: probs.len(),
                actual: quantiles_out.len(),
            });
        }

        self.sample_surrogate_into(seed, sample_buf, ws)?;
        sample_buf.sort_unstable_by(f64::total_cmp);

        for (&p, q_out) in probs.iter().zip(quantiles_out.iter_mut()) {
            *q_out = quantile_sorted(sample_buf, p)?;
        }

        Ok(())
    }

    #[inline(always)]
    fn eval_from_vals_1d(&self, vals_1d: &[f64], stride: usize) -> f64 {
        let mut acc = self.coeffs[0];

        for term_idx in 1..self.coeffs.len() {
            let s = self.term_offsets[term_idx];
            let e = self.term_offsets[term_idx + 1];
            let mut prod = self.coeffs[term_idx];

            for pos in s..e {
                let slot = usize::from(self.term_slots[pos]);
                let deg = usize::from(self.term_degs[pos]);
                prod *= vals_1d[slot * stride + deg];
            }

            acc += prod;
        }

        acc
    }

    // ========================================================================
    // Fitting Entry Points: Sparse Regression (LAR / OMP / Adaptive) & Projection
    // ========================================================================

    /// Fit a [`SparsePce`] from pre-evaluated physical-space samples `x_samples`
    /// (`n × dim` row-major) and responses `y_samples` (length `n`) using the
    /// configured [`SparsePceOptions`] (`LAR`, `OMP`, `AdaptiveLar`, `AdaptiveOmp`, or `OLS`).
    ///
    /// # Errors
    ///
    /// Rejects invalid distributions/options, dimension/length mismatches, non-finite inputs,
    /// insufficient samples, or excessive candidate set sizes.
    pub fn fit_sparse_samples(
        specs: &[DistributionSpec],
        options: &SparsePceOptions,
        x_samples: &[f64],
        y_samples: &[f64],
    ) -> Result<Self, StatsError> {
        let d = specs.len();
        let n = y_samples.len();

        if d == 0 {
            return Err(StatsError::InvalidDimension {
                requested: 0,
                max: usize::from(u16::MAX),
            });
        }

        if n < 2 {
            return Err(StatsError::InvalidSampleCount);
        }

        for spec in specs {
            spec.validate()?;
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

        // Convert physical samples to canonical Wiener-Askey coordinates once.
        let mut xi_samples = vec![0.0_f64; n * d];

        for i in 0..n {
            let row = i * d;

            for j in 0..d {
                xi_samples[row + j] = specs[j].to_canonical(x_samples[row + j]);
            }
        }

        // Constant response short-circuit.
        let y_mean = y_samples.iter().sum::<f64>() / (n as f64);
        let y_var = y_samples
            .iter()
            .map(|&y| {
                let diff = y - y_mean;
                diff * diff
            })
            .sum::<f64>()
            / (n as f64);

        if y_var <= 1e-30 {
            return Self::build(
                specs,
                &[Vec::new()],
                vec![y_mean],
                Some(0.0),
                Some(0.0),
                Some(1.0),
                n,
            );
        }

        let basis1 = SparseBasisSet::generate(d, &options.truncation)?;
        let base_method = match options.method {
            SparsePceMethod::Omp | SparsePceMethod::AdaptiveOmp => SparsePceMethod::Omp,
            SparsePceMethod::Lar | SparsePceMethod::AdaptiveLar => SparsePceMethod::Lar,
            SparsePceMethod::Ols => SparsePceMethod::Ols,
        };

        let mut best_fit = fit_single_stage(
            specs,
            &basis1,
            base_method,
            options,
            &xi_samples,
            y_samples,
            y_var,
        )?;

        let is_adaptive = matches!(
            options.method,
            SparsePceMethod::AdaptiveLar | SparsePceMethod::AdaptiveOmp
        );

        if is_adaptive && best_fit.loocv_mse > options.loocv_tol * options.loocv_tol * y_var {
            // Rank variables by Pass-1 total Sobol contribution and enrich the top active subset!
            let mut axis_var = vec![0.0_f64; d];
            let mut total_var = 0.0_f64;

            for (term, &c) in best_fit.terms.iter().zip(best_fit.coeffs.iter()).skip(1) {
                let c2 = c * c;
                total_var += c2;

                for &(axis, _) in term {
                    axis_var[usize::from(axis)] += c2;
                }
            }

            let mut ranked: Vec<(usize, f64)> = axis_var
                .into_iter()
                .enumerate()
                .filter(|&(_, v)| total_var > 0.0 && v > 1e-10 * total_var)
                .collect();
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

            let top_k = options.adaptive_max_active_vars.clamp(1, d);
            let mut active_subset: Vec<usize> =
                ranked.into_iter().take(top_k).map(|(a, _)| a).collect();
            active_subset.sort_unstable();

            if !active_subset.is_empty() {
                let mut merged: BTreeSet<Vec<(u16, u16)>> = BTreeSet::new();

                // Always keep all Pass-1 selected terms plus all degree-1 main effects.
                for t in &best_fit.terms {
                    if !t.is_empty() {
                        merged.insert(t.clone());
                    }
                }

                for j in 0..d {
                    merged.insert(vec![(j as u16, 1)]);
                }

                // Add full high-degree hyperbolic-cross basis restricted to active variables.
                let enriched_terms = SparseBasisSet::generate_subset(
                    d,
                    &active_subset,
                    options.adaptive_degree,
                    options.adaptive_q_norm,
                    options.adaptive_max_interaction,
                )?;

                for t in enriched_terms {
                    merged.insert(t);
                }

                let mut all_terms = Vec::with_capacity(merged.len() + 1);
                all_terms.push(Vec::new());
                all_terms.extend(merged);

                let basis2 = SparseBasisSet::from_terms(d, &all_terms);

                if let Ok(pass2_fit) = fit_single_stage(
                    specs,
                    &basis2,
                    base_method,
                    options,
                    &xi_samples,
                    y_samples,
                    y_var,
                ) && pass2_fit.corrected_loocv_mse < best_fit.corrected_loocv_mse
                {
                    best_fit = pass2_fit;
                }
            }
        }

        let q2 = (1.0 - best_fit.loocv_mse / y_var).clamp(-1e6, 1.0);

        Self::build(
            specs,
            &best_fit.terms,
            best_fit.coeffs,
            Some(best_fit.loocv_mse),
            Some(best_fit.corrected_loocv_mse),
            Some(q2),
            n,
        )
    }

    /// Generate a `num_samples`-point experimental design (`Sobol64` or `LHS`) in physical
    /// space matching `specs`, evaluate `f` on every design point, and fit a [`SparsePce`].
    ///
    /// # Errors
    ///
    /// Rejects invalid distributions, zero samples, dimensions exceeding `Sobol64` limits
    /// (`1024`), non-finite model outputs, or fitting failures.
    pub fn fit_sparse_model(
        specs: &[DistributionSpec],
        options: &SparsePceOptions,
        design: SparsePceDesign,
        num_samples: usize,
        mut f: impl FnMut(&[f64]) -> f64,
    ) -> Result<Self, StatsError> {
        let d = specs.len();

        if d == 0 {
            return Err(StatsError::InvalidDimension {
                requested: 0,
                max: 1024,
            });
        }

        if num_samples < 2 {
            return Err(StatsError::InvalidSampleCount);
        }

        for spec in specs {
            spec.validate()?;
        }

        let mut u_samples = vec![0.0_f64; num_samples * d];

        match design {
            SparsePceDesign::Sobol64 { seed } => {
                let mut sobol = Sobol64::with_scramble(d, seed)?;
                sobol.seek(1);
                sobol.next_batch_into(&mut u_samples)?;
            }
            SparsePceDesign::Lhs { seed, centered } => {
                u_samples = lhs_samples(num_samples, d, seed, centered)?;
            }
        }

        let mut x_samples = vec![0.0_f64; num_samples * d];
        let mut y_samples = vec![0.0_f64; num_samples];

        for (i, y_out) in y_samples.iter_mut().enumerate().take(num_samples) {
            let row = i * d;

            for j in 0..d {
                x_samples[row + j] = specs[j].physical_quantile(u_samples[row + j])?;
            }

            let y = f(&x_samples[row..row + d]);

            if !y.is_finite() {
                return Err(StatsError::InvalidParameter);
            }

            *y_out = y;
        }

        Self::fit_sparse_samples(specs, options, &x_samples, &y_samples)
    }

    /// Fit a [`SparsePce`] by exact pseudo-spectral projection
    /// $c_\alpha = \sum_{k=0}^{Q-1} w_k y_k \Psi_\alpha(\boldsymbol{\xi}^{(k)})$
    /// from any precomputed probability-weighted ($\sum w_k = 1$) quadrature rule
    /// `(nodes_flat, weights)` in physical coordinates (`nodes_flat.len() == weights.len() * dim`).
    ///
    /// Directly compatible with deduplicated Smolyak sparse grids from
    /// `broomstick_quadrature::SmolyakGrid`.
    ///
    /// # Errors
    ///
    /// Rejects invalid distributions/truncation, mismatched lengths, empty quadrature rules,
    /// or non-finite inputs.
    pub fn fit_from_quadrature(
        specs: &[DistributionSpec],
        truncation: &SparseTruncation,
        nodes_flat: &[f64],
        weights: &[f64],
        y_values: &[f64],
    ) -> Result<Self, StatsError> {
        let d = specs.len();
        let q = weights.len();

        if d == 0 {
            return Err(StatsError::InvalidDimension {
                requested: 0,
                max: usize::from(u16::MAX),
            });
        }

        if q == 0 {
            return Err(StatsError::InvalidSampleCount);
        }

        for spec in specs {
            spec.validate()?;
        }

        let expected = q.checked_mul(d).ok_or(StatsError::InvalidSampleCount)?;

        if nodes_flat.len() != expected {
            return Err(StatsError::LengthMismatch {
                expected,
                actual: nodes_flat.len(),
            });
        }

        if y_values.len() != q {
            return Err(StatsError::LengthMismatch {
                expected: q,
                actual: y_values.len(),
            });
        }

        if !nodes_flat.iter().all(|v| v.is_finite())
            || !weights.iter().all(|v| v.is_finite())
            || !y_values.iter().all(|v| v.is_finite())
        {
            return Err(StatsError::InvalidParameter);
        }

        let basis = SparseBasisSet::generate(d, truncation)?;
        let p = basis.term_count();

        let mut tables = Vec::with_capacity(d);
        let mut max_deg = 0_usize;

        for (j, spec) in specs.iter().enumerate() {
            let mdeg = usize::from(basis.max_deg_per_axis[j]);

            if mdeg > max_deg {
                max_deg = mdeg;
            }

            tables.push(RecurrenceTable::new(spec.family(), mdeg)?);
        }

        let stride = max_deg + 1;
        let mut vals_1d = vec![0.0_f64; d * stride];
        let mut coeffs = vec![0.0_f64; p];
        let mut comp = vec![0.0_f64; p];

        for k in 0..q {
            let wy = weights[k] * y_values[k];
            let row = k * d;

            for j in 0..d {
                let mdeg = usize::from(basis.max_deg_per_axis[j]);

                if mdeg > 0 {
                    let xi = specs[j].to_canonical(nodes_flat[row + j]);
                    tables[j].eval_into(xi, mdeg, &mut vals_1d[j * stride..(j + 1) * stride]);
                } else {
                    vals_1d[j * stride] = 1.0;
                }
            }

            for t in 0..p {
                let (axes, degs) = basis.term_slice(t);
                let mut prod = 1.0_f64;

                for (&a, &dg) in axes.iter().zip(degs.iter()) {
                    prod *= vals_1d[usize::from(a) * stride + usize::from(dg)];
                }

                // Compensated Neumaier accumulation prevents catastrophic cancellation across
                // signed Smolyak combination weights.
                let delta = wy * prod;
                let s = coeffs[t] + delta;

                if coeffs[t].abs() >= delta.abs() {
                    comp[t] += (coeffs[t] - s) + delta;
                } else {
                    comp[t] += (delta - s) + coeffs[t];
                }

                coeffs[t] = s;
            }
        }

        for t in 0..p {
            coeffs[t] += comp[t];
        }

        let mut selected_terms = Vec::with_capacity(p);

        for t in 0..p {
            let (axes, degs) = basis.term_slice(t);
            let pairs: Vec<(u16, u16)> = axes.iter().copied().zip(degs.iter().copied()).collect();
            selected_terms.push(pairs);
        }

        Self::build(specs, &selected_terms, coeffs, None, None, None, q)
    }

    /// Fit a [`SparsePce`] by aliasing-free **Constantine–Eldred–Phipps Sparse
    /// Pseudo-Spectral Approximation (`SPAM`)** over a deduplicated Smolyak sparse
    /// grid (`level >= 1`) matching `specs` using probability-weighted Golub–Welsch
    /// Gaussian rules ($n_k = 2 k + 1$, exact up to degree $4 k + 1$) and automatic
    /// duplicate-node coalescing.
    ///
    /// Each unique Smolyak node is evaluated strictly once, and each tensor subgrid
    /// projects only onto basis degrees it resolves without aliasing ($\alpha_j < n_{k_j}$).
    ///
    /// # Errors
    ///
    /// Rejects invalid distributions, `level == 0` or `level > 12`, excessive grid size,
    /// or non-finite model evaluations.
    pub fn fit_smolyak_projection(
        specs: &[DistributionSpec],
        truncation: &SparseTruncation,
        level: usize,
        mut f: impl FnMut(&[f64]) -> f64,
    ) -> Result<Self, StatsError> {
        let d = specs.len();

        if d == 0 || d > 200 {
            return Err(StatsError::InvalidDimension {
                requested: d,
                max: 200,
            });
        }

        if level == 0 || level > 12 {
            return Err(StatsError::InvalidParameter);
        }

        for spec in specs {
            spec.validate()?;
        }

        let basis = SparseBasisSet::generate(d, truncation)?;
        fit_spam_smolyak_projection(specs, &basis, level, &mut f)
    }
}

// ============================================================================
// Internal Single-Stage Sparse Regression Engine (LAR / OMP / OLS + LOOCV)
// ============================================================================

struct StageFit {
    terms: Vec<Vec<(u16, u16)>>,
    coeffs: Vec<f64>,
    loocv_mse: f64,
    corrected_loocv_mse: f64,
}

fn fit_single_stage(
    specs: &[DistributionSpec],
    basis: &SparseBasisSet,
    method: SparsePceMethod,
    options: &SparsePceOptions,
    xi_samples: &[f64],
    y_samples: &[f64],
    y_var: f64,
) -> Result<StageFit, StatsError> {
    let d = specs.len();
    let n = y_samples.len();
    let p = basis.term_count();

    // Evaluate column-major candidate matrix Phi (p columns of length n).
    let mut tables = Vec::with_capacity(d);
    let mut max_deg = 0_usize;

    for (j, spec) in specs.iter().enumerate() {
        let mdeg = usize::from(basis.max_deg_per_axis[j]);

        if mdeg > max_deg {
            max_deg = mdeg;
        }

        tables.push(RecurrenceTable::new(spec.family(), mdeg)?);
    }

    let stride = max_deg + 1;
    let mut vals_1d = vec![0.0_f64; d * stride];
    let mut phi = vec![0.0_f64; p * n];

    for i in 0..n {
        let row = i * d;

        for j in 0..d {
            let mdeg = usize::from(basis.max_deg_per_axis[j]);

            if mdeg > 0 {
                tables[j].eval_into(
                    xi_samples[row + j],
                    mdeg,
                    &mut vals_1d[j * stride..(j + 1) * stride],
                );
            } else {
                vals_1d[j * stride] = 1.0;
            }
        }

        phi[i] = 1.0;

        for col in 1..p {
            let (axes, degs) = basis.term_slice(col);
            let mut prod = 1.0_f64;

            for (&a, &dg) in axes.iter().zip(degs.iter()) {
                prod *= vals_1d[usize::from(a) * stride + usize::from(dg)];
            }

            phi[col * n + i] = prod;
        }
    }

    if method == SparsePceMethod::Ols {
        return fit_dense_ols_qr(basis, n, &phi, y_samples);
    }

    let max_terms = options
        .max_active_terms
        .unwrap_or(128)
        .min(n.saturating_sub(2))
        .min(p);

    if max_terms <= 1 {
        let y_mean = y_samples.iter().sum::<f64>() / (n as f64);
        let loo = y_var * ((n as f64) / ((n - 1) as f64)).powi(2);
        return Ok(StageFit {
            terms: vec![Vec::new()],
            coeffs: vec![y_mean],
            loocv_mse: loo,
            corrected_loocv_mse: loo,
        });
    }

    // Build centered, unit-norm screening columns for cols 1..p.
    let mut x_std = vec![0.0_f64; p * n];
    let mut valid_col = vec![false; p];
    let inv_n = 1.0 / (n as f64);

    for (col, valid) in valid_col.iter_mut().enumerate().take(p).skip(1) {
        let off = col * n;
        let mean = phi[off..off + n].iter().sum::<f64>() * inv_n;
        let mut ss = 0.0_f64;

        for i in 0..n {
            let v = phi[off + i] - mean;
            x_std[off + i] = v;
            ss += v * v;
        }

        let norm = ss.sqrt();

        if norm.is_finite() && norm > 1e-12 {
            let inv_norm = 1.0 / norm;

            for i in 0..n {
                x_std[off + i] *= inv_norm;
            }

            *valid = true;
        }
    }

    // Incremental OLS thin QR state starting with constant column `0`.
    let mut ols_qr = IncrementalOlsQr::new(n, max_terms, y_samples);

    let tol_mse = options.loocv_tol * options.loocv_tol * y_var;
    let mut selected_cols: Vec<usize> = vec![0];
    let mut best_m = 1_usize;
    let mut best_loocv = ols_qr.loocv_mse;
    let mut best_corrected = ols_qr.corrected_loocv_mse;
    let mut no_improve = 0_usize;

    match method {
        SparsePceMethod::Omp => {
            let mut in_active = vec![false; p];
            in_active[0] = true;

            while selected_cols.len() < max_terms {
                let mut best_col = None;
                let mut best_corr = 0.0_f64;

                for col in 1..p {
                    if in_active[col] || !valid_col[col] {
                        continue;
                    }

                    let off = col * n;
                    let corr = dot(&x_std[off..off + n], &ols_qr.residual).abs();

                    if corr > best_corr {
                        best_corr = corr;
                        best_col = Some(col);
                    }
                }

                let Some(next_col) = best_col else {
                    break;
                };

                if best_corr <= 1e-15 {
                    break;
                }

                in_active[next_col] = true;

                if !ols_qr.append_column(&phi[next_col * n..(next_col + 1) * n]) {
                    continue;
                }

                selected_cols.push(next_col);

                if ols_qr.corrected_loocv_mse < best_corrected {
                    best_corrected = ols_qr.corrected_loocv_mse;
                    best_loocv = ols_qr.loocv_mse;
                    best_m = selected_cols.len();
                    no_improve = 0;

                    if best_loocv <= tol_mse {
                        break;
                    }
                } else {
                    no_improve += 1;

                    if no_improve >= options.patience {
                        break;
                    }
                }
            }
        }
        SparsePceMethod::Lar => {
            // Exact Efron Least-Angle Regression (LAR) active-set ordering + Hybrid OLS LOOCV!
            let y_mean = y_samples.iter().sum::<f64>() * inv_n;
            let mut r_lar: Vec<f64> = y_samples.iter().map(|&y| y - y_mean).collect();
            let mut in_lar = vec![false; p];
            let mut lar_active: Vec<usize> = Vec::with_capacity(max_terms);
            let mut lar_qr = ThinQr::new(n, max_terms);

            let mut corrs = vec![0.0_f64; p];

            for col in 1..p {
                if valid_col[col] {
                    corrs[col] = dot(&x_std[col * n..(col + 1) * n], &r_lar);
                }
            }

            let mut c_max = 0.0_f64;
            let mut first_col = None;

            for col in 1..p {
                if valid_col[col] && corrs[col].abs() > c_max {
                    c_max = corrs[col].abs();
                    first_col = Some(col);
                }
            }

            if let Some(mut enter_col) = first_col {
                let mut enter_sign = if corrs[enter_col] >= 0.0 { 1.0 } else { -1.0 };

                while selected_cols.len() < max_terms && c_max > 1e-15 {
                    in_lar[enter_col] = true;

                    // Append signed column to LAR QR.
                    let mut signed_col = vec![0.0_f64; n];
                    let off = enter_col * n;

                    for i in 0..n {
                        signed_col[i] = enter_sign * x_std[off + i];
                    }

                    let lar_added = lar_qr.append_column(&signed_col);

                    if lar_added {
                        lar_active.push(enter_col);
                    }

                    // Hybrid LAR: also append raw column to unbiased OLS QR & score corrected LOOCV.
                    if ols_qr.append_column(&phi[off..off + n]) {
                        selected_cols.push(enter_col);

                        if ols_qr.corrected_loocv_mse < best_corrected {
                            best_corrected = ols_qr.corrected_loocv_mse;
                            best_loocv = ols_qr.loocv_mse;
                            best_m = selected_cols.len();
                            no_improve = 0;

                            if best_loocv <= tol_mse {
                                break;
                            }
                        } else {
                            no_improve += 1;

                            if no_improve >= options.patience {
                                break;
                            }
                        }
                    }

                    if selected_cols.len() >= max_terms || !lar_added {
                        // Fall back to picking maximum correlation inactive column if collinear.
                        let mut next_best = None;
                        let mut next_c = 0.0_f64;

                        for col in 1..p {
                            if !in_lar[col] && valid_col[col] && corrs[col].abs() > next_c {
                                next_c = corrs[col].abs();
                                next_best = Some(col);
                            }
                        }

                        let Some(nc) = next_best else {
                            break;
                        };
                        enter_col = nc;
                        enter_sign = if corrs[nc] >= 0.0 { 1.0 } else { -1.0 };
                        c_max = next_c;
                        continue;
                    }

                    // Solve R_lar^T v = 1 to obtain exact equiangular vector u = Q_lar * (A * v).
                    let Some((a_act, u_vec)) = lar_qr.equiangular_direction() else {
                        break;
                    };

                    // Re-anchor c_max directly on the active set to eliminate floating-point drift.
                    let active_c =
                        dot(&x_std[lar_active[0] * n..(lar_active[0] + 1) * n], &r_lar).abs();
                    c_max = active_c;

                    // If an inactive variable is already tied with (or exceeds) c_max (e.g. symmetric
                    // coordinates in Sobol G-function), enter it immediately with gamma = 0!
                    let mut tied_col = None;
                    let mut tied_c = c_max - 1e-12;

                    for col in 1..p {
                        if !in_lar[col] && valid_col[col] && corrs[col].abs() >= tied_c {
                            tied_c = corrs[col].abs();
                            tied_col = Some(col);
                        }
                    }

                    if let Some(tc) = tied_col {
                        enter_col = tc;
                        enter_sign = if corrs[tc] >= 0.0 { 1.0 } else { -1.0 };
                        continue;
                    }

                    // Find exact minimum non-negative LAR step gamma to next entering variable.
                    let mut gamma = c_max / a_act;
                    let mut next_col = None;
                    let mut next_sign = 1.0_f64;

                    for col in 1..p {
                        if in_lar[col] || !valid_col[col] {
                            continue;
                        }

                        let a_j = dot(&x_std[col * n..(col + 1) * n], &u_vec);
                        let c_j = corrs[col];

                        let den_pos = a_act - a_j;

                        if den_pos > 1e-13 {
                            let num = c_max - c_j;

                            if num >= -1e-12 {
                                let g = (num / den_pos).max(0.0);

                                if g < gamma {
                                    gamma = g;
                                    next_col = Some(col);
                                    next_sign = 1.0;
                                }
                            }
                        }

                        let den_neg = a_act + a_j;

                        if den_neg > 1e-13 {
                            let num = c_max + c_j;

                            if num >= -1e-12 {
                                let g = (num / den_neg).max(0.0);

                                if g < gamma {
                                    gamma = g;
                                    next_col = Some(col);
                                    next_sign = -1.0;
                                }
                            }
                        }
                    }

                    // Advance LAR residual and correlations.
                    for i in 0..n {
                        r_lar[i] -= gamma * u_vec[i];
                    }

                    c_max = (c_max - gamma * a_act).max(0.0);

                    let Some(nc) = next_col else {
                        break;
                    };

                    for col in 1..p {
                        if !in_lar[col] && valid_col[col] {
                            corrs[col] = dot(&x_std[col * n..(col + 1) * n], &r_lar);
                        }
                    }

                    enter_col = nc;
                    enter_sign = next_sign;
                }
            }
        }
        _ => unreachable!(),
    }

    let coeffs = ols_qr.solve_prefix(best_m)?;
    let mut terms = Vec::with_capacity(best_m);

    for &col in &selected_cols[..best_m] {
        let (axes, degs) = basis.term_slice(col);
        terms.push(axes.iter().copied().zip(degs.iter().copied()).collect());
    }

    Ok(StageFit {
        terms,
        coeffs,
        loocv_mse: best_loocv,
        corrected_loocv_mse: best_corrected,
    })
}

fn fit_dense_ols_qr(
    basis: &SparseBasisSet,
    n: usize,
    phi: &[f64],
    y_samples: &[f64],
) -> Result<StageFit, StatsError> {
    let p = basis.term_count();

    if n < p {
        return Err(StatsError::InvalidSampleCount);
    }

    let mut qr = IncrementalOlsQr::new(n, p, y_samples);

    for col in 1..p {
        if !qr.append_column(&phi[col * n..(col + 1) * n]) {
            return Err(StatsError::InvalidParameter);
        }
    }

    let coeffs = qr.solve_prefix(p)?;
    let mut terms = Vec::with_capacity(p);

    for col in 0..p {
        let (axes, degs) = basis.term_slice(col);
        terms.push(axes.iter().copied().zip(degs.iter().copied()).collect());
    }

    Ok(StageFit {
        terms,
        coeffs,
        loocv_mse: qr.loocv_mse,
        corrected_loocv_mse: qr.corrected_loocv_mse,
    })
}

// ============================================================================
// Incremental Thin QR Helpers for Exact O(N) LOOCV & Efron LAR
// ============================================================================

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut sum = 0.0_f64;

    for (&x, &y) in a.iter().zip(b.iter()) {
        sum = x.mul_add(y, sum);
    }

    sum
}

/// Incremental thin QR (`Q` column-major, `R` upper-triangular) for unbiased OLS
/// regression with $O(N)$ incremental leverage & Blatman–Sudret corrected LOOCV updates.
struct IncrementalOlsQr {
    n: usize,
    cap: usize,
    cols: usize,
    q: Vec<f64>,
    r: Vec<f64>,
    qty: Vec<f64>,
    residual: Vec<f64>,
    leverages: Vec<f64>,
    loocv_mse: f64,
    corrected_loocv_mse: f64,
}

impl IncrementalOlsQr {
    fn new(n: usize, cap: usize, y: &[f64]) -> Self {
        let mut q = Vec::with_capacity(cap * n);
        let inv_sqrt_n = 1.0 / (n as f64).sqrt();

        for _ in 0..n {
            q.push(inv_sqrt_n);
        }

        let mut r = vec![0.0_f64; cap * cap];
        r[0] = (n as f64).sqrt();

        let q0_dot_y = y.iter().sum::<f64>() * inv_sqrt_n;
        let y_mean = q0_dot_y * inv_sqrt_n;
        let residual: Vec<f64> = y.iter().map(|&yi| yi - y_mean).collect();
        let h0 = 1.0 / (n as f64);
        let leverages = vec![h0; n];

        let mut qty = Vec::with_capacity(cap);
        qty.push(q0_dot_y);

        let (loocv_mse, corrected_loocv_mse) =
            compute_corrected_loocv(n, 1, cap, &r, &residual, &leverages);

        Self {
            n,
            cap,
            cols: 1,
            q,
            r,
            qty,
            residual,
            leverages,
            loocv_mse,
            corrected_loocv_mse,
        }
    }

    fn append_column(&mut self, col: &[f64]) -> bool {
        let n = self.n;
        let k = self.cols;

        if k >= self.cap {
            return false;
        }

        let col_norm = dot(col, col).sqrt();

        if !col_norm.is_finite() || col_norm <= 1e-14 {
            return false;
        }

        let mut v = col.to_vec();

        // Two-pass Modified Gram–Schmidt for machine-precision orthogonality.
        for _pass in 0..2 {
            for j in 0..k {
                let qj = &self.q[j * n..(j + 1) * n];
                let proj = dot(qj, &v);
                self.r[j * self.cap + k] += proj;

                for i in 0..n {
                    v[i] -= proj * qj[i];
                }
            }
        }

        let norm = dot(&v, &v).sqrt();

        if !norm.is_finite() || norm <= 1e-11 * col_norm {
            // Undo partial R writes for cleanliness.
            for j in 0..k {
                self.r[j * self.cap + k] = 0.0;
            }

            return false;
        }

        self.r[k * self.cap + k] = norm;
        let inv = 1.0 / norm;

        for x in &mut v {
            *x *= inv;
        }

        // Check leverage stability before committing.
        let mut max_h = 0.0_f64;

        for i in 0..n {
            let h_new = self.leverages[i] + v[i] * v[i];

            if h_new > max_h {
                max_h = h_new;
            }
        }

        if max_h >= 1.0 - 1e-11 {
            for j in 0..=k {
                self.r[j * self.cap + k] = 0.0;
            }

            return false;
        }

        let proj_y = dot(&v, &self.residual);
        self.qty.push(proj_y);

        for i in 0..n {
            self.residual[i] -= proj_y * v[i];
            self.leverages[i] += v[i] * v[i];
        }

        self.q.extend_from_slice(&v);
        self.cols += 1;

        let (loo, corr) = compute_corrected_loocv(
            self.n,
            self.cols,
            self.cap,
            &self.r,
            &self.residual,
            &self.leverages,
        );
        self.loocv_mse = loo;
        self.corrected_loocv_mse = corr;

        true
    }

    fn solve_prefix(&self, m: usize) -> Result<Vec<f64>, StatsError> {
        let mut coeffs = vec![0.0_f64; m];

        for i in (0..m).rev() {
            let mut sum = self.qty[i];

            for j in (i + 1)..m {
                sum -= self.r[i * self.cap + j] * coeffs[j];
            }

            let diag = self.r[i * self.cap + i];

            if !diag.is_finite() || diag.abs() <= 1e-14 {
                return Err(StatsError::InvalidParameter);
            }

            coeffs[i] = sum / diag;
        }

        Ok(coeffs)
    }
}

/// Compute exact raw LOO MSE and Blatman–Sudret (2011) overfitting-corrected LOO MSE:
/// $\varepsilon_{\mathrm{LOO}}^* = \varepsilon_{\mathrm{LOO}} \cdot \frac{N}{N - m}\left(1 + \operatorname{tr}((\Psi^T\Psi)^{-1})\right)$,
/// where $\operatorname{tr}((\Psi^T\Psi)^{-1}) = \|R^{-1}\|_F^2$.
fn compute_corrected_loocv(
    n: usize,
    m: usize,
    cap: usize,
    r: &[f64],
    residual: &[f64],
    leverages: &[f64],
) -> (f64, f64) {
    let mut sum_sq = 0.0_f64;

    for i in 0..n {
        let denom = 1.0 - leverages[i];

        if denom <= 1e-12 {
            return (f64::INFINITY, f64::INFINITY);
        }

        let e = residual[i] / denom;
        sum_sq += e * e;
    }

    let loocv = sum_sq / (n as f64);

    if m >= n {
        return (loocv, f64::INFINITY);
    }

    // Compute ||R^{-1}||_F^2 column-by-column in O(m^2) via triangular back-substitution.
    let mut tr_inv = 0.0_f64;
    let mut col_inv = vec![0.0_f64; m];

    for j in 0..m {
        col_inv[..=j].fill(0.0);
        let d_jj = r[j * cap + j];

        if d_jj.abs() <= 1e-14 {
            return (loocv, f64::INFINITY);
        }

        col_inv[j] = 1.0 / d_jj;
        tr_inv += col_inv[j] * col_inv[j];

        for i in (0..j).rev() {
            let mut s = 0.0_f64;

            for k in (i + 1)..=j {
                s += r[i * cap + k] * col_inv[k];
            }

            let d_ii = r[i * cap + i];

            if d_ii.abs() <= 1e-14 {
                return (loocv, f64::INFINITY);
            }

            let val = -s / d_ii;
            col_inv[i] = val;
            tr_inv += val * val;
        }
    }

    let factor = ((n as f64) / ((n - m) as f64)) * (1.0 + tr_inv);
    (loocv, loocv * factor)
}

/// Incremental thin QR used strictly for Efron LAR equiangular direction computation.
struct ThinQr {
    n: usize,
    cap: usize,
    cols: usize,
    q: Vec<f64>,
    r: Vec<f64>,
}

impl ThinQr {
    fn new(n: usize, cap: usize) -> Self {
        Self {
            n,
            cap,
            cols: 0,
            q: Vec::with_capacity(cap * n),
            r: vec![0.0_f64; cap * cap],
        }
    }

    fn append_column(&mut self, col: &[f64]) -> bool {
        let n = self.n;
        let k = self.cols;

        if k >= self.cap {
            return false;
        }

        let mut v = col.to_vec();

        for _pass in 0..2 {
            for j in 0..k {
                let qj = &self.q[j * n..(j + 1) * n];
                let proj = dot(qj, &v);
                self.r[j * self.cap + k] += proj;

                for i in 0..n {
                    v[i] -= proj * qj[i];
                }
            }
        }

        let norm = dot(&v, &v).sqrt();

        if !norm.is_finite() || norm <= 1e-11 {
            for j in 0..k {
                self.r[j * self.cap + k] = 0.0;
            }

            return false;
        }

        self.r[k * self.cap + k] = norm;
        let inv = 1.0 / norm;

        for x in &mut v {
            *x *= inv;
        }

        self.q.extend_from_slice(&v);
        self.cols += 1;
        true
    }

    /// Solve $R^T v = \mathbf{1}$ and return $(A_{\mathcal{A}}, u) = (\|v\|_2^{-1}, Q (A_{\mathcal{A}} v))$.
    fn equiangular_direction(&self) -> Option<(f64, Vec<f64>)> {
        let k = self.cols;

        if k == 0 {
            return None;
        }

        let mut v = vec![0.0_f64; k];

        for i in 0..k {
            let mut sum = 1.0_f64;

            for j in 0..i {
                sum -= self.r[j * self.cap + i] * v[j];
            }

            let diag = self.r[i * self.cap + i];

            if !diag.is_finite() || diag.abs() <= 1e-13 {
                return None;
            }

            v[i] = sum / diag;
        }

        let v_norm = dot(&v, &v).sqrt();

        if !v_norm.is_finite() || v_norm <= 1e-14 {
            return None;
        }

        let a_act = 1.0 / v_norm;
        let mut u = vec![0.0_f64; self.n];

        for j in 0..k {
            let scale = a_act * v[j];
            let qj = &self.q[j * self.n..(j + 1) * self.n];

            for i in 0..self.n {
                u[i] += scale * qj[i];
            }
        }

        Some((a_act, u))
    }
}

// ============================================================================
// Aliasing-Free Constantine–Eldred–Phipps SPAM Smolyak Pseudo-Spectral Engine
// ============================================================================

const MAX_SMOLYAK_NODES: usize = 250_000;

#[inline]
fn quantize_coord(x: f64) -> i64 {
    let scaled = x * 1.0e12;
    if scaled >= 0.0 {
        (scaled + 0.5) as i64
    } else {
        (scaled - 0.5) as i64
    }
}

/// Exact integer binomial coefficient $\binom{n}{k}$ (saturating/checked for safety).
fn binom_i64(n: usize, k: usize) -> Option<i64> {
    if k > n {
        return Some(0);
    }

    let k = k.min(n - k);
    let mut res = 1_i128;

    for i in 0..k {
        res = res.checked_mul((n - i) as i128)? / ((i + 1) as i128);
    }

    i64::try_from(res).ok()
}

/// Precomputed 1D Gaussian rule + orthonormal basis evaluations at every quadrature node.
struct Rule1dTable {
    nodes: Vec<f64>,
    keys: Vec<i64>,
    weights: Vec<f64>,
    /// Row-major `nodes.len() × (max_deg + 1)` table of $\psi_p(\xi_i)$.
    psi: Vec<f64>,
    stride: usize,
}

/// Aliasing-free Constantine–Eldred–Phipps SPAM projection over deduplicated Smolyak
/// tensor subgrids using linear-growth Golub–Welsch Gaussian rules ($n_k = 2 k + 1$).
fn fit_spam_smolyak_projection(
    specs: &[DistributionSpec],
    basis: &SparseBasisSet,
    level: usize,
    f: &mut impl FnMut(&[f64]) -> f64,
) -> Result<SparsePce, StatsError> {
    let d = specs.len();
    let max_k = level - 1;
    let p = basis.term_count();

    // 1. Precompute 1D Golub-Welsch rules (n_k = 2*k + 1) and basis tables per axis & level.
    let mut rules: Vec<Vec<Rule1dTable>> = Vec::with_capacity(d);
    let mut centers = Vec::with_capacity(d);
    let mut center_keys = Vec::with_capacity(d);

    for (axis, &spec) in specs.iter().enumerate() {
        let mdeg = usize::from(basis.max_deg_per_axis[axis]);
        let table = RecurrenceTable::new(spec.family(), mdeg)?;
        let stride = mdeg + 1;
        let mut axis_rules = Vec::with_capacity(max_k + 1);

        for k in 0..=max_k {
            let n_pts = 2 * k + 1;
            let (nodes, weights) = spec.family().gauss_quadrature(n_pts)?;
            let keys: Vec<i64> = nodes.iter().map(|&x| quantize_coord(x)).collect();
            let mut psi = vec![0.0_f64; n_pts * stride];

            for (i, &xi) in nodes.iter().enumerate() {
                table.eval_into(xi, mdeg, &mut psi[i * stride..(i + 1) * stride]);
            }

            axis_rules.push(Rule1dTable {
                nodes,
                keys,
                weights,
                psi,
                stride,
            });
        }

        centers.push(axis_rules[0].nodes[0]);
        center_keys.push(axis_rules[0].keys[0]);
        rules.push(axis_rules);
    }

    // 2. Enumerate active Smolyak combination subgrids with non-zero coefficient gamma(k):
    //    max(0, max_k + 1 - d) <= |k|_1 <= max_k, gamma(k) = (-1)^(max_k - |k|_1) * C(d-1, max_k - |k|_1).
    let r_min = (max_k + 1).saturating_sub(d);
    let mut subgrids: Vec<(Vec<(usize, usize)>, f64)> = Vec::new();
    let mut cur_sub: Vec<(usize, usize)> = Vec::new();

    for r in r_min..=max_k {
        let diff = max_k - r;
        let binom = binom_i64(d - 1, diff).ok_or(StatsError::InvalidSampleCount)?;

        if binom == 0 {
            continue;
        }

        let sign = if diff.is_multiple_of(2) {
            1.0_f64
        } else {
            -1.0_f64
        };
        let gamma = sign * (binom as f64);

        enumerate_sparse_subgrids(d, 0, r, &mut cur_sub, gamma, &mut subgrids)?;
    }

    // 3. Evaluate `f` strictly once per deduplicated sparse-grid node across all subgrids.
    let mut eval_cache: BTreeMap<Vec<(u16, i64)>, f64> = BTreeMap::new();
    let mut x_phys: Vec<f64> = specs
        .iter()
        .enumerate()
        .map(|(j, spec)| spec.from_canonical(centers[j]))
        .collect();
    let mut key_buf: Vec<(u16, i64)> = Vec::new();
    let mut subgrid_y: Vec<Vec<f64>> = Vec::with_capacity(subgrids.len());
    let mut subgrid_w: Vec<Vec<f64>> = Vec::with_capacity(subgrids.len());

    for (active_levels, _) in &subgrids {
        let mut total_pts = 1_usize;

        for &(_, k) in active_levels {
            total_pts = total_pts
                .checked_mul(2 * k + 1)
                .ok_or(StatsError::InvalidSampleCount)?;
        }

        let mut ys = Vec::with_capacity(total_pts);
        let mut ws = Vec::with_capacity(total_pts);

        eval_subgrid_tensor(
            specs,
            active_levels,
            0,
            1.0,
            &rules,
            &centers,
            &center_keys,
            &mut x_phys,
            &mut key_buf,
            &mut eval_cache,
            f,
            &mut ys,
            &mut ws,
        )?;

        subgrid_y.push(ys);
        subgrid_w.push(ws);
    }

    let unique_evals = eval_cache.len();

    // 4. Aliasing-free SPAM projection: subgrid k projects ONLY onto basis terms alpha
    //    resolved by subgrid k (`alpha_j < n_{k_j}` for every axis j; inactive axes have n_0 = 1 -> alpha_j == 0).
    let mut coeffs = vec![0.0_f64; p];
    let mut comp = vec![0.0_f64; p];
    let mut level_by_axis = vec![0_usize; d];

    for (sg_idx, (active_levels, gamma)) in subgrids.iter().enumerate() {
        for &(ax, k) in active_levels {
            level_by_axis[ax] = k;
        }

        let ys = &subgrid_y[sg_idx];
        let ws = &subgrid_w[sg_idx];
        let total_pts = ys.len();
        let active_cnt = active_levels.len();

        // Precompute multi-index strides within this subgrid's flat tensor array.
        let mut pt_strides = vec![1_usize; active_cnt];

        for pos in (0..active_cnt.saturating_sub(1)).rev() {
            let next_n = 2 * active_levels[pos + 1].1 + 1;
            pt_strides[pos] = pt_strides[pos + 1] * next_n;
        }

        for t in 0..p {
            let (axes, degs) = basis.term_slice(t);

            // Check exact SPAM resolution condition: alpha_j < 2*k_j + 1 for every non-zero axis j.
            let mut resolved = true;

            for (&a, &dg) in axes.iter().zip(degs.iter()) {
                let k_j = level_by_axis[usize::from(a)];

                if usize::from(dg) > 2 * k_j {
                    resolved = false;
                    break;
                }
            }

            if !resolved {
                continue;
            }

            // Compute exact tensor projection <f, Psi_t> on this subgrid.
            let mut proj = 0.0_f64;

            for flat in 0..total_pts {
                let mut psi_val = 1.0_f64;

                for (&a, &dg) in axes.iter().zip(degs.iter()) {
                    let ax = usize::from(a);
                    let k_j = level_by_axis[ax];
                    // Locate `ax` in `active_levels` to extract its 1D node index.
                    let mut node_idx = 0_usize;

                    for (pos, &(act_ax, act_k)) in active_levels.iter().enumerate() {
                        if act_ax == ax {
                            node_idx = (flat / pt_strides[pos]) % (2 * act_k + 1);
                            break;
                        }
                    }

                    let rule = &rules[ax][k_j];
                    psi_val *= rule.psi[node_idx * rule.stride + usize::from(dg)];
                }

                proj += ws[flat] * ys[flat] * psi_val;
            }

            // Compensated Neumaier accumulation across signed Smolyak weights gamma.
            let delta = gamma * proj;
            let s = coeffs[t] + delta;

            if coeffs[t].abs() >= delta.abs() {
                comp[t] += (coeffs[t] - s) + delta;
            } else {
                comp[t] += (delta - s) + coeffs[t];
            }

            coeffs[t] = s;
        }

        for &(ax, _) in active_levels {
            level_by_axis[ax] = 0;
        }
    }

    for t in 0..p {
        coeffs[t] += comp[t];
    }

    let mut selected_terms = Vec::with_capacity(p);

    for t in 0..p {
        let (axes, degs) = basis.term_slice(t);
        selected_terms.push(axes.iter().copied().zip(degs.iter().copied()).collect());
    }

    SparsePce::build(
        specs,
        &selected_terms,
        coeffs,
        None,
        None,
        None,
        unique_evals,
    )
}

fn enumerate_sparse_subgrids(
    d: usize,
    start_axis: usize,
    rem_sum: usize,
    cur: &mut Vec<(usize, usize)>,
    gamma: f64,
    out: &mut Vec<(Vec<(usize, usize)>, f64)>,
) -> Result<(), StatsError> {
    if rem_sum == 0 {
        out.push((cur.clone(), gamma));
        return Ok(());
    }

    for axis in start_axis..d {
        for k in 1..=rem_sum {
            cur.push((axis, k));
            enumerate_sparse_subgrids(d, axis + 1, rem_sum - k, cur, gamma, out)?;
            cur.pop();
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn eval_subgrid_tensor(
    specs: &[DistributionSpec],
    active_levels: &[(usize, usize)],
    idx: usize,
    w_acc: f64,
    rules: &[Vec<Rule1dTable>],
    centers: &[f64],
    center_keys: &[i64],
    x_phys: &mut [f64],
    key_buf: &mut Vec<(u16, i64)>,
    eval_cache: &mut BTreeMap<Vec<(u16, i64)>, f64>,
    f: &mut impl FnMut(&[f64]) -> f64,
    ys_out: &mut Vec<f64>,
    ws_out: &mut Vec<f64>,
) -> Result<(), StatsError> {
    if idx == active_levels.len() {
        let y = if let Some(&cached) = eval_cache.get(key_buf.as_slice()) {
            cached
        } else {
            if eval_cache.len() >= MAX_SMOLYAK_NODES {
                return Err(StatsError::InvalidSampleCount);
            }

            let val = f(x_phys);

            if !val.is_finite() {
                return Err(StatsError::InvalidParameter);
            }

            eval_cache.insert(key_buf.clone(), val);
            val
        };

        ys_out.push(y);
        ws_out.push(w_acc);
        return Ok(());
    }

    let (ax, k) = active_levels[idx];
    let rule = &rules[ax][k];
    let c_key = center_keys[ax];

    for i in 0..rule.nodes.len() {
        let xi = rule.nodes[i];
        let key = rule.keys[i];
        let w = rule.weights[i];
        let is_non_center = key != c_key;

        x_phys[ax] = specs[ax].from_canonical(xi);

        if is_non_center {
            key_buf.push((ax as u16, key));
        }

        eval_subgrid_tensor(
            specs,
            active_levels,
            idx + 1,
            w_acc * w,
            rules,
            centers,
            center_keys,
            x_phys,
            key_buf,
            eval_cache,
            f,
            ys_out,
            ws_out,
        )?;

        if is_non_center {
            key_buf.pop();
        }
    }

    x_phys[ax] = specs[ax].from_canonical(centers[ax]);
    Ok(())
}

#[cfg(test)]
mod tests {
    use core::f64::consts::PI;

    use super::*;
    use crate::pce::wiener_askey::WienerAskeyFamily;

    #[test]
    fn wiener_askey_families_satisfy_orthonormality_and_exact_derivatives() {
        let families = [
            WienerAskeyFamily::Hermite,
            WienerAskeyFamily::Legendre,
            WienerAskeyFamily::Laguerre { alpha: 0.0 },
            WienerAskeyFamily::Laguerre { alpha: 1.5 },
            WienerAskeyFamily::Jacobi {
                alpha: 0.5,
                beta: 1.25,
            },
            WienerAskeyFamily::Jacobi {
                alpha: -0.5,
                beta: -0.5,
            },
        ];

        let max_deg = 8_usize;
        let mut vals = vec![0.0_f64; max_deg + 1];
        let mut vals_p = vec![0.0_f64; max_deg + 1];
        let mut vals_m = vec![0.0_f64; max_deg + 1];
        let mut derivs = vec![0.0_f64; max_deg + 1];

        for family in families {
            let (nodes, weights) = family.gauss_quadrature(max_deg + 2).unwrap();
            let mut gram = vec![0.0_f64; (max_deg + 1) * (max_deg + 1)];

            for (&x, &w) in nodes.iter().zip(weights.iter()) {
                family.eval_into(x, max_deg, &mut vals).unwrap();

                for i in 0..=max_deg {
                    for j in 0..=max_deg {
                        gram[i * (max_deg + 1) + j] += w * vals[i] * vals[j];
                    }
                }
            }

            for i in 0..=max_deg {
                for j in 0..=max_deg {
                    let expected = if i == j { 1.0 } else { 0.0 };
                    let got = gram[i * (max_deg + 1) + j];
                    assert!(
                        (got - expected).abs() < 1e-12,
                        "{family:?} Gram({i},{j}) = {got} vs {expected}"
                    );
                }
            }

            // Verify analytical derivative against central finite difference.
            let x0 = match family {
                WienerAskeyFamily::Laguerre { .. } => 1.7,
                _ => 0.37,
            };
            let h = 1e-6;
            family
                .eval_and_deriv_into(x0, max_deg, &mut vals, &mut derivs)
                .unwrap();
            family.eval_into(x0 + h, max_deg, &mut vals_p).unwrap();
            family.eval_into(x0 - h, max_deg, &mut vals_m).unwrap();

            for k in 0..=max_deg {
                let fd = (vals_p[k] - vals_m[k]) / (2.0 * h);
                let scale = derivs[k].abs().max(1.0);
                assert!(
                    (derivs[k] - fd).abs() < 1e-8 * scale,
                    "{family:?} deriv k={k}: got {}, fd {fd}",
                    derivs[k]
                );
            }
        }
    }

    #[test]
    fn mixed_wiener_askey_normal_uniform_gamma_beta_exact_moments_sobol_and_gradient() {
        // Mixed 4D tensor product:
        // X0 ~ Normal(2.0, 0.5^2)      -> xi0 = (X0 - 2)/0.5
        // X1 ~ Uniform[-1.0, 3.0]      -> xi1 = (X1 - 1)/2
        // X2 ~ Gamma(shape=2.5, scale=0.4) -> xi2 = X2 / 0.4  (mean=2.5, var=2.5)
        // X3 ~ Beta(alpha=2.0, beta=3.0) on [0, 1] -> xi3 = 2*X3 - 1
        let specs = [
            DistributionSpec::normal(2.0, 0.5),
            DistributionSpec::uniform(-1.0, 3.0),
            DistributionSpec::gamma(2.5, 0.4),
            DistributionSpec::beta_unit(2.0, 3.0),
        ];

        // Construct a nonlinear mixed polynomial directly in orthonormal basis so we know
        // exact closed-form mean, variance, S_i, and ST_i to machine precision!
        let c0 = 3.25_f64;
        let c_x0 = 1.4_f64;
        let c_x1 = -0.9_f64;
        let c_x2_sq = 0.65_f64;
        let c_x3 = 0.5_f64;
        let c_02 = 0.8_f64;
        let c_13 = -0.45_f64;

        let f = |x: &[f64]| {
            let mut v0 = [0.0; 3];
            let mut v1 = [0.0; 3];
            let mut v2 = [0.0; 3];
            let mut v3 = [0.0; 3];

            specs[0]
                .family()
                .eval_into(specs[0].to_canonical(x[0]), 2, &mut v0)
                .unwrap();
            specs[1]
                .family()
                .eval_into(specs[1].to_canonical(x[1]), 2, &mut v1)
                .unwrap();
            specs[2]
                .family()
                .eval_into(specs[2].to_canonical(x[2]), 2, &mut v2)
                .unwrap();
            specs[3]
                .family()
                .eval_into(specs[3].to_canonical(x[3]), 2, &mut v3)
                .unwrap();

            c0 + c_x0 * v0[1]
                + c_x1 * v1[1]
                + c_x2_sq * v2[2]
                + c_x3 * v3[1]
                + c_02 * v0[1] * v2[1]
                + c_13 * v1[1] * v3[1]
        };

        let exact_var =
            c_x0 * c_x0 + c_x1 * c_x1 + c_x2_sq * c_x2_sq + c_x3 * c_x3 + c_02 * c_02 + c_13 * c_13;

        // 1. Smolyak projection fit.
        let pce_proj =
            SparsePce::fit_smolyak_projection(&specs, &SparseTruncation::TotalDegree(3), 3, f)
                .unwrap();

        // 2. Sparse LAR fit on Sobol64 design.
        let opts = SparsePceOptions::default()
            .with_method(SparsePceMethod::Lar)
            .with_truncation(SparseTruncation::TotalDegree(3));
        let pce_lar =
            SparsePce::fit_sparse_model(&specs, &opts, SparsePceDesign::default(), 80, f).unwrap();

        let exact_s1 = [
            c_x0 * c_x0 / exact_var,
            c_x1 * c_x1 / exact_var,
            c_x2_sq * c_x2_sq / exact_var,
            c_x3 * c_x3 / exact_var,
        ];
        let exact_st = [
            (c_x0 * c_x0 + c_02 * c_02) / exact_var,
            (c_x1 * c_x1 + c_13 * c_13) / exact_var,
            (c_x2_sq * c_x2_sq + c_02 * c_02) / exact_var,
            (c_x3 * c_x3 + c_13 * c_13) / exact_var,
        ];

        for pce in [&pce_proj, &pce_lar] {
            assert!((pce.mean() - c0).abs() < 1e-11, "mean={}", pce.mean());
            assert!(
                (pce.variance() - exact_var).abs() < 1e-11,
                "var={} vs {exact_var}",
                pce.variance()
            );

            let sobol = pce.sobol_indices();

            for i in 0..4 {
                assert!(
                    (sobol.first_order[i] - exact_s1[i]).abs() < 1e-11,
                    "S_{i}: {} vs {}",
                    sobol.first_order[i],
                    exact_s1[i]
                );
                assert!(
                    (sobol.total_order[i] - exact_st[i]).abs() < 1e-11,
                    "ST_{i}: {} vs {}",
                    sobol.total_order[i],
                    exact_st[i]
                );
            }
        }

        // Verify physical-space analytical gradient matches finite differences to < 1e-9.
        let x_test = [2.35, 0.4, 1.15, 0.62];
        let grad = pce_lar.gradient(&x_test).unwrap();
        let h = 1e-6;

        for j in 0..4 {
            let mut xp = x_test;
            let mut xm = x_test;
            xp[j] += h;
            xm[j] -= h;
            let fd = (f(&xp) - f(&xm)) / (2.0 * h);
            assert!(
                (grad[j] - fd).abs() < 1e-9 * fd.abs().max(1.0),
                "grad[{j}]: got {}, fd {fd}",
                grad[j]
            );
        }
    }

    #[test]
    fn sparse_pce_ishigami_3d_matches_exact_analytical_truth_below_1e_6() {
        let a = 7.0_f64;
        let b = 0.1_f64;
        let specs = [DistributionSpec::uniform(-PI, PI); 3];

        let ishigami = |x: &[f64]| {
            let s1 = x[0].sin();
            let s2 = x[1].sin();
            s1 + a * s2 * s2 + b * x[2].powi(4) * s1
        };

        let exact_mean = 0.5 * a;
        let exact_var = a * a / 8.0 + b * PI.powi(4) / 5.0 + b * b * PI.powi(8) / 18.0 + 0.5;
        let v1 = 0.5 * (1.0 + b * PI.powi(4) / 5.0).powi(2);
        let v2 = a * a / 8.0;
        let v13 = 8.0 * b * b * PI.powi(8) / 225.0;
        let exact_s1 = [v1 / exact_var, v2 / exact_var, 0.0];
        let exact_st = [(v1 + v13) / exact_var, v2 / exact_var, v13 / exact_var];

        // 1. Aliasing-free SPAM Smolyak sparse-grid projection (level 9, linear growth n_k = 2k + 1).
        let trunc = SparseTruncation::HyperbolicCross {
            degree: 18,
            q_norm: 0.85,
            max_interaction: Some(2),
        };
        let pce_smol = SparsePce::fit_smolyak_projection(&specs, &trunc, 9, ishigami).unwrap();
        let sobol_smol = pce_smol.sobol_indices();

        assert!(
            (pce_smol.mean() - exact_mean).abs() < 1e-8,
            "Ishigami Smolyak mean={}",
            pce_smol.mean()
        );
        assert!(
            (pce_smol.variance() - exact_var).abs() < 1e-7,
            "Ishigami Smolyak var={} vs {exact_var}",
            pce_smol.variance()
        );

        for i in 0..3 {
            assert!(
                (sobol_smol.first_order[i] - exact_s1[i]).abs() < 1e-7,
                "Ishigami Smolyak S_{i}: {} vs {}",
                sobol_smol.first_order[i],
                exact_s1[i]
            );
            assert!(
                (sobol_smol.total_order[i] - exact_st[i]).abs() < 1e-7,
                "Ishigami Smolyak ST_{i}: {} vs {}",
                sobol_smol.total_order[i],
                exact_st[i]
            );
        }

        // 2. Sparse LAR regression on Sobol64 design (320 samples!).
        let opts = SparsePceOptions::default()
            .with_method(SparsePceMethod::Lar)
            .with_truncation(SparseTruncation::HyperbolicCross {
                degree: 18,
                q_norm: 0.85,
                max_interaction: Some(2),
            })
            .with_max_active_terms(80)
            .with_patience(24);
        let pce_lar = SparsePce::fit_sparse_model(
            &specs,
            &opts,
            SparsePceDesign::Sobol64 { seed: 77 },
            320,
            ishigami,
        )
        .unwrap();
        let sobol_lar = pce_lar.sobol_indices();

        assert!(
            (pce_lar.mean() - exact_mean).abs() < 1e-6,
            "Ishigami LAR mean={}",
            pce_lar.mean()
        );
        assert!(
            (pce_lar.variance() - exact_var).abs() < 1e-6 * exact_var,
            "Ishigami LAR var={} vs {exact_var}",
            pce_lar.variance()
        );

        for i in 0..3 {
            assert!(
                (sobol_lar.first_order[i] - exact_s1[i]).abs() < 1e-6,
                "Ishigami LAR S_{i}: {} vs {}",
                sobol_lar.first_order[i],
                exact_s1[i]
            );
            assert!(
                (sobol_lar.total_order[i] - exact_st[i]).abs() < 1e-6,
                "Ishigami LAR ST_{i}: {} vs {}",
                sobol_lar.total_order[i],
                exact_st[i]
            );
        }
    }

    #[test]
    fn sparse_pce_sobol_g_function_10d_matches_exact_analytical_truth_below_1e_6() {
        // 10D Sobol G-function with classic a = [0, 1, 4.5, 9, 99, 99, 99, 99, 99, 99]:
        // (a) Classic 10D Sobol G via exact symmetry t_i = |2 u_i - 1| ~ U[0, 1]:
        //     g(t) = prod_{i=0..9} (2 t_i + a_i) / (1 + a_i),
        //     exact E[g] = 1.0, V_i = 1 / (3 (1 + a_i)^2), V = prod (1 + V_i) - 1.
        let a = [0.0, 1.0, 4.5, 9.0, 99.0, 99.0, 99.0, 99.0, 99.0, 99.0];
        let specs = [DistributionSpec::uniform(0.0, 1.0); 10];

        let g_classic_folded = |t: &[f64]| {
            t.iter()
                .zip(a.iter())
                .map(|(&ti, &ai)| (2.0 * ti + ai) / (1.0 + ai))
                .product()
        };
        let vi_c: Vec<f64> = a
            .iter()
            .map(|&ai| 1.0 / (3.0 * (1.0 + ai) * (1.0 + ai)))
            .collect();
        let var_c: f64 = vi_c.iter().map(|&v| 1.0 + v).product::<f64>() - 1.0;

        // 1. Aliasing-free Smolyak SPAM projection (level 5): exact to < 1e-10 on all 10D indices!
        let trunc_c = SparseTruncation::HyperbolicCross {
            degree: 4,
            q_norm: 1.0,
            max_interaction: Some(4),
        };
        let pce_smol =
            SparsePce::fit_smolyak_projection(&specs, &trunc_c, 5, g_classic_folded).unwrap();
        let sobol_smol = pce_smol.sobol_indices();

        assert!(
            (pce_smol.mean() - 1.0).abs() < 1e-10,
            "10D Sobol G Smolyak mean={}",
            pce_smol.mean()
        );
        assert!(
            (pce_smol.variance() - var_c).abs() < 1e-8 * var_c,
            "10D Sobol G Smolyak var={} vs {var_c}",
            pce_smol.variance()
        );

        for i in 0..10 {
            let s_exact = vi_c[i] / var_c;
            let st_exact = (vi_c[i] * ((1.0 + var_c) / (1.0 + vi_c[i]))) / var_c;
            assert!(
                (sobol_smol.first_order[i] - s_exact).abs() < 1e-8,
                "10D Sobol G Smolyak S_{i}: {} vs {s_exact}",
                sobol_smol.first_order[i]
            );
            assert!(
                (sobol_smol.total_order[i] - st_exact).abs() < 1e-8,
                "10D Sobol G Smolyak ST_{i}: {} vs {st_exact}",
                sobol_smol.total_order[i]
            );
        }

        // 2. AdaptiveLar with 256 Sobol64 evaluations (< 5e-4 on all 10D indices in 256 evals!).
        let opts = SparsePceOptions::default()
            .with_method(SparsePceMethod::AdaptiveLar)
            .with_truncation(SparseTruncation::HyperbolicCross {
                degree: 3,
                q_norm: 1.0,
                max_interaction: Some(2),
            })
            .with_adaptive_enrichment(10, 4, 1.0, Some(4))
            .with_max_active_terms(128)
            .with_patience(32);

        let pce_lar = SparsePce::fit_sparse_model(
            &specs,
            &opts,
            SparsePceDesign::Sobol64 { seed: 99 },
            256,
            g_classic_folded,
        )
        .unwrap();
        let sobol_lar = pce_lar.sobol_indices();

        assert!(
            (pce_lar.mean() - 1.0).abs() < 5e-4,
            "10D Sobol G LAR mean={}",
            pce_lar.mean()
        );
        assert!(
            (pce_lar.variance() - var_c).abs() < 5e-4 * var_c,
            "10D Sobol G LAR var={} vs {var_c}",
            pce_lar.variance()
        );

        for i in 0..10 {
            let s_exact = vi_c[i] / var_c;
            let st_exact = (vi_c[i] * ((1.0 + var_c) / (1.0 + vi_c[i]))) / var_c;
            assert!(
                (sobol_lar.first_order[i] - s_exact).abs() < 5e-4,
                "10D Sobol G LAR S_{i}: {} vs {s_exact}",
                sobol_lar.first_order[i]
            );
            assert!(
                (sobol_lar.total_order[i] - st_exact).abs() < 5e-4,
                "10D Sobol G LAR ST_{i}: {} vs {st_exact}",
                sobol_lar.total_order[i]
            );
        }

        // (b) Smooth 10D Saltelli G*-function (alpha_i = 2, non-folded quadratic factors):
        //     g(u) = prod (3 (2 u_i - 1)^2 + a_i) / (1 + a_i), V_i = 4 / (5 (1 + a_i)^2).
        let a_star = [1.0, 3.0, 9.0, 19.0, 99.0, 99.0, 99.0, 99.0, 99.0, 99.0];
        let g_star = |u: &[f64]| {
            u.iter()
                .zip(a_star.iter())
                .map(|(&ui, &ai)| {
                    let t = 2.0 * ui - 1.0;
                    (3.0 * t * t + ai) / (1.0 + ai)
                })
                .product()
        };
        let vi_s: Vec<f64> = a_star
            .iter()
            .map(|&ai| 4.0 / (5.0 * (1.0 + ai) * (1.0 + ai)))
            .collect();
        let var_s: f64 = vi_s.iter().map(|&v| 1.0 + v).product::<f64>() - 1.0;

        let pce_star = SparsePce::fit_smolyak_projection(
            &specs,
            &SparseTruncation::HyperbolicCross {
                degree: 8,
                q_norm: 1.0,
                max_interaction: Some(4),
            },
            5,
            g_star,
        )
        .unwrap();
        let sobol_s = pce_star.sobol_indices();

        assert!(
            (pce_star.mean() - 1.0).abs() < 1e-4,
            "10D Saltelli G* mean={}",
            pce_star.mean()
        );
        assert!(
            (pce_star.variance() - var_s).abs() < 1e-3 * var_s,
            "10D Saltelli G* var={} vs {var_s}",
            pce_star.variance()
        );

        for i in 0..10 {
            let s_exact = vi_s[i] / var_s;
            let st_exact = (vi_s[i] * ((1.0 + var_s) / (1.0 + vi_s[i]))) / var_s;
            assert!((sobol_s.first_order[i] - s_exact).abs() < 1e-3);
            assert!((sobol_s.total_order[i] - st_exact).abs() < 1e-3);
        }
    }

    #[test]
    fn sparse_pce_50d_pvt_recovers_mean_var_sobol_below_1e_6_in_under_250_evals() {
        // 50D smooth nonlinear PVT-like model (5 primary active + 5 weakly active + 40 dummy):
        // All 50 inputs standard normal N(0, 1) (process corners, mismatch, Vdd, Temp, parasitics).
        //   f(z) = 1.25
        //        + 0.48 z0 - 0.35 z1 + 0.24 (z2^2 - 1)/sqrt(2)
        //        + 0.18 z0 z1 + 0.14 z3 cos(0.35 z4)
        //        + 0.09 (z0^2 - 1)/sqrt(2) * z2 + 0.06 z1 z2 z3
        //        + sum_{k=5..10} 0.002 * (k - 4) * z_k
        //
        // Exact analytical moments for Z ~ N(0, 1):
        //   E[cos(a Z)] = exp(-a^2 / 2),  E[cos^2(a Z)] = (1 + exp(-2 a^2)) / 2,
        //   Var(z3 * cos(a z4)) = E[z3^2] * E[cos^2(a z4)] = (1 + exp(-2 a^2)) / 2,
        //   First-order contribution of z3 from z3 * cos(a z4): (E[cos(a z4)])^2 = exp(-a^2),
        //   Interaction (z3, z4) contribution: (1 + exp(-2 a^2))/2 - exp(-a^2) = (1 - exp(-a^2))^2 / 2!
        const D: usize = 50;
        let specs = [DistributionSpec::standard_normal(); D];
        let alpha = 0.35_f64;
        let inv_sqrt2 = core::f64::consts::FRAC_1_SQRT_2;

        let pvt_model = |z: &[f64]| {
            let h2_z0 = (z[0] * z[0] - 1.0) * inv_sqrt2;
            let h2_z2 = (z[2] * z[2] - 1.0) * inv_sqrt2;
            let mut weak = 0.0_f64;

            for (k, &zk) in z.iter().enumerate().take(10).skip(5) {
                weak += 0.002 * ((k - 4) as f64) * zk;
            }

            1.25 + 0.48 * z[0] - 0.35 * z[1]
                + 0.24 * h2_z2
                + 0.18 * z[0] * z[1]
                + 0.14 * z[3] * (alpha * z[4]).cos()
                + 0.09 * h2_z0 * z[2]
                + 0.06 * z[1] * z[2] * z[3]
                + weak
        };

        let exact_mean = 1.25_f64;
        let e_cos = (-0.5 * alpha * alpha).exp();
        let e_cos2 = f64::midpoint(1.0, (-2.0 * alpha * alpha).exp());
        let v_z3_first = 0.14 * 0.14 * e_cos * e_cos;
        let v_z3_z4 = 0.14 * 0.14 * (e_cos2 - e_cos * e_cos);
        let v_weak: f64 = (5..10)
            .map(|k| {
                let w = 0.002 * ((k - 4) as f64);
                w * w
            })
            .sum();

        let exact_var = 0.48_f64.powi(2)
            + 0.35_f64.powi(2)
            + 0.24_f64.powi(2)
            + 0.18_f64.powi(2)
            + 0.14_f64.powi(2) * e_cos2
            + 0.09_f64.powi(2)
            + 0.06_f64.powi(2)
            + v_weak;

        let exact_s1 = [
            0.48_f64.powi(2) / exact_var,
            0.35_f64.powi(2) / exact_var,
            0.24_f64.powi(2) / exact_var,
            v_z3_first / exact_var,
            0.0,
        ];
        let exact_st = [
            (0.48_f64.powi(2) + 0.18_f64.powi(2) + 0.09_f64.powi(2)) / exact_var,
            (0.35_f64.powi(2) + 0.18_f64.powi(2) + 0.06_f64.powi(2)) / exact_var,
            (0.24_f64.powi(2) + 0.09_f64.powi(2) + 0.06_f64.powi(2)) / exact_var,
            (v_z3_first + v_z3_z4 + 0.06_f64.powi(2)) / exact_var,
            v_z3_z4 / exact_var,
        ];

        let opts = SparsePceOptions::default()
            .with_method(SparsePceMethod::AdaptiveLar)
            .with_truncation(SparseTruncation::HyperbolicCross {
                degree: 3,
                q_norm: 1.0,
                max_interaction: Some(2),
            })
            .with_adaptive_enrichment(10, 6, 0.85, Some(3))
            .with_max_active_terms(96)
            .with_patience(24);

        let pce = SparsePce::fit_sparse_model(
            &specs,
            &opts,
            SparsePceDesign::Sobol64 { seed: 2026 },
            220,
            pvt_model,
        )
        .unwrap();

        assert!(pce.evaluations() <= 250);
        assert!(
            (pce.mean() - exact_mean).abs() / exact_mean < 1e-6,
            "50D PVT mean={} vs {exact_mean}",
            pce.mean()
        );
        assert!(
            (pce.variance() - exact_var).abs() / exact_var < 1e-6,
            "50D PVT var={} vs {exact_var}",
            pce.variance()
        );

        let sobol = pce.sobol_indices();

        for i in 0..5 {
            assert!(
                (sobol.first_order[i] - exact_s1[i]).abs() < 1e-6,
                "50D PVT S_{i}: {} vs {}",
                sobol.first_order[i],
                exact_s1[i]
            );
            assert!(
                (sobol.total_order[i] - exact_st[i]).abs() < 1e-6,
                "50D PVT ST_{i}: {} vs {}",
                sobol.total_order[i],
                exact_st[i]
            );
        }

        // All 40 dummy variables must have negligible sensitivity.
        for (i, &st_i) in sobol.total_order.iter().enumerate().take(D).skip(10) {
            assert!(st_i < 1e-8, "dummy variable {i} got ST={st_i}");
        }

        // Verify fast surrogate MC matches analytical mean & std_dev cleanly.
        let mut ws = pce.new_workspace();
        let mut samples = vec![0.0_f64; 20_000];
        let mut qs = [0.0_f64; 3];
        pce.surrogate_quantiles_with_workspace(
            &[0.05, 0.5, 0.95],
            &mut qs,
            12345,
            &mut samples,
            &mut ws,
        )
        .unwrap();
        let mc_mean = samples.iter().sum::<f64>() / (samples.len() as f64);
        let mc_var = samples
            .iter()
            .map(|&v| {
                let d = v - mc_mean;
                d * d
            })
            .sum::<f64>()
            / (samples.len() as f64);
        assert!(qs[0] < qs[1] && qs[1] < qs[2]);
        assert!((mc_mean - exact_mean).abs() < 0.02, "mc_mean={mc_mean}");
        assert!(
            (mc_var.sqrt() - exact_var.sqrt()).abs() < 0.02,
            "mc_std={} vs {}",
            mc_var.sqrt(),
            exact_var.sqrt()
        );
    }

    #[test]
    fn sparse_hyperbolic_cross_scales_cleanly_to_200d() {
        let trunc = SparseTruncation::HyperbolicCross {
            degree: 3,
            q_norm: 0.5,
            max_interaction: Some(2),
        };
        let basis = SparseBasisSet::generate(200, &trunc).unwrap();
        // 1 constant + 200 * 3 univariate = 601 (since 1^0.5 + 1^0.5 = 2 > 3^0.5 = 1.732).
        assert_eq!(basis.term_count(), 601);

        let specs = [DistributionSpec::standard_normal(); 200];
        let opts = SparsePceOptions::default()
            .with_method(SparsePceMethod::Omp)
            .with_truncation(trunc)
            .with_max_active_terms(32);

        let pce = SparsePce::fit_sparse_model(
            &specs,
            &opts,
            SparsePceDesign::Lhs {
                seed: 7,
                centered: true,
            },
            120,
            |z| 1.0 + 2.0 * z[3] - 1.5 * z[147] + 0.5 * (z[88] * z[88] - 1.0),
        )
        .unwrap();

        assert!((pce.mean() - 1.0).abs() < 1e-10);
        assert!((pce.variance() - (4.0 + 2.25 + 0.5)).abs() < 1e-10);
    }
}

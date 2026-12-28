use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Arithmetic as _, Elementary as _, Float as _};

use crate::Error;

use super::fit::{
    LmlObjective, build_lml_weight_matrix_into, cholesky_lower_into, fill_inv_chol_diag,
    maximize_lml_lbfgs, solve_lower_inv_diag, solve_upper_transpose_inv_diag,
};
use super::kernel::{GekLmlScratch, KernelFamily, PrecomputedKernel};
use super::multifidelity_predict::compute_mf_lml_gradient_into;
use super::{GpFitOptions, GpKernel, GpLmlGradient};

/// Observations for one fidelity level supplied to [`MultiFidelityGek`].
#[derive(Clone, Copy, Debug)]
pub struct FidelityObservations<'a> {
    /// Sample locations (`len == n`, each slice of length `dim`).
    pub points: &'a [&'a [f64]],
    /// Scalar objective values (`len == n`).
    pub values: &'a [f64],
    /// Optional exact gradients (`len == n`, each slice of length `dim`).
    /// Pass `None` for value-only observations at this fidelity level.
    pub gradients: Option<&'a [&'a [f64]]>,
    /// Value observation noise variance ($\sigma_n^2 \ge 0$).
    pub value_noise: f64,
    /// Gradient observation noise variance ($\sigma_g^2 \ge 0$; ignored when `gradients` is `None`).
    pub grad_noise: f64,
}

impl<'a> FidelityObservations<'a> {
    /// Construct value-only observations for one fidelity level.
    #[inline]
    #[must_use]
    pub const fn values_only(points: &'a [&'a [f64]], values: &'a [f64], value_noise: f64) -> Self {
        Self {
            points,
            values,
            gradients: None,
            value_noise,
            grad_noise: 0.0,
        }
    }

    /// Construct joint value + exact gradient observations for one fidelity level.
    #[inline]
    #[must_use]
    pub const fn with_gradients(
        points: &'a [&'a [f64]],
        values: &'a [f64],
        gradients: &'a [&'a [f64]],
        value_noise: f64,
        grad_noise: f64,
    ) -> Self {
        Self {
            points,
            values,
            gradients: Some(gradients),
            value_noise,
            grad_noise,
        }
    }
}

/// Configuration for maximum-marginal-likelihood fitting of [`MultiFidelityGek`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MultiFidelityFitOptions {
    /// Shared kernel hyperparameter bounds, stopping tolerances, and noise options.
    pub base: GpFitOptions,
    /// Whether to jointly optimize the autoregressive scaling factor $\rho$ (default `true`).
    pub optimize_rho: bool,
    /// Lower bound on $\rho$ when `optimize_rho` is `true` (default `-10.0`).
    pub min_rho: f64,
    /// Upper bound on $\rho$ when `optimize_rho` is `true` (default `10.0`).
    pub max_rho: f64,
}

impl Default for MultiFidelityFitOptions {
    fn default() -> Self {
        Self {
            base: GpFitOptions::default(),
            optimize_rho: true,
            min_rho: -10.0,
            max_rho: 10.0,
        }
    }
}

impl MultiFidelityFitOptions {
    /// Set base GP fitting options.
    #[must_use]
    pub const fn with_base(mut self, base: GpFitOptions) -> Self {
        self.base = base;
        self
    }

    /// Enable or disable joint optimization of $\rho$ with bounds `[min_rho, max_rho]`.
    #[must_use]
    pub const fn with_rho_bounds(mut self, optimize_rho: bool, min_rho: f64, max_rho: f64) -> Self {
        self.optimize_rho = optimize_rho;
        self.min_rho = min_rho;
        self.max_rho = max_rho;
        self
    }

    fn validate(&self) -> Result<(), Error> {
        self.base.validate()?;

        if self.optimize_rho
            && (!self.min_rho.is_finite()
                || !self.max_rho.is_finite()
                || self.min_rho > self.max_rho)
        {
            return Err(Error::NonFinite);
        }

        Ok(())
    }
}

/// Exact analytical gradient of the profiled multi-fidelity log marginal
/// likelihood $\log p(\mathbf{y}_L, \mathbf{y}_H \mid X_L, X_H, \theta)$.
#[derive(Clone, Debug, PartialEq)]
pub struct MultiFidelityLmlGradient {
    /// $\partial \log p / \partial \rho$ (linear-space derivative with respect to $\rho$).
    pub d_rho: f64,
    /// Log-hyperparameter gradients for the low-fidelity kernel and low-fidelity noises.
    pub low: GpLmlGradient,
    /// Log-hyperparameter gradients for the discrepancy kernel and high-fidelity noises.
    pub discrepancy: GpLmlGradient,
}

/// Autoregressive Kennedy–O'Hagan Multi-Fidelity Gradient-Enhanced Kriging
/// (`Co-Kriging`) surrogate:
///
/// $$f_H(\mathbf{x}) = \rho \, f_L(\mathbf{x}) + \delta(\mathbf{x})$$
///
/// Fuses abundant low-fidelity evaluations (e.g. schematic / FastSPICE) with
/// scarce high-fidelity evaluations (e.g. post-layout PEX / 3D-EM) and optional
/// exact adjoint gradients at either or both fidelity levels, using GLS-profiled
/// prior means $(\hat{\mu}_L, \hat{\mu}_\delta)$ and exact block-structured SPD
/// covariance.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct MultiFidelityGek {
    pub(super) dim: usize,
    pub(super) n_low: usize,
    pub(super) n_high: usize,
    pub(super) low_has_grad: bool,
    pub(super) high_has_grad: bool,
    pub(super) rho: f64,
    pub(super) low_kernel: GpKernel,
    pub(super) discrepancy_kernel: GpKernel,
    pub(super) low_value_noise: f64,
    pub(super) low_grad_noise: f64,
    pub(super) high_value_noise: f64,
    pub(super) high_grad_noise: f64,
    pub(super) low_prior_mean: f64,
    pub(super) discrepancy_prior_mean: f64,
    pub(super) low_points: Vec<f64>,
    pub(super) high_points: Vec<f64>,
    pub(super) raw_observations: Vec<f64>,
    pub(super) chol_l: Vec<f64>,
    pub(super) alpha: Vec<f64>,
    pub(super) log_marginal_likelihood: f64,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for MultiFidelityGek {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(serde::Deserialize)]
        struct RawMfGek {
            dim: usize,
            n_low: usize,
            n_high: usize,
            low_has_grad: bool,
            high_has_grad: bool,
            rho: f64,
            low_kernel: GpKernel,
            discrepancy_kernel: GpKernel,
            low_value_noise: f64,
            low_grad_noise: f64,
            high_value_noise: f64,
            high_grad_noise: f64,
            low_prior_mean: f64,
            discrepancy_prior_mean: f64,
            low_points: Vec<f64>,
            high_points: Vec<f64>,
            raw_observations: Vec<f64>,
            chol_l: Vec<f64>,
            alpha: Vec<f64>,
            log_marginal_likelihood: f64,
        }

        let raw = RawMfGek::deserialize(deserializer)?;

        if raw.dim == 0
            || raw.n_low == 0
            || raw.n_high == 0
            || !raw.rho.is_finite()
            || !raw.low_value_noise.is_finite()
            || raw.low_value_noise < 0.0
            || !raw.low_grad_noise.is_finite()
            || raw.low_grad_noise < 0.0
            || !raw.high_value_noise.is_finite()
            || raw.high_value_noise < 0.0
            || !raw.high_grad_noise.is_finite()
            || raw.high_grad_noise < 0.0
            || !raw.low_prior_mean.is_finite()
            || !raw.discrepancy_prior_mean.is_finite()
            || !raw.log_marginal_likelihood.is_finite()
        {
            return Err(serde::de::Error::custom(
                "invalid MultiFidelityGek dimensions or scalar parameters",
            ));
        }

        raw.low_kernel
            .validate(raw.dim)
            .map_err(|_| serde::de::Error::custom("invalid MultiFidelityGek low_kernel"))?;
        raw.discrepancy_kernel
            .validate(raw.dim)
            .map_err(|_| serde::de::Error::custom("invalid MultiFidelityGek discrepancy_kernel"))?;

        let s_low = if raw.low_has_grad {
            raw.dim
                .checked_add(1)
                .ok_or_else(|| serde::de::Error::custom("dimension overflow"))?
        } else {
            1
        };
        let s_high = if raw.high_has_grad {
            raw.dim
                .checked_add(1)
                .ok_or_else(|| serde::de::Error::custom("dimension overflow"))?
        } else {
            1
        };
        let m_low = raw
            .n_low
            .checked_mul(s_low)
            .ok_or_else(|| serde::de::Error::custom("low observation count overflow"))?;
        let m_high = raw
            .n_high
            .checked_mul(s_high)
            .ok_or_else(|| serde::de::Error::custom("high observation count overflow"))?;
        let m_total = m_low
            .checked_add(m_high)
            .ok_or_else(|| serde::de::Error::custom("total observation count overflow"))?;
        let expected_low_pts = raw
            .n_low
            .checked_mul(raw.dim)
            .ok_or_else(|| serde::de::Error::custom("low points overflow"))?;
        let expected_high_pts = raw
            .n_high
            .checked_mul(raw.dim)
            .ok_or_else(|| serde::de::Error::custom("high points overflow"))?;
        let expected_mat = m_total
            .checked_mul(m_total)
            .ok_or_else(|| serde::de::Error::custom("covariance size overflow"))?;

        if raw.low_points.len() != expected_low_pts
            || raw.high_points.len() != expected_high_pts
            || raw.raw_observations.len() != m_total
            || raw.chol_l.len() != expected_mat
            || raw.alpha.len() != m_total
        {
            return Err(serde::de::Error::custom(
                "MultiFidelityGek buffer length mismatch",
            ));
        }

        if !raw.low_points.iter().all(|v| v.is_finite())
            || !raw.high_points.iter().all(|v| v.is_finite())
            || !raw.raw_observations.iter().all(|v| v.is_finite())
            || !raw.chol_l.iter().all(|v| v.is_finite())
            || !raw.alpha.iter().all(|v| v.is_finite())
        {
            return Err(serde::de::Error::custom(
                "non-finite entry in MultiFidelityGek state",
            ));
        }

        for i in 0..m_total {
            if raw.chol_l[i * m_total + i] <= 0.0 {
                return Err(serde::de::Error::custom(
                    "non-positive Cholesky diagonal in MultiFidelityGek",
                ));
            }
        }

        Ok(Self {
            dim: raw.dim,
            n_low: raw.n_low,
            n_high: raw.n_high,
            low_has_grad: raw.low_has_grad,
            high_has_grad: raw.high_has_grad,
            rho: raw.rho,
            low_kernel: raw.low_kernel,
            discrepancy_kernel: raw.discrepancy_kernel,
            low_value_noise: raw.low_value_noise,
            low_grad_noise: raw.low_grad_noise,
            high_value_noise: raw.high_value_noise,
            high_grad_noise: raw.high_grad_noise,
            low_prior_mean: raw.low_prior_mean,
            discrepancy_prior_mean: raw.discrepancy_prior_mean,
            low_points: raw.low_points,
            high_points: raw.high_points,
            raw_observations: raw.raw_observations,
            chol_l: raw.chol_l,
            alpha: raw.alpha,
            log_marginal_likelihood: raw.log_marginal_likelihood,
        })
    }
}

struct ValidatedMfInputs {
    dim: usize,
    n_low: usize,
    n_high: usize,
    low_has_grad: bool,
    high_has_grad: bool,
    low_points: Vec<f64>,
    high_points: Vec<f64>,
    raw_observations: Vec<f64>,
    low_value_noise: f64,
    low_grad_noise: f64,
    high_value_noise: f64,
    high_grad_noise: f64,
}

impl MultiFidelityGek {
    fn validate_fit_inputs(
        low: FidelityObservations<'_>,
        high: FidelityObservations<'_>,
        low_kernel: &GpKernel,
        discrepancy_kernel: &GpKernel,
        rho: f64,
    ) -> Result<ValidatedMfInputs, Error> {
        if !rho.is_finite()
            || !low.value_noise.is_finite()
            || low.value_noise < 0.0
            || !low.grad_noise.is_finite()
            || low.grad_noise < 0.0
            || !high.value_noise.is_finite()
            || high.value_noise < 0.0
            || !high.grad_noise.is_finite()
            || high.grad_noise < 0.0
        {
            return Err(Error::NonFinite);
        }

        let n_low = low.points.len();
        let n_high = high.points.len();

        if n_low == 0 || n_high == 0 {
            return Err(Error::Shape);
        }

        if low.values.len() != n_low {
            return Err(Error::SampleCount {
                expected: n_low,
                actual: low.values.len(),
            });
        }

        if high.values.len() != n_high {
            return Err(Error::SampleCount {
                expected: n_high,
                actual: high.values.len(),
            });
        }

        let dim = low.points[0].len();

        if dim == 0 {
            return Err(Error::Shape);
        }

        low_kernel.validate(dim)?;
        discrepancy_kernel.validate(dim)?;

        if let Some(lg) = low.gradients
            && lg.len() != n_low
        {
            return Err(Error::SampleCount {
                expected: n_low,
                actual: lg.len(),
            });
        }

        if let Some(hg) = high.gradients
            && hg.len() != n_high
        {
            return Err(Error::SampleCount {
                expected: n_high,
                actual: hg.len(),
            });
        }

        let low_has_grad = low.gradients.is_some();
        let high_has_grad = high.gradients.is_some();
        let s_low = if low_has_grad {
            dim.checked_add(1).ok_or(Error::Shape)?
        } else {
            1
        };
        let s_high = if high_has_grad {
            dim.checked_add(1).ok_or(Error::Shape)?
        } else {
            1
        };

        let m_low = n_low.checked_mul(s_low).ok_or(Error::Shape)?;
        let m_high = n_high.checked_mul(s_high).ok_or(Error::Shape)?;
        let m_total = m_low.checked_add(m_high).ok_or(Error::Shape)?;

        let mut low_points = Vec::with_capacity(n_low.checked_mul(dim).ok_or(Error::Shape)?);
        let mut high_points = Vec::with_capacity(n_high.checked_mul(dim).ok_or(Error::Shape)?);
        let mut raw_observations = Vec::with_capacity(m_total);

        for (i, (&pt, &val)) in low.points.iter().zip(low.values.iter()).enumerate() {
            if pt.len() != dim {
                return Err(Error::Shape);
            }

            if !val.is_finite() || !pt.iter().all(|c| c.is_finite()) {
                return Err(Error::NonFiniteSample { index: i });
            }

            low_points.extend_from_slice(pt);
            raw_observations.push(val);

            if let Some(lg) = low.gradients {
                let g = lg[i];

                if g.len() != dim {
                    return Err(Error::Shape);
                }

                if !g.iter().all(|c| c.is_finite()) {
                    return Err(Error::NonFiniteSample { index: i });
                }

                raw_observations.extend_from_slice(g);
            }
        }

        for (j, (&pt, &val)) in high.points.iter().zip(high.values.iter()).enumerate() {
            if pt.len() != dim {
                return Err(Error::Shape);
            }

            if !val.is_finite() || !pt.iter().all(|c| c.is_finite()) {
                return Err(Error::NonFiniteSample { index: n_low + j });
            }

            high_points.extend_from_slice(pt);
            raw_observations.push(val);

            if let Some(hg) = high.gradients {
                let g = hg[j];

                if g.len() != dim {
                    return Err(Error::Shape);
                }

                if !g.iter().all(|c| c.is_finite()) {
                    return Err(Error::NonFiniteSample { index: n_low + j });
                }

                raw_observations.extend_from_slice(g);
            }
        }

        Ok(ValidatedMfInputs {
            dim,
            n_low,
            n_high,
            low_has_grad,
            high_has_grad,
            low_points,
            high_points,
            raw_observations,
            low_value_noise: low.value_noise,
            low_grad_noise: if low_has_grad { low.grad_noise } else { 0.0 },
            high_value_noise: high.value_noise,
            high_grad_noise: if high_has_grad { high.grad_noise } else { 0.0 },
        })
    }

    /// Fit a [`MultiFidelityGek`] surrogate to low- and high-fidelity observations
    /// using fixed hyperparameters `(low_kernel, discrepancy_kernel, rho)`.
    ///
    /// # Errors
    ///
    /// Rejects empty or dimension-mismatched observations, non-finite inputs,
    /// invalid kernels or negative noises, or a non-SPD joint block covariance.
    pub fn fit(
        low: FidelityObservations<'_>,
        high: FidelityObservations<'_>,
        low_kernel: GpKernel,
        discrepancy_kernel: GpKernel,
        rho: f64,
    ) -> Result<Self, Error> {
        let inp = Self::validate_fit_inputs(low, high, &low_kernel, &discrepancy_kernel, rho)?;
        let full_s = inp.dim + 1;
        let s_low = if inp.low_has_grad { full_s } else { 1 };
        let s_high = if inp.high_has_grad { full_s } else { 1 };
        let m = inp.n_low * s_low + inp.n_high * s_high;
        let mm = m.checked_mul(m).ok_or(Error::Shape)?;

        let (low_inv_l, low_inv_l2) = low_kernel.inv_length_scales(inp.dim);
        let (disc_inv_l, disc_inv_l2) = discrepancy_kernel.inv_length_scales(inp.dim);

        let mut gram = vec![0.0_f64; mm];
        let mut chol_l = vec![0.0_f64; mm];
        let mut inv_diag = vec![0.0_f64; m];
        let mut block_l = vec![0.0_f64; full_s * full_s];
        let mut block_d = vec![0.0_f64; full_s * full_s];
        let mut g_buf = vec![0.0_f64; inp.dim];
        let mut h0 = vec![0.0_f64; m];
        let mut h1 = vec![0.0_f64; m];
        let mut u0 = vec![0.0_f64; m];
        let mut u1 = vec![0.0_f64; m];
        let mut uy = vec![0.0_f64; m];
        let mut tmp = vec![0.0_f64; m];
        let mut alpha = vec![0.0_f64; m];

        let data = MfDataView {
            dim: inp.dim,
            n_low: inp.n_low,
            n_high: inp.n_high,
            low_has_grad: inp.low_has_grad,
            high_has_grad: inp.high_has_grad,
            low_points: &inp.low_points,
            high_points: &inp.high_points,
            raw_observations: &inp.raw_observations,
        };
        let params = MfModelParams {
            low: PrecomputedKernel {
                family: low_kernel.family(),
                var: low_kernel.variance(),
                is_ard: low_kernel.is_ard(),
                inv_l: &low_inv_l,
                inv_l2: &low_inv_l2,
            },
            disc: PrecomputedKernel {
                family: discrepancy_kernel.family(),
                var: discrepancy_kernel.variance(),
                is_ard: discrepancy_kernel.is_ard(),
                inv_l: &disc_inv_l,
                inv_l2: &disc_inv_l2,
            },
            rho,
            low_value_noise: inp.low_value_noise,
            low_grad_noise: inp.low_grad_noise,
            high_value_noise: inp.high_value_noise,
            high_grad_noise: inp.high_grad_noise,
        };
        let mut scratch = MfFactorScratch {
            block_l: &mut block_l,
            block_d: &mut block_d,
            g_buf: &mut g_buf,
            gram: &mut gram,
            chol_l: &mut chol_l,
            inv_diag: &mut inv_diag,
            h0: &mut h0,
            h1: &mut h1,
            u0: &mut u0,
            u1: &mut u1,
            uy: &mut uy,
            tmp: &mut tmp,
            alpha: &mut alpha,
        };
        let (low_prior_mean, discrepancy_prior_mean, log_marginal_likelihood) =
            factor_mf_gram_into(data, params, &mut scratch)?;

        Ok(Self {
            dim: inp.dim,
            n_low: inp.n_low,
            n_high: inp.n_high,
            low_has_grad: inp.low_has_grad,
            high_has_grad: inp.high_has_grad,
            rho,
            low_kernel,
            discrepancy_kernel,
            low_value_noise: inp.low_value_noise,
            low_grad_noise: inp.low_grad_noise,
            high_value_noise: inp.high_value_noise,
            high_grad_noise: inp.high_grad_noise,
            low_prior_mean,
            discrepancy_prior_mean,
            low_points: inp.low_points,
            high_points: inp.high_points,
            raw_observations: inp.raw_observations,
            chol_l,
            alpha,
            log_marginal_likelihood,
        })
    }

    /// Fit a [`MultiFidelityGek`] surrogate by maximizing the exact profiled joint
    /// log marginal likelihood over `(rho, low_kernel, discrepancy_kernel)` (and
    /// optionally observation noises) using bounded L-BFGS.
    ///
    /// # Errors
    ///
    /// Rejects invalid observations, options, initial kernels, or non-SPD initial covariance.
    pub fn fit_mle(
        low: FidelityObservations<'_>,
        high: FidelityObservations<'_>,
        initial_low_kernel: GpKernel,
        initial_discrepancy_kernel: GpKernel,
        initial_rho: f64,
        options: MultiFidelityFitOptions,
    ) -> Result<Self, Error> {
        options.validate()?;

        let inp = Self::validate_fit_inputs(
            low,
            high,
            &initial_low_kernel,
            &initial_discrepancy_kernel,
            initial_rho,
        )?;
        let full_s = inp.dim + 1;
        let s_low = if inp.low_has_grad { full_s } else { 1 };
        let s_high = if inp.high_has_grad { full_s } else { 1 };
        let m = inp.n_low * s_low + inp.n_high * s_high;
        let mm = m.checked_mul(m).ok_or(Error::Shape)?;

        let n_ls_low = initial_low_kernel.length_scale_count();
        let n_ls_disc = initial_discrepancy_kernel.length_scale_count();
        let opt_rho = options.optimize_rho;
        let opt_noise = options.base.optimize_noise;

        let mut theta = Vec::new();
        let mut lo = Vec::new();
        let mut hi = Vec::new();

        if opt_rho {
            theta.push(initial_rho);
            lo.push(options.min_rho);
            hi.push(options.max_rho);
        }

        // Low kernel: log(var), log(ls...).
        theta.push(initial_low_kernel.variance().ln());
        lo.push(options.base.min_variance.ln());
        hi.push(options.base.max_variance.ln());

        for k in 0..n_ls_low {
            theta.push(initial_low_kernel.length_scale_at(k).ln());
            lo.push(options.base.min_length_scale.ln());
            hi.push(options.base.max_length_scale.ln());
        }

        // Discrepancy kernel: log(var), log(ls...).
        theta.push(initial_discrepancy_kernel.variance().ln());
        lo.push(options.base.min_variance.ln());
        hi.push(options.base.max_variance.ln());

        for k in 0..n_ls_disc {
            theta.push(initial_discrepancy_kernel.length_scale_at(k).ln());
            lo.push(options.base.min_length_scale.ln());
            hi.push(options.base.max_length_scale.ln());
        }

        if opt_noise {
            theta.push(inp.low_value_noise.max(options.base.min_noise).ln());
            lo.push(options.base.min_noise.ln());
            hi.push(options.base.max_noise.ln());

            if inp.low_has_grad {
                theta.push(inp.low_grad_noise.max(options.base.min_noise).ln());
                lo.push(options.base.min_noise.ln());
                hi.push(options.base.max_noise.ln());
            }

            theta.push(inp.high_value_noise.max(options.base.min_noise).ln());
            lo.push(options.base.min_noise.ln());
            hi.push(options.base.max_noise.ln());

            if inp.high_has_grad {
                theta.push(inp.high_grad_noise.max(options.base.min_noise).ln());
                lo.push(options.base.min_noise.ln());
                hi.push(options.base.max_noise.ln());
            }
        }

        let mut ws = MfGekLmlWorkspace {
            dim: inp.dim,
            n_low: inp.n_low,
            n_high: inp.n_high,
            m,
            low_has_grad: inp.low_has_grad,
            high_has_grad: inp.high_has_grad,
            low_family: initial_low_kernel.family(),
            low_is_ard: initial_low_kernel.is_ard(),
            disc_family: initial_discrepancy_kernel.family(),
            disc_is_ard: initial_discrepancy_kernel.is_ard(),
            n_ls_low,
            n_ls_disc,
            opt_rho,
            opt_noise,
            initial_rho,
            initial_low_vn: inp.low_value_noise,
            initial_low_gn: inp.low_grad_noise,
            initial_high_vn: inp.high_value_noise,
            initial_high_gn: inp.high_grad_noise,
            low_points: inp.low_points,
            high_points: inp.high_points,
            raw_observations: inp.raw_observations,
            gram: vec![0.0_f64; mm],
            chol_l: vec![0.0_f64; mm],
            inv_diag: vec![0.0_f64; m],
            h0: vec![0.0_f64; m],
            h1: vec![0.0_f64; m],
            u0: vec![0.0_f64; m],
            u1: vec![0.0_f64; m],
            uy: vec![0.0_f64; m],
            tmp: vec![0.0_f64; m],
            alpha: vec![0.0_f64; m],
            w: vec![0.0_f64; mm],
            block_l: vec![0.0_f64; full_s * full_s],
            block_d: vec![0.0_f64; full_s * full_s],
            g_buf: vec![0.0_f64; inp.dim],
            low_inv_l: vec![0.0_f64; inp.dim],
            low_inv_l2: vec![0.0_f64; inp.dim],
            disc_inv_l: vec![0.0_f64; inp.dim],
            disc_inv_l2: vec![0.0_f64; inp.dim],
            low_ls_buf: vec![0.0_f64; n_ls_low],
            disc_ls_buf: vec![0.0_f64; n_ls_disc],
            low_d_ls: vec![0.0_f64; n_ls_low],
            disc_d_ls: vec![0.0_f64; n_ls_disc],
            lml_scratch: GekLmlScratch::new(inp.dim),
            rho: initial_rho,
            low_var: initial_low_kernel.variance(),
            disc_var: initial_discrepancy_kernel.variance(),
            low_vn: inp.low_value_noise,
            low_gn: inp.low_grad_noise,
            high_vn: inp.high_value_noise,
            high_gn: inp.high_grad_noise,
            low_prior_mean: 0.0,
            discrepancy_prior_mean: 0.0,
            lml: 0.0,
        };

        let _ = maximize_lml_lbfgs(theta, &lo, &hi, &options.base, &mut ws)?;

        let low_kernel = initial_low_kernel.with_params(ws.low_var, &ws.low_ls_buf);
        let discrepancy_kernel =
            initial_discrepancy_kernel.with_params(ws.disc_var, &ws.disc_ls_buf);

        Ok(Self {
            dim: ws.dim,
            n_low: ws.n_low,
            n_high: ws.n_high,
            low_has_grad: ws.low_has_grad,
            high_has_grad: ws.high_has_grad,
            rho: ws.rho,
            low_kernel,
            discrepancy_kernel,
            low_value_noise: ws.low_vn,
            low_grad_noise: ws.low_gn,
            high_value_noise: ws.high_vn,
            high_grad_noise: ws.high_gn,
            low_prior_mean: ws.low_prior_mean,
            discrepancy_prior_mean: ws.discrepancy_prior_mean,
            low_points: ws.low_points,
            high_points: ws.high_points,
            raw_observations: ws.raw_observations,
            chol_l: ws.chol_l,
            alpha: ws.alpha,
            log_marginal_likelihood: ws.lml,
        })
    }

    /// Input space dimension `d`.
    #[inline]
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Number of low-fidelity training sites.
    #[inline]
    #[must_use]
    pub const fn low_len(&self) -> usize {
        self.n_low
    }

    /// Number of high-fidelity training sites.
    #[inline]
    #[must_use]
    pub const fn high_len(&self) -> usize {
        self.n_high
    }

    /// Whether low-fidelity gradient observations are conditioned on.
    #[inline]
    #[must_use]
    pub const fn has_low_gradients(&self) -> bool {
        self.low_has_grad
    }

    /// Whether high-fidelity gradient observations are conditioned on.
    #[inline]
    #[must_use]
    pub const fn has_high_gradients(&self) -> bool {
        self.high_has_grad
    }

    /// Autoregressive correlation scaling factor $\rho$.
    #[inline]
    #[must_use]
    pub const fn rho(&self) -> f64 {
        self.rho
    }

    /// Borrow the low-fidelity covariance kernel $k_L$.
    #[inline]
    #[must_use]
    pub const fn low_kernel(&self) -> &GpKernel {
        &self.low_kernel
    }

    /// Borrow the discrepancy covariance kernel $k_\delta$.
    #[inline]
    #[must_use]
    pub const fn discrepancy_kernel(&self) -> &GpKernel {
        &self.discrepancy_kernel
    }

    /// GLS-profiled low-fidelity prior mean $\hat{\mu}_L$.
    #[inline]
    #[must_use]
    pub const fn low_prior_mean(&self) -> f64 {
        self.low_prior_mean
    }

    /// GLS-profiled discrepancy prior mean $\hat{\mu}_\delta$.
    #[inline]
    #[must_use]
    pub const fn discrepancy_prior_mean(&self) -> f64 {
        self.discrepancy_prior_mean
    }

    /// Row-major `m × m` lower Cholesky factor $L$ of the joint block covariance matrix.
    #[inline]
    #[must_use]
    pub fn cholesky_factor(&self) -> &[f64] {
        &self.chol_l
    }

    /// Dual weight vector $\boldsymbol{\alpha}$ of length `m`.
    #[inline]
    #[must_use]
    pub fn alpha(&self) -> &[f64] {
        &self.alpha
    }

    /// Profiled joint log marginal likelihood $\log p(\mathbf{y}_L, \mathbf{y}_H \mid X_L, X_H)$.
    #[inline]
    #[must_use]
    pub const fn log_marginal_likelihood(&self) -> f64 {
        self.log_marginal_likelihood
    }
}

#[derive(Clone, Copy)]
pub(super) struct MfDataView<'a> {
    pub(super) dim: usize,
    pub(super) n_low: usize,
    pub(super) n_high: usize,
    pub(super) low_has_grad: bool,
    pub(super) high_has_grad: bool,
    pub(super) low_points: &'a [f64],
    pub(super) high_points: &'a [f64],
    pub(super) raw_observations: &'a [f64],
}

#[derive(Clone, Copy)]
pub(super) struct MfModelParams<'a> {
    pub(super) low: PrecomputedKernel<'a>,
    pub(super) disc: PrecomputedKernel<'a>,
    pub(super) rho: f64,
    pub(super) low_value_noise: f64,
    pub(super) low_grad_noise: f64,
    pub(super) high_value_noise: f64,
    pub(super) high_grad_noise: f64,
}

struct MfFactorScratch<'a> {
    block_l: &'a mut [f64],
    block_d: &'a mut [f64],
    g_buf: &'a mut [f64],
    gram: &'a mut [f64],
    chol_l: &'a mut [f64],
    inv_diag: &'a mut [f64],
    h0: &'a mut [f64],
    h1: &'a mut [f64],
    u0: &'a mut [f64],
    u1: &'a mut [f64],
    uy: &'a mut [f64],
    tmp: &'a mut [f64],
    alpha: &'a mut [f64],
}

fn factor_mf_gram_into(
    data: MfDataView<'_>,
    params: MfModelParams<'_>,
    scratch: &mut MfFactorScratch<'_>,
) -> Result<(f64, f64, f64), Error> {
    let MfDataView {
        dim,
        n_low,
        n_high,
        low_has_grad,
        high_has_grad,
        low_points,
        high_points,
        raw_observations,
    } = data;
    let MfModelParams {
        low: low_kern,
        disc: disc_kern,
        rho,
        low_value_noise,
        low_grad_noise,
        high_value_noise,
        high_grad_noise,
    } = params;
    let full_s = dim + 1;
    let s_low = if low_has_grad { full_s } else { 1 };
    let s_high = if high_has_grad { full_s } else { 1 };
    let m_low = n_low * s_low;
    let m_high = n_high * s_high;
    let m = m_low + m_high;
    let rho2 = rho * rho;

    // 1. Low-Low block: B_L(x_L, x_L) + low noise.
    for i in 0..n_low {
        let pi = &low_points[i * dim..(i + 1) * dim];
        let row0 = i * s_low;

        for j in i..n_low {
            let pj = &low_points[j * dim..(j + 1) * dim];
            let col0 = j * s_low;

            if low_has_grad {
                GpKernel::eval_gek_block_precomputed(
                    low_kern,
                    pi,
                    pj,
                    scratch.block_l,
                    scratch.g_buf,
                );
            } else {
                scratch.block_l[0] = GpKernel::eval_precomputed(
                    low_kern.family,
                    low_kern.var,
                    low_kern.inv_l,
                    pi,
                    pj,
                );
            }

            if i == j {
                for r in 0..s_low {
                    for c in 0..s_low {
                        let mut val = scratch.block_l[r * full_s + c];

                        if r == c {
                            val += if r == 0 {
                                low_value_noise
                            } else {
                                low_grad_noise
                            };
                        }

                        scratch.gram[(row0 + r) * m + (col0 + c)] = val;
                    }
                }
            } else {
                for r in 0..s_low {
                    for c in 0..s_low {
                        let val = scratch.block_l[r * full_s + c];
                        scratch.gram[(row0 + r) * m + (col0 + c)] = val;
                        scratch.gram[(col0 + c) * m + (row0 + r)] = val;
                    }
                }
            }
        }
    }

    // 2. Low-High cross block (and High-Low transpose): rho * B_L(x_L, x_H).
    for i in 0..n_low {
        let pi = &low_points[i * dim..(i + 1) * dim];
        let row0 = i * s_low;

        for j in 0..n_high {
            let pj = &high_points[j * dim..(j + 1) * dim];
            let col0 = m_low + j * s_high;

            if low_has_grad || high_has_grad {
                GpKernel::eval_gek_block_precomputed(
                    low_kern,
                    pi,
                    pj,
                    scratch.block_l,
                    scratch.g_buf,
                );
            } else {
                scratch.block_l[0] = GpKernel::eval_precomputed(
                    low_kern.family,
                    low_kern.var,
                    low_kern.inv_l,
                    pi,
                    pj,
                );
            }

            for r in 0..s_low {
                for c in 0..s_high {
                    let val = rho * scratch.block_l[r * full_s + c];
                    scratch.gram[(row0 + r) * m + (col0 + c)] = val;
                    scratch.gram[(col0 + c) * m + (row0 + r)] = val;
                }
            }
        }
    }

    // 3. High-High block: rho^2 * B_L(x_H, x_H) + B_delta(x_H, x_H) + high noise.
    for i in 0..n_high {
        let pi = &high_points[i * dim..(i + 1) * dim];
        let row0 = m_low + i * s_high;

        for j in i..n_high {
            let pj = &high_points[j * dim..(j + 1) * dim];
            let col0 = m_low + j * s_high;

            if high_has_grad {
                GpKernel::eval_gek_block_precomputed(
                    low_kern,
                    pi,
                    pj,
                    scratch.block_l,
                    scratch.g_buf,
                );
                GpKernel::eval_gek_block_precomputed(
                    disc_kern,
                    pi,
                    pj,
                    scratch.block_d,
                    scratch.g_buf,
                );
            } else {
                scratch.block_l[0] = GpKernel::eval_precomputed(
                    low_kern.family,
                    low_kern.var,
                    low_kern.inv_l,
                    pi,
                    pj,
                );
                scratch.block_d[0] = GpKernel::eval_precomputed(
                    disc_kern.family,
                    disc_kern.var,
                    disc_kern.inv_l,
                    pi,
                    pj,
                );
            }

            if i == j {
                for r in 0..s_high {
                    for c in 0..s_high {
                        let idx = r * full_s + c;
                        let mut val = rho2 * scratch.block_l[idx] + scratch.block_d[idx];

                        if r == c {
                            val += if r == 0 {
                                high_value_noise
                            } else {
                                high_grad_noise
                            };
                        }

                        scratch.gram[(row0 + r) * m + (col0 + c)] = val;
                    }
                }
            } else {
                for r in 0..s_high {
                    for c in 0..s_high {
                        let idx = r * full_s + c;
                        let val = rho2 * scratch.block_l[idx] + scratch.block_d[idx];
                        scratch.gram[(row0 + r) * m + (col0 + c)] = val;
                        scratch.gram[(col0 + c) * m + (row0 + r)] = val;
                    }
                }
            }
        }
    }

    cholesky_lower_into(m, scratch.gram, scratch.chol_l)?;
    fill_inv_chol_diag(m, scratch.chol_l, scratch.inv_diag);

    // Generalized least squares (GLS) exact profiled prior means (mu_L, mu_delta):
    // H = [h0, h1], where h0 = [1 on low values, rho on high values], h1 = [1 on high values].
    scratch.h0.fill(0.0);
    scratch.h1.fill(0.0);

    for i in 0..n_low {
        scratch.h0[i * s_low] = 1.0;
    }

    for j in 0..n_high {
        let idx = m_low + j * s_high;
        scratch.h0[idx] = rho;
        scratch.h1[idx] = 1.0;
    }

    solve_lower_inv_diag(m, scratch.chol_l, scratch.inv_diag, scratch.h0, scratch.u0);
    solve_lower_inv_diag(m, scratch.chol_l, scratch.inv_diag, scratch.h1, scratch.u1);
    solve_lower_inv_diag(
        m,
        scratch.chol_l,
        scratch.inv_diag,
        raw_observations,
        scratch.uy,
    );

    let a00: f64 = scratch.u0.iter().map(|&v| v * v).sum();
    let a01: f64 = scratch
        .u0
        .iter()
        .zip(scratch.u1.iter())
        .map(|(&x, &y)| x * y)
        .sum();
    let a11: f64 = scratch.u1.iter().map(|&v| v * v).sum();
    let b0: f64 = scratch
        .u0
        .iter()
        .zip(scratch.uy.iter())
        .map(|(&x, &y)| x * y)
        .sum();
    let b1: f64 = scratch
        .u1
        .iter()
        .zip(scratch.uy.iter())
        .map(|(&x, &y)| x * y)
        .sum();

    let det = a00 * a11 - a01 * a01;

    if !det.is_finite() || det <= 0.0 {
        return Err(Error::Shape);
    }

    let low_prior_mean = (a11 * b0 - a01 * b1) / det;
    let discrepancy_prior_mean = (a00 * b1 - a01 * b0) / det;

    // tmp = L^{-1} (y - mu_L h0 - mu_delta h1) = uy - mu_L u0 - mu_delta u1.
    for i in 0..m {
        scratch.tmp[i] =
            scratch.uy[i] - low_prior_mean * scratch.u0[i] - discrepancy_prior_mean * scratch.u1[i];
    }

    solve_upper_transpose_inv_diag(
        m,
        scratch.chol_l,
        scratch.inv_diag,
        scratch.tmp,
        scratch.alpha,
    );

    let data_fit: f64 = scratch.tmp.iter().map(|&v| v * v).sum();
    let mut log_det_half = 0.0_f64;

    for i in 0..m {
        log_det_half += scratch.chol_l[i * m + i].ln();
    }

    let lml = -0.5 * data_fit - log_det_half - 0.5 * (m as f64) * core::f64::consts::TAU.ln();

    Ok((low_prior_mean, discrepancy_prior_mean, lml))
}

struct MfGekLmlWorkspace {
    dim: usize,
    n_low: usize,
    n_high: usize,
    m: usize,
    low_has_grad: bool,
    high_has_grad: bool,
    low_family: KernelFamily,
    low_is_ard: bool,
    disc_family: KernelFamily,
    disc_is_ard: bool,
    n_ls_low: usize,
    n_ls_disc: usize,
    opt_rho: bool,
    opt_noise: bool,
    initial_rho: f64,
    initial_low_vn: f64,
    initial_low_gn: f64,
    initial_high_vn: f64,
    initial_high_gn: f64,
    low_points: Vec<f64>,
    high_points: Vec<f64>,
    raw_observations: Vec<f64>,
    gram: Vec<f64>,
    chol_l: Vec<f64>,
    inv_diag: Vec<f64>,
    h0: Vec<f64>,
    h1: Vec<f64>,
    u0: Vec<f64>,
    u1: Vec<f64>,
    uy: Vec<f64>,
    tmp: Vec<f64>,
    alpha: Vec<f64>,
    w: Vec<f64>,
    block_l: Vec<f64>,
    block_d: Vec<f64>,
    g_buf: Vec<f64>,
    low_inv_l: Vec<f64>,
    low_inv_l2: Vec<f64>,
    disc_inv_l: Vec<f64>,
    disc_inv_l2: Vec<f64>,
    low_ls_buf: Vec<f64>,
    disc_ls_buf: Vec<f64>,
    low_d_ls: Vec<f64>,
    disc_d_ls: Vec<f64>,
    lml_scratch: GekLmlScratch,
    rho: f64,
    low_var: f64,
    disc_var: f64,
    low_vn: f64,
    low_gn: f64,
    high_vn: f64,
    high_gn: f64,
    low_prior_mean: f64,
    discrepancy_prior_mean: f64,
    lml: f64,
}

impl LmlObjective for MfGekLmlWorkspace {
    fn eval_value(&mut self, theta: &[f64]) -> Result<f64, Error> {
        let mut idx = 0_usize;

        self.rho = if self.opt_rho {
            let r = theta[idx];
            idx += 1;
            r
        } else {
            self.initial_rho
        };

        self.low_var = theta[idx].exp();
        idx += 1;

        for (slot, &log_l) in self
            .low_ls_buf
            .iter_mut()
            .zip(&theta[idx..idx + self.n_ls_low])
        {
            *slot = log_l.exp();
        }

        idx += self.n_ls_low;

        self.disc_var = theta[idx].exp();
        idx += 1;

        for (slot, &log_l) in self
            .disc_ls_buf
            .iter_mut()
            .zip(&theta[idx..idx + self.n_ls_disc])
        {
            *slot = log_l.exp();
        }

        idx += self.n_ls_disc;

        if self.opt_noise {
            self.low_vn = theta[idx].exp();
            idx += 1;

            self.low_gn = if self.low_has_grad {
                let v = theta[idx].exp();
                idx += 1;
                v
            } else {
                0.0
            };

            self.high_vn = theta[idx].exp();
            idx += 1;

            self.high_gn = if self.high_has_grad {
                theta[idx].exp()
            } else {
                0.0
            };
        } else {
            self.low_vn = self.initial_low_vn;
            self.low_gn = self.initial_low_gn;
            self.high_vn = self.initial_high_vn;
            self.high_gn = self.initial_high_gn;
        }

        GpKernel::fill_inv_length_scales_from_slice(
            self.low_is_ard,
            &self.low_ls_buf,
            &mut self.low_inv_l,
            &mut self.low_inv_l2,
        );
        GpKernel::fill_inv_length_scales_from_slice(
            self.disc_is_ard,
            &self.disc_ls_buf,
            &mut self.disc_inv_l,
            &mut self.disc_inv_l2,
        );

        let data = MfDataView {
            dim: self.dim,
            n_low: self.n_low,
            n_high: self.n_high,
            low_has_grad: self.low_has_grad,
            high_has_grad: self.high_has_grad,
            low_points: &self.low_points,
            high_points: &self.high_points,
            raw_observations: &self.raw_observations,
        };
        let params = MfModelParams {
            low: PrecomputedKernel {
                family: self.low_family,
                var: self.low_var,
                is_ard: self.low_is_ard,
                inv_l: &self.low_inv_l,
                inv_l2: &self.low_inv_l2,
            },
            disc: PrecomputedKernel {
                family: self.disc_family,
                var: self.disc_var,
                is_ard: self.disc_is_ard,
                inv_l: &self.disc_inv_l,
                inv_l2: &self.disc_inv_l2,
            },
            rho: self.rho,
            low_value_noise: self.low_vn,
            low_grad_noise: self.low_gn,
            high_value_noise: self.high_vn,
            high_grad_noise: self.high_gn,
        };
        let mut scratch = MfFactorScratch {
            block_l: &mut self.block_l,
            block_d: &mut self.block_d,
            g_buf: &mut self.g_buf,
            gram: &mut self.gram,
            chol_l: &mut self.chol_l,
            inv_diag: &mut self.inv_diag,
            h0: &mut self.h0,
            h1: &mut self.h1,
            u0: &mut self.u0,
            u1: &mut self.u1,
            uy: &mut self.uy,
            tmp: &mut self.tmp,
            alpha: &mut self.alpha,
        };
        let (mu_l, mu_d, lml) = factor_mf_gram_into(data, params, &mut scratch)?;

        self.low_prior_mean = mu_l;
        self.discrepancy_prior_mean = mu_d;
        self.lml = lml;

        Ok(lml)
    }

    fn eval_grad(&mut self, _theta: &[f64], grad: &mut [f64]) {
        build_lml_weight_matrix_into(
            self.m,
            &self.chol_l,
            &self.alpha,
            &self.inv_diag,
            &mut self.tmp,
            &mut self.w,
        );

        let data = MfDataView {
            dim: self.dim,
            n_low: self.n_low,
            n_high: self.n_high,
            low_has_grad: self.low_has_grad,
            high_has_grad: self.high_has_grad,
            low_points: &self.low_points,
            high_points: &self.high_points,
            raw_observations: &self.raw_observations,
        };
        let params = MfModelParams {
            low: PrecomputedKernel {
                family: self.low_family,
                var: self.low_var,
                is_ard: self.low_is_ard,
                inv_l: &self.low_inv_l,
                inv_l2: &self.low_inv_l2,
            },
            disc: PrecomputedKernel {
                family: self.disc_family,
                var: self.disc_var,
                is_ard: self.disc_is_ard,
                inv_l: &self.disc_inv_l,
                inv_l2: &self.disc_inv_l2,
            },
            rho: self.rho,
            low_value_noise: self.low_vn,
            low_grad_noise: self.low_gn,
            high_value_noise: self.high_vn,
            high_grad_noise: self.high_gn,
        };
        let scalars = compute_mf_lml_gradient_into(
            data,
            params,
            self.low_prior_mean,
            &self.alpha,
            &self.w,
            &mut self.lml_scratch,
            (&mut self.low_d_ls, &mut self.disc_d_ls),
        );

        let mut idx = 0_usize;

        if self.opt_rho {
            grad[idx] = scalars.d_rho;
            idx += 1;
        }

        grad[idx] = scalars.low_d_var;
        idx += 1;
        grad[idx..idx + self.n_ls_low].copy_from_slice(&self.low_d_ls);
        idx += self.n_ls_low;

        grad[idx] = scalars.disc_d_var;
        idx += 1;
        grad[idx..idx + self.n_ls_disc].copy_from_slice(&self.disc_d_ls);
        idx += self.n_ls_disc;

        if self.opt_noise {
            grad[idx] = scalars.low_d_vnoise;
            idx += 1;

            if self.low_has_grad {
                grad[idx] = scalars.low_d_gnoise;
                idx += 1;
            }

            grad[idx] = scalars.high_d_vnoise;
            idx += 1;

            if self.high_has_grad {
                grad[idx] = scalars.high_d_gnoise;
            }
        }
    }
}

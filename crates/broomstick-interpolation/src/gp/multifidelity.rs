use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Arithmetic as _, Elementary as _, Float as _};

use crate::Error;

use super::fit::{cholesky_lower, maximize_lml_lbfgs, solve_lower, solve_upper_transpose};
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

impl MultiFidelityGek {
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

        Self::from_validated(
            dim,
            n_low,
            n_high,
            low_has_grad,
            high_has_grad,
            low_points,
            high_points,
            raw_observations,
            low_kernel,
            discrepancy_kernel,
            rho,
            low.value_noise,
            if low_has_grad { low.grad_noise } else { 0.0 },
            high.value_noise,
            if high_has_grad { high.grad_noise } else { 0.0 },
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn from_validated(
        dim: usize,
        n_low: usize,
        n_high: usize,
        low_has_grad: bool,
        high_has_grad: bool,
        low_points: Vec<f64>,
        high_points: Vec<f64>,
        raw_observations: Vec<f64>,
        low_kernel: GpKernel,
        discrepancy_kernel: GpKernel,
        rho: f64,
        low_value_noise: f64,
        low_grad_noise: f64,
        high_value_noise: f64,
        high_grad_noise: f64,
    ) -> Result<Self, Error> {
        let full_s = dim + 1;
        let s_low = if low_has_grad { full_s } else { 1 };
        let s_high = if high_has_grad { full_s } else { 1 };
        let m_low = n_low * s_low;
        let m_high = n_high * s_high;
        let m = m_low + m_high;

        let mut gram = vec![0.0_f64; m.checked_mul(m).ok_or(Error::Shape)?];
        let mut block_l = vec![0.0_f64; full_s * full_s];
        let mut block_d = vec![0.0_f64; full_s * full_s];
        let mut u_buf = vec![0.0_f64; dim];
        let mut g_buf = vec![0.0_f64; dim];
        let rho2 = rho * rho;

        // 1. Low-Low block: B_L(x_L, x_L) + low noise.
        for i in 0..n_low {
            let pi = &low_points[i * dim..(i + 1) * dim];
            let row0 = i * s_low;

            for j in i..n_low {
                let pj = &low_points[j * dim..(j + 1) * dim];
                let col0 = j * s_low;

                if low_has_grad {
                    low_kernel.eval_gek_block(pi, pj, &mut block_l, &mut u_buf, &mut g_buf);
                } else {
                    block_l[0] = low_kernel.eval(pi, pj);
                }

                if i == j {
                    for r in 0..s_low {
                        for c in 0..s_low {
                            let mut val = block_l[r * full_s + c];

                            if r == c {
                                val += if r == 0 {
                                    low_value_noise
                                } else {
                                    low_grad_noise
                                };
                            }

                            gram[(row0 + r) * m + (col0 + c)] = val;
                        }
                    }
                } else {
                    for r in 0..s_low {
                        for c in 0..s_low {
                            let val = block_l[r * full_s + c];
                            gram[(row0 + r) * m + (col0 + c)] = val;
                            gram[(col0 + c) * m + (row0 + r)] = val;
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
                    low_kernel.eval_gek_block(pi, pj, &mut block_l, &mut u_buf, &mut g_buf);
                } else {
                    block_l[0] = low_kernel.eval(pi, pj);
                }

                for r in 0..s_low {
                    for c in 0..s_high {
                        let val = rho * block_l[r * full_s + c];
                        gram[(row0 + r) * m + (col0 + c)] = val;
                        gram[(col0 + c) * m + (row0 + r)] = val;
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
                    low_kernel.eval_gek_block(pi, pj, &mut block_l, &mut u_buf, &mut g_buf);
                    discrepancy_kernel.eval_gek_block(pi, pj, &mut block_d, &mut u_buf, &mut g_buf);
                } else {
                    block_l[0] = low_kernel.eval(pi, pj);
                    block_d[0] = discrepancy_kernel.eval(pi, pj);
                }

                if i == j {
                    for r in 0..s_high {
                        for c in 0..s_high {
                            let idx = r * full_s + c;
                            let mut val = rho2 * block_l[idx] + block_d[idx];

                            if r == c {
                                val += if r == 0 {
                                    high_value_noise
                                } else {
                                    high_grad_noise
                                };
                            }

                            gram[(row0 + r) * m + (col0 + c)] = val;
                        }
                    }
                } else {
                    for r in 0..s_high {
                        for c in 0..s_high {
                            let idx = r * full_s + c;
                            let val = rho2 * block_l[idx] + block_d[idx];
                            gram[(row0 + r) * m + (col0 + c)] = val;
                            gram[(col0 + c) * m + (row0 + r)] = val;
                        }
                    }
                }
            }
        }

        let chol_l = cholesky_lower(m, &gram)?;

        // Generalized least squares (GLS) exact profiled prior means (mu_L, mu_delta):
        // H = [h0, h1], where h0 = [1 on low values, rho on high values], h1 = [1 on high values].
        let mut h0 = vec![0.0_f64; m];
        let mut h1 = vec![0.0_f64; m];

        for i in 0..n_low {
            h0[i * s_low] = 1.0;
        }

        for j in 0..n_high {
            let idx = m_low + j * s_high;
            h0[idx] = rho;
            h1[idx] = 1.0;
        }

        let mut u0 = vec![0.0_f64; m];
        let mut u1 = vec![0.0_f64; m];
        let mut uy = vec![0.0_f64; m];

        solve_lower(m, &chol_l, &h0, &mut u0);
        solve_lower(m, &chol_l, &h1, &mut u1);
        solve_lower(m, &chol_l, &raw_observations, &mut uy);

        let a00: f64 = u0.iter().map(|&v| v * v).sum();
        let a01: f64 = u0.iter().zip(&u1).map(|(&x, &y)| x * y).sum();
        let a11: f64 = u1.iter().map(|&v| v * v).sum();
        let b0: f64 = u0.iter().zip(&uy).map(|(&x, &y)| x * y).sum();
        let b1: f64 = u1.iter().zip(&uy).map(|(&x, &y)| x * y).sum();

        let det = a00 * a11 - a01 * a01;

        if !det.is_finite() || det <= 0.0 {
            return Err(Error::Shape);
        }

        let low_prior_mean = (a11 * b0 - a01 * b1) / det;
        let discrepancy_prior_mean = (a00 * b1 - a01 * b0) / det;

        // tmp = L^{-1} (y - mu_L h0 - mu_delta h1) = uy - mu_L u0 - mu_delta u1.
        let mut tmp = vec![0.0_f64; m];

        for i in 0..m {
            tmp[i] = uy[i] - low_prior_mean * u0[i] - discrepancy_prior_mean * u1[i];
        }

        let mut alpha = vec![0.0_f64; m];
        solve_upper_transpose(m, &chol_l, &tmp, &mut alpha);

        let data_fit: f64 = tmp.iter().map(|&v| v * v).sum();
        let mut log_det_half = 0.0_f64;

        for i in 0..m {
            log_det_half += chol_l[i * m + i].ln();
        }

        let log_marginal_likelihood =
            -0.5 * data_fit - log_det_half - 0.5 * (m as f64) * core::f64::consts::TAU.ln();

        Ok(Self {
            dim,
            n_low,
            n_high,
            low_has_grad,
            high_has_grad,
            rho,
            low_kernel,
            discrepancy_kernel,
            low_value_noise,
            low_grad_noise,
            high_value_noise,
            high_grad_noise,
            low_prior_mean,
            discrepancy_prior_mean,
            low_points,
            high_points,
            raw_observations,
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

        let initial = Self::fit(
            low,
            high,
            initial_low_kernel.clone(),
            initial_discrepancy_kernel.clone(),
            initial_rho,
        )?;

        let dim = initial.dim;
        let n_low = initial.n_low;
        let n_high = initial.n_high;
        let low_has_grad = initial.low_has_grad;
        let high_has_grad = initial.high_has_grad;
        let low_points = initial.low_points;
        let high_points = initial.high_points;
        let raw_observations = initial.raw_observations;
        let low_vn0 = initial.low_value_noise;
        let low_gn0 = initial.low_grad_noise;
        let high_vn0 = initial.high_value_noise;
        let high_gn0 = initial.high_grad_noise;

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

        for m in 0..n_ls_low {
            theta.push(initial_low_kernel.length_scale_at(m).ln());
            lo.push(options.base.min_length_scale.ln());
            hi.push(options.base.max_length_scale.ln());
        }

        // Discrepancy kernel: log(var), log(ls...).
        theta.push(initial_discrepancy_kernel.variance().ln());
        lo.push(options.base.min_variance.ln());
        hi.push(options.base.max_variance.ln());

        for m in 0..n_ls_disc {
            theta.push(initial_discrepancy_kernel.length_scale_at(m).ln());
            lo.push(options.base.min_length_scale.ln());
            hi.push(options.base.max_length_scale.ln());
        }

        if opt_noise {
            theta.push(low_vn0.max(options.base.min_noise).ln());
            lo.push(options.base.min_noise.ln());
            hi.push(options.base.max_noise.ln());

            if low_has_grad {
                theta.push(low_gn0.max(options.base.min_noise).ln());
                lo.push(options.base.min_noise.ln());
                hi.push(options.base.max_noise.ln());
            }

            theta.push(high_vn0.max(options.base.min_noise).ln());
            lo.push(options.base.min_noise.ln());
            hi.push(options.base.max_noise.ln());

            if high_has_grad {
                theta.push(high_gn0.max(options.base.min_noise).ln());
                lo.push(options.base.min_noise.ln());
                hi.push(options.base.max_noise.ln());
            }
        }

        maximize_lml_lbfgs(theta, &lo, &hi, &options.base, |params| {
            let mut idx = 0_usize;

            let rho = if opt_rho {
                let r = params[idx];
                idx += 1;
                r
            } else {
                initial_rho
            };

            let low_var = params[idx].exp();
            idx += 1;
            let low_ls: Vec<f64> = params[idx..idx + n_ls_low]
                .iter()
                .map(|&v| v.exp())
                .collect();
            idx += n_ls_low;

            let disc_var = params[idx].exp();
            idx += 1;
            let disc_ls: Vec<f64> = params[idx..idx + n_ls_disc]
                .iter()
                .map(|&v| v.exp())
                .collect();
            idx += n_ls_disc;

            let (l_vn, l_gn, h_vn, h_gn) = if opt_noise {
                let lvn = params[idx].exp();
                idx += 1;

                let lgn = if low_has_grad {
                    let v = params[idx].exp();
                    idx += 1;
                    v
                } else {
                    0.0
                };

                let hvn = params[idx].exp();
                idx += 1;

                let hgn = if high_has_grad {
                    params[idx].exp()
                } else {
                    0.0
                };

                (lvn, lgn, hvn, hgn)
            } else {
                (low_vn0, low_gn0, high_vn0, high_gn0)
            };

            let lk = initial_low_kernel.with_params(low_var, &low_ls);
            let dk = initial_discrepancy_kernel.with_params(disc_var, &disc_ls);

            let model = Self::from_validated(
                dim,
                n_low,
                n_high,
                low_has_grad,
                high_has_grad,
                low_points.clone(),
                high_points.clone(),
                raw_observations.clone(),
                lk,
                dk,
                rho,
                l_vn,
                l_gn,
                h_vn,
                h_gn,
            )?;

            let lml = model.log_marginal_likelihood();
            let g = model.log_marginal_likelihood_gradient();
            let mut g_vec = Vec::with_capacity(params.len());

            if opt_rho {
                g_vec.push(g.d_rho);
            }

            g_vec.push(g.low.d_log_variance);
            g_vec.extend_from_slice(&g.low.d_log_length_scales);
            g_vec.push(g.discrepancy.d_log_variance);
            g_vec.extend_from_slice(&g.discrepancy.d_log_length_scales);

            if opt_noise {
                g_vec.push(g.low.d_log_noise_variance);

                if low_has_grad {
                    g_vec.push(g.low.d_log_grad_noise_variance);
                }

                g_vec.push(g.discrepancy.d_log_noise_variance);

                if high_has_grad {
                    g_vec.push(g.discrepancy.d_log_grad_noise_variance);
                }
            }

            Ok((model, lml, g_vec))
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

    /// Profiled joint log marginal likelihood $\log p(\mathbf{y}_L, \mathbf{y}_H \mid X_L, X_H)$.
    #[inline]
    #[must_use]
    pub const fn log_marginal_likelihood(&self) -> f64 {
        self.log_marginal_likelihood
    }
}

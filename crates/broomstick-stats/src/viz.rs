//! Publication-grade nonparametric density estimation, Q-Q & ECDF confidence
//! bands, and exact 2D marching-squares isoline contour extraction.
//!
//! Designed as Layer-0 numerical primitives with zero UI/rendering dependencies,
//! pure `#![no_std]` (`alloc`-backed), and `#![forbid(unsafe_code)]`.

use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Arithmetic as _, Elementary as _, Float as _};

use crate::StatsError;
use crate::distributions::{ContinuousDistribution, Normal, StudentT};
use crate::extreme::Gpd;
use crate::order_stats::quantile_sorted;

const INV_SQRT_TAU: f64 = 0.398_942_280_401_432_7;
const INV_TWO_SQRT_PI: f64 = 0.282_094_791_773_878_14;

// ============================================================================
// 1. 1D Kernel Density Estimation (Scott, Silverman, & Sheather–Jones Plug-In)
// ============================================================================

/// Bandwidth selector for [`kde_1d`] and [`kde_1d_at`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum KdeBandwidth {
    /// Scott's normal-reference rule $h = \left(\frac{4}{3n}\right)^{1/5} \hat{\sigma}$.
    Scott,
    /// Silverman's robust rule of thumb $h = 0.9 \min(\hat{\sigma}, \text{IQR}/1.349)\, n^{-1/5}$.
    Silverman,
    /// Sheather–Jones (1991) solve-the-equation plug-in bandwidth selector.
    SheatherJones,
    /// Caller-supplied strictly positive fixed bandwidth $h > 0$.
    Fixed(f64),
}

/// Output of [`kde_1d`] / [`kde_1d_at`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct KdeResult {
    /// Evaluation grid points $x_j$.
    pub grid: Vec<f64>,
    /// Estimated probability density $\hat{f}(x_j) \ge 0$ at each grid point.
    pub density: Vec<f64>,
    /// Selected Gaussian kernel bandwidth $h > 0$.
    pub bandwidth: f64,
}

#[inline]
fn normal_pdf(u: f64) -> f64 {
    INV_SQRT_TAU * (-0.5 * u * u).exp()
}

/// Compute sample standard deviation and interquartile range of a non-empty sorted slice.
fn sorted_std_and_iqr(sorted: &[f64]) -> (f64, f64) {
    let n = sorted.len();

    if n < 2 {
        return (0.0, 0.0);
    }

    let mean = sorted.iter().sum::<f64>() / (n as f64);
    let var = sorted
        .iter()
        .map(|&x| {
            let d = x - mean;
            d * d
        })
        .sum::<f64>()
        / ((n - 1) as f64);
    let std = var.max(0.0).sqrt();
    let q25 = quantile_sorted(sorted, 0.25).unwrap_or(sorted[0]);
    let q75 = quantile_sorted(sorted, 0.75).unwrap_or(sorted[n - 1]);

    (std, (q75 - q25).max(0.0))
}

/// Evaluate $\hat{\psi}_4(a) = \frac{1}{n^2 a^5} \sum_{i,j} \phi^{(4)}((x_i - x_j)/a)$
/// and $\hat{\psi}_6(b) = \frac{1}{n^2 b^7} \sum_{i,j} \phi^{(6)}((x_i - x_j)/b)$
/// over either exact samples (small `n`) or linear-binned histogram weights (large `n`).
fn sj_phi_deriv_sum(centers: &[f64], weights: &[f64], n_total: f64, h: f64, order: u8) -> f64 {
    let m = centers.len();
    let inv_h = 1.0 / h;
    let mut sum = 0.0_f64;

    for i in 0..m {
        let wi = weights[i];

        if wi == 0.0 {
            continue;
        }

        let xi = centers[i];

        // Diagonal (u = 0) contribution.
        let diag_k = if order == 4 {
            3.0 * INV_SQRT_TAU
        } else {
            -15.0 * INV_SQRT_TAU
        };
        sum += wi * wi * diag_k;

        for j in (i + 1)..m {
            let wj = weights[j];

            if wj == 0.0 {
                continue;
            }

            let u = (xi - centers[j]) * inv_h;

            if u.abs() > 8.5 {
                continue;
            }

            let u2 = u * u;
            let phi = normal_pdf(u);
            let k_val = if order == 4 {
                (u2 * u2 - 6.0 * u2 + 3.0) * phi
            } else {
                let u4 = u2 * u2;
                (u4 * u2 - 15.0 * u4 + 45.0 * u2 - 15.0) * phi
            };

            sum += 2.0 * wi * wj * k_val;
        }
    }

    let power = if order == 4 { 5 } else { 7 };
    sum / (n_total * n_total * h.powi(power))
}

/// Compute the Sheather–Jones (1991) solve-the-equation plug-in bandwidth for sorted samples.
fn sheather_jones_bandwidth(sorted: &[f64], std: f64, iqr: f64) -> f64 {
    let n = sorted.len();
    let nf = n as f64;
    let lambda = if iqr > 0.0 { iqr } else { 1.348_979_5 * std };

    if lambda <= 0.0 {
        return 1e-6;
    }

    // Build exact or 256-bin linear-binned representation for fast O(B^2) pairwise sums.
    let (centers, weights): (Vec<f64>, Vec<f64>) = if n <= 256 {
        (sorted.to_vec(), vec![1.0_f64; n])
    } else {
        let n_bins = 256_usize;
        let lo = sorted[0];
        let hi = sorted[n - 1];
        let span = hi - lo;

        if span <= 0.0 {
            return 1e-6;
        }

        let step = span / ((n_bins - 1) as f64);
        let mut c = Vec::with_capacity(n_bins);
        let mut w = vec![0.0_f64; n_bins];

        for i in 0..n_bins {
            c.push(lo + (i as f64) * step);
        }

        for &x in sorted {
            let pos = ((x - lo) / step).clamp(0.0, (n_bins - 1) as f64);
            let idx = (pos.floor() as usize).min(n_bins - 2);
            let frac = pos - (idx as f64);
            w[idx] += 1.0 - frac;
            w[idx + 1] += frac;
        }

        (c, w)
    };

    let a_pilot = 0.920 * lambda * nf.powf(-1.0 / 7.0);
    let b_pilot = 0.912 * lambda * nf.powf(-1.0 / 9.0);

    let sd_a = sj_phi_deriv_sum(&centers, &weights, nf, a_pilot, 4);
    let td_b = -sj_phi_deriv_sum(&centers, &weights, nf, b_pilot, 6);

    let fallback = 0.9 * std.min(lambda / 1.348_979_5) * nf.powf(-0.2);

    if !sd_a.is_finite() || !td_b.is_finite() || sd_a <= 0.0 || td_b <= 0.0 {
        return fallback.max(1e-12);
    }

    let c_alpha = 1.357 * (sd_a / td_b).powf(1.0 / 7.0);
    let eval_gamma = |h: f64| -> f64 {
        let alpha_h = c_alpha * h.powf(5.0 / 7.0);
        let sd = sj_phi_deriv_sum(&centers, &weights, nf, alpha_h, 4);

        if !sd.is_finite() || sd <= 0.0 {
            return f64::NAN;
        }

        h - (INV_TWO_SQRT_PI / (nf * sd)).powf(0.2)
    };

    // Bracket root of gamma(h) = 0 around Silverman fallback.
    let mut lo = (0.05 * fallback).max(1e-12);
    let mut hi = 4.0 * fallback;
    let mut f_lo = eval_gamma(lo);
    let mut f_hi = eval_gamma(hi);

    for _ in 0..12 {
        if f_lo.is_finite() && f_lo <= 0.0 {
            break;
        }

        lo *= 0.5;
        f_lo = eval_gamma(lo);
    }

    for _ in 0..12 {
        if f_hi.is_finite() && f_hi >= 0.0 {
            break;
        }

        hi *= 2.0;
        f_hi = eval_gamma(hi);
    }

    if !f_lo.is_finite() || !f_hi.is_finite() || f_lo * f_hi > 0.0 {
        return fallback.max(1e-12);
    }

    for _ in 0..48 {
        let mid = f64::midpoint(lo, hi);
        let fm = eval_gamma(mid);

        if !fm.is_finite() {
            break;
        }

        if fm.abs() <= 1e-12 * mid || (hi - lo) <= 1e-12 * mid {
            return mid;
        }

        if fm < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }

    f64::midpoint(lo, hi)
}

/// Select the Gaussian KDE bandwidth for finite `samples` using `method`.
///
/// # Errors
///
/// Rejects empty or non-finite sample slices, constant sample arrays when
/// automatic bandwidth is requested, or non-positive fixed bandwidths.
pub fn select_kde_bandwidth(samples: &[f64], method: KdeBandwidth) -> Result<f64, StatsError> {
    if samples.is_empty() {
        return Err(StatsError::InvalidSampleCount);
    }

    if !samples.iter().all(|x| x.is_finite()) {
        return Err(StatsError::InvalidParameter);
    }

    if let KdeBandwidth::Fixed(h) = method {
        return if h.is_finite() && h > 0.0 {
            Ok(h)
        } else {
            Err(StatsError::InvalidParameter)
        };
    }

    if samples.len() < 2 {
        return Err(StatsError::InvalidSampleCount);
    }

    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    let (std, iqr) = sorted_std_and_iqr(&sorted);

    if std <= 0.0 {
        return Err(StatsError::InvalidParameter);
    }

    let nf = sorted.len() as f64;
    let bw = match method {
        KdeBandwidth::Scott => (4.0 / (3.0 * nf)).powf(0.2) * std,
        KdeBandwidth::Silverman => {
            let scale = if iqr > 0.0 {
                std.min(iqr / 1.348_979_5)
            } else {
                std
            };
            0.9 * scale * nf.powf(-0.2)
        }
        KdeBandwidth::SheatherJones => sheather_jones_bandwidth(&sorted, std, iqr),
        KdeBandwidth::Fixed(h) => h,
    };

    if bw.is_finite() && bw > 0.0 {
        Ok(bw)
    } else {
        Err(StatsError::InvalidParameter)
    }
}

/// Evaluate a 1D Gaussian Kernel Density Estimate at explicit `grid` coordinates.
///
/// # Errors
///
/// Rejects empty samples/grid, non-finite inputs, or invalid bandwidth selection.
pub fn kde_1d_at(
    samples: &[f64],
    grid: &[f64],
    method: KdeBandwidth,
) -> Result<KdeResult, StatsError> {
    if grid.is_empty() {
        return Err(StatsError::InvalidSampleCount);
    }

    if !grid.iter().all(|x| x.is_finite()) {
        return Err(StatsError::InvalidParameter);
    }

    let bandwidth = select_kde_bandwidth(samples, method)?;
    let inv_h = 1.0 / bandwidth;
    let norm = inv_h / (samples.len() as f64);
    let mut density = Vec::with_capacity(grid.len());

    for &xg in grid {
        let mut acc = 0.0_f64;

        for &xs in samples {
            let u = (xg - xs) * inv_h;
            acc += normal_pdf(u);
        }

        density.push(acc * norm);
    }

    Ok(KdeResult {
        grid: grid.to_vec(),
        density,
        bandwidth,
    })
}

/// Evaluate a 1D Gaussian Kernel Density Estimate on an automatic uniform grid
/// of `n_grid >= 2` points spanning `[min(samples) - 4.5 h, max(samples) + 4.5 h]`
/// so the total probability mass integrates cleanly to `1.0`.
///
/// # Errors
///
/// Rejects empty samples, `n_grid < 2`, non-finite inputs, or invalid bandwidths.
pub fn kde_1d(
    samples: &[f64],
    n_grid: usize,
    method: KdeBandwidth,
) -> Result<KdeResult, StatsError> {
    if n_grid < 2 {
        return Err(StatsError::InvalidSampleCount);
    }

    let bandwidth = select_kde_bandwidth(samples, method)?;
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;

    for &x in samples {
        if x < min_x {
            min_x = x;
        }

        if x > max_x {
            max_x = x;
        }
    }

    let pad = 4.5 * bandwidth;
    let lo = min_x - pad;
    let hi = max_x + pad;
    let step = (hi - lo) / ((n_grid - 1) as f64);

    let mut grid = Vec::with_capacity(n_grid);

    for i in 0..n_grid {
        grid.push(lo + (i as f64) * step);
    }

    kde_1d_at(samples, &grid, KdeBandwidth::Fixed(bandwidth))
}

// ============================================================================
// 2. Q-Q Plot Points & ECDF Simultaneous Kolmogorov–Smirnov Confidence Bands
// ============================================================================

/// Theoretical reference distribution for [`qq_plot_points`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum QqDistribution {
    /// Gaussian $\mathcal{N}(\mu, \sigma^2)$.
    Normal {
        /// Distribution mean $\mu$.
        mean: f64,
        /// Strictly positive standard deviation $\sigma$.
        std: f64,
    },
    /// Location-scale Student-$t$ distribution $\text{loc} + \text{scale} \cdot t_\nu$.
    StudentT {
        /// Positive degrees of freedom $\nu > 0$.
        df: f64,
        /// Location parameter.
        loc: f64,
        /// Strictly positive scale parameter.
        scale: f64,
    },
    /// Generalized Pareto tail distribution (`Gpd`) for extreme-value POT diagnostics.
    Gpd {
        /// Threshold location $\mu$.
        loc: f64,
        /// Strictly positive scale $\sigma > 0$.
        scale: f64,
        /// Shape parameter $\xi$.
        shape: f64,
    },
}

/// Single ordered observation paired with its theoretical quantile and
/// simultaneous Kolmogorov–Smirnov (DKW) confidence envelope.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct QqPoint {
    /// Plotting probability $p_i \in (0, 1)$.
    pub probability: f64,
    /// Theoretical quantile $F^{-1}(p_i)$.
    pub theoretical: f64,
    /// Sorted empirical observation $x_{(i)}$.
    pub sample: f64,
    /// Lower simultaneous KS confidence envelope $F^{-1}(p_i - d_{n,\alpha})$ (`None` if $p_i \le d_{n,\alpha}$).
    pub envelope_lower: Option<f64>,
    /// Upper simultaneous KS confidence envelope $F^{-1}(p_i + d_{n,\alpha})$ (`None` if $p_i + d_{n,\alpha} \ge 1$).
    pub envelope_upper: Option<f64>,
}

/// Output of [`qq_plot_points`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct QqPlotResult {
    /// Ordered Q-Q points from smallest to largest observation.
    pub points: Vec<QqPoint>,
    /// Simultaneous Kolmogorov–Smirnov (DKW) critical band radius $d_{n,\alpha} = \sqrt{\frac{\ln(2/\alpha)}{2n}}$.
    pub ks_band_radius: f64,
}

/// Compute exact Q-Q plot coordinates and simultaneous Kolmogorov–Smirnov (DKW)
/// confidence envelopes at significance level `alpha ∈ (0, 1)` (e.g. `0.05` for
/// a 95% simultaneous confidence band).
///
/// # Errors
///
/// Rejects empty/non-finite samples, invalid `alpha ∉ (0, 1)`, or invalid
/// reference distribution parameters.
pub fn qq_plot_points(
    samples: &[f64],
    distribution: QqDistribution,
    alpha: f64,
) -> Result<QqPlotResult, StatsError> {
    if samples.is_empty() {
        return Err(StatsError::InvalidSampleCount);
    }

    if !samples.iter().all(|x| x.is_finite()) || !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0
    {
        return Err(StatsError::InvalidParameter);
    }

    let inv_cdf: BoxedQuantile = match distribution {
        QqDistribution::Normal { mean, std } => {
            let dist = Normal::new(mean, std)?;
            BoxedQuantile::Normal(dist)
        }
        QqDistribution::StudentT { df, loc, scale } => {
            if !loc.is_finite() || !scale.is_finite() || scale <= 0.0 {
                return Err(StatsError::InvalidParameter);
            }

            let dist = StudentT::new(df)?;
            BoxedQuantile::StudentT { dist, loc, scale }
        }
        QqDistribution::Gpd { loc, scale, shape } => {
            let dist = Gpd::new(loc, scale, shape)?;
            BoxedQuantile::Gpd(dist)
        }
    };

    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);

    let n = sorted.len();
    let nf = n as f64;
    let ks_band_radius = ((2.0 / alpha).ln() / (2.0 * nf)).sqrt();
    let mut points = Vec::with_capacity(n);

    for (i, &sample) in sorted.iter().enumerate() {
        // Blom plotting positions for Normal/Student-t, Hazen for GPD tails.
        let p = match distribution {
            QqDistribution::Gpd { .. } => ((i as f64) + 0.5) / nf,
            QqDistribution::Normal { .. } | QqDistribution::StudentT { .. } => {
                ((i as f64) + 0.625) / (nf + 0.25)
            }
        };

        let theoretical = inv_cdf.quantile(p)?;
        let p_lo = p - ks_band_radius;
        let p_hi = p + ks_band_radius;

        let envelope_lower = if p_lo > 0.0 {
            inv_cdf.quantile(p_lo).ok()
        } else {
            None
        };
        let envelope_upper = if p_hi < 1.0 {
            inv_cdf.quantile(p_hi).ok()
        } else {
            None
        };

        points.push(QqPoint {
            probability: p,
            theoretical,
            sample,
            envelope_lower,
            envelope_upper,
        });
    }

    Ok(QqPlotResult {
        points,
        ks_band_radius,
    })
}

enum BoxedQuantile {
    Normal(Normal),
    StudentT {
        dist: StudentT,
        loc: f64,
        scale: f64,
    },
    Gpd(Gpd),
}

impl BoxedQuantile {
    fn quantile(&self, p: f64) -> Result<f64, StatsError> {
        match self {
            Self::Normal(d) => d.quantile(p),
            Self::StudentT { dist, loc, scale } => Ok(loc + scale * dist.quantile(p)?),
            Self::Gpd(d) => d.quantile(p),
        }
    }
}

/// One step of an empirical CDF with simultaneous DKW confidence bands.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EcdfPoint {
    /// Sorted distinct observation value $x$.
    pub x: f64,
    /// Empirical cumulative probability $\hat{F}_n(x) \in (0, 1]$.
    pub cdf: f64,
    /// Simultaneous lower DKW band $\max(0, \hat{F}_n(x) - d_{n,\alpha})$.
    pub lower: f64,
    /// Simultaneous upper DKW band $\min(1, \hat{F}_n(x) + d_{n,\alpha})$.
    pub upper: f64,
}

/// Compute the empirical CDF at all sorted unique values of `samples` together
/// with exact simultaneous $(1 - \alpha)$ Dvoretzky–Kiefer–Wolfowitz–Massart
/// confidence bands ($P(\sup_x |\hat{F}_n(x) - F(x)| \le d_{n,\alpha}) \ge 1 - \alpha$).
///
/// # Errors
///
/// Rejects empty/non-finite samples or `alpha ∉ (0, 1)`.
pub fn ecdf_bands(samples: &[f64], alpha: f64) -> Result<Vec<EcdfPoint>, StatsError> {
    if samples.is_empty() {
        return Err(StatsError::InvalidSampleCount);
    }

    if !samples.iter().all(|x| x.is_finite()) || !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0
    {
        return Err(StatsError::InvalidParameter);
    }

    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);

    let n = sorted.len();
    let nf = n as f64;
    let eps = ((2.0 / alpha).ln() / (2.0 * nf)).sqrt();
    let mut out = Vec::with_capacity(n);
    let mut i = 0_usize;

    while i < n {
        let x = sorted[i];
        let mut j = i + 1;

        while j < n && sorted[j] == x {
            j += 1;
        }

        let cdf = (j as f64) / nf;
        out.push(EcdfPoint {
            x,
            cdf,
            lower: (cdf - eps).max(0.0),
            upper: (cdf + eps).min(1.0),
        });

        i = j;
    }

    Ok(out)
}

// ============================================================================
// 3. Exact 2D Marching-Squares Isoline & Contour Extraction
// ============================================================================

/// A single continuous 2D contour polyline extracted by [`marching_squares_contours`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ContourPolyline {
    /// Ordered 2D vertices `(x, y)` along the isoline.
    ///
    /// When `is_closed` is `true`, `points.first() == points.last()`.
    pub points: Vec<[f64; 2]>,
    /// `true` if the contour forms a closed topological loop, `false` if it
    /// enters and exits the grid boundary.
    pub is_closed: bool,
}

/// All contour polylines extracted for a single scalar iso-level.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ContourLevel {
    /// Scalar iso-value $c$ of $f(x, y) = c$.
    pub level: f64,
    /// Stitched maximal contour polylines at `level`.
    pub polylines: Vec<ContourPolyline>,
}

/// Unique topological identifier for a grid cell edge (horizontal or vertical),
/// guaranteeing zero floating-point stitching errors or leaks when joining segments.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum GridEdgeId {
    /// Horizontal edge at row `iy` (`0..ny`), between columns `ix` and `ix + 1` (`0..nx-1`).
    Horizontal(usize, usize),
    /// Vertical edge at column `ix` (`0..nx`), between rows `iy` and `iy + 1` (`0..ny-1`).
    Vertical(usize, usize),
}

/// Sub-cell linear interpolation parameter along an edge where `v0` and `v1` straddle `level`.
#[inline]
fn interp_t(v0: f64, v1: f64, level: f64) -> f64 {
    let denom = v1 - v0;

    if denom.abs() <= f64::MIN_POSITIVE {
        0.5
    } else {
        ((level - v0) / denom).clamp(0.0, 1.0)
    }
}

/// Extract exact 2D sub-cell interpolated isoline contours for one or more
/// `levels` over a rectilinear grid `(xs, ys)` with row-major field values
/// `values[iy * xs.len() + ix]` (`iy ∈ 0..ys.len()`, `ix ∈ 0..xs.len()`).
///
/// Uses the **Nielson–Hamann (1991) Asymptotic Decider** for ambiguous saddle
/// cells (cases 5 and 10) and stitches segments via exact integer grid-edge IDs
/// so closed isolines always close cleanly with zero topological leaks.
///
/// # Errors
///
/// Rejects grids smaller than `2 × 2`, non-strictly-increasing or non-finite
/// axes, mismatched `values.len() != xs.len() * ys.len()`, or non-finite field
/// values / levels.
pub fn marching_squares_contours(
    xs: &[f64],
    ys: &[f64],
    values: &[f64],
    levels: &[f64],
) -> Result<Vec<ContourLevel>, StatsError> {
    let nx = xs.len();
    let ny = ys.len();

    if nx < 2 || ny < 2 {
        return Err(StatsError::InvalidSampleCount);
    }

    let expected = nx.checked_mul(ny).ok_or(StatsError::InvalidSampleCount)?;

    if values.len() != expected {
        return Err(StatsError::LengthMismatch {
            expected,
            actual: values.len(),
        });
    }

    if !xs.iter().all(|v| v.is_finite())
        || !ys.iter().all(|v| v.is_finite())
        || !values.iter().all(|v| v.is_finite())
        || !levels.iter().all(|v| v.is_finite())
    {
        return Err(StatsError::InvalidParameter);
    }

    if !xs.windows(2).all(|w| w[0] < w[1]) || !ys.windows(2).all(|w| w[0] < w[1]) {
        return Err(StatsError::InvalidParameter);
    }

    let mut result = Vec::with_capacity(levels.len());

    for &level in levels {
        let polylines = extract_level_contours(xs, ys, values, level);
        result.push(ContourLevel { level, polylines });
    }

    Ok(result)
}

fn extract_level_contours(
    xs: &[f64],
    ys: &[f64],
    values: &[f64],
    level: f64,
) -> Vec<ContourPolyline> {
    let nx = xs.len();
    let ny = ys.len();

    // Collect undirected topological edge-to-edge segments + interpolated vertex coordinates.
    let mut edge_coords: BTreeMap<GridEdgeId, [f64; 2]> = BTreeMap::new();
    let mut segments: Vec<(GridEdgeId, GridEdgeId)> = Vec::new();

    // Cell corner ordering:
    //   c3(x0,y1) --- top (2) --- c2(x1,y1)
    //      |                         |
    //   left (3)                 right (1)
    //      |                         |
    //   c0(x0,y0) -- bottom(0) -- c1(x1,y0)
    for iy in 0..(ny - 1) {
        let y0 = ys[iy];
        let y1 = ys[iy + 1];

        for ix in 0..(nx - 1) {
            let x0 = xs[ix];
            let x1 = xs[ix + 1];

            let v0 = values[iy * nx + ix];
            let v1 = values[iy * nx + (ix + 1)];
            let v2 = values[(iy + 1) * nx + (ix + 1)];
            let v3 = values[(iy + 1) * nx + ix];

            let b0 = usize::from(v0 >= level);
            let b1 = usize::from(v1 >= level);
            let b2 = usize::from(v2 >= level);
            let b3 = usize::from(v3 >= level);
            let mask = b0 | (b1 << 1) | (b2 << 2) | (b3 << 3);

            if mask == 0 || mask == 15 {
                continue;
            }

            let edge_id_and_pt = |local: u8| -> (GridEdgeId, [f64; 2]) {
                match local {
                    0 => {
                        let t = interp_t(v0, v1, level);
                        (GridEdgeId::Horizontal(ix, iy), [x0 + t * (x1 - x0), y0])
                    }
                    1 => {
                        let t = interp_t(v1, v2, level);
                        (GridEdgeId::Vertical(ix + 1, iy), [x1, y0 + t * (y1 - y0)])
                    }
                    2 => {
                        let t = interp_t(v3, v2, level);
                        (GridEdgeId::Horizontal(ix, iy + 1), [x0 + t * (x1 - x0), y1])
                    }
                    _ => {
                        let t = interp_t(v0, v3, level);
                        (GridEdgeId::Vertical(ix, iy), [x0, y0 + t * (y1 - y0)])
                    }
                }
            };

            let mut push_pair = |e_a: u8, e_b: u8| {
                let (id_a, pt_a) = edge_id_and_pt(e_a);
                let (id_b, pt_b) = edge_id_and_pt(e_b);
                edge_coords.entry(id_a).or_insert(pt_a);
                edge_coords.entry(id_b).or_insert(pt_b);
                segments.push((id_a, id_b));
            };

            match mask {
                1 | 14 => push_pair(3, 0),
                2 | 13 => push_pair(0, 1),
                3 | 12 => push_pair(3, 1),
                4 | 11 => push_pair(1, 2),
                6 | 9 => push_pair(0, 2),
                7 | 8 => push_pair(2, 3),
                5 | 10 => {
                    // Nielson–Hamann (1991) Asymptotic Decider for ambiguous saddle cells:
                    // exact bilinear saddle height at the hyperbola asymptote intersection.
                    let denom = v0 + v2 - v1 - v3;
                    let saddle = if denom.abs()
                        > 1e-15 * (v0.abs() + v1.abs() + v2.abs() + v3.abs()).max(1.0)
                    {
                        (v0 * v2 - v1 * v3) / denom
                    } else {
                        0.25 * (v0 + v1 + v2 + v3)
                    };
                    let center_high = saddle >= level;

                    if (mask == 5 && center_high) || (mask == 10 && !center_high) {
                        // Connect (bottom, right) and (top, left).
                        push_pair(0, 1);
                        push_pair(2, 3);
                    } else {
                        // Connect (left, bottom) and (right, top).
                        push_pair(3, 0);
                        push_pair(1, 2);
                    }
                }
                _ => {}
            }
        }
    }

    if segments.is_empty() {
        return Vec::new();
    }

    // Build adjacency list: each topological grid edge belongs to 1 (boundary) or 2 (interior) segments.
    let mut adj: BTreeMap<GridEdgeId, Vec<(usize, GridEdgeId)>> = BTreeMap::new();

    for (seg_idx, &(a, b)) in segments.iter().enumerate() {
        adj.entry(a).or_default().push((seg_idx, b));
        adj.entry(b).or_default().push((seg_idx, a));
    }

    let mut used = vec![false; segments.len()];
    let mut polylines = Vec::new();

    // Pass 1: Trace all open polylines starting from degree-1 boundary edges.
    let boundary_starts: Vec<GridEdgeId> = adj
        .iter()
        .filter_map(|(&edge, neighbors)| (neighbors.len() == 1).then_some(edge))
        .collect();

    for start in boundary_starts {
        let Some(first_step) = adj
            .get(&start)
            .and_then(|ns| ns.iter().find(|&&(si, _)| !used[si]).copied())
        else {
            continue;
        };

        let mut pts = Vec::new();
        pts.push(edge_coords[&start]);

        let mut cur_seg = first_step.0;
        let mut cur_edge = first_step.1;

        loop {
            used[cur_seg] = true;
            pts.push(edge_coords[&cur_edge]);

            let next = adj
                .get(&cur_edge)
                .and_then(|ns| ns.iter().find(|&&(si, _)| !used[si]).copied());

            match next {
                Some((ns, ne)) => {
                    cur_seg = ns;
                    cur_edge = ne;
                }
                None => break,
            }
        }

        polylines.push(ContourPolyline {
            points: pts,
            is_closed: false,
        });
    }

    // Pass 2: Every remaining unused segment belongs to a closed interior loop!
    for seg_idx in 0..segments.len() {
        if used[seg_idx] {
            continue;
        }

        let (start_edge, first_next) = segments[seg_idx];
        used[seg_idx] = true;

        let mut pts = Vec::new();
        pts.push(edge_coords[&start_edge]);
        pts.push(edge_coords[&first_next]);

        let mut cur_edge = first_next;

        while cur_edge != start_edge {
            let next = adj
                .get(&cur_edge)
                .and_then(|ns| ns.iter().find(|&&(si, _)| !used[si]).copied());

            match next {
                Some((ns, ne)) => {
                    used[ns] = true;
                    pts.push(edge_coords[&ne]);
                    cur_edge = ne;
                }
                None => break,
            }
        }

        let is_closed = cur_edge == start_edge && pts.len() >= 4;
        polylines.push(ContourPolyline {
            points: pts,
            is_closed,
        });
    }

    polylines
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qmc::SobolFixed;

    #[test]
    fn kde_1d_integrates_to_unity_across_all_bandwidth_selectors_and_resolves_bimodal() {
        // Generate deterministic 400-sample bimodal Gaussian mixture via Sobol + normal_inv_cdf.
        let mut sobol = SobolFixed::<1>::with_scramble(123).unwrap();
        let mut samples = Vec::with_capacity(400);

        for i in 0..400 {
            let u = sobol.next_point()[0].clamp(1e-6, 1.0 - 1e-6);
            let z = broomstick_core::special::normal_inv_cdf(u);
            let center = if i % 2 == 0 { -2.0 } else { 2.0 };
            samples.push(center + 0.55 * z);
        }

        for method in [
            KdeBandwidth::Scott,
            KdeBandwidth::Silverman,
            KdeBandwidth::SheatherJones,
            KdeBandwidth::Fixed(0.35),
        ] {
            let res = kde_1d(&samples, 512, method).unwrap();
            assert!(res.bandwidth > 0.0 && res.bandwidth.is_finite());
            assert!(res.density.iter().all(|&d| d.is_finite() && d >= 0.0));

            // Trapezoidal integral over the auto-grid must equal 1.0 within 1e-4!
            let mut integral = 0.0_f64;

            for i in 0..(res.grid.len() - 1) {
                let dx = res.grid[i + 1] - res.grid[i];
                integral += f64::midpoint(res.density[i], res.density[i + 1]) * dx;
            }

            assert!(
                (integral - 1.0).abs() < 1e-4,
                "KDE ({method:?}) integral = {integral}"
            );
        }

        // Sheather–Jones should select a tighter bandwidth than Scott on a bimodal mixture
        // and clearly resolve the trough near x = 0 between the two modes at ±2.
        let sj = kde_1d_at(&samples, &[-2.0, 0.0, 2.0], KdeBandwidth::SheatherJones).unwrap();
        let scott_bw = select_kde_bandwidth(&samples, KdeBandwidth::Scott).unwrap();

        assert!(sj.bandwidth < scott_bw);
        assert!(sj.density[1] < 0.25 * sj.density[0]);
        assert!(sj.density[1] < 0.25 * sj.density[2]);
    }

    #[test]
    fn qq_plot_and_ecdf_bands_cover_exact_normal_student_t_and_gpd_distributions() {
        let mut sobol = SobolFixed::<1>::with_scramble(99).unwrap();
        let n = 128_usize;
        let mut normal_samples = Vec::with_capacity(n);

        for _ in 0..n {
            let u = sobol.next_point()[0].clamp(1e-6, 1.0 - 1e-6);
            normal_samples.push(1.5 + 2.0 * broomstick_core::special::normal_inv_cdf(u));
        }

        let qq = qq_plot_points(
            &normal_samples,
            QqDistribution::Normal {
                mean: 1.5,
                std: 2.0,
            },
            0.05,
        )
        .unwrap();

        assert_eq!(qq.points.len(), n);
        assert!(qq.ks_band_radius > 0.0 && qq.ks_band_radius < 0.2);

        // Low-discrepancy normal sample should stay strictly inside its 95% simultaneous KS envelope.
        for pt in &qq.points {
            if let Some(lo) = pt.envelope_lower {
                assert!(pt.sample >= lo - 1e-9, "below lower envelope: {pt:?}");
            }

            if let Some(hi) = pt.envelope_upper {
                assert!(pt.sample <= hi + 1e-9, "above upper envelope: {pt:?}");
            }
        }

        // Verify Student-t and GPD Q-Q variants succeed with monotonic theoretical quantiles.
        let qq_t = qq_plot_points(
            &normal_samples,
            QqDistribution::StudentT {
                df: 8.0,
                loc: 1.5,
                scale: 2.0,
            },
            0.05,
        )
        .unwrap();
        assert!(
            qq_t.points
                .windows(2)
                .all(|w| w[0].theoretical < w[1].theoretical)
        );

        let pos_samples: Vec<f64> = (1..=40).map(|i| (i as f64) * 0.1).collect();
        let qq_gpd = qq_plot_points(
            &pos_samples,
            QqDistribution::Gpd {
                loc: 0.0,
                scale: 1.5,
                shape: 0.1,
            },
            0.05,
        )
        .unwrap();
        assert!(
            qq_gpd
                .points
                .windows(2)
                .all(|w| w[0].theoretical < w[1].theoretical)
        );

        // ECDF bands: monotonic, ending at 1.0, and enclosing the true N(1.5, 2.0) CDF everywhere.
        let ecdf = ecdf_bands(&normal_samples, 0.05).unwrap();
        let dist = Normal::new(1.5, 2.0).unwrap();

        assert!((ecdf.last().unwrap().cdf - 1.0).abs() < 1e-15);
        assert!(
            ecdf.windows(2)
                .all(|w| w[0].x < w[1].x && w[0].cdf < w[1].cdf)
        );

        for pt in &ecdf {
            let true_cdf = dist.cdf(pt.x);
            assert!(
                true_cdf >= pt.lower && true_cdf <= pt.upper,
                "true CDF {true_cdf} outside DKW band [{}, {}] at x={}",
                pt.lower,
                pt.upper,
                pt.x
            );
        }
    }

    #[test]
    fn marching_squares_closes_gaussian_and_annular_ring_contours_with_zero_leaks() {
        let nx = 65_usize;
        let ny = 65_usize;
        let xs: Vec<f64> = (0..nx)
            .map(|i| -3.0 + 6.0 * (i as f64) / ((nx - 1) as f64))
            .collect();
        let ys = xs.clone();

        // 1. Concentric isotropic 2D Gaussian f(x, y) = exp(-(x^2 + y^2) / 2).
        // Level c = exp(-r^2 / 2) is an exact closed circle of radius r = sqrt(-2 ln c).
        let mut gauss = Vec::with_capacity(nx * ny);

        for &y in &ys {
            for &x in &xs {
                gauss.push((-0.5 * (x * x + y * y)).exp());
            }
        }

        let levels = [(-0.5_f64).exp(), (-2.0_f64).exp()]; // exact radii r = 1.0 and r = 2.0
        let contours = marching_squares_contours(&xs, &ys, &gauss, &levels).unwrap();

        assert_eq!(contours.len(), 2);

        for (lvl, expected_r) in contours.iter().zip([1.0_f64, 2.0_f64]) {
            assert_eq!(
                lvl.polylines.len(),
                1,
                "expected 1 closed circle at r={expected_r}, got {}",
                lvl.polylines.len()
            );
            let poly = &lvl.polylines[0];
            assert!(poly.is_closed);
            assert_eq!(poly.points.first(), poly.points.last());

            for &[x, y] in &poly.points {
                let r = (x * x + y * y).sqrt();
                assert!(
                    (r - expected_r).abs() < 5e-3,
                    "vertex ({x}, {y}) radius {r} != {expected_r}"
                );
            }
        }

        // 2. Annular ring field f(x, y) = exp(-((r - 1.5) / 0.35)^2) at level 0.5:
        // must produce EXACTLY TWO closed concentric circles (inner & outer walls) with zero leaks!
        let mut ring = Vec::with_capacity(nx * ny);

        for &y in &ys {
            for &x in &xs {
                let r = (x * x + y * y).sqrt();
                let d = (r - 1.5) / 0.35;
                ring.push((-d * d).exp());
            }
        }

        let ring_contours = marching_squares_contours(&xs, &ys, &ring, &[0.5]).unwrap();
        let ring_polys = &ring_contours[0].polylines;

        assert_eq!(
            ring_polys.len(),
            2,
            "expected inner + outer closed ring loops"
        );
        assert!(ring_polys.iter().all(|p| p.is_closed));
        assert!(
            ring_polys
                .iter()
                .all(|p| p.points.first() == p.points.last())
        );

        // 3. Pure hyperbolic saddle f(x, y) = x * y at level 0.25 -> 2 open boundary-to-boundary hyperbola branches!
        let mut saddle = Vec::with_capacity(nx * ny);

        for &y in &ys {
            for &x in &xs {
                saddle.push(x * y);
            }
        }

        let saddle_contours = marching_squares_contours(&xs, &ys, &saddle, &[0.25]).unwrap();
        let branches = &saddle_contours[0].polylines;

        assert_eq!(branches.len(), 2, "expected 2 open hyperbola branches");
        assert!(branches.iter().all(|p| !p.is_closed));

        for branch in branches {
            for &[x, y] in &branch.points {
                assert!((x * y - 0.25).abs() < 5e-3);
            }
        }

        // 4. Direct Asymptotic Decider saddle test on a single 2x2 cell:
        // v00 = 1.0, v10 = 0.0, v11 = 1.0, v01 = 0.0 -> bilinear saddle value = 0.5.
        // At level = 0.3 (< 0.5), saddle is HIGH -> separates the two low corners (1,0) & (0,1).
        // At level = 0.7 (> 0.5), saddle is LOW -> separates the two high corners (0,0) & (1,1).
        let c_xs = [0.0, 1.0];
        let c_ys = [0.0, 1.0];
        let c_vals = [1.0, 0.0, 0.0, 1.0];
        let c_lo = marching_squares_contours(&c_xs, &c_ys, &c_vals, &[0.3]).unwrap();
        let c_hi = marching_squares_contours(&c_xs, &c_ys, &c_vals, &[0.7]).unwrap();
        assert_eq!(c_lo[0].polylines.len(), 2);
        assert_eq!(c_hi[0].polylines.len(), 2);

        // Verify the two topologies connect opposite edge pairs:
        // at 0.3, a segment joins bottom (y=0) to right (x=1); at 0.7, bottom (y=0) joins left (x=0).
        let has_bottom_to_right = c_lo[0].polylines.iter().any(|p| {
            let (a, b) = (p.points[0], p.points[1]);
            (a[1] == 0.0 && b[0] == 1.0) || (b[1] == 0.0 && a[0] == 1.0)
        });
        let has_bottom_to_left = c_hi[0].polylines.iter().any(|p| {
            let (a, b) = (p.points[0], p.points[1]);
            (a[1] == 0.0 && b[0] == 0.0) || (b[1] == 0.0 && a[0] == 0.0)
        });
        assert!(has_bottom_to_right);
        assert!(has_bottom_to_left);

        // 5. Level passing directly through exact grid node values (v == 0.5) closes with zero leaks.
        let exact_node_contours =
            marching_squares_contours(&xs, &ys, &gauss, &[gauss[32 * nx + 20]]).unwrap();
        assert_eq!(exact_node_contours[0].polylines.len(), 1);
        assert!(exact_node_contours[0].polylines[0].is_closed);

        // 6. Binned large-sample Sheather–Jones KDE (n = 600 > 256) integrates cleanly to 1.0.
        let mut sobol = SobolFixed::<1>::with_scramble(555).unwrap();
        let big: Vec<f64> = (0..600)
            .map(|_| {
                broomstick_core::special::normal_inv_cdf(
                    sobol.next_point()[0].clamp(1e-6, 1.0 - 1e-6),
                )
            })
            .collect();
        let big_kde = kde_1d(&big, 512, KdeBandwidth::SheatherJones).unwrap();
        let mut area = 0.0_f64;

        for i in 0..(big_kde.grid.len() - 1) {
            area += f64::midpoint(big_kde.density[i], big_kde.density[i + 1])
                * (big_kde.grid[i + 1] - big_kde.grid[i]);
        }

        assert!((area - 1.0).abs() < 1e-4, "binned SJ KDE area = {area}");
    }

    #[test]
    fn viz_kde_qq_ecdf_and_contours_small_smoke() {
        let samples = [-1.5, -0.7, -0.1, 0.2, 0.6, 1.1, 1.8];
        let kde = kde_1d(&samples, 16, KdeBandwidth::Silverman).unwrap();
        assert_eq!(kde.density.len(), 16);

        let qq = qq_plot_points(
            &samples,
            QqDistribution::Normal {
                mean: 0.0,
                std: 1.0,
            },
            0.05,
        )
        .unwrap();
        assert_eq!(qq.points.len(), samples.len());

        let ecdf = ecdf_bands(&samples, 0.05).unwrap();
        assert_eq!(ecdf.len(), samples.len());

        let xs = [-1.0, 0.0, 1.0];
        let ys = [-1.0, 0.0, 1.0];
        let vals = [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0];
        let cs = marching_squares_contours(&xs, &ys, &vals, &[0.5]).unwrap();
        assert_eq!(cs[0].polylines.len(), 1);
        assert!(cs[0].polylines[0].is_closed);
    }
}

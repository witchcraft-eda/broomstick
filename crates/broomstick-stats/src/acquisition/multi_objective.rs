use alloc::vec;
use alloc::vec::Vec;

use broomstick_core::special::{normal_cdf, normal_inv_cdf};
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Arithmetic as _, Elementary as _, Float as _};

use crate::StatsError;
use crate::qmc::Sobol;

use super::{ObjectiveSense, normal_pdf};

/// Exact Expected Hypervolume Improvement (`EHVI`) and its analytical gradients
/// with respect to the `M` objective posterior means and standard deviations.
#[cfg(feature = "alloc")]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EhviValue<const M: usize> {
    /// Expected hypervolume improvement $\text{EHVI}(\boldsymbol{\mu}, \boldsymbol{\sigma}) \ge 0$.
    pub value: f64,
    /// Exact partial derivatives $\partial \text{EHVI} / \partial \mu_m$.
    pub d_mean: [f64; M],
    /// Exact partial derivatives $\partial \text{EHVI} / \partial \sigma_m$.
    pub d_std: [f64; M],
}

/// 1D closed-form truncated expected length $\Psi_1(l, u; \mu, \sigma) = \mathbb{E}[\max(0, \min(Y, u) - l)]$
/// and its exact partial derivatives $(\partial_\mu, \partial_\sigma)$ for $Y \sim \mathcal{N}(\mu, \sigma^2)$
/// with $l < u \le +\infty$.
#[cfg(feature = "alloc")]
#[inline]
fn psi_1d(l: f64, u: f64, mean: f64, std: f64) -> (f64, f64, f64) {
    if std == 0.0 {
        let val = if mean <= l {
            0.0
        } else if mean >= u {
            u - l
        } else {
            mean - l
        };
        let dm = if mean > l && mean < u { 1.0 } else { 0.0 };
        return (val, dm, 0.0);
    }

    let zl = (mean - l) / std;
    let cdfl = normal_cdf(zl);
    let pdfl = normal_pdf(zl);
    let ei_l = ((mean - l) * cdfl + std * pdfl).max(0.0);

    if u.is_infinite() {
        return (ei_l, cdfl, pdfl);
    }

    let zu = (mean - u) / std;
    let cdfu = normal_cdf(zu);
    let pdfu = normal_pdf(zu);
    let ei_u = ((mean - u) * cdfu + std * pdfu).max(0.0);

    ((ei_l - ei_u).max(0.0), cdfl - cdfu, pdfl - pdfu)
}

/// Extract the strictly non-dominated 2D Pareto front above `ref_max` in maximization
/// coordinates, sorted by strictly ascending x0 (and strictly descending x1).
#[cfg(feature = "alloc")]
fn pareto_front_2d_max(points: &[[f64; 2]], ref_max: [f64; 2]) -> Vec<[f64; 2]> {
    let mut above: Vec<[f64; 2]> = points
        .iter()
        .copied()
        .filter(|p| p[0] > ref_max[0] && p[1] > ref_max[1])
        .collect();

    // Sort descending by x0, breaking ties descending by x1.
    above.sort_by(|a, b| b[0].total_cmp(&a[0]).then_with(|| b[1].total_cmp(&a[1])));

    let mut front = Vec::with_capacity(above.len());
    let mut best_y = f64::NEG_INFINITY;

    for p in above {
        if p[1] > best_y {
            best_y = p[1];
            front.push(p);
        }
    }

    // Reverse to strictly ascending x0, strictly descending x1.
    front.reverse();
    front
}

/// Exact 2D dominated hypervolume of `points` above `reference` under `senses`.
///
/// # Errors
///
/// Rejects non-finite points or reference coordinates.
#[cfg(feature = "alloc")]
pub fn hypervolume_2d(
    points: &[[f64; 2]],
    reference: [f64; 2],
    senses: [ObjectiveSense; 2],
) -> Result<f64, StatsError> {
    if !reference[0].is_finite() || !reference[1].is_finite() {
        return Err(StatsError::InvalidParameter);
    }

    let s = [senses[0].sign(), senses[1].sign()];
    let r = [s[0] * reference[0], s[1] * reference[1]];
    let mut max_pts = Vec::with_capacity(points.len());

    for &p in points {
        if !p[0].is_finite() || !p[1].is_finite() {
            return Err(StatsError::InvalidParameter);
        }

        max_pts.push([s[0] * p[0], s[1] * p[1]]);
    }

    let front = pareto_front_2d_max(&max_pts, r);
    let mut hv = 0.0_f64;
    let mut prev_x = r[0];

    for p in front {
        hv += (p[0] - prev_x) * (p[1] - r[1]);
        prev_x = p[0];
    }

    Ok(hv)
}

/// Exact 3D dominated hypervolume of `points` above `reference` under `senses`
/// via exact $z$-slab slicing.
///
/// # Errors
///
/// Rejects non-finite points or reference coordinates.
#[cfg(feature = "alloc")]
pub fn hypervolume_3d(
    points: &[[f64; 3]],
    reference: [f64; 3],
    senses: [ObjectiveSense; 3],
) -> Result<f64, StatsError> {
    if !reference.iter().all(|v| v.is_finite()) {
        return Err(StatsError::InvalidParameter);
    }

    let s = [senses[0].sign(), senses[1].sign(), senses[2].sign()];
    let r = [
        s[0] * reference[0],
        s[1] * reference[1],
        s[2] * reference[2],
    ];
    let mut above: Vec<[f64; 3]> = Vec::with_capacity(points.len());

    for &p in points {
        if !p.iter().all(|v| v.is_finite()) {
            return Err(StatsError::InvalidParameter);
        }

        let mp = [s[0] * p[0], s[1] * p[1], s[2] * p[2]];

        if mp[0] > r[0] && mp[1] > r[1] && mp[2] > r[2] {
            above.push(mp);
        }
    }

    if above.is_empty() {
        return Ok(0.0);
    }

    // Collect sorted unique z-levels starting at r[2].
    let mut zs: Vec<f64> = Vec::with_capacity(above.len() + 1);
    zs.push(r[2]);

    for p in &above {
        zs.push(p[2]);
    }

    zs.sort_by(f64::total_cmp);
    zs.dedup();

    let mut hv = 0.0_f64;
    let mut slice_2d: Vec<[f64; 2]> = Vec::new();

    for w in zs.windows(2) {
        let dz = w[1] - w[0];

        if dz <= 0.0 {
            continue;
        }

        slice_2d.clear();

        for p in &above {
            if p[2] >= w[1] {
                slice_2d.push([p[0], p[1]]);
            }
        }

        let front = pareto_front_2d_max(&slice_2d, [r[0], r[1]]);
        let mut area = 0.0_f64;
        let mut prev_x = r[0];

        for p in front {
            area += (p[0] - prev_x) * (p[1] - r[1]);
            prev_x = p[0];
        }

        hv += dz * area;
    }

    Ok(hv)
}

/// Exact analytical 2D Expected Hypervolume Improvement (`EHVI`) with exact
/// partial derivatives $\partial \text{EHVI} / \partial \mu_m$ and
/// $\partial \text{EHVI} / \partial \sigma_m$ via disjoint strip decomposition.
///
/// # Errors
///
/// Rejects non-finite inputs or negative standard deviations.
#[cfg(feature = "alloc")]
pub fn ehvi_2d(
    mean: [f64; 2],
    std: [f64; 2],
    pareto_front: &[[f64; 2]],
    reference: [f64; 2],
    senses: [ObjectiveSense; 2],
) -> Result<EhviValue<2>, StatsError> {
    if !mean.iter().all(|v| v.is_finite())
        || !std.iter().all(|&v| v.is_finite() && v >= 0.0)
        || !reference.iter().all(|v| v.is_finite())
    {
        return Err(StatsError::InvalidParameter);
    }

    let s = [senses[0].sign(), senses[1].sign()];
    let mu = [s[0] * mean[0], s[1] * mean[1]];
    let r = [s[0] * reference[0], s[1] * reference[1]];
    let mut pts = Vec::with_capacity(pareto_front.len());

    for &p in pareto_front {
        if !p[0].is_finite() || !p[1].is_finite() {
            return Err(StatsError::InvalidParameter);
        }

        pts.push([s[0] * p[0], s[1] * p[1]]);
    }

    let front = pareto_front_2d_max(&pts, r);
    let n = front.len();

    let mut total = 0.0_f64;
    let mut d_mu = [0.0_f64; 2];
    let mut d_sd = [0.0_f64; 2];

    for k in 0..=n {
        let lx = if k == 0 { r[0] } else { front[k - 1][0] };
        let ux = if k == n { f64::INFINITY } else { front[k][0] };
        let ly = if k == n { r[1] } else { front[k][1] };
        let uy = f64::INFINITY;

        let (px, dpx_dm, dpx_ds) = psi_1d(lx, ux, mu[0], std[0]);
        let (py, dpy_dm, dpy_ds) = psi_1d(ly, uy, mu[1], std[1]);

        total += px * py;
        d_mu[0] += dpx_dm * py;
        d_mu[1] += px * dpy_dm;
        d_sd[0] += dpx_ds * py;
        d_sd[1] += px * dpy_ds;
    }

    Ok(EhviValue {
        value: total,
        d_mean: [s[0] * d_mu[0], s[1] * d_mu[1]],
        d_std: d_sd,
    })
}

/// Exact analytical 3D Expected Hypervolume Improvement (`EHVI`) with exact
/// partial derivatives $\partial \text{EHVI} / \partial \mu_m$ and
/// $\partial \text{EHVI} / \partial \sigma_m$ via exact $z$-slab box decomposition.
///
/// # Errors
///
/// Rejects non-finite inputs or negative standard deviations.
#[cfg(feature = "alloc")]
pub fn ehvi_3d(
    mean: [f64; 3],
    std: [f64; 3],
    pareto_front: &[[f64; 3]],
    reference: [f64; 3],
    senses: [ObjectiveSense; 3],
) -> Result<EhviValue<3>, StatsError> {
    if !mean.iter().all(|v| v.is_finite())
        || !std.iter().all(|&v| v.is_finite() && v >= 0.0)
        || !reference.iter().all(|v| v.is_finite())
    {
        return Err(StatsError::InvalidParameter);
    }

    let s = [senses[0].sign(), senses[1].sign(), senses[2].sign()];
    let mu = [s[0] * mean[0], s[1] * mean[1], s[2] * mean[2]];
    let r = [
        s[0] * reference[0],
        s[1] * reference[1],
        s[2] * reference[2],
    ];
    let mut above: Vec<[f64; 3]> = Vec::with_capacity(pareto_front.len());

    for &p in pareto_front {
        if !p.iter().all(|v| v.is_finite()) {
            return Err(StatsError::InvalidParameter);
        }

        let mp = [s[0] * p[0], s[1] * p[1], s[2] * p[2]];

        if mp[0] > r[0] && mp[1] > r[1] && mp[2] > r[2] {
            above.push(mp);
        }
    }

    let mut zs: Vec<f64> = Vec::with_capacity(above.len() + 2);
    zs.push(r[2]);

    for p in &above {
        zs.push(p[2]);
    }

    zs.sort_by(f64::total_cmp);
    zs.dedup();
    zs.push(f64::INFINITY);

    let mut total = 0.0_f64;
    let mut d_mu = [0.0_f64; 3];
    let mut d_sd = [0.0_f64; 3];
    let mut slice_2d: Vec<[f64; 2]> = Vec::new();

    for w in zs.windows(2) {
        let (lz, uz) = (w[0], w[1]);
        let (pz, dpz_dm, dpz_ds) = psi_1d(lz, uz, mu[2], std[2]);

        if pz == 0.0 && dpz_dm == 0.0 && dpz_ds == 0.0 {
            continue;
        }

        slice_2d.clear();

        if uz.is_finite() {
            for p in &above {
                if p[2] >= uz {
                    slice_2d.push([p[0], p[1]]);
                }
            }
        }

        let front = pareto_front_2d_max(&slice_2d, [r[0], r[1]]);
        let n = front.len();

        for k in 0..=n {
            let lx = if k == 0 { r[0] } else { front[k - 1][0] };
            let ux = if k == n { f64::INFINITY } else { front[k][0] };
            let ly = if k == n { r[1] } else { front[k][1] };
            let uy = f64::INFINITY;

            let (px, dpx_dm, dpx_ds) = psi_1d(lx, ux, mu[0], std[0]);
            let (py, dpy_dm, dpy_ds) = psi_1d(ly, uy, mu[1], std[1]);

            total += px * py * pz;
            d_mu[0] += dpx_dm * py * pz;
            d_mu[1] += px * dpy_dm * pz;
            d_mu[2] += px * py * dpz_dm;
            d_sd[0] += dpx_ds * py * pz;
            d_sd[1] += px * dpy_ds * pz;
            d_sd[2] += px * py * dpz_ds;
        }
    }

    Ok(EhviValue {
        value: total,
        d_mean: [s[0] * d_mu[0], s[1] * d_mu[1], s[2] * d_mu[2]],
        d_std: d_sd,
    })
}

/// Batched / noisy Expected Hypervolume Improvement (`qNEHVI`) for `M ∈ {2, 3}`
/// objectives and batch size `q >= 1`, estimated via Owen-scrambled Sobol QMC
/// reparameterization.
///
/// Each element of `candidate_means` / `candidate_stds` gives the length-`M`
/// posterior mean and standard deviation for one candidate in the pending batch.
/// For `q = 1` and large `n_samples`, converges directly to exact [`ehvi_2d`]
/// / [`ehvi_3d`].
///
/// # Errors
///
/// Rejects unsupported objective dimensions (`M ∉ {2, 3}`), empty batches,
/// zero sample count, mismatched lengths, or non-finite/negative std parameters.
#[cfg(feature = "alloc")]
pub fn qnehvi(
    candidate_means: &[&[f64]],
    candidate_stds: &[&[f64]],
    pareto_front: &[&[f64]],
    reference: &[f64],
    senses: &[ObjectiveSense],
    n_samples: usize,
    seed: u64,
) -> Result<f64, StatsError> {
    let m = reference.len();

    if m != 2 && m != 3 {
        return Err(StatsError::InvalidDimension {
            requested: m,
            max: 3,
        });
    }

    let q = candidate_means.len();

    if q == 0 || n_samples == 0 {
        return Err(StatsError::InvalidSampleCount);
    }

    if candidate_stds.len() != q || senses.len() != m {
        return Err(StatsError::LengthMismatch {
            expected: q,
            actual: candidate_stds.len(),
        });
    }

    if !reference.iter().all(|v| v.is_finite()) {
        return Err(StatsError::InvalidParameter);
    }

    for (cm, cs) in candidate_means.iter().zip(candidate_stds.iter()) {
        if cm.len() != m || cs.len() != m {
            return Err(StatsError::LengthMismatch {
                expected: m,
                actual: cm.len(),
            });
        }

        if !cm.iter().all(|v| v.is_finite()) || !cs.iter().all(|&v| v.is_finite() && v >= 0.0) {
            return Err(StatsError::InvalidParameter);
        }
    }

    for p in pareto_front {
        if p.len() != m {
            return Err(StatsError::LengthMismatch {
                expected: m,
                actual: p.len(),
            });
        }

        if !p.iter().all(|v| v.is_finite()) {
            return Err(StatsError::InvalidParameter);
        }
    }

    let qmc_dim = q.checked_mul(m).ok_or(StatsError::InvalidSampleCount)?;
    let mut sobol = Sobol::with_scramble(qmc_dim, seed)?;
    let mut u_buf = vec![0.0_f64; qmc_dim];
    let mut sum_hvi = 0.0_f64;

    if m == 2 {
        let r = [reference[0], reference[1]];
        let s = [senses[0], senses[1]];
        let base_pts: Vec<[f64; 2]> = pareto_front.iter().map(|p| [p[0], p[1]]).collect();
        let base_hv = hypervolume_2d(&base_pts, r, s)?;
        let mut combined = Vec::with_capacity(base_pts.len() + q);

        for _ in 0..n_samples {
            sobol.next_into(&mut u_buf)?;
            combined.clear();
            combined.extend_from_slice(&base_pts);

            for b in 0..q {
                let z0 = normal_inv_cdf(u_buf[b * 2].clamp(1e-12, 1.0 - 1e-12));
                let z1 = normal_inv_cdf(u_buf[b * 2 + 1].clamp(1e-12, 1.0 - 1e-12));
                combined.push([
                    candidate_means[b][0] + candidate_stds[b][0] * z0,
                    candidate_means[b][1] + candidate_stds[b][1] * z1,
                ]);
            }

            let hv = hypervolume_2d(&combined, r, s)?;
            sum_hvi += (hv - base_hv).max(0.0);
        }
    } else {
        let r = [reference[0], reference[1], reference[2]];
        let s = [senses[0], senses[1], senses[2]];
        let base_pts: Vec<[f64; 3]> = pareto_front.iter().map(|p| [p[0], p[1], p[2]]).collect();
        let base_hv = hypervolume_3d(&base_pts, r, s)?;
        let mut combined = Vec::with_capacity(base_pts.len() + q);

        for _ in 0..n_samples {
            sobol.next_into(&mut u_buf)?;
            combined.clear();
            combined.extend_from_slice(&base_pts);

            for b in 0..q {
                let z0 = normal_inv_cdf(u_buf[b * 3].clamp(1e-12, 1.0 - 1e-12));
                let z1 = normal_inv_cdf(u_buf[b * 3 + 1].clamp(1e-12, 1.0 - 1e-12));
                let z2 = normal_inv_cdf(u_buf[b * 3 + 2].clamp(1e-12, 1.0 - 1e-12));
                combined.push([
                    candidate_means[b][0] + candidate_stds[b][0] * z0,
                    candidate_means[b][1] + candidate_stds[b][1] * z1,
                    candidate_means[b][2] + candidate_stds[b][2] * z2,
                ]);
            }

            let hv = hypervolume_3d(&combined, r, s)?;
            sum_hvi += (hv - base_hv).max(0.0);
        }
    }

    Ok(sum_hvi / (n_samples as f64))
}

// ============================================================================
// Active-Learning Failure-Boundary Criteria (Echard U, Bichon EFF, AK-MCS / AK-SS)
// ============================================================================

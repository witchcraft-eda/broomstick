use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;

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

/// Finite `f64` wrapper with total ordering and canonicalized `+0.0` for `BTreeMap` keys.
#[derive(Clone, Copy, Debug)]
struct TotalF64(f64);

impl TotalF64 {
    #[inline]
    fn new(v: f64) -> Self {
        Self(if v == 0.0 { 0.0 } else { v })
    }
}

impl PartialEq for TotalF64 {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.0.total_cmp(&other.0).is_eq()
    }
}

impl Eq for TotalF64 {}

impl PartialOrd for TotalF64 {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for TotalF64 {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0)
    }
}

/// Disjoint 2D non-dominated strip `[lower[0], upper_x] × [lower[1], +∞)` in maximization coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Cell2d {
    lower: [f64; 2],
    upper_x: f64,
}

/// Disjoint 3D non-dominated upper cell `[lower[0], upper_xy[0]] × [lower[1], upper_xy[1]] × [lower[2], +∞)`
/// in maximization coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Cell3d {
    lower: [f64; 3],
    upper_xy: [f64; 2],
}

/// Compact indexed 3D upper cell referencing deduplicated `x` / `y` tables
/// (with sentinel index `xs.len()` / `ys.len()` representing `+∞`).
#[derive(Clone, Copy, Debug)]
struct IndexedCell3d {
    lz: f64,
    ix_lo: u32,
    ix_hi: u32,
    iy_lo: u32,
    iy_hi: u32,
}

/// 1D closed-form truncated expected length $\Psi_1(l, +\infty; \mu, \sigma) = \mathbb{E}[\max(0, Y - l)]$
/// and its exact partial derivatives $(\partial_\mu, \partial_\sigma)$ for $Y \sim \mathcal{N}(\mu, \sigma^2)$
/// with precomputed `inv_std = 1.0 / std` (`std > 0`).
#[inline]
fn psi_1d_upper_inf_inv(l: f64, mean: f64, std: f64, inv_std: f64) -> (f64, f64, f64) {
    let diff = mean - l;
    let zl = diff * inv_std;

    if zl <= -39.0 {
        return (0.0, 0.0, 0.0);
    }

    if zl >= 39.0 {
        return (diff, 1.0, 0.0);
    }

    let cdfl = normal_cdf(zl);
    let pdfl = normal_pdf(zl);
    let ei_l = (diff * cdfl + std * pdfl).max(0.0);

    (ei_l, cdfl, pdfl)
}

/// 1D closed-form truncated expected length $\Psi_1(l, +\infty; \mu, \sigma) = \mathbb{E}[\max(0, Y - l)]$
/// and its exact partial derivatives $(\partial_\mu, \partial_\sigma)$ for $Y \sim \mathcal{N}(\mu, \sigma^2)$.
#[inline]
fn psi_1d_upper_inf(l: f64, mean: f64, std: f64) -> (f64, f64, f64) {
    if std == 0.0 {
        return if mean > l {
            (mean - l, 1.0, 0.0)
        } else {
            (0.0, 0.0, 0.0)
        };
    }

    psi_1d_upper_inf_inv(l, mean, std, 1.0 / std)
}

/// 1D closed-form truncated expected length $\Psi_1(l, u; \mu, \sigma) = \mathbb{E}[\max(0, \min(Y, u) - l)]$
/// and its exact partial derivatives $(\partial_\mu, \partial_\sigma)$ for $Y \sim \mathcal{N}(\mu, \sigma^2)$
/// with $l < u \le +\infty$.
#[inline]
fn psi_1d(l: f64, u: f64, mean: f64, std: f64) -> (f64, f64, f64) {
    if u.is_infinite() {
        return psi_1d_upper_inf(l, mean, std);
    }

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

    let zu = (mean - u) / std;
    let cdfu = normal_cdf(zu);
    let pdfu = normal_pdf(zu);
    let ei_u = ((mean - u) * cdfu + std * pdfu).max(0.0);

    ((ei_l - ei_u).max(0.0), cdfl - cdfu, pdfl - pdfu)
}

/// Extract the strictly non-dominated 2D Pareto front above `ref_max` in maximization
/// coordinates, sorted by strictly ascending `x0` (and strictly descending `x1`).
fn pareto_front_2d_max(points: &[[f64; 2]], ref_max: [f64; 2]) -> Vec<[f64; 2]> {
    let mut above: Vec<[f64; 2]> = points
        .iter()
        .copied()
        .filter(|p| p[0] > ref_max[0] && p[1] > ref_max[1])
        .collect();

    // Sort descending by x0, breaking ties descending by x1.
    above.sort_unstable_by(|a, b| b[0].total_cmp(&a[0]).then_with(|| b[1].total_cmp(&a[1])));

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

/// Exact $O(P \log P)$ descending-$z$ sweep maintaining the incremental 2D Pareto
/// staircase in a `BTreeMap`.
///
/// Accumulates the exact 3D dominated hypervolume above `r` and emits at most
/// $2P + 1$ pairwise-disjoint non-dominated upper boxes
/// $[l_x, u_x] \times [l_y, u_y] \times [l_z, +\infty)$ partitioning the entire
/// non-dominated region above `r`.
fn sweep_3d_descending_z(
    above: &mut [[f64; 3]],
    r: [f64; 3],
    mut emit_cell: impl FnMut(f64, f64, f64, f64, f64),
) -> f64 {
    above.sort_unstable_by(|a, b| {
        b[2].total_cmp(&a[2])
            .then_with(|| b[0].total_cmp(&a[0]))
            .then_with(|| b[1].total_cmp(&a[1]))
    });

    let mut staircase: BTreeMap<TotalF64, f64> = BTreeMap::new();
    let mut deleted: Vec<(TotalF64, f64)> = Vec::new();
    let mut hv = 0.0_f64;

    for &[raw_x, raw_y, pz] in above.iter() {
        let key = TotalF64::new(raw_x);
        let px = key.0;
        let py = if raw_y == 0.0 { 0.0 } else { raw_y };

        // Among all active points with x >= px, the smallest key has the largest y.
        let right_entry = staircase.range(key..).next().map(|(&k, &y)| (k, y));

        if let Some((_, y_right)) = right_entry
            && y_right >= py
        {
            continue;
        }

        // Collect all dominated staircase points (x <= px and y <= py) as a contiguous suffix.
        deleted.clear();
        let mut x_left = r[0];

        for (&kx, &ky) in staircase.range(..=key).rev() {
            if ky <= py {
                deleted.push((kx, ky));
            } else {
                x_left = kx.0;
                break;
            }
        }

        let y_right = match right_entry {
            Some((rx, ry)) if rx != key => ry,
            _ => r[1],
        };

        for &(kx, _) in &deleted {
            staircase.remove(&kx);
        }

        deleted.reverse();

        let mut delta_area = 0.0_f64;
        let mut cur_x = x_left;

        for &(kx, ky) in &deleted {
            let xj = kx.0;

            if xj > cur_x && py > ky {
                delta_area += (xj - cur_x) * (py - ky);
                emit_cell(cur_x, xj, ky, py, pz);
            }

            cur_x = xj;
        }

        if px > cur_x && py > y_right {
            delta_area += (px - cur_x) * (py - y_right);
            emit_cell(cur_x, px, y_right, py, pz);
        }

        hv += delta_area * (pz - r[2]);
        staircase.insert(key, py);
    }

    // Emit the final never-dominated 2D complement extended over [r[2], +∞).
    let mut prev_x = r[0];

    for (&kx, &ky) in &staircase {
        let xj = kx.0;

        if xj > prev_x {
            emit_cell(prev_x, xj, ky, f64::INFINITY, r[2]);
        }

        prev_x = xj;
    }

    emit_cell(prev_x, f64::INFINITY, r[1], f64::INFINITY, r[2]);

    hv
}

/// Zero-allocation exact 2D union volume of boxes `[l, pts[j]]` (`pts[j] > l`).
#[inline]
fn union_volume_2d_anchored(lx: f64, ly: f64, active: &mut [[f64; 2]]) -> f64 {
    match active.len() {
        0 => 0.0,
        1 => (active[0][0] - lx) * (active[0][1] - ly),
        2 => {
            let a = active[0];
            let b = active[1];
            let va = (a[0] - lx) * (a[1] - ly);
            let vb = (b[0] - lx) * (b[1] - ly);
            let vab = (a[0].min(b[0]) - lx) * (a[1].min(b[1]) - ly);

            (va + vb - vab).max(0.0)
        }
        _ => {
            active
                .sort_unstable_by(|a, b| b[0].total_cmp(&a[0]).then_with(|| b[1].total_cmp(&a[1])));

            let mut max_y = ly;
            let mut area = 0.0_f64;

            for &[x, y] in active.iter() {
                if y > max_y {
                    area += (x - lx) * (y - max_y);
                    max_y = y;
                }
            }

            area
        }
    }
}

/// Zero-allocation exact 3D union volume of boxes `[l, pts[j]]` (`pts[j] > l`),
/// using closed-form inclusion-exclusion for `k <= 3` and an in-place
/// descending-$z$ skyline sweep for arbitrary `k >= 4`.
#[inline]
fn union_volume_3d_anchored(
    lx: f64,
    ly: f64,
    lz: f64,
    active: &mut [[f64; 3]],
    skyline: &mut [[f64; 2]],
) -> f64 {
    #[inline]
    fn box_vol(p: [f64; 3], lx: f64, ly: f64, lz: f64) -> f64 {
        (p[0] - lx) * (p[1] - ly) * (p[2] - lz)
    }

    match active.len() {
        0 => 0.0,
        1 => box_vol(active[0], lx, ly, lz),
        2 => {
            let a = active[0];
            let b = active[1];
            let ab = [a[0].min(b[0]), a[1].min(b[1]), a[2].min(b[2])];

            (box_vol(a, lx, ly, lz) + box_vol(b, lx, ly, lz) - box_vol(ab, lx, ly, lz)).max(0.0)
        }
        3 => {
            let a = active[0];
            let b = active[1];
            let c = active[2];
            let ab = [a[0].min(b[0]), a[1].min(b[1]), a[2].min(b[2])];
            let ac = [a[0].min(c[0]), a[1].min(c[1]), a[2].min(c[2])];
            let bc = [b[0].min(c[0]), b[1].min(c[1]), b[2].min(c[2])];
            let abc = [ab[0].min(c[0]), ab[1].min(c[1]), ab[2].min(c[2])];

            (box_vol(a, lx, ly, lz) + box_vol(b, lx, ly, lz) + box_vol(c, lx, ly, lz)
                - box_vol(ab, lx, ly, lz)
                - box_vol(ac, lx, ly, lz)
                - box_vol(bc, lx, ly, lz)
                + box_vol(abc, lx, ly, lz))
            .max(0.0)
        }
        _ => {
            active.sort_unstable_by(|a, b| {
                b[2].total_cmp(&a[2])
                    .then_with(|| b[0].total_cmp(&a[0]))
                    .then_with(|| b[1].total_cmp(&a[1]))
            });

            let mut sky_len = 0_usize;
            let mut vol = 0.0_f64;

            for &[px, py, pz] in active.iter() {
                // Find first index in `skyline[..sky_len]` with x >= px.
                let mut pos = 0_usize;

                while pos < sky_len && skyline[pos][0] < px {
                    pos += 1;
                }

                if pos < sky_len && skyline[pos][1] >= py {
                    continue;
                }

                let same_x = pos < sky_len && skyline[pos][0] == px;
                let y_right = if pos < sky_len && !same_x {
                    skyline[pos][1]
                } else {
                    ly
                };

                let end = if same_x { pos + 1 } else { pos };
                let mut start = end;

                while start > 0 && skyline[start - 1][1] <= py {
                    start -= 1;
                }

                let x_left = if start == 0 {
                    lx
                } else {
                    skyline[start - 1][0]
                };

                let mut delta_area = 0.0_f64;
                let mut cur_x = x_left;

                for slot in &skyline[start..end] {
                    let [xj, yj] = *slot;

                    if xj > cur_x && py > yj {
                        delta_area += (xj - cur_x) * (py - yj);
                    }

                    cur_x = xj;
                }

                if px > cur_x && py > y_right {
                    delta_area += (px - cur_x) * (py - y_right);
                }

                vol += delta_area * (pz - lz);

                let del = end - start;

                if del == 0 {
                    skyline.copy_within(start..sky_len, start + 1);
                    skyline[start] = [px, py];
                    sky_len += 1;
                } else if del == 1 {
                    skyline[start] = [px, py];
                } else {
                    skyline[start] = [px, py];
                    skyline.copy_within(end..sky_len, start + 1);
                    sky_len -= del - 1;
                }
            }

            vol
        }
    }
}

/// Pre-allocated QMC workspace for zero-allocation `qNEHVI` evaluations via
/// [`Ehvi2dCache::qnehvi_with_workspace`] and [`Ehvi3dCache::qnehvi_with_workspace`].
///
/// Precomputes the Owen-scrambled Sobol standard-normal base draws once for a
/// fixed `(dim, batch_size, n_samples, seed)`, giving both strictly **0 heap
/// allocations** per acquisition call and common random numbers across inner
/// optimizer steps.
#[cfg(feature = "alloc")]
#[derive(Clone, Debug)]
pub struct QnehviWorkspace {
    dim: usize,
    batch_size: usize,
    n_samples: usize,
    z_samples: Vec<f64>,
    samples_2d: Vec<[f64; 2]>,
    active_2d: Vec<[f64; 2]>,
    samples_3d: Vec<[f64; 3]>,
    active_3d: Vec<[f64; 3]>,
    skyline_2d: Vec<[f64; 2]>,
}

#[cfg(feature = "alloc")]
impl QnehviWorkspace {
    /// Allocate and precompute QMC normal base draws for `dim ∈ {2, 3}`, batch
    /// size `batch_size >= 1`, and `n_samples >= 1` QMC draws.
    ///
    /// # Errors
    ///
    /// Rejects `dim ∉ {2, 3}`, zero `batch_size` or `n_samples`, or Sobol
    /// dimensionality overflow.
    pub fn new(
        dim: usize,
        batch_size: usize,
        n_samples: usize,
        seed: u64,
    ) -> Result<Self, StatsError> {
        if dim != 2 && dim != 3 {
            return Err(StatsError::InvalidDimension {
                requested: dim,
                max: 3,
            });
        }

        if batch_size == 0 || n_samples == 0 {
            return Err(StatsError::InvalidSampleCount);
        }

        let qmc_dim = batch_size
            .checked_mul(dim)
            .ok_or(StatsError::InvalidSampleCount)?;
        let total = n_samples
            .checked_mul(qmc_dim)
            .ok_or(StatsError::InvalidSampleCount)?;

        let mut sobol = Sobol::with_scramble(qmc_dim, seed)?;
        let mut u_buf = vec![0.0_f64; qmc_dim];
        let mut z_samples = Vec::with_capacity(total);

        for _ in 0..n_samples {
            sobol.next_into(&mut u_buf)?;

            for &u in &u_buf {
                z_samples.push(normal_inv_cdf(u.clamp(1e-12, 1.0 - 1e-12)));
            }
        }

        let (samples_2d, active_2d, samples_3d, active_3d, skyline_2d) = if dim == 2 {
            (
                vec![[0.0_f64; 2]; batch_size],
                vec![[0.0_f64; 2]; batch_size],
                Vec::new(),
                Vec::new(),
                Vec::new(),
            )
        } else {
            (
                Vec::new(),
                Vec::new(),
                vec![[0.0_f64; 3]; batch_size],
                vec![[0.0_f64; 3]; batch_size],
                vec![[0.0_f64; 2]; batch_size],
            )
        };

        Ok(Self {
            dim,
            batch_size,
            n_samples,
            z_samples,
            samples_2d,
            active_2d,
            samples_3d,
            active_3d,
            skyline_2d,
        })
    }

    /// Number of objectives (`2` or `3`) this workspace is configured for.
    #[inline]
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Pending candidate batch size `q`.
    #[inline]
    #[must_use]
    pub const fn batch_size(&self) -> usize {
        self.batch_size
    }

    /// Number of precomputed QMC samples.
    #[inline]
    #[must_use]
    pub const fn n_samples(&self) -> usize {
        self.n_samples
    }
}

/// Precomputed 2D Pareto non-dominated strip decomposition cache for
/// zero-allocation `EHVI` and box-clipped `qNEHVI` evaluation.
///
/// Built once per Pareto front in $O(P \log P)$ time with at most $P + 1$
/// disjoint upper strips; subsequent [`Self::evaluate`],
/// [`Self::evaluate_with_gradient`], and [`Self::qnehvi_with_workspace`] calls
/// perform **0 heap allocations**.
#[cfg(feature = "alloc")]
#[derive(Clone, Debug)]
pub struct Ehvi2dCache {
    signs: [f64; 2],
    hypervolume: f64,
    cells: Vec<Cell2d>,
}

#[cfg(feature = "alloc")]
impl Ehvi2dCache {
    /// Construct a 2D non-dominated box-decomposition cache for `pareto_front`
    /// above `reference` under `senses`.
    ///
    /// # Errors
    ///
    /// Rejects non-finite reference or Pareto-front coordinates.
    pub fn new(
        pareto_front: &[[f64; 2]],
        reference: [f64; 2],
        senses: [ObjectiveSense; 2],
    ) -> Result<Self, StatsError> {
        if !reference[0].is_finite() || !reference[1].is_finite() {
            return Err(StatsError::InvalidParameter);
        }

        let signs = [senses[0].sign(), senses[1].sign()];
        let r = [signs[0] * reference[0], signs[1] * reference[1]];
        let mut pts = Vec::with_capacity(pareto_front.len());

        for &p in pareto_front {
            if !p[0].is_finite() || !p[1].is_finite() {
                return Err(StatsError::InvalidParameter);
            }

            pts.push([signs[0] * p[0], signs[1] * p[1]]);
        }

        let front = pareto_front_2d_max(&pts, r);
        let n = front.len();

        let mut hypervolume = 0.0_f64;
        let mut prev_x = r[0];

        for &p in &front {
            hypervolume += (p[0] - prev_x) * (p[1] - r[1]);
            prev_x = p[0];
        }

        let mut cells = Vec::with_capacity(n + 1);

        for k in 0..=n {
            let lx = if k == 0 { r[0] } else { front[k - 1][0] };
            let ux = if k == n { f64::INFINITY } else { front[k][0] };
            let ly = if k == n { r[1] } else { front[k][1] };

            cells.push(Cell2d {
                lower: [lx, ly],
                upper_x: ux,
            });
        }

        Ok(Self {
            signs,
            hypervolume,
            cells,
        })
    }

    /// Exact dominated hypervolume of the cached 2D Pareto front above its reference point.
    #[inline]
    #[must_use]
    pub const fn hypervolume(&self) -> f64 {
        self.hypervolume
    }

    /// Number of disjoint non-dominated strips stored in the cache.
    #[inline]
    #[must_use]
    pub fn cell_count(&self) -> usize {
        self.cells.len()
    }

    /// Evaluate exact 2D `EHVI` at `(mean, std)` with **zero heap allocations**.
    ///
    /// # Errors
    ///
    /// Rejects non-finite means or non-finite / negative standard deviations.
    pub fn evaluate(&self, mean: [f64; 2], std: [f64; 2]) -> Result<f64, StatsError> {
        if !mean[0].is_finite()
            || !mean[1].is_finite()
            || !std[0].is_finite()
            || !std[1].is_finite()
            || std[0] < 0.0
            || std[1] < 0.0
        {
            return Err(StatsError::InvalidParameter);
        }

        let mu = [self.signs[0] * mean[0], self.signs[1] * mean[1]];
        let mut total = 0.0_f64;

        if std[0] > 0.0 && std[1] > 0.0 && !self.cells.is_empty() {
            let inv_s0 = 1.0 / std[0];
            let inv_s1 = 1.0 / std[1];
            let mut prev_ei_x =
                psi_1d_upper_inf_inv(self.cells[0].lower[0], mu[0], std[0], inv_s0).0;

            for cell in &self.cells {
                let next_ei_x = if cell.upper_x.is_infinite() {
                    0.0
                } else {
                    psi_1d_upper_inf_inv(cell.upper_x, mu[0], std[0], inv_s0).0
                };
                let px = (prev_ei_x - next_ei_x).max(0.0);
                prev_ei_x = next_ei_x;

                if px > 0.0 {
                    let py = psi_1d_upper_inf_inv(cell.lower[1], mu[1], std[1], inv_s1).0;
                    total += px * py;
                }
            }

            return Ok(total);
        }

        for cell in &self.cells {
            let (px, _, _) = psi_1d(cell.lower[0], cell.upper_x, mu[0], std[0]);
            let (py, _, _) = psi_1d_upper_inf(cell.lower[1], mu[1], std[1]);
            total += px * py;
        }

        Ok(total)
    }

    /// Evaluate exact 2D `EHVI` together with exact analytical partial derivatives
    /// $\partial \text{EHVI}/\partial \mu_m$ and $\partial \text{EHVI}/\partial \sigma_m$
    /// with **zero heap allocations**.
    ///
    /// # Errors
    ///
    /// Rejects non-finite means or non-finite / negative standard deviations.
    pub fn evaluate_with_gradient(
        &self,
        mean: [f64; 2],
        std: [f64; 2],
    ) -> Result<EhviValue<2>, StatsError> {
        if !mean[0].is_finite()
            || !mean[1].is_finite()
            || !std[0].is_finite()
            || !std[1].is_finite()
            || std[0] < 0.0
            || std[1] < 0.0
        {
            return Err(StatsError::InvalidParameter);
        }

        let mu = [self.signs[0] * mean[0], self.signs[1] * mean[1]];
        let mut total = 0.0_f64;
        let mut d_mu = [0.0_f64; 2];
        let mut d_sd = [0.0_f64; 2];

        if std[0] > 0.0 && std[1] > 0.0 && !self.cells.is_empty() {
            let inv_s0 = 1.0 / std[0];
            let inv_s1 = 1.0 / std[1];
            let mut prev_x = psi_1d_upper_inf_inv(self.cells[0].lower[0], mu[0], std[0], inv_s0);

            for cell in &self.cells {
                let next_x = if cell.upper_x.is_infinite() {
                    (0.0, 0.0, 0.0)
                } else {
                    psi_1d_upper_inf_inv(cell.upper_x, mu[0], std[0], inv_s0)
                };
                let px = (prev_x.0 - next_x.0).max(0.0);
                let dpx_dm = prev_x.1 - next_x.1;
                let dpx_ds = prev_x.2 - next_x.2;
                prev_x = next_x;

                let (py, dpy_dm, dpy_ds) =
                    psi_1d_upper_inf_inv(cell.lower[1], mu[1], std[1], inv_s1);

                total += px * py;
                d_mu[0] += dpx_dm * py;
                d_mu[1] += px * dpy_dm;
                d_sd[0] += dpx_ds * py;
                d_sd[1] += px * dpy_ds;
            }
        } else {
            for cell in &self.cells {
                let (px, dpx_dm, dpx_ds) = psi_1d(cell.lower[0], cell.upper_x, mu[0], std[0]);
                let (py, dpy_dm, dpy_ds) = psi_1d_upper_inf(cell.lower[1], mu[1], std[1]);

                total += px * py;
                d_mu[0] += dpx_dm * py;
                d_mu[1] += px * dpy_dm;
                d_sd[0] += dpx_ds * py;
                d_sd[1] += px * dpy_ds;
            }
        }

        Ok(EhviValue {
            value: total,
            d_mean: [self.signs[0] * d_mu[0], self.signs[1] * d_mu[1]],
            d_std: d_sd,
        })
    }

    /// Exact realized hypervolume improvement of a batch of `q` samples (already in
    /// maximization coordinates) clipped against the cached non-dominated strips.
    #[inline]
    fn hvi_batch_max(&self, samples_max: &[[f64; 2]], active: &mut [[f64; 2]]) -> f64 {
        let mut max_y0 = f64::NEG_INFINITY;
        let mut max_y1 = f64::NEG_INFINITY;

        for &[y0, y1] in samples_max {
            max_y0 = max_y0.max(y0);
            max_y1 = max_y1.max(y1);
        }

        let mut hvi = 0.0_f64;

        for cell in &self.cells {
            let lx = cell.lower[0];
            let ly = cell.lower[1];

            if max_y0 <= lx || max_y1 <= ly {
                continue;
            }

            let ux = cell.upper_x;
            let mut count = 0_usize;

            for &[y0, y1] in samples_max {
                if y0 > lx && y1 > ly {
                    active[count] = [y0.min(ux), y1];
                    count += 1;
                }
            }

            if count > 0 {
                hvi += union_volume_2d_anchored(lx, ly, &mut active[..count]);
            }
        }

        hvi
    }

    /// Evaluate batched 2D `qNEHVI` using box-clipped integration over the cached
    /// non-dominated strips and a pre-allocated [`QnehviWorkspace`] with **zero
    /// heap allocations**.
    ///
    /// # Errors
    ///
    /// Rejects workspace dimension/batch mismatches or non-finite / negative `std` inputs.
    pub fn qnehvi_with_workspace(
        &self,
        candidate_means: &[[f64; 2]],
        candidate_stds: &[[f64; 2]],
        workspace: &mut QnehviWorkspace,
    ) -> Result<f64, StatsError> {
        if workspace.dim != 2 {
            return Err(StatsError::InvalidDimension {
                requested: workspace.dim,
                max: 2,
            });
        }

        let q = workspace.batch_size;

        if candidate_means.len() != q || candidate_stds.len() != q {
            return Err(StatsError::LengthMismatch {
                expected: q,
                actual: candidate_means.len().min(candidate_stds.len()),
            });
        }

        for (cm, cs) in candidate_means.iter().zip(candidate_stds.iter()) {
            if !cm[0].is_finite()
                || !cm[1].is_finite()
                || !cs[0].is_finite()
                || !cs[1].is_finite()
                || cs[0] < 0.0
                || cs[1] < 0.0
            {
                return Err(StatsError::InvalidParameter);
            }
        }

        let s0 = self.signs[0];
        let s1 = self.signs[1];
        let stride = q * 2;
        let mut sum_hvi = 0.0_f64;

        for s in 0..workspace.n_samples {
            let z_row = &workspace.z_samples[s * stride..(s + 1) * stride];

            for b in 0..q {
                let y0 = candidate_means[b][0] + candidate_stds[b][0] * z_row[b * 2];
                let y1 = candidate_means[b][1] + candidate_stds[b][1] * z_row[b * 2 + 1];
                workspace.samples_2d[b] = [s0 * y0, s1 * y1];
            }

            sum_hvi += self.hvi_batch_max(&workspace.samples_2d, &mut workspace.active_2d);
        }

        Ok(sum_hvi / (workspace.n_samples as f64))
    }

    /// Evaluate batched 2D `qNEHVI` via box-clipped Owen-scrambled Sobol QMC
    /// integration over the cached non-dominated strips.
    ///
    /// # Errors
    ///
    /// Rejects empty batches, zero `n_samples`, mismatched lengths, or non-finite / negative `std`.
    pub fn qnehvi(
        &self,
        candidate_means: &[[f64; 2]],
        candidate_stds: &[[f64; 2]],
        n_samples: usize,
        seed: u64,
    ) -> Result<f64, StatsError> {
        let q = candidate_means.len();

        if q == 0 || n_samples == 0 {
            return Err(StatsError::InvalidSampleCount);
        }

        if candidate_stds.len() != q {
            return Err(StatsError::LengthMismatch {
                expected: q,
                actual: candidate_stds.len(),
            });
        }

        for (cm, cs) in candidate_means.iter().zip(candidate_stds.iter()) {
            if !cm[0].is_finite()
                || !cm[1].is_finite()
                || !cs[0].is_finite()
                || !cs[1].is_finite()
                || cs[0] < 0.0
                || cs[1] < 0.0
            {
                return Err(StatsError::InvalidParameter);
            }
        }

        let qmc_dim = q.checked_mul(2).ok_or(StatsError::InvalidSampleCount)?;
        let mut sobol = Sobol::with_scramble(qmc_dim, seed)?;
        let mut u_buf = vec![0.0_f64; qmc_dim];
        let mut samples = vec![[0.0_f64; 2]; q];
        let mut active = vec![[0.0_f64; 2]; q];
        let s0 = self.signs[0];
        let s1 = self.signs[1];
        let mut sum_hvi = 0.0_f64;

        for _ in 0..n_samples {
            sobol.next_into(&mut u_buf)?;

            for b in 0..q {
                let z0 = normal_inv_cdf(u_buf[b * 2].clamp(1e-12, 1.0 - 1e-12));
                let z1 = normal_inv_cdf(u_buf[b * 2 + 1].clamp(1e-12, 1.0 - 1e-12));
                samples[b] = [
                    s0 * (candidate_means[b][0] + candidate_stds[b][0] * z0),
                    s1 * (candidate_means[b][1] + candidate_stds[b][1] * z1),
                ];
            }

            sum_hvi += self.hvi_batch_max(&samples, &mut active);
        }

        Ok(sum_hvi / (n_samples as f64))
    }
}

/// Precomputed 3D Pareto non-dominated box-decomposition cache for
/// zero-allocation `EHVI` and box-clipped `qNEHVI` evaluation.
///
/// Built once per Pareto front in $O(P \log P)$ time via a descending-$z$
/// incremental 2D staircase sweep into at most $2P + 1$ pairwise-disjoint
/// non-dominated upper cells $[l_x, u_x] \times [l_y, u_y] \times [l_z, +\infty)$.
/// Subsequent [`Self::evaluate`], [`Self::evaluate_with_gradient`], and
/// [`Self::qnehvi_with_workspace`] calls perform **0 heap allocations**.
#[cfg(feature = "alloc")]
#[derive(Clone, Debug)]
pub struct Ehvi3dCache {
    signs: [f64; 3],
    hypervolume: f64,
    cells: Vec<Cell3d>,
    xs: Vec<f64>,
    ys: Vec<f64>,
    indexed: Vec<IndexedCell3d>,
}

#[cfg(feature = "alloc")]
impl Ehvi3dCache {
    /// Stack-table capacity for zero-allocation deduplicated 1D coordinate lookups
    /// during [`Self::evaluate`] and [`Self::evaluate_with_gradient`].
    const STACK_COORD_CAP: usize = 512;

    /// Construct a 3D non-dominated box-decomposition cache for `pareto_front`
    /// above `reference` under `senses` in $O(P \log P)$ time.
    ///
    /// # Errors
    ///
    /// Rejects non-finite reference or Pareto-front coordinates.
    pub fn new(
        pareto_front: &[[f64; 3]],
        reference: [f64; 3],
        senses: [ObjectiveSense; 3],
    ) -> Result<Self, StatsError> {
        if !reference.iter().all(|v| v.is_finite()) {
            return Err(StatsError::InvalidParameter);
        }

        let signs = [senses[0].sign(), senses[1].sign(), senses[2].sign()];
        let r = [
            signs[0] * reference[0],
            signs[1] * reference[1],
            signs[2] * reference[2],
        ];
        let mut above: Vec<[f64; 3]> = Vec::with_capacity(pareto_front.len());

        for &p in pareto_front {
            if !p.iter().all(|v| v.is_finite()) {
                return Err(StatsError::InvalidParameter);
            }

            let mp = [signs[0] * p[0], signs[1] * p[1], signs[2] * p[2]];

            if mp[0] > r[0] && mp[1] > r[1] && mp[2] > r[2] {
                above.push(mp);
            }
        }

        let canon = |v: f64| if v == 0.0 { 0.0 } else { v };
        let mut cells = Vec::with_capacity(2 * above.len() + 1);
        let mut xs = Vec::with_capacity(above.len() + 2);
        let mut ys = Vec::with_capacity(above.len() + 2);
        let hypervolume = sweep_3d_descending_z(&mut above, r, |lx, ux, ly, uy, lz| {
            let lx = canon(lx);
            let ly = canon(ly);
            let ux = canon(ux);
            let uy = canon(uy);

            xs.push(lx);

            if ux.is_finite() {
                xs.push(ux);
            }

            ys.push(ly);

            if uy.is_finite() {
                ys.push(uy);
            }

            cells.push(Cell3d {
                lower: [lx, ly, lz],
                upper_xy: [ux, uy],
            });
        });

        xs.sort_unstable_by(f64::total_cmp);
        xs.dedup_by(|a, b| a.total_cmp(b).is_eq());
        ys.sort_unstable_by(f64::total_cmp);
        ys.dedup_by(|a, b| a.total_cmp(b).is_eq());

        let inf_x = xs.len() as u32;
        let inf_y = ys.len() as u32;
        let mut indexed = Vec::with_capacity(cells.len());

        for c in &cells {
            let ix_lo = xs.binary_search_by(|v| v.total_cmp(&c.lower[0])).unwrap() as u32;
            let ix_hi = if c.upper_xy[0].is_finite() {
                xs.binary_search_by(|v| v.total_cmp(&c.upper_xy[0]))
                    .unwrap() as u32
            } else {
                inf_x
            };
            let iy_lo = ys.binary_search_by(|v| v.total_cmp(&c.lower[1])).unwrap() as u32;
            let iy_hi = if c.upper_xy[1].is_finite() {
                ys.binary_search_by(|v| v.total_cmp(&c.upper_xy[1]))
                    .unwrap() as u32
            } else {
                inf_y
            };

            indexed.push(IndexedCell3d {
                lz: c.lower[2],
                ix_lo,
                ix_hi,
                iy_lo,
                iy_hi,
            });
        }

        Ok(Self {
            signs,
            hypervolume,
            cells,
            xs,
            ys,
            indexed,
        })
    }

    /// Exact dominated hypervolume of the cached 3D Pareto front above its reference point.
    #[inline]
    #[must_use]
    pub const fn hypervolume(&self) -> f64 {
        self.hypervolume
    }

    /// Number of disjoint non-dominated 3D upper cells stored in the cache ($\le 2P + 1$).
    #[inline]
    #[must_use]
    pub fn cell_count(&self) -> usize {
        self.cells.len()
    }

    /// Evaluate exact 3D `EHVI` at `(mean, std)` with **zero heap allocations**.
    ///
    /// # Errors
    ///
    /// Rejects non-finite means or non-finite / negative standard deviations.
    pub fn evaluate(&self, mean: [f64; 3], std: [f64; 3]) -> Result<f64, StatsError> {
        if !mean.iter().all(|v| v.is_finite()) || !std.iter().all(|&v| v.is_finite() && v >= 0.0) {
            return Err(StatsError::InvalidParameter);
        }

        let mu = [
            self.signs[0] * mean[0],
            self.signs[1] * mean[1],
            self.signs[2] * mean[2],
        ];

        let nx = self.xs.len();
        let ny = self.ys.len();

        if std[0] > 0.0 && std[1] > 0.0 && nx < Self::STACK_COORD_CAP && ny < Self::STACK_COORD_CAP
        {
            let inv_s0 = 1.0 / std[0];
            let inv_s1 = 1.0 / std[1];
            let mut ei_x = [0.0_f64; Self::STACK_COORD_CAP];
            let mut ei_y = [0.0_f64; Self::STACK_COORD_CAP];

            for (dst, &x) in ei_x[..nx].iter_mut().zip(&self.xs) {
                *dst = psi_1d_upper_inf_inv(x, mu[0], std[0], inv_s0).0;
            }

            for (dst, &y) in ei_y[..ny].iter_mut().zip(&self.ys) {
                *dst = psi_1d_upper_inf_inv(y, mu[1], std[1], inv_s1).0;
            }

            // Sentinel slots `ei_x[nx]` and `ei_y[ny]` remain 0.0 for `+∞` upper bounds.
            let mut total = 0.0_f64;
            let mut last_lz = f64::NAN;
            let mut pz = 0.0_f64;
            let inv_s2 = if std[2] > 0.0 { 1.0 / std[2] } else { 0.0 };

            for c in &self.indexed {
                let lz = c.lz;

                if lz != last_lz {
                    last_lz = lz;
                    pz = if std[2] > 0.0 {
                        psi_1d_upper_inf_inv(lz, mu[2], std[2], inv_s2).0
                    } else {
                        psi_1d_upper_inf(lz, mu[2], 0.0).0
                    };
                }

                if pz == 0.0 {
                    continue;
                }

                let px = (ei_x[c.ix_lo as usize] - ei_x[c.ix_hi as usize]).max(0.0);
                let py = (ei_y[c.iy_lo as usize] - ei_y[c.iy_hi as usize]).max(0.0);
                total += px * py * pz;
            }

            return Ok(total);
        }

        let mut total = 0.0_f64;
        let mut last_lz = f64::NAN;
        let mut pz = 0.0_f64;

        for cell in &self.cells {
            let lz = cell.lower[2];

            if lz != last_lz {
                last_lz = lz;
                pz = psi_1d_upper_inf(lz, mu[2], std[2]).0;
            }

            if pz == 0.0 {
                continue;
            }

            let px = psi_1d(cell.lower[0], cell.upper_xy[0], mu[0], std[0]).0;
            let py = psi_1d(cell.lower[1], cell.upper_xy[1], mu[1], std[1]).0;
            total += px * py * pz;
        }

        Ok(total)
    }

    /// Evaluate exact 3D `EHVI` together with exact analytical partial derivatives
    /// $\partial \text{EHVI}/\partial \mu_m$ and $\partial \text{EHVI}/\partial \sigma_m$
    /// with **zero heap allocations**.
    ///
    /// # Errors
    ///
    /// Rejects non-finite means or non-finite / negative standard deviations.
    pub fn evaluate_with_gradient(
        &self,
        mean: [f64; 3],
        std: [f64; 3],
    ) -> Result<EhviValue<3>, StatsError> {
        if !mean.iter().all(|v| v.is_finite()) || !std.iter().all(|&v| v.is_finite() && v >= 0.0) {
            return Err(StatsError::InvalidParameter);
        }

        let mu = [
            self.signs[0] * mean[0],
            self.signs[1] * mean[1],
            self.signs[2] * mean[2],
        ];

        let nx = self.xs.len();
        let ny = self.ys.len();
        let mut total = 0.0_f64;
        let mut d_mu = [0.0_f64; 3];
        let mut d_sd = [0.0_f64; 3];

        if std[0] > 0.0 && std[1] > 0.0 && nx < Self::STACK_COORD_CAP && ny < Self::STACK_COORD_CAP
        {
            let inv_s0 = 1.0 / std[0];
            let inv_s1 = 1.0 / std[1];
            let mut tbl_x = [(0.0_f64, 0.0_f64, 0.0_f64); Self::STACK_COORD_CAP];
            let mut tbl_y = [(0.0_f64, 0.0_f64, 0.0_f64); Self::STACK_COORD_CAP];

            for (dst, &x) in tbl_x[..nx].iter_mut().zip(&self.xs) {
                *dst = psi_1d_upper_inf_inv(x, mu[0], std[0], inv_s0);
            }

            for (dst, &y) in tbl_y[..ny].iter_mut().zip(&self.ys) {
                *dst = psi_1d_upper_inf_inv(y, mu[1], std[1], inv_s1);
            }

            let mut last_lz = f64::NAN;
            let mut pz = 0.0_f64;
            let mut dpz_dm = 0.0_f64;
            let mut dpz_ds = 0.0_f64;
            let inv_s2 = if std[2] > 0.0 { 1.0 / std[2] } else { 0.0 };

            for c in &self.indexed {
                let lz = c.lz;

                if lz != last_lz {
                    last_lz = lz;
                    (pz, dpz_dm, dpz_ds) = if std[2] > 0.0 {
                        psi_1d_upper_inf_inv(lz, mu[2], std[2], inv_s2)
                    } else {
                        psi_1d_upper_inf(lz, mu[2], 0.0)
                    };
                }

                if pz == 0.0 && dpz_dm == 0.0 && dpz_ds == 0.0 {
                    continue;
                }

                let xl = tbl_x[c.ix_lo as usize];
                let xu = tbl_x[c.ix_hi as usize];
                let yl = tbl_y[c.iy_lo as usize];
                let yu = tbl_y[c.iy_hi as usize];

                let px = (xl.0 - xu.0).max(0.0);
                let dpx_dm = xl.1 - xu.1;
                let dpx_ds = xl.2 - xu.2;

                let py = (yl.0 - yu.0).max(0.0);
                let dpy_dm = yl.1 - yu.1;
                let dpy_ds = yl.2 - yu.2;

                let py_pz = py * pz;
                let px_pz = px * pz;
                let px_py = px * py;

                total += px_py * pz;
                d_mu[0] += dpx_dm * py_pz;
                d_mu[1] += dpy_dm * px_pz;
                d_mu[2] += px_py * dpz_dm;
                d_sd[0] += dpx_ds * py_pz;
                d_sd[1] += dpy_ds * px_pz;
                d_sd[2] += px_py * dpz_ds;
            }
        } else {
            let mut last_lz = f64::NAN;
            let mut pz = 0.0_f64;
            let mut dpz_dm = 0.0_f64;
            let mut dpz_ds = 0.0_f64;

            for cell in &self.cells {
                let lz = cell.lower[2];

                if lz != last_lz {
                    last_lz = lz;
                    (pz, dpz_dm, dpz_ds) = psi_1d_upper_inf(lz, mu[2], std[2]);
                }

                if pz == 0.0 && dpz_dm == 0.0 && dpz_ds == 0.0 {
                    continue;
                }

                let (px, dpx_dm, dpx_ds) = psi_1d(cell.lower[0], cell.upper_xy[0], mu[0], std[0]);
                let (py, dpy_dm, dpy_ds) = psi_1d(cell.lower[1], cell.upper_xy[1], mu[1], std[1]);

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
            d_mean: [
                self.signs[0] * d_mu[0],
                self.signs[1] * d_mu[1],
                self.signs[2] * d_mu[2],
            ],
            d_std: d_sd,
        })
    }

    /// Exact realized 3D hypervolume improvement of a batch of `q` samples (in
    /// maximization coordinates) clipped directly against the cached non-dominated
    /// upper boxes with **zero heap allocations**.
    #[inline]
    fn hvi_batch_max(
        &self,
        samples_max: &[[f64; 3]],
        active: &mut [[f64; 3]],
        skyline: &mut [[f64; 2]],
    ) -> f64 {
        let mut max_y0 = f64::NEG_INFINITY;
        let mut max_y1 = f64::NEG_INFINITY;
        let mut max_y2 = f64::NEG_INFINITY;

        for &[y0, y1, y2] in samples_max {
            max_y0 = max_y0.max(y0);
            max_y1 = max_y1.max(y1);
            max_y2 = max_y2.max(y2);
        }

        let mut hvi = 0.0_f64;

        for cell in &self.cells {
            let lx = cell.lower[0];
            let ly = cell.lower[1];
            let lz = cell.lower[2];

            if max_y2 <= lz || max_y0 <= lx || max_y1 <= ly {
                continue;
            }

            let ux = cell.upper_xy[0];
            let uy = cell.upper_xy[1];
            let mut count = 0_usize;

            for &[y0, y1, y2] in samples_max {
                if y0 > lx && y1 > ly && y2 > lz {
                    active[count] = [y0.min(ux), y1.min(uy), y2];
                    count += 1;
                }
            }

            if count > 0 {
                hvi += union_volume_3d_anchored(lx, ly, lz, &mut active[..count], skyline);
            }
        }

        hvi
    }

    /// Evaluate batched 3D `qNEHVI` using box-clipped integration over the cached
    /// non-dominated upper cells and a pre-allocated [`QnehviWorkspace`] with
    /// **zero heap allocations**.
    ///
    /// # Errors
    ///
    /// Rejects workspace dimension/batch mismatches or non-finite / negative `std` inputs.
    pub fn qnehvi_with_workspace(
        &self,
        candidate_means: &[[f64; 3]],
        candidate_stds: &[[f64; 3]],
        workspace: &mut QnehviWorkspace,
    ) -> Result<f64, StatsError> {
        if workspace.dim != 3 {
            return Err(StatsError::InvalidDimension {
                requested: workspace.dim,
                max: 3,
            });
        }

        let q = workspace.batch_size;

        if candidate_means.len() != q || candidate_stds.len() != q {
            return Err(StatsError::LengthMismatch {
                expected: q,
                actual: candidate_means.len().min(candidate_stds.len()),
            });
        }

        for (cm, cs) in candidate_means.iter().zip(candidate_stds.iter()) {
            if !cm.iter().all(|v| v.is_finite()) || !cs.iter().all(|&v| v.is_finite() && v >= 0.0) {
                return Err(StatsError::InvalidParameter);
            }
        }

        let s0 = self.signs[0];
        let s1 = self.signs[1];
        let s2 = self.signs[2];
        let stride = q * 3;
        let mut sum_hvi = 0.0_f64;

        for s in 0..workspace.n_samples {
            let z_row = &workspace.z_samples[s * stride..(s + 1) * stride];

            for b in 0..q {
                let y0 = candidate_means[b][0] + candidate_stds[b][0] * z_row[b * 3];
                let y1 = candidate_means[b][1] + candidate_stds[b][1] * z_row[b * 3 + 1];
                let y2 = candidate_means[b][2] + candidate_stds[b][2] * z_row[b * 3 + 2];
                workspace.samples_3d[b] = [s0 * y0, s1 * y1, s2 * y2];
            }

            sum_hvi += self.hvi_batch_max(
                &workspace.samples_3d,
                &mut workspace.active_3d,
                &mut workspace.skyline_2d,
            );
        }

        Ok(sum_hvi / (workspace.n_samples as f64))
    }

    /// Evaluate batched 3D `qNEHVI` via box-clipped Owen-scrambled Sobol QMC
    /// integration over the cached non-dominated upper cells.
    ///
    /// # Errors
    ///
    /// Rejects empty batches, zero `n_samples`, mismatched lengths, or non-finite / negative `std`.
    pub fn qnehvi(
        &self,
        candidate_means: &[[f64; 3]],
        candidate_stds: &[[f64; 3]],
        n_samples: usize,
        seed: u64,
    ) -> Result<f64, StatsError> {
        let q = candidate_means.len();

        if q == 0 || n_samples == 0 {
            return Err(StatsError::InvalidSampleCount);
        }

        if candidate_stds.len() != q {
            return Err(StatsError::LengthMismatch {
                expected: q,
                actual: candidate_stds.len(),
            });
        }

        for (cm, cs) in candidate_means.iter().zip(candidate_stds.iter()) {
            if !cm.iter().all(|v| v.is_finite()) || !cs.iter().all(|&v| v.is_finite() && v >= 0.0) {
                return Err(StatsError::InvalidParameter);
            }
        }

        let qmc_dim = q.checked_mul(3).ok_or(StatsError::InvalidSampleCount)?;
        let mut sobol = Sobol::with_scramble(qmc_dim, seed)?;
        let mut u_buf = vec![0.0_f64; qmc_dim];
        let mut samples = vec![[0.0_f64; 3]; q];
        let mut active = vec![[0.0_f64; 3]; q];
        let mut skyline = vec![[0.0_f64; 2]; q];
        let s0 = self.signs[0];
        let s1 = self.signs[1];
        let s2 = self.signs[2];
        let mut sum_hvi = 0.0_f64;

        for _ in 0..n_samples {
            sobol.next_into(&mut u_buf)?;

            for b in 0..q {
                let z0 = normal_inv_cdf(u_buf[b * 3].clamp(1e-12, 1.0 - 1e-12));
                let z1 = normal_inv_cdf(u_buf[b * 3 + 1].clamp(1e-12, 1.0 - 1e-12));
                let z2 = normal_inv_cdf(u_buf[b * 3 + 2].clamp(1e-12, 1.0 - 1e-12));
                samples[b] = [
                    s0 * (candidate_means[b][0] + candidate_stds[b][0] * z0),
                    s1 * (candidate_means[b][1] + candidate_stds[b][1] * z1),
                    s2 * (candidate_means[b][2] + candidate_stds[b][2] * z2),
                ];
            }

            sum_hvi += self.hvi_batch_max(&samples, &mut active, &mut skyline);
        }

        Ok(sum_hvi / (n_samples as f64))
    }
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
/// via an $O(P \log P)$ descending-$z$ incremental 2D Pareto staircase sweep.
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

    Ok(sweep_3d_descending_z(&mut above, r, |_, _, _, _, _| {}))
}

/// Exact analytical 2D Expected Hypervolume Improvement (`EHVI`) with exact
/// partial derivatives $\partial \text{EHVI} / \partial \mu_m$ and
/// $\partial \text{EHVI} / \partial \sigma_m$ via disjoint strip decomposition.
///
/// For repeated queries against the same Pareto front, prefer [`Ehvi2dCache`].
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
    if !mean.iter().all(|v| v.is_finite()) || !std.iter().all(|&v| v.is_finite() && v >= 0.0) {
        return Err(StatsError::InvalidParameter);
    }

    let cache = Ehvi2dCache::new(pareto_front, reference, senses)?;

    cache.evaluate_with_gradient(mean, std)
}

/// Exact analytical 3D Expected Hypervolume Improvement (`EHVI`) with exact
/// partial derivatives $\partial \text{EHVI} / \partial \mu_m$ and
/// $\partial \text{EHVI} / \partial \sigma_m$ via $O(P \log P)$ disjoint
/// box decomposition.
///
/// For repeated queries against the same Pareto front, prefer [`Ehvi3dCache`].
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
    if !mean.iter().all(|v| v.is_finite()) || !std.iter().all(|&v| v.is_finite() && v >= 0.0) {
        return Err(StatsError::InvalidParameter);
    }

    let cache = Ehvi3dCache::new(pareto_front, reference, senses)?;

    cache.evaluate_with_gradient(mean, std)
}

/// Batched / noisy Expected Hypervolume Improvement (`qNEHVI`) for `M ∈ {2, 3}`
/// objectives and batch size `q >= 1`, estimated via Owen-scrambled Sobol QMC
/// reparameterization clipped directly against the cached non-dominated box
/// decomposition ([`Ehvi2dCache`] / [`Ehvi3dCache`]).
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

    if m == 2 {
        let r = [reference[0], reference[1]];
        let s = [senses[0], senses[1]];
        let base_pts: Vec<[f64; 2]> = pareto_front.iter().map(|p| [p[0], p[1]]).collect();
        let means: Vec<[f64; 2]> = candidate_means.iter().map(|c| [c[0], c[1]]).collect();
        let stds: Vec<[f64; 2]> = candidate_stds.iter().map(|c| [c[0], c[1]]).collect();
        let cache = Ehvi2dCache::new(&base_pts, r, s)?;

        cache.qnehvi(&means, &stds, n_samples, seed)
    } else {
        let r = [reference[0], reference[1], reference[2]];
        let s = [senses[0], senses[1], senses[2]];
        let base_pts: Vec<[f64; 3]> = pareto_front.iter().map(|p| [p[0], p[1], p[2]]).collect();
        let means: Vec<[f64; 3]> = candidate_means.iter().map(|c| [c[0], c[1], c[2]]).collect();
        let stds: Vec<[f64; 3]> = candidate_stds.iter().map(|c| [c[0], c[1], c[2]]).collect();
        let cache = Ehvi3dCache::new(&base_pts, r, s)?;

        cache.qnehvi(&means, &stds, n_samples, seed)
    }
}

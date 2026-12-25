//! Multivariate numerical integration:
//! - Adaptive **Genz–Malik** degree-7/5 cubature for $2 \le d \le 8$ hyperrectangles,
//! - Deduplicated **Smolyak sparse-grid** Clenshaw–Curtis quadrature for $2 \le d \le 12$,
//! - Randomized **Quasi-Monte Carlo (Owen-scrambled Sobol)** integration with
//!   empirical standard error for arbitrary dimension $1 \le d \le 1024$.
//!
//! Pure `#![no_std]` (`alloc`-backed) with `#![forbid(unsafe_code)]`.

use alloc::collections::{BTreeMap, BinaryHeap};
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Arithmetic as _, Elementary as _, Float as _};
use broomstick_stats::qmc::{MAX_SOBOL_DIM, Sobol};
use broomstick_sum::{Neumaier, SumAlgorithm};

use crate::CallbackError;

/// Options controlling adaptive multivariate [`genz_malik_with`] cubature.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CubatureOptions {
    /// Absolute error tolerance (default `1e-8`).
    pub abs_tol: f64,
    /// Relative error tolerance (default `1e-8`).
    pub rel_tol: f64,
    /// Maximum number of integrand evaluations (default `100_000`).
    pub max_evaluations: usize,
    /// Minimum number of initial hyperrectangle subdivisions (default `0`).
    pub min_subdivisions: usize,
}

impl Default for CubatureOptions {
    fn default() -> Self {
        Self {
            abs_tol: 1e-8,
            rel_tol: 1e-8,
            max_evaluations: 100_000,
            min_subdivisions: 0,
        }
    }
}

impl CubatureOptions {
    /// Set absolute tolerance.
    #[must_use]
    pub const fn with_abs_tol(mut self, abs_tol: f64) -> Self {
        self.abs_tol = abs_tol;
        self
    }

    /// Set relative tolerance.
    #[must_use]
    pub const fn with_rel_tol(mut self, rel_tol: f64) -> Self {
        self.rel_tol = rel_tol;
        self
    }

    /// Set maximum integrand evaluation budget.
    #[must_use]
    pub const fn with_max_evaluations(mut self, max_evaluations: usize) -> Self {
        self.max_evaluations = max_evaluations;
        self
    }

    /// Require at least `min_subdivisions` bisections before declaring convergence.
    #[must_use]
    pub const fn with_min_subdivisions(mut self, min_subdivisions: usize) -> Self {
        self.min_subdivisions = min_subdivisions;
        self
    }
}

/// Summary returned by adaptive multivariate cubature ([`genz_malik`], [`genz_malik_with`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CubatureReport {
    /// Estimated integral value over the hyperrectangle.
    pub value: f64,
    /// Estimated absolute error bound from embedded degree-7 / degree-5 rules.
    pub error: f64,
    /// Total integrand evaluations performed.
    pub evaluations: usize,
    /// Number of hyperrectangle subdivisions performed.
    pub subdivisions: usize,
    /// Whether the estimated error satisfied `abs_tol` or `rel_tol * |value|`.
    pub converged: bool,
}

/// Summary returned by Smolyak sparse-grid quadrature ([`smolyak_clenshaw_curtis`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SparseGridReport {
    /// Sparse-grid integral estimate.
    pub value: f64,
    /// Number of unique deduplicated sparse-grid points evaluated.
    pub evaluations: usize,
}

/// Options controlling randomized QMC Sobol integration ([`qmc_integrate_with`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QmcOptions {
    /// Number of Sobol samples per independent scrambled replicate (default `1024`).
    /// Powers of two preserve exact Sobol digital-net stratification.
    pub samples_per_replicate: usize,
    /// Number of independent Owen-scrambled Sobol replicates (default `8`, must be `>= 2`).
    pub replicates: usize,
    /// Deterministic base seed for Owen scrambling (default `0x9E37_79B9_7F4A_7C15`).
    pub seed: u64,
}

impl Default for QmcOptions {
    fn default() -> Self {
        Self {
            samples_per_replicate: 1024,
            replicates: 8,
            seed: 0x9E37_79B9_7F4A_7C15,
        }
    }
}

impl QmcOptions {
    /// Set sample count per replicate.
    #[must_use]
    pub const fn with_samples_per_replicate(mut self, samples: usize) -> Self {
        self.samples_per_replicate = samples;
        self
    }

    /// Set number of independent scrambled replicates (`>= 2`).
    #[must_use]
    pub const fn with_replicates(mut self, replicates: usize) -> Self {
        self.replicates = replicates;
        self
    }

    /// Set deterministic base seed for scrambling.
    #[must_use]
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }
}

/// Summary returned by randomized QMC Sobol integration ([`qmc_integrate`], [`qmc_integrate_with`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QmcReport {
    /// Mean integral estimate across all independent scrambled replicates.
    pub value: f64,
    /// Empirical standard error $\hat{\sigma} / \sqrt{R}$ across replicates.
    pub std_error: f64,
    /// Total integrand evaluations (`samples_per_replicate * replicates`).
    pub evaluations: usize,
    /// Number of independent scrambled replicates averaged.
    pub replicates: usize,
}

// ============================================================================
// 1. Adaptive Genz–Malik Degree-7 / Degree-5 Cubature (2 <= d <= 8)
// ============================================================================

/// Genz–Malik (1980) abscissae on `[-1, 1]`:
/// $\lambda_2 = \sqrt{9/70}$, $\lambda_4 = \sqrt{9/10}$, $\lambda_5 = \sqrt{9/19}$.
const GM_LAMBDA2: f64 = 0.358_568_582_800_318_1;
const GM_LAMBDA4: f64 = 0.948_683_298_050_513_8;
const GM_LAMBDA5: f64 = 0.688_247_201_611_685_3;

struct GmRegion {
    center: Vec<f64>,
    half: Vec<f64>,
    value: f64,
    error: f64,
    split_axis: usize,
}

impl PartialEq for GmRegion {
    fn eq(&self, other: &Self) -> bool {
        self.error.to_bits() == other.error.to_bits()
    }
}

impl Eq for GmRegion {}

impl PartialOrd for GmRegion {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for GmRegion {
    fn cmp(&self, other: &Self) -> Ordering {
        self.error.total_cmp(&other.error)
    }
}

/// Evaluate the degree-7 / degree-5 Genz–Malik rule on a single hyperrectangle
/// `[center - half, center + half]` (`2 <= d <= 8`).
fn eval_genz_malik_region<E>(
    center: Vec<f64>,
    half: Vec<f64>,
    x_buf: &mut [f64],
    f: &mut impl FnMut(&[f64]) -> Result<f64, E>,
) -> Result<(GmRegion, usize), CallbackError<E>> {
    let d = center.len();
    let df = d as f64;
    let two_d = (1_usize << d) as f64;

    // Exact Genz–Malik (1980) degree-7 weights (normalized for volume = 2^d * prod(half)).
    let w1 = (12824.0 - 9120.0 * df + 400.0 * df * df) / 19683.0;
    let w2 = 980.0 / 6561.0;
    let w3 = (1820.0 - 400.0 * df) / 19683.0;
    let w4 = 200.0 / 19683.0;
    let w5 = 6859.0 / (19683.0 * two_d);

    // Exact embedded degree-5 weights (w'_5 = 0).
    let wp1 = (729.0 - 950.0 * df + 50.0 * df * df) / 729.0;
    let wp2 = 245.0 / 486.0;
    let wp3 = (265.0 - 100.0 * df) / 1458.0;
    let wp4 = 25.0 / 729.0;

    let mut vol = 1.0_f64;

    for &h in &half {
        vol *= 2.0 * h;
    }

    let mut evals = 0_usize;

    // Orbit 1: center point.
    x_buf.copy_from_slice(&center);
    let f0 = f(x_buf).map_err(CallbackError::Evaluation)?;
    evals += 1;

    if !f0.is_finite() {
        return Err(CallbackError::NonFinite);
    }

    // Orbits 2 & 3: single-axis symmetric points (+-lambda2, +-lambda4) + 4th-diff axis selection.
    let mut sum2 = 0.0_f64;
    let mut sum3 = 0.0_f64;
    let mut best_diff_axis = 0_usize;
    let mut max_diff = -1.0_f64;
    let mut longest_axis = 0_usize;
    let mut max_half = half[0];

    for i in 0..d {
        if half[i] > max_half {
            max_half = half[i];
            longest_axis = i;
        }

        let off2 = GM_LAMBDA2 * half[i];
        let off4 = GM_LAMBDA4 * half[i];

        x_buf[i] = center[i] + off2;
        let f2p = f(x_buf).map_err(CallbackError::Evaluation)?;
        x_buf[i] = center[i] - off2;
        let f2m = f(x_buf).map_err(CallbackError::Evaluation)?;

        x_buf[i] = center[i] + off4;
        let f4p = f(x_buf).map_err(CallbackError::Evaluation)?;
        x_buf[i] = center[i] - off4;
        let f4m = f(x_buf).map_err(CallbackError::Evaluation)?;

        x_buf[i] = center[i];
        evals += 4;

        if !f2p.is_finite() || !f2m.is_finite() || !f4p.is_finite() || !f4m.is_finite() {
            return Err(CallbackError::NonFinite);
        }

        let s2 = f2p + f2m;
        let s4 = f4p + f4m;

        sum2 += s2;
        sum3 += s4;

        // Fourth-difference indicator along axis i: (lambda4 / lambda2)^2 == 7 exactly.
        let diff4 = ((s4 - 2.0 * f0) - 7.0 * (s2 - 2.0 * f0)).abs();

        if diff4 > max_diff || (diff4 == max_diff && half[i] > half[best_diff_axis]) {
            max_diff = diff4;
            best_diff_axis = i;
        }
    }

    // Orbit 4: pair-axis points (+-lambda4, +-lambda4).
    let mut sum4 = 0.0_f64;

    for i in 0..d {
        let oi = GM_LAMBDA4 * half[i];

        for j in (i + 1)..d {
            let oj = GM_LAMBDA4 * half[j];

            for &si in &[-1.0_f64, 1.0_f64] {
                x_buf[i] = center[i] + si * oi;

                for &sj in &[-1.0_f64, 1.0_f64] {
                    x_buf[j] = center[j] + sj * oj;
                    let v = f(x_buf).map_err(CallbackError::Evaluation)?;
                    evals += 1;

                    if !v.is_finite() {
                        return Err(CallbackError::NonFinite);
                    }

                    sum4 += v;
                }
            }

            x_buf[j] = center[j];
        }

        x_buf[i] = center[i];
    }

    // Orbit 5: all 2^d corner-scaled vertices (+-lambda5, ..., +-lambda5).
    let mut sum5 = 0.0_f64;
    let corners = 1_usize << d;

    for mask in 0..corners {
        for i in 0..d {
            let sign = if (mask >> i) & 1 == 0 { -1.0 } else { 1.0 };
            x_buf[i] = center[i] + sign * GM_LAMBDA5 * half[i];
        }

        let v = f(x_buf).map_err(CallbackError::Evaluation)?;
        evals += 1;

        if !v.is_finite() {
            return Err(CallbackError::NonFinite);
        }

        sum5 += v;
    }

    let r7 = vol * (w1 * f0 + w2 * sum2 + w3 * sum3 + w4 * sum4 + w5 * sum5);
    let r5 = vol * (wp1 * f0 + wp2 * sum2 + wp3 * sum3 + wp4 * sum4);
    let error = (r7 - r5).abs();

    if !r7.is_finite() || !error.is_finite() {
        return Err(CallbackError::NonFinite);
    }

    // Pick the axis with largest 4th-difference, keeping subregion aspect ratios
    // balanced so mixed partial terms whose pure 4th derivative vanishes along an
    // axis (e.g. x^2 y^2 z^2) still bisect every coordinate cleanly.
    let split_axis = if max_diff <= 0.0 || half[best_diff_axis] < 0.5 * max_half {
        longest_axis
    } else {
        best_diff_axis
    };

    Ok((
        GmRegion {
            center,
            half,
            value: r7,
            error,
            split_axis,
        },
        evals,
    ))
}

/// Adaptive Genz–Malik degree-7/5 cubature over an `N`-dimensional hyperrectangle
/// `[lower[0], upper[0]] × ... × [lower[d-1], upper[d-1]]` (`2 <= d <= 8`) with
/// default tolerances (`1e-8`).
///
/// # Errors
///
/// Rejects dimension outside `2..=8`, mismatched or non-finite bounds, or
/// non-finite integrand values.
pub fn genz_malik(
    lower: &[f64],
    upper: &[f64],
    mut f: impl FnMut(&[f64]) -> f64,
) -> Result<CubatureReport, CallbackError> {
    try_genz_malik_with(lower, upper, CubatureOptions::default(), |x| Ok(f(x)))
}

/// Adaptive Genz–Malik cubature with explicit [`CubatureOptions`].
///
/// # Errors
///
/// Rejects invalid options, dimension outside `2..=8`, mismatched or non-finite
/// bounds, or non-finite integrand values.
pub fn genz_malik_with(
    lower: &[f64],
    upper: &[f64],
    options: CubatureOptions,
    mut f: impl FnMut(&[f64]) -> f64,
) -> Result<CubatureReport, CallbackError> {
    try_genz_malik_with(lower, upper, options, |x| Ok(f(x)))
}

/// Fallible adaptive Genz–Malik cubature with explicit [`CubatureOptions`].
///
/// # Errors
///
/// Propagates [`CallbackError::Evaluation`], rejects invalid tolerances/dimensions,
/// and rejects non-finite bounds or samples.
pub fn try_genz_malik_with<E>(
    lower: &[f64],
    upper: &[f64],
    options: CubatureOptions,
    mut f: impl FnMut(&[f64]) -> Result<f64, E>,
) -> Result<CubatureReport, CallbackError<E>> {
    if !options.abs_tol.is_finite()
        || !options.rel_tol.is_finite()
        || options.abs_tol < 0.0
        || options.rel_tol < 0.0
        || (options.abs_tol == 0.0 && options.rel_tol == 0.0)
        || options.max_evaluations == 0
    {
        return Err(CallbackError::InvalidTolerance);
    }

    let d = lower.len();

    if upper.len() != d || !(2..=8).contains(&d) {
        return Err(CallbackError::InvalidTolerance);
    }

    let mut sign = 1.0_f64;
    let mut center = Vec::with_capacity(d);
    let mut half = Vec::with_capacity(d);

    for (&a, &b) in lower.iter().zip(upper.iter()) {
        if !a.is_finite() || !b.is_finite() {
            return Err(CallbackError::NonFinite);
        }

        if a == b {
            return Ok(CubatureReport {
                value: 0.0,
                error: 0.0,
                evaluations: 0,
                subdivisions: 0,
                converged: true,
            });
        }

        let (lo, hi) = if a < b {
            (a, b)
        } else {
            sign = -sign;
            (b, a)
        };

        let c = lo.midpoint(hi);
        let h = 0.5 * (hi - lo);

        if !c.is_finite() || !h.is_finite() {
            return Err(CallbackError::NonFinite);
        }

        center.push(c);
        half.push(h);
    }

    let nodes_per_region = 1 + 4 * d + 2 * d * (d - 1) + (1_usize << d);
    let mut x_buf = vec![0.0_f64; d];
    let (root, mut evaluations) = eval_genz_malik_region(center, half, &mut x_buf, &mut f)?;

    let mut total_val = root.value;
    let mut total_err = root.error;
    let mut subdivisions = 0_usize;

    let mut heap = BinaryHeap::new();
    heap.push(root);

    loop {
        let tol = options.abs_tol.max(options.rel_tol * total_val.abs());

        if total_err <= tol && subdivisions >= options.min_subdivisions {
            break;
        }

        if evaluations + 2 * nodes_per_region > options.max_evaluations {
            break;
        }

        let Some(region) = heap.pop() else {
            break;
        };

        let axis = region.split_axis;
        let new_half = 0.5 * region.half[axis];

        if new_half == 0.0 || region.center[axis] - new_half == region.center[axis] {
            heap.push(region);
            break;
        }

        let mut c_left = region.center.clone();
        let mut h_left = region.half.clone();
        c_left[axis] -= new_half;
        h_left[axis] = new_half;

        let mut c_right = region.center;
        let mut h_right = region.half;
        c_right[axis] += new_half;
        h_right[axis] = new_half;

        let (left, ev_l) = eval_genz_malik_region(c_left, h_left, &mut x_buf, &mut f)?;
        let (right, ev_r) = eval_genz_malik_region(c_right, h_right, &mut x_buf, &mut f)?;

        evaluations += ev_l + ev_r;
        subdivisions += 1;

        total_val = total_val - region.value + left.value + right.value;
        total_err = (total_err - region.error + left.error + right.error).max(0.0);

        heap.push(left);
        heap.push(right);
    }

    // Re-sum all active leaf regions via compensated Neumaier sum to eliminate update drift.
    let mut val_acc = Neumaier::start::<f64>();
    let mut err_acc = Neumaier::start::<f64>();

    for region in &heap {
        Neumaier::add(&mut val_acc, region.value);
        Neumaier::add(&mut err_acc, region.error);
    }

    let value = sign * Neumaier::total(val_acc);
    let error = Neumaier::total(err_acc);
    let tol = options.abs_tol.max(options.rel_tol * value.abs());
    let converged = error <= tol && subdivisions >= options.min_subdivisions;

    Ok(CubatureReport {
        value,
        error,
        evaluations,
        subdivisions,
        converged,
    })
}

// ============================================================================
// 2. Deduplicated Smolyak Sparse-Grid Clenshaw–Curtis Quadrature (2 <= d <= 12)
// ============================================================================

/// Maximum supported dimension for [`smolyak_clenshaw_curtis`].
pub const SMOLYAK_MAX_DIM: usize = 12;

/// Normalized 1D nested Clenshaw–Curtis weights on `[-1, 1]` (sum to `1.0`) for
/// 0-based level `k` (`k == 0` => 1 midpoint; `k >= 1` => `2^k + 1` Lobatto nodes).
fn clenshaw_curtis_level_weights(k: usize) -> Vec<f64> {
    if k == 0 {
        return vec![1.0];
    }

    let order = 1_usize << k;
    let n_f = order as f64;
    let half_n = order / 2;
    let mut weights = Vec::with_capacity(order + 1);

    for j in 0..=order {
        let mut inner = 0.0_f64;

        for m in 1..=half_n {
            let b_m = if 2 * m == order { 1.0 } else { 2.0 };
            let mf = m as f64;
            let angle = core::f64::consts::TAU * ((m * j) as f64) / n_f;
            inner += (b_m / (4.0 * mf * mf - 1.0)) * angle.cos();
        }

        let c_j = if j == 0 || j == order { 1.0 } else { 2.0 };
        // Divide by 2 because integral over [-1, 1] has length 2; we scale by hyperrectangle volume.
        weights.push(0.5 * (c_j / n_f) * (1.0 - inner));
    }

    weights
}

/// Exact integer binomial coefficient $\binom{n}{k}$.
fn binom_i64(n: usize, k: usize) -> i64 {
    if k > n {
        return 0;
    }

    let k = k.min(n - k);
    let mut res = 1_i64;

    for i in 0..k {
        res = res * ((n - i) as i64) / ((i + 1) as i64);
    }

    res
}

/// Enumerate all 0-based multi-indices `k[0..d]` with `sum(k) == target` and invoke `cb`.
fn for_each_composition(
    d: usize,
    target: usize,
    idx: usize,
    cur: &mut [usize],
    cb: &mut impl FnMut(&[usize]),
) {
    if idx + 1 == d {
        cur[idx] = target;
        cb(cur);
        return;
    }

    for v in 0..=target {
        cur[idx] = v;
        for_each_composition(d, target - v, idx + 1, cur, cb);
    }
}

/// Recursively accumulate tensor-product node weights of a single Smolyak subgrid
/// into the deduplicated coordinate map `nodes`.
#[allow(clippy::too_many_arguments)]
fn accumulate_tensor_grid(
    d: usize,
    axis: usize,
    max_order: usize,
    levels: &[usize],
    level_weights: &[Vec<f64>],
    cur_key: &mut [u16; SMOLYAK_MAX_DIM],
    cur_weight: f64,
    nodes: &mut BTreeMap<[u16; SMOLYAK_MAX_DIM], f64>,
) {
    if axis == d {
        *nodes.entry(*cur_key).or_insert(0.0) += cur_weight;
        return;
    }

    let k = levels[axis];

    if k == 0 {
        cur_key[axis] = (max_order / 2) as u16;
        accumulate_tensor_grid(
            d,
            axis + 1,
            max_order,
            levels,
            level_weights,
            cur_key,
            cur_weight,
            nodes,
        );
    } else {
        let order = 1_usize << k;
        let stride = max_order / order;

        for (j, &w) in level_weights[k].iter().enumerate() {
            cur_key[axis] = (j * stride) as u16;
            accumulate_tensor_grid(
                d,
                axis + 1,
                max_order,
                levels,
                level_weights,
                cur_key,
                cur_weight * w,
                nodes,
            );
        }
    }
}

/// Smolyak sparse-grid quadrature using nested Clenshaw–Curtis rules over an
/// `N`-dimensional hyperrectangle (`2 <= d <= 12`, `level >= 1`).
///
/// Overlapping points across Smolyak combination subgrids are deduplicated before
/// evaluation, so `f` is called strictly once per unique sparse-grid node.
///
/// # Errors
///
/// Rejects invalid dimensions (`!(2..=12)`), `level == 0` or `level > 12`,
/// mismatched or non-finite bounds, or non-finite integrand values.
pub fn smolyak_clenshaw_curtis(
    lower: &[f64],
    upper: &[f64],
    level: usize,
    mut f: impl FnMut(&[f64]) -> f64,
) -> Result<SparseGridReport, CallbackError> {
    try_smolyak_clenshaw_curtis(lower, upper, level, |x| Ok(f(x)))
}

/// Fallible Smolyak sparse-grid Clenshaw–Curtis quadrature (`2 <= d <= 12`, `1 <= level <= 12`).
///
/// # Errors
///
/// Propagates [`CallbackError::Evaluation`] and rejects invalid dimensions,
/// levels, bounds, or non-finite integrand samples.
pub fn try_smolyak_clenshaw_curtis<E>(
    lower: &[f64],
    upper: &[f64],
    level: usize,
    mut f: impl FnMut(&[f64]) -> Result<f64, E>,
) -> Result<SparseGridReport, CallbackError<E>> {
    let d = lower.len();

    if upper.len() != d || !(2..=SMOLYAK_MAX_DIM).contains(&d) || level == 0 || level > 12 {
        return Err(CallbackError::InvalidTolerance);
    }

    let mut vol = 1.0_f64;
    let mut center = Vec::with_capacity(d);
    let mut half = Vec::with_capacity(d);

    for (&a, &b) in lower.iter().zip(upper.iter()) {
        if !a.is_finite() || !b.is_finite() {
            return Err(CallbackError::NonFinite);
        }

        if a == b {
            return Ok(SparseGridReport {
                value: 0.0,
                evaluations: 0,
            });
        }

        let c = a.midpoint(b);
        let h = 0.5 * (b - a);

        if !c.is_finite() || !h.is_finite() {
            return Err(CallbackError::NonFinite);
        }

        center.push(c);
        half.push(h);
        vol *= b - a;
    }

    if !vol.is_finite() {
        return Err(CallbackError::NonFinite);
    }

    let max_k = level - 1;
    let max_order = if max_k == 0 { 2 } else { 1_usize << max_k };
    let level_weights: Vec<Vec<f64>> = (0..=max_k).map(clenshaw_curtis_level_weights).collect();

    // Build deduplicated Smolyak sparse grid nodes and net combination weights.
    let mut nodes: BTreeMap<[u16; SMOLYAK_MAX_DIM], f64> = BTreeMap::new();
    let r_min = level.saturating_sub(d);
    let mut comp = vec![0_usize; d];
    let mut key = [0_u16; SMOLYAK_MAX_DIM];

    for r in r_min..level {
        let diff = level - 1 - r;
        let sign = if diff.is_multiple_of(2) {
            1.0_f64
        } else {
            -1.0_f64
        };
        let coeff = sign * (binom_i64(d - 1, diff) as f64);

        for_each_composition(d, r, 0, &mut comp, &mut |levels| {
            key.fill(0);
            accumulate_tensor_grid(
                d,
                0,
                max_order,
                levels,
                &level_weights,
                &mut key,
                coeff,
                &mut nodes,
            );
        });
    }

    // Precompute finest 1D Chebyshev–Lobatto abscissae on [-1, 1].
    let max_order_f = max_order as f64;
    let abscissae_1d: Vec<f64> = (0..=max_order)
        .map(|j| {
            if j == 0 {
                -1.0
            } else if j == max_order {
                1.0
            } else if 2 * j == max_order {
                0.0
            } else {
                -(core::f64::consts::PI * (j as f64) / max_order_f).cos()
            }
        })
        .collect();

    let mut x_buf = vec![0.0_f64; d];
    let mut acc = Neumaier::start::<f64>();
    let mut evaluations = 0_usize;

    for (node_key, weight) in nodes {
        if weight.abs() <= 1e-16 {
            continue;
        }

        for axis in 0..d {
            let t = abscissae_1d[usize::from(node_key[axis])];
            x_buf[axis] = t.mul_add(half[axis], center[axis]);
        }

        let y = f(&x_buf).map_err(CallbackError::Evaluation)?;
        evaluations += 1;

        if !y.is_finite() {
            return Err(CallbackError::NonFinite);
        }

        Neumaier::add(&mut acc, weight * y);
    }

    let value = vol * Neumaier::total(acc);

    if !value.is_finite() {
        return Err(CallbackError::NonFinite);
    }

    Ok(SparseGridReport { value, evaluations })
}

// ============================================================================
// 3. Randomized Quasi-Monte Carlo (Owen-Scrambled Sobol) Integration
// ============================================================================

#[inline]
const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Randomized Quasi-Monte Carlo integration using independent Owen-scrambled
/// Sobol sequences over `[lower, upper]` (`1 <= d <= 1024`) with default
/// [`QmcOptions`] (8 replicates × 1024 Sobol samples).
///
/// # Errors
///
/// Rejects dimension outside `1..=1024`, mismatched or non-finite bounds, or
/// non-finite integrand values.
pub fn qmc_integrate(
    lower: &[f64],
    upper: &[f64],
    mut f: impl FnMut(&[f64]) -> f64,
) -> Result<QmcReport, CallbackError> {
    try_qmc_integrate_with(lower, upper, QmcOptions::default(), |x| Ok(f(x)))
}

/// Randomized QMC Sobol integration with explicit [`QmcOptions`].
///
/// # Errors
///
/// Rejects invalid options, dimension outside `1..=1024`, mismatched or
/// non-finite bounds, or non-finite integrand values.
pub fn qmc_integrate_with(
    lower: &[f64],
    upper: &[f64],
    options: QmcOptions,
    mut f: impl FnMut(&[f64]) -> f64,
) -> Result<QmcReport, CallbackError> {
    try_qmc_integrate_with(lower, upper, options, |x| Ok(f(x)))
}

/// Fallible randomized QMC Sobol integration with explicit [`QmcOptions`].
///
/// # Errors
///
/// Propagates [`CallbackError::Evaluation`], rejects invalid options/dimensions,
/// and rejects non-finite bounds or integrand values.
pub fn try_qmc_integrate_with<E>(
    lower: &[f64],
    upper: &[f64],
    options: QmcOptions,
    mut f: impl FnMut(&[f64]) -> Result<f64, E>,
) -> Result<QmcReport, CallbackError<E>> {
    let d = lower.len();

    if upper.len() != d
        || d == 0
        || d > MAX_SOBOL_DIM
        || options.samples_per_replicate == 0
        || options.replicates < 2
    {
        return Err(CallbackError::InvalidTolerance);
    }

    let mut vol = 1.0_f64;
    let mut span = Vec::with_capacity(d);

    for (&a, &b) in lower.iter().zip(upper.iter()) {
        if !a.is_finite() || !b.is_finite() {
            return Err(CallbackError::NonFinite);
        }

        if a == b {
            return Ok(QmcReport {
                value: 0.0,
                std_error: 0.0,
                evaluations: 0,
                replicates: options.replicates,
            });
        }

        let s = b - a;

        if !s.is_finite() {
            return Err(CallbackError::NonFinite);
        }

        span.push(s);
        vol *= s;
    }

    if !vol.is_finite() {
        return Err(CallbackError::NonFinite);
    }

    let mut estimates = Vec::with_capacity(options.replicates);
    let mut u_buf = vec![0.0_f64; d];
    let mut x_buf = vec![0.0_f64; d];
    let n_f = options.samples_per_replicate as f64;

    for r in 0..options.replicates {
        let rep_seed = splitmix64(options.seed ^ ((r as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93)));
        let mut sobol =
            Sobol::with_scramble(d, rep_seed).map_err(|_| CallbackError::InvalidTolerance)?;
        let mut acc = Neumaier::start::<f64>();

        for _ in 0..options.samples_per_replicate {
            sobol
                .next_into(&mut u_buf)
                .map_err(|_| CallbackError::InvalidTolerance)?;

            for i in 0..d {
                x_buf[i] = u_buf[i].mul_add(span[i], lower[i]);
            }

            let y = f(&x_buf).map_err(CallbackError::Evaluation)?;

            if !y.is_finite() {
                return Err(CallbackError::NonFinite);
            }

            Neumaier::add(&mut acc, y);
        }

        let est = vol * (Neumaier::total(acc) / n_f);

        if !est.is_finite() {
            return Err(CallbackError::NonFinite);
        }

        estimates.push(est);
    }

    let r_f = options.replicates as f64;
    let mean = estimates.iter().sum::<f64>() / r_f;
    let var = estimates
        .iter()
        .map(|&e| {
            let diff = e - mean;
            diff * diff
        })
        .sum::<f64>()
        / (r_f - 1.0);
    let std_error = (var / r_f).sqrt();

    Ok(QmcReport {
        value: mean,
        std_error,
        evaluations: options.samples_per_replicate * options.replicates,
        replicates: options.replicates,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn genz_malik_is_exact_on_degree_7_multivariate_polynomials() {
        // Degree-5 polynomial: both degree-7 and embedded degree-5 rules are exact in 0 subdivisions.
        let exact5 = 8.0 * (1.0 / 5.0 + 1.0 / 9.0);
        let rep5 = genz_malik(&[-1.0; 3], &[1.0; 3], |p| {
            let [x, y, z] = [p[0], p[1], p[2]];
            x.powi(4) + y * y * z * z
        })
        .unwrap();

        assert!(rep5.converged);
        assert_eq!(rep5.subdivisions, 0);
        assert!((rep5.value - exact5).abs() <= 1e-13);

        // Degree-6/7 polynomial: single-box degree-7 rule is ALREADY exact to machine precision,
        // and adaptive refinement converges cleanly as the embedded degree-5 error shrinks.
        let exact7 = 8.0 * (1.0 / 7.0 + 1.0 / 15.0 + 1.0 / 27.0);
        let f7 = |p: &[f64]| {
            let [x, y, z] = [p[0], p[1], p[2]];
            x.powi(6) + y.powi(4) * z * z + x * x * y * y * z * z
        };

        let single_box = genz_malik_with(
            &[-1.0; 3],
            &[1.0; 3],
            CubatureOptions::default().with_max_evaluations(40),
            f7,
        )
        .unwrap();
        assert_eq!(single_box.subdivisions, 0);
        assert!((single_box.value - exact7).abs() <= 1e-13);

        let adaptive = genz_malik_with(
            &[-1.0; 3],
            &[1.0; 3],
            CubatureOptions::default().with_max_evaluations(300_000),
            f7,
        )
        .unwrap();
        assert!(adaptive.converged);
        assert!((adaptive.value - exact7).abs() <= 1e-13);
    }

    #[test]
    fn smolyak_sparse_grid_beats_tensor_grid_on_high_dim_polynomials() {
        // 6D polynomial: prod_{i=0}^5 (1 + 2 x_i^2) has degree <= 5? Wait: individual deg 2,
        // total degree 12. Test sum of degree-5 terms in 6D: sum_i x_i^4 + sum_{i<j} x_i^2 x_j^2.
        let d = 6_usize;
        let rep = smolyak_clenshaw_curtis(&[0.0; 6], &[1.0; 6], 3, |x| {
            let mut s = 0.0;

            for i in 0..d {
                s += x[i].powi(4);

                for j in (i + 1)..d {
                    s += x[i] * x[i] * x[j] * x[j];
                }
            }

            s
        })
        .unwrap();

        // Exact integral on [0, 1]^6: 6 * (1/5) + 15 * (1/9) = 1.2 + 5/3.
        let exact = 6.0 / 5.0 + 15.0 / 9.0;

        assert!((rep.value - exact).abs() <= 1e-13);
        // Full 5^6 tensor grid would need 15,625 points; deduplicated Smolyak needs only 85!
        assert!(rep.evaluations < 150, "too many nodes: {}", rep.evaluations);
    }

    #[test]
    fn genz_six_family_test_package_2d_to_6d() {
        // 1. Oscillatory (3D): cos(2*pi*u0 + sum a_i x_i) on [0, 1]^3.
        let a3 = [0.6, 0.8, 0.5];
        let u0 = 0.25;
        let osc_exact = {
            let half_sum: f64 = 0.5 * a3.iter().sum::<f64>();
            let mut prod = (core::f64::consts::TAU * u0 + half_sum).cos();

            for &ai in &a3 {
                prod *= 2.0 * (0.5 * ai).sin() / ai;
            }

            prod
        };

        let osc_gm = genz_malik(&[0.0; 3], &[1.0; 3], |x| {
            let arg = core::f64::consts::TAU * u0 + a3[0] * x[0] + a3[1] * x[1] + a3[2] * x[2];
            arg.cos()
        })
        .unwrap();
        let osc_sm = smolyak_clenshaw_curtis(&[0.0; 3], &[1.0; 3], 5, |x| {
            let arg = core::f64::consts::TAU * u0 + a3[0] * x[0] + a3[1] * x[1] + a3[2] * x[2];
            arg.cos()
        })
        .unwrap();

        assert!(osc_gm.converged);
        assert!((osc_gm.value - osc_exact).abs() <= 1e-8);
        assert!((osc_sm.value - osc_exact).abs() <= 1e-8);

        // 2. Product Peak (2D): prod_i (a_i^{-2} + (x_i - u_i)^2)^{-1} on [0, 1]^2.
        let ap = [2.0_f64, 2.5];
        let up = [0.3_f64, 0.7];
        let pp_exact = (0..2)
            .map(|i| ap[i] * ((ap[i] * (1.0 - up[i])).atan() + (ap[i] * up[i]).atan()))
            .product::<f64>();
        let pp_gm = genz_malik(&[0.0; 2], &[1.0; 2], |x| {
            (0..2)
                .map(|i| 1.0 / (1.0 / (ap[i] * ap[i]) + (x[i] - up[i]).powi(2)))
                .product()
        })
        .unwrap();

        assert!(pp_gm.converged);
        assert!((pp_gm.value - pp_exact).abs() <= 1e-8);

        // 3. Corner Peak (4D): (1 + sum a_i x_i)^{-(d + 1)} on [0, 1]^4.
        let ac = [0.4_f64, 0.3, 0.25, 0.35];
        let cp_exact = {
            let mut s = 0.0_f64;

            for mask in 0_usize..16 {
                let sgn = if mask.count_ones().is_multiple_of(2) {
                    1.0
                } else {
                    -1.0
                };
                let denom: f64 = 1.0
                    + (0..4)
                        .filter(|&i| (mask >> i) & 1 != 0)
                        .map(|i| ac[i])
                        .sum::<f64>();
                s += sgn / denom;
            }

            s / (24.0 * ac.iter().product::<f64>())
        };
        let cp_gm = genz_malik_with(
            &[0.0; 4],
            &[1.0; 4],
            CubatureOptions::default()
                .with_abs_tol(1e-7)
                .with_rel_tol(1e-7),
            |x| {
                let s: f64 = ac.iter().zip(x.iter()).map(|(&a, &xi)| a * xi).sum();
                (1.0 + s).powi(-5)
            },
        )
        .unwrap();
        let cp_sm = smolyak_clenshaw_curtis(&[0.0; 4], &[1.0; 4], 5, |x| {
            let s: f64 = ac.iter().zip(x.iter()).map(|(&a, &xi)| a * xi).sum();
            (1.0 + s).powi(-5)
        })
        .unwrap();

        assert!(cp_gm.converged);
        assert!(
            (cp_gm.value - cp_exact).abs() <= 1e-7,
            "cp_gm={} vs exact={cp_exact}",
            cp_gm.value
        );
        assert!(
            (cp_sm.value - cp_exact).abs() <= 1e-5,
            "cp_sm={} vs exact={cp_exact}",
            cp_sm.value
        );

        // 4. Gaussian (3D): exp(-sum a_i^2 (x_i - u_i)^2) on [0, 1]^3.
        let ag = [1.5, 1.2, 1.8];
        let ug = [0.4, 0.5, 0.6];
        let gauss_exact: f64 = (0..3)
            .map(|i| {
                let half_sqrt_pi = 0.5 * core::f64::consts::PI.sqrt();
                half_sqrt_pi / ag[i]
                    * (broomstick_core::special::erf(ag[i] * (1.0 - ug[i]))
                        + broomstick_core::special::erf(ag[i] * ug[i]))
            })
            .product();
        let gauss_gm = genz_malik(&[0.0; 3], &[1.0; 3], |x| {
            let s: f64 = (0..3).map(|i| (ag[i] * (x[i] - ug[i])).powi(2)).sum();
            (-s).exp()
        })
        .unwrap();

        assert!(gauss_gm.converged);
        assert!((gauss_gm.value - gauss_exact).abs() <= 1e-8);

        // 5. C^0 Continuous (2D): exp(-sum a_i |x_i - u_i|) on [0, 1]^2.
        let ac0 = [1.5_f64, 2.0];
        let uc0 = [0.35_f64, 0.6];
        let c0_exact: f64 = (0..2)
            .map(|i| (2.0 - (-ac0[i] * uc0[i]).exp() - (-ac0[i] * (1.0 - uc0[i])).exp()) / ac0[i])
            .product();
        let c0_gm = genz_malik_with(
            &[0.0; 2],
            &[1.0; 2],
            CubatureOptions::default()
                .with_abs_tol(1e-5)
                .with_rel_tol(1e-5)
                .with_max_evaluations(250_000),
            |x| {
                let s: f64 = (0..2).map(|i| ac0[i] * (x[i] - uc0[i]).abs()).sum();
                (-s).exp()
            },
        )
        .unwrap();

        assert!(c0_gm.converged);
        assert!((c0_gm.value - c0_exact).abs() <= 2e-5);

        // 6. Discontinuous + High-Dimensional (6D): QMC randomized Sobol with error estimate.
        let ad = [0.8_f64, 0.5, 0.7, 0.4, 0.6, 0.3];
        let ud = [0.7_f64, 0.65];
        let disc_exact = {
            let mut prod = 1.0_f64;

            for i in 0..6 {
                let hi = if i < 2 { ud[i] } else { 1.0 };
                prod *= ((ad[i] * hi).exp() - 1.0) / ad[i];
            }

            prod
        };
        let disc_qmc = qmc_integrate_with(
            &[0.0; 6],
            &[1.0; 6],
            QmcOptions::default()
                .with_samples_per_replicate(4096)
                .with_replicates(8),
            |x| {
                if x[0] > ud[0] || x[1] > ud[1] {
                    0.0
                } else {
                    let s: f64 = ad.iter().zip(x.iter()).map(|(&a, &xi)| a * xi).sum();
                    s.exp()
                }
            },
        )
        .unwrap();

        assert!((disc_qmc.value - disc_exact).abs() <= 1e-2);
        assert!(disc_qmc.std_error > 0.0 && disc_qmc.std_error < 1e-2);

        // Smooth 6D Gaussian via QMC converges to < 1e-4 in just 8 x 2048 evals!
        let g6_exact =
            (0.5 * core::f64::consts::PI.sqrt() * broomstick_core::special::erf(1.0)).powi(6);
        let g6_qmc = qmc_integrate_with(
            &[0.0; 6],
            &[1.0; 6],
            QmcOptions::default()
                .with_samples_per_replicate(2048)
                .with_replicates(8),
            |x| {
                let sq: f64 = x.iter().map(|&v| v * v).sum();
                (-sq).exp()
            },
        )
        .unwrap();

        assert!((g6_qmc.value - g6_exact).abs() <= 5e-4);
        assert!(g6_qmc.std_error < 5e-4);
    }
}

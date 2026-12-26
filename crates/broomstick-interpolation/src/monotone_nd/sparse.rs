use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Arithmetic as _, Elementary as _, Float as _};

use crate::{Error, finite};

/// Number of nested Chebyshev–Gauss–Lobatto nodes at 1D Smolyak level `level >= 1`:
/// $m(1) = 1$, $m(l) = 2^{l - 1} + 1$ for $l \ge 2$.
#[inline]
const fn cgl_count(level: usize) -> usize {
    if level <= 1 {
        1
    } else {
        (1_usize << (level - 1)) + 1
    }
}

/// Nested 1D CGL node in `[-1, 1]` at level `level >= 1` and index `j`.
#[inline]
fn cgl_unit_node(level: usize, j: usize) -> f64 {
    let m = cgl_count(level);

    if m == 1 {
        0.0
    } else if j == 0 {
        -1.0
    } else if j + 1 == m {
        1.0
    } else {
        -(core::f64::consts::PI * (j as f64) / ((m - 1) as f64)).cos()
    }
}

/// Compute 1D Lagrange basis weights `w[j]` (and optionally derivatives `dw[j]`
/// with respect to unit coordinate `t ∈ [-1, 1]`) at Chebyshev–Gauss–Lobatto
/// nodes of `level >= 1` via exact barycentric weights.
fn cgl_lagrange_weights(level: usize, t: f64, w_out: &mut [f64], dw_out: Option<&mut [f64]>) {
    let m = cgl_count(level);

    if m == 1 {
        w_out[0] = 1.0;

        if let Some(dw) = dw_out {
            dw[0] = 0.0;
        }

        return;
    }

    // Check exact node match.
    for j in 0..m {
        let tj = cgl_unit_node(level, j);

        if (t - tj).abs() <= 1e-15 {
            w_out[..m].fill(0.0);
            w_out[j] = 1.0;

            if let Some(dw) = dw_out {
                let wj = barycentric_cgl_weight(j, m);
                let mut sum_j = 0.0_f64;

                for (k, slot) in dw.iter_mut().enumerate().take(m) {
                    if k != j {
                        let wk = barycentric_cgl_weight(k, m);
                        let term = (wk / wj) / (tj - cgl_unit_node(level, k));
                        *slot = term;
                        sum_j -= term;
                    }
                }

                dw[j] = sum_j;
            }

            return;
        }
    }

    // Barycentric evaluation: L_j(t) = (b_j / (t - t_j)) / sum_k (b_k / (t - t_k)).
    let mut denom = 0.0_f64;
    let mut denom_prime = 0.0_f64;

    for (j, slot) in w_out.iter_mut().enumerate().take(m) {
        let diff = t - cgl_unit_node(level, j);
        let bj = barycentric_cgl_weight(j, m);
        let q = bj / diff;
        *slot = q;
        denom += q;
        denom_prime -= q / diff;
    }

    let inv_d = 1.0 / denom;

    for slot in w_out.iter_mut().take(m) {
        *slot *= inv_d;
    }

    if let Some(dw) = dw_out {
        for (j, slot) in dw.iter_mut().enumerate().take(m) {
            let diff = t - cgl_unit_node(level, j);
            *slot = -w_out[j] * (1.0 / diff + denom_prime * inv_d);
        }
    }
}

#[inline]
fn barycentric_cgl_weight(j: usize, m: usize) -> f64 {
    let sign = if j.is_multiple_of(2) { 1.0 } else { -1.0 };

    if j == 0 || j + 1 == m {
        0.5 * sign
    } else {
        sign
    }
}

/// Binomial coefficient `C(n, k)` for small `n <= 16`.
const fn binom(n: usize, k: usize) -> i64 {
    if k > n {
        return 0;
    }

    let mut num = 1_i64;
    let mut den = 1_i64;
    let mut i = 0;

    while i < k {
        num *= (n - i) as i64;
        den *= (i + 1) as i64;
        i += 1;
    }

    num / den
}

/// One tensor sub-grid in the Smolyak combination sum.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct SmolyakSubgrid {
    levels: Vec<usize>,
    coeff: f64,
    /// Indices into the deduplicated master `node_values` table.
    value_indices: Vec<usize>,
}

/// Compressed Smolyak sparse-grid interpolant over nested Chebyshev–Gauss–Lobatto
/// nodes for 2D–8D smooth parametric surfaces (e.g., PVT corners
/// $V_{DD} \times T \times L \times W$).
///
/// Uses the Smolyak combination technique with full deduplication of nested
/// sample evaluations, providing spectral accuracy with far fewer samples than
/// a full tensor grid plus exact analytical gradients (`sample_with_gradient`).
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct SparseChebyshevGrid {
    dim: usize,
    level: usize,
    domains: Vec<(f64, f64)>,
    node_values: Vec<f64>,
    subgrids: Vec<SmolyakSubgrid>,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for SparseChebyshevGrid {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        struct RawSparseGrid {
            dim: usize,
            level: usize,
            domains: Vec<(f64, f64)>,
            node_values: Vec<f64>,
            subgrids: Vec<SmolyakSubgrid>,
        }

        let raw = RawSparseGrid::deserialize(deserializer)?;

        if raw.dim == 0
            || raw.dim > 8
            || raw.level == 0
            || raw.level > 8
            || raw.domains.len() != raw.dim
            || raw.node_values.is_empty()
            || raw.subgrids.is_empty()
        {
            return Err(serde::de::Error::custom(
                "SparseChebyshevGrid has invalid dimension, level, or empty tables",
            ));
        }

        for &(a, b) in &raw.domains {
            if !a.is_finite() || !b.is_finite() || b <= a || !(b - a).is_finite() {
                return Err(serde::de::Error::custom(
                    "SparseChebyshevGrid contains invalid domain bounds",
                ));
            }
        }

        if !raw.node_values.iter().all(|v| v.is_finite()) {
            return Err(serde::de::Error::custom(
                "SparseChebyshevGrid contains non-finite node values",
            ));
        }

        let n_vals = raw.node_values.len();

        for sg in &raw.subgrids {
            if !sg.coeff.is_finite()
                || sg.levels.len() != raw.dim
                || sg.levels.iter().any(|&l| l == 0 || l > raw.level)
            {
                return Err(serde::de::Error::custom(
                    "SparseChebyshevGrid contains invalid subgrid levels or weight",
                ));
            }

            let expected_pts: usize = sg.levels.iter().map(|&l| cgl_count(l)).product();

            if sg.value_indices.len() != expected_pts
                || sg.value_indices.iter().any(|&idx| idx >= n_vals)
            {
                return Err(serde::de::Error::custom(
                    "SparseChebyshevGrid subgrid value indices out of bounds",
                ));
            }
        }

        Ok(Self {
            dim: raw.dim,
            level: raw.level,
            domains: raw.domains,
            node_values: raw.node_values,
            subgrids: raw.subgrids,
        })
    }
}

impl SparseChebyshevGrid {
    /// Construct a Smolyak sparse-grid Chebyshev interpolant of dimension
    /// `domains.len()` (`1..=8`) and Smolyak level `level >= 1` (`1..=8`),
    /// calling `f` **at most once** per unique sparse-grid node.
    ///
    /// # Errors
    ///
    /// Rejects unsupported dimension (`0` or `> 8`), invalid level (`0` or `> 8`),
    /// invalid/non-increasing domain bounds, or any non-finite value from `f`.
    pub fn from_fn(
        domains: &[(f64, f64)],
        level: usize,
        mut f: impl FnMut(&[f64]) -> f64,
    ) -> Result<Self, Error> {
        let d = domains.len();

        if d == 0 || d > 8 || level == 0 || level > 8 {
            return Err(Error::Shape);
        }

        for (axis, &(a, b)) in domains.iter().enumerate() {
            if !a.is_finite() {
                return Err(Error::NonFiniteKnot { axis, index: 0 });
            }

            if !b.is_finite() {
                return Err(Error::NonFiniteKnot { axis, index: 1 });
            }

            if b <= a {
                return Err(Error::NonIncreasing { axis, index: 1 });
            }

            if !(b - a).is_finite() {
                return Err(Error::AxisTooWide { axis });
            }
        }

        let q = level + d - 1;
        let min_sum = d.max(q.saturating_sub(d - 1));
        let max_1d_grid = 1_usize << (level - 1);

        // Enumerate all multi-indices i = (i_1, ..., i_d) with i_k >= 1 and min_sum <= sum(i) <= q.
        let mut multi_indices: Vec<Vec<usize>> = Vec::new();
        let mut current = vec![1_usize; d];
        enumerate_multi_indices(d, 0, min_sum, q, 0, &mut current, &mut multi_indices);

        // Map each unique dyadic grid key (scaled integer index in 0..=max_1d_grid per axis)
        // to an index in `node_values` so `f` is never called twice at the same point.
        let mut unique_keys: Vec<Vec<usize>> = Vec::new();
        let mut node_values: Vec<f64> = Vec::new();
        let mut subgrids: Vec<SmolyakSubgrid> = Vec::with_capacity(multi_indices.len());
        let mut x_buf = vec![0.0_f64; d];
        let mut key_buf = vec![0_usize; d];

        for levels in multi_indices {
            let sum_i: usize = levels.iter().sum();
            let diff = q - sum_i;
            let sign = if diff.is_multiple_of(2) { 1.0 } else { -1.0 };
            let coeff = sign * (binom(d - 1, diff) as f64);

            if coeff == 0.0 {
                continue;
            }

            let counts: Vec<usize> = levels.iter().map(|&l| cgl_count(l)).collect();
            let total_pts: usize = counts.iter().product();
            let mut value_indices = Vec::with_capacity(total_pts);

            for flat in 0..total_pts {
                let mut rem = flat;

                for axis in (0..d).rev() {
                    let c = counts[axis];
                    let j = rem % c;
                    rem /= c;

                    // Convert local index j on level l to canonical dyadic index in 0..=max_1d_grid.
                    key_buf[axis] = if levels[axis] == 1 {
                        max_1d_grid / 2
                    } else {
                        let stride = max_1d_grid / (c - 1);
                        j * stride
                    };

                    let t = cgl_unit_node(levels[axis], j);
                    let (a, b) = domains[axis];
                    x_buf[axis] = (0.5 * (b - a)).mul_add(t, a.midpoint(b)).clamp(a, b);
                }

                // Look up or evaluate unique sparse-grid point.
                let val_idx = if let Some(pos) = unique_keys.iter().position(|k| *k == key_buf) {
                    pos
                } else {
                    let y = f(&x_buf);

                    if !y.is_finite() {
                        return Err(Error::NonFiniteSample {
                            index: node_values.len(),
                        });
                    }

                    let pos = node_values.len();
                    unique_keys.push(key_buf.clone());
                    node_values.push(y);
                    pos
                };

                value_indices.push(val_idx);
            }

            subgrids.push(SmolyakSubgrid {
                levels,
                coeff,
                value_indices,
            });
        }

        Ok(Self {
            dim: d,
            level,
            domains: domains.to_vec(),
            node_values,
            subgrids,
        })
    }

    /// Surface dimension $d$.
    #[inline]
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Smolyak accuracy level $L$.
    #[inline]
    #[must_use]
    pub const fn level(&self) -> usize {
        self.level
    }

    /// Total number of unique sparse-grid evaluations stored.
    #[inline]
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.node_values.len()
    }

    /// Domain intervals `[(a_0, b_0), ..., (a_{d-1}, b_{d-1})]`.
    #[inline]
    #[must_use]
    pub fn domains(&self) -> &[(f64, f64)] {
        &self.domains
    }

    /// Evaluate the sparse-grid interpolant at `point` (`point.len() == dim`).
    ///
    /// # Errors
    ///
    /// Rejects wrong dimension or non-finite coordinates.
    pub fn sample(&self, point: &[f64]) -> Result<f64, Error> {
        let (val, _) = self.eval_internal(point, false)?;
        finite(val)
    }

    /// Evaluate `(value, gradient)` analytically at `point` (`point.len() == dim`).
    ///
    /// # Errors
    ///
    /// Rejects wrong dimension or non-finite coordinates/results.
    pub fn sample_with_gradient(&self, point: &[f64]) -> Result<(f64, Vec<f64>), Error> {
        let (val, grad) = self.eval_internal(point, true)?;

        if grad.iter().any(|g| !g.is_finite()) {
            return Err(Error::NonFinite);
        }

        Ok((finite(val)?, grad))
    }

    fn eval_internal(&self, point: &[f64], need_grad: bool) -> Result<(f64, Vec<f64>), Error> {
        let d = self.dim;

        if point.len() != d {
            return Err(Error::Shape);
        }

        let max_nodes = cgl_count(self.level);
        // Precompute 1D Lagrange basis weights w[axis][lev - 1][j] and derivatives dw.
        let mut w_table = vec![0.0_f64; d * self.level * max_nodes];
        let mut dw_table = if need_grad {
            vec![0.0_f64; d * self.level * max_nodes]
        } else {
            Vec::new()
        };
        let mut inv_half = vec![0.0_f64; d];

        for axis in 0..d {
            let x = point[axis];

            if !x.is_finite() {
                return Err(Error::NonFinite);
            }

            let (a, b) = self.domains[axis];
            let half = 0.5 * (b - a);
            let t = (x - a.midpoint(b)) / half;
            inv_half[axis] = 1.0 / half;

            for lev in 1..=self.level {
                let off = (axis * self.level + (lev - 1)) * max_nodes;
                let w_slice = &mut w_table[off..(off + max_nodes)];

                if need_grad {
                    let dw_slice = &mut dw_table[off..(off + max_nodes)];
                    cgl_lagrange_weights(lev, t, w_slice, Some(dw_slice));
                } else {
                    cgl_lagrange_weights(lev, t, w_slice, None);
                }
            }
        }

        let mut total_val = 0.0_f64;
        let mut grad = if need_grad {
            vec![0.0_f64; d]
        } else {
            Vec::new()
        };
        let mut idx_coords = vec![0_usize; d];

        for sg in &self.subgrids {
            let mut sub_val = 0.0_f64;
            let mut sub_grad = [0.0_f64; 8];

            for (flat, &val_idx) in sg.value_indices.iter().enumerate() {
                let y = self.node_values[val_idx];
                let mut rem = flat;

                for axis in (0..d).rev() {
                    let c = cgl_count(sg.levels[axis]);
                    idx_coords[axis] = rem % c;
                    rem /= c;
                }

                let mut prod = 1.0_f64;

                for axis in 0..d {
                    let lev = sg.levels[axis];
                    let off = (axis * self.level + (lev - 1)) * max_nodes;
                    prod *= w_table[off + idx_coords[axis]];
                }

                sub_val += y * prod;

                if need_grad {
                    for (g_axis, sg_slot) in sub_grad.iter_mut().enumerate().take(d) {
                        let mut g_prod = 1.0_f64;

                        for axis in 0..d {
                            let lev = sg.levels[axis];
                            let off = (axis * self.level + (lev - 1)) * max_nodes;

                            if axis == g_axis {
                                g_prod *= dw_table[off + idx_coords[axis]] * inv_half[axis];
                            } else {
                                g_prod *= w_table[off + idx_coords[axis]];
                            }
                        }

                        *sg_slot += y * g_prod;
                    }
                }
            }

            total_val += sg.coeff * sub_val;

            if need_grad {
                for axis in 0..d {
                    grad[axis] += sg.coeff * sub_grad[axis];
                }
            }
        }

        Ok((total_val, grad))
    }
}

fn enumerate_multi_indices(
    d: usize,
    axis: usize,
    min_sum: usize,
    max_sum: usize,
    acc_sum: usize,
    current: &mut [usize],
    out: &mut Vec<Vec<usize>>,
) {
    if axis == d {
        if acc_sum >= min_sum && acc_sum <= max_sum {
            out.push(current.to_vec());
        }

        return;
    }

    let remaining_axes = d - axis - 1;
    let max_val = max_sum.saturating_sub(acc_sum + remaining_axes);

    for v in 1..=max_val {
        current[axis] = v;
        enumerate_multi_indices(d, axis + 1, min_sum, max_sum, acc_sum + v, current, out);
    }
}

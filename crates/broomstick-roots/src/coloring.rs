//! Curtis–Powell–Reid / Gebremedhin greedy distance-2 graph coloring on CSR
//! sparsity patterns and a zero-warm-allocation colored sparse finite-difference
//! Jacobian evaluator.
//!
//! Pure `#![no_std]` (`alloc`-backed) with `#![forbid(unsafe_code)]`.

use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::Elementary as _;

use crate::Error;

/// Compute a greedy distance-2 column coloring of a sparse matrix given in CSR
/// format (`row_ptr`, `col_idx`) with `n_cols` columns.
///
/// Two distinct columns $j_1 \ne j_2$ receive distinct colors whenever there
/// exists at least one row containing nonzeros in both columns (Curtis–Powell–Reid
/// 1974; Gebremedhin, Manne & Pothen, SIREV 2005). Columns are ordered by
/// descending distance-2 degree estimate (Largest-First heuristic with
/// deterministic column-index tie-breaking) to keep color counts small on
/// banded, stencil, and circuit MNA sparsity patterns.
///
/// Returns a vector of length `n_cols` assigning each column a zero-based color
/// in `0..num_colors`.
#[must_use]
pub fn distance2_graph_coloring(n_cols: usize, row_ptr: &[usize], col_idx: &[usize]) -> Vec<usize> {
    if n_cols == 0 {
        return Vec::new();
    }

    if row_ptr.len() < 2 || col_idx.is_empty() {
        return vec![0; n_cols];
    }

    let n_rows = row_ptr.len() - 1;
    let nnz_limit = col_idx.len();

    // Pass 1: count rows per column and estimate distance-2 degree for ordering.
    let mut col_counts = vec![0_usize; n_cols];
    let mut d2_degree_est = vec![0_usize; n_cols];

    for row in 0..n_rows {
        let start = row_ptr[row].min(nnz_limit);
        let end = row_ptr[row + 1].min(nnz_limit);

        if end <= start {
            continue;
        }

        let row_span = end - start;
        let row_neighbors = row_span.saturating_sub(1);

        for &col in &col_idx[start..end] {
            if col < n_cols {
                col_counts[col] += 1;
                d2_degree_est[col] = d2_degree_est[col].saturating_add(row_neighbors);
            }
        }
    }

    // Build CSC column-to-row adjacency lists in flat storage.
    let mut col_ptr = vec![0_usize; n_cols + 1];

    for c in 0..n_cols {
        col_ptr[c + 1] = col_ptr[c] + col_counts[c];
    }

    let total_entries = col_ptr[n_cols];
    let mut row_idx = vec![0_usize; total_entries];
    let mut write_pos = col_ptr[..n_cols].to_vec();

    for row in 0..n_rows {
        let start = row_ptr[row].min(nnz_limit);
        let end = row_ptr[row + 1].min(nnz_limit);

        if end <= start {
            continue;
        }

        for &col in &col_idx[start..end] {
            if col < n_cols {
                let pos = write_pos[col];
                row_idx[pos] = row;
                write_pos[col] = pos + 1;
            }
        }
    }

    // Largest-First ordering by estimated distance-2 degree (deterministic tie-break).
    let mut order: Vec<usize> = (0..n_cols).collect();
    order.sort_unstable_by(|&a, &b| d2_degree_est[b].cmp(&d2_degree_est[a]).then(a.cmp(&b)));

    // Greedy partial distance-2 coloring over the bipartite row-column graph.
    let mut colors = vec![usize::MAX; n_cols];
    let mut forbidden = vec![usize::MAX; n_cols];

    for (stamp, &col) in order.iter().enumerate() {
        let c_start = col_ptr[col];
        let c_end = col_ptr[col + 1];

        for &row in &row_idx[c_start..c_end] {
            let r_start = row_ptr[row].min(nnz_limit);
            let r_end = row_ptr[row + 1].min(nnz_limit);

            if r_end <= r_start {
                continue;
            }

            for &neighbor in &col_idx[r_start..r_end] {
                if neighbor != col && neighbor < n_cols {
                    let neighbor_color = colors[neighbor];

                    if neighbor_color != usize::MAX {
                        forbidden[neighbor_color] = stamp;
                    }
                }
            }
        }

        let mut chosen = 0_usize;

        while chosen < n_cols && forbidden[chosen] == stamp {
            chosen += 1;
        }

        colors[col] = chosen;
    }

    colors
}

/// Zero-warm-allocation colored sparse finite-difference Jacobian evaluator.
///
/// Precomputes a distance-2 column coloring of the CSR sparsity pattern once at
/// construction and pre-allocates all perturbation and scatter buffers so each
/// Jacobian evaluation requires at most `num_colors` residual evaluations (often
/// $O(1)$ instead of $n_{\text{cols}}$) and **zero heap allocations**.
#[derive(Clone, Debug)]
pub struct ColoredSparseJacobian {
    n_rows: usize,
    n_cols: usize,
    row_ptr: Vec<usize>,
    col_idx: Vec<usize>,
    colors: Vec<usize>,
    num_colors: usize,
    fd_eps: f64,
    /// Columns grouped by color in flat CSR-like layout.
    color_col_ptr: Vec<usize>,
    color_cols: Vec<usize>,
    /// CSR nonzeros grouped by the color of their column for O(nnz) scatter.
    color_nz_ptr: Vec<usize>,
    color_nz_row: Vec<usize>,
    color_nz_col: Vec<usize>,
    color_nz_pos: Vec<usize>,
    /// Pre-allocated perturbation scratch buffers.
    x_pert: Vec<f64>,
    h_buf: Vec<f64>,
    f_pert: Vec<f64>,
}

impl ColoredSparseJacobian {
    /// Build a colored sparse Jacobian workspace from a validated CSR sparsity
    /// pattern (`n_rows`, `n_cols`, `row_ptr`, `col_idx`).
    ///
    /// Uses forward finite-difference step `fd_eps = f64::EPSILON.sqrt()` by default.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidBounds`] if `n_rows == 0`, `n_cols == 0`, or the
    /// CSR structure is malformed (wrong `row_ptr` length, non-monotonic offsets,
    /// mismatched `nnz`, or out-of-range column indices).
    pub fn new(
        n_rows: usize,
        n_cols: usize,
        row_ptr: &[usize],
        col_idx: &[usize],
    ) -> Result<Self, Error> {
        if n_rows == 0 || n_cols == 0 || row_ptr.len() != n_rows + 1 {
            return Err(Error::InvalidBounds);
        }

        if row_ptr[0] != 0 || row_ptr[n_rows] != col_idx.len() {
            return Err(Error::InvalidBounds);
        }

        for row in 0..n_rows {
            if row_ptr[row + 1] < row_ptr[row] {
                return Err(Error::InvalidBounds);
            }
        }

        if col_idx.iter().any(|&c| c >= n_cols) {
            return Err(Error::InvalidBounds);
        }

        let colors = distance2_graph_coloring(n_cols, row_ptr, col_idx);
        let num_colors = colors.iter().copied().max().map_or(0, |c| c + 1);

        // Group columns by color.
        let mut color_col_counts = vec![0_usize; num_colors];

        for &c in &colors {
            color_col_counts[c] += 1;
        }

        let mut color_col_ptr = vec![0_usize; num_colors + 1];

        for c in 0..num_colors {
            color_col_ptr[c + 1] = color_col_ptr[c] + color_col_counts[c];
        }

        let mut color_cols = vec![0_usize; n_cols];
        let mut col_write = color_col_ptr[..num_colors].to_vec();

        for (j, &c) in colors.iter().enumerate() {
            let pos = col_write[c];
            color_cols[pos] = j;
            col_write[c] = pos + 1;
        }

        // Group CSR nonzero entries by the color of their column.
        let nnz = col_idx.len();
        let mut color_nz_counts = vec![0_usize; num_colors];

        for &col in col_idx {
            color_nz_counts[colors[col]] += 1;
        }

        let mut color_nz_ptr = vec![0_usize; num_colors + 1];

        for c in 0..num_colors {
            color_nz_ptr[c + 1] = color_nz_ptr[c] + color_nz_counts[c];
        }

        let mut color_nz_row = vec![0_usize; nnz];
        let mut color_nz_col = vec![0_usize; nnz];
        let mut color_nz_pos = vec![0_usize; nnz];
        let mut nz_write = color_nz_ptr[..num_colors].to_vec();

        for row in 0..n_rows {
            let row_start = row_ptr[row];
            let row_end = row_ptr[row + 1];

            for (offset, &col) in col_idx[row_start..row_end].iter().enumerate() {
                let c = colors[col];
                let dst = nz_write[c];

                color_nz_row[dst] = row;
                color_nz_col[dst] = col;
                color_nz_pos[dst] = row_start + offset;
                nz_write[c] = dst + 1;
            }
        }

        Ok(Self {
            n_rows,
            n_cols,
            row_ptr: row_ptr.to_vec(),
            col_idx: col_idx.to_vec(),
            colors,
            num_colors,
            fd_eps: f64::EPSILON.sqrt(),
            color_col_ptr,
            color_cols,
            color_nz_ptr,
            color_nz_row,
            color_nz_col,
            color_nz_pos,
            x_pert: vec![0.0_f64; n_cols],
            h_buf: vec![0.0_f64; n_cols],
            f_pert: vec![0.0_f64; n_rows],
        })
    }

    /// Override the relative forward finite-difference perturbation scale
    /// (default `f64::EPSILON.sqrt()`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidTolerance`] if `fd_eps` is non-finite or `<= 0.0`.
    pub fn with_fd_eps(mut self, fd_eps: f64) -> Result<Self, Error> {
        if !fd_eps.is_finite() || fd_eps <= 0.0 {
            return Err(Error::InvalidTolerance);
        }

        self.fd_eps = fd_eps;
        Ok(self)
    }

    /// Number of Jacobian rows (residual dimension).
    #[inline]
    #[must_use]
    pub const fn n_rows(&self) -> usize {
        self.n_rows
    }

    /// Number of Jacobian columns (state dimension).
    #[inline]
    #[must_use]
    pub const fn n_cols(&self) -> usize {
        self.n_cols
    }

    /// Number of structural nonzeros in the CSR pattern.
    #[inline]
    #[must_use]
    pub fn nnz(&self) -> usize {
        self.col_idx.len()
    }

    /// Number of distinct column colors (maximum residual evaluations per Jacobian).
    #[inline]
    #[must_use]
    pub const fn num_colors(&self) -> usize {
        self.num_colors
    }

    /// Distance-2 column color assignment (`len == n_cols`).
    #[inline]
    #[must_use]
    pub fn colors(&self) -> &[usize] {
        &self.colors
    }

    /// CSR row-pointer array (`len == n_rows + 1`).
    #[inline]
    #[must_use]
    pub fn row_ptr(&self) -> &[usize] {
        &self.row_ptr
    }

    /// CSR column-index array (`len == nnz`).
    #[inline]
    #[must_use]
    pub fn col_idx(&self) -> &[usize] {
        &self.col_idx
    }

    /// Forward finite-difference perturbation scale.
    #[inline]
    #[must_use]
    pub const fn fd_eps(&self) -> f64 {
        self.fd_eps
    }

    /// Compute the CSR Jacobian entries into `jac_values` (`len == nnz`) at point
    /// `x` with pre-evaluated base residual `f_base = F(x)` in at most
    /// `num_colors` residual evaluations and **zero heap allocations**.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidBounds`] on slice length mismatch or
    /// [`Error::NonFinite`] if any input, perturbed residual, or Jacobian entry is
    /// non-finite.
    pub fn compute_into(
        &mut self,
        x: &[f64],
        f_base: &[f64],
        jac_values: &mut [f64],
        mut eval_residual: impl FnMut(&[f64], &mut [f64]),
    ) -> Result<(), Error> {
        self.try_compute_into(x, f_base, jac_values, |xp, fp| {
            eval_residual(xp, fp);
            Ok::<_, core::convert::Infallible>(())
        })
    }

    /// Fallible variant of [`Self::compute_into`] propagating errors from the
    /// residual callback with **zero heap allocations**.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidBounds`] on slice length mismatch,
    /// [`Error::NonFinite`] on non-finite values, or [`Error::Evaluation`] when
    /// `eval_residual` fails.
    pub fn try_compute_into<E>(
        &mut self,
        x: &[f64],
        f_base: &[f64],
        jac_values: &mut [f64],
        mut eval_residual: impl FnMut(&[f64], &mut [f64]) -> Result<(), E>,
    ) -> Result<(), Error<E>> {
        if x.len() != self.n_cols
            || f_base.len() != self.n_rows
            || jac_values.len() != self.col_idx.len()
        {
            return Err(Error::InvalidBounds);
        }

        if !x.iter().all(|v| v.is_finite()) || !f_base.iter().all(|v| v.is_finite()) {
            return Err(Error::NonFinite);
        }

        self.x_pert.copy_from_slice(x);

        for color in 0..self.num_colors {
            let nz_start = self.color_nz_ptr[color];
            let nz_end = self.color_nz_ptr[color + 1];

            if nz_start == nz_end {
                continue;
            }

            let col_start = self.color_col_ptr[color];
            let col_end = self.color_col_ptr[color + 1];

            // Perturb all columns of this color simultaneously.
            for &col in &self.color_cols[col_start..col_end] {
                let base = x[col];
                let h_raw = self.fd_eps * base.abs().max(1.0);
                let pert = base + h_raw;
                let h = pert - base;

                if !pert.is_finite() || h == 0.0 {
                    return Err(Error::NonFinite);
                }

                self.x_pert[col] = pert;
                self.h_buf[col] = h;
            }

            eval_residual(&self.x_pert, &mut self.f_pert).map_err(Error::Evaluation)?;

            if !self.f_pert.iter().all(|v| v.is_finite()) {
                return Err(Error::NonFinite);
            }

            // Scatter finite differences directly into CSR positions.
            for k in nz_start..nz_end {
                let row = self.color_nz_row[k];
                let col = self.color_nz_col[k];
                let pos = self.color_nz_pos[k];
                let deriv = (self.f_pert[row] - f_base[row]) / self.h_buf[col];

                if !deriv.is_finite() {
                    return Err(Error::NonFinite);
                }

                jac_values[pos] = deriv;
            }

            // Restore only the columns touched by this color.
            for &col in &self.color_cols[col_start..col_end] {
                self.x_pert[col] = x[col];
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a sparse nonlinear circuit-like 2D resistive + diode mesh stencil
    /// (n = rows * cols nodes, 5-point stencil + periodic bridge edges).
    fn build_circuit_mesh_csr(grid_r: usize, grid_c: usize) -> (usize, Vec<usize>, Vec<usize>) {
        let n = grid_r * grid_c;
        let mut row_ptr = Vec::with_capacity(n + 1);
        let mut col_idx = Vec::new();
        row_ptr.push(0);

        for r in 0..grid_r {
            for c in 0..grid_c {
                let idx = r * grid_c + c;
                let mut cols = Vec::with_capacity(6);
                cols.push(idx);

                if r > 0 {
                    cols.push((r - 1) * grid_c + c);
                }
                if r + 1 < grid_r {
                    cols.push((r + 1) * grid_c + c);
                }
                if c > 0 {
                    cols.push(r * grid_c + (c - 1));
                }
                if c + 1 < grid_c {
                    cols.push(r * grid_c + (c + 1));
                }

                cols.sort_unstable();
                col_idx.extend_from_slice(&cols);
                row_ptr.push(col_idx.len());
            }
        }

        (n, row_ptr, col_idx)
    }

    #[test]
    fn distance2_coloring_has_zero_same_row_collisions_and_few_colors() {
        let (n, row_ptr, col_idx) = build_circuit_mesh_csr(8, 8);
        let colors = distance2_graph_coloring(n, &row_ptr, &col_idx);

        assert_eq!(colors.len(), n);

        let num_colors = colors.iter().copied().max().unwrap() + 1;

        // 8x8 5-point stencil (n = 64) requires only ~5-7 distance-2 colors (<< 64).
        assert!(
            num_colors <= 8 && num_colors < n / 4,
            "expected num_colors << {n}, got {num_colors}"
        );

        // Verify zero same-row color collisions across every CSR row.
        for row in 0..n {
            let entries = &col_idx[row_ptr[row]..row_ptr[row + 1]];

            for i in 0..entries.len() {
                for j in (i + 1)..entries.len() {
                    if entries[i] != entries[j] {
                        assert_ne!(
                            colors[entries[i]], colors[entries[j]],
                            "row {row} has color collision between cols {} and {}",
                            entries[i], entries[j]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn colored_sparse_jacobian_matches_analytic_on_nonlinear_circuit_stencil() {
        let grid_r = 6_usize;
        let grid_c = 6_usize;
        let (n, row_ptr, col_idx) = build_circuit_mesh_csr(grid_r, grid_c);
        let mut colored = ColoredSparseJacobian::new(n, n, &row_ptr, &col_idx).unwrap();

        assert!(
            colored.num_colors() <= 8,
            "expected num_colors << {n}, got {}",
            colored.num_colors()
        );

        // Nonlinear KCL residual on each node i:
        // F_i(v) = g_shunt * (exp(2 * v_i) - 1) + sum_{j in N(i)} g_ij * (v_i - v_j + 0.3 * (v_i - v_j)^3) - I_i
        let residual = |v: &[f64], out: &mut [f64]| {
            for r in 0..grid_r {
                for c in 0..grid_c {
                    let i = r * grid_c + c;
                    let vi = v[i];
                    let mut sum = 0.5 * ((2.0 * vi).exp() - 1.0) - 0.1 * ((i as f64) * 0.2).sin();

                    for &j in &col_idx[row_ptr[i]..row_ptr[i + 1]] {
                        if j == i {
                            continue;
                        }

                        let dv = vi - v[j];
                        let g = 1.0 + 0.05 * ((i + j) as f64).cos();
                        sum += g * (dv + 0.3 * dv * dv * dv);
                    }

                    out[i] = sum;
                }
            }
        };

        let x: Vec<f64> = (0..n).map(|i| 0.3 * ((i as f64) * 0.37).sin()).collect();
        let mut f_base = vec![0.0_f64; n];
        residual(&x, &mut f_base);

        // Compute analytic CSR Jacobian values.
        let mut analytic = vec![0.0_f64; col_idx.len()];

        for i in 0..n {
            let vi = x[i];
            let mut diag = (2.0 * vi).exp();

            for pos in row_ptr[i]..row_ptr[i + 1] {
                let j = col_idx[pos];

                if j == i {
                    continue;
                }

                let dv = vi - x[j];
                let g = 1.0 + 0.05 * ((i + j) as f64).cos();
                let d_branch = g * (1.0 + 0.9 * dv * dv);
                diag += d_branch;
                analytic[pos] = -d_branch;
            }

            for pos in row_ptr[i]..row_ptr[i + 1] {
                if col_idx[pos] == i {
                    analytic[pos] = diag;
                }
            }
        }

        let mut fd_values = vec![0.0_f64; col_idx.len()];
        let mut eval_count = 0_usize;

        colored
            .compute_into(&x, &f_base, &mut fd_values, |xp, fp| {
                eval_count += 1;
                residual(xp, fp);
            })
            .unwrap();

        assert_eq!(eval_count, colored.num_colors());
        assert!(eval_count < n / 4);

        let mut max_err = 0.0_f64;

        for (&a, &fd) in analytic.iter().zip(fd_values.iter()) {
            max_err = max_err.max((a - fd).abs());
        }

        assert!(
            max_err < 1e-7,
            "colored sparse FD Jacobian max error {max_err:e} exceeds 1e-7"
        );
    }
}

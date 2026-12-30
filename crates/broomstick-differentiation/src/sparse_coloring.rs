//! Sparse Jacobian and Hessian graph-coloring compression (Curtis–Powell–Reid
//! distance-1 column/row coloring and distance-2 symmetric Hessian coloring).
//!
//! Packs sparse Jacobian or Hessian evaluations into the minimum number of
//! directional forward/reverse AD passes (e.g. 3 passes for any $N \times N$
//! tridiagonal Jacobian regardless of $N$), with `#![forbid(unsafe_code)]`.

use alloc::vec;
use alloc::vec::Vec;

use broomstick_core::Float;

use crate::{Dual, DualBatch, Error, HyperDual, RevVar, ReverseTape};

/// Compressed Sparse Row (CSR) structural sparsity pattern of a `rows × cols` matrix.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SparsityPattern {
    rows: usize,
    cols: usize,
    row_ptrs: Vec<usize>,
    col_indices: Vec<usize>,
}

impl SparsityPattern {
    /// Build a deduplicated, row-sorted CSR sparsity pattern from `(row, col)` nonzeros.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Shape`] if any `(row, col)` index is out of bounds.
    pub fn from_triplets(
        rows: usize,
        cols: usize,
        entries: &[(usize, usize)],
    ) -> Result<Self, Error> {
        let mut sorted: Vec<(usize, usize)> = Vec::with_capacity(entries.len());

        for &(r, c) in entries {
            if r >= rows || c >= cols {
                return Err(Error::Shape);
            }

            sorted.push((r, c));
        }

        sorted.sort_unstable();
        sorted.dedup();

        let mut row_ptrs = vec![0_usize; rows + 1];
        let mut col_indices = Vec::with_capacity(sorted.len());

        for &(r, c) in &sorted {
            row_ptrs[r + 1] += 1;
            col_indices.push(c);
        }

        for r in 0..rows {
            row_ptrs[r + 1] += row_ptrs[r];
        }

        Ok(Self {
            rows,
            cols,
            row_ptrs,
            col_indices,
        })
    }

    /// Number of rows.
    #[inline]
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// Number of columns.
    #[inline]
    #[must_use]
    pub const fn cols(&self) -> usize {
        self.cols
    }

    /// Total number of structural nonzeros.
    #[inline]
    #[must_use]
    pub fn nnz(&self) -> usize {
        self.col_indices.len()
    }

    /// CSR row pointer array of length `rows + 1`.
    #[inline]
    #[must_use]
    pub fn row_ptrs(&self) -> &[usize] {
        &self.row_ptrs
    }

    /// CSR column index array of length `nnz`.
    #[inline]
    #[must_use]
    pub fn col_indices(&self) -> &[usize] {
        &self.col_indices
    }

    /// Column indices of structural nonzeros in row `r`.
    #[inline]
    #[must_use]
    pub fn row_cols(&self, r: usize) -> &[usize] {
        &self.col_indices[self.row_ptrs[r]..self.row_ptrs[r + 1]]
    }
}

/// Result of greedy graph coloring partitioning columns, rows, or symmetric vertices
/// into structurally orthogonal seed groups.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Coloring {
    num_colors: usize,
    colors: Vec<usize>,
    groups: Vec<Vec<usize>>,
}

impl Coloring {
    /// Total number of colors (= number of directional AD passes required).
    #[inline]
    #[must_use]
    pub const fn num_colors(&self) -> usize {
        self.num_colors
    }

    /// Color assigned to each vertex/column/row index `0..n`.
    #[inline]
    #[must_use]
    pub fn colors(&self) -> &[usize] {
        &self.colors
    }

    /// Partition of indices grouped by color `0..num_colors`.
    #[inline]
    #[must_use]
    pub fn groups(&self) -> &[Vec<usize>] {
        &self.groups
    }
}

/// Greedy largest-first graph coloring given adjacency lists `adj[0..n]`.
fn greedy_color(adj: &[Vec<usize>]) -> Coloring {
    let n = adj.len();
    let mut order: Vec<usize> = (0..n).collect();

    // Largest-degree-first ordering (Welsh–Powell) keeps color counts tight.
    order.sort_unstable_by(|&a, &b| adj[b].len().cmp(&adj[a].len()).then_with(|| a.cmp(&b)));

    let mut colors = vec![usize::MAX; n];
    let mut forbidden = vec![usize::MAX; n];
    let mut num_colors = 0_usize;

    for (stamp, &v) in order.iter().enumerate() {
        for &nbr in &adj[v] {
            let c = colors[nbr];

            if c != usize::MAX {
                forbidden[c] = stamp;
            }
        }

        let mut chosen = 0_usize;

        while chosen < num_colors && forbidden[chosen] == stamp {
            chosen += 1;
        }

        colors[v] = chosen;

        if chosen == num_colors {
            num_colors += 1;
        }
    }

    let mut groups = vec![Vec::new(); num_colors];

    for (v, &c) in colors.iter().enumerate() {
        groups[c].push(v);
    }

    Coloring {
        num_colors,
        colors,
        groups,
    }
}

/// Distance-1 column coloring of a sparse Jacobian pattern (Curtis–Powell–Reid).
///
/// Two columns receive distinct colors whenever they share a nonzero in at least
/// one common row, guaranteeing every nonzero entry in `pattern` can be recovered
/// directly from `coloring.num_colors()` forward directional AD passes.
#[must_use]
pub fn color_jacobian_columns(pattern: &SparsityPattern) -> Coloring {
    let cols = pattern.cols();
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); cols];

    for r in 0..pattern.rows() {
        let row = pattern.row_cols(r);

        for (i, &c1) in row.iter().enumerate() {
            for &c2 in &row[i + 1..] {
                adj[c1].push(c2);
                adj[c2].push(c1);
            }
        }
    }

    for nbrs in &mut adj {
        nbrs.sort_unstable();
        nbrs.dedup();
    }

    greedy_color(&adj)
}

/// Distance-1 row coloring of a sparse Jacobian pattern for compressed reverse-mode AD.
///
/// Two rows receive distinct colors whenever they share a nonzero in at least one
/// common column, allowing all rows of `pattern` to be recovered in
/// `coloring.num_colors()` reverse-mode VJP passes.
#[must_use]
pub fn color_jacobian_rows(pattern: &SparsityPattern) -> Coloring {
    let rows = pattern.rows();
    let cols = pattern.cols();
    let mut col_rows: Vec<Vec<usize>> = vec![Vec::new(); cols];

    for r in 0..rows {
        for &c in pattern.row_cols(r) {
            col_rows[c].push(r);
        }
    }

    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); rows];

    for rs in &col_rows {
        for (i, &r1) in rs.iter().enumerate() {
            for &r2 in &rs[i + 1..] {
                adj[r1].push(r2);
                adj[r2].push(r1);
            }
        }
    }

    for nbrs in &mut adj {
        nbrs.sort_unstable();
        nbrs.dedup();
    }

    greedy_color(&adj)
}

/// Distance-2 symmetric coloring for direct sparse Hessian recovery.
///
/// Builds the symmetric adjacency graph of a square Hessian sparsity pattern
/// and assigns distinct colors to any two vertices within graph distance `<= 2`.
/// Every nonzero $H_{ij}$ can then be read directly from `coloring.num_colors()`
/// Hessian-vector products without back-substitution.
///
/// # Errors
///
/// Returns [`Error::Shape`] if `pattern` is not square (`rows != cols`).
pub fn color_hessian_symmetric(pattern: &SparsityPattern) -> Result<Coloring, Error> {
    if pattern.rows() != pattern.cols() {
        return Err(Error::Shape);
    }

    let n = pattern.rows();
    let mut d1: Vec<Vec<usize>> = vec![Vec::new(); n];

    for r in 0..n {
        for &c in pattern.row_cols(r) {
            if r != c {
                d1[r].push(c);
                d1[c].push(r);
            }
        }
    }

    for nbrs in &mut d1 {
        nbrs.sort_unstable();
        nbrs.dedup();
    }

    // Distance-2 conflict graph: u and v conflict if dist(u, v) <= 2.
    let mut d2: Vec<Vec<usize>> = vec![Vec::new(); n];

    for u in 0..n {
        for &w in &d1[u] {
            d2[u].push(w);

            for &v in &d1[w] {
                if v != u {
                    d2[u].push(v);
                }
            }
        }

        d2[u].sort_unstable();
        d2[u].dedup();
    }

    Ok(greedy_color(&d2))
}

/// Reusable zero-warm-allocation workspace for SIMD-batched forward sparse
/// Jacobian and sparse Hessian evaluations via [`DualBatch`].
#[derive(Clone, Debug)]
pub struct SparseJacobianWorkspace<F, const W: usize = 8> {
    x_batch: Vec<DualBatch<F, W>>,
    y_batch: Vec<DualBatch<F, W>>,
}

impl<F: Float, const W: usize> SparseJacobianWorkspace<F, W> {
    /// Create an empty workspace that sizes itself on the first call.
    #[inline]
    #[must_use]
    pub fn empty() -> Self {
        Self {
            x_batch: Vec::new(),
            y_batch: Vec::new(),
        }
    }

    /// Create a pre-sized workspace for a `rows × cols` Jacobian so even the
    /// first batched evaluation performs zero heap allocations.
    #[inline]
    #[must_use]
    pub fn new(rows: usize, cols: usize) -> Self {
        Self {
            x_batch: vec![DualBatch::constant(F::ZERO); cols],
            y_batch: vec![DualBatch::constant(F::ZERO); rows],
        }
    }

    /// Allocated input buffer capacity.
    #[inline]
    #[must_use]
    pub fn cols_capacity(&self) -> usize {
        self.x_batch.capacity()
    }

    /// Allocated output buffer capacity.
    #[inline]
    #[must_use]
    pub fn rows_capacity(&self) -> usize {
        self.y_batch.capacity()
    }
}

impl<F: Float, const W: usize> Default for SparseJacobianWorkspace<F, W> {
    #[inline]
    fn default() -> Self {
        Self::empty()
    }
}

/// Evaluate a sparse Jacobian in compressed CSR value order (`values.len() == pattern.nnz()`)
/// by propagating `W` graph-colored directional tangents simultaneously per
/// function call using [`DualBatch<F, W>`].
///
/// With `W = 8` on an 8-color Jacobian, `f` is evaluated only **once** instead
/// of 8 times, sharing all primal transcendental evaluations and auto-vectorizing
/// the 8 tangent lanes. Warm calls with a pre-sized [`SparseJacobianWorkspace`]
/// perform zero heap allocations.
///
/// # Errors
///
/// Returns [`Error::Shape`] if `W == 0`, `x.len() != pattern.cols()`,
/// `values.len() != pattern.nnz()`, or `coloring.colors().len() != pattern.cols()`.
pub fn sparse_jacobian_forward_batched_into<F: Float, const W: usize>(
    pattern: &SparsityPattern,
    coloring: &Coloring,
    x: &[F],
    mut f: impl FnMut(&[DualBatch<F, W>], &mut [DualBatch<F, W>]),
    workspace: &mut SparseJacobianWorkspace<F, W>,
    values: &mut [F],
) -> Result<(), Error> {
    let rows = pattern.rows();
    let cols = pattern.cols();

    if W == 0 || x.len() != cols || values.len() != pattern.nnz() || coloring.colors().len() != cols
    {
        return Err(Error::Shape);
    }

    if workspace.x_batch.len() != cols {
        workspace.x_batch.resize(cols, DualBatch::constant(F::ZERO));
    }

    if workspace.y_batch.len() != rows {
        workspace.y_batch.resize(rows, DualBatch::constant(F::ZERO));
    }

    let num_colors = coloring.num_colors();
    let colors = coloring.colors();
    let groups = coloring.groups();
    let row_ptrs = pattern.row_ptrs();
    let col_indices = pattern.col_indices();

    let mut base = 0_usize;

    while base < num_colors {
        let chunk_len = (num_colors - base).min(W);

        for (slot, &xj) in workspace.x_batch.iter_mut().zip(x) {
            *slot = DualBatch::constant(xj);
        }

        for lane in 0..chunk_len {
            for &col in &groups[base + lane] {
                workspace.x_batch[col].tangents[lane] = F::ONE;
            }
        }

        f(&workspace.x_batch, &mut workspace.y_batch);

        if base == 0 && chunk_len == num_colors {
            for (r, yr) in workspace.y_batch.iter().enumerate() {
                let start = row_ptrs[r];
                let end = row_ptrs[r + 1];

                for (&c, slot) in col_indices[start..end].iter().zip(&mut values[start..end]) {
                    *slot = yr.tangents[colors[c]];
                }
            }
        } else {
            for (r, yr) in workspace.y_batch.iter().enumerate() {
                let start = row_ptrs[r];
                let end = row_ptrs[r + 1];

                for (&c, slot) in col_indices[start..end].iter().zip(&mut values[start..end]) {
                    let lane = colors[c].wrapping_sub(base);

                    if lane < chunk_len {
                        *slot = yr.tangents[lane];
                    }
                }
            }
        }

        base += chunk_len;
    }

    Ok(())
}

/// Evaluate a sparse symmetric Hessian in compressed CSR value order using
/// `ceil(coloring.num_colors() / W)` SIMD-batched gradient evaluations via
/// [`DualBatch<F, W>`] and a reusable [`SparseJacobianWorkspace`].
///
/// Warm calls perform zero heap allocations.
///
/// # Errors
///
/// Returns [`Error::Shape`] if `W == 0`, `pattern` is not square, or slice and
/// coloring lengths disagree.
pub fn sparse_hessian_from_gradient_batched_into<F: Float, const W: usize>(
    pattern: &SparsityPattern,
    coloring: &Coloring,
    x: &[F],
    grad: impl FnMut(&[DualBatch<F, W>], &mut [DualBatch<F, W>]),
    workspace: &mut SparseJacobianWorkspace<F, W>,
    values: &mut [F],
) -> Result<(), Error> {
    if pattern.rows() != pattern.cols() {
        return Err(Error::Shape);
    }

    sparse_jacobian_forward_batched_into(pattern, coloring, x, grad, workspace, values)
}

/// Evaluate a sparse Jacobian in compressed CSR value order (`values.len() == pattern.nnz()`)
/// using only `coloring.num_colors()` forward `Dual<F>` evaluations of `f`.
///
/// `f(x_dual, out_dual)` evaluates the `m`-dimensional vector function at `x_dual`
/// (`len == pattern.cols()`) and writes outputs into `out_dual` (`len == pattern.rows()`).
///
/// # Errors
///
/// Returns [`Error::Shape`] if `x.len() != pattern.cols()` or `values.len() != pattern.nnz()`.
pub fn sparse_jacobian_forward_into<F: Float>(
    pattern: &SparsityPattern,
    coloring: &Coloring,
    x: &[F],
    mut f: impl FnMut(&[Dual<F>], &mut [Dual<F>]),
    values: &mut [F],
) -> Result<(), Error> {
    let rows = pattern.rows();
    let cols = pattern.cols();

    if x.len() != cols || values.len() != pattern.nnz() || coloring.colors().len() != cols {
        return Err(Error::Shape);
    }

    let mut x_dual = vec![Dual::constant(F::ZERO); cols];
    let mut y_dual = vec![Dual::constant(F::ZERO); rows];

    for (color, group) in coloring.groups().iter().enumerate() {
        for (j, &xj) in x.iter().enumerate() {
            x_dual[j] = Dual::constant(xj);
        }

        for &col in group {
            x_dual[col] = Dual::variable(x[col]);
        }

        f(&x_dual, &mut y_dual);

        for (r, &yr) in y_dual.iter().enumerate() {
            let start = pattern.row_ptrs()[r];
            let end = pattern.row_ptrs()[r + 1];

            for (&c, slot) in pattern.col_indices()[start..end]
                .iter()
                .zip(&mut values[start..end])
            {
                if coloring.colors()[c] == color {
                    *slot = yr.tangent();
                }
            }
        }
    }

    Ok(())
}

/// Evaluate a sparse Jacobian in compressed CSR value order (`values.len() == pattern.nnz()`)
/// using a single forward trace on [`ReverseTape`] followed by `row_coloring.num_colors()`
/// compressed reverse-mode VJP sweeps.
///
/// `f(tape, x_vars, out_vars)` records the `m`-dimensional vector function on `tape`
/// from `x_vars` (`len == pattern.cols()`) into `out_vars` (`len == pattern.rows()`).
///
/// # Errors
///
/// Returns [`Error::Shape`] if slice or coloring dimensions disagree with `pattern`.
pub fn sparse_jacobian_reverse_into<F: Float>(
    pattern: &SparsityPattern,
    row_coloring: &Coloring,
    x: &[F],
    mut f: impl for<'t> FnMut(
        &'t ReverseTape<'static, F>,
        &[RevVar<'t, 'static, F>],
        &mut [RevVar<'t, 'static, F>],
    ),
    values: &mut [F],
) -> Result<(), Error> {
    let rows = pattern.rows();
    let cols = pattern.cols();

    if x.len() != cols || values.len() != pattern.nnz() || row_coloring.colors().len() != rows {
        return Err(Error::Shape);
    }

    let tape = ReverseTape::<F>::with_capacity(cols.saturating_mul(8).saturating_add(rows * 4));
    let inputs: Vec<RevVar<'_, 'static, F>> = x.iter().map(|&xi| tape.var(xi)).collect();
    let mut outputs: Vec<RevVar<'_, 'static, F>> =
        (0..rows).map(|_| tape.constant(F::ZERO)).collect();

    f(&tape, &inputs, &mut outputs);

    let mut adjoints = vec![F::ZERO; tape.len()];

    for row_group in row_coloring.groups() {
        adjoints.fill(F::ZERO);

        for &r in row_group {
            adjoints[outputs[r].id()] += F::ONE;
        }

        if tape.propagate_adjoints(&mut adjoints).is_err() {
            return Err(Error::Shape);
        }

        for &r in row_group {
            let start = pattern.row_ptrs()[r];
            let end = pattern.row_ptrs()[r + 1];

            for (&c, slot) in pattern.col_indices()[start..end]
                .iter()
                .zip(&mut values[start..end])
            {
                *slot = adjoints[inputs[c].id()];
            }
        }
    }

    Ok(())
}

/// Evaluate a sparse symmetric Hessian in compressed CSR value order
/// (`values.len() == pattern.nnz()`) using only `coloring.num_colors()` directional
/// `Dual<F>` evaluations of a gradient callback `grad(x_dual, g_dual)`.
///
/// `coloring` must be a valid distance-2 symmetric coloring produced by
/// [`color_hessian_symmetric`]. For any $N \times N$ tridiagonal Hessian, this
/// recovers every nonzero entry in exactly 3 gradient evaluations, independent of $N$.
///
/// # Errors
///
/// Returns [`Error::Shape`] if `pattern` is not square or slice/coloring lengths disagree.
pub fn sparse_hessian_from_gradient_into<F: Float>(
    pattern: &SparsityPattern,
    coloring: &Coloring,
    x: &[F],
    mut grad: impl FnMut(&[Dual<F>], &mut [Dual<F>]),
    values: &mut [F],
) -> Result<(), Error> {
    let n = pattern.rows();

    if pattern.cols() != n
        || x.len() != n
        || values.len() != pattern.nnz()
        || coloring.colors().len() != n
    {
        return Err(Error::Shape);
    }

    let mut x_dual = vec![Dual::constant(F::ZERO); n];
    let mut g_dual = vec![Dual::constant(F::ZERO); n];

    for (color, group) in coloring.groups().iter().enumerate() {
        for (j, &xj) in x.iter().enumerate() {
            x_dual[j] = Dual::constant(xj);
        }

        for &col in group {
            x_dual[col] = Dual::variable(x[col]);
        }

        grad(&x_dual, &mut g_dual);

        for (r, &gr) in g_dual.iter().enumerate() {
            let start = pattern.row_ptrs()[r];
            let end = pattern.row_ptrs()[r + 1];

            for (&c, slot) in pattern.col_indices()[start..end]
                .iter()
                .zip(&mut values[start..end])
            {
                if coloring.colors()[c] == color {
                    *slot = gr.tangent();
                }
            }
        }
    }

    Ok(())
}

/// Evaluate a sparse symmetric Hessian's CSR values (`values.len() == pattern.nnz()`)
/// directly from a scalar `HyperDual<F>` objective by probing each upper-triangular
/// structural nonzero and mirroring into the lower triangle.
///
/// Prefer [`sparse_hessian_from_gradient_into`] when a `Dual`-lifted gradient is
/// available, as it recovers the entire Hessian in `coloring.num_colors()` passes.
///
/// # Errors
///
/// Returns [`Error::Shape`] if `pattern` is not square or slice lengths disagree.
pub fn sparse_hessian_forward_into<F: Float>(
    pattern: &SparsityPattern,
    coloring: &Coloring,
    x: &[F],
    mut f: impl FnMut(&[HyperDual<F>]) -> HyperDual<F>,
    values: &mut [F],
) -> Result<(), Error> {
    let n = pattern.rows();

    if pattern.cols() != n
        || x.len() != n
        || values.len() != pattern.nnz()
        || coloring.colors().len() != n
    {
        return Err(Error::Shape);
    }

    let mut x_hd = vec![HyperDual::constant(F::ZERO); n];
    let _ = coloring;

    for r in 0..n {
        let start = pattern.row_ptrs()[r];
        let end = pattern.row_ptrs()[r + 1];

        for idx in start..end {
            let c = pattern.col_indices()[idx];

            if c < r {
                continue;
            }

            for (k, &xk) in x.iter().enumerate() {
                x_hd[k] = HyperDual::constant(xk);
            }

            if r == c {
                x_hd[r] = HyperDual::variable(x[r]);
            } else {
                x_hd[r] = HyperDual::new(x[r], F::ONE, F::ZERO, F::ZERO);
                x_hd[c] = HyperDual::new(x[c], F::ZERO, F::ONE, F::ZERO);
            }

            let h_rc = f(&x_hd).eps12;
            values[idx] = h_rc;

            if r != c {
                // Mirror into symmetric entry (c, r) if present in pattern.
                let c_start = pattern.row_ptrs()[c];
                let c_end = pattern.row_ptrs()[c + 1];

                if let Ok(pos) = pattern.col_indices()[c_start..c_end].binary_search(&r) {
                    values[c_start + pos] = h_rc;
                }
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tridiagonal_jacobian_colors_in_3_passes_independent_of_dimension() {
        let n = 200_usize;
        let mut triplets = Vec::new();

        for i in 0..n {
            if i > 0 {
                triplets.push((i, i - 1));
            }
            triplets.push((i, i));
            if i + 1 < n {
                triplets.push((i, i + 1));
            }
        }

        let pat = SparsityPattern::from_triplets(n, n, &triplets).unwrap();
        let col_coloring = color_jacobian_columns(&pat);
        let row_coloring = color_jacobian_rows(&pat);

        assert_eq!(col_coloring.num_colors(), 3);
        assert_eq!(row_coloring.num_colors(), 3);

        // Verify sparse Jacobian evaluation executes only 3 callback calls for N=200!
        let x: Vec<f64> = (0..n).map(|i| 0.01 * (i as f64 + 1.0)).collect();
        let mut values = vec![0.0_f64; pat.nnz()];
        let mut eval_count = 0_usize;

        sparse_jacobian_forward_into(
            &pat,
            &col_coloring,
            &x,
            |xd, yd| {
                eval_count += 1;

                for i in 0..n {
                    let mut v = xd[i] * xd[i] * 2.0;

                    if i > 0 {
                        v -= xd[i - 1].sin();
                    }

                    if i + 1 < n {
                        v += (xd[i + 1] * 0.5).exp();
                    }

                    yd[i] = v;
                }
            },
            &mut values,
        )
        .unwrap();

        assert_eq!(eval_count, 3);

        // Also verify reverse-mode compressed sparse Jacobian executes 1 forward pass + 3 VJP sweeps!
        let mut rev_values = vec![0.0_f64; pat.nnz()];
        let mut rev_forward_calls = 0_usize;

        sparse_jacobian_reverse_into(
            &pat,
            &row_coloring,
            &x,
            |_tape, xv, yv| {
                rev_forward_calls += 1;

                for i in 0..n {
                    let mut v = xv[i] * xv[i] * 2.0;

                    if i > 0 {
                        v -= xv[i - 1].sin();
                    }

                    if i + 1 < n {
                        v += (xv[i + 1] * 0.5).exp();
                    }

                    yv[i] = v;
                }
            },
            &mut rev_values,
        )
        .unwrap();

        assert_eq!(rev_forward_calls, 1);

        for r in 0..n {
            for idx in pat.row_ptrs()[r]..pat.row_ptrs()[r + 1] {
                let c = pat.col_indices()[idx];
                let exact = if c == r {
                    4.0 * x[r]
                } else if c + 1 == r {
                    -x[c].cos()
                } else {
                    0.5 * (0.5 * x[c]).exp()
                };

                assert!((values[idx] - exact).abs() < 1e-13);
                assert!((rev_values[idx] - exact).abs() < 1e-13);
            }
        }
    }

    #[test]
    fn tridiagonal_hessian_distance2_coloring_and_values() {
        let n = 40_usize;
        let mut triplets = Vec::new();

        for i in 0..n {
            if i > 0 {
                triplets.push((i, i - 1));
            }
            triplets.push((i, i));
            if i + 1 < n {
                triplets.push((i, i + 1));
            }
        }

        let pat = SparsityPattern::from_triplets(n, n, &triplets).unwrap();
        let coloring = color_hessian_symmetric(&pat).unwrap();

        // Distance-2 coloring of a path graph P_n uses exactly 3 colors!
        assert_eq!(coloring.num_colors(), 3);

        // Verify no two vertices within distance 2 share a color.
        for i in 0..n {
            if i + 1 < n {
                assert_ne!(coloring.colors()[i], coloring.colors()[i + 1]);
            }
            if i + 2 < n {
                assert_ne!(coloring.colors()[i], coloring.colors()[i + 2]);
            }
        }

        // Verify sparse Hessian values on chained Rosenbrock-like scalar function.
        let x: Vec<f64> = (0..n).map(|i| 0.2 + 0.01 * (i as f64)).collect();
        let mut h_vals = vec![0.0_f64; pat.nnz()];

        sparse_hessian_forward_into(
            &pat,
            &coloring,
            &x,
            |xh| {
                let mut sum = HyperDual::constant(0.0);

                for i in 0..(n - 1) {
                    let t = xh[i + 1] - xh[i] * xh[i];
                    sum += t * t;
                }

                sum
            },
            &mut h_vals,
        )
        .unwrap();

        // Also verify O(num_colors) compressed Hessian from Dual-lifted gradient (3 passes total!).
        let mut h_grad_vals = vec![0.0_f64; pat.nnz()];
        let mut grad_evals = 0_usize;

        sparse_hessian_from_gradient_into(
            &pat,
            &coloring,
            &x,
            |xd, gd| {
                grad_evals += 1;

                for slot in gd.iter_mut() {
                    *slot = Dual::constant(0.0);
                }

                for i in 0..(n - 1) {
                    let t = xd[i + 1] - xd[i] * xd[i];
                    gd[i] -= t * xd[i] * 4.0;
                    gd[i + 1] += t * 2.0;
                }
            },
            &mut h_grad_vals,
        )
        .unwrap();

        assert_eq!(grad_evals, 3);

        for (a, b) in h_vals.iter().zip(h_grad_vals.iter()) {
            assert!((a - b).abs() < 1e-13);
        }

        // Check off-diagonal H_{i, i+1} = -4 * x_i and symmetry H_{i+1, i} == H_{i, i+1}.
        for (r, &xr) in x.iter().enumerate().take(n - 1) {
            let start = pat.row_ptrs()[r];
            let end = pat.row_ptrs()[r + 1];
            let pos = pat.col_indices()[start..end]
                .binary_search(&(r + 1))
                .unwrap();
            let exact = -4.0 * xr;
            assert!((h_vals[start + pos] - exact).abs() < 1e-13);
        }
    }
}

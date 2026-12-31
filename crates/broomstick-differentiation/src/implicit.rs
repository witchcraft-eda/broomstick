//! Implicit Function Theorem (IFT) differentiation for converged nonlinear
//! equilibria $F(x^*, p) = 0$.
//!
//! Given a converged state $x^* \in \mathbb{R}^n$ satisfying $F(x^*, p) = 0$
//! for parameters $p \in \mathbb{R}^m$, the Implicit Function Theorem relates
//! state sensitivities directly to the partial Jacobians of $F$ at the
//! converged solution—**without differentiating through Newton iterations**:
//!
//! $$\frac{\partial F}{\partial x}\frac{\partial x^*}{\partial p} + \frac{\partial F}{\partial p} = 0$$
//!
//! - **Reverse mode (VJP):** [`implicit_vjp_into`] and [`implicit_vjp_tape_into`]
//!   solve $\left(\frac{\partial F}{\partial x}\right)^\top \lambda = -\bar{x}$
//!   and compute $g_p = \left(\frac{\partial F}{\partial p}\right)^\top \lambda$
//!   in a single linear transpose solve and a single reverse pass.
//! - **Forward mode (JVP):** [`implicit_jvp_into`] and [`implicit_jvp_dual_into`]
//!   compute $b = -\frac{\partial F}{\partial p}\dot{p}$ and solve
//!   $\frac{\partial F}{\partial x}\dot{x}^* = b$ in one forward pass and one
//!   linear solve.
//! - **Full sensitivity matrix:** [`implicit_jacobian_into`] (under `alloc`)
//!   computes $\frac{\partial x^*}{\partial p} \in \mathbb{R}^{n \times m}$ with
//!   a single LU factorization and zero warm heap allocations via
//!   [`ImplicitWorkspace`].
//!
//! All core scratch routines and [`DenseLu`] are pure `#![no_std]`, zero
//! allocation, and `#![forbid(unsafe_code)]`.

#[cfg(feature = "alloc")]
use alloc::vec;
#[cfg(feature = "alloc")]
use alloc::vec::Vec;

use broomstick_core::{Float, Zero};

use crate::{Dual, RevVar, ReverseError, ReverseTape};

/// Stack-buffer tiers for zero-heap-allocation `Dual` / `RevVar` dispatch.
const STACK_SMALL: usize = 64;
const STACK_MEDIUM: usize = 256;
const STACK_LARGE: usize = 1024;

/// Errors returned by Implicit Function Theorem differentiation and dense linear solves.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ImplicitError {
    /// Input, output, matrix, or scratch slice had an unexpected length.
    #[error("buffer length mismatch: expected {expected}, got {actual}")]
    LengthMismatch {
        /// Expected length (or minimum required length).
        expected: usize,
        /// Actual supplied length.
        actual: usize,
    },
    /// The state Jacobian $\partial F / \partial x$ was singular or numerically rank-deficient.
    #[error("state Jacobian is singular or numerically rank-deficient")]
    SingularJacobian,
    /// An input, intermediate Jacobian, or output contained `NaN` or infinity.
    #[error("non-finite value encountered during implicit differentiation")]
    NonFinite,
    /// A caller-supplied linear solver failed to converge or solve the system.
    #[error("linear solver failed")]
    LinearSolveFailed,
    /// Underlying reverse-mode tape error during VJP evaluation.
    #[error(transparent)]
    Reverse(#[from] ReverseError),
}

#[inline]
fn all_finite<F: Float>(slice: &[F]) -> bool {
    slice.iter().all(|v| v.is_finite())
}

/// Pure `#![no_std]` zero-allocation dense LU factorization with partial pivoting
/// ($P A = L U$) backed by caller-provided scratch slices.
///
/// Supports both forward solves ($A u = b$) via [`DenseLu::solve_into`] and
/// transpose solves ($A^\top \lambda = b$) via [`DenseLu::solve_transpose_into`]
/// from a single factorization.
#[derive(Debug)]
pub struct DenseLu<'a, F> {
    n: usize,
    lu: &'a mut [F],
    piv: &'a mut [usize],
}

impl<'a, F: Float> DenseLu<'a, F> {
    /// Factorize an `n × n` row-major matrix `matrix_row_major` into `lu` and `piv`
    /// using Doolittle LU decomposition with partial pivoting.
    ///
    /// # Errors
    ///
    /// Returns [`ImplicitError::LengthMismatch`] if `matrix_row_major.len() != n * n`,
    /// `lu.len() < n * n`, or `piv.len() < n`; [`ImplicitError::NonFinite`] if any
    /// entry is non-finite; or [`ImplicitError::SingularJacobian`] if a pivot is
    /// zero or numerically rank-deficient.
    pub fn factorize(
        matrix_row_major: &[F],
        lu: &'a mut [F],
        piv: &'a mut [usize],
        n: usize,
    ) -> Result<Self, ImplicitError> {
        let nn = n.checked_mul(n).ok_or(ImplicitError::LengthMismatch {
            expected: usize::MAX,
            actual: matrix_row_major.len(),
        })?;

        if matrix_row_major.len() != nn {
            return Err(ImplicitError::LengthMismatch {
                expected: nn,
                actual: matrix_row_major.len(),
            });
        }

        if lu.len() < nn {
            return Err(ImplicitError::LengthMismatch {
                expected: nn,
                actual: lu.len(),
            });
        }

        if piv.len() < n {
            return Err(ImplicitError::LengthMismatch {
                expected: n,
                actual: piv.len(),
            });
        }

        let lu_active = &mut lu[..nn];
        let piv_active = &mut piv[..n];

        let mut max_entry = F::ZERO;

        for (dst, &src) in lu_active.iter_mut().zip(matrix_row_major) {
            if !src.is_finite() {
                return Err(ImplicitError::NonFinite);
            }

            let abs_val = src.abs();

            if abs_val > max_entry {
                max_entry = abs_val;
            }

            *dst = src;
        }

        for (i, slot) in piv_active.iter_mut().enumerate() {
            *slot = i;
        }

        if n == 0 {
            return Ok(Self { n, lu, piv });
        }

        if max_entry == F::ZERO {
            return Err(ImplicitError::SingularJacobian);
        }

        let pivot_tol = F::EPSILON * F::from_f64(8.0) * max_entry;

        for k in 0..n {
            let mut pivot_row = k;
            let mut pivot_abs = lu_active[k * n + k].abs();

            for i in (k + 1)..n {
                let candidate = lu_active[i * n + k].abs();

                if candidate > pivot_abs {
                    pivot_abs = candidate;
                    pivot_row = i;
                }
            }

            if !pivot_abs.is_finite() {
                return Err(ImplicitError::NonFinite);
            }

            if pivot_abs <= pivot_tol {
                return Err(ImplicitError::SingularJacobian);
            }

            if pivot_row != k {
                piv_active.swap(k, pivot_row);

                let row_k = k * n;
                let row_p = pivot_row * n;

                for j in 0..n {
                    lu_active.swap(row_k + j, row_p + j);
                }
            }

            let inv_pivot = F::ONE / lu_active[k * n + k];

            for i in (k + 1)..n {
                let row_i = i * n;
                let factor = lu_active[row_i + k] * inv_pivot;
                lu_active[row_i + k] = factor;

                let row_k = k * n;

                for j in (k + 1)..n {
                    let u_kj = lu_active[row_k + j];
                    lu_active[row_i + j] = (-factor).mul_add(u_kj, lu_active[row_i + j]);
                }
            }
        }

        Ok(Self { n, lu, piv })
    }

    /// Matrix dimension `n`.
    #[inline]
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.n
    }

    /// Solve $A x = b$, writing the solution into `out`.
    ///
    /// # Errors
    ///
    /// Returns [`ImplicitError::LengthMismatch`] if `rhs.len() != self.dim()` or
    /// `out.len() != self.dim()`, or [`ImplicitError::NonFinite`] if inputs or the
    /// computed solution contain non-finite values.
    pub fn solve_into(&self, rhs: &[F], out: &mut [F]) -> Result<(), ImplicitError> {
        dense_lu_solve_raw(self.n, self.lu, self.piv, rhs, out)
    }

    /// Solve $A^\top \lambda = b$, using `tmp` (length at least `self.dim()`) as
    /// scratch and writing $\lambda$ into `out`.
    ///
    /// # Errors
    ///
    /// Returns [`ImplicitError::LengthMismatch`] if slice lengths disagree, or
    /// [`ImplicitError::NonFinite`] if inputs or the computed solution are non-finite.
    pub fn solve_transpose_into(
        &self,
        rhs: &[F],
        out: &mut [F],
        tmp: &mut [F],
    ) -> Result<(), ImplicitError> {
        dense_lu_solve_transpose_raw(self.n, self.lu, self.piv, rhs, out, tmp)
    }
}

fn dense_lu_solve_raw<F: Float>(
    n: usize,
    lu: &[F],
    piv: &[usize],
    rhs: &[F],
    out: &mut [F],
) -> Result<(), ImplicitError> {
    if rhs.len() != n {
        return Err(ImplicitError::LengthMismatch {
            expected: n,
            actual: rhs.len(),
        });
    }

    if out.len() != n {
        return Err(ImplicitError::LengthMismatch {
            expected: n,
            actual: out.len(),
        });
    }

    if !all_finite(rhs) {
        return Err(ImplicitError::NonFinite);
    }

    if n == 0 {
        return Ok(());
    }

    // Apply row permutation: y = P b.
    for i in 0..n {
        out[i] = rhs[piv[i]];
    }

    // Forward substitution: L y = P b (unit lower diagonal).
    for i in 1..n {
        let mut sum = out[i];
        let row_i = i * n;

        for j in 0..i {
            sum = (-lu[row_i + j]).mul_add(out[j], sum);
        }

        out[i] = sum;
    }

    // Back substitution: U x = y.
    for i in (0..n).rev() {
        let mut sum = out[i];
        let row_i = i * n;

        for j in (i + 1)..n {
            sum = (-lu[row_i + j]).mul_add(out[j], sum);
        }

        out[i] = sum / lu[row_i + i];
    }

    if !all_finite(out) {
        return Err(ImplicitError::NonFinite);
    }

    Ok(())
}

fn dense_lu_solve_transpose_raw<F: Float>(
    n: usize,
    lu: &[F],
    piv: &[usize],
    rhs: &[F],
    out: &mut [F],
    tmp: &mut [F],
) -> Result<(), ImplicitError> {
    if rhs.len() != n {
        return Err(ImplicitError::LengthMismatch {
            expected: n,
            actual: rhs.len(),
        });
    }

    if out.len() != n {
        return Err(ImplicitError::LengthMismatch {
            expected: n,
            actual: out.len(),
        });
    }

    if tmp.len() < n {
        return Err(ImplicitError::LengthMismatch {
            expected: n,
            actual: tmp.len(),
        });
    }

    if !all_finite(rhs) {
        return Err(ImplicitError::NonFinite);
    }

    if n == 0 {
        return Ok(());
    }

    // A = P^T L U  =>  A^T = U^T L^T P.
    // Step 1: solve U^T y = rhs into tmp[..n].
    for i in 0..n {
        let mut sum = rhs[i];

        for k in 0..i {
            sum = (-lu[k * n + i]).mul_add(tmp[k], sum);
        }

        tmp[i] = sum / lu[i * n + i];
    }

    // Step 2: solve L^T z = y in-place on tmp[..n] (unit diagonal).
    for i in (0..n).rev() {
        let mut sum = tmp[i];

        for k in (i + 1)..n {
            sum = (-lu[k * n + i]).mul_add(tmp[k], sum);
        }

        tmp[i] = sum;
    }

    // Step 3: unpermute lambda = P^T z  =>  out[piv[i]] = tmp[i].
    for i in 0..n {
        out[piv[i]] = tmp[i];
    }

    if !all_finite(out) {
        return Err(ImplicitError::NonFinite);
    }

    Ok(())
}

/// Reusable pre-allocated dense LU solver with partial pivoting for small and
/// medium implicit systems ($A u = b$ and $A^\top \lambda = b$).
///
/// Guarantees **zero heap allocations** across warm `factorize`, `solve_into`,
/// and `solve_transpose_into` calls once constructed with capacity `>= n`.
#[cfg(feature = "alloc")]
#[derive(Clone, Debug)]
pub struct DenseLinearSolver<F> {
    n: usize,
    lu: Vec<F>,
    piv: Vec<usize>,
    tmp: Vec<F>,
}

#[cfg(feature = "alloc")]
impl<F: Float> DenseLinearSolver<F> {
    /// Allocate workspace buffers for dense systems up to dimension `n × n`.
    #[must_use]
    pub fn new(n: usize) -> Self {
        Self {
            n: 0,
            lu: vec![F::ZERO; n.saturating_mul(n)],
            piv: vec![0_usize; n],
            tmp: vec![F::ZERO; n],
        }
    }

    /// Dimension of the currently factorized matrix.
    #[inline]
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.n
    }

    /// Factorize an `n × n` row-major matrix in place, reusing internal buffers
    /// with zero heap allocations when existing capacity is sufficient.
    ///
    /// # Errors
    ///
    /// Propagates [`ImplicitError::LengthMismatch`], [`ImplicitError::NonFinite`],
    /// and [`ImplicitError::SingularJacobian`] from [`DenseLu::factorize`].
    pub fn factorize(&mut self, matrix_row_major: &[F], n: usize) -> Result<(), ImplicitError> {
        let nn = n.checked_mul(n).ok_or(ImplicitError::LengthMismatch {
            expected: usize::MAX,
            actual: matrix_row_major.len(),
        })?;

        if self.lu.len() < nn {
            self.lu.resize(nn, F::ZERO);
        }

        if self.piv.len() < n {
            self.piv.resize(n, 0);
        }

        if self.tmp.len() < n {
            self.tmp.resize(n, F::ZERO);
        }

        DenseLu::factorize(matrix_row_major, &mut self.lu[..nn], &mut self.piv[..n], n)?;
        self.n = n;

        Ok(())
    }

    /// Solve $A x = b$ using the cached LU factorization with zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`ImplicitError::LengthMismatch`] or [`ImplicitError::NonFinite`].
    pub fn solve_into(&self, rhs: &[F], out: &mut [F]) -> Result<(), ImplicitError> {
        dense_lu_solve_raw(self.n, &self.lu, &self.piv, rhs, out)
    }

    /// Solve $A^\top \lambda = b$ using the cached LU factorization with zero heap
    /// allocations.
    ///
    /// # Errors
    ///
    /// Returns [`ImplicitError::LengthMismatch`] or [`ImplicitError::NonFinite`].
    pub fn solve_transpose_into(&mut self, rhs: &[F], out: &mut [F]) -> Result<(), ImplicitError> {
        dense_lu_solve_transpose_raw(self.n, &self.lu, &self.piv, rhs, out, &mut self.tmp)
    }
}

/// Pure `#![no_std]`, zero-allocation Implicit Function Theorem vector-Jacobian
/// product (reverse-mode sensitivity):
///
/// $$g_p = \left(\frac{\partial x^*}{\partial p}\right)^\top \bar{x} \in \mathbb{R}^m$$
///
/// 1. Forms `rhs = -x_bar` and solves $\left(\frac{\partial F}{\partial x}\right)^\top \lambda = -\bar{x}$
///    via `solve_adj(&rhs, &mut lambda)`.
/// 2. Evaluates $g_p = \left(\frac{\partial F}{\partial p}\right)^\top \lambda$
///    via `vjp_p(&lambda, out_gp)`.
///
/// # Errors
///
/// Returns [`ImplicitError::LengthMismatch`] if `rhs_scratch.len() < x_bar.len()`
/// or `lambda_scratch.len() < x_bar.len()`, [`ImplicitError::NonFinite`] if inputs
/// or outputs are non-finite, or propagates any solver error from `solve_adj`.
pub fn implicit_vjp_into<F: Float>(
    x_bar: &[F],
    mut solve_adj: impl FnMut(&[F], &mut [F]) -> Result<(), ImplicitError>,
    mut vjp_p: impl FnMut(&[F], &mut [F]),
    rhs_scratch: &mut [F],
    lambda_scratch: &mut [F],
    out_gp: &mut [F],
) -> Result<(), ImplicitError> {
    let n = x_bar.len();

    if rhs_scratch.len() < n {
        return Err(ImplicitError::LengthMismatch {
            expected: n,
            actual: rhs_scratch.len(),
        });
    }

    if lambda_scratch.len() < n {
        return Err(ImplicitError::LengthMismatch {
            expected: n,
            actual: lambda_scratch.len(),
        });
    }

    if !all_finite(x_bar) {
        return Err(ImplicitError::NonFinite);
    }

    if n == 0 {
        out_gp.fill(F::ZERO);
        return Ok(());
    }

    let rhs = &mut rhs_scratch[..n];
    let lambda = &mut lambda_scratch[..n];

    for (dst, &xb) in rhs.iter_mut().zip(x_bar) {
        *dst = -xb;
    }

    lambda.fill(F::ZERO);
    solve_adj(rhs, lambda)?;

    if !all_finite(lambda) {
        return Err(ImplicitError::NonFinite);
    }

    out_gp.fill(F::ZERO);
    vjp_p(lambda, out_gp);

    if !all_finite(out_gp) {
        return Err(ImplicitError::NonFinite);
    }

    Ok(())
}

/// Pure `#![no_std]`, zero-allocation Implicit Function Theorem Jacobian-vector
/// product (forward-mode sensitivity):
///
/// $$\dot{x}^* = \frac{\partial x^*}{\partial p} \dot{p} \in \mathbb{R}^n$$
///
/// 1. Evaluates $v = \frac{\partial F}{\partial p} \dot{p}$ via `jvp_p(p_dot, &mut rhs)`
///    and negates it in place to form $b = -\frac{\partial F}{\partial p}\dot{p}$.
/// 2. Solves $\frac{\partial F}{\partial x}\dot{x}^* = b$ via `solve_fwd(&rhs, out_x_dot)`.
///
/// # Errors
///
/// Returns [`ImplicitError::LengthMismatch`] if `rhs_scratch.len() < out_x_dot.len()`,
/// [`ImplicitError::NonFinite`] if inputs or outputs are non-finite, or propagates
/// any solver error from `solve_fwd`.
pub fn implicit_jvp_into<F: Float>(
    p_dot: &[F],
    mut jvp_p: impl FnMut(&[F], &mut [F]),
    mut solve_fwd: impl FnMut(&[F], &mut [F]) -> Result<(), ImplicitError>,
    rhs_scratch: &mut [F],
    out_x_dot: &mut [F],
) -> Result<(), ImplicitError> {
    let n = out_x_dot.len();

    if rhs_scratch.len() < n {
        return Err(ImplicitError::LengthMismatch {
            expected: n,
            actual: rhs_scratch.len(),
        });
    }

    if !all_finite(p_dot) {
        return Err(ImplicitError::NonFinite);
    }

    if n == 0 {
        return Ok(());
    }

    let rhs = &mut rhs_scratch[..n];
    rhs.fill(F::ZERO);
    jvp_p(p_dot, rhs);

    for v in rhs.iter_mut() {
        if !v.is_finite() {
            return Err(ImplicitError::NonFinite);
        }

        *v = -*v;
    }

    out_x_dot.fill(F::ZERO);
    solve_fwd(rhs, out_x_dot)?;

    if !all_finite(out_x_dot) {
        return Err(ImplicitError::NonFinite);
    }

    Ok(())
}

trait AdjointBuf<F> {
    fn ensure_and_slice(&mut self, len: usize) -> Result<&mut [F], ReverseError>;
}

impl<F> AdjointBuf<F> for &mut [F] {
    #[inline]
    fn ensure_and_slice(&mut self, len: usize) -> Result<&mut [F], ReverseError> {
        if self.len() < len {
            return Err(ReverseError::LengthMismatch {
                expected: len,
                actual: self.len(),
            });
        }

        Ok(&mut self[..len])
    }
}

#[cfg(feature = "alloc")]
impl<F: Float> AdjointBuf<F> for Vec<F> {
    #[inline]
    fn ensure_and_slice(&mut self, len: usize) -> Result<&mut [F], ReverseError> {
        if self.len() < len {
            self.resize(len, F::ZERO);
        }

        Ok(&mut self[..len])
    }
}

#[inline(never)]
fn run_vjp_tape_stack<'a, F: Float, B: AdjointBuf<F>, const K: usize>(
    tape: &ReverseTape<'a, F>,
    x_star: &[F],
    p: &[F],
    lambda: &[F],
    #[allow(unused_mut)] mut residual: impl for<'t> FnMut(
        &'t ReverseTape<'a, F>,
        &[RevVar<'t, 'a, F>],
        &[RevVar<'t, 'a, F>],
        &mut [RevVar<'t, 'a, F>],
    ),
    adjoints: &mut B,
    out_gp: &mut [F],
) -> Result<(), ImplicitError> {
    let n = x_star.len();
    let m = p.len();

    tape.reset();

    let placeholder = tape.constant(F::ZERO);
    let mut x_vars = [placeholder; K];
    let mut p_vars = [placeholder; K];
    let mut f_vars = [placeholder; K];

    for i in 0..n {
        x_vars[i] = tape.constant(x_star[i]);
    }

    for j in 0..m {
        p_vars[j] = tape.var(p[j]);
    }

    residual(tape, &x_vars[..n], &p_vars[..m], &mut f_vars[..n]);

    if tape.overflowed() {
        return Err(ImplicitError::Reverse(ReverseError::CapacityExceeded {
            capacity: tape.capacity(),
        }));
    }

    let len = tape.len();
    let active_adj = adjoints.ensure_and_slice(len)?;
    active_adj.fill(F::ZERO);

    for i in 0..n {
        let fid = f_vars[i].id();

        if fid >= len {
            return Err(ImplicitError::Reverse(ReverseError::InvalidVariable {
                id: fid,
                len,
            }));
        }

        active_adj[fid] += lambda[i];
    }

    tape.propagate_adjoints(active_adj)?;

    for j in 0..m {
        let pid = p_vars[j].id();

        if pid >= len {
            return Err(ImplicitError::Reverse(ReverseError::InvalidVariable {
                id: pid,
                len,
            }));
        }

        out_gp[j] = active_adj[pid];
    }

    Ok(())
}

fn dispatch_vjp_tape<'a, F: Float, B: AdjointBuf<F>>(
    tape: &ReverseTape<'a, F>,
    x_star: &[F],
    p: &[F],
    lambda: &[F],
    #[allow(unused_mut)] mut residual: impl for<'t> FnMut(
        &'t ReverseTape<'a, F>,
        &[RevVar<'t, 'a, F>],
        &[RevVar<'t, 'a, F>],
        &mut [RevVar<'t, 'a, F>],
    ),
    adjoints: &mut B,
    out_gp: &mut [F],
) -> Result<(), ImplicitError> {
    let max_dim = x_star.len().max(p.len());

    if max_dim <= STACK_SMALL {
        return run_vjp_tape_stack::<F, B, STACK_SMALL>(
            tape, x_star, p, lambda, residual, adjoints, out_gp,
        );
    }

    if max_dim <= STACK_MEDIUM {
        return run_vjp_tape_stack::<F, B, STACK_MEDIUM>(
            tape, x_star, p, lambda, residual, adjoints, out_gp,
        );
    }

    if max_dim <= STACK_LARGE {
        return run_vjp_tape_stack::<F, B, STACK_LARGE>(
            tape, x_star, p, lambda, residual, adjoints, out_gp,
        );
    }

    #[cfg(feature = "alloc")]
    {
        let n = x_star.len();
        let m = p.len();

        tape.reset();

        let placeholder = tape.constant(F::ZERO);
        let x_vars: Vec<_> = x_star.iter().copied().map(|v| tape.constant(v)).collect();
        let p_vars: Vec<_> = p.iter().copied().map(|v| tape.var(v)).collect();
        let mut f_vars = vec![placeholder; n];

        residual(tape, &x_vars, &p_vars, &mut f_vars);

        if tape.overflowed() {
            return Err(ImplicitError::Reverse(ReverseError::CapacityExceeded {
                capacity: tape.capacity(),
            }));
        }

        let len = tape.len();
        let active_adj = adjoints.ensure_and_slice(len)?;
        active_adj.fill(F::ZERO);

        for i in 0..n {
            let fid = f_vars[i].id();

            if fid >= len {
                return Err(ImplicitError::Reverse(ReverseError::InvalidVariable {
                    id: fid,
                    len,
                }));
            }

            active_adj[fid] += lambda[i];
        }

        tape.propagate_adjoints(active_adj)?;

        for j in 0..m {
            let pid = p_vars[j].id();

            if pid >= len {
                return Err(ImplicitError::Reverse(ReverseError::InvalidVariable {
                    id: pid,
                    len,
                }));
            }

            out_gp[j] = active_adj[pid];
        }

        Ok(())
    }

    #[cfg(not(feature = "alloc"))]
    {
        let _ = (tape, residual, adjoints, out_gp, lambda);
        Err(ImplicitError::Reverse(ReverseError::CapacityExceeded {
            capacity: STACK_LARGE,
        }))
    }
}

/// Pure `#![no_std]`, zero-allocation Implicit Function Theorem VJP evaluating
/// $g_p = \left(\frac{\partial F}{\partial p}\right)^\top \lambda$ directly via
/// a reusable [`ReverseTape`] in **one reverse sweep**.
///
/// For `x_star.len().max(p.len()) <= 1024`, guarantees **zero heap allocations**
/// on warm tape reuse.
///
/// # Errors
///
/// Returns [`ImplicitError::LengthMismatch`], [`ImplicitError::NonFinite`],
/// [`ImplicitError::Reverse`], or propagates any solver error from `solve_adj`.
#[allow(clippy::too_many_arguments)]
pub fn implicit_vjp_tape_into<'a, F: Float>(
    x_star: &[F],
    p: &[F],
    x_bar: &[F],
    tape: &ReverseTape<'a, F>,
    residual: impl for<'t> FnMut(
        &'t ReverseTape<'a, F>,
        &[RevVar<'t, 'a, F>],
        &[RevVar<'t, 'a, F>],
        &mut [RevVar<'t, 'a, F>],
    ),
    mut solve_adj: impl FnMut(&[F], &mut [F]) -> Result<(), ImplicitError>,
    rhs_scratch: &mut [F],
    lambda_scratch: &mut [F],
    adjoints_scratch: &mut [F],
    out_gp: &mut [F],
) -> Result<(), ImplicitError> {
    let n = x_star.len();
    let m = p.len();

    if x_bar.len() != n {
        return Err(ImplicitError::LengthMismatch {
            expected: n,
            actual: x_bar.len(),
        });
    }

    if out_gp.len() != m {
        return Err(ImplicitError::LengthMismatch {
            expected: m,
            actual: out_gp.len(),
        });
    }

    if rhs_scratch.len() < n {
        return Err(ImplicitError::LengthMismatch {
            expected: n,
            actual: rhs_scratch.len(),
        });
    }

    if lambda_scratch.len() < n {
        return Err(ImplicitError::LengthMismatch {
            expected: n,
            actual: lambda_scratch.len(),
        });
    }

    if !all_finite(x_star) || !all_finite(p) || !all_finite(x_bar) {
        return Err(ImplicitError::NonFinite);
    }

    if n == 0 || m == 0 {
        out_gp.fill(F::ZERO);
        return Ok(());
    }

    let rhs = &mut rhs_scratch[..n];
    let lambda = &mut lambda_scratch[..n];

    for (dst, &xb) in rhs.iter_mut().zip(x_bar) {
        *dst = -xb;
    }

    lambda.fill(F::ZERO);
    solve_adj(rhs, lambda)?;

    if !all_finite(lambda) {
        return Err(ImplicitError::NonFinite);
    }

    let mut adj_slice = adjoints_scratch;
    dispatch_vjp_tape(tape, x_star, p, lambda, residual, &mut adj_slice, out_gp)?;

    if !all_finite(out_gp) {
        return Err(ImplicitError::NonFinite);
    }

    Ok(())
}

#[inline(never)]
fn run_jvp_dual_stack<F: Float, const K: usize>(
    x_star: &[F],
    p: &[F],
    p_dot: &[F],
    #[allow(unused_mut)] mut residual: impl FnMut(&[Dual<F>], &[Dual<F>], &mut [Dual<F>]),
    rhs_out: &mut [F],
) {
    let n = x_star.len();
    let m = p.len();

    let mut x_dual = [Dual::ZERO; K];
    let mut p_dual = [Dual::ZERO; K];
    let mut f_dual = [Dual::ZERO; K];

    for i in 0..n {
        x_dual[i] = Dual::constant(x_star[i]);
    }

    for j in 0..m {
        p_dual[j] = Dual::new(p[j], p_dot[j]);
    }

    residual(&x_dual[..n], &p_dual[..m], &mut f_dual[..n]);

    for i in 0..n {
        rhs_out[i] = f_dual[i].tangent;
    }
}

fn dispatch_jvp_dual<F: Float>(
    x_star: &[F],
    p: &[F],
    p_dot: &[F],
    #[allow(unused_mut)] mut residual: impl FnMut(&[Dual<F>], &[Dual<F>], &mut [Dual<F>]),
    rhs_out: &mut [F],
) -> Result<(), ImplicitError> {
    let max_dim = x_star.len().max(p.len());

    if max_dim <= STACK_SMALL {
        run_jvp_dual_stack::<F, STACK_SMALL>(x_star, p, p_dot, residual, rhs_out);
        return Ok(());
    }

    if max_dim <= STACK_MEDIUM {
        run_jvp_dual_stack::<F, STACK_MEDIUM>(x_star, p, p_dot, residual, rhs_out);
        return Ok(());
    }

    if max_dim <= STACK_LARGE {
        run_jvp_dual_stack::<F, STACK_LARGE>(x_star, p, p_dot, residual, rhs_out);
        return Ok(());
    }

    #[cfg(feature = "alloc")]
    {
        let n = x_star.len();
        let x_dual: Vec<_> = x_star.iter().copied().map(Dual::constant).collect();
        let p_dual: Vec<_> = p
            .iter()
            .copied()
            .zip(p_dot.iter().copied())
            .map(|(v, t)| Dual::new(v, t))
            .collect();
        let mut f_dual = vec![Dual::ZERO; n];

        residual(&x_dual, &p_dual, &mut f_dual);

        for i in 0..n {
            rhs_out[i] = f_dual[i].tangent;
        }

        Ok(())
    }

    #[cfg(not(feature = "alloc"))]
    {
        let _ = (residual, rhs_out);
        Err(ImplicitError::Reverse(ReverseError::CapacityExceeded {
            capacity: STACK_LARGE,
        }))
    }
}

/// Pure `#![no_std]`, zero-allocation Implicit Function Theorem JVP evaluating
/// $\frac{\partial F}{\partial p}\dot{p}$ via [`Dual<F>`] in **one forward pass**
/// and solving $\frac{\partial F}{\partial x}\dot{x}^* = -\frac{\partial F}{\partial p}\dot{p}$.
///
/// For `x_star.len().max(p.len()) <= 1024`, guarantees **zero heap allocations**.
///
/// # Errors
///
/// Returns [`ImplicitError::LengthMismatch`], [`ImplicitError::NonFinite`], or
/// propagates any solver error from `solve_fwd`.
pub fn implicit_jvp_dual_into<F: Float>(
    x_star: &[F],
    p: &[F],
    p_dot: &[F],
    residual: impl FnMut(&[Dual<F>], &[Dual<F>], &mut [Dual<F>]),
    mut solve_fwd: impl FnMut(&[F], &mut [F]) -> Result<(), ImplicitError>,
    rhs_scratch: &mut [F],
    out_x_dot: &mut [F],
) -> Result<(), ImplicitError> {
    let n = x_star.len();
    let m = p.len();

    if p_dot.len() != m {
        return Err(ImplicitError::LengthMismatch {
            expected: m,
            actual: p_dot.len(),
        });
    }

    if out_x_dot.len() != n {
        return Err(ImplicitError::LengthMismatch {
            expected: n,
            actual: out_x_dot.len(),
        });
    }

    if rhs_scratch.len() < n {
        return Err(ImplicitError::LengthMismatch {
            expected: n,
            actual: rhs_scratch.len(),
        });
    }

    if !all_finite(x_star) || !all_finite(p) || !all_finite(p_dot) {
        return Err(ImplicitError::NonFinite);
    }

    if n == 0 {
        return Ok(());
    }

    let rhs = &mut rhs_scratch[..n];
    dispatch_jvp_dual(x_star, p, p_dot, residual, rhs)?;

    for v in rhs.iter_mut() {
        if !v.is_finite() {
            return Err(ImplicitError::NonFinite);
        }

        *v = -*v;
    }

    out_x_dot.fill(F::ZERO);
    solve_fwd(rhs, out_x_dot)?;

    if !all_finite(out_x_dot) {
        return Err(ImplicitError::NonFinite);
    }

    Ok(())
}

/// Pre-allocated workspace for zero-warm-allocation Implicit Function Theorem
/// VJP, JVP, and full sensitivity Jacobian evaluation.
///
/// [`ImplicitWorkspace::new`] allocates **only $O(n + m)$** vector and tape
/// scratch buffers so callers pairing `vjp_into` / `jvp_into` / `vjp_tape_into`
/// / `jvp_dual_into` with an external sparse linear solver never pay an
/// $O(n^2)$ dense Jacobian or LU memory tax. Use
/// [`ImplicitWorkspace::with_dense_solver`] when calling
/// [`implicit_jacobian_into`] with zero first-call allocations.
#[cfg(feature = "alloc")]
pub struct ImplicitWorkspace<F: 'static> {
    rhs: Vec<F>,
    lambda: Vec<F>,
    col: Vec<F>,
    jac_x: Vec<F>,
    x_dual: Vec<Dual<F>>,
    p_dual: Vec<Dual<F>>,
    f_dual: Vec<Dual<F>>,
    x_vars: Vec<RevVar<'static, 'static, F>>,
    p_vars: Vec<RevVar<'static, 'static, F>>,
    f_vars: Vec<RevVar<'static, 'static, F>>,
    adjoints: Vec<F>,
    tape: ReverseTape<'static, F>,
    solver: Option<DenseLinearSolver<F>>,
}

#[cfg(feature = "alloc")]
#[inline]
fn recycle_rev_vec<'a, 'b, F: 'static>(
    mut v: Vec<RevVar<'a, 'static, F>>,
) -> Vec<RevVar<'b, 'static, F>> {
    v.clear();
    v.into_iter().map(|_| unreachable!()).collect()
}

#[cfg(feature = "alloc")]
impl<F: Float> ImplicitWorkspace<F> {
    /// Allocate $O(n + m)$ workspace buffers sized for `state_dim` state
    /// variables, `param_dim` parameters, and `tape_capacity` reverse-mode tape
    /// nodes.
    ///
    /// Dense $O(n^2)$ Jacobian and LU buffers are **not** allocated by `new`;
    /// they remain empty unless [`Self::with_dense_solver`] is used or
    /// [`implicit_jacobian_into`] lazily initializes them.
    #[must_use]
    pub fn new(state_dim: usize, param_dim: usize, tape_capacity: usize) -> Self {
        let (x_vars, p_vars, f_vars) = if tape_capacity > 0 {
            (
                Vec::with_capacity(state_dim),
                Vec::with_capacity(param_dim),
                Vec::with_capacity(state_dim),
            )
        } else {
            (Vec::new(), Vec::new(), Vec::new())
        };

        Self {
            rhs: vec![F::ZERO; state_dim],
            lambda: vec![F::ZERO; state_dim],
            col: Vec::new(),
            jac_x: Vec::new(),
            x_dual: vec![Dual::ZERO; state_dim],
            p_dual: vec![Dual::ZERO; param_dim],
            f_dual: vec![Dual::ZERO; state_dim],
            x_vars,
            p_vars,
            f_vars,
            adjoints: vec![F::ZERO; tape_capacity],
            tape: ReverseTape::with_capacity(tape_capacity),
            solver: None,
        }
    }

    /// Allocate a full workspace including pre-allocated $O(n^2)$ dense
    /// Jacobian and [`DenseLinearSolver`] buffers so [`implicit_jacobian_into`]
    /// executes with zero heap allocations from the very first call.
    #[must_use]
    pub fn with_dense_solver(state_dim: usize, param_dim: usize, tape_capacity: usize) -> Self {
        let mut ws = Self::new(state_dim, param_dim, tape_capacity);
        ws.ensure_dense_dims(state_dim);
        ws
    }

    fn ensure_linear_dims(&mut self, n: usize, m: usize) {
        if self.rhs.len() < n {
            self.rhs.resize(n, F::ZERO);
        }

        if self.lambda.len() < n {
            self.lambda.resize(n, F::ZERO);
        }

        if self.x_dual.len() < n {
            self.x_dual.resize(n, Dual::ZERO);
        }

        if self.p_dual.len() < m {
            self.p_dual.resize(m, Dual::ZERO);
        }

        if self.f_dual.len() < n {
            self.f_dual.resize(n, Dual::ZERO);
        }
    }

    fn ensure_dense_dims(&mut self, n: usize) {
        if self.col.len() < n {
            self.col.resize(n, F::ZERO);
        }

        let nn = n.saturating_mul(n);

        if self.jac_x.len() < nn {
            self.jac_x.resize(nn, F::ZERO);
        }

        if self.solver.is_none() {
            self.solver = Some(DenseLinearSolver::new(n));
        }
    }

    /// Reusable scratch-backed [`implicit_vjp_into`] with zero warm heap allocations.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`implicit_vjp_into`].
    pub fn vjp_into(
        &mut self,
        x_bar: &[F],
        solve_adj: impl FnMut(&[F], &mut [F]) -> Result<(), ImplicitError>,
        vjp_p: impl FnMut(&[F], &mut [F]),
        out_gp: &mut [F],
    ) -> Result<(), ImplicitError> {
        let n = x_bar.len();

        if self.rhs.len() < n {
            self.rhs.resize(n, F::ZERO);
        }

        if self.lambda.len() < n {
            self.lambda.resize(n, F::ZERO);
        }

        implicit_vjp_into(
            x_bar,
            solve_adj,
            vjp_p,
            &mut self.rhs,
            &mut self.lambda,
            out_gp,
        )
    }

    /// Reusable scratch-backed [`implicit_jvp_into`] with zero warm heap allocations.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`implicit_jvp_into`].
    pub fn jvp_into(
        &mut self,
        p_dot: &[F],
        jvp_p: impl FnMut(&[F], &mut [F]),
        solve_fwd: impl FnMut(&[F], &mut [F]) -> Result<(), ImplicitError>,
        out_x_dot: &mut [F],
    ) -> Result<(), ImplicitError> {
        let n = out_x_dot.len();

        if self.rhs.len() < n {
            self.rhs.resize(n, F::ZERO);
        }

        implicit_jvp_into(p_dot, jvp_p, solve_fwd, &mut self.rhs, out_x_dot)
    }

    /// Reusable scratch-backed [`implicit_vjp_tape_into`] using the workspace's
    /// internal [`ReverseTape`], variable buffers, and adjoint buffer (zero heap
    /// allocations on warm calls at **any** dimension, including `max(n, m) > 1024`).
    ///
    /// # Errors
    ///
    /// Propagates errors from [`implicit_vjp_tape_into`].
    pub fn vjp_tape_into(
        &mut self,
        x_star: &[F],
        p: &[F],
        x_bar: &[F],
        #[allow(unused_mut)] mut residual: impl for<'t> FnMut(
            &'t ReverseTape<'static, F>,
            &[RevVar<'t, 'static, F>],
            &[RevVar<'t, 'static, F>],
            &mut [RevVar<'t, 'static, F>],
        ),
        mut solve_adj: impl FnMut(&[F], &mut [F]) -> Result<(), ImplicitError>,
        out_gp: &mut [F],
    ) -> Result<(), ImplicitError> {
        let n = x_star.len();
        let m = p.len();

        if x_bar.len() != n {
            return Err(ImplicitError::LengthMismatch {
                expected: n,
                actual: x_bar.len(),
            });
        }

        if out_gp.len() != m {
            return Err(ImplicitError::LengthMismatch {
                expected: m,
                actual: out_gp.len(),
            });
        }

        if !all_finite(x_star) || !all_finite(p) || !all_finite(x_bar) {
            return Err(ImplicitError::NonFinite);
        }

        if n == 0 || m == 0 {
            out_gp.fill(F::ZERO);
            return Ok(());
        }

        self.ensure_linear_dims(n, m);

        for i in 0..n {
            self.rhs[i] = -x_bar[i];
            self.lambda[i] = F::ZERO;
        }

        solve_adj(&self.rhs[..n], &mut self.lambda[..n])?;

        if !all_finite(&self.lambda[..n]) {
            return Err(ImplicitError::NonFinite);
        }

        self.tape.reset();

        let mut x_vars = recycle_rev_vec(core::mem::take(&mut self.x_vars));
        let mut p_vars = recycle_rev_vec(core::mem::take(&mut self.p_vars));
        let mut f_vars = recycle_rev_vec(core::mem::take(&mut self.f_vars));

        if x_vars.capacity() < n {
            x_vars.reserve(n - x_vars.capacity());
        }

        if p_vars.capacity() < m {
            p_vars.reserve(m - p_vars.capacity());
        }

        if f_vars.capacity() < n {
            f_vars.reserve(n - f_vars.capacity());
        }

        let tape = &self.tape;
        let placeholder = tape.constant(F::ZERO);

        for &xv in x_star {
            x_vars.push(tape.constant(xv));
        }

        for &pv in p {
            p_vars.push(tape.var(pv));
        }

        f_vars.resize(n, placeholder);

        residual(tape, &x_vars, &p_vars, &mut f_vars);

        let sweep_res = (|| -> Result<(), ImplicitError> {
            if tape.overflowed() {
                return Err(ImplicitError::Reverse(ReverseError::CapacityExceeded {
                    capacity: tape.capacity(),
                }));
            }

            let len = tape.len();
            let active_adj = self.adjoints.ensure_and_slice(len)?;
            active_adj.fill(F::ZERO);

            for i in 0..n {
                let fid = f_vars[i].id();

                if fid >= len {
                    return Err(ImplicitError::Reverse(ReverseError::InvalidVariable {
                        id: fid,
                        len,
                    }));
                }

                active_adj[fid] += self.lambda[i];
            }

            tape.propagate_adjoints(active_adj)?;

            for j in 0..m {
                let pid = p_vars[j].id();

                if pid >= len {
                    return Err(ImplicitError::Reverse(ReverseError::InvalidVariable {
                        id: pid,
                        len,
                    }));
                }

                out_gp[j] = active_adj[pid];
            }

            Ok(())
        })();

        // Always recycle buffers back into `self` to preserve capacity across errors.
        self.x_vars = recycle_rev_vec(x_vars);
        self.p_vars = recycle_rev_vec(p_vars);
        self.f_vars = recycle_rev_vec(f_vars);

        sweep_res?;

        if !all_finite(out_gp) {
            return Err(ImplicitError::NonFinite);
        }

        Ok(())
    }

    /// Reusable scratch-backed [`implicit_jvp_dual_into`] with zero warm heap allocations.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`implicit_jvp_dual_into`].
    pub fn jvp_dual_into(
        &mut self,
        x_star: &[F],
        p: &[F],
        p_dot: &[F],
        #[allow(unused_mut)] mut residual: impl FnMut(&[Dual<F>], &[Dual<F>], &mut [Dual<F>]),
        mut solve_fwd: impl FnMut(&[F], &mut [F]) -> Result<(), ImplicitError>,
        out_x_dot: &mut [F],
    ) -> Result<(), ImplicitError> {
        let n = x_star.len();
        let m = p.len();

        if p_dot.len() != m {
            return Err(ImplicitError::LengthMismatch {
                expected: m,
                actual: p_dot.len(),
            });
        }

        if out_x_dot.len() != n {
            return Err(ImplicitError::LengthMismatch {
                expected: n,
                actual: out_x_dot.len(),
            });
        }

        if !all_finite(x_star) || !all_finite(p) || !all_finite(p_dot) {
            return Err(ImplicitError::NonFinite);
        }

        if n == 0 {
            return Ok(());
        }

        self.ensure_linear_dims(n, m);

        for i in 0..n {
            self.x_dual[i] = Dual::constant(x_star[i]);
        }

        for j in 0..m {
            self.p_dual[j] = Dual::new(p[j], p_dot[j]);
        }

        residual(&self.x_dual[..n], &self.p_dual[..m], &mut self.f_dual[..n]);

        for i in 0..n {
            let t = self.f_dual[i].tangent;

            if !t.is_finite() {
                return Err(ImplicitError::NonFinite);
            }

            self.rhs[i] = -t;
        }

        out_x_dot.fill(F::ZERO);
        solve_fwd(&self.rhs[..n], out_x_dot)?;

        if !all_finite(out_x_dot) {
            return Err(ImplicitError::NonFinite);
        }

        Ok(())
    }
}

/// Compute the full dense implicit sensitivity matrix
/// $S = \frac{\partial x^*}{\partial p} \in \mathbb{R}^{n \times m}$ in row-major
/// order (`out_sens[i * m + j] = ∂x*_i / ∂p_j`) using a single LU factorization
/// of $\frac{\partial F}{\partial x}$ and [`Dual<F>`] forward sweeps, with
/// **zero heap allocations** on warm calls of `ws` (and zero first-call
/// allocations when constructed via [`ImplicitWorkspace::with_dense_solver`]).
///
/// # Errors
///
/// Returns [`ImplicitError::LengthMismatch`] if `out_sens.len() != x_star.len() * p.len()`,
/// [`ImplicitError::NonFinite`] if any input, Jacobian entry, or sensitivity is non-finite,
/// or [`ImplicitError::SingularJacobian`] if $\frac{\partial F}{\partial x}$ is singular.
#[cfg(feature = "alloc")]
pub fn implicit_jacobian_into<F: Float>(
    x_star: &[F],
    p: &[F],
    #[allow(unused_mut)] mut residual: impl FnMut(&[Dual<F>], &[Dual<F>], &mut [Dual<F>]),
    ws: &mut ImplicitWorkspace<F>,
    out_sens: &mut [F],
) -> Result<(), ImplicitError> {
    let n = x_star.len();
    let m = p.len();
    let nm = n.checked_mul(m).ok_or(ImplicitError::LengthMismatch {
        expected: usize::MAX,
        actual: out_sens.len(),
    })?;

    if out_sens.len() != nm {
        return Err(ImplicitError::LengthMismatch {
            expected: nm,
            actual: out_sens.len(),
        });
    }

    if !all_finite(x_star) || !all_finite(p) {
        return Err(ImplicitError::NonFinite);
    }

    if n == 0 || m == 0 {
        return Ok(());
    }

    ws.ensure_linear_dims(n, m);
    ws.ensure_dense_dims(n);

    for i in 0..n {
        ws.x_dual[i] = Dual::constant(x_star[i]);
    }

    for j in 0..m {
        ws.p_dual[j] = Dual::constant(p[j]);
    }

    // 1. Assemble J_x = ∂F / ∂x (n × n row-major) via n forward Dual sweeps.
    let nn = n * n;

    for col in 0..n {
        ws.x_dual[col].tangent = F::ONE;
        residual(&ws.x_dual[..n], &ws.p_dual[..m], &mut ws.f_dual[..n]);
        ws.x_dual[col].tangent = F::ZERO;

        for row in 0..n {
            let entry = ws.f_dual[row].tangent;

            if !entry.is_finite() {
                return Err(ImplicitError::NonFinite);
            }

            ws.jac_x[row * n + col] = entry;
        }
    }

    // 2. Factorize J_x once.
    let solver = ws.solver.get_or_insert_with(|| DenseLinearSolver::new(n));
    solver.factorize(&ws.jac_x[..nn], n)?;

    // 3. Solve J_x * (∂x* / ∂p_j) = -(∂F / ∂p_j) for each parameter column j.
    for j in 0..m {
        ws.p_dual[j].tangent = F::ONE;
        residual(&ws.x_dual[..n], &ws.p_dual[..m], &mut ws.f_dual[..n]);
        ws.p_dual[j].tangent = F::ZERO;

        for row in 0..n {
            let entry = ws.f_dual[row].tangent;

            if !entry.is_finite() {
                return Err(ImplicitError::NonFinite);
            }

            ws.rhs[row] = -entry;
        }

        solver.solve_into(&ws.rhs[..n], &mut ws.col[..n])?;

        for row in 0..n {
            out_sens[row * m + j] = ws.col[row];
        }
    }

    Ok(())
}

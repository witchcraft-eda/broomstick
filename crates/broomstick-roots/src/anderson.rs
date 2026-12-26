//! QR-safeguarded Anderson Acceleration (`AndersonAccelerator`, `AA(m)`) for
//! fixed-point iterations $x_{k+1} = G(x_k)$ with residual $f(x) = G(x) - x$.
//!
//! Pre-allocates all history and QR scratch buffers once at construction for
//! **zero warm heap allocations** across iterations. Supports both Type-II
//! (standard residual-minimizing) and Type-I (secant-Jacobian) mixing,
//! automatic condition-number column dropping (Walker & Ni, 2011), damping,
//! and safeguarding restarts. Pure `#![no_std]` (`alloc`-backed) with
//! `#![forbid(unsafe_code)]`.

use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::Elementary as _;

use crate::Error;

/// Variant of Anderson mixing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AndersonVariant {
    /// Standard Type-II Anderson acceleration minimizing $\|\Delta F \gamma - f_k\|_2$.
    TypeII,
    /// Type-I Anderson acceleration (secant multisecant Broyden update) solving
    /// $\Delta X^\top \Delta F \gamma = \Delta X^\top f_k$ via safeguarded QR.
    TypeI,
}

/// Configuration for [`AndersonAccelerator`] and [`anderson_solve`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AndersonOptions {
    /// Type-I or Type-II mixing (default [`AndersonVariant::TypeII`]).
    pub variant: AndersonVariant,
    /// Damping / mixing relaxation parameter $\beta \in (0, 1]$ (default `1.0`).
    pub damping: f64,
    /// Maximum tolerated upper-triangular QR diagonal ratio `max |R_ii| / min |R_ii|`
    /// before oldest history columns are dropped (default `1e10`).
    pub max_cond: f64,
    /// Optional safeguarding factor: if the accelerated step norm exceeds
    /// `safeguard_factor * ||f_k||`, fall back to a damped Picard step and reset
    /// history (`None` disables step-growth safeguarding; default `Some(1e4)`).
    pub safeguard_factor: Option<f64>,
    /// Residual L2 tolerance for [`anderson_solve`] (default `1e-10`).
    pub tol: f64,
    /// Maximum iterations for [`anderson_solve`] (default `200`).
    pub max_iterations: usize,
}

impl Default for AndersonOptions {
    fn default() -> Self {
        Self {
            variant: AndersonVariant::TypeII,
            damping: 1.0,
            max_cond: 1e10,
            safeguard_factor: Some(1e4),
            tol: 1e-10,
            max_iterations: 200,
        }
    }
}

impl AndersonOptions {
    /// Select Type-I or Type-II Anderson acceleration.
    #[must_use]
    pub const fn with_variant(mut self, variant: AndersonVariant) -> Self {
        self.variant = variant;
        self
    }

    /// Set damping parameter $\beta \in (0, 1]$.
    #[must_use]
    pub const fn with_damping(mut self, damping: f64) -> Self {
        self.damping = damping;
        self
    }

    /// Set maximum QR condition-number proxy before dropping oldest columns.
    #[must_use]
    pub const fn with_max_cond(mut self, max_cond: f64) -> Self {
        self.max_cond = max_cond;
        self
    }

    /// Set step-growth safeguard multiplier (or `None` to disable).
    #[must_use]
    pub const fn with_safeguard_factor(mut self, factor: Option<f64>) -> Self {
        self.safeguard_factor = factor;
        self
    }

    /// Set residual convergence tolerance.
    #[must_use]
    pub const fn with_tol(mut self, tol: f64) -> Self {
        self.tol = tol;
        self
    }

    /// Set maximum iteration budget.
    #[must_use]
    pub const fn with_max_iterations(mut self, max_iterations: usize) -> Self {
        self.max_iterations = max_iterations;
        self
    }
}

/// Summary returned by [`anderson_solve`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FixedPointReport {
    /// Final residual L2 norm $\|G(x) - x\|_2$.
    pub residual_norm: f64,
    /// Number of fixed-point evaluations performed.
    pub iterations: usize,
    /// Number of history resets triggered by safeguarding.
    pub restarts: usize,
    /// Whether `residual_norm <= tol`.
    pub converged: bool,
}

/// Zero-warm-allocation QR-safeguarded Anderson Accelerator `AA(m)`.
#[derive(Clone, Debug)]
pub struct AndersonAccelerator {
    dim: usize,
    depth: usize,
    options: AndersonOptions,
    /// Number of active difference columns currently stored (`0..=depth`).
    active: usize,
    /// Whether `prev_x` and `prev_f` are populated.
    has_prev: bool,
    prev_x: Vec<f64>,
    prev_f: Vec<f64>,
    /// Column-major history `delta_x[col * dim .. (col + 1) * dim]`.
    delta_x: Vec<f64>,
    /// Column-major history `delta_f[col * dim .. (col + 1) * dim]`.
    delta_f: Vec<f64>,
    /// Pre-allocated orthonormal Q scratch (`depth * dim`).
    q_buf: Vec<f64>,
    /// Pre-allocated upper-triangular R scratch (`depth * depth`).
    r_buf: Vec<f64>,
    /// Pre-allocated small least-squares / Type-I solve buffers (`depth` / `depth * depth`).
    rhs_buf: Vec<f64>,
    gamma_buf: Vec<f64>,
    gram_buf: Vec<f64>,
    /// Total safeguarding restarts performed since construction or `reset`.
    restarts: usize,
}

impl AndersonAccelerator {
    /// Construct a pre-allocated Anderson accelerator for state dimension `dim`
    /// and history depth `depth` (`depth == 0` reduces to damped Picard iteration).
    ///
    /// # Errors
    ///
    /// Rejects `dim == 0` or invalid [`AndersonOptions`] (`damping` outside `(0, 1]`,
    /// non-positive `max_cond`, or negative/non-finite `tol`).
    pub fn new(dim: usize, depth: usize, options: AndersonOptions) -> Result<Self, Error> {
        if dim == 0
            || !options.damping.is_finite()
            || options.damping <= 0.0
            || options.damping > 1.0
            || !options.max_cond.is_finite()
            || options.max_cond < 1.0
            || !options.tol.is_finite()
            || options.tol < 0.0
        {
            return Err(Error::InvalidTolerance);
        }

        if let Some(sf) = options.safeguard_factor
            && (!sf.is_finite() || sf <= 0.0)
        {
            return Err(Error::InvalidTolerance);
        }

        Ok(Self {
            dim,
            depth,
            options,
            active: 0,
            has_prev: false,
            prev_x: vec![0.0; dim],
            prev_f: vec![0.0; dim],
            delta_x: vec![0.0; depth * dim],
            delta_f: vec![0.0; depth * dim],
            q_buf: vec![0.0; depth * dim],
            r_buf: vec![0.0; depth * depth],
            rhs_buf: vec![0.0; depth],
            gamma_buf: vec![0.0; depth],
            gram_buf: vec![0.0; depth * depth],
            restarts: 0,
        })
    }

    /// State dimension.
    #[inline]
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Maximum history window depth `m`.
    #[inline]
    #[must_use]
    pub const fn depth(&self) -> usize {
        self.depth
    }

    /// Currently active history columns (`<= depth`).
    #[inline]
    #[must_use]
    pub const fn active_depth(&self) -> usize {
        self.active
    }

    /// Number of safeguarding restarts performed.
    #[inline]
    #[must_use]
    pub const fn restarts(&self) -> usize {
        self.restarts
    }

    /// Clear all stored history without releasing allocated buffers.
    pub fn reset(&mut self) {
        self.active = 0;
        self.has_prev = false;
    }

    /// Drop the oldest column (`col 0`), shifting columns `1..active` left in place.
    fn drop_oldest(&mut self) {
        if self.active == 0 {
            return;
        }

        let d = self.dim;

        for c in 0..(self.active - 1) {
            let dst = c * d;
            let src = (c + 1) * d;

            for i in 0..d {
                self.delta_x[dst + i] = self.delta_x[src + i];
                self.delta_f[dst + i] = self.delta_f[src + i];
            }
        }

        self.active -= 1;
    }

    /// Compute thin Modified Gram–Schmidt QR (with re-orthogonalization) of the
    /// `active` columns of `delta_f`, writing `Q` into `q_buf` and `R` into `r_buf`.
    /// Returns `(min_diag, max_diag)` of `|R_ii|`, or `None` if a column is rank-deficient.
    fn factor_delta_f_qr(&mut self) -> Option<(f64, f64)> {
        let m = self.active;
        let d = self.dim;
        let max_m = self.depth;

        for c in 0..m {
            for r in 0..m {
                self.r_buf[r * max_m + c] = 0.0;
            }
        }

        let mut min_diag = f64::INFINITY;
        let mut max_diag = 0.0_f64;

        for j in 0..m {
            // Copy column j of delta_f into q_buf[j].
            let col_off = j * d;

            for i in 0..d {
                self.q_buf[col_off + i] = self.delta_f[col_off + i];
            }

            // Two passes of Modified Gram–Schmidt for full orthogonality in binary64.
            for _pass in 0..2 {
                for k in 0..j {
                    let k_off = k * d;
                    let mut dot = 0.0_f64;

                    for i in 0..d {
                        dot += self.q_buf[k_off + i] * self.q_buf[col_off + i];
                    }

                    self.r_buf[k * max_m + j] += dot;

                    for i in 0..d {
                        self.q_buf[col_off + i] -= dot * self.q_buf[k_off + i];
                    }
                }
            }

            let mut norm_sq = 0.0_f64;

            for i in 0..d {
                let v = self.q_buf[col_off + i];
                norm_sq += v * v;
            }

            let norm = norm_sq.sqrt();

            if !norm.is_finite() || norm <= 1e-300 {
                return None;
            }

            self.r_buf[j * max_m + j] = norm;
            min_diag = min_diag.min(norm);
            max_diag = max_diag.max(norm);

            let inv = 1.0 / norm;

            for i in 0..d {
                self.q_buf[col_off + i] *= inv;
            }
        }

        Some((min_diag, max_diag))
    }

    /// Solve Type-II least squares `R * gamma = Q^T * f` in place using `rhs_buf` and `gamma_buf`.
    fn solve_type2(&mut self, f: &[f64]) -> bool {
        let m = self.active;
        let d = self.dim;
        let max_m = self.depth;

        for k in 0..m {
            let k_off = k * d;
            let mut dot = 0.0_f64;

            for (i, &fi) in f.iter().enumerate() {
                dot += self.q_buf[k_off + i] * fi;
            }

            self.rhs_buf[k] = dot;
        }

        for k in (0..m).rev() {
            let diag = self.r_buf[k * max_m + k];

            if !diag.is_finite() || diag.abs() <= 1e-300 {
                return false;
            }

            let mut sum = self.rhs_buf[k];

            for j in (k + 1)..m {
                sum -= self.r_buf[k * max_m + j] * self.gamma_buf[j];
            }

            let val = sum / diag;

            if !val.is_finite() {
                return false;
            }

            self.gamma_buf[k] = val;
        }

        true
    }

    /// Solve equilibrated Type-I equations `(DeltaX^T DeltaF) gamma = DeltaX^T f`
    /// via row/column unit-norm scaling and Gaussian elimination with partial pivoting.
    fn solve_type1(&mut self, f: &[f64]) -> bool {
        let m = self.active;
        let d = self.dim;

        // Equilibrate rows by ||delta_x_r|| and columns by ||delta_f_c|| so the
        // Gram matrix entries remain O(1) cosines even when ||f|| ~ 1e-14.
        // Store ||delta_f_c|| temporarily in gamma_buf[c] to avoid allocations.
        for c in 0..m {
            let cf = c * d;
            let mut f_sq = 0.0_f64;

            for i in 0..d {
                let v = self.delta_f[cf + i];
                f_sq += v * v;
            }

            let f_norm = f_sq.sqrt();

            if !f_norm.is_finite() || f_norm <= 1e-300 {
                return false;
            }

            self.gamma_buf[c] = f_norm;
        }

        for r in 0..m {
            let rx = r * d;
            let mut x_sq = 0.0_f64;

            for i in 0..d {
                let v = self.delta_x[rx + i];
                x_sq += v * v;
            }

            let x_norm = x_sq.sqrt();

            if !x_norm.is_finite() || x_norm <= 1e-300 {
                return false;
            }

            let inv_x = 1.0 / x_norm;
            let mut rhs = 0.0_f64;

            for (i, &fi) in f.iter().enumerate() {
                rhs += self.delta_x[rx + i] * fi;
            }

            self.rhs_buf[r] = rhs * inv_x;

            for c in 0..m {
                let cf = c * d;
                let inv_f = 1.0 / self.gamma_buf[c];
                let mut dot = 0.0_f64;

                for i in 0..d {
                    dot += self.delta_x[rx + i] * self.delta_f[cf + i];
                }

                self.gram_buf[r * m + c] = dot * inv_x * inv_f;
            }
        }

        // Gaussian elimination with partial pivoting on O(1) equilibrated m × m matrix.
        let mut max_piv = 0.0_f64;
        let mut min_piv = f64::INFINITY;

        for k in 0..m {
            let mut piv_row = k;
            let mut piv_abs = self.gram_buf[k * m + k].abs();

            for i in (k + 1)..m {
                let v = self.gram_buf[i * m + k].abs();

                if v > piv_abs {
                    piv_abs = v;
                    piv_row = i;
                }
            }

            if !piv_abs.is_finite() || piv_abs <= 1e-13 {
                return false;
            }

            max_piv = max_piv.max(piv_abs);
            min_piv = min_piv.min(piv_abs);

            if max_piv > self.options.max_cond * min_piv {
                return false;
            }

            if piv_row != k {
                for j in k..m {
                    self.gram_buf.swap(k * m + j, piv_row * m + j);
                }

                self.rhs_buf.swap(k, piv_row);
            }

            let piv = self.gram_buf[k * m + k];

            for i in (k + 1)..m {
                let factor = self.gram_buf[i * m + k] / piv;
                self.gram_buf[i * m + k] = 0.0;

                for j in (k + 1)..m {
                    self.gram_buf[i * m + j] -= factor * self.gram_buf[k * m + j];
                }

                self.rhs_buf[i] -= factor * self.rhs_buf[k];
            }
        }

        // Back-substitute into rhs_buf first, then unscale by ||delta_f_k|| into gamma_buf.
        for k in (0..m).rev() {
            let mut sum = self.rhs_buf[k];

            for j in (k + 1)..m {
                sum -= self.gram_buf[k * m + j] * self.rhs_buf[j];
            }

            let val = sum / self.gram_buf[k * m + k];

            if !val.is_finite() {
                return false;
            }

            self.rhs_buf[k] = val;
        }

        for k in 0..m {
            let unscaled = self.rhs_buf[k] / self.gamma_buf[k];

            if !unscaled.is_finite() {
                return false;
            }

            self.gamma_buf[k] = unscaled;
        }

        true
    }

    /// Compute the next Anderson-accelerated iterate `next_x` given current
    /// iterate `x` and fixed-point output `g = G(x)` (residual `f = g - x`),
    /// performing **zero heap allocations**.
    ///
    /// # Errors
    ///
    /// Rejects non-finite inputs or mismatched slice lengths.
    pub fn step_into(&mut self, x: &[f64], g: &[f64], next_x: &mut [f64]) -> Result<(), Error> {
        let d = self.dim;

        if x.len() != d || g.len() != d || next_x.len() != d {
            return Err(Error::InvalidBounds);
        }

        if !x.iter().all(|v| v.is_finite()) || !g.iter().all(|v| v.is_finite()) {
            return Err(Error::NonFinite);
        }

        let beta = self.options.damping;

        // Current residual f_k = g_k - x_k; temporarily store in next_x to avoid allocations.
        let mut f_norm_sq = 0.0_f64;

        for i in 0..d {
            let fi = g[i] - x[i];
            next_x[i] = fi;
            f_norm_sq += fi * fi;
        }

        let f_norm = f_norm_sq.sqrt();

        // Update difference columns (delta_x, delta_f) if we have a previous iterate.
        if self.has_prev && self.depth > 0 {
            if self.active == self.depth {
                self.drop_oldest();
            }

            let col = self.active;
            let off = col * d;

            for i in 0..d {
                self.delta_x[off + i] = x[i] - self.prev_x[i];
                self.delta_f[off + i] = next_x[i] - self.prev_f[i];
            }

            self.active += 1;
        }

        // Save current (x, f) for next iteration.
        self.prev_x.copy_from_slice(x);
        self.prev_f.copy_from_slice(next_x);
        self.has_prev = true;

        // Trivial Picard fallback when no history is available.
        if self.active == 0 {
            for i in 0..d {
                next_x[i] = x[i] + beta * self.prev_f[i];
            }

            return Ok(());
        }

        // Enforce QR condition-number bound by dropping oldest columns when ill-conditioned.
        while self.active > 0 {
            match self.factor_delta_f_qr() {
                Some((min_d, max_d)) if max_d <= self.options.max_cond * min_d => break,
                _ => self.drop_oldest(),
            }
        }

        let solved = if self.active == 0 {
            false
        } else {
            // Note: prev_f holds f_k; borrow a local copy? Solve directly against next_x (which also holds f_k!).
            match self.options.variant {
                AndersonVariant::TypeII => self.solve_type2(next_x),
                AndersonVariant::TypeI => {
                    // Drop oldest columns if Type-I Gram solve fails.
                    let mut ok = false;

                    while self.active > 0 {
                        if self.solve_type1(next_x) {
                            ok = true;
                            break;
                        }

                        self.drop_oldest();
                    }

                    ok
                }
            }
        };

        if !solved {
            for i in 0..d {
                next_x[i] = x[i] + beta * self.prev_f[i];
            }

            return Ok(());
        }

        // Assemble x_{k+1} = x_k + beta * f_k - sum_{j=0}^{m-1} gamma_j * (delta_x_j + beta * delta_f_j).
        let mut step_norm_sq = 0.0_f64;

        for i in 0..d {
            let mut dx = beta * self.prev_f[i];

            for j in 0..self.active {
                let off = j * d + i;
                dx -= self.gamma_buf[j] * (self.delta_x[off] + beta * self.delta_f[off]);
            }

            next_x[i] = x[i] + dx;
            step_norm_sq += dx * dx;
        }

        let step_norm = step_norm_sq.sqrt();

        // Safeguard: reject wild steps and restart with a clean damped Picard step.
        let bad_step = !step_norm.is_finite()
            || self
                .options
                .safeguard_factor
                .is_some_and(|sf| f_norm > 0.0 && step_norm > sf * f_norm);

        if bad_step {
            self.restarts += 1;
            self.active = 0;

            for i in 0..d {
                next_x[i] = x[i] + beta * self.prev_f[i];
            }
        }

        Ok(())
    }
}

/// Solve a fixed-point problem $x = G(x)$ in place starting from `x` using
/// QR-safeguarded Anderson acceleration `AA(depth)`.
///
/// # Errors
///
/// Rejects invalid dimensions/options or non-finite callback outputs.
pub fn anderson_solve(
    x: &mut [f64],
    depth: usize,
    options: AndersonOptions,
    mut fixed_point_map: impl FnMut(&[f64], &mut [f64]),
) -> Result<FixedPointReport, Error> {
    let d = x.len();
    let mut aa = AndersonAccelerator::new(d, depth, options)?;
    let mut g = vec![0.0_f64; d];
    let mut next_x = vec![0.0_f64; d];
    let mut res_norm = f64::INFINITY;

    for iter in 1..=options.max_iterations {
        fixed_point_map(x, &mut g);

        if !g.iter().all(|v| v.is_finite()) {
            return Err(Error::NonFinite);
        }

        let mut sq = 0.0_f64;

        for i in 0..d {
            let r = g[i] - x[i];
            sq += r * r;
        }

        res_norm = sq.sqrt();

        if res_norm <= options.tol {
            x.copy_from_slice(&g);
            return Ok(FixedPointReport {
                residual_norm: res_norm,
                iterations: iter,
                restarts: aa.restarts(),
                converged: true,
            });
        }

        aa.step_into(x, &g, &mut next_x)?;
        x.copy_from_slice(&next_x);
    }

    Ok(FixedPointReport {
        residual_norm: res_norm,
        iterations: options.max_iterations,
        restarts: aa.restarts(),
        converged: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn anderson_type2_and_type1_dramatically_accelerate_slow_contraction() {
        // Slowly contracting nonlinear fixed-point map (spectral radius ~ 0.95):
        // x_{k+1} = 0.95 * x_k + 0.05 * cos(A x_k + b) in 8 dimensions.
        let d = 8_usize;
        let map = |x: &[f64], out: &mut [f64]| {
            for i in 0..d {
                let coupling = 0.25 * x[(i + 1) % d] - 0.15 * x[(i + d - 1) % d];
                out[i] = 0.95 * x[i] + 0.05 * (0.5 * x[i] + coupling + 0.3 * (i as f64)).cos();
            }
        };

        let mut x_picard = vec![0.0_f64; d];
        let rep_picard = anderson_solve(
            &mut x_picard,
            0,
            AndersonOptions::default()
                .with_tol(1e-11)
                .with_max_iterations(400),
            map,
        )
        .unwrap();

        let mut x_aa2 = vec![0.0_f64; d];
        let rep_aa2 = anderson_solve(
            &mut x_aa2,
            5,
            AndersonOptions::default()
                .with_variant(AndersonVariant::TypeII)
                .with_tol(1e-11)
                .with_max_iterations(100),
            map,
        )
        .unwrap();

        let mut x_aa1 = vec![0.0_f64; d];
        let rep_aa1 = anderson_solve(
            &mut x_aa1,
            5,
            AndersonOptions::default()
                .with_variant(AndersonVariant::TypeI)
                .with_tol(1e-11)
                .with_max_iterations(100),
            map,
        )
        .unwrap();

        assert!(rep_picard.converged);
        assert!(rep_aa2.converged);
        assert!(rep_aa1.converged);
        assert!(
            rep_aa2.iterations * 5 < rep_picard.iterations,
            "AA(5) iters {} vs Picard {}",
            rep_aa2.iterations,
            rep_picard.iterations
        );

        for i in 0..d {
            assert!((x_aa2[i] - x_picard[i]).abs() < 1e-9);
            assert!((x_aa1[i] - x_picard[i]).abs() < 1e-9);
        }
    }
}

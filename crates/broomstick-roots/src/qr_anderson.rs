//! Safeguarded Incremental QR-Anderson Acceleration (`QrAndersonAccelerator`)
//! for fixed-point iterations $x_{k+1} = G(x_k)$ with residual $f(x) = G(x) - x$.
//!
//! Maintains an incremental 2-pass Modified Gram–Schmidt QR factorization of
//! $\Delta F_k = Q_k R_k$ with $O(d m)$ Givens-rotation oldest-column downdates
//! whenever the sliding window fills or the triangular factor condition estimate
//! $\kappa_1(R_k) = \|R_k\|_1 \|R_k^{-1}\|_1$ exceeds `max_cond` (default `1e8`).
//! Supports both Type-II (default) and Type-I Anderson acceleration with a
//! safeguarded fallback to plain damped fixed-point iteration on ill-conditioning
//! and **strictly zero warm-loop heap allocations** after construction.
//!
//! Pure `#![no_std]` (`alloc`-backed) with `#![forbid(unsafe_code)]`.

use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};

use crate::Error;
use crate::anderson::{AndersonVariant, FixedPointReport};

/// Periodic Givens-downdate threshold after which `Q` and `R` are refreshed
/// in place via 2-pass Modified Gram–Schmidt to prevent orthogonality drift.
const QR_REFRESH_INTERVAL: usize = 32;

/// Configuration for [`QrAndersonAccelerator`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QrAndersonOptions {
    /// Type-II (default) or Type-I Anderson mixing.
    pub variant: AndersonVariant,
    /// Damping parameter $\beta \in (0, 1]$ (default `1.0`).
    pub beta: f64,
    /// Maximum tolerated triangular factor condition estimate $\kappa_1(R)$
    /// before oldest columns are dropped (default `1e8`).
    pub max_cond: f64,
    /// Optional step-growth safeguard multiplier: if the accelerated step norm
    /// exceeds `safeguard_factor * ||f_k||`, reset history and fall back to a
    /// damped fixed-point step (default `Some(1e4)`).
    pub safeguard_factor: Option<f64>,
}

impl Default for QrAndersonOptions {
    fn default() -> Self {
        Self {
            variant: AndersonVariant::TypeII,
            beta: 1.0,
            max_cond: 1e8,
            safeguard_factor: Some(1e4),
        }
    }
}

impl QrAndersonOptions {
    /// Select Type-I or Type-II Anderson acceleration.
    #[must_use]
    pub const fn with_variant(mut self, variant: AndersonVariant) -> Self {
        self.variant = variant;
        self
    }

    /// Set damping parameter $\beta \in (0, 1]$.
    #[must_use]
    pub const fn with_beta(mut self, beta: f64) -> Self {
        self.beta = beta;
        self
    }

    /// Set condition-number ceiling `max_cond >= 1.0` (default `1e8`).
    #[must_use]
    pub const fn with_max_cond(mut self, max_cond: f64) -> Self {
        self.max_cond = max_cond;
        self
    }

    /// Set optional step-growth safeguard multiplier (`None` disables).
    #[must_use]
    pub const fn with_safeguard_factor(mut self, factor: Option<f64>) -> Self {
        self.safeguard_factor = factor;
        self
    }
}

/// Zero-allocation diagnostics returned for each [`QrAndersonAccelerator`] step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QrAndersonStep {
    /// Euclidean norm $\|f_k\|_2 = \|G(x_k) - x_k\|_2$.
    pub residual_norm: f64,
    /// Number of active history columns retained after QR conditioning checks.
    pub active_depth: usize,
    /// Current 1-norm condition estimate $\kappa_1(R_k)$ (`1.0` when history is empty).
    pub condition_estimate: f64,
    /// `true` if this step fell back to the safeguarded damped fixed-point step.
    pub used_fallback: bool,
}

/// Zero-warm-allocation safeguarded QR-Anderson accelerator (`Type-II` / `Type-I`).
#[derive(Clone, Debug)]
pub struct QrAndersonAccelerator {
    dim: usize,
    depth: usize,
    options: QrAndersonOptions,
    active: usize,
    has_prev: bool,
    downdates_since_refresh: usize,
    last_cond: f64,
    column_drops: usize,
    fallbacks: usize,
    prev_x: Vec<f64>,
    prev_f: Vec<f64>,
    /// Column-major history `delta_x[col * dim .. (col + 1) * dim]`.
    delta_x: Vec<f64>,
    /// Column-major history `delta_f[col * dim .. (col + 1) * dim]`.
    delta_f: Vec<f64>,
    /// Incremental orthonormal factor `Q` (`depth * dim`, column-major).
    q_buf: Vec<f64>,
    /// Incremental upper-triangular factor `R` (`depth * depth`, row-major with stride `depth`).
    r_buf: Vec<f64>,
    /// Pre-allocated scratch for exact `R^{-1}` 1-norm condition estimation (`depth * depth`).
    r_inv_buf: Vec<f64>,
    /// Scratch buffers for triangular/Type-I solves (`depth` / `depth * depth`).
    rhs_buf: Vec<f64>,
    gamma_buf: Vec<f64>,
    gram_buf: Vec<f64>,
    /// Scratch buffer for incoming difference column (`dim`).
    new_dx_buf: Vec<f64>,
    new_df_buf: Vec<f64>,
}

impl QrAndersonAccelerator {
    /// Allocate a reusable QR-Anderson workspace for state dimension `dim` and
    /// history depth `depth` (`depth == 0` performs plain damped fixed-point steps).
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidTolerance`] for `dim == 0` or invalid options
    /// (`beta` outside `(0, 1]`, `max_cond < 1.0`, or non-positive safeguard).
    pub fn new(dim: usize, depth: usize, options: QrAndersonOptions) -> Result<Self, Error> {
        if dim == 0
            || !options.beta.is_finite()
            || options.beta <= 0.0
            || options.beta > 1.0
            || !options.max_cond.is_finite()
            || options.max_cond < 1.0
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
            downdates_since_refresh: 0,
            last_cond: 1.0,
            column_drops: 0,
            fallbacks: 0,
            prev_x: vec![0.0_f64; dim],
            prev_f: vec![0.0_f64; dim],
            delta_x: vec![0.0_f64; depth * dim],
            delta_f: vec![0.0_f64; depth * dim],
            q_buf: vec![0.0_f64; depth * dim],
            r_buf: vec![0.0_f64; depth * depth],
            r_inv_buf: vec![0.0_f64; depth * depth],
            rhs_buf: vec![0.0_f64; depth],
            gamma_buf: vec![0.0_f64; depth],
            gram_buf: vec![0.0_f64; depth * depth],
            new_dx_buf: vec![0.0_f64; dim],
            new_df_buf: vec![0.0_f64; dim],
        })
    }

    /// State dimension.
    #[inline]
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Maximum history depth `m`.
    #[inline]
    #[must_use]
    pub const fn depth(&self) -> usize {
        self.depth
    }

    /// Active column count currently maintained in the QR factor (`<= depth`).
    #[inline]
    #[must_use]
    pub const fn active_depth(&self) -> usize {
        self.active
    }

    /// Latest triangular factor 1-norm condition estimate $\kappa_1(R)$.
    #[inline]
    #[must_use]
    pub const fn condition_estimate(&self) -> f64 {
        self.last_cond
    }

    /// Total oldest-column drops triggered by ill-conditioning or near-collinearity.
    #[inline]
    #[must_use]
    pub const fn column_drops(&self) -> usize {
        self.column_drops
    }

    /// Total safeguarded fallbacks to plain damped fixed-point stepping.
    #[inline]
    #[must_use]
    pub const fn fallbacks(&self) -> usize {
        self.fallbacks
    }

    /// Clear history and QR state without releasing pre-allocated memory.
    pub fn reset(&mut self) {
        self.active = 0;
        self.has_prev = false;
        self.downdates_since_refresh = 0;
        self.last_cond = 1.0;
    }

    /// Drop the oldest column (column 0) from `delta_x`, `delta_f`, `Q`, and `R`
    /// in $O(d m)$ via plane Givens rotations with zero heap allocations.
    fn drop_oldest_qr(&mut self) {
        let k = self.active;

        if k == 0 {
            return;
        }

        if k == 1 {
            self.active = 0;
            self.downdates_since_refresh = 0;
            self.last_cond = 1.0;
            return;
        }

        let d = self.dim;
        let cap = self.depth;
        let new_k = k - 1;

        // Shift stored difference columns left by 1.
        for c in 0..new_k {
            let dst = c * d;
            let src = (c + 1) * d;

            for i in 0..d {
                self.delta_x[dst + i] = self.delta_x[src + i];
                self.delta_f[dst + i] = self.delta_f[src + i];
            }
        }

        // Shift columns of R left by 1 to form k × (k - 1) upper Hessenberg matrix.
        for r in 0..k {
            for c in 0..new_k {
                self.r_buf[r * cap + c] = self.r_buf[r * cap + (c + 1)];
            }

            self.r_buf[r * cap + new_k] = 0.0;
        }

        // Chase subdiagonal entries r[i + 1, i] to zero via Givens rotations.
        for i in 0..new_k {
            let a = self.r_buf[i * cap + i];
            let b = self.r_buf[(i + 1) * cap + i];
            let rho = a.hypot(b);

            if rho == 0.0 {
                self.r_buf[(i + 1) * cap + i] = 0.0;
                continue;
            }

            let c = a / rho;
            let s = b / rho;

            self.r_buf[i * cap + i] = rho;
            self.r_buf[(i + 1) * cap + i] = 0.0;

            for j in (i + 1)..new_k {
                let ri = self.r_buf[i * cap + j];
                let ri1 = self.r_buf[(i + 1) * cap + j];
                self.r_buf[i * cap + j] = c * ri + s * ri1;
                self.r_buf[(i + 1) * cap + j] = -s * ri + c * ri1;
            }

            let q_off0 = i * d;
            let q_off1 = (i + 1) * d;

            for row in 0..d {
                let q0 = self.q_buf[q_off0 + row];
                let q1 = self.q_buf[q_off1 + row];
                self.q_buf[q_off0 + row] = c * q0 + s * q1;
                self.q_buf[q_off1 + row] = -s * q0 + c * q1;
            }
        }

        self.active = new_k;
        self.downdates_since_refresh += 1;

        if self.downdates_since_refresh >= QR_REFRESH_INTERVAL {
            self.refresh_qr_in_place();
        }
    }

    /// Re-orthogonalize all active columns of `delta_f` in place via 2-pass
    /// Modified Gram–Schmidt (zero heap allocations).
    fn refresh_qr_in_place(&mut self) {
        let m = self.active;
        let d = self.dim;
        let cap = self.depth;

        self.downdates_since_refresh = 0;

        for r in 0..m {
            for c in 0..m {
                self.r_buf[r * cap + c] = 0.0;
            }
        }

        for j in 0..m {
            let col_off = j * d;

            for i in 0..d {
                self.q_buf[col_off + i] = self.delta_f[col_off + i];
            }

            for _pass in 0..2 {
                for k in 0..j {
                    let k_off = k * d;
                    let mut dot = 0.0_f64;

                    for i in 0..d {
                        dot += self.q_buf[k_off + i] * self.q_buf[col_off + i];
                    }

                    self.r_buf[k * cap + j] += dot;

                    for i in 0..d {
                        self.q_buf[col_off + i] -= dot * self.q_buf[k_off + i];
                    }
                }
            }

            let mut sq = 0.0_f64;

            for i in 0..d {
                let v = self.q_buf[col_off + i];
                sq += v * v;
            }

            let norm = sq.sqrt();
            self.r_buf[j * cap + j] = norm;

            if norm.is_finite() && norm > 1e-300 {
                let inv = 1.0 / norm;

                for i in 0..d {
                    self.q_buf[col_off + i] *= inv;
                }
            } else {
                for i in 0..d {
                    self.q_buf[col_off + i] = 0.0;
                }
            }
        }
    }

    /// Incrementally append `(new_dx_buf, new_df_buf)` to the current QR factor
    /// using 2-pass Modified Gram–Schmidt. Returns `true` if the appended column
    /// has a numerically valid orthogonal component (`R_{kk} > 1e-14 * ||df||`).
    fn try_append_qr(&mut self, orig_df_norm: f64) -> bool {
        let j = self.active;
        let d = self.dim;
        let cap = self.depth;
        let col_off = j * d;

        for i in 0..d {
            self.q_buf[col_off + i] = self.new_df_buf[i];
        }

        for r in 0..=j {
            self.r_buf[r * cap + j] = 0.0;
        }

        for _pass in 0..2 {
            for k in 0..j {
                let k_off = k * d;
                let mut dot = 0.0_f64;

                for i in 0..d {
                    dot += self.q_buf[k_off + i] * self.q_buf[col_off + i];
                }

                self.r_buf[k * cap + j] += dot;

                for i in 0..d {
                    self.q_buf[col_off + i] -= dot * self.q_buf[k_off + i];
                }
            }
        }

        let mut sq = 0.0_f64;

        for i in 0..d {
            let v = self.q_buf[col_off + i];
            sq += v * v;
        }

        let norm = sq.sqrt();

        if !norm.is_finite() || norm <= 1e-300 || norm <= 1e-14 * orig_df_norm {
            return false;
        }

        self.r_buf[j * cap + j] = norm;
        let inv = 1.0 / norm;

        for i in 0..d {
            self.q_buf[col_off + i] *= inv;
            self.delta_x[col_off + i] = self.new_dx_buf[i];
            self.delta_f[col_off + i] = self.new_df_buf[i];
        }

        self.active = j + 1;
        true
    }

    /// Exact 1-norm condition number $\kappa_1(R) = \|R\|_1 \|R^{-1}\|_1$ of the
    /// active upper-triangular factor `R` using `r_inv_buf` (zero allocations).
    fn estimate_r_cond1(&mut self) -> f64 {
        let m = self.active;
        let cap = self.depth;

        if m == 0 {
            return 1.0;
        }

        let mut norm1_r = 0.0_f64;

        for j in 0..m {
            let diag = self.r_buf[j * cap + j].abs();

            if !diag.is_finite() || diag <= 1e-300 {
                return f64::INFINITY;
            }

            let mut col_sum = 0.0_f64;

            for i in 0..=j {
                col_sum += self.r_buf[i * cap + j].abs();
            }

            norm1_r = norm1_r.max(col_sum);
        }

        // Compute upper-triangular inverse R^{-1} column by column into r_inv_buf.
        let mut norm1_inv = 0.0_f64;

        for j in 0..m {
            let inv_diag = 1.0 / self.r_buf[j * cap + j];

            if !inv_diag.is_finite() {
                return f64::INFINITY;
            }

            self.r_inv_buf[j * cap + j] = inv_diag;
            let mut col_sum = inv_diag.abs();

            for i in (0..j).rev() {
                let mut sum = 0.0_f64;

                for l in (i + 1)..=j {
                    sum += self.r_buf[i * cap + l] * self.r_inv_buf[l * cap + j];
                }

                let val = -sum / self.r_buf[i * cap + i];

                if !val.is_finite() {
                    return f64::INFINITY;
                }

                self.r_inv_buf[i * cap + j] = val;
                col_sum += val.abs();
            }

            norm1_inv = norm1_inv.max(col_sum);
        }

        let cond = norm1_r * norm1_inv;

        if cond.is_finite() {
            cond
        } else {
            f64::INFINITY
        }
    }

    /// Solve Type-II least squares `R * gamma = Q^T * f` in place.
    fn solve_type2(&mut self, f: &[f64]) -> bool {
        let m = self.active;
        let d = self.dim;
        let cap = self.depth;

        for k in 0..m {
            let k_off = k * d;
            let mut dot = 0.0_f64;

            for (i, &fi) in f.iter().enumerate() {
                dot += self.q_buf[k_off + i] * fi;
            }

            self.rhs_buf[k] = dot;
        }

        for k in (0..m).rev() {
            let diag = self.r_buf[k * cap + k];

            if !diag.is_finite() || diag.abs() <= 1e-300 {
                return false;
            }

            let mut sum = self.rhs_buf[k];

            for j in (k + 1)..m {
                sum -= self.r_buf[k * cap + j] * self.gamma_buf[j];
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
    /// with row/column normalization and partial-pivoting LU in pre-allocated buffers.
    fn solve_type1(&mut self, f: &[f64]) -> bool {
        let m = self.active;
        let d = self.dim;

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

    /// Advance one fixed-point acceleration step given current iterate `x` and
    /// map evaluation `g = G(x)` (residual `f = g - x`), writing the next
    /// iterate into `next_x` with **zero heap allocations**.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidBounds`] on slice length mismatch or
    /// [`Error::NonFinite`] if `x` or `g` contains non-finite values.
    pub fn step_into(
        &mut self,
        x: &[f64],
        g: &[f64],
        next_x: &mut [f64],
    ) -> Result<QrAndersonStep, Error> {
        let d = self.dim;

        if x.len() != d || g.len() != d || next_x.len() != d {
            return Err(Error::InvalidBounds);
        }

        if !x.iter().all(|v| v.is_finite()) || !g.iter().all(|v| v.is_finite()) {
            return Err(Error::NonFinite);
        }

        // Compute f_k = g_k - x_k into next_x temporarily (zero allocation).
        for i in 0..d {
            next_x[i] = g[i] - x[i];
        }

        self.step_from_residual_in_next_x(x, next_x)
    }

    /// Advance one fixed-point acceleration step given current iterate `x` and
    /// residual `f = G(x) - x`, writing the next iterate into `next_x` with
    /// **zero heap allocations**.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidBounds`] on slice length mismatch or
    /// [`Error::NonFinite`] if `x` or `f` contains non-finite values.
    pub fn step_residual_into(
        &mut self,
        x: &[f64],
        f: &[f64],
        next_x: &mut [f64],
    ) -> Result<QrAndersonStep, Error> {
        let d = self.dim;

        if x.len() != d || f.len() != d || next_x.len() != d {
            return Err(Error::InvalidBounds);
        }

        if !x.iter().all(|v| v.is_finite()) || !f.iter().all(|v| v.is_finite()) {
            return Err(Error::NonFinite);
        }

        next_x.copy_from_slice(f);
        self.step_from_residual_in_next_x(x, next_x)
    }

    fn step_from_residual_in_next_x(
        &mut self,
        x: &[f64],
        next_x: &mut [f64],
    ) -> Result<QrAndersonStep, Error> {
        let d = self.dim;
        let beta = self.options.beta;

        let mut f_norm_sq = 0.0_f64;

        for &fi in next_x.iter() {
            f_norm_sq += fi * fi;
        }

        let f_norm = f_norm_sq.sqrt();

        if !f_norm.is_finite() {
            return Err(Error::NonFinite);
        }

        // Update incremental QR with the newest difference pair (dx, df).
        let mut degenerate_update = false;

        if self.has_prev && self.depth > 0 {
            let mut df_sq = 0.0_f64;

            for i in 0..d {
                let dx = x[i] - self.prev_x[i];
                let df = next_x[i] - self.prev_f[i];
                self.new_dx_buf[i] = dx;
                self.new_df_buf[i] = df;
                df_sq += df * df;
            }

            let df_norm = df_sq.sqrt();

            if !df_norm.is_finite() || df_norm <= 1e-300 {
                degenerate_update = true;
            } else {
                // Routine sliding-window trim if already at capacity.
                if self.active == self.depth {
                    self.drop_oldest_qr();
                }

                // Append newest column; if nearly collinear with existing span,
                // drop oldest columns via Givens downdates until independent.
                let mut appended = self.try_append_qr(df_norm);

                while !appended && self.active > 0 {
                    self.drop_oldest_qr();
                    self.column_drops += 1;
                    appended = self.try_append_qr(df_norm);
                }

                if !appended {
                    degenerate_update = true;
                }
            }
        }

        // Save current iterate & residual for the next call.
        self.prev_x.copy_from_slice(x);
        self.prev_f.copy_from_slice(next_x);
        self.has_prev = true;

        // Enforce triangular condition ceiling kappa_1(R) <= max_cond.
        let mut cond = self.estimate_r_cond1();

        while self.active > 0 && cond > self.options.max_cond {
            self.drop_oldest_qr();
            self.column_drops += 1;
            cond = self.estimate_r_cond1();
        }

        self.last_cond = cond;

        // Fallback to plain damped fixed-point step if history is empty or degenerate.
        if self.active == 0 || degenerate_update {
            let used_fallback = degenerate_update || (self.depth > 0 && self.column_drops > 0);

            if degenerate_update {
                self.fallbacks += 1;
            }

            for i in 0..d {
                next_x[i] = x[i] + beta * self.prev_f[i];
            }

            return Ok(QrAndersonStep {
                residual_norm: f_norm,
                active_depth: self.active,
                condition_estimate: self.last_cond,
                used_fallback,
            });
        }

        // Solve mixing coefficients gamma for Type-II (default) or Type-I.
        let solved = match self.options.variant {
            AndersonVariant::TypeII => self.solve_type2(next_x),
            AndersonVariant::TypeI => {
                let mut ok = false;

                while self.active > 0 {
                    if self.solve_type1(next_x) {
                        ok = true;
                        break;
                    }

                    self.drop_oldest_qr();
                    self.column_drops += 1;
                    self.last_cond = self.estimate_r_cond1();
                }

                ok
            }
        };

        if !solved {
            self.fallbacks += 1;

            for i in 0..d {
                next_x[i] = x[i] + beta * self.prev_f[i];
            }

            return Ok(QrAndersonStep {
                residual_norm: f_norm,
                active_depth: self.active,
                condition_estimate: self.last_cond,
                used_fallback: true,
            });
        }

        // Assemble x_{k+1} = x_k + beta * f_k - sum_j gamma_j * (dx_j + beta * df_j).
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
        let bad_step = !step_norm.is_finite()
            || self
                .options
                .safeguard_factor
                .is_some_and(|sf| f_norm > 0.0 && step_norm > sf * f_norm);

        if bad_step {
            self.fallbacks += 1;
            self.active = 0;
            self.downdates_since_refresh = 0;
            self.last_cond = 1.0;

            for i in 0..d {
                next_x[i] = x[i] + beta * self.prev_f[i];
            }

            return Ok(QrAndersonStep {
                residual_norm: f_norm,
                active_depth: 0,
                condition_estimate: 1.0,
                used_fallback: true,
            });
        }

        Ok(QrAndersonStep {
            residual_norm: f_norm,
            active_depth: self.active,
            condition_estimate: self.last_cond,
            used_fallback: false,
        })
    }
}

/// Solve a fixed-point problem $x = G(x)$ in place using [`QrAndersonAccelerator`].
///
/// # Errors
///
/// Returns [`Error::InvalidTolerance`] on invalid dimensions/options/tolerances,
/// or [`Error::NonFinite`] if `x` or the callback produces non-finite values.
pub fn qr_anderson_solve(
    x: &mut [f64],
    depth: usize,
    options: QrAndersonOptions,
    tol: f64,
    max_iterations: usize,
    mut fixed_point_map: impl FnMut(&[f64], &mut [f64]),
) -> Result<FixedPointReport, Error> {
    if !tol.is_finite() || tol < 0.0 {
        return Err(Error::InvalidTolerance);
    }

    let d = x.len();
    let mut acc = QrAndersonAccelerator::new(d, depth, options)?;
    let mut g = vec![0.0_f64; d];
    let mut next_x = vec![0.0_f64; d];
    let mut res_norm = f64::INFINITY;

    for iter in 1..=max_iterations {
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

        if res_norm <= tol {
            x.copy_from_slice(&g);

            return Ok(FixedPointReport {
                residual_norm: res_norm,
                iterations: iter,
                restarts: acc.fallbacks(),
                converged: true,
            });
        }

        acc.step_into(x, &g, &mut next_x)?;
        x.copy_from_slice(&next_x);
    }

    Ok(FixedPointReport {
        residual_norm: res_norm,
        iterations: max_iterations,
        restarts: acc.fallbacks(),
        converged: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qr_anderson_accelerates_stiff_contractive_map_over_2x_faster_than_picard() {
        // Stiff coupled contractive fixed-point map (spectral radius ~ 0.96, 12D).
        let d = 12_usize;
        let map = |x: &[f64], out: &mut [f64]| {
            for i in 0..d {
                let left = x[(i + d - 1) % d];
                let right = x[(i + 1) % d];
                let nl = (0.4 * x[i] + 0.25 * right - 0.15 * left + 0.2 * (i as f64)).tanh();
                out[i] = 0.96 * x[i] + 0.04 * nl;
            }
        };

        let mut x_picard = vec![0.5_f64; d];
        let rep_picard = qr_anderson_solve(
            &mut x_picard,
            0,
            QrAndersonOptions::default(),
            1e-11,
            800,
            map,
        )
        .unwrap();

        let mut x_type2 = vec![0.5_f64; d];
        let rep_type2 = qr_anderson_solve(
            &mut x_type2,
            6,
            QrAndersonOptions::default()
                .with_variant(AndersonVariant::TypeII)
                .with_max_cond(1e8),
            1e-11,
            200,
            map,
        )
        .unwrap();

        let mut x_type1 = vec![0.5_f64; d];
        let rep_type1 = qr_anderson_solve(
            &mut x_type1,
            6,
            QrAndersonOptions::default()
                .with_variant(AndersonVariant::TypeI)
                .with_max_cond(1e8),
            1e-11,
            200,
            map,
        )
        .unwrap();

        assert!(rep_picard.converged);
        assert!(rep_type2.converged);
        assert!(rep_type1.converged);
        assert!(
            rep_type2.iterations * 2 <= rep_picard.iterations,
            "Type-II QR-AA ({}) should be >= 2x faster than Picard ({})",
            rep_type2.iterations,
            rep_picard.iterations
        );
        assert!(
            rep_type1.iterations * 2 <= rep_picard.iterations,
            "Type-I QR-AA ({}) should be >= 2x faster than Picard ({})",
            rep_type1.iterations,
            rep_picard.iterations
        );

        for i in 0..d {
            assert!((x_type2[i] - x_picard[i]).abs() < 1e-9);
            assert!((x_type1[i] - x_picard[i]).abs() < 1e-9);
        }
    }

    #[test]
    fn qr_anderson_survives_near_collinear_history_via_qr_column_drop() {
        let mut acc = QrAndersonAccelerator::new(
            4,
            4,
            QrAndersonOptions::default()
                .with_beta(0.8)
                .with_max_cond(1e6),
        )
        .unwrap();

        let mut next_x = [0.0_f64; 4];

        // Feed near-collinear residual updates along [1, 0, 0, 0] with 1e-10 perturbation.
        let xs = [
            [0.0_f64, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [2.0, 1e-10, 0.0, 0.0],
            [3.0, 2e-10, 1e-11, 0.0],
            [4.0, 3e-10, 2e-11, 1e-12],
        ];
        let fs = [
            [1.0_f64, 0.0, 0.0, 0.0],
            [0.5, 1e-11, 0.0, 0.0],
            [0.0, 2e-11, 0.0, 0.0],
            [-0.5, 3e-11, 1e-12, 0.0],
            [-1.0, 4e-11, 2e-12, 0.0],
        ];

        for (x, f) in xs.iter().zip(fs.iter()) {
            let step = acc.step_residual_into(x, f, &mut next_x).unwrap();

            assert!(next_x.iter().all(|v| v.is_finite()));
            assert!(step.condition_estimate <= 1e6 + 1e-6);
        }

        assert!(
            acc.column_drops() > 0,
            "expected QR column drops on near-collinear history"
        );
    }
}

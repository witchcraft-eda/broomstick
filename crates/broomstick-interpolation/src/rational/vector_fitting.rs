//! Gustavsen & Semlyen's Relaxed Vector Fitting (`VF3`, IEEE TPWRD 1999/2006)
//! with Deschrijver et al. (2008) QR column-compressed multi-port pole
//! relocation.
//!
//! Fits scalar or multi-port ($S$-vector) frequency responses $H_m(j\omega_k)$
//! with a shared real/complex-conjugate pole set $\{p_1, \dots, p_N\}$:
//! $$H_m(s) = \sum_{n=1}^{N} \frac{c_{m,n}}{s - p_n} + d_m + s\,e_m,$$
//! maintaining strictly real-valued least-squares systems, automatic
//! left-half-plane pole-flip stability enforcement ($\operatorname{Re}(p_n) < 0$),
//! deterministic frequency-span pole initialization, real state-space export
//! $(A, B, C, D, E)$, and a reusable [`VectorFittingWorkspace`] with **zero
//! warm-iteration heap allocations** during pole-relocation sweeps.
//!
//! Pure `#![no_std]` (`alloc`-backed) with `#![forbid(unsafe_code)]`.

use alloc::vec;
use alloc::vec::Vec;

use broomstick_complex::Complex64;
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Arithmetic as _, Elementary as _, Float as _};

use crate::Error;

use super::real_eig::real_eigenvalues_in_place;

/// Stability floor in normalized frequency units ($\max_k |\omega_k| = 1$).
const NORM_STABILITY_FLOOR: f64 = 1e-12;

/// Deterministic pole-initialization strategy across the frequency band.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum PoleInit {
    /// Automatically select logarithmic complex-conjugate pairs when
    /// $\omega_{\max} / \omega_{\min} > 100$ (with $\omega_{\min} > 0$), or
    /// linearly spaced weakly damped complex-conjugate pairs otherwise.
    Auto,
    /// Linearly spaced weakly damped complex-conjugate pairs $p = -0.01\beta \pm j\beta$
    /// (plus one negative real pole when `order` is odd).
    LinearComplex,
    /// Logarithmically spaced weakly damped complex-conjugate pairs
    /// (plus one negative real pole when `order` is odd).
    LogComplex,
    /// Logarithmically spaced negative real poles across the frequency band.
    RealLog,
}

/// Configuration for Relaxed Vector Fitting ([`VectorFitting`]).
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct VectorFittingOptions {
    /// Number of shared poles $N \ge 1$ (default `4`).
    pub order: usize,
    /// Maximum pole-relocation iterations (default `15`).
    pub max_iters: usize,
    /// Target relative pole-shift convergence tolerance for early termination
    /// during relocation sweeps (default `1e-10`).
    pub pole_tol: f64,
    /// Flip right-half-plane poles into the strict open left half-plane
    /// ($\operatorname{Re}(p_i) < 0$; default `true`).
    pub enforce_stability: bool,
    /// Include the real asymptotic direct-feedthrough term $d_m$ (default `true`).
    pub include_d: bool,
    /// Include the real proportional term $s\,e_m$ (default `false`).
    pub include_e: bool,
    /// Initial pole distribution policy (default [`PoleInit::Auto`]).
    pub pole_init: PoleInit,
}

impl Default for VectorFittingOptions {
    fn default() -> Self {
        Self {
            order: 4,
            max_iters: 15,
            pole_tol: 1e-10,
            enforce_stability: true,
            include_d: true,
            include_e: false,
            pole_init: PoleInit::Auto,
        }
    }
}

impl VectorFittingOptions {
    /// Set the number of shared poles $N \ge 1$.
    #[must_use]
    pub const fn with_order(mut self, order: usize) -> Self {
        self.order = order;
        self
    }

    /// Set the maximum pole-relocation sweep count.
    #[must_use]
    pub const fn with_max_iters(mut self, max_iters: usize) -> Self {
        self.max_iters = max_iters;
        self
    }

    /// Set the relative pole-change tolerance for early sweep termination.
    #[must_use]
    pub const fn with_pole_tol(mut self, pole_tol: f64) -> Self {
        self.pole_tol = pole_tol;
        self
    }

    /// Enable or disable LHP pole-flip stability enforcement ($\operatorname{Re}(p_i) < 0$).
    #[must_use]
    pub const fn with_enforce_stability(mut self, enforce: bool) -> Self {
        self.enforce_stability = enforce;
        self
    }

    /// Include or omit the asymptotic constant term $d$.
    #[must_use]
    pub const fn with_d(mut self, include_d: bool) -> Self {
        self.include_d = include_d;
        self
    }

    /// Include or omit the proportional term $s\,e$.
    #[must_use]
    pub const fn with_e(mut self, include_e: bool) -> Self {
        self.include_e = include_e;
        self
    }

    /// Select the deterministic initial pole distribution.
    #[must_use]
    pub const fn with_pole_init(mut self, pole_init: PoleInit) -> Self {
        self.pole_init = pole_init;
        self
    }

    fn validate(&self) -> Result<(), Error> {
        if self.order == 0 || !self.pole_tol.is_finite() || self.pole_tol < 0.0 {
            return Err(Error::Shape);
        }

        Ok(())
    }
}

/// Real-valued SIMO state-space realization corresponding to a [`VectorFitting`]
/// macromodel:
/// $$H(s) = C (s I - A)^{-1} B + D + s E,$$
/// where $A \in \mathbb{R}^{N \times N}$ is block-diagonal ($1 \times 1$ real
/// pole blocks and $2 \times 2$ complex-conjugate blocks
/// $\bigl[\begin{smallmatrix} a & b \\ -b & a \end{smallmatrix}\bigr]$),
/// $B \in \mathbb{R}^{N \times 1}$, $C \in \mathbb{R}^{N_p \times N}$, and
/// $D, E \in \mathbb{R}^{N_p \times 1}$.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StateSpaceModel {
    /// State order $N$ (number of poles).
    pub order: usize,
    /// Number of fitted scalar response channels $N_p$.
    pub num_ports: usize,
    /// Row-major $N \times N$ real state matrix $A$.
    pub a: Vec<f64>,
    /// Length-$N$ real input coupling vector $B$.
    pub b: Vec<f64>,
    /// Row-major $N_p \times N$ real output matrix $C$.
    pub c: Vec<f64>,
    /// Length-$N_p$ real direct feedthrough vector $D$.
    pub d: Vec<f64>,
    /// Length-$N_p$ real proportional vector $E$.
    pub e: Vec<f64>,
}

impl StateSpaceModel {
    /// Evaluate $H(s) = C (s I - A)^{-1} B + D + s E$ into `out` (`len == num_ports`).
    ///
    /// Exploits the block-diagonal structure of $A$ ($1 \times 1$ and $2 \times 2$
    /// blocks) directly in $O(N \cdot N_p)$ time.
    ///
    /// # Errors
    ///
    /// Rejects buffer length mismatch, non-finite `s`, or evaluation right on a pole.
    pub fn eval_into(&self, s: Complex64, out: &mut [Complex64]) -> Result<(), Error> {
        if out.len() != self.num_ports {
            return Err(Error::SampleCount {
                expected: self.num_ports,
                actual: out.len(),
            });
        }

        if !s.is_finite() {
            return Err(Error::NonFinite);
        }

        let n = self.order;

        for m in 0..self.num_ports {
            out[m] = Complex64::new(self.d[m] + s.re * self.e[m], s.im * self.e[m]);
        }

        let mut i = 0_usize;

        while i < n {
            let is_pair = i + 1 < n && self.a[i * n + (i + 1)] != 0.0;

            if is_pair {
                let re = self.a[i * n + i];
                let im = self.a[i * n + (i + 1)];
                let b0 = self.b[i];
                let b1 = self.b[i + 1];

                // Solve [[s - re, -im], [im, s - re]] * [x0; x1] = [b0; b1].
                let sm = Complex64::new(s.re - re, s.im);
                let det = sm * sm + Complex64::new(im * im, 0.0);

                if det.re == 0.0 && det.im == 0.0 {
                    return Err(Error::NonFinite);
                }

                let x0 = (sm * Complex64::from_real(b0) + Complex64::from_real(im * b1)) / det;
                let x1 = (sm * Complex64::from_real(b1) - Complex64::from_real(im * b0)) / det;

                for (m, slot) in out.iter_mut().enumerate() {
                    let c0 = self.c[m * n + i];
                    let c1 = self.c[m * n + (i + 1)];
                    *slot += Complex64::from_real(c0) * x0 + Complex64::from_real(c1) * x1;
                }

                i += 2;
            } else {
                let p = self.a[i * n + i];
                let denom = Complex64::new(s.re - p, s.im);

                if denom.re == 0.0 && denom.im == 0.0 {
                    return Err(Error::NonFinite);
                }

                let x = Complex64::from_real(self.b[i]) / denom;

                for (m, slot) in out.iter_mut().enumerate() {
                    *slot += Complex64::from_real(self.c[m * n + i]) * x;
                }

                i += 1;
            }
        }

        if out.iter().any(|c| !c.is_finite()) {
            return Err(Error::NonFinite);
        }

        Ok(())
    }
}

/// Internal real / complex-conjugate pole representation.
#[derive(Clone, Copy, Debug)]
enum PoleSlot {
    Real(f64),
    /// Conjugate pair `re ± j * im` with strictly positive `im > 0.0`.
    Pair {
        re: f64,
        im: f64,
    },
}

/// Reusable pre-allocated workspace for [`VectorFitting`], guaranteeing
/// **zero warm-iteration heap allocations** during all pole-relocation sweeps
/// and zero-allocation warm refits via [`VectorFitting::fit_into`].
#[derive(Clone, Debug)]
pub struct VectorFittingWorkspace {
    max_freq: usize,
    max_order: usize,
    /// Shared basis matrix `A0` (`2 * max_freq × (max_order + 2)`), overwritten by Householder QR.
    a0_mat: Vec<f64>,
    a0_taus: Vec<f64>,
    a0_scales: Vec<f64>,
    /// Per-port block `B_m` (`2 * max_freq × (max_order + 1)`), overwritten by Q0^T B_m and R22.
    bm_mat: Vec<f64>,
    /// Folding accumulator `[R_acc; R22]` (`2 * (max_order + 1) × (max_order + 1)`).
    r_acc: Vec<f64>,
    /// Relaxed sigma least-squares scratch (`(max_order + 2) × (max_order + 1)`).
    sigma_mat: Vec<f64>,
    sigma_rhs: Vec<f64>,
    sigma_scales: Vec<f64>,
    sigma_sol: Vec<f64>,
    rel_row: Vec<f64>,
    /// Real pole-update matrix `H_pole = A - b c^T / d_tilde` (`max_order × max_order`).
    h_pole: Vec<f64>,
    /// Eigenvalue and Householder scratch (`max_order` / `2 * max_freq`).
    v_house: Vec<f64>,
    eig_re: Vec<f64>,
    eig_im: Vec<f64>,
    /// Final per-port residue solve scratch.
    y_rhs: Vec<f64>,
    x_res: Vec<f64>,
    /// Pole slot buffers (fixed capacity `max_order`, never reallocated).
    poles_cur: Vec<PoleSlot>,
    poles_next: Vec<PoleSlot>,
}

impl VectorFittingWorkspace {
    /// Pre-allocate a reusable workspace supporting up to `max_freq` frequency
    /// samples and up to `max_order` poles across any number of ports.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Shape`] if `max_freq == 0` or `max_order == 0`.
    pub fn new(max_freq: usize, max_order: usize) -> Result<Self, Error> {
        if max_freq == 0 || max_order == 0 {
            return Err(Error::Shape);
        }

        let max_rows = max_freq.checked_mul(2).ok_or(Error::Shape)?;
        let max_m1 = max_order.checked_add(2).ok_or(Error::Shape)?;
        let max_m2 = max_order.checked_add(1).ok_or(Error::Shape)?;

        let a0_len = max_rows.checked_mul(max_m1).ok_or(Error::Shape)?;
        let bm_len = max_rows.checked_mul(max_m2).ok_or(Error::Shape)?;
        let r_acc_len = max_m2
            .checked_mul(2)
            .and_then(|r| r.checked_mul(max_m2))
            .ok_or(Error::Shape)?;
        let sigma_len = max_m2
            .checked_add(1)
            .and_then(|r| r.checked_mul(max_m2))
            .ok_or(Error::Shape)?;
        let h_len = max_order.checked_mul(max_order).ok_or(Error::Shape)?;

        Ok(Self {
            max_freq,
            max_order,
            a0_mat: vec![0.0_f64; a0_len],
            a0_taus: vec![0.0_f64; max_m1],
            a0_scales: vec![0.0_f64; max_m1],
            bm_mat: vec![0.0_f64; bm_len],
            r_acc: vec![0.0_f64; r_acc_len],
            sigma_mat: vec![0.0_f64; sigma_len],
            sigma_rhs: vec![0.0_f64; max_m2 + 1],
            sigma_scales: vec![0.0_f64; max_m2],
            sigma_sol: vec![0.0_f64; max_m2],
            rel_row: vec![0.0_f64; max_m2],
            h_pole: vec![0.0_f64; h_len],
            v_house: vec![0.0_f64; max_rows.max(max_order)],
            eig_re: vec![0.0_f64; max_order],
            eig_im: vec![0.0_f64; max_order],
            y_rhs: vec![0.0_f64; max_rows],
            x_res: vec![0.0_f64; max_m1],
            poles_cur: Vec::with_capacity(max_order),
            poles_next: Vec::with_capacity(max_order),
        })
    }

    /// Maximum frequency sample count supported without reallocation.
    #[inline]
    #[must_use]
    pub const fn max_freq(&self) -> usize {
        self.max_freq
    }

    /// Maximum pole order supported without reallocation.
    #[inline]
    #[must_use]
    pub const fn max_order(&self) -> usize {
        self.max_order
    }
}

/// Fitted Relaxed Vector Fitting (`VF3`) shared-pole rational macromodel for
/// scalar or multi-port ($S$-vector) frequency responses:
/// $$H_m(s) = \sum_{n=1}^{N} \frac{c_{m,n}}{s - p_n} + d_m + s\,e_m.$$
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct VectorFitting {
    order: usize,
    num_ports: usize,
    poles: Vec<Complex64>,
    /// Per-port residues indexed `residues[port][pole]`.
    residues: Vec<Vec<Complex64>>,
    d: Vec<f64>,
    e: Vec<f64>,
    max_rel_error: f64,
    rms_rel_error: f64,
    iterations: usize,
}

impl VectorFitting {
    /// Allocate an empty model shell with pre-allocated capacity for
    /// `(num_ports, order)` for strictly zero-allocation warm refits via
    /// [`Self::fit_into`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::Shape`] if `num_ports == 0` or `order == 0`.
    pub fn with_capacity(num_ports: usize, order: usize) -> Result<Self, Error> {
        if num_ports == 0 || order == 0 {
            return Err(Error::Shape);
        }

        let mut residues = Vec::with_capacity(num_ports);

        for _ in 0..num_ports {
            residues.push(Vec::with_capacity(order));
        }

        Ok(Self {
            order,
            num_ports,
            poles: Vec::with_capacity(order),
            residues,
            d: Vec::with_capacity(num_ports),
            e: Vec::with_capacity(num_ports),
            max_rel_error: 0.0,
            rms_rel_error: 0.0,
            iterations: 0,
        })
    }

    /// Fit a multi-port ($S$-vector) frequency response `responses[port][freq]`
    /// sampled at angular frequencies `omegas` ($s_k = j\omega_k$).
    ///
    /// # Errors
    ///
    /// Rejects invalid options, empty/mismatched slices, non-finite inputs, or
    /// underdetermined frequency grids.
    pub fn fit(
        omegas: &[f64],
        responses: &[&[Complex64]],
        options: VectorFittingOptions,
    ) -> Result<Self, Error> {
        options.validate()?;

        let mut ws = VectorFittingWorkspace::new(omegas.len(), options.order)?;
        Self::fit_with_workspace(omegas, responses, options, &mut ws)
    }

    /// Convenience wrapper fitting a single scalar frequency response `response`
    /// sampled at angular frequencies `omegas` ($s_k = j\omega_k$).
    ///
    /// # Errors
    ///
    /// Rejects invalid options, empty/mismatched slices, non-finite inputs, or
    /// underdetermined frequency grids.
    pub fn fit_scalar(
        omegas: &[f64],
        response: &[Complex64],
        options: VectorFittingOptions,
    ) -> Result<Self, Error> {
        let slices = [response];
        Self::fit(omegas, &slices, options)
    }

    /// Fit a multi-port frequency response using a pre-allocated
    /// [`VectorFittingWorkspace`], performing **zero heap allocations** during
    /// all pole-relocation sweeps.
    ///
    /// # Errors
    ///
    /// Rejects invalid options, workspace capacity overflow, empty/mismatched
    /// slices, non-finite inputs, or underdetermined frequency grids.
    pub fn fit_with_workspace(
        omegas: &[f64],
        responses: &[&[Complex64]],
        options: VectorFittingOptions,
        ws: &mut VectorFittingWorkspace,
    ) -> Result<Self, Error> {
        options.validate()?;

        if responses.is_empty() {
            return Err(Error::Shape);
        }

        let mut out = Self::with_capacity(responses.len(), options.order)?;
        Self::fit_into(omegas, responses, options, ws, &mut out)?;
        Ok(out)
    }

    /// Refit a multi-port frequency response directly into an existing
    /// [`VectorFitting`] model and [`VectorFittingWorkspace`] with **zero warm
    /// heap allocations** once `ws` and `out` have sufficient capacity.
    ///
    /// # Errors
    ///
    /// Rejects invalid options, insufficient workspace capacity, empty/mismatched
    /// slices, non-finite inputs, or underdetermined frequency grids.
    pub fn fit_into(
        omegas: &[f64],
        responses: &[&[Complex64]],
        options: VectorFittingOptions,
        ws: &mut VectorFittingWorkspace,
        out: &mut Self,
    ) -> Result<(), Error> {
        options.validate()?;

        let n_freq = omegas.len();
        let n_ports = responses.len();
        let order = options.order;

        if n_freq == 0 || n_ports == 0 || n_freq > ws.max_freq || order > ws.max_order {
            return Err(Error::Shape);
        }

        let m1 = order + usize::from(options.include_d) + usize::from(options.include_e);
        let n_rows = 2 * n_freq;

        if n_rows < m1 || (n_rows - m1).saturating_mul(n_ports) < order {
            return Err(Error::Shape);
        }

        let mut omega_max = 0.0_f64;
        let mut omega_min_pos = f64::INFINITY;

        for (i, &w) in omegas.iter().enumerate() {
            if !w.is_finite() {
                return Err(Error::NonFiniteKnot { axis: 0, index: i });
            }

            let aw = w.abs();
            omega_max = omega_max.max(aw);

            if aw > 0.0 {
                omega_min_pos = omega_min_pos.min(aw);
            }
        }

        let mut h_frob_sq = 0.0_f64;
        let mut h_peak = 0.0_f64;

        for port in responses {
            if port.len() != n_freq {
                return Err(Error::SampleCount {
                    expected: n_freq,
                    actual: port.len(),
                });
            }

            for (idx, &val) in port.iter().enumerate() {
                if !val.is_finite() {
                    return Err(Error::NonFiniteSample { index: idx });
                }

                let mag_sq = val.re * val.re + val.im * val.im;
                h_frob_sq += mag_sq;
                h_peak = h_peak.max(mag_sq.sqrt());
            }
        }

        let omega_scale = if omega_max > 0.0 { omega_max } else { 1.0 };
        let inv_omega_scale = 1.0 / omega_scale;
        let w_lo_norm = if omega_min_pos.is_finite() {
            omega_min_pos * inv_omega_scale
        } else {
            1e-3
        };
        let w_hi_norm = 1.0_f64;

        // Step 1: Deterministic initial pole placement in normalized frequency coordinates.
        init_poles(
            order,
            w_lo_norm,
            w_hi_norm,
            options.pole_init,
            &mut ws.poles_cur,
        );

        let h_frob = h_frob_sq.sqrt();
        let w_rel = if h_frob > 0.0 {
            h_frob / (n_freq as f64)
        } else {
            1.0
        };

        // Step 2: Zero-allocation Relaxed Vector Fitting (VF3) pole-relocation sweeps.
        let mut iters_done = 0_usize;

        for iter in 0..options.max_iters {
            iters_done = iter + 1;

            let relocated =
                relocate_poles_step(omegas, inv_omega_scale, responses, options, w_rel, ws);

            if !relocated {
                break;
            }

            let shift = max_relative_pole_shift(&ws.poles_cur, &ws.poles_next);
            core::mem::swap(&mut ws.poles_cur, &mut ws.poles_next);

            if iter >= 1 && shift <= options.pole_tol {
                break;
            }
        }

        // Step 3: Final residue identification with shared Householder QR on A0.
        build_a0_basis(
            omegas,
            inv_omega_scale,
            &ws.poles_cur,
            options.include_d,
            options.include_e,
            &mut ws.a0_mat,
            m1,
        );
        equilibrate_columns(n_rows, m1, &mut ws.a0_mat, &mut ws.a0_scales);
        householder_qr_in_place(n_rows, m1, &mut ws.a0_mat, &mut ws.a0_taus);

        // Populate output model buffers (zero allocation when pre-sized).
        out.order = order;
        out.num_ports = n_ports;
        out.poles.clear();
        out.d.clear();
        out.e.clear();

        while out.residues.len() < n_ports {
            out.residues.push(Vec::with_capacity(order));
        }

        out.residues.truncate(n_ports);

        for slot in &ws.poles_cur {
            match *slot {
                PoleSlot::Real(a) => out.poles.push(Complex64::new(a * omega_scale, 0.0)),
                PoleSlot::Pair { re, im } => {
                    out.poles
                        .push(Complex64::new(re * omega_scale, im * omega_scale));
                    out.poles
                        .push(Complex64::new(re * omega_scale, -im * omega_scale));
                }
            }
        }

        let mut max_abs_err = 0.0_f64;
        let mut sq_err_sum = 0.0_f64;

        for (m, port) in responses.iter().enumerate() {
            for (k, &val) in port.iter().enumerate() {
                ws.y_rhs[k] = val.re;
                ws.y_rhs[n_freq + k] = val.im;
            }

            apply_householder_q_t_vec(n_rows, m1, &ws.a0_mat, &ws.a0_taus, &mut ws.y_rhs);
            back_solve_truncated(m1, &ws.a0_mat, m1, &ws.y_rhs, &mut ws.x_res);

            for j in 0..m1 {
                let sc = ws.a0_scales[j];
                ws.x_res[j] = if sc > 0.0 { ws.x_res[j] / sc } else { 0.0 };
            }

            let port_res = &mut out.residues[m];
            port_res.clear();
            let mut col = 0_usize;

            for slot in &ws.poles_cur {
                match *slot {
                    PoleSlot::Real(_) => {
                        port_res.push(Complex64::new(ws.x_res[col] * omega_scale, 0.0));
                        col += 1;
                    }
                    PoleSlot::Pair { .. } => {
                        let c_re = ws.x_res[col] * omega_scale;
                        let c_im = ws.x_res[col + 1] * omega_scale;
                        port_res.push(Complex64::new(c_re, c_im));
                        port_res.push(Complex64::new(c_re, -c_im));
                        col += 2;
                    }
                }
            }

            let d_m = if options.include_d {
                let v = ws.x_res[col];
                col += 1;
                v
            } else {
                0.0
            };

            let e_m = if options.include_e {
                ws.x_res[col] * inv_omega_scale
            } else {
                0.0
            };

            out.d.push(d_m);
            out.e.push(e_m);

            // Evaluate exact frequency-domain approximation error for port m.
            for (k, &w) in omegas.iter().enumerate() {
                let s = Complex64::new(0.0, w);
                let mut fit = Complex64::new(d_m, w * e_m);

                for (p, r) in out.poles.iter().zip(port_res.iter()) {
                    fit += *r / (s - *p);
                }

                let diff = fit - port[k];
                let err_sq = diff.re * diff.re + diff.im * diff.im;
                sq_err_sum += err_sq;
                max_abs_err = max_abs_err.max(err_sq.sqrt());
            }
        }

        out.max_rel_error = if h_peak > 0.0 {
            max_abs_err / h_peak
        } else {
            max_abs_err
        };
        out.rms_rel_error = if h_frob > 0.0 {
            sq_err_sum.sqrt() / h_frob
        } else {
            sq_err_sum.sqrt()
        };
        out.iterations = iters_done;

        Ok(())
    }

    /// Pole order $N$.
    #[inline]
    #[must_use]
    pub const fn order(&self) -> usize {
        self.order
    }

    /// Number of fitted response channels $N_p$.
    #[inline]
    #[must_use]
    pub const fn num_ports(&self) -> usize {
        self.num_ports
    }

    /// Shared fitted poles $p_1, \dots, p_N$.
    #[inline]
    #[must_use]
    pub fn poles(&self) -> &[Complex64] {
        &self.poles
    }

    /// Per-port residues indexed as `residues()[port][pole]`.
    #[inline]
    #[must_use]
    pub fn residues(&self) -> &[Vec<Complex64>] {
        &self.residues
    }

    /// Real asymptotic feedthrough coefficients $d_0, \dots, d_{N_p - 1}$.
    #[inline]
    #[must_use]
    pub fn d(&self) -> &[f64] {
        &self.d
    }

    /// Real proportional coefficients $e_0, \dots, e_{N_p - 1}$.
    #[inline]
    #[must_use]
    pub fn e(&self) -> &[f64] {
        &self.e
    }

    /// Maximum relative error $\max_{m,k} |H_{\text{fit},m}(j\omega_k) - H_m(j\omega_k)| / \max_{m,k} |H_m(j\omega_k)|$.
    #[inline]
    #[must_use]
    pub const fn max_rel_error(&self) -> f64 {
        self.max_rel_error
    }

    /// Frobenius RMS relative error $\|H_{\text{fit}} - H\|_F / \|H\|_F$.
    #[inline]
    #[must_use]
    pub const fn rms_rel_error(&self) -> f64 {
        self.rms_rel_error
    }

    /// Number of pole-relocation iterations performed.
    #[inline]
    #[must_use]
    pub const fn iterations(&self) -> usize {
        self.iterations
    }

    /// Whether every fitted pole lies strictly in the open left half-plane
    /// ($\operatorname{Re}(p_i) < 0$).
    #[inline]
    #[must_use]
    pub fn is_stable(&self) -> bool {
        self.poles.iter().all(|p| p.re < 0.0)
    }

    /// Evaluate the fitted response vector $H(s)$ into `out` (`len == num_ports`)
    /// with **zero heap allocations**.
    ///
    /// # Errors
    ///
    /// Rejects buffer length mismatch, non-finite `s`, or evaluation directly on a pole.
    pub fn eval_into(&self, s: Complex64, out: &mut [Complex64]) -> Result<(), Error> {
        if out.len() != self.num_ports {
            return Err(Error::SampleCount {
                expected: self.num_ports,
                actual: out.len(),
            });
        }

        if !s.is_finite() {
            return Err(Error::NonFinite);
        }

        for (m, slot) in out.iter_mut().enumerate() {
            *slot = Complex64::new(self.d[m] + s.re * self.e[m], s.im * self.e[m]);
        }

        for (k, &pk) in self.poles.iter().enumerate() {
            let diff = s - pk;

            if diff.re == 0.0 && diff.im == 0.0 {
                return Err(Error::NonFinite);
            }

            let inv = Complex64::ONE / diff;

            for (m, slot) in out.iter_mut().enumerate() {
                *slot += self.residues[m][k] * inv;
            }
        }

        if out.iter().any(|c| !c.is_finite()) {
            return Err(Error::NonFinite);
        }

        Ok(())
    }

    /// Evaluate the fitted response vector $H(s)$ at complex frequency `s`.
    ///
    /// # Errors
    ///
    /// Rejects non-finite `s` or evaluation directly on a pole.
    pub fn eval(&self, s: Complex64) -> Result<Vec<Complex64>, Error> {
        let mut out = vec![Complex64::ZERO; self.num_ports];
        self.eval_into(s, &mut out)?;
        Ok(out)
    }

    /// Evaluate a single-port (scalar) fitted response $H_0(s)$ at complex frequency `s`.
    ///
    /// # Errors
    ///
    /// Rejects multi-port models (`num_ports != 1`), non-finite `s`, or pole hits.
    pub fn eval_scalar(&self, s: Complex64) -> Result<Complex64, Error> {
        if self.num_ports != 1 {
            return Err(Error::Shape);
        }

        let mut out = [Complex64::ZERO; 1];
        self.eval_into(s, &mut out)?;
        Ok(out[0])
    }

    /// Export the strictly real-valued SIMO state-space realization
    /// $(A, B, C, D, E)$ such that $H(s) = C (s I - A)^{-1} B + D + s E$.
    #[must_use]
    pub fn state_space(&self) -> StateSpaceModel {
        let n = self.order;
        let np = self.num_ports;
        let mut a = vec![0.0_f64; n * n];
        let mut b = vec![0.0_f64; n];
        let mut c = vec![0.0_f64; np * n];

        let mut i = 0_usize;

        while i < n {
            let p = self.poles[i];

            if p.im != 0.0 && i + 1 < n {
                a[i * n + i] = p.re;
                a[i * n + (i + 1)] = p.im;
                a[(i + 1) * n + i] = -p.im;
                a[(i + 1) * n + (i + 1)] = p.re;
                b[i] = 2.0;
                b[i + 1] = 0.0;

                for m in 0..np {
                    let r = self.residues[m][i];
                    c[m * n + i] = r.re;
                    c[m * n + (i + 1)] = r.im;
                }

                i += 2;
            } else {
                a[i * n + i] = p.re;
                b[i] = 1.0;

                for m in 0..np {
                    c[m * n + i] = self.residues[m][i].re;
                }

                i += 1;
            }
        }

        StateSpaceModel {
            order: n,
            num_ports: np,
            a,
            b,
            c,
            d: self.d.clone(),
            e: self.e.clone(),
        }
    }
}

/// Deterministic normalized initial pole placement across `[w_lo, w_hi]`.
fn init_poles(order: usize, w_lo: f64, w_hi: f64, policy: PoleInit, out: &mut Vec<PoleSlot>) {
    out.clear();

    let lo = w_lo.max(1e-3 * w_hi).min(w_hi);
    let hi = w_hi.max(lo);

    let effective = match policy {
        PoleInit::Auto => {
            if hi > 100.0 * lo {
                PoleInit::LogComplex
            } else {
                PoleInit::LinearComplex
            }
        }
        other => other,
    };

    if matches!(effective, PoleInit::RealLog) {
        let ln_lo = lo.ln();
        let ln_hi = hi.ln();

        for k in 0..order {
            let frac = if order == 1 {
                0.5
            } else {
                (k as f64) / ((order - 1) as f64)
            };
            let mag = (ln_lo + frac * (ln_hi - ln_lo)).exp();
            out.push(PoleSlot::Real(-mag));
        }

        return;
    }

    let n_pairs = order / 2;
    let has_real = !order.is_multiple_of(2);

    if has_real {
        out.push(PoleSlot::Real(-(lo * hi).sqrt()));
    }

    let use_log = matches!(effective, PoleInit::LogComplex);
    let ln_lo = lo.ln();
    let ln_hi = hi.ln();

    for k in 0..n_pairs {
        let frac = if n_pairs == 1 {
            0.5
        } else {
            (k as f64 + 0.5) / (n_pairs as f64)
        };

        let beta = if use_log {
            (ln_lo + frac * (ln_hi - ln_lo)).exp()
        } else {
            lo + frac * (hi - lo)
        };

        out.push(PoleSlot::Pair {
            re: -0.01 * beta,
            im: beta,
        });
    }
}

/// Evaluate real-basis partial-fraction column(s) at normalized frequency `s = j * w`.
#[inline]
fn eval_real_pole_basis(w: f64, a: f64) -> (f64, f64) {
    // 1 / (j*w - a) = (-a - j*w) / (a^2 + w^2).
    let denom = a * a + w * w;
    (-a / denom, -w / denom)
}

#[inline]
fn eval_pair_pole_basis(w: f64, re: f64, im: f64) -> ((f64, f64), (f64, f64)) {
    // u = 1 / (-re + j*(w - im)), v = 1 / (-re + j*(w + im)).
    let dw_m = w - im;
    let dw_p = w + im;
    let dm = re * re + dw_m * dw_m;
    let dp = re * re + dw_p * dw_p;

    let u_re = -re / dm;
    let u_im = -dw_m / dm;
    let v_re = -re / dp;
    let v_im = -dw_p / dp;

    // phi_1 = u + v, phi_2 = j * (u - v) = (-(u_im - v_im), u_re - v_re).
    let p1 = (u_re + v_re, u_im + v_im);
    let p2 = (-(u_im - v_im), u_re - v_re);
    (p1, p2)
}

/// Populate the shared real stacked basis matrix `A0` (`2 * n_freq × m1`, row-major
/// with stride `m1`).
fn build_a0_basis(
    omegas: &[f64],
    inv_omega_scale: f64,
    poles: &[PoleSlot],
    include_d: bool,
    include_e: bool,
    a0: &mut [f64],
    m1: usize,
) {
    let n_freq = omegas.len();

    for (k, &w_raw) in omegas.iter().enumerate() {
        let w = w_raw * inv_omega_scale;
        let row_re = k * m1;
        let row_im = (n_freq + k) * m1;
        let mut col = 0_usize;

        for slot in poles {
            match *slot {
                PoleSlot::Real(a) => {
                    let (re, im) = eval_real_pole_basis(w, a);
                    a0[row_re + col] = re;
                    a0[row_im + col] = im;
                    col += 1;
                }
                PoleSlot::Pair { re, im } => {
                    let ((p1r, p1i), (p2r, p2i)) = eval_pair_pole_basis(w, re, im);
                    a0[row_re + col] = p1r;
                    a0[row_im + col] = p1i;
                    a0[row_re + col + 1] = p2r;
                    a0[row_im + col + 1] = p2i;
                    col += 2;
                }
            }
        }

        if include_d {
            a0[row_re + col] = 1.0;
            a0[row_im + col] = 0.0;
            col += 1;
        }

        if include_e {
            a0[row_re + col] = 0.0;
            a0[row_im + col] = w;
        }
    }
}

/// One zero-allocation QR-compressed multi-port VF3 pole relocation sweep.
fn relocate_poles_step(
    omegas: &[f64],
    inv_omega_scale: f64,
    responses: &[&[Complex64]],
    options: VectorFittingOptions,
    w_rel: f64,
    ws: &mut VectorFittingWorkspace,
) -> bool {
    let n_freq = omegas.len();
    let order = options.order;
    let m1 = order + usize::from(options.include_d) + usize::from(options.include_e);
    let m2 = order + 1;
    let n_rows = 2 * n_freq;

    // Step A: Build and Householder-QR factor shared basis A0 once for all ports.
    build_a0_basis(
        omegas,
        inv_omega_scale,
        &ws.poles_cur,
        options.include_d,
        options.include_e,
        &mut ws.a0_mat,
        m1,
    );
    equilibrate_columns(n_rows, m1, &mut ws.a0_mat, &mut ws.a0_scales);
    householder_qr_in_place(n_rows, m1, &mut ws.a0_mat, &mut ws.a0_taus);

    // Clear accumulated upper-triangular factor R_acc (top m2 × m2 of ws.r_acc).
    for v in &mut ws.r_acc[..(2 * m2 * m2)] {
        *v = 0.0;
    }

    // Step B: For each port m, form B_m, project out A0 via Q0^T, extract R22,
    // and fold R22 into R_acc (O(m2^3) per port, workspace independent of N_ports!).
    let rem_rows = n_rows - m1;

    for port in responses {
        // Populate B_m = [-H_m * phi_1, ..., -H_m * phi_N, -H_m].
        for (k, &w_raw) in omegas.iter().enumerate() {
            let w = w_raw * inv_omega_scale;
            let hr = -port[k].re;
            let hi = -port[k].im;
            let row_re = k * m2;
            let row_im = (n_freq + k) * m2;
            let mut col = 0_usize;

            for slot in &ws.poles_cur {
                match *slot {
                    PoleSlot::Real(a) => {
                        let (pr, pi) = eval_real_pole_basis(w, a);
                        ws.bm_mat[row_re + col] = hr * pr - hi * pi;
                        ws.bm_mat[row_im + col] = hr * pi + hi * pr;
                        col += 1;
                    }
                    PoleSlot::Pair { re, im } => {
                        let ((p1r, p1i), (p2r, p2i)) = eval_pair_pole_basis(w, re, im);
                        ws.bm_mat[row_re + col] = hr * p1r - hi * p1i;
                        ws.bm_mat[row_im + col] = hr * p1i + hi * p1r;
                        ws.bm_mat[row_re + col + 1] = hr * p2r - hi * p2i;
                        ws.bm_mat[row_im + col + 1] = hr * p2i + hi * p2r;
                        col += 2;
                    }
                }
            }

            ws.bm_mat[row_re + order] = hr;
            ws.bm_mat[row_im + order] = hi;
        }

        // Apply Q0^T to B_m in place: rows m1..n_rows now hold Q_{0,perp}^T B_m.
        apply_householder_q_t_mat(n_rows, m1, &ws.a0_mat, &ws.a0_taus, m2, &mut ws.bm_mat);

        // Compute upper-triangular R22^(m) on rows m1..n_rows of B_m.
        let sub_slice = &mut ws.bm_mat[(m1 * m2)..(n_rows * m2)];
        householder_qr_upper_only(rem_rows, m2, sub_slice);

        // Copy R22^(m) into lower block of ws.r_acc and fold via Householder QR.
        let k_copy = rem_rows.min(m2);

        for r in 0..k_copy {
            let dst = (m2 + r) * m2;
            let src = r * m2;

            for c in 0..m2 {
                ws.r_acc[dst + c] = if c >= r { sub_slice[src + c] } else { 0.0 };
            }
        }

        householder_qr_upper_only(m2 + k_copy, m2, &mut ws.r_acc[..((m2 + k_copy) * m2)]);
    }

    // Step C: Build relaxed non-triviality row sum_k Re(sigma(j*w_k)) = n_freq.
    for v in &mut ws.rel_row[..m2] {
        *v = 0.0;
    }

    for &w_raw in omegas {
        let w = w_raw * inv_omega_scale;
        let mut col = 0_usize;

        for slot in &ws.poles_cur {
            match *slot {
                PoleSlot::Real(a) => {
                    let (pr, _) = eval_real_pole_basis(w, a);
                    ws.rel_row[col] += pr;
                    col += 1;
                }
                PoleSlot::Pair { re, im } => {
                    let ((p1r, _), (p2r, _)) = eval_pair_pole_basis(w, re, im);
                    ws.rel_row[col] += p1r;
                    ws.rel_row[col + 1] += p2r;
                    col += 2;
                }
            }
        }
    }

    ws.rel_row[order] = n_freq as f64;

    // Solve equilibrated (m2 + 1) × m2 relaxed system [R_acc; w_rel * rel_row] * x = [0; w_rel * n_freq].
    let sig_rows = m2 + 1;

    for r in 0..m2 {
        for c in 0..m2 {
            ws.sigma_mat[r * m2 + c] = if c >= r { ws.r_acc[r * m2 + c] } else { 0.0 };
        }

        ws.sigma_rhs[r] = 0.0;
    }

    for c in 0..m2 {
        ws.sigma_mat[m2 * m2 + c] = w_rel * ws.rel_row[c];
    }

    ws.sigma_rhs[m2] = w_rel * (n_freq as f64);

    solve_equilibrated_ls_in_place(
        sig_rows,
        m2,
        &mut ws.sigma_mat,
        &mut ws.sigma_rhs,
        &mut ws.sigma_scales,
        &mut ws.a0_taus, // reuse tau buffer (len >= m2 since max_m1 > max_m2)
        &mut ws.sigma_sol,
    );

    let mut d_tilde = ws.sigma_sol[order];

    // Gustavsen (2006) safeguard: if |d_tilde| is outside [1e-8, 1e8], re-solve
    // with fixed d_tilde = ±1 (standard VF1).
    if !d_tilde.is_finite() || d_tilde.abs() < 1e-8 || d_tilde.abs() > 1e8 {
        let d_fixed = if d_tilde.is_finite() && d_tilde < 0.0 {
            -1.0
        } else {
            1.0
        };

        for r in 0..m2 {
            for c in 0..order {
                ws.sigma_mat[r * order + c] = if c >= r { ws.r_acc[r * m2 + c] } else { 0.0 };
            }

            ws.sigma_rhs[r] = -d_fixed * ws.r_acc[r * m2 + order];
        }

        solve_equilibrated_ls_in_place(
            m2,
            order,
            &mut ws.sigma_mat,
            &mut ws.sigma_rhs,
            &mut ws.sigma_scales,
            &mut ws.a0_taus,
            &mut ws.sigma_sol,
        );

        ws.sigma_sol[order] = d_fixed;
        d_tilde = d_fixed;
    }

    if !d_tilde.is_finite()
        || d_tilde == 0.0
        || !ws.sigma_sol[..order].iter().all(|v| v.is_finite())
    {
        return false;
    }

    // Step D: Assemble real matrix H_pole = A - (1 / d_tilde) * b * c_tilde^T.
    for v in &mut ws.h_pole[..(order * order)] {
        *v = 0.0;
    }

    let inv_d = 1.0 / d_tilde;
    let mut row = 0_usize;

    for slot in &ws.poles_cur {
        match *slot {
            PoleSlot::Real(a) => {
                ws.h_pole[row * order + row] = a;

                for j in 0..order {
                    ws.h_pole[row * order + j] -= inv_d * ws.sigma_sol[j];
                }

                row += 1;
            }
            PoleSlot::Pair { re, im } => {
                ws.h_pole[row * order + row] = re;
                ws.h_pole[row * order + (row + 1)] = im;
                ws.h_pole[(row + 1) * order + row] = -im;
                ws.h_pole[(row + 1) * order + (row + 1)] = re;

                let two_inv_d = 2.0 * inv_d;

                for j in 0..order {
                    ws.h_pole[row * order + j] -= two_inv_d * ws.sigma_sol[j];
                }

                row += 2;
            }
        }
    }

    // Step E: Compute real/conjugate eigenvalues in place via Francis double-shift QR.
    if !real_eigenvalues_in_place(
        order,
        &mut ws.h_pole[..(order * order)],
        &mut ws.v_house[..order],
        &mut ws.eig_re[..order],
        &mut ws.eig_im[..order],
    ) {
        return false;
    }

    // Step F: Repack eigenvalues into PoleSlots and enforce strict LHP stability.
    ws.poles_next.clear();
    let mut idx = 0_usize;

    while idx < order {
        let mut re = ws.eig_re[idx];
        let im = ws.eig_im[idx];

        if options.enforce_stability {
            if re > 0.0 {
                re = -re;
            }

            if re > -NORM_STABILITY_FLOOR {
                re = -NORM_STABILITY_FLOOR;
            }
        }

        if im > 0.0 && idx + 1 < order && (ws.eig_im[idx + 1] + im).abs() <= 1e-12 * im.max(1.0) {
            ws.poles_next.push(PoleSlot::Pair { re, im });
            idx += 2;
        } else {
            ws.poles_next.push(PoleSlot::Real(re));
            idx += 1;
        }
    }

    // Sort poles deterministically (real poles by re, then complex pairs by im)
    // using an in-place insertion sort (zero heap allocation, O(order^2)).
    sort_pole_slots_in_place(&mut ws.poles_next);
    true
}

/// Deterministic in-place sort of pole slots (zero heap allocation).
fn sort_pole_slots_in_place(slots: &mut [PoleSlot]) {
    let key = |slot: PoleSlot| match slot {
        PoleSlot::Real(a) => (0_u8, a, 0.0_f64),
        PoleSlot::Pair { re, im } => (1_u8, im, re),
    };

    for i in 1..slots.len() {
        let cur = slots[i];
        let cur_key = key(cur);
        let mut j = i;

        while j > 0 {
            let prev_key = key(slots[j - 1]);
            let greater = prev_key.0 > cur_key.0
                || (prev_key.0 == cur_key.0
                    && (prev_key.1 > cur_key.1
                        || (prev_key.1 == cur_key.1 && prev_key.2 > cur_key.2)));

            if !greater {
                break;
            }

            slots[j] = slots[j - 1];
            j -= 1;
        }

        slots[j] = cur;
    }
}

/// Hausdorff-like maximum relative pole change between two sorted pole sets.
fn max_relative_pole_shift(a: &[PoleSlot], b: &[PoleSlot]) -> f64 {
    let mut max_shift = 0.0_f64;

    for slot_a in a {
        let (ar, ai) = match *slot_a {
            PoleSlot::Real(r) => (r, 0.0),
            PoleSlot::Pair { re, im } => (re, im),
        };
        let scale = (ar * ar + ai * ai).sqrt().max(1e-12);
        let mut best = f64::INFINITY;

        for slot_b in b {
            let (br, bi) = match *slot_b {
                PoleSlot::Real(r) => (r, 0.0),
                PoleSlot::Pair { re, im } => (re, im),
            };
            let d = ((ar - br) * (ar - br) + (ai - bi) * (ai - bi)).sqrt();
            best = best.min(d);
        }

        max_shift = max_shift.max(best / scale);
    }

    max_shift
}

/// Column-equilibrate `rows × cols` row-major matrix `a` by column L2 norms.
fn equilibrate_columns(rows: usize, cols: usize, a: &mut [f64], scales: &mut [f64]) {
    for j in 0..cols {
        let mut sq = 0.0_f64;

        for i in 0..rows {
            let v = a[i * cols + j];
            sq += v * v;
        }

        let norm = sq.sqrt();

        if norm.is_finite() && norm > 1e-300 {
            let inv = 1.0 / norm;
            scales[j] = norm;

            for i in 0..rows {
                a[i * cols + j] *= inv;
            }
        } else {
            scales[j] = 0.0;
        }
    }
}

/// In-place Householder QR of `rows × cols` (`rows >= cols`) row-major matrix `a`.
/// Upper triangle holds `R`; strictly lower triangle holds normalized Householder
/// vectors (`v[0] = 1` implicit) with scalar factors in `taus[0..cols]`.
fn householder_qr_in_place(rows: usize, cols: usize, a: &mut [f64], taus: &mut [f64]) {
    let k_max = rows.min(cols);

    for k in 0..k_max {
        let mut scale = 0.0_f64;

        for i in k..rows {
            scale = scale.max(a[i * cols + k].abs());
        }

        if scale == 0.0 || !scale.is_finite() {
            taus[k] = 0.0;
            continue;
        }

        let inv_scale = 1.0 / scale;
        let mut sq = 0.0_f64;

        for i in k..rows {
            let val = a[i * cols + k] * inv_scale;
            sq += val * val;
        }

        let norm = sq.sqrt();
        let x0 = a[k * cols + k] * inv_scale;
        let alpha = if x0 >= 0.0 { -norm } else { norm };
        let v0 = x0 - alpha;

        if v0 == 0.0 {
            taus[k] = 0.0;
            continue;
        }

        let inv_v0 = 1.0 / v0;
        let mut v_sq = 1.0_f64;

        for i in (k + 1)..rows {
            let vi = (a[i * cols + k] * inv_scale) * inv_v0;
            a[i * cols + k] = vi;
            v_sq += vi * vi;
        }

        let tau = 2.0 / v_sq;
        taus[k] = tau;
        a[k * cols + k] = scale * alpha;

        // Left-apply H_k = I - tau * [1; v_tail] * [1; v_tail]^T to columns (k + 1)..cols.
        for j in (k + 1)..cols {
            let mut dot = a[k * cols + j];

            for i in (k + 1)..rows {
                dot += a[i * cols + k] * a[i * cols + j];
            }

            let fac = tau * dot;
            a[k * cols + j] -= fac;

            for i in (k + 1)..rows {
                a[i * cols + j] -= fac * a[i * cols + k];
            }
        }
    }
}

/// In-place Householder QR discarding `Q` and leaving only upper-triangular `R`
/// in the top `min(rows, cols) × cols` rows of `a` (zero heap allocations).
fn householder_qr_upper_only(rows: usize, cols: usize, a: &mut [f64]) {
    let k_max = rows.min(cols);

    for k in 0..k_max {
        let mut scale = 0.0_f64;

        for i in k..rows {
            scale = scale.max(a[i * cols + k].abs());
        }

        if scale == 0.0 || !scale.is_finite() {
            continue;
        }

        let inv_scale = 1.0 / scale;
        let mut sq = 0.0_f64;

        for i in k..rows {
            let val = a[i * cols + k] * inv_scale;
            sq += val * val;
        }

        let norm = sq.sqrt();
        let x0 = a[k * cols + k] * inv_scale;
        let alpha = if x0 >= 0.0 { -norm } else { norm };
        let v0 = x0 - alpha;

        if v0 == 0.0 {
            continue;
        }

        let inv_v0 = 1.0 / v0;
        let mut v_sq = 1.0_f64;

        for i in (k + 1)..rows {
            let vi = (a[i * cols + k] * inv_scale) * inv_v0;
            a[i * cols + k] = vi;
            v_sq += vi * vi;
        }

        let tau = 2.0 / v_sq;
        a[k * cols + k] = scale * alpha;

        for j in (k + 1)..cols {
            let mut dot = a[k * cols + j];

            for i in (k + 1)..rows {
                dot += a[i * cols + k] * a[i * cols + j];
            }

            let fac = tau * dot;
            a[k * cols + j] -= fac;

            for i in (k + 1)..rows {
                a[i * cols + j] -= fac * a[i * cols + k];
            }
        }

        for i in (k + 1)..rows {
            a[i * cols + k] = 0.0;
        }
    }
}

/// Apply `Q^T` from [`householder_qr_in_place`] to a single vector `rhs[0..rows]`.
fn apply_householder_q_t_vec(rows: usize, cols: usize, qr: &[f64], taus: &[f64], rhs: &mut [f64]) {
    let k_max = rows.min(cols);

    for k in 0..k_max {
        let tau = taus[k];

        if tau == 0.0 {
            continue;
        }

        let mut dot = rhs[k];

        for i in (k + 1)..rows {
            dot += qr[i * cols + k] * rhs[i];
        }

        let fac = tau * dot;
        rhs[k] -= fac;

        for i in (k + 1)..rows {
            rhs[i] -= fac * qr[i * cols + k];
        }
    }
}

/// Apply `Q^T` from [`householder_qr_in_place`] to a `rows × rhs_cols` matrix `b`
/// stored row-major with stride `rhs_cols`.
fn apply_householder_q_t_mat(
    rows: usize,
    cols: usize,
    qr: &[f64],
    taus: &[f64],
    rhs_cols: usize,
    b: &mut [f64],
) {
    let k_max = rows.min(cols);

    for k in 0..k_max {
        let tau = taus[k];

        if tau == 0.0 {
            continue;
        }

        for c in 0..rhs_cols {
            let mut dot = b[k * rhs_cols + c];

            for i in (k + 1)..rows {
                dot += qr[i * cols + k] * b[i * rhs_cols + c];
            }

            let fac = tau * dot;
            b[k * rhs_cols + c] -= fac;

            for i in (k + 1)..rows {
                b[i * rhs_cols + c] -= fac * qr[i * cols + k];
            }
        }
    }
}

/// Back-substitute `R * x = rhs` with small-pivot truncation to keep
/// over-parameterized systems well-behaved without dividing by near-zero pivots.
fn back_solve_truncated(n: usize, r_mat: &[f64], stride: usize, rhs: &[f64], x: &mut [f64]) {
    let mut max_diag = 0.0_f64;

    for i in 0..n {
        max_diag = max_diag.max(r_mat[i * stride + i].abs());
    }

    let pivot_floor = 1e-14 * max_diag.max(1e-300);

    for k in (0..n).rev() {
        let diag = r_mat[k * stride + k];

        if !diag.is_finite() || diag.abs() <= pivot_floor {
            x[k] = 0.0;
            continue;
        }

        let mut sum = rhs[k];

        for j in (k + 1)..n {
            sum -= r_mat[k * stride + j] * x[j];
        }

        let val = sum / diag;
        x[k] = if val.is_finite() { val } else { 0.0 };
    }
}

/// Solve an equilibrated overdetermined real least-squares problem
/// `min ||A x - rhs||_2` in place via Householder QR (zero heap allocations).
fn solve_equilibrated_ls_in_place(
    rows: usize,
    cols: usize,
    a: &mut [f64],
    rhs: &mut [f64],
    scales: &mut [f64],
    taus: &mut [f64],
    sol: &mut [f64],
) {
    equilibrate_columns(rows, cols, a, scales);
    householder_qr_in_place(rows, cols, a, taus);
    apply_householder_q_t_vec(rows, cols, a, taus, rhs);
    back_solve_truncated(cols, a, cols, rhs, sol);

    for j in 0..cols {
        let sc = scales[j];
        sol[j] = if sc > 0.0 { sol[j] / sc } else { 0.0 };
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec;

    use super::*;

    /// Helper evaluating a known rational transfer function with real and
    /// complex-conjugate poles plus `(d, e)`.
    fn eval_exact(
        s: Complex64,
        poles: &[Complex64],
        residues: &[Complex64],
        d: f64,
        e: f64,
    ) -> Complex64 {
        let mut acc = Complex64::new(d + s.re * e, s.im * e);

        for (&p, &r) in poles.iter().zip(residues.iter()) {
            acc += r / (s - p);
        }

        acc
    }

    #[test]
    fn vf3_recovers_multiport_rc_and_rlc_resonant_transfer_functions_below_1e_6() {
        // Shared physical pole set combining 2 real RC poles and 2 RLC resonant
        // complex-conjugate pairs (total order = 6, all strictly LHP stable):
        let true_poles = [
            Complex64::new(-2.0, 0.0),
            Complex64::new(-18.0, 0.0),
            Complex64::new(-0.8, 12.0),
            Complex64::new(-0.8, -12.0),
            Complex64::new(-1.5, 45.0),
            Complex64::new(-1.5, -45.0),
        ];

        // 3-port S-vector response sharing the exact 6 poles with distinct
        // residues and asymptotic feedthroughs d_m.
        let res_p0 = [
            Complex64::new(1.5, 0.0),
            Complex64::new(-4.0, 0.0),
            Complex64::new(2.0, 1.2),
            Complex64::new(2.0, -1.2),
            Complex64::new(-1.5, 3.0),
            Complex64::new(-1.5, -3.0),
        ];
        let res_p1 = [
            Complex64::new(-0.7, 0.0),
            Complex64::new(2.5, 0.0),
            Complex64::new(-1.2, 2.4),
            Complex64::new(-1.2, -2.4),
            Complex64::new(3.2, -0.8),
            Complex64::new(3.2, 0.8),
        ];
        let res_p2 = [
            Complex64::new(0.4, 0.0),
            Complex64::new(-1.1, 0.0),
            Complex64::new(0.9, -1.7),
            Complex64::new(0.9, 1.7),
            Complex64::new(1.8, 2.1),
            Complex64::new(1.8, -2.1),
        ];
        let d_true = [0.25, -0.15, 0.05];

        // 120 logarithmically spaced angular frequencies from 0.1 to 100 rad/s.
        let n_freq = 120_usize;
        let omegas: Vec<f64> = (0..n_freq)
            .map(|k| {
                let frac = (k as f64) / ((n_freq - 1) as f64);
                (0.1_f64.ln() + frac * (100.0_f64.ln() - 0.1_f64.ln())).exp()
            })
            .collect();

        let h0: Vec<Complex64> = omegas
            .iter()
            .map(|&w| eval_exact(Complex64::new(0.0, w), &true_poles, &res_p0, d_true[0], 0.0))
            .collect();
        let h1: Vec<Complex64> = omegas
            .iter()
            .map(|&w| eval_exact(Complex64::new(0.0, w), &true_poles, &res_p1, d_true[1], 0.0))
            .collect();
        let h2: Vec<Complex64> = omegas
            .iter()
            .map(|&w| eval_exact(Complex64::new(0.0, w), &true_poles, &res_p2, d_true[2], 0.0))
            .collect();

        let slices: [&[Complex64]; 3] = [&h0, &h1, &h2];
        let opts = VectorFittingOptions::default()
            .with_order(6)
            .with_max_iters(15)
            .with_d(true)
            .with_e(false)
            .with_enforce_stability(true);

        let vf = VectorFitting::fit(&omegas, &slices, opts).unwrap();

        assert!(
            vf.is_stable(),
            "all poles must satisfy Re(p) < 0: {:?}",
            vf.poles()
        );
        assert_eq!(vf.order(), 6);
        assert_eq!(vf.num_ports(), 3);
        assert!(
            vf.max_rel_error() < 1e-6,
            "VF3 multi-port RC+RLC max_rel_error = {:e} (poles = {:?})",
            vf.max_rel_error(),
            vf.poles()
        );

        // Verify state-space (A, B, C, D, E) matches partial-fraction eval() to machine precision.
        let ss = vf.state_space();
        let mut out_pf = vec![Complex64::ZERO; 3];
        let mut out_ss = vec![Complex64::ZERO; 3];

        for &w in &[0.3_f64, 12.1, 44.7, 90.0] {
            let s = Complex64::new(0.0, w);
            vf.eval_into(s, &mut out_pf).unwrap();
            ss.eval_into(s, &mut out_ss).unwrap();

            for m in 0..3 {
                let diff = out_pf[m] - out_ss[m];
                let err = (diff.re * diff.re + diff.im * diff.im).sqrt();
                assert!(
                    err < 1e-11,
                    "state-space mismatch at w={w} port={m}: {err:e}"
                );
            }
        }
    }

    #[test]
    fn vf3_handles_scalar_rf_band_with_proportional_term_e_and_enforces_stability() {
        // High-frequency RF RLC admittance Y(s) with proportional capacitive term s * e
        // in GHz range (omega in [1e7, 1e10]) to verify frequency normalization!
        let true_poles = [
            Complex64::new(-5e7, 0.0),
            Complex64::new(-2e8, 3e9),
            Complex64::new(-2e8, -3e9),
        ];
        let true_res = [
            Complex64::new(1e7, 0.0),
            Complex64::new(4e7, -2e7),
            Complex64::new(4e7, 2e7),
        ];
        let d_true = 0.02_f64;
        let e_true = 1.5e-12_f64;

        let n_freq = 80_usize;
        let omegas: Vec<f64> = (0..n_freq)
            .map(|k| {
                let frac = (k as f64) / ((n_freq - 1) as f64);
                ((1e7_f64).ln() + frac * ((1e10_f64).ln() - (1e7_f64).ln())).exp()
            })
            .collect();
        let resp: Vec<Complex64> = omegas
            .iter()
            .map(|&w| {
                eval_exact(
                    Complex64::new(0.0, w),
                    &true_poles,
                    &true_res,
                    d_true,
                    e_true,
                )
            })
            .collect();

        let opts = VectorFittingOptions::default()
            .with_order(3)
            .with_max_iters(15)
            .with_d(true)
            .with_e(true)
            .with_enforce_stability(true);

        let vf = VectorFitting::fit_scalar(&omegas, &resp, opts).unwrap();

        assert!(vf.is_stable());
        assert!(
            vf.max_rel_error() < 1e-6,
            "RF scalar VF3 max_rel_error = {:e}",
            vf.max_rel_error()
        );
        assert!((vf.d()[0] - d_true).abs() < 1e-5);
        assert!((vf.e()[0] - e_true).abs() / e_true < 1e-5);

        let mid = Complex64::new(0.0, 2.5e9);
        let exact_mid = eval_exact(mid, &true_poles, &true_res, d_true, e_true);
        let fit_mid = vf.eval_scalar(mid).unwrap();
        let rel_err = ((fit_mid - exact_mid).re.powi(2) + (fit_mid - exact_mid).im.powi(2)).sqrt()
            / (exact_mid.re.powi(2) + exact_mid.im.powi(2)).sqrt();

        assert!(
            rel_err < 1e-6,
            "interpolation error at 2.5 Grad/s: {rel_err:e}"
        );
    }

    #[test]
    fn vf3_pole_flip_enforces_strict_lhp_stability_on_unstable_data() {
        // Deliberately feed an unstable right-half-plane pole p = +1.0 + 5.0i.
        let unstable_poles = [Complex64::new(1.0, 5.0), Complex64::new(1.0, -5.0)];
        let res = [Complex64::new(1.0, 0.5), Complex64::new(1.0, -0.5)];
        let omegas: Vec<f64> = (1..=60).map(|k| (k as f64) * 0.25).collect();
        let resp: Vec<Complex64> = omegas
            .iter()
            .map(|&w| eval_exact(Complex64::new(0.0, w), &unstable_poles, &res, 0.1, 0.0))
            .collect();

        let vf = VectorFitting::fit_scalar(
            &omegas,
            &resp,
            VectorFittingOptions::default()
                .with_order(2)
                .with_max_iters(10)
                .with_enforce_stability(true),
        )
        .unwrap();

        assert!(
            vf.is_stable(),
            "pole-flip failed to enforce Re(p) < 0: {:?}",
            vf.poles()
        );
        assert!(vf.poles().iter().all(|p| p.re < 0.0 && p.is_finite()));
    }
}

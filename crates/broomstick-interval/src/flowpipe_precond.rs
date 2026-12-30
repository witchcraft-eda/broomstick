//! Lohner QR-preconditioning and Makino–Berz shrink-wrapping for certified
//! ODE flowpipes (`ode_flowpipe`).
//!
//! Suppresses the wrapping effect on long-horizon linear and nonlinear ODEs
//! via two mathematically certified mechanisms:
//! 1. **Lohner QR-Preconditioning**: tracks accumulated remainders (and, for
//!    `ORD == 0`, the full state box) in a moving column-pivoted orthogonal
//!    frame $Q_k$, propagating sensitivities through an automatic
//!    forward-mode interval variational Jacobian $\mathbf{J}_{\Phi_h}$ and
//!    projecting into $Q_{k+1}$ via a certified Neumann-series inverse enclosure
//!    of $Q_{k+1}^{-1}$.
//! 2. **Makino–Berz Shrink-Wrapping**: absorbs certified interval remainders
//!    directly back into the spatial Taylor Model polynomial via a Banach
//!    fixed-point certified inflation factor $q \ge 1 + d / (1 - s - 2t)$,
//!    resetting unrotated remainder growth to rounding noise (~`1e-16`) at
//!    every step.
//!
//! Pure `#![no_std]` (`alloc`-backed) with `#![forbid(unsafe_code)]`.
#![forbid(unsafe_code)]

use alloc::vec::Vec;

use crate::hardware::Batch;
use crate::multi_taylor::table::{MonomialTable, scale_by_monomial_unit, scale_unit_odd};
use crate::{EnclosureError, Interval, MultiTaylorModel, kernel as k};

use super::{
    FlowCoeff, FlowJet, FlowpipeOptions, FlowpipeResult, FlowpipeSegment, OdeVectorField,
    eval_field_at_degree, find_rough_enclosure, nth_root_f64, pow_u32_f64,
};

/// Preconditioning strategy for suppressing the wrapping effect in verified
/// ODE flowpipe integration ([`integrate_flowpipe_preconditioned`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum PreconditioningMode {
    /// Direct Taylor Model propagation in initial coordinates (matches
    /// [`super::integrate_flowpipe`]).
    #[default]
    None,
    /// Lohner column-pivoted QR frame tracking for remainders (or full state
    /// parallelepipeds when `ORD == 0`).
    LohnerQr,
    /// Makino–Berz certified shrink-wrapping absorbing remainders into the
    /// spatial polynomial at every step (requires `ORD >= 1`).
    ShrinkWrap,
    /// Combined Lohner QR frame tracking plus Makino–Berz shrink-wrapping
    /// (absorbs QR-framed remainders without box wrapping when certified, and
    /// retains orthogonal QR framing whenever nonlinearity prevents wrapping).
    LohnerQrShrinkWrap,
}

/// Configuration for preconditioned verified ODE flowpipe integration
/// ([`integrate_flowpipe_preconditioned`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PreconditionedFlowpipeOptions {
    /// Base step-size and tolerance options.
    pub flowpipe: FlowpipeOptions,
    /// Wrapping-effect suppression strategy.
    pub mode: PreconditioningMode,
    /// Maximum single-step Makino–Berz shrink-wrapping inflation factor `q`
    /// allowed before declining shrink-wrapping on a step (default `1.25`).
    pub shrink_wrap_max_factor: f64,
}

impl PreconditionedFlowpipeOptions {
    /// Construct preconditioned flowpipe options from base [`FlowpipeOptions`]
    /// and a [`PreconditioningMode`].
    #[inline]
    #[must_use]
    pub const fn new(flowpipe: FlowpipeOptions, mode: PreconditioningMode) -> Self {
        Self {
            flowpipe,
            mode,
            shrink_wrap_max_factor: 1.25,
        }
    }

    /// Override the maximum single-step Makino–Berz inflation factor `q >= 1.0`.
    #[inline]
    #[must_use]
    pub const fn with_shrink_wrap_max_factor(mut self, max_factor: f64) -> Self {
        self.shrink_wrap_max_factor = max_factor;
        self
    }
}

/// Forward-mode interval dual number `(val, deriv[0..D])` implementing
/// [`FlowCoeff`] so any user [`OdeVectorField<D>`] automatically yields
/// certified enclosures of both the flow and its exact variational Jacobian
/// $D\Phi_h(\mathbf{x})$.
#[derive(Clone, Debug)]
struct IntervalDual<const D: usize> {
    val: Interval<f64>,
    deriv: [Interval<f64>; D],
}

impl<const D: usize> IntervalDual<D> {
    #[inline]
    fn from_val_deriv(val: Interval<f64>, deriv: [Interval<f64>; D]) -> Self {
        Self { val, deriv }
    }

    #[inline]
    fn chain_rule(&self, out_val: Interval<f64>, df: Interval<f64>) -> Self {
        Self {
            val: out_val,
            deriv: core::array::from_fn(|j| df * self.deriv[j]),
        }
    }
}

impl<const D: usize> FlowCoeff for IntervalDual<D> {
    #[inline]
    fn zero() -> Self {
        Self {
            val: Interval::ZERO,
            deriv: [Interval::ZERO; D],
        }
    }

    #[inline]
    fn is_exact_zero(&self) -> bool {
        self.val == Interval::ZERO && self.deriv.iter().all(|&d| d == Interval::ZERO)
    }

    #[inline]
    fn from_f64(value: f64) -> Result<Self, EnclosureError> {
        Ok(Self {
            val: Interval::point(value)?,
            deriv: [Interval::ZERO; D],
        })
    }

    #[inline]
    fn add_coeff(&self, rhs: &Self) -> Self {
        Self {
            val: self.val + rhs.val,
            deriv: core::array::from_fn(|j| self.deriv[j] + rhs.deriv[j]),
        }
    }

    #[inline]
    fn sub_coeff(&self, rhs: &Self) -> Self {
        Self {
            val: self.val - rhs.val,
            deriv: core::array::from_fn(|j| self.deriv[j] - rhs.deriv[j]),
        }
    }

    #[inline]
    fn mul_coeff(&self, rhs: &Self) -> Self {
        Self {
            val: self.val * rhs.val,
            deriv: core::array::from_fn(|j| self.deriv[j] * rhs.val + self.val * rhs.deriv[j]),
        }
    }

    #[inline]
    fn neg_coeff(&self) -> Self {
        Self {
            val: -self.val,
            deriv: core::array::from_fn(|j| -self.deriv[j]),
        }
    }

    #[inline]
    fn scale_interval(&self, factor: Interval<f64>) -> Self {
        Self {
            val: self.val * factor,
            deriv: core::array::from_fn(|j| self.deriv[j] * factor),
        }
    }

    #[inline]
    fn recip_coeff(&self) -> Result<Self, EnclosureError> {
        let inv = self.val.recip()?;
        let df = -(inv.square());

        Ok(self.chain_rule(inv, df))
    }

    #[inline]
    fn sqrt_coeff(&self) -> Result<Self, EnclosureError> {
        let sq = self.val.sqrt()?;
        let two = Interval::point(2.0)?;
        let df = (two * sq).recip()?;

        Ok(self.chain_rule(sq, df))
    }

    #[cfg(feature = "exact")]
    #[inline]
    fn exp_coeff(&self) -> Result<Self, EnclosureError> {
        let e = self.val.exp();

        Ok(self.chain_rule(e, e))
    }

    #[cfg(feature = "exact")]
    #[inline]
    fn ln_coeff(&self) -> Result<Self, EnclosureError> {
        let l = self.val.ln()?;
        let df = self.val.recip()?;

        Ok(self.chain_rule(l, df))
    }

    #[cfg(feature = "exact")]
    #[inline]
    fn sin_coeff(&self) -> Result<Self, EnclosureError> {
        let s = self.val.sin();
        let c = self.val.cos();

        Ok(self.chain_rule(s, c))
    }

    #[cfg(feature = "exact")]
    #[inline]
    fn cos_coeff(&self) -> Result<Self, EnclosureError> {
        let c = self.val.cos();
        let neg_s = -self.val.sin();

        Ok(self.chain_rule(c, neg_s))
    }
}

/// Pure `#![no_std]` square root for non-negative finite `f64`, used only for
/// floating-point QR orthogonalization (never for certified bounds).
#[inline]
fn sqrt_f64_approx(x: f64) -> f64 {
    if x <= 0.0 || !x.is_finite() {
        return 0.0;
    }

    k::sqrt(k::Endpoint::from_float(x), false).to_float()
}

/// Dense `D x D` interval matrix alias.
type IvMatrix<const D: usize> = [[Interval<f64>; D]; D];

/// Borrowed QR-framed remainder `(Q, S)`.
type QrRem<'a, const D: usize> = (&'a [[f64; D]; D], &'a [Interval<f64>; D]);

/// Invert a `D x D` floating-point matrix via Gaussian elimination with partial
/// pivoting. Used solely to compute a heuristic preconditioner `C ≈ L^{-1}`;
/// soundness never depends on the accuracy of `C`.
fn invert_matrix_f64<const D: usize>(mat: &[[f64; D]; D]) -> Option<[[f64; D]; D]> {
    let mut a = *mat;
    let mut inv = [[0.0_f64; D]; D];
    let mut max_entry = 0.0_f64;

    for i in 0..D {
        inv[i][i] = 1.0;

        for &entry in &a[i] {
            let v = entry.abs();

            if !v.is_finite() {
                return None;
            }

            if v > max_entry {
                max_entry = v;
            }
        }
    }

    if max_entry == 0.0 {
        return None;
    }

    let pivot_tol = 1e-13 * max_entry;

    for col in 0..D {
        let mut pivot_row = col;
        let mut pivot_abs = a[col][col].abs();

        for (r, row) in a.iter().enumerate().skip(col + 1) {
            let cand = row[col].abs();

            if cand > pivot_abs {
                pivot_abs = cand;
                pivot_row = r;
            }
        }

        if !pivot_abs.is_finite() || pivot_abs <= pivot_tol {
            return None;
        }

        if pivot_row != col {
            a.swap(col, pivot_row);
            inv.swap(col, pivot_row);
        }

        let inv_diag = 1.0 / a[col][col];

        for val in &mut a[col][col..] {
            *val *= inv_diag;
        }

        for val in &mut inv[col] {
            *val *= inv_diag;
        }

        for r in 0..D {
            if r == col {
                continue;
            }

            let factor = a[r][col];

            if factor == 0.0 {
                continue;
            }

            for j in col..D {
                a[r][j] -= factor * a[col][j];
            }

            for j in 0..D {
                inv[r][j] -= factor * inv[col][j];
            }
        }
    }

    for row in &inv {
        for &v in row {
            if !v.is_finite() {
                return None;
            }
        }
    }

    Some(inv)
}

/// Identity matrix `I_D`.
#[inline]
fn identity_f64<const D: usize>() -> [[f64; D]; D] {
    core::array::from_fn(|i| core::array::from_fn(|j| if i == j { 1.0 } else { 0.0 }))
}

/// Lohner column-pivoted orthogonal QR factor `Q` of `m`, sorting columns by
/// decreasing weighted Euclidean norm `||m[:, j]||_2 * weight[j]` and running
/// twice-iterated Modified Gram–Schmidt (MGS2) with orthogonal basis completion
/// for rank-deficient columns.
fn lohner_qr_frame<const D: usize>(m: &[[f64; D]; D], weights: &[f64; D]) -> [[f64; D]; D] {
    let mut col_order: [usize; D] = core::array::from_fn(|j| j);
    let mut scores = [0.0_f64; D];

    for j in 0..D {
        let mut sq = 0.0_f64;

        for row in m {
            sq += row[j] * row[j];
        }

        let w = if weights[j].is_finite() && weights[j] > 1e-30 {
            weights[j]
        } else {
            1e-30
        };
        scores[j] = sqrt_f64_approx(sq) * w;
    }

    // Insertion sort column indices by descending Lohner score.
    for i in 1..D {
        let key = col_order[i];
        let key_score = scores[key];
        let mut pos = i;

        while pos > 0 && scores[col_order[pos - 1]] < key_score {
            col_order[pos] = col_order[pos - 1];
            pos -= 1;
        }

        col_order[pos] = key;
    }

    let mut q = [[0.0_f64; D]; D];
    let mut filled = 0_usize;

    for &src_col in &col_order {
        let mut v: [f64; D] = core::array::from_fn(|i| m[i][src_col]);

        // Two passes of Modified Gram–Schmidt for near-machine-precision orthogonality.
        for _ in 0..2 {
            for k_col in 0..filled {
                let mut dot = 0.0_f64;

                for i in 0..D {
                    dot += q[i][k_col] * v[i];
                }

                for i in 0..D {
                    v[i] -= dot * q[i][k_col];
                }
            }
        }

        let mut norm_sq = 0.0_f64;

        for &vi in &v {
            norm_sq += vi * vi;
        }

        let norm = sqrt_f64_approx(norm_sq);

        if norm.is_finite() && norm > 1e-12 {
            for i in 0..D {
                q[i][filled] = v[i] / norm;
            }

            filled += 1;
        }
    }

    // Complete any remaining orthogonal columns using canonical basis vectors.
    for axis in 0..D {
        if filled >= D {
            break;
        }

        let mut v = [0.0_f64; D];
        v[axis] = 1.0;

        for _ in 0..2 {
            for k_col in 0..filled {
                let mut dot = 0.0_f64;

                for i in 0..D {
                    dot += q[i][k_col] * v[i];
                }

                for i in 0..D {
                    v[i] -= dot * q[i][k_col];
                }
            }
        }

        let mut norm_sq = 0.0_f64;

        for &vi in &v {
            norm_sq += vi * vi;
        }

        let norm = sqrt_f64_approx(norm_sq);

        if norm.is_finite() && norm > 1e-12 {
            for i in 0..D {
                q[i][filled] = v[i] / norm;
            }

            filled += 1;
        }
    }

    if filled < D {
        return identity_f64();
    }

    q
}

/// Certified Neumann-series factor `eta >= rho / (1 - rho)` where
/// `rho = ||I - Q^T Q||_inf`. Returns `None` if `rho >= 0.1` or non-finite.
fn certified_orth_neumann_factor<const D: usize>(q: &[[f64; D]; D]) -> Option<Interval<f64>> {
    let mut q_iv = [[Interval::ZERO; D]; D];

    for i in 0..D {
        for j in 0..D {
            q_iv[i][j] = Interval::point(q[i][j]).ok()?;
        }
    }

    let mut rho = Interval::ZERO;

    for i in 0..D {
        let mut row_sum = Interval::ZERO;

        for j in 0..D {
            let mut dot = Interval::ZERO;

            for row in &q_iv {
                dot += row[i] * row[j];
            }

            let resid = if i == j { Interval::ONE - dot } else { -dot };
            let mag = resid.magnitude()?;
            row_sum += Interval::point(mag).ok()?;
        }

        if row_sum.upper()? > rho.upper()? {
            rho = row_sum;
        }
    }

    let rho_hi = rho.upper()?;

    if !rho_hi.is_finite() || rho_hi >= 0.1 {
        return None;
    }

    let rho_pt = Interval::point(rho_hi).ok()?;
    let denom = Interval::ONE - rho_pt;

    rho_pt.checked_div(denom).ok()
}

/// Certified enclosure of `Q^{-1} * vec` using `Q^T * vec` plus rigorous
/// Neumann orthogonality residual `± eta * ||Q^T * vec||_inf`.
fn apply_q_inv_vec<const D: usize>(
    q: &[[f64; D]; D],
    eta: Interval<f64>,
    v: &[Interval<f64>; D],
) -> Result<[Interval<f64>; D], EnclosureError> {
    let mut y = [Interval::ZERO; D];
    let mut max_norm = 0.0_f64;

    for j in 0..D {
        let mut acc = Interval::ZERO;

        for i in 0..D {
            acc += Interval::point(q[i][j])? * v[i];
        }

        y[j] = acc;

        let mag = acc.magnitude().ok_or(EnclosureError::OutsideDomain)?;

        if !mag.is_finite() {
            return Err(EnclosureError::OutsideDomain);
        }

        if mag > max_norm {
            max_norm = mag;
        }
    }

    let pad_hi = (eta * Interval::point(max_norm)?)
        .upper()
        .ok_or(EnclosureError::OutsideDomain)?;

    if !pad_hi.is_finite() {
        return Err(EnclosureError::OutsideDomain);
    }

    if pad_hi > 0.0 {
        let pad = Interval::from_bounds(-pad_hi, pad_hi)?;

        for slot in &mut y {
            *slot += pad;
        }
    }

    Ok(y)
}

/// Certified enclosure of `Q^{-1} * mat` (column-by-column via [`apply_q_inv_vec`]).
fn apply_q_inv_mat<const D: usize>(
    q: &[[f64; D]; D],
    eta: Interval<f64>,
    mat: &[[Interval<f64>; D]; D],
) -> Result<[[Interval<f64>; D]; D], EnclosureError> {
    let mut out = [[Interval::ZERO; D]; D];

    for col in 0..D {
        let col_vec: [Interval<f64>; D] = core::array::from_fn(|r| mat[r][col]);
        let mapped = apply_q_inv_vec(q, eta, &col_vec)?;

        for r in 0..D {
            out[r][col] = mapped[r];
        }
    }

    Ok(out)
}

/// Multiply floating-point matrix `q` by interval vector `v` in certified arithmetic.
fn mul_f64_mat_iv_vec<const D: usize>(
    q: &[[f64; D]; D],
    v: &[Interval<f64>; D],
) -> Result<[Interval<f64>; D], EnclosureError> {
    let mut out = [Interval::ZERO; D];

    for i in 0..D {
        let mut acc = Interval::ZERO;

        for j in 0..D {
            if v[j] != Interval::ZERO && q[i][j] != 0.0 {
                acc += Interval::point(q[i][j])? * v[j];
            }
        }

        out[i] = acc;
    }

    Ok(out)
}

/// Multiply interval matrix `a` by floating-point matrix `b` in certified arithmetic.
fn mul_iv_mat_f64_mat<const D: usize>(
    a: &[[Interval<f64>; D]; D],
    b: &[[f64; D]; D],
) -> Result<[[Interval<f64>; D]; D], EnclosureError> {
    let mut out = [[Interval::ZERO; D]; D];

    for i in 0..D {
        for j in 0..D {
            let mut acc = Interval::ZERO;

            for k_idx in 0..D {
                if b[k_idx][j] != 0.0 && a[i][k_idx] != Interval::ZERO {
                    acc += a[i][k_idx] * Interval::point(b[k_idx][j])?;
                }
            }

            out[i][j] = acc;
        }
    }

    Ok(out)
}

/// Multiply interval matrix `a` by interval vector `v` in certified arithmetic.
fn mul_iv_mat_iv_vec<const D: usize>(
    a: &[[Interval<f64>; D]; D],
    v: &[Interval<f64>; D],
) -> [Interval<f64>; D] {
    core::array::from_fn(|i| {
        let mut acc = Interval::ZERO;

        for j in 0..D {
            if v[j] != Interval::ZERO && a[i][j] != Interval::ZERO {
                acc += a[i][j] * v[j];
            }
        }

        acc
    })
}

/// Find a certified rough enclosure `V_B` for the variational Jacobian ODE
/// `V' = J_f(B) * V`, `V(0) = I` on `[0, h]`: `I + [0, h] * J_f(B) * V_B ⊆ V_B`.
fn find_variational_rough_enclosure<const D: usize>(
    jf_b: &[[Interval<f64>; D]; D],
    h_iv: Interval<f64>,
) -> Option<[[Interval<f64>; D]; D]> {
    let zero_to_h = Interval::ZERO.hull(h_iv);
    let mut vb: [[Interval<f64>; D]; D] = core::array::from_fn(|i| {
        core::array::from_fn(|j| {
            let id = if i == j {
                Interval::ONE
            } else {
                Interval::ZERO
            };
            id + zero_to_h * jf_b[i][j]
        })
    });

    let inflate_factors = [0.05_f64, 0.2, 0.5, 1.0, 2.0];

    for &eps_rel in &inflate_factors {
        let mut trial = vb;

        for row in &mut trial {
            for iv in row {
                let w = iv.width().unwrap_or(0.0);
                let pad = (eps_rel * w).max(1e-12);
                let pad_iv = Interval::from_bounds(-pad, pad).ok()?;
                *iv += pad_iv;
            }
        }

        let y: [[Interval<f64>; D]; D] = core::array::from_fn(|i| {
            core::array::from_fn(|j| {
                let mut sum = Interval::ZERO;

                for l in 0..D {
                    sum += jf_b[i][l] * trial[l][j];
                }

                let id = if i == j {
                    Interval::ONE
                } else {
                    Interval::ZERO
                };

                id + zero_to_h * sum
            })
        });

        let enclosed = (0..D)
            .all(|i| (0..D).all(|j| y[i][j].is_subset_of(trial[i][j]) && y[i][j].is_bounded()));

        if enclosed {
            return Some(y);
        }

        for i in 0..D {
            for j in 0..D {
                vb[i][j] = trial[i][j].hull(y[i][j]);
            }
        }
    }

    None
}

/// Compute certified enclosures `(J_end, V_tube)` of the exact flow Jacobian
/// `D Phi_h(x)` at `t = h` and `D Phi_tau(x)` across `tau ∈ [0, h]` for all
/// `x ∈ x_box`, given a verified rough enclosure `rough_b` of the trajectory.
fn compute_flow_jacobian<const D: usize, const TIME_ORD: usize, F: OdeVectorField<D>>(
    field: &F,
    x_box: &[Interval<f64>; D],
    rough_b: &[Interval<f64>; D],
    h_iv: Interval<f64>,
    inv_deg: &[Interval<f64>; TIME_ORD],
) -> Option<(IvMatrix<D>, IvMatrix<D>)> {
    // Evaluate J_f(rough_b) once via IntervalDual.
    let state_b: [FlowJet<IntervalDual<D>, 1>; D] = core::array::from_fn(|i| {
        let deriv = core::array::from_fn(|j| {
            if i == j {
                Interval::ONE
            } else {
                Interval::ZERO
            }
        });
        FlowJet::from_coeffs([IntervalDual::from_val_deriv(rough_b[i], deriv)])
    });
    let out_b = field.eval(&state_b).ok()?;
    let jf_b: [[Interval<f64>; D]; D] = core::array::from_fn(|i| out_b[i].coeffs()[0].deriv);

    let vb = find_variational_rough_enclosure(&jf_b, h_iv)?;

    // Phase 2a: Variational Lagrange remainder over (rough_b, vb).
    let mut q_coeffs: [[Option<IntervalDual<D>>; TIME_ORD]; D] = core::array::from_fn(|i| {
        core::array::from_fn(|p| {
            if p == 0 {
                Some(IntervalDual::from_val_deriv(rough_b[i], vb[i]))
            } else {
                None
            }
        })
    });

    for m in 0..TIME_ORD.saturating_sub(1) {
        let dq = eval_field_at_degree(field, &q_coeffs, m).ok()?;
        let inv = inv_deg[m];

        for i in 0..D {
            q_coeffs[i][m + 1] = Some(dq[i].scale_interval(inv));
        }
    }

    let dq_last = eval_field_at_degree(field, &q_coeffs, TIME_ORD - 1).ok()?;
    let inv_k = inv_deg[TIME_ORD - 1];
    let h_pow_k = h_iv.powi(TIME_ORD as i32).ok()?;

    let lagrange_v: [[Interval<f64>; D]; D] = core::array::from_fn(|i| {
        let scaled = dq_last[i].scale_interval(inv_k);
        core::array::from_fn(|j| scaled.deriv[j] * h_pow_k)
    });

    // Phase 2b: Variational Taylor series starting from (x_box, I).
    let mut p_coeffs: [[Option<IntervalDual<D>>; TIME_ORD]; D] = core::array::from_fn(|i| {
        core::array::from_fn(|p| {
            if p == 0 {
                let id_row = core::array::from_fn(|j| {
                    if i == j {
                        Interval::ONE
                    } else {
                        Interval::ZERO
                    }
                });
                Some(IntervalDual::from_val_deriv(x_box[i], id_row))
            } else {
                None
            }
        })
    });

    for m in 0..TIME_ORD.saturating_sub(1) {
        let dp = eval_field_at_degree(field, &p_coeffs, m).ok()?;
        let inv = inv_deg[m];

        for i in 0..D {
            p_coeffs[i][m + 1] = Some(dp[i].scale_interval(inv));
        }
    }

    let mut j_end = [[Interval::ZERO; D]; D];

    for i in 0..D {
        for j in 0..D {
            let mut acc = p_coeffs[i][0].as_ref()?.deriv[j];
            let mut h_pow = Interval::ONE;

            for coeff_opt in &p_coeffs[i][1..] {
                let coeff = coeff_opt.as_ref()?;
                h_pow *= h_iv;
                acc += coeff.deriv[j] * h_pow;
            }

            let val = acc + lagrange_v[i][j];

            if !val.is_bounded() {
                return None;
            }

            j_end[i][j] = val;
        }
    }

    Some((j_end, vb))
}

/// Apply Makino–Berz certified shrink-wrapping to absorb an external remainder
/// representation `rem_ext = Q * S` (or axis-aligned `models[i].remainder` when
/// `qr_rem` is `None`) directly into the spatial polynomial of `models`.
///
/// Returns `Some(q)` (the certified inflation factor $q \ge 1$) if the Banach
/// contraction condition $s + 2t < 1$ holds with $q \le \mathrm{max\_factor}$,
/// updating `models` in place so their remainders shrink to rounding residuals
/// (~`1e-16`). Returns `None` without modifying `models` if shrink-wrapping is
/// not certified or exceeds `max_factor`.
pub fn shrink_wrap_models<const D: usize, const ORD: usize>(
    models: &mut [MultiTaylorModel<f64, D, ORD>; D],
    max_factor: f64,
) -> Option<f64> {
    shrink_wrap_internal(models, None, max_factor)
}

/// Internal shrink-wrapper supporting an optional QR-framed remainder `(Q, S)`
/// so `C * (Q * S)` is multiplied without first box-wrapping `Q * S`.
fn shrink_wrap_internal<const D: usize, const ORD: usize>(
    models: &mut [MultiTaylorModel<f64, D, ORD>; D],
    qr_rem: Option<QrRem<'_, D>>,
    max_factor: f64,
) -> Option<f64> {
    if D == 0 || ORD == 0 || !max_factor.is_finite() || max_factor < 1.0 {
        return None;
    }

    let table = MonomialTable::for_shape::<D, ORD>();
    let count = table.count();
    let axis_lin = table.axis_linear();
    let exps_flat = table.exponents_flat();
    let deg2_start = table.deg_offsets()[2];

    // Check whether there is any non-trivial remainder to absorb.
    let mut rem_vec: [Interval<f64>; D] = core::array::from_fn(|i| models[i].remainder());
    let mut has_rem = false;

    for r in &rem_vec {
        if r.is_empty() || !r.is_bounded() {
            return None;
        }

        if r.magnitude().unwrap_or(0.0) > 0.0 {
            has_rem = true;
        }
    }

    if let Some((_, s_box)) = qr_rem {
        for s in s_box {
            if s.is_empty() || !s.is_bounded() {
                return None;
            }

            if s.magnitude().unwrap_or(0.0) > 0.0 {
                has_rem = true;
            }
        }
    }

    if !has_rem {
        return Some(1.0);
    }

    // Extract linear sensitivity matrix L[i][j] = coeff of z_j in models[i].
    let mut l_mat = [[0.0_f64; D]; D];

    for i in 0..D {
        let coeffs = models[i].coeffs();

        for j in 0..D {
            l_mat[i][j] = coeffs[axis_lin[j]];
        }
    }

    let c_mat = invert_matrix_f64(&l_mat)?;

    // Center axis-aligned remainders before computing d = ||C * rem||_inf.
    let mut shift_c0 = [0.0_f64; D];

    for i in 0..D {
        let mid = rem_vec[i].midpoint()?;

        if mid != 0.0 {
            let mid_pt = Interval::point(mid).ok()?;
            shift_c0[i] = mid;
            rem_vec[i] -= mid_pt;
        }
    }

    // Compute certified d = ||C * rem_vec + (C * Q) * S||_inf.
    let mut c_rem = mul_f64_mat_iv_vec(&c_mat, &rem_vec).ok()?;

    if let Some((q_mat, s_box)) = qr_rem {
        let cq = mul_iv_mat_f64_mat(
            &core::array::from_fn(|i| {
                core::array::from_fn(|j| Interval::point(c_mat[i][j]).unwrap_or(Interval::ZERO))
            }),
            q_mat,
        )
        .ok()?;
        let cq_s = mul_iv_mat_iv_vec(&cq, s_box);

        for i in 0..D {
            c_rem[i] += cq_s[i];
        }
    }

    let mut d = 0.0_f64;

    for iv in &c_rem {
        let mag = iv.magnitude()?;

        if !mag.is_finite() {
            return None;
        }

        if mag > d {
            d = mag;
        }
    }

    if d == 0.0 {
        return Some(1.0);
    }

    // Compute certified bounds s = sup ||h(z)||_inf and t = sup ||J_h(z)||_inf
    // where h(z) = C * (P(z) - c0) - z.
    let mut s_bound = 0.0_f64;
    let mut t_bound = 0.0_f64;

    let mut c_iv = [[Interval::ZERO; D]; D];

    for i in 0..D {
        for j in 0..D {
            c_iv[i][j] = Interval::point(c_mat[i][j]).ok()?;
        }
    }

    for (i, c_row) in c_iv.iter().enumerate() {
        let mut h_range = Interval::ZERO;
        let mut jac_row = [Interval::ZERO; D];

        // Linear residual (C * L - I)[i][j].
        for j in 0..D {
            let mut cl_ij = Interval::ZERO;

            for (k_idx, &c_ik) in c_row.iter().enumerate() {
                cl_ij += c_ik * Interval::point(l_mat[k_idx][j]).ok()?;
            }

            let lin_ij = if i == j { cl_ij - Interval::ONE } else { cl_ij };
            h_range += scale_unit_odd(lin_ij);
            jac_row[j] += lin_ij;
        }

        // Higher-order terms deg >= 2.
        for idx in deg2_start..count {
            let mut h_coeff = Interval::ZERO;

            for (k_idx, &c_ik) in c_row.iter().enumerate() {
                let ck = models[k_idx].coeffs()[idx];

                if ck != 0.0 {
                    h_coeff += c_ik * Interval::point(ck).ok()?;
                }
            }

            if h_coeff == Interval::ZERO {
                continue;
            }

            h_range += scale_by_monomial_unit(&table, idx, h_coeff);

            let exp_base = idx * D;

            for (j, jac_slot) in jac_row.iter_mut().enumerate() {
                let e = exps_flat[exp_base + j];

                if e == 0 {
                    continue;
                }

                // Partial derivative wrt z_j: e * h_coeff * z^(alpha - e_j).
                let e_iv = Interval::point(f64::from(e)).ok()?;
                let deriv_term = e_iv * h_coeff;
                let all_even_after = (0..D).all(|axis| {
                    let exp_val = if axis == j {
                        exps_flat[exp_base + axis] - 1
                    } else {
                        exps_flat[exp_base + axis]
                    };
                    (exp_val & 1) == 0
                });
                let unit_scaled = if all_even_after {
                    // Constant or all-even exponents lie in [0, 1] ⊆ [-1, 1].
                    let (lo, hi) = deriv_term.endpoints()?;
                    let z = k::zero();
                    let new_lo = if k::cmp(lo, z).is_lt() { lo } else { z };
                    let new_hi = if k::cmp(hi, z).is_gt() { hi } else { z };
                    Interval::from_endpoints(Some((new_lo, new_hi))).ok()?
                } else {
                    scale_unit_odd(deriv_term)
                };
                *jac_slot += unit_scaled;
            }
        }

        let hi_s = h_range.magnitude()?;

        if !hi_s.is_finite() {
            return None;
        }

        if hi_s > s_bound {
            s_bound = hi_s;
        }

        let mut row_l1 = Interval::ZERO;

        for j_iv in &jac_row {
            let mag = j_iv.magnitude()?;
            row_l1 += Interval::point(mag).ok()?;
        }

        let hi_t = row_l1.upper()?;

        if !hi_t.is_finite() {
            return None;
        }

        if hi_t > t_bound {
            t_bound = hi_t;
        }
    }

    // Banach fixed-point certification: 1 - s - 2t > 0, q >= 1 + d / (1 - s - 2t).
    let s_pt = Interval::point(s_bound).ok()?;
    let t_pt = Interval::point(t_bound).ok()?;
    let d_pt = Interval::point(d).ok()?;
    let two = Interval::point(2.0).ok()?;
    let denom = Interval::ONE - s_pt - two * t_pt;

    if denom.lower()? <= 0.05 {
        return None;
    }

    let q_iv = Interval::ONE + d_pt.checked_div(denom).ok()?;
    let q = q_iv.upper()?;

    if !q.is_finite() || q < 1.0 || q > max_factor {
        return None;
    }

    let q_pt = Interval::point(q).ok()?;

    // Scale non-constant polynomial coefficients by q and absorb exact rounding
    // residuals (plus shift_c0) cleanly into models[i].
    let applied = Batch::run(|batch| {
        let mut new_coeffs: [Vec<f64>; D] = core::array::from_fn(|_| Vec::with_capacity(count));
        let mut new_rems = [Interval::ZERO; D];

        for i in 0..D {
            let src = models[i].coeffs();
            let c0_iv = Interval::point(src[0]).ok()?;
            let c0_shifted = if shift_c0[i] != 0.0 {
                batch.add(c0_iv, Interval::point(shift_c0[i]).ok()?)
            } else {
                c0_iv
            };
            let c0_mid = c0_shifted.midpoint()?;
            let mut rem = batch.sub(c0_shifted, Interval::point(c0_mid).ok()?);
            new_coeffs[i].push(c0_mid);

            for (idx, &c) in src.iter().enumerate().take(count).skip(1) {
                if c == 0.0 {
                    new_coeffs[i].push(0.0);
                    continue;
                }

                let prod = batch.mul(Interval::point(c).ok()?, q_pt);
                let mid = prod.midpoint()?;
                let delta = batch.sub(prod, Interval::point(mid).ok()?);
                rem = batch.add(rem, scale_by_monomial_unit(&table, idx, delta));
                new_coeffs[i].push(mid);
            }

            new_rems[i] = rem;
        }

        Some((new_coeffs, new_rems))
    })?;

    for i in 0..D {
        models[i].coeffs_mut().copy_from_slice(&applied.0[i]);
        models[i].set_remainder(applied.1[i]);
    }

    Some(q)
}

/// Integrate an autonomous $D$-dimensional ODE $\dot{\mathbf{x}} = \mathbf{f}(\mathbf{x})$
/// using Lohner QR-preconditioning and/or Makino–Berz shrink-wrapping to
/// suppress the wrapping effect over long nonlinear horizons.
///
/// - When `options.mode == PreconditioningMode::None`, behaves identically to
///   [`super::integrate_flowpipe`].
/// - When `options.mode == PreconditioningMode::ShrinkWrap` (`ORD >= 1`),
///   applies certified Makino–Berz shrink-wrapping after every accepted step.
/// - When `options.mode == PreconditioningMode::LohnerQr`, tracks accumulated
///   remainders (and, for `ORD == 0`, the entire state parallelepiped) in a
///   column-pivoted orthogonal QR frame updated from the certified variational
///   flow Jacobian.
/// - When `options.mode == PreconditioningMode::LohnerQrShrinkWrap`, combines
///   orthogonal QR remainder framing with Makino–Berz shrink-wrapping.
///
/// # Errors
///
/// Rejects `D == 0`, `TIME_ORD == 0`, invalid options, empty/unbounded
/// `initial_box`, or step-size collapse below `options.flowpipe.min_step`.
pub fn integrate_flowpipe_preconditioned<
    const D: usize,
    const ORD: usize,
    const TIME_ORD: usize,
    F,
>(
    field: &F,
    initial_box: [Interval<f64>; D],
    options: PreconditionedFlowpipeOptions,
) -> Result<FlowpipeResult<D, ORD>, EnclosureError>
where
    F: OdeVectorField<D>,
{
    if options.mode == PreconditioningMode::None {
        return super::integrate_flowpipe::<D, ORD, TIME_ORD, F>(
            field,
            initial_box,
            options.flowpipe,
        );
    }

    if D == 0 || TIME_ORD == 0 {
        return Err(EnclosureError::OutsideDomain);
    }

    options.flowpipe.validate()?;

    if !options.shrink_wrap_max_factor.is_finite() || options.shrink_wrap_max_factor < 1.0 {
        return Err(EnclosureError::OutsideDomain);
    }

    for iv in &initial_box {
        if iv.is_empty() {
            return Err(EnclosureError::Empty);
        }

        if !iv.is_bounded() {
            return Err(EnclosureError::OutsideDomain);
        }
    }

    let mut inv_deg = [Interval::ONE; TIME_ORD];

    for (p, slot) in inv_deg.iter_mut().enumerate() {
        *slot = Interval::ONE.checked_div(Interval::point((p + 1) as f64)?)?;
    }

    let use_qr = matches!(
        options.mode,
        PreconditioningMode::LohnerQr | PreconditioningMode::LohnerQrShrinkWrap
    );
    let use_shrink = matches!(
        options.mode,
        PreconditioningMode::ShrinkWrap | PreconditioningMode::LohnerQrShrinkWrap
    ) && ORD >= 1;

    // Initialize state representation:
    //   x(t_k) ∈ P_k(z) + Q_k * S_k
    // For ORD == 0 with LohnerQr, P_0 is the exact center point and S_0 holds the
    // full centered initial box so the parallelepiped rotates cleanly with the flow.
    let mut q_frame = identity_f64::<D>();
    let mut s_box = [Interval::ZERO; D];
    let mut models: [MultiTaylorModel<f64, D, ORD>; D] = if ORD == 0 && use_qr {
        let mut init = Vec::with_capacity(D);

        for (i, &dom) in initial_box.iter().enumerate() {
            let mid = dom.midpoint().ok_or(EnclosureError::OutsideDomain)?;
            let mid_pt = Interval::point(mid)?;
            s_box[i] = dom - mid_pt;
            init.push(MultiTaylorModel::from_interval(mid_pt));
        }

        init.try_into().map_err(|_| EnclosureError::OutsideDomain)?
    } else {
        MultiTaylorModel::<f64, D, ORD>::variables(initial_box)?
    };

    let compute_enclosure = |mods: &[MultiTaylorModel<f64, D, ORD>; D],
                             q: &[[f64; D]; D],
                             s: &[Interval<f64>; D]|
     -> Result<[Interval<f64>; D], EnclosureError> {
        let qs = mul_f64_mat_iv_vec(q, s)?;

        Ok(core::array::from_fn(|i| mods[i].enclosure() + qs[i]))
    };

    let mut cur_enclosure = compute_enclosure(&models, &q_frame, &s_box)?;
    let mut segments = Vec::new();
    let mut scaled_scratch = MultiTaylorModel::<f64, D, ORD>::from_interval(Interval::ZERO);
    let mut sum_scratch = MultiTaylorModel::<f64, D, ORD>::from_interval(Interval::ZERO);

    let flow_opts = options.flowpipe;
    let mut t = 0.0_f64;
    let mut h = flow_opts
        .initial_step
        .clamp(flow_opts.min_step, flow_opts.max_step)
        .min(flow_opts.t_end);
    let mut prev_err_root: Option<f64> = None;

    for _ in 0..flow_opts.max_steps {
        if t >= flow_opts.t_end {
            break;
        }

        let rem_t = flow_opts.t_end - t;

        if h > rem_t {
            h = rem_t;
        }

        let mut rejected_this_step = false;
        let s_nonzero = use_qr && s_box.iter().any(|&iv| iv != Interval::ZERO);

        let (next_models, next_q, next_s, next_enc, tube_enc, max_rem_rad) = loop {
            let mut suggested_shrink: Option<f64> = None;
            let h_iv = Interval::point(h)?;

            if let Some(rough_b) = find_rough_enclosure(field, &cur_enclosure, h_iv) {
                // Phase 2a: Order-K Lagrange remainder over rough_b.
                let mut q_coeffs: [[Option<Interval<f64>>; TIME_ORD]; D] =
                    core::array::from_fn(|i| {
                        core::array::from_fn(|p| if p == 0 { Some(rough_b[i]) } else { None })
                    });

                let mut rem_ok = true;

                for m in 0..TIME_ORD.saturating_sub(1) {
                    let Ok(dq_m) = eval_field_at_degree(field, &q_coeffs, m) else {
                        rem_ok = false;
                        break;
                    };

                    let inv = inv_deg[m];

                    for i in 0..D {
                        q_coeffs[i][m + 1] = Some(dq_m[i] * inv);
                    }
                }

                let mut lagrange_coeff = [Interval::ZERO; D];

                if rem_ok {
                    if let Ok(dq_last) = eval_field_at_degree(field, &q_coeffs, TIME_ORD - 1) {
                        let inv_k = inv_deg[TIME_ORD - 1];

                        for i in 0..D {
                            lagrange_coeff[i] = dq_last[i] * inv_k;
                        }
                    } else {
                        rem_ok = false;
                    }
                }

                if rem_ok {
                    let h_pow_k = h_iv.powi(TIME_ORD as i32)?;
                    let rem_end: [Interval<f64>; D] =
                        core::array::from_fn(|i| lagrange_coeff[i] * h_pow_k);

                    let max_rem_rad = rem_end
                        .iter()
                        .map(|iv| iv.radius().unwrap_or(f64::INFINITY))
                        .fold(0.0_f64, f64::max);

                    let accept_rem = max_rem_rad <= flow_opts.remainder_tol
                        || h <= flow_opts.min_step * 1.000_001;

                    if accept_rem && rem_end.iter().all(|iv| iv.is_bounded()) {
                        // Phase 2b: Propagate polynomial part P_k(z) over [0, h].
                        let mut p_coeffs: [[Option<MultiTaylorModel<f64, D, ORD>>; TIME_ORD]; D] =
                            core::array::from_fn(|i| {
                                core::array::from_fn(|p| {
                                    if p == 0 {
                                        Some(models[i].clone())
                                    } else {
                                        None
                                    }
                                })
                            });

                        let mut tm_ok = true;

                        for m in 0..TIME_ORD.saturating_sub(1) {
                            let Ok(dp_m) = eval_field_at_degree(field, &p_coeffs, m) else {
                                tm_ok = false;
                                break;
                            };

                            let inv = inv_deg[m];

                            for i in 0..D {
                                p_coeffs[i][m + 1] = Some(dp_m[i].scale(inv));
                            }
                        }

                        if tm_ok {
                            let zero_to_h = Interval::ZERO.hull(h_iv);
                            let mut next_models: [MultiTaylorModel<f64, D, ORD>; D] =
                                core::array::from_fn(|_| {
                                    MultiTaylorModel::from_interval(Interval::ZERO)
                                });
                            let mut step_rem = [Interval::ZERO; D];
                            let mut tube_poly = [Interval::ZERO; D];

                            for i in 0..D {
                                let Some(mut acc) = p_coeffs[i][0].clone() else {
                                    tm_ok = false;
                                    break;
                                };
                                let mut h_pow = Interval::ONE;

                                for coeff_opt in &p_coeffs[i][1..] {
                                    let Some(coeff) = coeff_opt.as_ref() else {
                                        tm_ok = false;
                                        break;
                                    };
                                    h_pow *= h_iv;
                                    coeff.scale_into(h_pow, &mut scaled_scratch);
                                    acc.add_into(&scaled_scratch, &mut sum_scratch);
                                    core::mem::swap(&mut acc, &mut sum_scratch);
                                }

                                if !tm_ok {
                                    break;
                                }

                                if use_qr {
                                    step_rem[i] = acc.remainder() + rem_end[i];
                                    acc.set_remainder(Interval::ZERO);
                                    next_models[i] = acc;
                                } else {
                                    next_models[i] = acc.add_remainder(rem_end[i]);
                                }

                                let Some(p0) = p_coeffs[i][0].as_ref() else {
                                    tm_ok = false;
                                    break;
                                };
                                let mut tube_i = p0.enclosure();
                                let mut tau_pow = Interval::ONE;

                                for coeff_opt in &p_coeffs[i][1..] {
                                    let Some(coeff) = coeff_opt.as_ref() else {
                                        tm_ok = false;
                                        break;
                                    };
                                    tau_pow *= zero_to_h;
                                    tube_i += coeff.enclosure() * tau_pow;
                                }

                                let rem_tube =
                                    lagrange_coeff[i] * zero_to_h.powi(TIME_ORD as i32)?;
                                tube_poly[i] = tube_i + rem_tube;
                            }

                            if tm_ok {
                                // Phase 2c: Lohner QR propagation of Q_k * S_k + step_rem.
                                let mut next_q = q_frame;
                                let mut next_s = [Interval::ZERO; D];
                                let mut tube_enc = rough_b;
                                let mut qr_ok = true;

                                if use_qr {
                                    let jac_res = if s_nonzero {
                                        compute_flow_jacobian::<D, TIME_ORD, F>(
                                            field,
                                            &cur_enclosure,
                                            &rough_b,
                                            h_iv,
                                            &inv_deg,
                                        )
                                    } else {
                                        None
                                    };

                                    if s_nonzero {
                                        if let Some((j_end, v_tube)) = jac_res {
                                            // Propagate continuous tube contribution (V_tube * Q_k) * S_k.
                                            if let Ok(vq) = mul_iv_mat_f64_mat(&v_tube, &q_frame) {
                                                let tube_s = mul_iv_mat_iv_vec(&vq, &s_box);

                                                for i in 0..D {
                                                    let tight = (tube_poly[i] + tube_s[i])
                                                        .intersection(rough_b[i]);

                                                    if !tight.is_empty() {
                                                        tube_enc[i] = tight;
                                                    }
                                                }
                                            }

                                            // A = J_end * Q_k; compute column-pivoted orthogonal Q_{k+1}.
                                            if let Ok(a_mat) = mul_iv_mat_f64_mat(&j_end, &q_frame)
                                            {
                                                let mut m_mid = [[0.0_f64; D]; D];
                                                let mut weights = [0.0_f64; D];

                                                for i in 0..D {
                                                    weights[i] =
                                                        s_box[i].magnitude().unwrap_or(0.0);

                                                    for j in 0..D {
                                                        m_mid[i][j] =
                                                            a_mat[i][j].midpoint().unwrap_or(0.0);
                                                    }
                                                }

                                                let cand_q = lohner_qr_frame(&m_mid, &weights);

                                                if let Some(eta) =
                                                    certified_orth_neumann_factor(&cand_q)
                                                    && let Ok(b_mat) =
                                                        apply_q_inv_mat(&cand_q, eta, &a_mat)
                                                    && let Ok(e_q) =
                                                        apply_q_inv_vec(&cand_q, eta, &step_rem)
                                                {
                                                    let b_s = mul_iv_mat_iv_vec(&b_mat, &s_box);
                                                    let mut s_new: [Interval<f64>; D] =
                                                        core::array::from_fn(|i| b_s[i] + e_q[i]);

                                                    // Re-center s_new around zero and shift Q_{k+1} * d into P_{k+1}.coeffs[0].
                                                    let mut d_mid = [0.0_f64; D];

                                                    for i in 0..D {
                                                        if let Some(m) = s_new[i].midpoint()
                                                            && m != 0.0
                                                            && let Ok(m_pt) = Interval::point(m)
                                                        {
                                                            d_mid[i] = m;
                                                            s_new[i] -= m_pt;
                                                        }
                                                    }

                                                    let d_iv: [Interval<f64>; D] =
                                                        core::array::from_fn(|i| {
                                                            Interval::point(d_mid[i])
                                                                .unwrap_or(Interval::ZERO)
                                                        });

                                                    if let Ok(qd) =
                                                        mul_f64_mat_iv_vec(&cand_q, &d_iv)
                                                    {
                                                        let mut shift_res = [Interval::ZERO; D];

                                                        for i in 0..D {
                                                            if let Ok(c0_pt) = Interval::point(
                                                                next_models[i].coeffs()[0],
                                                            ) {
                                                                let sum_c = c0_pt + qd[i];

                                                                if let Some(m0) = sum_c.midpoint()
                                                                    && let Ok(m0_pt) =
                                                                        Interval::point(m0)
                                                                {
                                                                    next_models[i].coeffs_mut()
                                                                        [0] = m0;
                                                                    shift_res[i] = sum_c - m0_pt;
                                                                } else {
                                                                    qr_ok = false;
                                                                }
                                                            } else {
                                                                qr_ok = false;
                                                            }
                                                        }

                                                        if qr_ok
                                                            && let Ok(res_q) = apply_q_inv_vec(
                                                                &cand_q, eta, &shift_res,
                                                            )
                                                        {
                                                            for i in 0..D {
                                                                s_new[i] += res_q[i];
                                                            }
                                                        } else {
                                                            qr_ok = false;
                                                        }
                                                    } else {
                                                        qr_ok = false;
                                                    }

                                                    if qr_ok {
                                                        next_q = cand_q;
                                                        next_s = s_new;
                                                    }
                                                } else {
                                                    qr_ok = false;
                                                }
                                            } else {
                                                qr_ok = false;
                                            }
                                        } else {
                                            qr_ok = false;
                                        }
                                    } else {
                                        // S_k was identically zero: initialize QR frame cleanly from step_rem.
                                        next_q = identity_f64();
                                        next_s = step_rem;

                                        for i in 0..D {
                                            let tight = tube_poly[i].intersection(rough_b[i]);

                                            if !tight.is_empty() {
                                                tube_enc[i] = tight;
                                            }
                                        }
                                    }
                                } else {
                                    for i in 0..D {
                                        let tight = tube_poly[i].intersection(rough_b[i]);

                                        if !tight.is_empty() {
                                            tube_enc[i] = tight;
                                        }
                                    }
                                }

                                if qr_ok {
                                    // Phase 2d: Optional Makino–Berz shrink-wrapping.
                                    if use_shrink {
                                        let qr_arg = if use_qr {
                                            Some((&next_q, &next_s))
                                        } else {
                                            None
                                        };

                                        if shrink_wrap_internal(
                                            &mut next_models,
                                            qr_arg,
                                            options.shrink_wrap_max_factor,
                                        )
                                        .is_some()
                                            && use_qr
                                        {
                                            // Remainder was absorbed into next_models; move tiny rounding
                                            // residual (~1e-16) back into an identity QR remainder slot.
                                            next_q = identity_f64();

                                            for i in 0..D {
                                                next_s[i] = next_models[i].remainder();
                                                next_models[i].set_remainder(Interval::ZERO);
                                            }
                                        }
                                    }

                                    if let Ok(next_enc) =
                                        compute_enclosure(&next_models, &next_q, &next_s)
                                        && next_enc.iter().all(|iv| iv.is_bounded())
                                    {
                                        break (
                                            next_models,
                                            next_q,
                                            next_s,
                                            next_enc,
                                            tube_enc,
                                            max_rem_rad,
                                        );
                                    }
                                }
                            }
                        }
                    } else if max_rem_rad.is_finite() && max_rem_rad > flow_opts.remainder_tol {
                        let ratio = flow_opts.remainder_tol / max_rem_rad;
                        let factor = (0.85 * nth_root_f64(ratio, TIME_ORD)).clamp(0.1, 0.85);
                        suggested_shrink = Some((h * factor).max(flow_opts.min_step));
                    }
                }
            }

            if h <= flow_opts.min_step {
                return Err(EnclosureError::OutsideDomain);
            }

            rejected_this_step = true;
            prev_err_root = None;
            h = suggested_shrink.unwrap_or_else(|| (0.5 * h).max(flow_opts.min_step));
        };

        let t_next = (t + h).min(flow_opts.t_end);
        let t_interval = Interval::from_bounds(t, t_next)?;

        segments.push(FlowpipeSegment {
            t_interval,
            tube_enclosure: tube_enc,
            end_enclosure: next_enc,
        });

        models = next_models;
        q_frame = next_q;
        s_box = next_s;
        cur_enclosure = next_enc;
        t = t_next;

        if t < flow_opts.t_end {
            if max_rem_rad.is_finite() && max_rem_rad > 0.0 {
                let err_root = nth_root_f64(flow_opts.remainder_tol / max_rem_rad, TIME_ORD);
                let raw_factor = if let Some(prev_root) = prev_err_root {
                    let i_term = (0.85 * err_root).clamp(0.2, 4.0);
                    let p_term = (err_root / prev_root).clamp(0.25, 4.0);
                    nth_root_f64(pow_u32_f64(i_term, 7) * pow_u32_f64(p_term, 3), 10)
                } else {
                    0.85 * err_root
                };

                let max_grow = if rejected_this_step { 1.0 } else { 2.0 };
                let factor = raw_factor.clamp(0.5, max_grow);
                h = (h * factor).clamp(flow_opts.min_step, flow_opts.max_step);
                prev_err_root = Some(err_root);
            } else if max_rem_rad == 0.0 && !rejected_this_step {
                h = (h * 2.0).min(flow_opts.max_step);
                prev_err_root = None;
            }
        }
    }

    // Fold final QR remainder Q_k * S_k into final_models so final_models[i].enclosure()
    // rigorously encloses final_enclosure[i].
    if use_qr {
        let qs = mul_f64_mat_iv_vec(&q_frame, &s_box)?;

        for i in 0..D {
            let rem = models[i].remainder() + qs[i];
            models[i].set_remainder(rem);
        }
    }

    Ok(FlowpipeResult {
        segments,
        final_models: models,
        final_enclosure: cur_enclosure,
        t_reached: t,
        reached_t_end: t >= flow_opts.t_end,
    })
}

/// Convenience wrapper running Lohner QR-preconditioned flowpipe integration
/// (combined with Makino–Berz shrink-wrapping whenever `ORD >= 1`).
///
/// # Errors
///
/// Propagates validation and step-size errors from [`integrate_flowpipe_preconditioned`].
pub fn integrate_flowpipe_qr<const D: usize, const ORD: usize, const TIME_ORD: usize, F>(
    field: &F,
    initial_box: [Interval<f64>; D],
    options: FlowpipeOptions,
) -> Result<FlowpipeResult<D, ORD>, EnclosureError>
where
    F: OdeVectorField<D>,
{
    let mode = if ORD >= 1 {
        PreconditioningMode::LohnerQrShrinkWrap
    } else {
        PreconditioningMode::LohnerQr
    };

    integrate_flowpipe_preconditioned::<D, ORD, TIME_ORD, F>(
        field,
        initial_box,
        PreconditionedFlowpipeOptions::new(options, mode),
    )
}

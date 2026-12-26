//! Nakatsukasa–Sète–Trefethen **AAA (Adaptive Antoulas–Anderson)** barycentric
//! rational approximation for real (`f64`) and complex (`Complex64`) functions.
//!
//! Features:
//! - Greedy adaptive support-point selection with thin Householder QR +
//!   one-sided Jacobi SVD (avoiding normal-equation condition squaring),
//! - Optional **Lawson minimax IRLS** refinement (`lawson_iters > 0`),
//! - Exact barycentric evaluation and Schneider–Werner analytical derivatives,
//! - Direct **pole-residue extraction** (via Möbius-safeguarded rank-1 Schur
//!   eigenproblem + Newton pole polishing + closed-form L'Hôpital residues),
//! - Automatic **Froissart-doublet cleanup** of negligible-residue spurious poles,
//! - **Pole-stability filtering** (discard or mirror RHP poles to the LHP with
//!   linear QR residue refitting for causal passive macromodels).
//!
//! Pure `#![no_std]` (`alloc`-backed) with `#![forbid(unsafe_code)]`.

use alloc::vec;
use alloc::vec::Vec;

#[cfg(feature = "complex")]
use broomstick_complex::Complex64;
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Arithmetic as _, Elementary as _, Float as _};

use super::Error;

#[cfg(feature = "complex")]
pub use super::vector_aaa::{
    MatrixPoleResidueModel, PassivityMode, PassivityReport, VectorAaaApproximant,
};

/// Internal lightweight complex scalar so real AAA can extract complex-conjugate
/// pole pairs even when the `complex` crate feature is disabled.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct C64 {
    pub(crate) re: f64,
    pub(crate) im: f64,
}

impl C64 {
    pub(crate) const ZERO: Self = Self { re: 0.0, im: 0.0 };
    pub(crate) const ONE: Self = Self { re: 1.0, im: 0.0 };

    #[inline]
    pub(crate) const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    #[inline]
    pub(crate) const fn from_re(re: f64) -> Self {
        Self { re, im: 0.0 }
    }

    #[inline]
    pub(crate) fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }

    #[inline]
    pub(crate) fn abs_sq(self) -> f64 {
        self.re * self.re + self.im * self.im
    }

    #[inline]
    pub(crate) fn abs(self) -> f64 {
        let a = self.re.abs();
        let b = self.im.abs();
        let m = a.max(b);

        if m == 0.0 {
            0.0
        } else {
            let x = a / m;
            let y = b / m;
            m * (x * x + y * y).sqrt()
        }
    }

    #[inline]
    pub(crate) fn is_finite(self) -> bool {
        self.re.is_finite() && self.im.is_finite()
    }

    #[inline]
    pub(crate) fn add(self, rhs: Self) -> Self {
        Self::new(self.re + rhs.re, self.im + rhs.im)
    }

    #[inline]
    pub(crate) fn sub(self, rhs: Self) -> Self {
        Self::new(self.re - rhs.re, self.im - rhs.im)
    }

    #[inline]
    pub(crate) fn neg(self) -> Self {
        Self::new(-self.re, -self.im)
    }

    #[inline]
    pub(crate) fn mul(self, rhs: Self) -> Self {
        Self::new(
            self.re * rhs.re - self.im * rhs.im,
            self.re * rhs.im + self.im * rhs.re,
        )
    }

    #[inline]
    pub(crate) fn scale(self, s: f64) -> Self {
        Self::new(self.re * s, self.im * s)
    }

    #[inline]
    pub(crate) fn div(self, rhs: Self) -> Self {
        let ar = rhs.re.abs();
        let ai = rhs.im.abs();

        if ar >= ai {
            let r = rhs.im / rhs.re;
            let d = rhs.re + rhs.im * r;
            Self::new((self.re + self.im * r) / d, (self.im - self.re * r) / d)
        } else {
            let r = rhs.re / rhs.im;
            let d = rhs.im + rhs.re * r;
            Self::new((self.re * r + self.im) / d, (self.im * r - self.re) / d)
        }
    }

    #[inline]
    fn sqrt(self) -> Self {
        let r = self.abs();

        if r == 0.0 {
            return Self::ZERO;
        }

        if self.re >= 0.0 {
            let t = f64::midpoint(r, self.re).sqrt();
            Self::new(t, self.im / (2.0 * t))
        } else {
            let t = f64::midpoint(r, -self.re).sqrt();
            let im = if self.im < 0.0 { -t } else { t };
            Self::new(self.im / (2.0 * im), im)
        }
    }
}

/// Configuration for AAA rational approximation ([`AaaApproximant`] and
/// `ComplexAaaApproximant`).
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AaaOptions {
    /// Relative stopping tolerance on max sample error (default `1e-13`).
    pub tol: f64,
    /// Maximum number of barycentric support points (default `100`).
    pub max_degree: usize,
    /// Optional Lawson minimax IRLS refinement iterations (default `0`).
    pub lawson_iters: usize,
    /// Relative residue threshold for Froissart-doublet pole cleanup
    /// (`0.0` disables cleanup; default `1e-13`).
    pub cleanup_tol: f64,
    /// Maximum Froissart-doublet cleanup passes (default `3`).
    pub max_cleanup_passes: usize,
}

impl Default for AaaOptions {
    fn default() -> Self {
        Self {
            tol: 1e-13,
            max_degree: 100,
            lawson_iters: 0,
            cleanup_tol: 1e-13,
            max_cleanup_passes: 3,
        }
    }
}

impl AaaOptions {
    /// Set relative approximation tolerance.
    #[must_use]
    pub const fn with_tol(mut self, tol: f64) -> Self {
        self.tol = tol;
        self
    }

    /// Set maximum support-point count (`degree + 1`).
    #[must_use]
    pub const fn with_max_degree(mut self, max_degree: usize) -> Self {
        self.max_degree = max_degree;
        self
    }

    /// Enable Lawson minimax IRLS refinement for `iters` iterations.
    #[must_use]
    pub const fn with_lawson_iters(mut self, iters: usize) -> Self {
        self.lawson_iters = iters;
        self
    }

    /// Set Froissart-doublet cleanup residue tolerance (`0.0` disables cleanup).
    #[must_use]
    pub const fn with_cleanup_tol(mut self, cleanup_tol: f64) -> Self {
        self.cleanup_tol = cleanup_tol;
        self
    }
}

/// A single simple pole and its corresponding residue in a partial-fraction
/// expansion $\frac{r_k}{z - p_k}$.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PoleResidue {
    /// Real part of the pole $\operatorname{Re}(p_k)$.
    pub pole_re: f64,
    /// Imaginary part of the pole $\operatorname{Im}(p_k)$.
    pub pole_im: f64,
    /// Real part of the residue $\operatorname{Re}(r_k)$.
    pub res_re: f64,
    /// Imaginary part of the residue $\operatorname{Im}(r_k)$.
    pub res_im: f64,
}

impl PoleResidue {
    /// Pole magnitude $|p_k|$.
    #[inline]
    #[must_use]
    pub fn pole_abs(&self) -> f64 {
        C64::new(self.pole_re, self.pole_im).abs()
    }

    /// Residue magnitude $|r_k|$.
    #[inline]
    #[must_use]
    pub fn residue_abs(&self) -> f64 {
        C64::new(self.res_re, self.res_im).abs()
    }

    /// Whether the pole lies strictly in the open left half-plane ($\operatorname{Re}(p_k) < 0$).
    #[inline]
    #[must_use]
    pub fn is_lhp_stable(&self) -> bool {
        self.pole_re < 0.0
    }

    /// Pole as a `Complex64` when the `complex` feature is enabled.
    #[cfg(feature = "complex")]
    #[inline]
    pub const fn pole(&self) -> Complex64 {
        Complex64::new(self.pole_re, self.pole_im)
    }

    /// Residue as a `Complex64` when the `complex` feature is enabled.
    #[cfg(feature = "complex")]
    #[inline]
    pub const fn residue(&self) -> Complex64 {
        Complex64::new(self.res_re, self.res_im)
    }
}

/// Policy for enforcing left-half-plane stability ($\operatorname{Re}(p_k) < 0$)
/// on extracted rational poles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum StabilityPolicy {
    /// Discard every pole with $\operatorname{Re}(p_k) \ge 0$ and refit remaining residues.
    DiscardUnstable,
    /// Reflect every pole with $\operatorname{Re}(p_k) > 0$ across the imaginary axis
    /// ($p_k \mapsto -\operatorname{Re}(p_k) + i \operatorname{Im}(p_k)$), discard purely
    /// imaginary poles ($\operatorname{Re}(p_k) == 0$), and refit all residues linearly.
    MirrorToLhp,
}

/// Partial-fraction / pole-residue rational macromodel
/// $$H(s) = d + \sum_{k=1}^{K} \frac{r_k}{s - p_k}.$$
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct PoleResidueModel {
    /// Simple poles and residues `(p_k, r_k)`.
    pub poles_residues: Vec<PoleResidue>,
    /// Real part of the direct feedthrough constant $d$.
    pub d_re: f64,
    /// Imaginary part of the direct feedthrough constant $d$.
    pub d_im: f64,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for PoleResidueModel {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        struct RawPoleResidueModel {
            poles_residues: Vec<PoleResidue>,
            d_re: f64,
            d_im: f64,
        }

        let raw = RawPoleResidueModel::deserialize(deserializer)?;

        if !raw.d_re.is_finite()
            || !raw.d_im.is_finite()
            || raw.poles_residues.iter().any(|pr| {
                !pr.pole_re.is_finite()
                    || !pr.pole_im.is_finite()
                    || !pr.res_re.is_finite()
                    || !pr.res_im.is_finite()
            })
        {
            return Err(serde::de::Error::custom(
                "PoleResidueModel contains non-finite entries",
            ));
        }

        Ok(Self {
            poles_residues: raw.poles_residues,
            d_re: raw.d_re,
            d_im: raw.d_im,
        })
    }
}

impl PoleResidueModel {
    /// Whether every pole in the model lies strictly in the open left half-plane.
    #[must_use]
    pub fn is_stable(&self) -> bool {
        self.poles_residues.iter().all(PoleResidue::is_lhp_stable)
    }

    /// Evaluate the real part of $H(x)$ at a real point $x$ (exact for real-symmetric models).
    #[must_use]
    pub fn eval_real(&self, x: f64) -> f64 {
        let s = C64::from_re(x);
        let mut acc = C64::new(self.d_re, self.d_im);

        for pr in &self.poles_residues {
            let p = C64::new(pr.pole_re, pr.pole_im);
            let r = C64::new(pr.res_re, pr.res_im);
            acc = acc.add(r.div(s.sub(p)));
        }

        acc.re
    }

    /// Evaluate $H(s)$ at a complex frequency $s$.
    #[cfg(feature = "complex")]
    pub fn eval_complex(&self, s: Complex64) -> Complex64 {
        let sc = C64::new(s.re, s.im);
        let mut acc = C64::new(self.d_re, self.d_im);

        for pr in &self.poles_residues {
            let p = C64::new(pr.pole_re, pr.pole_im);
            let r = C64::new(pr.res_re, pr.res_im);
            acc = acc.add(r.div(sc.sub(p)));
        }

        Complex64::new(acc.re, acc.im)
    }
}

/// Smallest right singular vector of complex `m × n` matrix `a` (row-major),
/// computed via thin Householder QR (when `m > n`) followed by one-sided Jacobi SVD.
/// Avoids squaring $\kappa(A)$ and achieves full binary64 precision even on exact
/// rank-deficient rational Loewner matrices.
pub(crate) fn smallest_right_singular_vector(m: usize, n: usize, a_in: &[C64]) -> Vec<C64> {
    if n == 0 {
        return Vec::new();
    }

    if n == 1 {
        return vec![C64::ONE];
    }

    // Step 1: If m > n, reduce A to upper-triangular R (n × n) via Householder QR.
    let (rows, mut b) = if m > n {
        let mut work = a_in.to_vec();

        for k in 0..n {
            // Compute norm of column k below row k.
            let mut col_sq = 0.0_f64;

            for i in k..m {
                col_sq += work[i * n + k].abs_sq();
            }

            let norm = col_sq.sqrt();

            if norm == 0.0 || !norm.is_finite() {
                continue;
            }

            let x0 = work[k * n + k];
            let x0_abs = x0.abs();
            let alpha = if x0_abs == 0.0 {
                C64::from_re(-norm)
            } else {
                x0.scale(-norm / x0_abs)
            };

            let v0 = x0.sub(alpha);
            let mut v_sq = v0.abs_sq();

            for i in (k + 1)..m {
                v_sq += work[i * n + k].abs_sq();
            }

            if v_sq == 0.0 {
                continue;
            }

            let tau = 2.0 / v_sq;
            work[k * n + k] = alpha;

            for j in (k + 1)..n {
                let mut dot = v0.conj().mul(work[k * n + j]);

                for i in (k + 1)..m {
                    dot = dot.add(work[i * n + k].conj().mul(work[i * n + j]));
                }

                let factor = dot.scale(tau);
                work[k * n + j] = work[k * n + j].sub(v0.mul(factor));

                for i in (k + 1)..m {
                    let vi = work[i * n + k];
                    work[i * n + j] = work[i * n + j].sub(vi.mul(factor));
                }
            }

            for i in (k + 1)..m {
                work[i * n + k] = C64::ZERO;
            }
        }

        // Extract top n × n upper triangle R.
        let mut r_mat = vec![C64::ZERO; n * n];

        for i in 0..n {
            for j in i..n {
                r_mat[i * n + j] = work[i * n + j];
            }
        }

        (n, r_mat)
    } else {
        (m, a_in.to_vec())
    };

    // Step 2: One-sided Jacobi SVD on `rows × n` matrix `b`:
    // Maintain `b = R * V` and unitary `V` (`n × n`), orthogonalizing pairs of columns (p, q).
    let mut v = vec![C64::ZERO; n * n];

    for i in 0..n {
        v[i * n + i] = C64::ONE;
    }

    let max_sweeps = 40_usize;

    for _sweep in 0..max_sweeps {
        let mut converged = true;

        for p in 0..n {
            for q in (p + 1)..n {
                let mut app = 0.0_f64;
                let mut aqq = 0.0_f64;
                let mut apq = C64::ZERO;

                for i in 0..rows {
                    let bp = b[i * n + p];
                    let bq = b[i * n + q];
                    app += bp.abs_sq();
                    aqq += bq.abs_sq();
                    apq = apq.add(bp.conj().mul(bq));
                }

                let off = apq.abs();

                if off <= 1e-15 * (app * aqq).sqrt() {
                    continue;
                }

                converged = false;

                // Phase factor e^{i phi} = apq / |apq| makes off-diagonal real positive.
                let phase = apq.scale(1.0 / off);
                let tau = (aqq - app) / (2.0 * off);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                // Apply unitary 2×2 right rotation:
                // [bp', bq'] = [bp, bq] * [[c, s * phase], [-s * conj(phase), c]]
                let s_ph = phase.scale(s);
                let s_ph_conj = phase.conj().scale(s);

                for i in 0..rows {
                    let bp = b[i * n + p];
                    let bq = b[i * n + q];
                    b[i * n + p] = bp.scale(c).sub(bq.mul(s_ph_conj));
                    b[i * n + q] = bp.mul(s_ph).add(bq.scale(c));
                }

                for i in 0..n {
                    let vp = v[i * n + p];
                    let vq = v[i * n + q];
                    v[i * n + p] = vp.scale(c).sub(vq.mul(s_ph_conj));
                    v[i * n + q] = vp.mul(s_ph).add(vq.scale(c));
                }
            }
        }

        if converged {
            break;
        }
    }

    // Pick column of V corresponding to the smallest column norm of B.
    let mut best_col = 0_usize;
    let mut best_norm_sq = f64::INFINITY;

    for col in 0..n {
        let mut sq = 0.0_f64;

        for i in 0..rows {
            sq += b[i * n + col].abs_sq();
        }

        if sq < best_norm_sq {
            best_norm_sq = sq;
            best_col = col;
        }
    }

    let mut vec_out = vec![C64::ZERO; n];

    for i in 0..n {
        vec_out[i] = v[i * n + best_col];
    }

    // Normalize unit length.
    let norm = vec_out.iter().map(|c| c.abs_sq()).sum::<f64>().sqrt();

    if norm > 0.0 {
        for c in &mut vec_out {
            *c = c.scale(1.0 / norm);
        }
    }

    vec_out
}

/// Complex QR least-squares solver for overdetermined `m × n` system `A x ≈ rhs`
/// (`m >= n`), returning `None` if rank-deficient.
fn solve_complex_ls(m: usize, n: usize, a_in: &[C64], rhs_in: &[C64]) -> Option<Vec<C64>> {
    if n == 0 || m < n {
        return None;
    }

    let mut a = a_in.to_vec();
    let mut rhs = rhs_in.to_vec();

    for k in 0..n {
        let mut col_sq = 0.0_f64;

        for i in k..m {
            col_sq += a[i * n + k].abs_sq();
        }

        let norm = col_sq.sqrt();

        if !norm.is_finite() || norm <= 1e-300 {
            return None;
        }

        let x0 = a[k * n + k];
        let x0_abs = x0.abs();
        let alpha = if x0_abs == 0.0 {
            C64::from_re(-norm)
        } else {
            x0.scale(-norm / x0_abs)
        };

        let v0 = x0.sub(alpha);
        let mut v_sq = v0.abs_sq();

        for i in (k + 1)..m {
            v_sq += a[i * n + k].abs_sq();
        }

        if v_sq == 0.0 {
            continue;
        }

        let tau = 2.0 / v_sq;
        a[k * n + k] = alpha;

        for j in (k + 1)..n {
            let mut dot = v0.conj().mul(a[k * n + j]);

            for i in (k + 1)..m {
                dot = dot.add(a[i * n + k].conj().mul(a[i * n + j]));
            }

            let factor = dot.scale(tau);
            a[k * n + j] = a[k * n + j].sub(v0.mul(factor));

            for i in (k + 1)..m {
                let vi = a[i * n + k];
                a[i * n + j] = a[i * n + j].sub(vi.mul(factor));
            }
        }

        let mut rdot = v0.conj().mul(rhs[k]);

        for i in (k + 1)..m {
            rdot = rdot.add(a[i * n + k].conj().mul(rhs[i]));
        }

        let rfac = rdot.scale(tau);
        rhs[k] = rhs[k].sub(v0.mul(rfac));

        for i in (k + 1)..m {
            let vi = a[i * n + k];
            rhs[i] = rhs[i].sub(vi.mul(rfac));
        }

        for i in (k + 1)..m {
            a[i * n + k] = C64::ZERO;
        }
    }

    let mut x = vec![C64::ZERO; n];

    for k in (0..n).rev() {
        let diag = a[k * n + k];

        if diag.abs() <= 1e-14 {
            return None;
        }

        let mut s = rhs[k];

        for j in (k + 1)..n {
            s = s.sub(a[k * n + j].mul(x[j]));
        }

        let val = s.div(diag);

        if !val.is_finite() {
            return None;
        }

        x[k] = val;
    }

    Some(x)
}

/// All complex eigenvalues of an `n × n` matrix via Householder Hessenberg
/// reduction + shifted QR iteration with Wilkinson shifts.
fn complex_eigenvalues(n: usize, mat_in: &[C64]) -> Vec<C64> {
    if n == 0 {
        return Vec::new();
    }

    if n == 1 {
        return vec![mat_in[0]];
    }

    let mut h = mat_in.to_vec();

    // Step 1: Reduce H to upper Hessenberg form H <- Q^* H Q.
    for k in 0..(n.saturating_sub(2)) {
        let mut sq = 0.0_f64;

        for i in (k + 1)..n {
            sq += h[i * n + k].abs_sq();
        }

        let norm = sq.sqrt();

        if norm == 0.0 || !norm.is_finite() {
            continue;
        }

        let x0 = h[(k + 1) * n + k];
        let x0_abs = x0.abs();
        let alpha = if x0_abs == 0.0 {
            C64::from_re(-norm)
        } else {
            x0.scale(-norm / x0_abs)
        };

        let mut v = vec![C64::ZERO; n - k - 1];
        v[0] = x0.sub(alpha);

        for i in (k + 2)..n {
            v[i - k - 1] = h[i * n + k];
        }

        let v_sq: f64 = v.iter().map(|c| c.abs_sq()).sum();

        if v_sq == 0.0 {
            continue;
        }

        let tau = 2.0 / v_sq;

        // Left multiply H[k+1..n, k..n] <- (I - tau v v^*) H[k+1..n, k..n].
        for j in k..n {
            let mut dot = C64::ZERO;

            for (idx, &vi) in v.iter().enumerate() {
                dot = dot.add(vi.conj().mul(h[(k + 1 + idx) * n + j]));
            }

            let fac = dot.scale(tau);

            for (idx, &vi) in v.iter().enumerate() {
                let row = k + 1 + idx;
                h[row * n + j] = h[row * n + j].sub(vi.mul(fac));
            }
        }

        // Right multiply H[0..n, k+1..n] <- H[0..n, k+1..n] (I - tau v v^*).
        for i in 0..n {
            let mut dot = C64::ZERO;

            for (idx, &vi) in v.iter().enumerate() {
                dot = dot.add(h[i * n + (k + 1 + idx)].mul(vi));
            }

            let fac = dot.scale(tau);

            for (idx, &vi) in v.iter().enumerate() {
                let col = k + 1 + idx;
                h[i * n + col] = h[i * n + col].sub(fac.mul(vi.conj()));
            }
        }

        for i in (k + 2)..n {
            h[i * n + k] = C64::ZERO;
        }
    }

    // Step 2: Shifted Hessenberg QR iteration with deflation.
    let mut eigs = Vec::with_capacity(n);
    let mut hi = n;
    let mut iter_on_block = 0_usize;
    let max_iters = 60 * n;
    let mut cs = vec![0.0_f64; n];
    let mut sn = vec![C64::ZERO; n];

    while hi > 0 {
        if hi == 1 {
            eigs.push(h[0]);
            break;
        }

        // Check for deflation on subdiagonal h[hi - 1, hi - 2].
        let sub = h[(hi - 1) * n + (hi - 2)].abs();
        let diag_scale = h[(hi - 2) * n + (hi - 2)].abs() + h[(hi - 1) * n + (hi - 1)].abs();

        if sub <= 1e-14 * diag_scale.max(1e-300) || iter_on_block >= max_iters {
            eigs.push(h[(hi - 1) * n + (hi - 1)]);
            hi -= 1;
            iter_on_block = 0;
            continue;
        }

        // Find active unreduced block [lo..hi].
        let mut lo = hi - 1;

        while lo > 0 {
            let s = h[lo * n + (lo - 1)].abs();
            let d = h[(lo - 1) * n + (lo - 1)].abs() + h[lo * n + lo].abs();

            if s <= 1e-14 * d.max(1e-300) {
                h[lo * n + (lo - 1)] = C64::ZERO;
                break;
            }

            lo -= 1;
        }

        // Wilkinson shift: eigenvalue of trailing 2×2 closest to h[hi-1, hi-1].
        let shift = if iter_on_block > 0 && iter_on_block.is_multiple_of(15) {
            // Exceptional shift to break periodic symmetry cycles.
            let mag = h[(hi - 1) * n + (hi - 2)].abs() + h[(hi - 2) * n + (hi - 2)].abs() + 1.0;
            C64::new(0.75 * mag, 0.4375 * mag)
        } else {
            let a = h[(hi - 2) * n + (hi - 2)];
            let b = h[(hi - 2) * n + (hi - 1)];
            let c = h[(hi - 1) * n + (hi - 2)];
            let d = h[(hi - 1) * n + (hi - 1)];
            let tr = a.add(d);
            let diff = a.sub(d);
            let disc = diff.mul(diff).add(b.mul(c).scale(4.0)).sqrt();
            let l1 = tr.add(disc).scale(0.5);
            let l2 = tr.sub(disc).scale(0.5);

            if l1.sub(d).abs() <= l2.sub(d).abs() {
                l1
            } else {
                l2
            }
        };

        // Shift H[lo..hi, lo..hi] -= shift * I.
        for i in lo..hi {
            h[i * n + i] = h[i * n + i].sub(shift);
        }

        // Givens QR factorization of upper Hessenberg block [lo..hi].
        for k in lo..(hi - 1) {
            let x = h[k * n + k];
            let y = h[(k + 1) * n + k];
            let r = (x.abs_sq() + y.abs_sq()).sqrt();

            if r == 0.0 {
                cs[k] = 1.0;
                sn[k] = C64::ZERO;
                continue;
            }

            // Unitary Givens G = [[c, s], [-conj(s), c]] with real c >= 0:
            // G * [x; y] = [r * e^{i theta}; 0] where c = |x|/r, s = (x/|x|) * conj(y)/r.
            let x_abs = x.abs();

            let (c, s) = if x_abs == 0.0 {
                (0.0, y.conj().scale(1.0 / r))
            } else {
                let phase = x.scale(1.0 / x_abs);
                (x_abs / r, phase.mul(y.conj()).scale(1.0 / r))
            };

            cs[k] = c;
            sn[k] = s;

            // Left multiply rows (k, k+1) on columns k..hi.
            for j in k..hi {
                let hk = h[k * n + j];
                let hk1 = h[(k + 1) * n + j];
                h[k * n + j] = hk.scale(c).add(s.mul(hk1));
                h[(k + 1) * n + j] = hk1.scale(c).sub(s.conj().mul(hk));
            }

            h[(k + 1) * n + k] = C64::ZERO;
        }

        // Right multiply by G_k^* on columns (k, k+1) for rows lo..=min(k+2, hi-1).
        for k in lo..(hi - 1) {
            let c = cs[k];
            let s = sn[k];
            let row_end = (k + 2).min(hi - 1);

            for i in lo..=row_end {
                let hk = h[i * n + k];
                let hk1 = h[i * n + (k + 1)];
                h[i * n + k] = hk.scale(c).add(hk1.mul(s.conj()));
                h[i * n + (k + 1)] = hk1.scale(c).sub(hk.mul(s));
            }
        }

        // Restore shift H[lo..hi, lo..hi] += shift * I.
        for i in lo..hi {
            h[i * n + i] = h[i * n + i].add(shift);
        }

        iter_on_block += 1;
    }

    eigs
}

/// Evaluate general complex barycentric rational function
/// $r(z) = \frac{\sum \alpha_j / (z - s_j)}{\sum \beta_j / (z - s_j)}$ and its
/// exact Schneider–Werner derivative $r'(z)$.
fn eval_barycentric_c64(nodes: &[C64], num_w: &[C64], den_w: &[C64], z: C64) -> (C64, C64) {
    let m = nodes.len();

    if m == 0 {
        return (C64::ZERO, C64::ZERO);
    }

    // Check for exact match with a support node s_k.
    for k in 0..m {
        if z.sub(nodes[k]).abs() == 0.0 {
            if den_w[k].abs() == 0.0 {
                return (C64::new(f64::NAN, f64::NAN), C64::new(f64::NAN, f64::NAN));
            }

            let val = num_w[k].div(den_w[k]);
            let mut sum = C64::ZERO;

            for j in 0..m {
                if j != k {
                    let diff = nodes[k].sub(nodes[j]);
                    sum = sum.add(num_w[j].sub(val.mul(den_w[j])).div(diff));
                }
            }

            let deriv = sum.div(den_w[k]);
            return (val, deriv);
        }
    }

    let mut num = C64::ZERO;
    let mut den = C64::ZERO;

    for j in 0..m {
        let inv = C64::ONE.div(z.sub(nodes[j]));
        num = num.add(num_w[j].mul(inv));
        den = den.add(den_w[j].mul(inv));
    }

    let val = num.div(den);
    let mut dnum = C64::ZERO;

    for j in 0..m {
        let inv = C64::ONE.div(z.sub(nodes[j]));
        let inv2 = inv.mul(inv);
        dnum = dnum.sub(num_w[j].sub(val.mul(den_w[j])).mul(inv2));
    }

    let deriv = dnum.div(den);

    (val, deriv)
}

/// Extract all finite simple poles and exact L'Hôpital residues of the
/// barycentric rational function $r(z) = \frac{\sum \alpha_j / (z - s_j)}{\sum \beta_j / (z - s_j)}$.
fn extract_poles_residues_c64(nodes: &[C64], num_w: &[C64], den_w: &[C64]) -> Vec<PoleResidue> {
    // Filter out zero denominator weights.
    let mut active_s = Vec::with_capacity(nodes.len());
    let mut active_b = Vec::with_capacity(nodes.len());
    let max_b = den_w.iter().map(|b| b.abs()).fold(0.0_f64, f64::max);

    if max_b == 0.0 {
        return Vec::new();
    }

    for (&s, &b) in nodes.iter().zip(den_w.iter()) {
        if b.abs() > 1e-15 * max_b {
            active_s.push(s);
            active_b.push(b);
        }
    }

    let m = active_s.len();

    if m < 2 {
        return Vec::new();
    }

    // Check sum of weights; if near zero, use a Möbius shift z = z0 + 1 / tau so
    // poles at infinity move cleanly to tau = 0 and sum(b_hat) != 0.
    let sum_b = active_b.iter().copied().fold(C64::ZERO, C64::add);
    let sum_abs_b: f64 = active_b.iter().map(|b| b.abs()).sum();
    let use_mobius = sum_b.abs() <= 1e-7 * sum_abs_b;

    let mut raw_poles = Vec::with_capacity(m - 1);

    if !use_mobius {
        let eigs = solve_barycentric_zero_matrix(&active_s, &active_b, sum_b);
        raw_poles.extend(eigs);
    } else {
        // Choose shift z0 well away from all support nodes where D(z0) != 0.
        let mean_s = active_s
            .iter()
            .copied()
            .fold(C64::ZERO, C64::add)
            .scale(1.0 / (m as f64));
        let diam = active_s
            .iter()
            .map(|&s| s.sub(mean_s).abs())
            .fold(1.0_f64, f64::max);
        let z0 = mean_s.add(C64::new(1.73 * diam + 1.0, 1.37 * diam + 0.5));

        let mut s_hat = Vec::with_capacity(m);
        let mut b_hat = Vec::with_capacity(m);

        for (&s, &b) in active_s.iter().zip(active_b.iter()) {
            let sh = C64::ONE.div(s.sub(z0));
            s_hat.push(sh);
            b_hat.push(b.mul(sh));
        }

        let sum_bh = b_hat.iter().copied().fold(C64::ZERO, C64::add);
        let max_sh = s_hat.iter().map(|s| s.abs()).fold(0.0_f64, f64::max);

        if sum_bh.abs() > 1e-14 * max_sh * sum_abs_b {
            let taus = solve_barycentric_zero_matrix(&s_hat, &b_hat, sum_bh);

            for tau in taus {
                if tau.abs() > 1e-11 * max_sh {
                    raw_poles.push(z0.add(C64::ONE.div(tau)));
                }
            }
        }
    }

    // Polish each finite pole with up to 3 Newton steps on D(p) = 0, then compute
    // exact L'Hôpital residue Res(r, p) = N(p) / D'(p).
    let mut out = Vec::with_capacity(raw_poles.len());

    for mut p in raw_poles {
        if !p.is_finite() {
            continue;
        }

        for _ in 0..3 {
            let mut d_val = C64::ZERO;
            let mut d_prime = C64::ZERO;
            let mut hit_node = false;

            for (&s, &b) in nodes.iter().zip(den_w.iter()) {
                let diff = p.sub(s);

                if diff.abs() == 0.0 {
                    hit_node = true;
                    break;
                }

                let inv = C64::ONE.div(diff);
                d_val = d_val.add(b.mul(inv));
                d_prime = d_prime.sub(b.mul(inv).mul(inv));
            }

            if hit_node || d_prime.abs() == 0.0 {
                break;
            }

            let step = d_val.div(d_prime);

            if !step.is_finite() {
                break;
            }

            p = p.sub(step);

            if step.abs() <= 1e-14 * p.abs().max(1.0) {
                break;
            }
        }

        // Evaluate N(p) and D'(p) at polished pole p.
        let mut num = C64::ZERO;
        let mut d_prime = C64::ZERO;
        let mut hit_node = false;

        for j in 0..nodes.len() {
            let diff = p.sub(nodes[j]);

            if diff.abs() == 0.0 {
                hit_node = true;
                break;
            }

            let inv = C64::ONE.div(diff);
            num = num.add(num_w[j].mul(inv));
            d_prime = d_prime.sub(den_w[j].mul(inv).mul(inv));
        }

        if hit_node || d_prime.abs() == 0.0 {
            continue;
        }

        let res = num.div(d_prime);

        if res.is_finite() {
            out.push(PoleResidue {
                pole_re: p.re,
                pole_im: p.im,
                res_re: res.re,
                res_im: res.im,
            });
        }
    }

    out
}

/// Deflate the trivial zero eigenvalue of $M = \operatorname{diag}(s) - \tilde{\beta} s^\top$
/// (where $\sum \tilde{\beta}_j = 1$) via one Householder reflection mapping $\mathbf{1}$
/// to $\sqrt{m} e_1$, returning the exact $m - 1$ eigenvalues of the deflated $(m - 1) \times (m - 1)$
/// trailing block.
pub(crate) fn solve_barycentric_zero_matrix(s: &[C64], b: &[C64], sum_b: C64) -> Vec<C64> {
    let m = s.len();
    let k = m - 1;
    let mut mat = vec![C64::ZERO; m * m];

    for i in 0..m {
        let bt = b[i].div(sum_b);

        for j in 0..m {
            let mut val = bt.mul(s[j]).neg();

            if i == j {
                val = val.add(s[i]);
            }

            mat[i * m + j] = val;
        }
    }

    // Real Householder reflection H = I - tau * v * v^T mapping (1, ..., 1)^T -> -sqrt(m) e_0.
    let sqrt_m = (m as f64).sqrt();
    let mut v = vec![1.0_f64; m];
    v[0] = 1.0 + sqrt_m;
    let v_sq: f64 = v.iter().map(|&x| x * x).sum();
    let tau = 2.0 / v_sq;

    // Left multiply mat <- H * mat.
    for j in 0..m {
        let mut dot = C64::ZERO;

        for (i, &vi) in v.iter().enumerate() {
            dot = dot.add(mat[i * m + j].scale(vi));
        }

        let fac = dot.scale(tau);

        for (i, &vi) in v.iter().enumerate() {
            mat[i * m + j] = mat[i * m + j].sub(fac.scale(vi));
        }
    }

    // Right multiply mat <- mat * H.
    for i in 0..m {
        let mut dot = C64::ZERO;

        for (j, &vj) in v.iter().enumerate() {
            dot = dot.add(mat[i * m + j].scale(vj));
        }

        let fac = dot.scale(tau);

        for (j, &vj) in v.iter().enumerate() {
            mat[i * m + j] = mat[i * m + j].sub(fac.scale(vj));
        }
    }

    // Extract bottom-right (m - 1) × (m - 1) block.
    let mut sub = vec![C64::ZERO; k * k];

    for i in 0..k {
        for j in 0..k {
            sub[i * k + j] = mat[(i + 1) * m + (j + 1)];
        }
    }

    complex_eigenvalues(k, &sub)
}

/// Core complex AAA fitting kernel shared by both real `AaaApproximant` and
/// complex `ComplexAaaApproximant`.
struct AaaCore {
    nodes: Vec<C64>,
    num_weights: Vec<C64>,
    den_weights: Vec<C64>,
    max_error: f64,
}

fn fit_aaa_core(z: &[C64], f: &[C64], options: AaaOptions) -> Result<AaaCore, Error> {
    let n = z.len();

    if n < 2 || n != f.len() {
        return Err(Error::SampleCount {
            expected: n.max(2),
            actual: f.len(),
        });
    }

    if !options.tol.is_finite()
        || options.tol < 0.0
        || !options.cleanup_tol.is_finite()
        || options.cleanup_tol < 0.0
        || options.max_degree == 0
    {
        return Err(Error::Shape);
    }

    for (idx, (&zi, &fi)) in z.iter().zip(f.iter()).enumerate() {
        if !zi.is_finite() || !fi.is_finite() {
            return Err(Error::NonFiniteSample { index: idx });
        }
    }

    let f_scale = f.iter().map(|c| c.abs()).fold(0.0_f64, f64::max);

    if f_scale == 0.0 {
        return Ok(AaaCore {
            nodes: vec![z[0]],
            num_weights: vec![C64::ZERO],
            den_weights: vec![C64::ONE],
            max_error: 0.0,
        });
    }

    let tol_abs = options.tol * f_scale;
    let max_m = options.max_degree.min(n / 2).max(1);

    // Deduplicate support selection by index into z/f.
    let mut is_support = vec![false; n];
    let mut support_idx: Vec<usize> = Vec::with_capacity(max_m);

    // Initial constant approximant = mean(f).
    let mean_f = f
        .iter()
        .copied()
        .fold(C64::ZERO, C64::add)
        .scale(1.0 / (n as f64));
    let mut r_vals = vec![mean_f; n];

    let mut nodes: Vec<C64> = Vec::with_capacity(max_m);
    let mut f_sup: Vec<C64> = Vec::with_capacity(max_m);
    let mut weights: Vec<C64> = Vec::new();
    let mut max_err = f64::INFINITY;

    for _step in 0..max_m {
        // Select non-support sample with largest residual |f_i - r(z_i)|.
        let mut best_i = None;
        let mut best_err = -1.0_f64;

        for i in 0..n {
            if is_support[i] {
                continue;
            }

            let err = f[i].sub(r_vals[i]).abs();

            if err > best_err {
                best_err = err;
                best_i = Some(i);
            }
        }

        let Some(pick) = best_i else {
            break;
        };

        // Also skip duplicate z coordinates if any exist.
        if nodes.iter().any(|&s| s.sub(z[pick]).abs() == 0.0) {
            is_support[pick] = true;
            continue;
        }

        is_support[pick] = true;
        support_idx.push(pick);
        nodes.push(z[pick]);
        f_sup.push(f[pick]);

        let m = nodes.len();
        let test_idx: Vec<usize> = (0..n).filter(|&i| !is_support[i]).collect();

        if test_idx.is_empty() {
            weights = vec![C64::ONE; m];
            max_err = 0.0;
            break;
        }

        // Build (M - m) × m Loewner matrix A_{ij} = (f_i - f_{s_j}) / (z_i - s_j).
        let rows = test_idx.len();
        let mut loewner = vec![C64::ZERO; rows * m];

        for (r, &ti) in test_idx.iter().enumerate() {
            for c in 0..m {
                loewner[r * m + c] = f[ti].sub(f_sup[c]).div(z[ti].sub(nodes[c]));
            }
        }

        weights = smallest_right_singular_vector(rows, m, &loewner);

        // Evaluate r(z_i) on all test points and compute max error.
        max_err = 0.0_f64;

        for &ti in &test_idx {
            let mut num = C64::ZERO;
            let mut den = C64::ZERO;

            for c in 0..m {
                let term = weights[c].div(z[ti].sub(nodes[c]));
                den = den.add(term);
                num = num.add(term.mul(f_sup[c]));
            }

            let val = if den.abs() == 0.0 {
                f[ti]
            } else {
                num.div(den)
            };
            r_vals[ti] = val;
            let err = f[ti].sub(val).abs();

            if err > max_err {
                max_err = err;
            }
        }

        for &si in &support_idx {
            r_vals[si] = f[si];
        }

        if max_err <= tol_abs {
            break;
        }
    }

    let mut num_w: Vec<C64> = weights
        .iter()
        .zip(f_sup.iter())
        .map(|(&w, &fv)| w.mul(fv))
        .collect();
    let mut den_w = weights;

    // Froissart-doublet cleanup: detect poles with negligible residues and remove
    // their nearest support point, accepting the cleanup pass only if the refit
    // preserves approximation accuracy (avoiding removal of genuine exponentially
    // clustered branch-cut poles such as those of sqrt(x) near x = 0).
    if options.cleanup_tol > 0.0 && nodes.len() >= 2 {
        let res_thresh = options.cleanup_tol * f_scale;

        for _pass in 0..options.max_cleanup_passes {
            if nodes.len() < 2 {
                break;
            }

            let prs = extract_poles_residues_c64(&nodes, &num_w, &den_w);
            let mut bad_support: Vec<usize> = Vec::new();

            for pr in &prs {
                if pr.residue_abs() < res_thresh {
                    let pole = C64::new(pr.pole_re, pr.pole_im);
                    let mut nearest = 0_usize;
                    let mut best_d = f64::INFINITY;

                    for (j, &sj) in nodes.iter().enumerate() {
                        let d = pole.sub(sj).abs();

                        if d < best_d {
                            best_d = d;
                            nearest = j;
                        }
                    }

                    if !bad_support.contains(&nearest) {
                        bad_support.push(nearest);
                    }
                }
            }

            if bad_support.is_empty() || bad_support.len() >= nodes.len() {
                break;
            }

            // Build candidate reduced support set before committing.
            let mut cand_is_support = is_support.clone();
            let mut cand_support_idx = support_idx.clone();
            let mut cand_nodes = nodes.clone();
            let mut cand_f_sup = f_sup.clone();

            bad_support.sort_unstable_by(|a, b| b.cmp(a));

            for idx in bad_support {
                let orig = cand_support_idx.remove(idx);
                cand_is_support[orig] = false;
                cand_nodes.remove(idx);
                cand_f_sup.remove(idx);
            }

            let m = cand_nodes.len();
            let test_idx: Vec<usize> = (0..n).filter(|&i| !cand_is_support[i]).collect();

            if test_idx.is_empty() || m == 0 {
                break;
            }

            let rows = test_idx.len();
            let mut loewner = vec![C64::ZERO; rows * m];

            for (r, &ti) in test_idx.iter().enumerate() {
                for c in 0..m {
                    loewner[r * m + c] = f[ti].sub(cand_f_sup[c]).div(z[ti].sub(cand_nodes[c]));
                }
            }

            let cand_den_w = smallest_right_singular_vector(rows, m, &loewner);
            let cand_num_w: Vec<C64> = cand_den_w
                .iter()
                .zip(cand_f_sup.iter())
                .map(|(&w, &fv)| w.mul(fv))
                .collect();

            let mut cand_err = 0.0_f64;

            for i in 0..n {
                let (v, _) = eval_barycentric_c64(&cand_nodes, &cand_num_w, &cand_den_w, z[i]);
                let e = f[i].sub(v).abs();

                if !e.is_finite() {
                    cand_err = f64::INFINITY;
                    break;
                }

                if e > cand_err {
                    cand_err = e;
                }
            }

            // Commit cleanup only if approximation quality is preserved.
            if cand_err <= (10.0 * max_err).max(10.0 * tol_abs) {
                is_support = cand_is_support;
                support_idx = cand_support_idx;
                nodes = cand_nodes;
                f_sup = cand_f_sup;
                den_w = cand_den_w;
                num_w = cand_num_w;
                max_err = cand_err;
            } else {
                break;
            }
        }
    }

    // Optional Lawson minimax IRLS refinement (Nakatsukasa & Trefethen 2020):
    // relaxes num_w independently of den_w * f_sup to drive down L_inf error.
    if options.lawson_iters > 0 && nodes.len() >= 2 && n > 2 * nodes.len() {
        let m = nodes.len();
        let test_idx: Vec<usize> = (0..n).filter(|&i| !is_support[i]).collect();
        let rows = test_idx.len();

        if rows >= 2 * m {
            // Precompute unweighted Cauchy matrix C[r, j] = 1 / (z_r - s_j).
            let mut cauchy = vec![C64::ZERO; rows * m];

            for (r, &ti) in test_idx.iter().enumerate() {
                for c in 0..m {
                    cauchy[r * m + c] = C64::ONE.div(z[ti].sub(nodes[c]));
                }
            }

            let mut d_weights = vec![1.0 / (rows as f64); rows];
            let mut best_num = num_w.clone();
            let mut best_den = den_w.clone();
            let mut best_linf = max_err;
            let mut mat = vec![C64::ZERO; rows * (2 * m)];

            for _iter in 0..options.lawson_iters {
                // Build weighted linearized matrix W^{1/2} [ C, -diag(f) * C ] * [alpha; beta] ≈ 0.
                for (r, &ti) in test_idx.iter().enumerate() {
                    let sw = d_weights[r].sqrt();
                    let fr = f[ti];

                    for c in 0..m {
                        let cr = cauchy[r * m + c].scale(sw);
                        mat[r * (2 * m) + c] = cr;
                        mat[r * (2 * m) + (m + c)] = fr.mul(cr).neg();
                    }
                }

                let sol = smallest_right_singular_vector(rows, 2 * m, &mat);
                let cand_num = &sol[0..m];
                let cand_den = &sol[m..(2 * m)];

                // Evaluate candidate error on all sample points and update IRLS weights.
                let mut cand_linf = 0.0_f64;
                let mut sum_dw = 0.0_f64;

                for (r, &ti) in test_idx.iter().enumerate() {
                    let (v, _) = eval_barycentric_c64(&nodes, cand_num, cand_den, z[ti]);
                    let err = f[ti].sub(v).abs();

                    if !err.is_finite() {
                        cand_linf = f64::INFINITY;
                        break;
                    }

                    if err > cand_linf {
                        cand_linf = err;
                    }

                    d_weights[r] *= err.max(1e-16 * f_scale);
                    sum_dw += d_weights[r];
                }

                if !cand_linf.is_finite() || sum_dw == 0.0 {
                    break;
                }

                // Also check support nodes since Lawson relaxes exact interpolation.
                for &si in &support_idx {
                    let (v, _) = eval_barycentric_c64(&nodes, cand_num, cand_den, z[si]);
                    let err = f[si].sub(v).abs();

                    if !err.is_finite() {
                        cand_linf = f64::INFINITY;
                        break;
                    }

                    if err > cand_linf {
                        cand_linf = err;
                    }
                }

                if cand_linf < best_linf {
                    best_linf = cand_linf;
                    best_num.copy_from_slice(cand_num);
                    best_den.copy_from_slice(cand_den);
                }

                for dw in &mut d_weights {
                    *dw /= sum_dw;
                }
            }

            num_w = best_num;
            den_w = best_den;
            max_err = best_linf;
        }
    }

    Ok(AaaCore {
        nodes,
        num_weights: num_w,
        den_weights: den_w,
        max_error: max_err,
    })
}

/// Filter poles by LHP stability policy and linearly refit `(d, r_1, ..., r_K)`
/// against `(sample_z, sample_f)` via complex QR least squares.
fn build_stable_pole_residue_model(
    raw_prs: &[PoleResidue],
    sample_z: &[C64],
    sample_f: &[C64],
    policy: StabilityPolicy,
) -> Result<PoleResidueModel, Error> {
    if sample_z.is_empty() || sample_z.len() != sample_f.len() {
        return Err(Error::SampleCount {
            expected: sample_z.len().max(1),
            actual: sample_f.len(),
        });
    }

    let mut poles: Vec<C64> = Vec::with_capacity(raw_prs.len());

    for pr in raw_prs {
        let p = match policy {
            StabilityPolicy::DiscardUnstable => {
                if pr.pole_re < 0.0 {
                    C64::new(pr.pole_re, pr.pole_im)
                } else {
                    continue;
                }
            }
            StabilityPolicy::MirrorToLhp => {
                if pr.pole_re < 0.0 {
                    C64::new(pr.pole_re, pr.pole_im)
                } else if pr.pole_re > 0.0 {
                    C64::new(-pr.pole_re, pr.pole_im)
                } else {
                    continue;
                }
            }
        };

        // Deduplicate closely colliding mirrored poles.
        if !poles
            .iter()
            .any(|&q| q.sub(p).abs() <= 1e-10 * p.abs().max(1.0))
        {
            poles.push(p);
        }
    }

    let k = poles.len();
    let m = sample_z.len();
    let cols = k + 1;

    if m < cols {
        return Err(Error::SampleCount {
            expected: cols,
            actual: m,
        });
    }

    // Build m × (k + 1) Cauchy design matrix [ 1, 1/(z_i - p_1), ..., 1/(z_i - p_k) ].
    let mut a = vec![C64::ZERO; m * cols];

    for (i, &zi) in sample_z.iter().enumerate() {
        a[i * cols] = C64::ONE;

        for (j, &pj) in poles.iter().enumerate() {
            let diff = zi.sub(pj);

            if diff.abs() == 0.0 {
                return Err(Error::NonFinite);
            }

            a[i * cols + (j + 1)] = C64::ONE.div(diff);
        }
    }

    let Some(sol) = solve_complex_ls(m, cols, &a, sample_f) else {
        return Err(Error::NonFinite);
    };

    let d_term = sol[0];
    let mut poles_residues = Vec::with_capacity(k);

    for (j, &pj) in poles.iter().enumerate() {
        let rj = sol[j + 1];
        poles_residues.push(PoleResidue {
            pole_re: pj.re,
            pole_im: pj.im,
            res_re: rj.re,
            res_im: rj.im,
        });
    }

    Ok(PoleResidueModel {
        poles_residues,
        d_re: d_term.re,
        d_im: d_term.im,
    })
}

/// Real-valued AAA barycentric rational approximant
/// $$r(x) = \frac{\sum_{j=1}^m \frac{\alpha_j}{x - s_j}}{\sum_{j=1}^m \frac{\beta_j}{x - s_j}}.$$
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct AaaApproximant {
    nodes: Vec<f64>,
    num_weights: Vec<f64>,
    den_weights: Vec<f64>,
    max_error: f64,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for AaaApproximant {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        struct RawAaa {
            nodes: Vec<f64>,
            num_weights: Vec<f64>,
            den_weights: Vec<f64>,
            max_error: f64,
        }

        let raw = RawAaa::deserialize(deserializer)?;

        if raw.nodes.is_empty()
            || raw.num_weights.len() != raw.nodes.len()
            || raw.den_weights.len() != raw.nodes.len()
        {
            return Err(serde::de::Error::custom(
                "AaaApproximant requires matching non-empty support and weight lengths",
            ));
        }

        if !raw.max_error.is_finite()
            || raw.max_error < 0.0
            || !raw.nodes.iter().all(|v| v.is_finite())
            || !raw.num_weights.iter().all(|v| v.is_finite())
            || !raw.den_weights.iter().all(|v| v.is_finite())
        {
            return Err(serde::de::Error::custom(
                "AaaApproximant contains non-finite values",
            ));
        }

        Ok(Self {
            nodes: raw.nodes,
            num_weights: raw.num_weights,
            den_weights: raw.den_weights,
            max_error: raw.max_error,
        })
    }
}

impl AaaApproximant {
    /// Fit a real AAA barycentric rational approximant to sample pairs `(x, y)`.
    ///
    /// # Errors
    ///
    /// Rejects fewer than 2 samples, mismatched slice lengths, non-finite samples,
    /// or invalid [`AaaOptions`].
    pub fn fit(x: &[f64], y: &[f64], options: AaaOptions) -> Result<Self, Error> {
        let zc: Vec<C64> = x.iter().map(|&v| C64::from_re(v)).collect();
        let fc: Vec<C64> = y.iter().map(|&v| C64::from_re(v)).collect();
        let core = fit_aaa_core(&zc, &fc, options)?;

        // Rotate global complex phase of (num_w, den_w) so real-data weights are purely real.
        let mut best_phase = C64::ONE;
        let mut best_mag = 0.0_f64;

        for &w in &core.den_weights {
            let a = w.abs();

            if a > best_mag {
                best_mag = a;
                best_phase = w.conj().scale(1.0 / a);
            }
        }

        let nodes: Vec<f64> = core.nodes.iter().map(|c| c.re).collect();
        let num_weights: Vec<f64> = core
            .num_weights
            .iter()
            .map(|c| c.mul(best_phase).re)
            .collect();
        let den_weights: Vec<f64> = core
            .den_weights
            .iter()
            .map(|c| c.mul(best_phase).re)
            .collect();

        Ok(Self {
            nodes,
            num_weights,
            den_weights,
            max_error: core.max_error,
        })
    }

    /// Number of support points $m$ (rational type at most $(m - 1, m - 1)$).
    #[inline]
    #[must_use]
    pub fn support_count(&self) -> usize {
        self.nodes.len()
    }

    /// Rational degree $m - 1$.
    #[inline]
    #[must_use]
    pub fn degree(&self) -> usize {
        self.nodes.len().saturating_sub(1)
    }

    /// Support nodes $s_1, \dots, s_m$.
    #[inline]
    #[must_use]
    pub fn support_nodes(&self) -> &[f64] {
        &self.nodes
    }

    /// Barycentric denominator weights $\beta_1, \dots, \beta_m$.
    #[inline]
    #[must_use]
    pub fn weights(&self) -> &[f64] {
        &self.den_weights
    }

    /// Maximum sample approximation error achieved during fitting.
    #[inline]
    #[must_use]
    pub const fn max_error(&self) -> f64 {
        self.max_error
    }

    /// Evaluate $r(x)$ at real coordinate `x` with zero heap allocation.
    ///
    /// # Errors
    ///
    /// Rejects non-finite inputs or pole hits.
    pub fn eval(&self, x: f64) -> Result<f64, Error> {
        if !x.is_finite() {
            return Err(Error::NonFinite);
        }

        let m = self.nodes.len();

        for k in 0..m {
            if x == self.nodes[k] {
                let v = self.num_weights[k] / self.den_weights[k];
                return if v.is_finite() {
                    Ok(v)
                } else {
                    Err(Error::NonFinite)
                };
            }
        }

        let mut num = 0.0_f64;
        let mut den = 0.0_f64;

        for j in 0..m {
            let inv = 1.0 / (x - self.nodes[j]);
            num += self.num_weights[j] * inv;
            den += self.den_weights[j] * inv;
        }

        let val = num / den;

        if val.is_finite() {
            Ok(val)
        } else {
            Err(Error::NonFinite)
        }
    }

    /// Evaluate `(r(x), r'(x))` analytically via the Schneider–Werner barycentric
    /// derivative formula with zero heap allocation.
    ///
    /// # Errors
    ///
    /// Rejects non-finite inputs or pole hits.
    pub fn eval_with_derivative(&self, x: f64) -> Result<(f64, f64), Error> {
        if !x.is_finite() {
            return Err(Error::NonFinite);
        }

        let m = self.nodes.len();

        for k in 0..m {
            if x == self.nodes[k] {
                let val = self.num_weights[k] / self.den_weights[k];
                let mut sum = 0.0_f64;

                for j in 0..m {
                    if j != k {
                        sum += (self.num_weights[j] - val * self.den_weights[j])
                            / (self.nodes[k] - self.nodes[j]);
                    }
                }

                let deriv = sum / self.den_weights[k];

                return if val.is_finite() && deriv.is_finite() {
                    Ok((val, deriv))
                } else {
                    Err(Error::NonFinite)
                };
            }
        }

        let mut num = 0.0_f64;
        let mut den = 0.0_f64;

        for j in 0..m {
            let inv = 1.0 / (x - self.nodes[j]);
            num += self.num_weights[j] * inv;
            den += self.den_weights[j] * inv;
        }

        let val = num / den;
        let mut dnum = 0.0_f64;

        for j in 0..m {
            let inv = 1.0 / (x - self.nodes[j]);
            dnum -= (self.num_weights[j] - val * self.den_weights[j]) * (inv * inv);
        }

        let deriv = dnum / den;

        if val.is_finite() && deriv.is_finite() {
            Ok((val, deriv))
        } else {
            Err(Error::NonFinite)
        }
    }

    /// Extract all finite poles (including complex-conjugate pairs) and their
    /// exact closed-form L'Hôpital residues.
    #[must_use]
    pub fn poles_residues(&self) -> Vec<PoleResidue> {
        let nodes: Vec<C64> = self.nodes.iter().map(|&v| C64::from_re(v)).collect();
        let num_w: Vec<C64> = self.num_weights.iter().map(|&v| C64::from_re(v)).collect();
        let den_w: Vec<C64> = self.den_weights.iter().map(|&v| C64::from_re(v)).collect();

        extract_poles_residues_c64(&nodes, &num_w, &den_w)
    }

    /// Build a strictly LHP-stable [`PoleResidueModel`] by applying `policy` to
    /// extracted poles and linearly refitting `(d, r_k)` against `(sample_x, sample_y)`.
    ///
    /// # Errors
    ///
    /// Rejects invalid sample counts or ill-conditioned Cauchy refit matrices.
    pub fn to_stable_pole_residue_model(
        &self,
        sample_x: &[f64],
        sample_y: &[f64],
        policy: StabilityPolicy,
    ) -> Result<PoleResidueModel, Error> {
        let prs = self.poles_residues();
        let sz: Vec<C64> = sample_x.iter().map(|&v| C64::from_re(v)).collect();
        let sf: Vec<C64> = sample_y.iter().map(|&v| C64::from_re(v)).collect();

        build_stable_pole_residue_model(&prs, &sz, &sf, policy)
    }
}

/// Complex-valued AAA barycentric rational approximant for frequency-domain
/// S-parameter, admittance, and transfer-function macromodeling $H(s)$.
#[cfg(feature = "complex")]
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct ComplexAaaApproximant {
    nodes: Vec<Complex64>,
    num_weights: Vec<Complex64>,
    den_weights: Vec<Complex64>,
    max_error: f64,
}

#[cfg(all(feature = "complex", feature = "serde"))]
impl<'de> serde::Deserialize<'de> for ComplexAaaApproximant {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        struct RawComplexAaa {
            nodes: Vec<Complex64>,
            num_weights: Vec<Complex64>,
            den_weights: Vec<Complex64>,
            max_error: f64,
        }

        let raw = RawComplexAaa::deserialize(deserializer)?;

        if raw.nodes.is_empty()
            || raw.num_weights.len() != raw.nodes.len()
            || raw.den_weights.len() != raw.nodes.len()
        {
            return Err(serde::de::Error::custom(
                "ComplexAaaApproximant requires matching non-empty support and weight lengths",
            ));
        }

        let all_finite = |s: &[Complex64]| s.iter().all(|c| c.re.is_finite() && c.im.is_finite());

        if !raw.max_error.is_finite()
            || raw.max_error < 0.0
            || !all_finite(&raw.nodes)
            || !all_finite(&raw.num_weights)
            || !all_finite(&raw.den_weights)
        {
            return Err(serde::de::Error::custom(
                "ComplexAaaApproximant contains non-finite values",
            ));
        }

        Ok(Self {
            nodes: raw.nodes,
            num_weights: raw.num_weights,
            den_weights: raw.den_weights,
            max_error: raw.max_error,
        })
    }
}

#[cfg(feature = "complex")]
impl ComplexAaaApproximant {
    /// Fit a complex AAA barycentric rational approximant to sample pairs `(z, f)`.
    ///
    /// # Errors
    ///
    /// Rejects fewer than 2 samples, mismatched lengths, non-finite samples, or
    /// invalid [`AaaOptions`].
    pub fn fit(z: &[Complex64], f: &[Complex64], options: AaaOptions) -> Result<Self, Error> {
        let zc: Vec<C64> = z.iter().map(|&c| C64::new(c.re, c.im)).collect();
        let fc: Vec<C64> = f.iter().map(|&c| C64::new(c.re, c.im)).collect();
        let core = fit_aaa_core(&zc, &fc, options)?;

        Ok(Self {
            nodes: core
                .nodes
                .iter()
                .map(|c| Complex64::new(c.re, c.im))
                .collect(),
            num_weights: core
                .num_weights
                .iter()
                .map(|c| Complex64::new(c.re, c.im))
                .collect(),
            den_weights: core
                .den_weights
                .iter()
                .map(|c| Complex64::new(c.re, c.im))
                .collect(),
            max_error: core.max_error,
        })
    }

    /// Number of support points $m$.
    #[inline]
    #[must_use]
    pub fn support_count(&self) -> usize {
        self.nodes.len()
    }

    /// Rational degree $m - 1$.
    #[inline]
    #[must_use]
    pub fn degree(&self) -> usize {
        self.nodes.len().saturating_sub(1)
    }

    /// Support nodes $s_1, \dots, s_m$.
    #[inline]
    #[must_use]
    pub fn support_nodes(&self) -> &[Complex64] {
        &self.nodes
    }

    /// Maximum sample approximation error achieved during fitting.
    #[inline]
    #[must_use]
    pub const fn max_error(&self) -> f64 {
        self.max_error
    }

    /// Evaluate $r(z)$ at complex coordinate `z`.
    ///
    /// # Errors
    ///
    /// Rejects non-finite inputs or pole hits.
    pub fn eval(&self, z: Complex64) -> Result<Complex64, Error> {
        self.eval_with_derivative(z).map(|(v, _)| v)
    }

    /// Evaluate `(r(z), r'(z))` analytically at complex coordinate `z`.
    ///
    /// # Errors
    ///
    /// Rejects non-finite inputs or pole hits.
    pub fn eval_with_derivative(&self, z: Complex64) -> Result<(Complex64, Complex64), Error> {
        let zc = C64::new(z.re, z.im);

        if !zc.is_finite() {
            return Err(Error::NonFinite);
        }

        let nodes: Vec<C64> = self.nodes.iter().map(|&c| C64::new(c.re, c.im)).collect();
        let num_w: Vec<C64> = self
            .num_weights
            .iter()
            .map(|&c| C64::new(c.re, c.im))
            .collect();
        let den_w: Vec<C64> = self
            .den_weights
            .iter()
            .map(|&c| C64::new(c.re, c.im))
            .collect();
        let (v, d) = eval_barycentric_c64(&nodes, &num_w, &den_w, zc);

        if v.is_finite() && d.is_finite() {
            Ok((Complex64::new(v.re, v.im), Complex64::new(d.re, d.im)))
        } else {
            Err(Error::NonFinite)
        }
    }

    /// Extract all finite poles and exact closed-form L'Hôpital residues.
    #[must_use]
    pub fn poles_residues(&self) -> Vec<PoleResidue> {
        let nodes: Vec<C64> = self.nodes.iter().map(|&c| C64::new(c.re, c.im)).collect();
        let num_w: Vec<C64> = self
            .num_weights
            .iter()
            .map(|&c| C64::new(c.re, c.im))
            .collect();
        let den_w: Vec<C64> = self
            .den_weights
            .iter()
            .map(|&c| C64::new(c.re, c.im))
            .collect();

        extract_poles_residues_c64(&nodes, &num_w, &den_w)
    }

    /// Build a strictly LHP-stable [`PoleResidueModel`] by applying `policy` to
    /// extracted poles and linearly refitting `(d, r_k)` against `(sample_z, sample_f)`.
    ///
    /// # Errors
    ///
    /// Rejects invalid sample counts or ill-conditioned Cauchy refit matrices.
    pub fn to_stable_pole_residue_model(
        &self,
        sample_z: &[Complex64],
        sample_f: &[Complex64],
        policy: StabilityPolicy,
    ) -> Result<PoleResidueModel, Error> {
        let prs = self.poles_residues();
        let sz: Vec<C64> = sample_z.iter().map(|&c| C64::new(c.re, c.im)).collect();
        let sf: Vec<C64> = sample_f.iter().map(|&c| C64::new(c.re, c.im)).collect();

        build_stable_pole_residue_model(&prs, &sz, &sf, policy)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "complex")]
    use broomstick_core::Magnitude as _;

    #[test]
    fn aaa_approximates_sqrt_branch_cut_and_improves_with_lawson() {
        // Exponentially clustered nodes near the x = 0 branch-point singularity of sqrt(x).
        let n = 160_usize;
        let mut xs = Vec::with_capacity(n);
        let mut ys = Vec::with_capacity(n);

        for i in 0..n {
            let t = (i as f64) / ((n - 1) as f64);
            let x = if i == 0 {
                0.0
            } else {
                10.0_f64.powf(-12.0 * (1.0 - t))
            };
            xs.push(x);
            ys.push(x.sqrt());
        }

        let aaa = AaaApproximant::fit(&xs, &ys, AaaOptions::default().with_tol(1e-12)).unwrap();

        assert!(aaa.max_error() < 1e-11, "max_err={:e}", aaa.max_error());
        assert!(aaa.degree() <= 45, "degree={}", aaa.degree());

        // Check accuracy and analytic derivative at off-sample test points.
        for &x in &[1e-6_f64, 1e-3, 0.04, 0.25, 0.81] {
            let (v, dv) = aaa.eval_with_derivative(x).unwrap();
            let exact_v = x.sqrt();
            let exact_dv = 0.5 / exact_v;

            assert!((v - exact_v).abs() < 1e-11, "x={x}: v={v}, exact={exact_v}");
            assert!(
                (dv - exact_dv).abs() < 1e-8 * exact_dv,
                "x={x}: dv={dv}, exact={exact_dv}"
            );
        }

        // Lawson minimax refinement reduces L_inf error on low-degree rational fit to |x|.
        let m_abs = 81_usize;
        let xa: Vec<f64> = (0..m_abs)
            .map(|i| -1.0 + 2.0 * (i as f64) / ((m_abs - 1) as f64))
            .collect();
        let ya: Vec<f64> = xa.iter().map(|x| x.abs()).collect();

        let plain = AaaApproximant::fit(
            &xa,
            &ya,
            AaaOptions::default()
                .with_max_degree(7)
                .with_tol(0.0)
                .with_cleanup_tol(0.0),
        )
        .unwrap();
        let lawson = AaaApproximant::fit(
            &xa,
            &ya,
            AaaOptions::default()
                .with_max_degree(7)
                .with_tol(0.0)
                .with_cleanup_tol(0.0)
                .with_lawson_iters(15),
        )
        .unwrap();

        assert!(
            lawson.max_error() <= plain.max_error(),
            "lawson {:e} vs plain {:e}",
            lawson.max_error(),
            plain.max_error()
        );
    }

    #[test]
    fn aaa_recovers_tan_meromorphic_poles_and_residues_to_1e_12() {
        // Sample tan(x) on [-1.5, 1.5] avoiding ±pi/2; AAA recovers BOTH poles at ±pi/2
        // with residues -1.0 to < 1e-12!
        let n = 120_usize;
        let xs: Vec<f64> = (0..n)
            .map(|i| -1.5 + 3.0 * (i as f64) / ((n - 1) as f64))
            .collect();
        let ys: Vec<f64> = xs.iter().map(|&x| x.tan()).collect();

        let aaa = AaaApproximant::fit(&xs, &ys, AaaOptions::default().with_tol(1e-13)).unwrap();

        assert!(aaa.max_error() < 1e-12, "max_err={:e}", aaa.max_error());

        let prs = aaa.poles_residues();
        let half_pi = core::f64::consts::FRAC_PI_2;

        let pos_pole = prs
            .iter()
            .min_by(|a, b| {
                ((a.pole_re - half_pi).hypot(a.pole_im))
                    .total_cmp(&((b.pole_re - half_pi).hypot(b.pole_im)))
            })
            .unwrap();
        let neg_pole = prs
            .iter()
            .min_by(|a, b| {
                ((a.pole_re + half_pi).hypot(a.pole_im))
                    .total_cmp(&((b.pole_re + half_pi).hypot(b.pole_im)))
            })
            .unwrap();

        assert!((pos_pole.pole_re - half_pi).abs() < 1e-12);
        assert!(pos_pole.pole_im.abs() < 1e-12);
        assert!((pos_pole.res_re + 1.0).abs() < 1e-11);

        assert!((neg_pole.pole_re + half_pi).abs() < 1e-12);
        assert!(neg_pole.pole_im.abs() < 1e-12);
        assert!((neg_pole.res_re + 1.0).abs() < 1e-11);

        // Derivative at a support node and an off-node point both match sec^2(x).
        for &x in &[aaa.support_nodes()[0], 0.63_f64] {
            let (v, dv) = aaa.eval_with_derivative(x).unwrap();
            let exact_dv = 1.0 / (x.cos() * x.cos());
            assert!((v - x.tan()).abs() < 1e-12);
            assert!((dv - exact_dv).abs() < 1e-10 * exact_dv);
        }
    }

    #[cfg(feature = "complex")]
    #[test]
    fn complex_aaa_recovers_resonant_sparameter_poles_and_enforces_lhp_stability() {
        // 4-pole resonant RLC / S-parameter transfer function sampled along s = j * omega:
        // H(s) = 0.2 + r1/(s - p1) + conj(r1)/(s - conj(p1)) + r2/(s - p2) + conj(r2)/(s - conj(p2))
        let p1 = Complex64::new(-0.15, 2.0);
        let r1 = Complex64::new(0.4, -0.25);
        let p2 = Complex64::new(-0.35, 5.5);
        let r2 = Complex64::new(-0.3, 0.5);
        let d_true = 0.2_f64;

        let eval_true = |s: Complex64| {
            Complex64::from(d_true)
                + r1 / (s - p1)
                + r1.conj() / (s - p1.conj())
                + r2 / (s - p2)
                + r2.conj() / (s - p2.conj())
        };

        let n = 120_usize;
        let mut s_pts = Vec::with_capacity(n);
        let mut h_pts = Vec::with_capacity(n);

        for i in 0..n {
            let w = -8.0 + 16.0 * (i as f64) / ((n - 1) as f64);
            let s = Complex64::new(0.0, w);
            s_pts.push(s);
            h_pts.push(eval_true(s));
        }

        let aaa = ComplexAaaApproximant::fit(&s_pts, &h_pts, AaaOptions::default().with_tol(1e-13))
            .unwrap();

        assert!(aaa.max_error() < 1e-12, "max_err={:e}", aaa.max_error());
        assert_eq!(aaa.poles_residues().len(), 4);

        let prs = aaa.poles_residues();

        for target in [p1, p1.conj(), p2, p2.conj()] {
            let dist = prs
                .iter()
                .map(|pr| (pr.pole() - target).abs())
                .fold(f64::INFINITY, f64::min);
            assert!(dist < 1e-11, "missed pole {target:?}, min dist={dist:e}");
        }

        // Now inject an artificial unstable RHP pole (+0.2 + 3.0i) into a noisy dataset
        // and verify MirrorToLhp / DiscardUnstable produce a strictly causal LHP model.
        let p_bad = Complex64::new(0.2, 3.0);
        let r_bad = Complex64::new(0.05, 0.02);
        let h_unstable: Vec<Complex64> = s_pts
            .iter()
            .map(|&s| eval_true(s) + r_bad / (s - p_bad) + r_bad.conj() / (s - p_bad.conj()))
            .collect();

        let aaa_bad =
            ComplexAaaApproximant::fit(&s_pts, &h_unstable, AaaOptions::default().with_tol(1e-12))
                .unwrap();

        assert!(
            aaa_bad
                .poles_residues()
                .iter()
                .any(|pr| !pr.is_lhp_stable())
        );

        let mirrored = aaa_bad
            .to_stable_pole_residue_model(&s_pts, &h_unstable, StabilityPolicy::MirrorToLhp)
            .unwrap();
        let discarded = aaa_bad
            .to_stable_pole_residue_model(&s_pts, &h_pts, StabilityPolicy::DiscardUnstable)
            .unwrap();

        assert!(mirrored.is_stable());
        assert!(discarded.is_stable());
        assert_eq!(discarded.poles_residues.len(), 4);

        for (&s, &h) in s_pts.iter().zip(h_pts.iter()) {
            assert!((discarded.eval_complex(s) - h).abs() < 1e-11);
        }
    }
}

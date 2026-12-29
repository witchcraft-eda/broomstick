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

use alloc::vec::Vec;

#[cfg(feature = "complex")]
use broomstick_complex::Complex64;
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Arithmetic as _, Elementary as _, Float as _};

mod aaa;
mod linalg;
#[cfg(feature = "complex")]
mod real_eig;
#[cfg(test)]
mod tests;
#[cfg(feature = "complex")]
mod vector_fitting;

#[cfg(feature = "complex")]
pub use super::vector_aaa::{
    MatrixPoleResidueModel, PassivityMode, PassivityReport, VectorAaaApproximant,
};
pub use aaa::AaaApproximant;
#[cfg(feature = "complex")]
pub use aaa::ComplexAaaApproximant;
#[cfg(feature = "complex")]
pub(crate) use linalg::{smallest_right_singular_vector, solve_barycentric_zero_matrix};
#[cfg(feature = "complex")]
pub use vector_fitting::{
    PoleInit, StateSpaceModel, VectorFitting, VectorFittingOptions, VectorFittingWorkspace,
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

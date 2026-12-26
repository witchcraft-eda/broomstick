//! Gaussian Process (Kriging) and Gradient-Enhanced Kriging (`GEK`) surrogates
//! with ARD Matérn-5/2, Matérn-3/2, and Squared-Exponential kernels, exact
//! analytical log-marginal-likelihood gradients, MLE hyperparameter fitting,
//! predictive gradients, and Dubrule leave-one-out cross-validation.
//!
//! Pure `#![no_std]` (`alloc`-backed) with `#![forbid(unsafe_code)]`.

use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Arithmetic as _, Elementary as _, Float as _};

use crate::Error;

const SQRT_3: f64 = 1.732_050_807_568_877_2;
const SQRT_5: f64 = 2.236_067_977_499_79;

/// Covariance kernel for [`GaussianProcess`] and [`GradientEnhancedGp`] surrogates.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum GpKernel {
    /// Isotropic squared-exponential (RBF) kernel
    /// $k(r) = \sigma_f^2 \exp(-r^2 / (2 \ell^2))$.
    SquaredExponential {
        /// Positive correlation length scale $\ell$.
        length_scale: f64,
        /// Positive signal variance $\sigma_f^2$.
        variance: f64,
    },
    /// Isotropic Matérn-3/2 kernel ($C^1$ sample paths):
    /// $k(r) = \sigma_f^2 (1 + \sqrt{3} r / \ell) \exp(-\sqrt{3} r / \ell)$.
    Matern32 {
        /// Positive correlation length scale $\ell$.
        length_scale: f64,
        /// Positive signal variance $\sigma_f^2$.
        variance: f64,
    },
    /// Isotropic Matérn-5/2 kernel ($C^2$ sample paths):
    /// $k(r) = \sigma_f^2 (1 + \sqrt{5} r / \ell + \frac{5}{3} r^2 / \ell^2) \exp(-\sqrt{5} r / \ell)$.
    Matern52 {
        /// Positive correlation length scale $\ell$.
        length_scale: f64,
        /// Positive signal variance $\sigma_f^2$.
        variance: f64,
    },
    /// Automatic Relevance Determination (ARD) squared-exponential kernel with
    /// per-axis positive length scales $\ell_1, \dots, \ell_d$.
    ArdSquaredExponential {
        /// Per-dimension positive length scales (`len == dim`).
        length_scales: Vec<f64>,
        /// Positive signal variance $\sigma_f^2$.
        variance: f64,
    },
    /// Automatic Relevance Determination (ARD) Matérn-3/2 kernel ($C^1$ sample paths)
    /// with per-axis positive length scales $\ell_1, \dots, \ell_d$.
    ArdMatern32 {
        /// Per-dimension positive length scales (`len == dim`).
        length_scales: Vec<f64>,
        /// Positive signal variance $\sigma_f^2$.
        variance: f64,
    },
    /// Automatic Relevance Determination (ARD) Matérn-5/2 kernel ($C^2$ sample paths)
    /// with per-axis positive length scales $\ell_1, \dots, \ell_d$.
    ArdMatern52 {
        /// Per-dimension positive length scales (`len == dim`).
        length_scales: Vec<f64>,
        /// Positive signal variance $\sigma_f^2$.
        variance: f64,
    },
}

/// Internal kernel family tag shared by isotropic and ARD variants.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum KernelFamily {
    SquaredExponential,
    Matern32,
    Matern52,
}

impl GpKernel {
    pub(crate) fn validate(&self, dim: usize) -> Result<(), Error> {
        match self {
            Self::SquaredExponential {
                length_scale,
                variance,
            }
            | Self::Matern32 {
                length_scale,
                variance,
            }
            | Self::Matern52 {
                length_scale,
                variance,
            } => {
                if length_scale.is_finite()
                    && *length_scale > 0.0
                    && variance.is_finite()
                    && *variance > 0.0
                {
                    Ok(())
                } else {
                    Err(Error::NonFinite)
                }
            }
            Self::ArdSquaredExponential {
                length_scales,
                variance,
            }
            | Self::ArdMatern32 {
                length_scales,
                variance,
            }
            | Self::ArdMatern52 {
                length_scales,
                variance,
            } => {
                if length_scales.len() != dim {
                    return Err(Error::Shape);
                }

                if !variance.is_finite()
                    || *variance <= 0.0
                    || !length_scales.iter().all(|&l| l.is_finite() && l > 0.0)
                {
                    return Err(Error::NonFinite);
                }

                Ok(())
            }
        }
    }

    /// Signal variance $\sigma_f^2$.
    #[inline]
    #[must_use]
    pub fn variance(&self) -> f64 {
        match self {
            Self::SquaredExponential { variance, .. }
            | Self::Matern32 { variance, .. }
            | Self::Matern52 { variance, .. }
            | Self::ArdSquaredExponential { variance, .. }
            | Self::ArdMatern32 { variance, .. }
            | Self::ArdMatern52 { variance, .. } => *variance,
        }
    }

    #[inline]
    const fn family(&self) -> KernelFamily {
        match self {
            Self::SquaredExponential { .. } | Self::ArdSquaredExponential { .. } => {
                KernelFamily::SquaredExponential
            }
            Self::Matern32 { .. } | Self::ArdMatern32 { .. } => KernelFamily::Matern32,
            Self::Matern52 { .. } | Self::ArdMatern52 { .. } => KernelFamily::Matern52,
        }
    }

    #[inline]
    const fn is_ard(&self) -> bool {
        matches!(
            self,
            Self::ArdSquaredExponential { .. }
                | Self::ArdMatern32 { .. }
                | Self::ArdMatern52 { .. }
        )
    }

    /// Number of independent length-scale parameters (`1` for isotropic, `dim` for ARD).
    #[inline]
    #[must_use]
    pub fn length_scale_count(&self) -> usize {
        match self {
            Self::SquaredExponential { .. } | Self::Matern32 { .. } | Self::Matern52 { .. } => 1,
            Self::ArdSquaredExponential { length_scales, .. }
            | Self::ArdMatern32 { length_scales, .. }
            | Self::ArdMatern52 { length_scales, .. } => length_scales.len(),
        }
    }

    #[inline]
    fn length_scale_at(&self, axis: usize) -> f64 {
        match self {
            Self::SquaredExponential { length_scale, .. }
            | Self::Matern32 { length_scale, .. }
            | Self::Matern52 { length_scale, .. } => *length_scale,
            Self::ArdSquaredExponential { length_scales, .. }
            | Self::ArdMatern32 { length_scales, .. }
            | Self::ArdMatern52 { length_scales, .. } => length_scales[axis],
        }
    }

    /// Rebuild this kernel variant with new positive variance and length scales.
    fn with_params(&self, variance: f64, length_scales: &[f64]) -> Self {
        match self {
            Self::SquaredExponential { .. } => Self::SquaredExponential {
                length_scale: length_scales[0],
                variance,
            },
            Self::Matern32 { .. } => Self::Matern32 {
                length_scale: length_scales[0],
                variance,
            },
            Self::Matern52 { .. } => Self::Matern52 {
                length_scale: length_scales[0],
                variance,
            },
            Self::ArdSquaredExponential { .. } => Self::ArdSquaredExponential {
                length_scales: length_scales.to_vec(),
                variance,
            },
            Self::ArdMatern32 { .. } => Self::ArdMatern32 {
                length_scales: length_scales.to_vec(),
                variance,
            },
            Self::ArdMatern52 { .. } => Self::ArdMatern52 {
                length_scales: length_scales.to_vec(),
                variance,
            },
        }
    }

    /// Precompute per-axis inverse length scales `(1 / l_q, 1 / l_q^2)` of length `dim`.
    fn inv_length_scales(&self, dim: usize) -> (Vec<f64>, Vec<f64>) {
        let mut inv_l = Vec::with_capacity(dim);
        let mut inv_l2 = Vec::with_capacity(dim);

        for axis in 0..dim {
            let il = 1.0 / self.length_scale_at(axis);
            inv_l.push(il);
            inv_l2.push(il * il);
        }

        (inv_l, inv_l2)
    }

    /// Evaluate $k(\mathbf{a}, \mathbf{b})$ using precomputed `inv_l[q] = 1 / l_q`.
    #[inline]
    fn eval_precomputed(
        family: KernelFamily,
        var: f64,
        inv_l: &[f64],
        a: &[f64],
        b: &[f64],
    ) -> f64 {
        let (a4, a_rem) = a.as_chunks::<4>();
        let (b4, b_rem) = b.as_chunks::<4>();
        let (il4, il_rem) = inv_l.as_chunks::<4>();

        let mut s0 = 0.0_f64;
        let mut s1 = 0.0_f64;
        let mut s2 = 0.0_f64;
        let mut s3 = 0.0_f64;

        for ((ac, bc), ilc) in a4.iter().zip(b4).zip(il4) {
            let u0 = (ac[0] - bc[0]) * ilc[0];
            let u1 = (ac[1] - bc[1]) * ilc[1];
            let u2 = (ac[2] - bc[2]) * ilc[2];
            let u3 = (ac[3] - bc[3]) * ilc[3];

            s0 += u0 * u0;
            s1 += u1 * u1;
            s2 += u2 * u2;
            s3 += u3 * u3;
        }

        let mut r2 = (s0 + s1) + (s2 + s3);

        for ((&ai, &bi), &il) in a_rem.iter().zip(b_rem).zip(il_rem) {
            let u = (ai - bi) * il;
            r2 += u * u;
        }

        match family {
            KernelFamily::SquaredExponential => var * (-0.5 * r2).exp(),
            KernelFamily::Matern32 => {
                let s = SQRT_3 * r2.sqrt();
                var * (1.0 + s) * (-s).exp()
            }
            KernelFamily::Matern52 => {
                let s = SQRT_5 * r2.sqrt();
                var * (1.0 + s + (s * s) * (1.0 / 3.0)) * (-s).exp()
            }
        }
    }

    /// Evaluate $k(\mathbf{a}, \mathbf{b})$ and its scalar gradient multiplier `scale`
    /// such that $\nabla_{\mathbf{a}} k(\mathbf{a}, \mathbf{b})_q = \text{scale} \cdot (a_q - b_q) / \ell_q^2$.
    #[inline]
    fn eval_val_and_grad_scale(family: KernelFamily, var: f64, r2: f64) -> (f64, f64) {
        match family {
            KernelFamily::SquaredExponential => {
                let k = var * (-0.5 * r2).exp();
                (k, -k)
            }
            KernelFamily::Matern32 => {
                let s = SQRT_3 * r2.sqrt();
                let e = var * (-s).exp();
                (e * (1.0 + s), -3.0 * e)
            }
            KernelFamily::Matern52 => {
                let s = SQRT_5 * r2.sqrt();
                let e = var * (-s).exp();
                (
                    e * (1.0 + s + (s * s) * (1.0 / 3.0)),
                    -(5.0 / 3.0) * e * (1.0 + s),
                )
            }
        }
    }

    /// Zero-allocation GEK mean contribution for site `pi` with block dual weights
    /// `alpha_block` (`[alpha_val, alpha_grad_0, ..., alpha_grad_{d-1}]`).
    #[inline]
    fn eval_gek_mean_contrib(
        family: KernelFamily,
        var: f64,
        inv_l: &[f64],
        inv_l2: &[f64],
        x: &[f64],
        pi: &[f64],
        alpha_block: &[f64],
    ) -> f64 {
        let alpha_g = &alpha_block[1..];
        let (x4, x_rem) = x.as_chunks::<4>();
        let (p4, p_rem) = pi.as_chunks::<4>();
        let (il4, il_rem) = inv_l.as_chunks::<4>();
        let (il24, il2_rem) = inv_l2.as_chunks::<4>();
        let (ag4, ag_rem) = alpha_g.as_chunks::<4>();

        let mut r2_0 = 0.0_f64;
        let mut r2_1 = 0.0_f64;
        let mut r2_2 = 0.0_f64;
        let mut r2_3 = 0.0_f64;

        let mut g_0 = 0.0_f64;
        let mut g_1 = 0.0_f64;
        let mut g_2 = 0.0_f64;
        let mut g_3 = 0.0_f64;

        for ((((xc, pc), ilc), il2c), agc) in x4.iter().zip(p4).zip(il4).zip(il24).zip(ag4) {
            let d0 = xc[0] - pc[0];
            let d1 = xc[1] - pc[1];
            let d2 = xc[2] - pc[2];
            let d3 = xc[3] - pc[3];

            let u0 = d0 * ilc[0];
            let u1 = d1 * ilc[1];
            let u2 = d2 * ilc[2];
            let u3 = d3 * ilc[3];

            r2_0 += u0 * u0;
            r2_1 += u1 * u1;
            r2_2 += u2 * u2;
            r2_3 += u3 * u3;

            g_0 += d0 * il2c[0] * agc[0];
            g_1 += d1 * il2c[1] * agc[1];
            g_2 += d2 * il2c[2] * agc[2];
            g_3 += d3 * il2c[3] * agc[3];
        }

        let mut r2 = (r2_0 + r2_1) + (r2_2 + r2_3);
        let mut grad_dot = (g_0 + g_1) + (g_2 + g_3);

        for ((((&xi, &pii), &il), &il2), &ag) in
            x_rem.iter().zip(p_rem).zip(il_rem).zip(il2_rem).zip(ag_rem)
        {
            let diff = xi - pii;
            let u = diff * il;
            r2 += u * u;
            grad_dot += diff * il2 * ag;
        }

        let (k, scale) = Self::eval_val_and_grad_scale(family, var, r2);

        k * alpha_block[0] - scale * grad_dot
    }

    /// Fill one site's `(1 + d)` slice `k_block` (`[k(x, pi), -dk/dx_0, ..., -dk/dx_{d-1}]`)
    /// using precomputed inverse length scales, returning `k_block · alpha_block`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn fill_gek_kstar_block(
        family: KernelFamily,
        var: f64,
        inv_l: &[f64],
        inv_l2: &[f64],
        x: &[f64],
        pi: &[f64],
        k_block: &mut [f64],
        alpha_block: &[f64],
    ) -> f64 {
        let mut r2 = 0.0_f64;

        for (((&xi, &pii), &il), (&il2, slot)) in x
            .iter()
            .zip(pi)
            .zip(inv_l)
            .zip(inv_l2.iter().zip(&mut k_block[1..]))
        {
            let diff = xi - pii;
            let u = diff * il;
            r2 += u * u;
            *slot = diff * il2;
        }

        let (k, scale) = Self::eval_val_and_grad_scale(family, var, r2);
        let neg_scale = -scale;

        k_block[0] = k;

        let mut mean_contrib = k * alpha_block[0];

        for (slot, &ag) in k_block[1..].iter_mut().zip(&alpha_block[1..]) {
            let c = *slot * neg_scale;
            *slot = c;
            mean_contrib += c * ag;
        }

        mean_contrib
    }

    /// Evaluate $k(\mathbf{a}, \mathbf{b})$.
    pub(crate) fn eval(&self, a: &[f64], b: &[f64]) -> f64 {
        let mut r2 = 0.0_f64;

        for (axis, (&ai, &bi)) in a.iter().zip(b.iter()).enumerate() {
            let u = (ai - bi) / self.length_scale_at(axis);
            r2 += u * u;
        }

        let var = self.variance();

        match self.family() {
            KernelFamily::SquaredExponential => var * (-0.5 * r2).exp(),
            KernelFamily::Matern32 => {
                let s = SQRT_3 * r2.sqrt();
                var * (1.0 + s) * (-s).exp()
            }
            KernelFamily::Matern52 => {
                let s = SQRT_5 * r2.sqrt();
                var * (1.0 + s + (s * s) / 3.0) * (-s).exp()
            }
        }
    }

    /// Evaluate $k(\mathbf{a}, \mathbf{b})$ and its gradient $\nabla_{\mathbf{a}} k(\mathbf{a}, \mathbf{b})$.
    ///
    /// Note that for stationary kernels, $\nabla_{\mathbf{b}} k(\mathbf{a}, \mathbf{b}) = -\nabla_{\mathbf{a}} k(\mathbf{a}, \mathbf{b})$.
    fn eval_with_grad_a(&self, a: &[f64], b: &[f64], grad_a: &mut [f64]) -> f64 {
        let mut r2 = 0.0_f64;

        for (axis, (&ai, &bi)) in a.iter().zip(b.iter()).enumerate() {
            let l = self.length_scale_at(axis);
            let u = (ai - bi) / l;
            r2 += u * u;
            grad_a[axis] = u / l;
        }

        let var = self.variance();
        let (val, scale) = match self.family() {
            KernelFamily::SquaredExponential => {
                let k = var * (-0.5 * r2).exp();
                (k, -k)
            }
            KernelFamily::Matern32 => {
                let s = SQRT_3 * r2.sqrt();
                let e = var * (-s).exp();
                (e * (1.0 + s), -3.0 * e)
            }
            KernelFamily::Matern52 => {
                let s = SQRT_5 * r2.sqrt();
                let e = var * (-s).exp();
                (e * (1.0 + s + (s * s) / 3.0), -(5.0 / 3.0) * e * (1.0 + s))
            }
        };

        for g in grad_a.iter_mut() {
            *g *= scale;
        }

        val
    }

    /// Evaluate $\partial k(\mathbf{a}, \mathbf{b}) / \partial \log \ell_{\text{axis}}$
    /// into `out` (`len == dim`).
    fn eval_d_log_length_scales(&self, a: &[f64], b: &[f64], out: &mut [f64]) {
        let mut r2 = 0.0_f64;

        for (axis, (&ai, &bi)) in a.iter().zip(b.iter()).enumerate() {
            let u = (ai - bi) / self.length_scale_at(axis);
            let u2 = u * u;
            r2 += u2;
            out[axis] = u2;
        }

        let var = self.variance();
        let factor = match self.family() {
            KernelFamily::SquaredExponential => var * (-0.5 * r2).exp(),
            KernelFamily::Matern32 => {
                let s = SQRT_3 * r2.sqrt();
                3.0 * var * (-s).exp()
            }
            KernelFamily::Matern52 => {
                let s = SQRT_5 * r2.sqrt();
                (5.0 / 3.0) * var * (1.0 + s) * (-s).exp()
            }
        };

        for slot in out.iter_mut() {
            *slot *= factor;
        }
    }

    /// Evaluate the $(d+1) \times (d+1)$ Gradient-Enhanced Kriging covariance block
    /// between sites $\mathbf{a}$ and $\mathbf{b}$:
    /// - `out[0]` = $k(\mathbf{a}, \mathbf{b})$
    /// - `out[1..=d]` = $\nabla_{\mathbf{b}} k(\mathbf{a}, \mathbf{b})$ (row 0, cols 1..=d)
    /// - `out[(p+1)*stride]` = $\partial_{a_p} k(\mathbf{a}, \mathbf{b})$ (col 0, rows 1..=d)
    /// - `out[(p+1)*stride + (q+1)]` = $\partial_{a_p} \partial_{b_q} k(\mathbf{a}, \mathbf{b})$
    fn eval_gek_block(
        &self,
        a: &[f64],
        b: &[f64],
        out: &mut [f64],
        u_buf: &mut [f64],
        g_buf: &mut [f64],
    ) {
        let d = a.len();
        let stride = d + 1;
        let mut r2 = 0.0_f64;

        for axis in 0..d {
            let l = self.length_scale_at(axis);
            let u = (a[axis] - b[axis]) / l;
            r2 += u * u;
            u_buf[axis] = u;
            g_buf[axis] = u / l;
        }

        let r = r2.sqrt();
        let var = self.variance();

        match self.family() {
            KernelFamily::SquaredExponential => {
                let k = var * (-0.5 * r2).exp();
                out[0] = k;

                for p in 0..d {
                    let gp = g_buf[p];
                    out[(p + 1) * stride] = -gp * k;
                    out[p + 1] = gp * k;
                }

                for p in 0..d {
                    let inv_l2 = 1.0 / (self.length_scale_at(p) * self.length_scale_at(p));
                    let gp = g_buf[p];

                    for q in 0..d {
                        let diag = if p == q { inv_l2 } else { 0.0 };
                        out[(p + 1) * stride + (q + 1)] = (diag - gp * g_buf[q]) * k;
                    }
                }
            }
            KernelFamily::Matern32 => {
                let s = SQRT_3 * r;
                let e = var * (-s).exp();
                out[0] = e * (1.0 + s);

                for p in 0..d {
                    let gp = g_buf[p];
                    out[(p + 1) * stride] = -3.0 * e * gp;
                    out[p + 1] = 3.0 * e * gp;
                }

                let off_scale = if r > 0.0 { SQRT_3 / r } else { 0.0 };

                for p in 0..d {
                    let inv_l2 = 1.0 / (self.length_scale_at(p) * self.length_scale_at(p));
                    let gp = g_buf[p];

                    for q in 0..d {
                        let diag = if p == q { inv_l2 } else { 0.0 };
                        out[(p + 1) * stride + (q + 1)] =
                            3.0 * e * (diag - off_scale * gp * g_buf[q]);
                    }
                }
            }
            KernelFamily::Matern52 => {
                let s = SQRT_5 * r;
                let e = var * (-s).exp();
                let one_p_s = 1.0 + s;
                out[0] = e * (one_p_s + (s * s) / 3.0);

                let c = (5.0 / 3.0) * e;

                for p in 0..d {
                    let gp = g_buf[p];
                    out[(p + 1) * stride] = -c * one_p_s * gp;
                    out[p + 1] = c * one_p_s * gp;
                }

                for p in 0..d {
                    let inv_l2 = 1.0 / (self.length_scale_at(p) * self.length_scale_at(p));
                    let gp = g_buf[p];

                    for q in 0..d {
                        let diag = if p == q { one_p_s * inv_l2 } else { 0.0 };
                        out[(p + 1) * stride + (q + 1)] = c * (diag - 5.0 * gp * g_buf[q]);
                    }
                }
            }
        }
    }

    /// Evaluate the exact derivative of the $(d+1)\times(d+1)$ GEK block between
    /// $\mathbf{a}$ and $\mathbf{b}$ with respect to $\log \ell_m$ (`axis_m`).
    fn eval_gek_block_d_log_l(
        &self,
        a: &[f64],
        b: &[f64],
        axis_m: usize,
        out: &mut [f64],
        g_buf: &mut [f64],
    ) {
        let d = a.len();
        let stride = d + 1;
        let mut r2 = 0.0_f64;
        let mut um2 = 0.0_f64;

        for axis in 0..d {
            let l = self.length_scale_at(axis);
            let u = (a[axis] - b[axis]) / l;
            let u2 = u * u;
            r2 += u2;
            g_buf[axis] = u / l;

            if axis == axis_m {
                um2 = u2;
            }
        }

        let r = r2.sqrt();
        let var = self.variance();

        match self.family() {
            KernelFamily::SquaredExponential => {
                let k = var * (-0.5 * r2).exp();
                out[0] = um2 * k;

                for p in 0..d {
                    let gp = g_buf[p];
                    let dm = if p == axis_m { 1.0 } else { 0.0 };
                    let factor = (-2.0 * dm + um2) * gp * k;
                    out[(p + 1) * stride] = -factor;
                    out[p + 1] = factor;
                }

                for p in 0..d {
                    let inv_l2 = 1.0 / (self.length_scale_at(p) * self.length_scale_at(p));
                    let gp = g_buf[p];
                    let dpm = if p == axis_m { 1.0 } else { 0.0 };

                    for q in 0..d {
                        let dqm = if q == axis_m { 1.0 } else { 0.0 };
                        let diag = if p == q { inv_l2 } else { 0.0 };
                        let base = diag - gp * g_buf[q];
                        let d_base = -2.0 * dpm * diag + 2.0 * (dpm + dqm) * gp * g_buf[q];
                        out[(p + 1) * stride + (q + 1)] = (d_base + um2 * base) * k;
                    }
                }
            }
            KernelFamily::Matern32 => {
                let s = SQRT_3 * r;
                let e = var * (-s).exp();
                out[0] = 3.0 * e * um2;

                let ds_factor = if r > 0.0 { SQRT_3 * um2 / r } else { 0.0 };

                for p in 0..d {
                    let gp = g_buf[p];
                    let dm = if p == axis_m { 1.0 } else { 0.0 };
                    let factor = 3.0 * e * gp * (-2.0 * dm + ds_factor);
                    out[(p + 1) * stride] = -factor;
                    out[p + 1] = factor;
                }

                let inv_r = if r > 0.0 { 1.0 / r } else { 0.0 };
                let inv_r3 = inv_r * inv_r * inv_r;

                for p in 0..d {
                    let inv_l2 = 1.0 / (self.length_scale_at(p) * self.length_scale_at(p));
                    let gp = g_buf[p];
                    let dpm = if p == axis_m { 1.0 } else { 0.0 };

                    for q in 0..d {
                        let dqm = if q == axis_m { 1.0 } else { 0.0 };
                        let diag = if p == q { inv_l2 } else { 0.0 };
                        let gpq = gp * g_buf[q];

                        // d/d(log l_m) [3 e (diag - (sqrt(3)/r) g_p g_q)]
                        // = 3 e [ ds_factor * (diag - (sqrt(3)/r) gpq)
                        //         - 2 dpm diag
                        //         - sqrt(3) * ( (um2 / r^3) gpq - 2 (dpm + dqm) / r * gpq ) ]
                        let val = if r > 0.0 {
                            let bracket = diag - SQRT_3 * inv_r * gpq;
                            let d_bracket = -2.0 * dpm * diag
                                - SQRT_3 * (um2 * inv_r3 - 2.0 * (dpm + dqm) * inv_r) * gpq;
                            3.0 * e * (ds_factor * bracket + d_bracket)
                        } else {
                            -6.0 * dpm * e * diag
                        };

                        out[(p + 1) * stride + (q + 1)] = val;
                    }
                }
            }
            KernelFamily::Matern52 => {
                let s = SQRT_5 * r;
                let e = var * (-s).exp();
                let one_p_s = 1.0 + s;
                let c = (5.0 / 3.0) * e;
                out[0] = c * one_p_s * um2;

                for p in 0..d {
                    let gp = g_buf[p];
                    let dm = if p == axis_m { 1.0 } else { 0.0 };
                    let factor = c * (5.0 * um2 - 2.0 * dm * one_p_s) * gp;
                    out[(p + 1) * stride] = -factor;
                    out[p + 1] = factor;
                }

                let ds_factor = if r > 0.0 { SQRT_5 * um2 / r } else { 0.0 };

                for p in 0..d {
                    let inv_l2 = 1.0 / (self.length_scale_at(p) * self.length_scale_at(p));
                    let gp = g_buf[p];
                    let dpm = if p == axis_m { 1.0 } else { 0.0 };

                    for q in 0..d {
                        let dqm = if q == axis_m { 1.0 } else { 0.0 };
                        let diag = if p == q { inv_l2 } else { 0.0 };
                        let gpq = gp * g_buf[q];

                        // d/d(log l_m) [ (5/3) e ( (1+s) diag - 5 g_p g_q ) ]
                        // = (5/3) e [ (5 um2 - 2 dpm (1+s)) diag
                        //             + 10 (dpm + dqm) gpq
                        //             - 5 (sqrt(5) um2 / r) gpq ]
                        let val = c
                            * ((5.0 * um2 - 2.0 * dpm * one_p_s) * diag
                                + (10.0 * (dpm + dqm) - 5.0 * ds_factor) * gpq);

                        out[(p + 1) * stride + (q + 1)] = val;
                    }
                }
            }
        }
    }
}

/// Posterior prediction returned by [`GaussianProcess::predict`] and
/// [`GradientEnhancedGp::predict`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GpPrediction {
    /// Posterior mean estimate $\hat{y}(x)$.
    pub mean: f64,
    /// Non-negative latent posterior variance $\sigma^2(x) \ge 0$.
    pub variance: f64,
    /// Posterior standard deviation $\sigma(x) = \sqrt{\sigma^2(x)}$.
    pub std_dev: f64,
}

/// Posterior prediction augmented with exact analytical spatial gradients of
/// the posterior mean $\nabla \hat{y}(x)$ and variance $\nabla \sigma^2(x)$.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GpPredictionWithGradient {
    /// Posterior mean estimate $\hat{y}(x)$.
    pub mean: f64,
    /// Non-negative latent posterior variance $\sigma^2(x) \ge 0$.
    pub variance: f64,
    /// Posterior standard deviation $\sigma(x) = \sqrt{\sigma^2(x)}$.
    pub std_dev: f64,
    /// Exact gradient of posterior mean $\nabla_x \hat{y}(x)$ (`len == dim`).
    pub mean_grad: Vec<f64>,
    /// Exact gradient of posterior variance $\nabla_x \sigma^2(x)$ (`len == dim`).
    pub variance_grad: Vec<f64>,
}

impl GpPredictionWithGradient {
    /// Gradient of the posterior standard deviation $\nabla_x \sigma(x) = \frac{1}{2\sigma(x)} \nabla_x \sigma^2(x)$
    /// (zero vector when `std_dev <= 0.0`).
    #[must_use]
    pub fn std_dev_grad(&self) -> Vec<f64> {
        if self.std_dev <= 0.0 {
            return vec![0.0_f64; self.variance_grad.len()];
        }

        let inv = 0.5 / self.std_dev;
        self.variance_grad.iter().map(|&g| g * inv).collect()
    }
}

/// Exact analytical gradient of the log marginal likelihood $\log p(\mathbf{y} \mid X, \theta)$
/// with respect to log-hyperparameters.
#[derive(Clone, Debug, PartialEq)]
pub struct GpLmlGradient {
    /// $\partial \log p / \partial \log \sigma_f^2$.
    pub d_log_variance: f64,
    /// $\partial \log p / \partial \log \ell_m$ (`len == 1` for isotropic, `len == dim` for ARD).
    pub d_log_length_scales: Vec<f64>,
    /// $\partial \log p / \partial \log \sigma_n^2$ (value observation noise variance).
    pub d_log_noise_variance: f64,
    /// $\partial \log p / \partial \log \sigma_{g}^2$ (gradient observation noise variance;
    /// `0.0` for value-only [`GaussianProcess`]).
    pub d_log_grad_noise_variance: f64,
}

/// Configuration for maximum-marginal-likelihood (`fit_mle`) hyperparameter fitting.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpFitOptions {
    /// Maximum optimization iterations (default `80`).
    pub max_iters: usize,
    /// Stopping tolerance on the infinity norm of the log-space LML gradient (default `1e-5`).
    pub grad_tol: f64,
    /// Minimum allowed length scale (default `1e-3`).
    pub min_length_scale: f64,
    /// Maximum allowed length scale (default `1e3`).
    pub max_length_scale: f64,
    /// Minimum allowed signal variance (default `1e-6`).
    pub min_variance: f64,
    /// Maximum allowed signal variance (default `1e6`).
    pub max_variance: f64,
    /// Whether to also optimize observation noise variance (default `false` for deterministic
    /// simulation surrogates where jitter is fixed).
    pub optimize_noise: bool,
    /// Minimum allowed noise variance when `optimize_noise` is `true` (default `1e-10`).
    pub min_noise: f64,
    /// Maximum allowed noise variance when `optimize_noise` is `true` (default `1e2`).
    pub max_noise: f64,
}

impl Default for GpFitOptions {
    fn default() -> Self {
        Self {
            max_iters: 80,
            grad_tol: 1e-5,
            min_length_scale: 1e-3,
            max_length_scale: 1e3,
            min_variance: 1e-6,
            max_variance: 1e6,
            optimize_noise: false,
            min_noise: 1e-10,
            max_noise: 1e2,
        }
    }
}

impl GpFitOptions {
    /// Set maximum optimizer iterations.
    #[must_use]
    pub const fn with_max_iters(mut self, max_iters: usize) -> Self {
        self.max_iters = max_iters;
        self
    }

    /// Set stopping tolerance on the log-space gradient norm.
    #[must_use]
    pub const fn with_grad_tol(mut self, grad_tol: f64) -> Self {
        self.grad_tol = grad_tol;
        self
    }

    /// Set lower and upper bounds on length scales.
    #[must_use]
    pub const fn with_length_scale_bounds(mut self, min: f64, max: f64) -> Self {
        self.min_length_scale = min;
        self.max_length_scale = max;
        self
    }

    /// Set lower and upper bounds on signal variance.
    #[must_use]
    pub const fn with_variance_bounds(mut self, min: f64, max: f64) -> Self {
        self.min_variance = min;
        self.max_variance = max;
        self
    }

    /// Enable or disable noise-variance optimization and configure its bounds.
    #[must_use]
    pub const fn with_optimize_noise(mut self, optimize: bool, min: f64, max: f64) -> Self {
        self.optimize_noise = optimize;
        self.min_noise = min;
        self.max_noise = max;
        self
    }

    fn validate(&self) -> Result<(), Error> {
        if !self.grad_tol.is_finite()
            || self.grad_tol <= 0.0
            || !self.min_length_scale.is_finite()
            || !self.max_length_scale.is_finite()
            || self.min_length_scale <= 0.0
            || self.min_length_scale > self.max_length_scale
            || !self.min_variance.is_finite()
            || !self.max_variance.is_finite()
            || self.min_variance <= 0.0
            || self.min_variance > self.max_variance
        {
            return Err(Error::NonFinite);
        }

        if self.optimize_noise
            && (!self.min_noise.is_finite()
                || !self.max_noise.is_finite()
                || self.min_noise <= 0.0
                || self.min_noise > self.max_noise)
        {
            return Err(Error::NonFinite);
        }

        Ok(())
    }
}

/// Reusable scratch workspace for zero-allocation [`GaussianProcess`] and
/// [`GradientEnhancedGp`] predictions of arbitrary size.
#[derive(Clone, Debug, Default)]
pub struct GpWorkspace {
    k_star: Vec<f64>,
    v: Vec<f64>,
}

impl GpWorkspace {
    /// Create a reusable prediction workspace sized for `obs_count` total
    /// observations (`n_points` for [`GaussianProcess`], `n_points * (dim + 1)`
    /// for [`GradientEnhancedGp`]).
    #[must_use]
    pub fn with_capacity(obs_count: usize) -> Self {
        Self {
            k_star: vec![0.0_f64; obs_count],
            v: vec![0.0_f64; obs_count],
        }
    }

    #[inline]
    fn ensure_len(&mut self, len: usize) {
        if self.k_star.len() < len {
            self.k_star.resize(len, 0.0);
        }

        if self.v.len() < len {
            self.v.resize(len, 0.0);
        }
    }
}

/// Cholesky decomposition $A = L L^\top$ for an `n × n` SPD matrix stored row-major.
pub(crate) fn cholesky_lower(n: usize, a: &[f64]) -> Result<Vec<f64>, Error> {
    let mut l = vec![0.0_f64; n * n];

    for i in 0..n {
        let row_i = i * n;

        for j in 0..=i {
            let row_j = j * n;
            let mut sum = a[row_i + j];

            let (li_chunks, li_rem) = l[row_i..row_i + j].as_chunks::<4>();
            let (lj_chunks, lj_rem) = l[row_j..row_j + j].as_chunks::<4>();

            let mut s0 = 0.0_f64;
            let mut s1 = 0.0_f64;
            let mut s2 = 0.0_f64;
            let mut s3 = 0.0_f64;

            for (a4, b4) in li_chunks.iter().zip(lj_chunks) {
                s0 += a4[0] * b4[0];
                s1 += a4[1] * b4[1];
                s2 += a4[2] * b4[2];
                s3 += a4[3] * b4[3];
            }

            let mut dot = (s0 + s1) + (s2 + s3);

            for (&x, &y) in li_rem.iter().zip(lj_rem) {
                dot += x * y;
            }

            sum -= dot;

            if i == j {
                if !sum.is_finite() || sum <= 0.0 {
                    return Err(Error::Shape);
                }

                l[row_i + j] = sum.sqrt();
            } else {
                l[row_i + j] = sum / l[row_j + j];
            }
        }
    }

    Ok(l)
}

#[inline]
fn inv_chol_diag(n: usize, chol_l: &[f64]) -> Vec<f64> {
    (0..n).map(|i| 1.0 / chol_l[i * n + i]).collect()
}

#[inline]
fn dot_unrolled8(a: &[f64], b: &[f64]) -> f64 {
    let (a8, a_rem) = a.as_chunks::<8>();
    let (b8, b_rem) = b.as_chunks::<8>();

    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    let mut s4 = 0.0_f64;
    let mut s5 = 0.0_f64;
    let mut s6 = 0.0_f64;
    let mut s7 = 0.0_f64;

    for (ac, bc) in a8.iter().zip(b8) {
        s0 += ac[0] * bc[0];
        s1 += ac[1] * bc[1];
        s2 += ac[2] * bc[2];
        s3 += ac[3] * bc[3];
        s4 += ac[4] * bc[4];
        s5 += ac[5] * bc[5];
        s6 += ac[6] * bc[6];
        s7 += ac[7] * bc[7];
    }

    let mut dot = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));

    for (&x, &y) in a_rem.iter().zip(b_rem) {
        dot += x * y;
    }

    dot
}

/// Solve `L y = b` by forward substitution using precomputed `inv_diag[i] = 1 / L[i, i]`.
#[inline]
fn solve_lower_inv_diag(n: usize, l: &[f64], inv_diag: &[f64], b: &[f64], out: &mut [f64]) {
    for i in 0..n {
        let row = &l[i * n..i * n + i];
        let dot = dot_unrolled8(row, &out[..i]);
        out[i] = (b[i] - dot) * inv_diag[i];
    }
}

/// Solve `L y = b` by forward substitution (lower-triangular `L` of size `n × n`).
pub(crate) fn solve_lower(n: usize, l: &[f64], b: &[f64], out: &mut [f64]) {
    for i in 0..n {
        let row = &l[i * n..i * n + i];
        let dot = dot_unrolled8(row, &out[..i]);
        out[i] = (b[i] - dot) / l[i * n + i];
    }
}

/// Solve `L^T x = y` by backward substitution.
pub(crate) fn solve_upper_transpose(n: usize, l: &[f64], y: &[f64], out: &mut [f64]) {
    for i in (0..n).rev() {
        let mut sum = y[i];

        for k in (i + 1)..n {
            sum -= l[k * n + i] * out[k];
        }

        out[i] = sum / l[i * n + i];
    }
}

/// Form $W = \boldsymbol{\alpha}\boldsymbol{\alpha}^\top - K^{-1}$ from the Cholesky factor `L`
/// and dual weights `alpha`, returning an `m × m` symmetric row-major matrix.
fn build_lml_weight_matrix(m: usize, chol_l: &[f64], alpha: &[f64]) -> Vec<f64> {
    let mut w = vec![0.0_f64; m * m];
    let mut e = vec![0.0_f64; m];
    let mut tmp = vec![0.0_f64; m];
    let mut col = vec![0.0_f64; m];

    for j in 0..m {
        e.fill(0.0);
        e[j] = 1.0;

        solve_lower(m, chol_l, &e, &mut tmp);
        solve_upper_transpose(m, chol_l, &tmp, &mut col);

        for i in 0..m {
            w[i * m + j] = alpha[i] * alpha[j] - col[i];
        }
    }

    w
}

/// Bounded L-BFGS maximizer on log-hyperparameters using projected backtracking Armijo search.
fn maximize_lml_lbfgs<T>(
    mut theta: Vec<f64>,
    lo: &[f64],
    hi: &[f64],
    options: &GpFitOptions,
    mut eval: impl FnMut(&[f64]) -> Result<(T, f64, Vec<f64>), Error>,
) -> Result<T, Error> {
    let p = theta.len();

    for i in 0..p {
        theta[i] = theta[i].clamp(lo[i], hi[i]);
    }

    let (mut best_model, mut best_val, mut grad) = eval(&theta)?;
    let mem = 8_usize;
    let mut s_hist: Vec<Vec<f64>> = Vec::with_capacity(mem);
    let mut y_hist: Vec<Vec<f64>> = Vec::with_capacity(mem);
    let mut rho_hist: Vec<f64> = Vec::with_capacity(mem);

    for _ in 0..options.max_iters {
        // Compute projected gradient norm (zero out components pushed into active box bounds).
        let mut proj_grad_norm = 0.0_f64;

        for i in 0..p {
            let at_lo = theta[i] <= lo[i] + 1e-12 && grad[i] < 0.0;
            let at_hi = theta[i] >= hi[i] - 1e-12 && grad[i] > 0.0;

            if !at_lo && !at_hi {
                proj_grad_norm = proj_grad_norm.max(grad[i].abs());
            }
        }

        if proj_grad_norm <= options.grad_tol {
            break;
        }

        // Two-loop L-BFGS ascent direction (applied to negative gradient = minimization of -LML).
        let mut q: Vec<f64> = grad.iter().map(|&g| -g).collect();
        let k_len = s_hist.len();
        let mut a_coeff = vec![0.0_f64; k_len];

        for k in (0..k_len).rev() {
            let dot_sq: f64 = s_hist[k].iter().zip(&q).map(|(&s, &qi)| s * qi).sum();
            let ak = rho_hist[k] * dot_sq;
            a_coeff[k] = ak;

            for i in 0..p {
                q[i] -= ak * y_hist[k][i];
            }
        }

        let gamma = if let (Some(sk), Some(yk)) = (s_hist.last(), y_hist.last()) {
            let sy: f64 = sk.iter().zip(yk).map(|(&s, &y)| s * y).sum();
            let yy: f64 = yk.iter().map(|&y| y * y).sum();

            if yy > 1e-24 && sy > 0.0 {
                (sy / yy).clamp(1e-4, 1e4)
            } else {
                1.0
            }
        } else {
            1.0 / (1.0 + proj_grad_norm)
        };

        let mut dir: Vec<f64> = q.iter().map(|&qi| -gamma * qi).collect();

        for k in 0..k_len {
            let dot_yr: f64 = y_hist[k].iter().zip(&dir).map(|(&y, &di)| y * (-di)).sum();
            let beta = rho_hist[k] * dot_yr;

            for i in 0..p {
                dir[i] -= s_hist[k][i] * (a_coeff[k] - beta);
            }
        }

        // Ensure ascent direction; fall back to scaled steepest ascent if curvature went negative.
        let mut dir_dot_g = 0.0_f64;

        for i in 0..p {
            let at_lo = theta[i] <= lo[i] + 1e-12 && dir[i] < 0.0;
            let at_hi = theta[i] >= hi[i] - 1e-12 && dir[i] > 0.0;

            if at_lo || at_hi {
                dir[i] = 0.0;
            }

            dir_dot_g += dir[i] * grad[i];
        }

        if !dir_dot_g.is_finite() || dir_dot_g <= 1e-16 {
            s_hist.clear();
            y_hist.clear();
            rho_hist.clear();

            let scale = 1.0 / (1.0 + proj_grad_norm);
            dir_dot_g = 0.0;

            for i in 0..p {
                let at_lo = theta[i] <= lo[i] + 1e-12 && grad[i] < 0.0;
                let at_hi = theta[i] >= hi[i] - 1e-12 && grad[i] > 0.0;
                dir[i] = if at_lo || at_hi { 0.0 } else { grad[i] * scale };
                dir_dot_g += dir[i] * grad[i];
            }
        }

        // Cap maximum single-step log-change to avoid numerical Cholesky blowup.
        let max_dir = dir.iter().fold(0.0_f64, |acc, &d| acc.max(d.abs()));

        if max_dir > 2.5 {
            let shrink = 2.5 / max_dir;

            for d in &mut dir {
                *d *= shrink;
            }

            dir_dot_g *= shrink;
        }

        // Projected backtracking Armijo line search.
        let mut step = 1.0_f64;
        let mut accepted = None;
        let mut trial = vec![0.0_f64; p];

        for _ in 0..18 {
            for i in 0..p {
                trial[i] = (theta[i] + step * dir[i]).clamp(lo[i], hi[i]);
            }

            if let Ok((cand_model, cand_val, cand_grad)) = eval(&trial)
                && cand_val.is_finite()
                && cand_val >= best_val + 1e-4 * step * dir_dot_g
            {
                accepted = Some((trial.clone(), cand_model, cand_val, cand_grad));
                break;
            }

            step *= 0.5;
        }

        let Some((new_theta, new_model, new_val, new_grad)) = accepted else {
            break;
        };

        let s_vec: Vec<f64> = new_theta
            .iter()
            .zip(&theta)
            .map(|(&nt, &ot)| nt - ot)
            .collect();
        // For minimizing -LML, y_k = (-new_grad) - (-grad) = grad - new_grad.
        let y_vec: Vec<f64> = grad
            .iter()
            .zip(&new_grad)
            .map(|(&og, &ng)| og - ng)
            .collect();
        let sy: f64 = s_vec.iter().zip(&y_vec).map(|(&s, &y)| s * y).sum();

        if sy > 1e-12 {
            if s_hist.len() == mem {
                s_hist.remove(0);
                y_hist.remove(0);
                rho_hist.remove(0);
            }

            s_hist.push(s_vec);
            y_hist.push(y_vec);
            rho_hist.push(1.0 / sy);
        }

        let step_delta = new_val - best_val;
        theta = new_theta;
        best_model = new_model;
        best_val = new_val;
        grad = new_grad;

        if step_delta.abs() <= 1e-12 * (1.0 + best_val.abs()) {
            break;
        }
    }

    Ok(best_model)
}

/// Gaussian Process / Kriging surrogate providing posterior mean, predictive
/// variance, exact predictive gradients, analytical log marginal likelihood
/// gradients, MLE hyperparameter fitting, and Dubrule leave-one-out
/// cross-validation (LOOCV).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct GaussianProcess {
    dim: usize,
    n_points: usize,
    kernel: GpKernel,
    noise_variance: f64,
    prior_mean: f64,
    /// Flattened `n_points * dim` training points.
    points: Vec<f64>,
    /// Centered training targets `y_i - prior_mean`.
    centered_y: Vec<f64>,
    /// Lower Cholesky factor `L` of `K + noise_variance * I`.
    chol_l: Vec<f64>,
    /// Dual weights `alpha = (K + noise_variance * I)^{-1} (y - prior_mean)`.
    alpha: Vec<f64>,
    /// Log marginal likelihood $\log p(y \mid X)$.
    log_marginal_likelihood: f64,
    /// Precomputed per-axis `1 / length_scale`.
    #[cfg_attr(feature = "serde", serde(skip))]
    inv_length_scales: Vec<f64>,
    /// Precomputed `1 / chol_l[i, i]` for division-free triangular solves.
    #[cfg_attr(feature = "serde", serde(skip))]
    inv_chol_diag: Vec<f64>,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for GaussianProcess {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(serde::Deserialize)]
        struct RawGp {
            dim: usize,
            n_points: usize,
            kernel: GpKernel,
            noise_variance: f64,
            prior_mean: f64,
            points: Vec<f64>,
            centered_y: Vec<f64>,
            chol_l: Vec<f64>,
            alpha: Vec<f64>,
            log_marginal_likelihood: f64,
        }

        let raw = RawGp::deserialize(deserializer)?;

        if raw.dim == 0
            || raw.n_points == 0
            || !raw.noise_variance.is_finite()
            || raw.noise_variance < 0.0
            || !raw.prior_mean.is_finite()
            || !raw.log_marginal_likelihood.is_finite()
        {
            return Err(serde::de::Error::custom(
                "invalid GaussianProcess dimensions or scalar parameters",
            ));
        }

        raw.kernel
            .validate(raw.dim)
            .map_err(|_| serde::de::Error::custom("invalid GaussianProcess kernel"))?;

        let expected_pts = raw
            .n_points
            .checked_mul(raw.dim)
            .ok_or_else(|| serde::de::Error::custom("point count overflow"))?;
        let expected_mat = raw
            .n_points
            .checked_mul(raw.n_points)
            .ok_or_else(|| serde::de::Error::custom("covariance size overflow"))?;

        if raw.points.len() != expected_pts
            || raw.centered_y.len() != raw.n_points
            || raw.chol_l.len() != expected_mat
            || raw.alpha.len() != raw.n_points
        {
            return Err(serde::de::Error::custom(
                "GaussianProcess buffer length mismatch",
            ));
        }

        if !raw.points.iter().all(|v| v.is_finite())
            || !raw.centered_y.iter().all(|v| v.is_finite())
            || !raw.chol_l.iter().all(|v| v.is_finite())
            || !raw.alpha.iter().all(|v| v.is_finite())
        {
            return Err(serde::de::Error::custom(
                "non-finite entry in GaussianProcess state",
            ));
        }

        for i in 0..raw.n_points {
            if raw.chol_l[i * raw.n_points + i] <= 0.0 {
                return Err(serde::de::Error::custom(
                    "non-positive Cholesky diagonal in GaussianProcess",
                ));
            }
        }

        let (inv_length_scales, _) = raw.kernel.inv_length_scales(raw.dim);
        let inv_chol_diag = inv_chol_diag(raw.n_points, &raw.chol_l);

        Ok(Self {
            dim: raw.dim,
            n_points: raw.n_points,
            kernel: raw.kernel,
            noise_variance: raw.noise_variance,
            prior_mean: raw.prior_mean,
            points: raw.points,
            centered_y: raw.centered_y,
            chol_l: raw.chol_l,
            alpha: raw.alpha,
            log_marginal_likelihood: raw.log_marginal_likelihood,
            inv_length_scales,
            inv_chol_diag,
        })
    }
}

impl GaussianProcess {
    /// Fit a Gaussian Process surrogate to training sites `points`, targets `values`,
    /// covariance `kernel`, and observation noise variance `noise_variance >= 0.0`.
    ///
    /// # Errors
    ///
    /// Rejects empty or inconsistent shapes, non-finite inputs, invalid kernel or
    /// negative noise variance, or a non-positive-definite covariance matrix
    /// (e.g. duplicate points with `noise_variance == 0.0`).
    pub fn fit(
        points: &[&[f64]],
        values: &[f64],
        kernel: GpKernel,
        noise_variance: f64,
    ) -> Result<Self, Error> {
        if !noise_variance.is_finite() || noise_variance < 0.0 {
            return Err(Error::NonFinite);
        }

        let n = points.len();

        if n == 0 {
            return Err(Error::Shape);
        }

        if values.len() != n {
            return Err(Error::SampleCount {
                expected: n,
                actual: values.len(),
            });
        }

        let dim = points[0].len();

        if dim == 0 {
            return Err(Error::Shape);
        }

        kernel.validate(dim)?;

        let mut flat = Vec::with_capacity(n.checked_mul(dim).ok_or(Error::Shape)?);
        let mut mean_sum = 0.0_f64;

        for (i, (pt, &val)) in points.iter().zip(values.iter()).enumerate() {
            if pt.len() != dim {
                return Err(Error::Shape);
            }

            if !val.is_finite() {
                return Err(Error::NonFiniteSample { index: i });
            }

            mean_sum += val;

            for &c in *pt {
                if !c.is_finite() {
                    return Err(Error::NonFiniteSample { index: i });
                }

                flat.push(c);
            }
        }

        let prior_mean = mean_sum / (n as f64);
        let centered_y: Vec<f64> = values.iter().map(|&y| y - prior_mean).collect();

        Self::from_validated(dim, n, flat, prior_mean, centered_y, kernel, noise_variance)
    }

    fn from_validated(
        dim: usize,
        n: usize,
        points: Vec<f64>,
        prior_mean: f64,
        centered_y: Vec<f64>,
        kernel: GpKernel,
        noise_variance: f64,
    ) -> Result<Self, Error> {
        let mut gram = vec![0.0_f64; n * n];

        for i in 0..n {
            let pi = &points[i * dim..(i + 1) * dim];
            gram[i * n + i] = kernel.variance() + noise_variance;

            for j in (i + 1)..n {
                let pj = &points[j * dim..(j + 1) * dim];
                let kij = kernel.eval(pi, pj);
                gram[i * n + j] = kij;
                gram[j * n + i] = kij;
            }
        }

        let chol_l = cholesky_lower(n, &gram)?;
        let mut tmp = vec![0.0_f64; n];
        let mut alpha = vec![0.0_f64; n];

        solve_lower(n, &chol_l, &centered_y, &mut tmp);
        solve_upper_transpose(n, &chol_l, &tmp, &mut alpha);

        let mut data_fit = 0.0_f64;
        let mut log_det_half = 0.0_f64;

        for i in 0..n {
            data_fit += centered_y[i] * alpha[i];
            log_det_half += chol_l[i * n + i].ln();
        }

        let log_marginal_likelihood =
            -0.5 * data_fit - log_det_half - 0.5 * (n as f64) * core::f64::consts::TAU.ln();

        let (inv_length_scales, _) = kernel.inv_length_scales(dim);
        let inv_chol_diag = inv_chol_diag(n, &chol_l);

        Ok(Self {
            dim,
            n_points: n,
            kernel,
            noise_variance,
            prior_mean,
            points,
            centered_y,
            chol_l,
            alpha,
            log_marginal_likelihood,
            inv_length_scales,
            inv_chol_diag,
        })
    }

    /// Fit a Gaussian Process surrogate by maximizing the exact log marginal
    /// likelihood over kernel hyperparameters (and optionally `noise_variance`)
    /// using bounded L-BFGS with analytical LML gradients.
    ///
    /// # Errors
    ///
    /// Rejects invalid data, options, initial kernel, or initial covariance failure.
    pub fn fit_mle(
        points: &[&[f64]],
        values: &[f64],
        initial_kernel: GpKernel,
        initial_noise: f64,
        options: GpFitOptions,
    ) -> Result<Self, Error> {
        options.validate()?;

        let initial = Self::fit(points, values, initial_kernel.clone(), initial_noise)?;
        let dim = initial.dim;
        let n = initial.n_points;
        let flat = initial.points;
        let prior_mean = initial.prior_mean;
        let centered_y = initial.centered_y;

        let n_ls = initial_kernel.length_scale_count();
        let opt_noise = options.optimize_noise;
        let mut theta = Vec::with_capacity(1 + n_ls + usize::from(opt_noise));
        let mut lo = Vec::with_capacity(theta.capacity());
        let mut hi = Vec::with_capacity(theta.capacity());

        theta.push(initial_kernel.variance().ln());
        lo.push(options.min_variance.ln());
        hi.push(options.max_variance.ln());

        for m in 0..n_ls {
            theta.push(initial_kernel.length_scale_at(m).ln());
            lo.push(options.min_length_scale.ln());
            hi.push(options.max_length_scale.ln());
        }

        if opt_noise {
            theta.push(initial_noise.max(options.min_noise).ln());
            lo.push(options.min_noise.ln());
            hi.push(options.max_noise.ln());
        }

        maximize_lml_lbfgs(theta, &lo, &hi, &options, |params| {
            let variance = params[0].exp();
            let ls: Vec<f64> = params[1..=n_ls].iter().map(|&v| v.exp()).collect();
            let noise = if opt_noise {
                params[1 + n_ls].exp()
            } else {
                initial_noise
            };
            let kernel = initial_kernel.with_params(variance, &ls);
            let gp = Self::from_validated(
                dim,
                n,
                flat.clone(),
                prior_mean,
                centered_y.clone(),
                kernel,
                noise,
            )?;
            let lml = gp.log_marginal_likelihood();
            let g = gp.log_marginal_likelihood_gradient();
            let mut g_vec = Vec::with_capacity(params.len());

            g_vec.push(g.d_log_variance);
            g_vec.extend_from_slice(&g.d_log_length_scales);

            if opt_noise {
                g_vec.push(g.d_log_noise_variance);
            }

            Ok((gp, lml, g_vec))
        })
    }

    /// Input space dimension `d`.
    #[inline]
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Number of training observations.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.n_points
    }

    /// Always `false` for a fitted GP.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.n_points == 0
    }

    /// Borrow the covariance kernel.
    #[inline]
    #[must_use]
    pub const fn kernel(&self) -> &GpKernel {
        &self.kernel
    }

    /// Sample mean subtracted prior to conditioning.
    #[inline]
    #[must_use]
    pub const fn prior_mean(&self) -> f64 {
        self.prior_mean
    }

    /// Observation noise variance $\sigma_n^2$.
    #[inline]
    #[must_use]
    pub const fn noise_variance(&self) -> f64 {
        self.noise_variance
    }

    /// Log marginal likelihood $\log p(y \mid X)$ for hyperparameter selection.
    #[inline]
    #[must_use]
    pub const fn log_marginal_likelihood(&self) -> f64 {
        self.log_marginal_likelihood
    }

    /// Compute the exact analytical gradient of $\log p(\mathbf{y} \mid X, \theta)$
    /// with respect to $(\log \sigma_f^2, \log \ell_m, \log \sigma_n^2)$ via
    /// Rasmussen & Williams Eq. 5.9:
    ///
    /// $$\frac{\partial \log p}{\partial \theta_j} = \frac{1}{2} \operatorname{tr}\!\left((\boldsymbol{\alpha}\boldsymbol{\alpha}^\top - K^{-1}) \frac{\partial K}{\partial \theta_j}\right)$$
    #[must_use]
    pub fn log_marginal_likelihood_gradient(&self) -> GpLmlGradient {
        let n = self.n_points;
        let dim = self.dim;
        let w = build_lml_weight_matrix(n, &self.chol_l, &self.alpha);
        let is_ard = self.kernel.is_ard();
        let n_ls = self.kernel.length_scale_count();

        let mut d_log_var = 0.0_f64;
        let mut d_log_ls = vec![0.0_f64; n_ls];
        let mut d_log_noise = 0.0_f64;
        let mut pair_d_ls = vec![0.0_f64; dim];

        for i in 0..n {
            let pi = &self.points[i * dim..(i + 1) * dim];
            let w_ii = w[i * n + i];

            d_log_var += w_ii * self.kernel.variance();
            d_log_noise += w_ii * self.noise_variance;

            for j in (i + 1)..n {
                let pj = &self.points[j * dim..(j + 1) * dim];
                let w_ij = w[i * n + j];
                let k_ij = self.kernel.eval(pi, pj);

                // Symmetric off-diagonal contribution counted twice, then multiplied by 0.5 below.
                d_log_var += 2.0 * w_ij * k_ij;

                self.kernel.eval_d_log_length_scales(pi, pj, &mut pair_d_ls);

                if is_ard {
                    for m in 0..dim {
                        d_log_ls[m] += 2.0 * w_ij * pair_d_ls[m];
                    }
                } else {
                    let sum: f64 = pair_d_ls.iter().sum();
                    d_log_ls[0] += 2.0 * w_ij * sum;
                }
            }
        }

        for g in &mut d_log_ls {
            *g *= 0.5;
        }

        GpLmlGradient {
            d_log_variance: 0.5 * d_log_var,
            d_log_length_scales: d_log_ls,
            d_log_noise_variance: 0.5 * d_log_noise,
            d_log_grad_noise_variance: 0.0,
        }
    }

    /// Allocate a reusable [`GpWorkspace`] sized for zero-allocation [`Self::predict_with_workspace`] calls.
    #[must_use]
    pub fn new_workspace(&self) -> GpWorkspace {
        GpWorkspace::with_capacity(self.n_points)
    }

    /// Predict posterior mean only at `x` (avoids the triangular variance solve and allocates zero heap memory).
    ///
    /// # Errors
    ///
    /// Rejects wrong dimension or non-finite coordinates.
    pub fn predict_mean(&self, x: &[f64]) -> Result<f64, Error> {
        if x.len() != self.dim {
            return Err(Error::Shape);
        }

        if !x.iter().all(|v| v.is_finite()) {
            return Err(Error::NonFinite);
        }

        let family = self.kernel.family();
        let var = self.kernel.variance();
        let inv_l = &self.inv_length_scales;
        let d = self.dim;
        let mut sum = self.prior_mean;

        for (i, &ai) in self.alpha.iter().enumerate() {
            let pi = &self.points[i * d..(i + 1) * d];
            sum += GpKernel::eval_precomputed(family, var, inv_l, x, pi) * ai;
        }

        if sum.is_finite() {
            Ok(sum)
        } else {
            Err(Error::NonFinite)
        }
    }

    #[inline]
    fn predict_into_slices(
        &self,
        x: &[f64],
        k_star: &mut [f64],
        v: &mut [f64],
    ) -> Result<GpPrediction, Error> {
        let n = self.n_points;
        let d = self.dim;
        let family = self.kernel.family();
        let var = self.kernel.variance();
        let inv_l = &self.inv_length_scales;
        let mut mean = self.prior_mean;

        for (i, (slot, &ai)) in k_star[..n].iter_mut().zip(&self.alpha).enumerate() {
            let pi = &self.points[i * d..(i + 1) * d];
            let k = GpKernel::eval_precomputed(family, var, inv_l, x, pi);
            *slot = k;
            mean += k * ai;
        }

        solve_lower_inv_diag(
            n,
            &self.chol_l,
            &self.inv_chol_diag,
            &k_star[..n],
            &mut v[..n],
        );

        let v_norm_sq = dot_unrolled8(&v[..n], &v[..n]);
        let variance = (var - v_norm_sq).max(0.0);

        if !mean.is_finite() || !variance.is_finite() {
            return Err(Error::NonFinite);
        }

        Ok(GpPrediction {
            mean,
            variance,
            std_dev: variance.sqrt(),
        })
    }

    /// Predict posterior mean, latent variance $\sigma^2(x) \ge 0$, and standard
    /// deviation $\sigma(x)$ at query point `x` using a reusable [`GpWorkspace`]
    /// with zero heap allocations once initialized.
    ///
    /// # Errors
    ///
    /// Rejects wrong dimension or non-finite coordinates.
    pub fn predict_with_workspace(
        &self,
        x: &[f64],
        workspace: &mut GpWorkspace,
    ) -> Result<GpPrediction, Error> {
        if x.len() != self.dim {
            return Err(Error::Shape);
        }

        if !x.iter().all(|v| v.is_finite()) {
            return Err(Error::NonFinite);
        }

        let n = self.n_points;
        workspace.ensure_len(n);

        self.predict_into_slices(x, &mut workspace.k_star[..n], &mut workspace.v[..n])
    }

    /// Predict posterior mean, latent variance $\sigma^2(x) \ge 0$, and standard
    /// deviation $\sigma(x)$ at query point `x`.
    ///
    /// # Errors
    ///
    /// Rejects wrong dimension or non-finite coordinates.
    pub fn predict(&self, x: &[f64]) -> Result<GpPrediction, Error> {
        if x.len() != self.dim {
            return Err(Error::Shape);
        }

        if !x.iter().all(|v| v.is_finite()) {
            return Err(Error::NonFinite);
        }

        let n = self.n_points;

        if n <= 128 {
            let mut k_star = [0.0_f64; 128];
            let mut v = [0.0_f64; 128];

            return self.predict_into_slices(x, &mut k_star[..n], &mut v[..n]);
        }

        let mut k_star = vec![0.0_f64; n];
        let mut v = vec![0.0_f64; n];

        self.predict_into_slices(x, &mut k_star, &mut v)
    }

    /// Predict posterior mean, variance, standard deviation, and exact spatial
    /// gradients $\nabla_x \hat{y}(x)$ and $\nabla_x \sigma^2(x)$ at `x`.
    ///
    /// # Errors
    ///
    /// Rejects wrong dimension or non-finite coordinates.
    pub fn predict_with_gradient(&self, x: &[f64]) -> Result<GpPredictionWithGradient, Error> {
        if x.len() != self.dim {
            return Err(Error::Shape);
        }

        if !x.iter().all(|v| v.is_finite()) {
            return Err(Error::NonFinite);
        }

        let n = self.n_points;
        let d = self.dim;
        let mut k_star = vec![0.0_f64; n];
        let mut dk_star = vec![0.0_f64; n * d];
        let mut mean = self.prior_mean;
        let mut mean_grad = vec![0.0_f64; d];

        for i in 0..n {
            let pi = &self.points[i * d..(i + 1) * d];
            let g_slice = &mut dk_star[i * d..(i + 1) * d];
            let k = self.kernel.eval_with_grad_a(x, pi, g_slice);
            let ai = self.alpha[i];

            k_star[i] = k;
            mean += k * ai;

            for axis in 0..d {
                mean_grad[axis] += g_slice[axis] * ai;
            }
        }

        let mut v = vec![0.0_f64; n];
        let mut k_inv_kstar = vec![0.0_f64; n];

        solve_lower(n, &self.chol_l, &k_star, &mut v);
        solve_upper_transpose(n, &self.chol_l, &v, &mut k_inv_kstar);

        let v_norm_sq: f64 = v.iter().map(|&vi| vi * vi).sum();
        let variance = (self.kernel.variance() - v_norm_sq).max(0.0);

        // d(sigma^2)/dx_p = -2 (dk_*/dx_p)^T K^{-1} k_*.
        let mut variance_grad = vec![0.0_f64; d];

        for i in 0..n {
            let coeff = -2.0 * k_inv_kstar[i];
            let g_slice = &dk_star[i * d..(i + 1) * d];

            for axis in 0..d {
                variance_grad[axis] += coeff * g_slice[axis];
            }
        }

        if !mean.is_finite()
            || !variance.is_finite()
            || !mean_grad.iter().all(|g| g.is_finite())
            || !variance_grad.iter().all(|g| g.is_finite())
        {
            return Err(Error::NonFinite);
        }

        Ok(GpPredictionWithGradient {
            mean,
            variance,
            std_dev: variance.sqrt(),
            mean_grad,
            variance_grad,
        })
    }

    /// Compute exact analytical leave-one-out cross-validation (LOOCV) predictions
    /// for all `n` training points using Dubrule's formula (Rasmussen & Williams
    /// Eq. 5.12):
    ///
    /// $$\mu_{-i} = y_i - \frac{\alpha_i}{[K^{-1}]_{ii}}, \qquad \sigma^2_{-i} = \frac{1}{[K^{-1}]_{ii}}$$
    #[must_use]
    pub fn leave_one_out(&self) -> Vec<GpPrediction> {
        let n = self.n_points;
        let mut out = Vec::with_capacity(n);
        let mut e_i = vec![0.0_f64; n];
        let mut v = vec![0.0_f64; n];

        for i in 0..n {
            e_i.fill(0.0);
            e_i[i] = 1.0;
            solve_lower(n, &self.chol_l, &e_i, &mut v);

            let k_inv_ii: f64 = v.iter().map(|&x| x * x).sum();
            let y_i = self.centered_y[i] + self.prior_mean;
            let mean = y_i - self.alpha[i] / k_inv_ii;
            let variance = (1.0 / k_inv_ii).max(0.0);

            out.push(GpPrediction {
                mean,
                variance,
                std_dev: variance.sqrt(),
            });
        }

        out
    }
}

/// Gradient-Enhanced Kriging (`GEK`) surrogate jointly conditioning on both
/// scalar function values $f(\mathbf{x}_i)$ and exact adjoint gradients
/// $\nabla f(\mathbf{x}_i)$ via the full $(1 + d) \times (1 + d)$ block
/// covariance kernel.
///
/// For smooth design spaces of dimension $d$, each gradient observation supplies
/// $d$ additional linear constraints on the latent Gaussian Process, typically
/// reducing prediction RMSE by `5×–20×` compared to value-only GP surrogates.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct GradientEnhancedGp {
    dim: usize,
    n_points: usize,
    kernel: GpKernel,
    value_noise: f64,
    grad_noise: f64,
    prior_mean: f64,
    /// Flattened `n_points * dim` training coordinates.
    points: Vec<f64>,
    /// Stacked observation vector of length `m = n_points * (dim + 1)`, ordered
    /// per site as `[y_i - prior_mean, df_i/dx_0, ..., df_i/dx_{d-1}]`.
    observations: Vec<f64>,
    /// Lower Cholesky factor `L` of the `m × m` block covariance matrix.
    chol_l: Vec<f64>,
    /// Dual weights `alpha = K_gek^{-1} observations` of length `m`.
    alpha: Vec<f64>,
    /// Log marginal likelihood $\log p(\mathbf{y}, \nabla\mathbf{y} \mid X)$.
    log_marginal_likelihood: f64,
    /// Precomputed per-axis `1 / length_scale`.
    #[cfg_attr(feature = "serde", serde(skip))]
    inv_length_scales: Vec<f64>,
    /// Precomputed per-axis `1 / length_scale^2`.
    #[cfg_attr(feature = "serde", serde(skip))]
    inv_length_scales_sq: Vec<f64>,
    /// Precomputed `1 / chol_l[i, i]` for division-free triangular solves.
    #[cfg_attr(feature = "serde", serde(skip))]
    inv_chol_diag: Vec<f64>,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for GradientEnhancedGp {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(serde::Deserialize)]
        struct RawGek {
            dim: usize,
            n_points: usize,
            kernel: GpKernel,
            value_noise: f64,
            grad_noise: f64,
            prior_mean: f64,
            points: Vec<f64>,
            observations: Vec<f64>,
            chol_l: Vec<f64>,
            alpha: Vec<f64>,
            log_marginal_likelihood: f64,
        }

        let raw = RawGek::deserialize(deserializer)?;

        if raw.dim == 0
            || raw.n_points == 0
            || !raw.value_noise.is_finite()
            || raw.value_noise < 0.0
            || !raw.grad_noise.is_finite()
            || raw.grad_noise < 0.0
            || !raw.prior_mean.is_finite()
            || !raw.log_marginal_likelihood.is_finite()
        {
            return Err(serde::de::Error::custom(
                "invalid GradientEnhancedGp dimensions or scalar parameters",
            ));
        }

        raw.kernel
            .validate(raw.dim)
            .map_err(|_| serde::de::Error::custom("invalid GradientEnhancedGp kernel"))?;

        let stride = raw
            .dim
            .checked_add(1)
            .ok_or_else(|| serde::de::Error::custom("dimension overflow"))?;
        let m = raw
            .n_points
            .checked_mul(stride)
            .ok_or_else(|| serde::de::Error::custom("observation count overflow"))?;
        let expected_pts = raw
            .n_points
            .checked_mul(raw.dim)
            .ok_or_else(|| serde::de::Error::custom("point count overflow"))?;
        let expected_mat = m
            .checked_mul(m)
            .ok_or_else(|| serde::de::Error::custom("covariance size overflow"))?;

        if raw.points.len() != expected_pts
            || raw.observations.len() != m
            || raw.chol_l.len() != expected_mat
            || raw.alpha.len() != m
        {
            return Err(serde::de::Error::custom(
                "GradientEnhancedGp buffer length mismatch",
            ));
        }

        if !raw.points.iter().all(|v| v.is_finite())
            || !raw.observations.iter().all(|v| v.is_finite())
            || !raw.chol_l.iter().all(|v| v.is_finite())
            || !raw.alpha.iter().all(|v| v.is_finite())
        {
            return Err(serde::de::Error::custom(
                "non-finite entry in GradientEnhancedGp state",
            ));
        }

        for i in 0..m {
            if raw.chol_l[i * m + i] <= 0.0 {
                return Err(serde::de::Error::custom(
                    "non-positive Cholesky diagonal in GradientEnhancedGp",
                ));
            }
        }

        let (inv_length_scales, inv_length_scales_sq) = raw.kernel.inv_length_scales(raw.dim);
        let inv_chol_diag = inv_chol_diag(m, &raw.chol_l);

        Ok(Self {
            dim: raw.dim,
            n_points: raw.n_points,
            kernel: raw.kernel,
            value_noise: raw.value_noise,
            grad_noise: raw.grad_noise,
            prior_mean: raw.prior_mean,
            points: raw.points,
            observations: raw.observations,
            chol_l: raw.chol_l,
            alpha: raw.alpha,
            log_marginal_likelihood: raw.log_marginal_likelihood,
            inv_length_scales,
            inv_length_scales_sq,
            inv_chol_diag,
        })
    }
}

impl GradientEnhancedGp {
    /// Fit a Gradient-Enhanced Kriging surrogate to sites `points`, scalar targets
    /// `values`, and exact gradients `gradients` (`gradients[i].len() == dim`),
    /// using covariance `kernel`, value observation noise variance `value_noise >= 0`,
    /// and gradient observation noise variance `grad_noise >= 0`.
    ///
    /// # Errors
    ///
    /// Rejects empty or mismatched shapes, non-finite coordinates/values/gradients,
    /// invalid kernel or negative noise variances, or a non-SPD block covariance
    /// matrix.
    pub fn fit(
        points: &[&[f64]],
        values: &[f64],
        gradients: &[&[f64]],
        kernel: GpKernel,
        value_noise: f64,
        grad_noise: f64,
    ) -> Result<Self, Error> {
        if !value_noise.is_finite()
            || value_noise < 0.0
            || !grad_noise.is_finite()
            || grad_noise < 0.0
        {
            return Err(Error::NonFinite);
        }

        let n = points.len();

        if n == 0 {
            return Err(Error::Shape);
        }

        if values.len() != n {
            return Err(Error::SampleCount {
                expected: n,
                actual: values.len(),
            });
        }

        if gradients.len() != n {
            return Err(Error::SampleCount {
                expected: n,
                actual: gradients.len(),
            });
        }

        let dim = points[0].len();

        if dim == 0 {
            return Err(Error::Shape);
        }

        kernel.validate(dim)?;

        let stride = dim.checked_add(1).ok_or(Error::Shape)?;
        let m = n.checked_mul(stride).ok_or(Error::Shape)?;
        let mut flat = Vec::with_capacity(n.checked_mul(dim).ok_or(Error::Shape)?);
        let mut mean_sum = 0.0_f64;

        for (i, ((pt, &val), grad)) in points
            .iter()
            .zip(values.iter())
            .zip(gradients.iter())
            .enumerate()
        {
            if pt.len() != dim || grad.len() != dim {
                return Err(Error::Shape);
            }

            if !val.is_finite()
                || !pt.iter().all(|c| c.is_finite())
                || !grad.iter().all(|g| g.is_finite())
            {
                return Err(Error::NonFiniteSample { index: i });
            }

            mean_sum += val;
            flat.extend_from_slice(pt);
        }

        let prior_mean = mean_sum / (n as f64);
        let mut observations = Vec::with_capacity(m);

        for (&val, grad) in values.iter().zip(gradients.iter()) {
            observations.push(val - prior_mean);
            observations.extend_from_slice(grad);
        }

        Self::from_validated(
            dim,
            n,
            flat,
            prior_mean,
            observations,
            kernel,
            value_noise,
            grad_noise,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn from_validated(
        dim: usize,
        n: usize,
        points: Vec<f64>,
        prior_mean: f64,
        observations: Vec<f64>,
        kernel: GpKernel,
        value_noise: f64,
        grad_noise: f64,
    ) -> Result<Self, Error> {
        let stride = dim + 1;
        let m = n * stride;
        let mut gram = vec![0.0_f64; m.checked_mul(m).ok_or(Error::Shape)?];
        let mut block = vec![0.0_f64; stride * stride];
        let mut u_buf = vec![0.0_f64; dim];
        let mut g_buf = vec![0.0_f64; dim];

        for i in 0..n {
            let pi = &points[i * dim..(i + 1) * dim];
            let row0 = i * stride;

            for j in i..n {
                let pj = &points[j * dim..(j + 1) * dim];
                let col0 = j * stride;

                kernel.eval_gek_block(pi, pj, &mut block, &mut u_buf, &mut g_buf);

                if i == j {
                    for r in 0..stride {
                        for c in 0..stride {
                            let mut val = block[r * stride + c];

                            if r == c {
                                val += if r == 0 { value_noise } else { grad_noise };
                            }

                            gram[(row0 + r) * m + (col0 + c)] = val;
                        }
                    }
                } else {
                    for r in 0..stride {
                        for c in 0..stride {
                            let val = block[r * stride + c];
                            gram[(row0 + r) * m + (col0 + c)] = val;
                            gram[(col0 + c) * m + (row0 + r)] = val;
                        }
                    }
                }
            }
        }

        let chol_l = cholesky_lower(m, &gram)?;
        let mut tmp = vec![0.0_f64; m];
        let mut alpha = vec![0.0_f64; m];

        solve_lower(m, &chol_l, &observations, &mut tmp);
        solve_upper_transpose(m, &chol_l, &tmp, &mut alpha);

        let mut data_fit = 0.0_f64;
        let mut log_det_half = 0.0_f64;

        for i in 0..m {
            data_fit += observations[i] * alpha[i];
            log_det_half += chol_l[i * m + i].ln();
        }

        let log_marginal_likelihood =
            -0.5 * data_fit - log_det_half - 0.5 * (m as f64) * core::f64::consts::TAU.ln();

        let (inv_length_scales, inv_length_scales_sq) = kernel.inv_length_scales(dim);
        let inv_chol_diag = inv_chol_diag(m, &chol_l);

        Ok(Self {
            dim,
            n_points: n,
            kernel,
            value_noise,
            grad_noise,
            prior_mean,
            points,
            observations,
            chol_l,
            alpha,
            log_marginal_likelihood,
            inv_length_scales,
            inv_length_scales_sq,
            inv_chol_diag,
        })
    }

    /// Fit a [`GradientEnhancedGp`] by maximizing the exact joint value+gradient
    /// log marginal likelihood over kernel hyperparameters using bounded L-BFGS.
    ///
    /// # Errors
    ///
    /// Rejects invalid data, options, initial kernel, or initial covariance failure.
    pub fn fit_mle(
        points: &[&[f64]],
        values: &[f64],
        gradients: &[&[f64]],
        initial_kernel: GpKernel,
        value_noise: f64,
        grad_noise: f64,
        options: GpFitOptions,
    ) -> Result<Self, Error> {
        options.validate()?;

        let initial = Self::fit(
            points,
            values,
            gradients,
            initial_kernel.clone(),
            value_noise,
            grad_noise,
        )?;
        let dim = initial.dim;
        let n = initial.n_points;
        let flat = initial.points;
        let prior_mean = initial.prior_mean;
        let observations = initial.observations;

        let n_ls = initial_kernel.length_scale_count();
        let opt_noise = options.optimize_noise;
        let mut theta = Vec::with_capacity(1 + n_ls + 2 * usize::from(opt_noise));
        let mut lo = Vec::with_capacity(theta.capacity());
        let mut hi = Vec::with_capacity(theta.capacity());

        theta.push(initial_kernel.variance().ln());
        lo.push(options.min_variance.ln());
        hi.push(options.max_variance.ln());

        for m in 0..n_ls {
            theta.push(initial_kernel.length_scale_at(m).ln());
            lo.push(options.min_length_scale.ln());
            hi.push(options.max_length_scale.ln());
        }

        if opt_noise {
            theta.push(value_noise.max(options.min_noise).ln());
            lo.push(options.min_noise.ln());
            hi.push(options.max_noise.ln());

            theta.push(grad_noise.max(options.min_noise).ln());
            lo.push(options.min_noise.ln());
            hi.push(options.max_noise.ln());
        }

        maximize_lml_lbfgs(theta, &lo, &hi, &options, |params| {
            let variance = params[0].exp();
            let ls: Vec<f64> = params[1..=n_ls].iter().map(|&v| v.exp()).collect();
            let (vn, gn) = if opt_noise {
                (params[1 + n_ls].exp(), params[2 + n_ls].exp())
            } else {
                (value_noise, grad_noise)
            };
            let kernel = initial_kernel.with_params(variance, &ls);
            let gek = Self::from_validated(
                dim,
                n,
                flat.clone(),
                prior_mean,
                observations.clone(),
                kernel,
                vn,
                gn,
            )?;
            let lml = gek.log_marginal_likelihood();
            let g = gek.log_marginal_likelihood_gradient();
            let mut g_vec = Vec::with_capacity(params.len());

            g_vec.push(g.d_log_variance);
            g_vec.extend_from_slice(&g.d_log_length_scales);

            if opt_noise {
                g_vec.push(g.d_log_noise_variance);
                g_vec.push(g.d_log_grad_noise_variance);
            }

            Ok((gek, lml, g_vec))
        })
    }

    /// Input space dimension `d`.
    #[inline]
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Number of training sites (`total_observations == len() * (dim() + 1)`).
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.n_points
    }

    /// Always `false` for a fitted GEK model.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.n_points == 0
    }

    /// Borrow the covariance kernel.
    #[inline]
    #[must_use]
    pub const fn kernel(&self) -> &GpKernel {
        &self.kernel
    }

    /// Value observation noise variance $\sigma_n^2$.
    #[inline]
    #[must_use]
    pub const fn value_noise(&self) -> f64 {
        self.value_noise
    }

    /// Gradient observation noise variance $\sigma_g^2$.
    #[inline]
    #[must_use]
    pub const fn grad_noise(&self) -> f64 {
        self.grad_noise
    }

    /// Joint value+gradient log marginal likelihood $\log p(\mathbf{y}, \nabla \mathbf{y} \mid X)$.
    #[inline]
    #[must_use]
    pub const fn log_marginal_likelihood(&self) -> f64 {
        self.log_marginal_likelihood
    }

    /// Exact analytical gradient of the joint GEK log marginal likelihood with
    /// respect to $(\log \sigma_f^2, \log \ell_m, \log \sigma_n^2, \log \sigma_g^2)$.
    #[must_use]
    pub fn log_marginal_likelihood_gradient(&self) -> GpLmlGradient {
        let d = self.dim;
        let n = self.n_points;
        let stride = d + 1;
        let m = n * stride;
        let w = build_lml_weight_matrix(m, &self.chol_l, &self.alpha);
        let is_ard = self.kernel.is_ard();
        let n_ls = self.kernel.length_scale_count();

        let mut d_log_var = 0.0_f64;
        let mut d_log_ls = vec![0.0_f64; n_ls];
        let mut d_log_vnoise = 0.0_f64;
        let mut d_log_gnoise = 0.0_f64;

        let mut block = vec![0.0_f64; stride * stride];
        let mut dblock = vec![0.0_f64; stride * stride];
        let mut u_buf = vec![0.0_f64; d];
        let mut g_buf = vec![0.0_f64; d];

        for i in 0..n {
            let pi = &self.points[i * d..(i + 1) * d];
            let row0 = i * stride;

            d_log_vnoise += w[row0 * m + row0] * self.value_noise;

            for r in 1..stride {
                let idx = row0 + r;
                d_log_gnoise += w[idx * m + idx] * self.grad_noise;
            }

            for j in i..n {
                let pj = &self.points[j * d..(j + 1) * d];
                let col0 = j * stride;
                let sym = if i == j { 1.0 } else { 2.0 };

                self.kernel
                    .eval_gek_block(pi, pj, &mut block, &mut u_buf, &mut g_buf);

                let mut var_dot = 0.0_f64;

                for r in 0..stride {
                    for c in 0..stride {
                        var_dot += w[(row0 + r) * m + (col0 + c)] * block[r * stride + c];
                    }
                }

                d_log_var += sym * var_dot;

                for axis_m in 0..d {
                    self.kernel
                        .eval_gek_block_d_log_l(pi, pj, axis_m, &mut dblock, &mut g_buf);

                    let mut ls_dot = 0.0_f64;

                    for r in 0..stride {
                        for c in 0..stride {
                            ls_dot += w[(row0 + r) * m + (col0 + c)] * dblock[r * stride + c];
                        }
                    }

                    let slot = if is_ard { axis_m } else { 0 };
                    d_log_ls[slot] += sym * ls_dot;
                }
            }
        }

        for g in &mut d_log_ls {
            *g *= 0.5;
        }

        GpLmlGradient {
            d_log_variance: 0.5 * d_log_var,
            d_log_length_scales: d_log_ls,
            d_log_noise_variance: 0.5 * d_log_vnoise,
            d_log_grad_noise_variance: 0.5 * d_log_gnoise,
        }
    }

    /// Allocate a reusable [`GpWorkspace`] sized for zero-allocation [`Self::predict_with_workspace`] calls.
    #[must_use]
    pub fn new_workspace(&self) -> GpWorkspace {
        GpWorkspace::with_capacity(self.n_points * (self.dim + 1))
    }

    /// Predict posterior mean only at `x` with zero heap allocations.
    ///
    /// # Errors
    ///
    /// Rejects wrong dimension or non-finite coordinates.
    pub fn predict_mean(&self, x: &[f64]) -> Result<f64, Error> {
        if x.len() != self.dim {
            return Err(Error::Shape);
        }

        if !x.iter().all(|v| v.is_finite()) {
            return Err(Error::NonFinite);
        }

        let d = self.dim;
        let stride = d + 1;
        let family = self.kernel.family();
        let var = self.kernel.variance();
        let inv_l = &self.inv_length_scales;
        let inv_l2 = &self.inv_length_scales_sq;
        let mut mean = self.prior_mean;

        for i in 0..self.n_points {
            let pi = &self.points[i * d..(i + 1) * d];
            let base = i * stride;
            let alpha_block = &self.alpha[base..base + stride];

            mean += GpKernel::eval_gek_mean_contrib(family, var, inv_l, inv_l2, x, pi, alpha_block);
        }

        if mean.is_finite() {
            Ok(mean)
        } else {
            Err(Error::NonFinite)
        }
    }

    #[inline]
    fn predict_into_slices(
        &self,
        x: &[f64],
        k_star: &mut [f64],
        v: &mut [f64],
    ) -> Result<GpPrediction, Error> {
        let d = self.dim;
        let stride = d + 1;
        let m = self.n_points * stride;
        let family = self.kernel.family();
        let var = self.kernel.variance();
        let inv_l = &self.inv_length_scales;
        let inv_l2 = &self.inv_length_scales_sq;
        let mut mean = self.prior_mean;

        for i in 0..self.n_points {
            let pi = &self.points[i * d..(i + 1) * d];
            let base = i * stride;

            mean += GpKernel::fill_gek_kstar_block(
                family,
                var,
                inv_l,
                inv_l2,
                x,
                pi,
                &mut k_star[base..base + stride],
                &self.alpha[base..base + stride],
            );
        }

        solve_lower_inv_diag(
            m,
            &self.chol_l,
            &self.inv_chol_diag,
            &k_star[..m],
            &mut v[..m],
        );

        let v_norm_sq = dot_unrolled8(&v[..m], &v[..m]);
        let variance = (var - v_norm_sq).max(0.0);

        if !mean.is_finite() || !variance.is_finite() {
            return Err(Error::NonFinite);
        }

        Ok(GpPrediction {
            mean,
            variance,
            std_dev: variance.sqrt(),
        })
    }

    /// Predict posterior mean, latent variance $\sigma^2(x) \ge 0$, and standard
    /// deviation $\sigma(x)$ at query point `x` using a reusable [`GpWorkspace`]
    /// with zero heap allocations once initialized.
    ///
    /// # Errors
    ///
    /// Rejects wrong dimension or non-finite coordinates.
    pub fn predict_with_workspace(
        &self,
        x: &[f64],
        workspace: &mut GpWorkspace,
    ) -> Result<GpPrediction, Error> {
        if x.len() != self.dim {
            return Err(Error::Shape);
        }

        if !x.iter().all(|v| v.is_finite()) {
            return Err(Error::NonFinite);
        }

        let m = self.n_points * (self.dim + 1);
        workspace.ensure_len(m);

        self.predict_into_slices(x, &mut workspace.k_star[..m], &mut workspace.v[..m])
    }

    /// Predict posterior mean, latent variance $\sigma^2(x) \ge 0$, and standard
    /// deviation $\sigma(x)$ at query point `x`.
    ///
    /// # Errors
    ///
    /// Rejects wrong dimension or non-finite coordinates.
    pub fn predict(&self, x: &[f64]) -> Result<GpPrediction, Error> {
        if x.len() != self.dim {
            return Err(Error::Shape);
        }

        if !x.iter().all(|v| v.is_finite()) {
            return Err(Error::NonFinite);
        }

        let m = self.n_points * (self.dim + 1);

        if m <= 320 {
            let mut k_star = [0.0_f64; 320];
            let mut v = [0.0_f64; 320];

            return self.predict_into_slices(x, &mut k_star[..m], &mut v[..m]);
        }

        let mut k_star = vec![0.0_f64; m];
        let mut v = vec![0.0_f64; m];

        self.predict_into_slices(x, &mut k_star, &mut v)
    }

    /// Predict posterior mean, variance, standard deviation, and exact spatial
    /// gradients $\nabla_x \hat{y}(x)$ and $\nabla_x \sigma^2(x)$ at `x`.
    ///
    /// # Errors
    ///
    /// Rejects wrong dimension or non-finite coordinates.
    pub fn predict_with_gradient(&self, x: &[f64]) -> Result<GpPredictionWithGradient, Error> {
        if x.len() != self.dim {
            return Err(Error::Shape);
        }

        if !x.iter().all(|v| v.is_finite()) {
            return Err(Error::NonFinite);
        }

        let d = self.dim;
        let stride = d + 1;
        let m = self.n_points * stride;
        let mut k_star = vec![0.0_f64; m];
        // Row p of dk_star is d/dx_p k_star (length m), for p in 0..d.
        let mut dk_star = vec![0.0_f64; d * m];
        let mut block = vec![0.0_f64; stride * stride];
        let mut u_buf = vec![0.0_f64; d];
        let mut g_buf = vec![0.0_f64; d];

        let mut mean = self.prior_mean;
        let mut mean_grad = vec![0.0_f64; d];

        for i in 0..self.n_points {
            let pi = &self.points[i * d..(i + 1) * d];
            let base = i * stride;

            self.kernel
                .eval_gek_block(x, pi, &mut block, &mut u_buf, &mut g_buf);

            // Row 0 of block is Cov(f(x), [f(x_i), grad f(x_i)]).
            for c in 0..stride {
                let val = block[c];
                k_star[base + c] = val;
                mean += val * self.alpha[base + c];
            }

            // Row (p+1) of block is d/dx_p Cov(f(x), [f(x_i), grad f(x_i)]).
            for p in 0..d {
                let mut acc = 0.0_f64;

                for c in 0..stride {
                    let dv = block[(p + 1) * stride + c];
                    dk_star[p * m + base + c] = dv;
                    acc += dv * self.alpha[base + c];
                }

                mean_grad[p] += acc;
            }
        }

        let mut v = vec![0.0_f64; m];
        let mut k_inv_kstar = vec![0.0_f64; m];

        solve_lower(m, &self.chol_l, &k_star, &mut v);
        solve_upper_transpose(m, &self.chol_l, &v, &mut k_inv_kstar);

        let v_norm_sq: f64 = v.iter().map(|&vi| vi * vi).sum();
        let variance = (self.kernel.variance() - v_norm_sq).max(0.0);

        let mut variance_grad = vec![0.0_f64; d];

        for p in 0..d {
            let row = &dk_star[p * m..(p + 1) * m];
            let dot: f64 = row.iter().zip(&k_inv_kstar).map(|(&a, &b)| a * b).sum();
            variance_grad[p] = -2.0 * dot;
        }

        if !mean.is_finite()
            || !variance.is_finite()
            || !mean_grad.iter().all(|g| g.is_finite())
            || !variance_grad.iter().all(|g| g.is_finite())
        {
            return Err(Error::NonFinite);
        }

        Ok(GpPredictionWithGradient {
            mean,
            variance,
            std_dev: variance.sqrt(),
            mean_grad,
            variance_grad,
        })
    }

    /// Compute Dubrule leave-one-observation-out predictions for the `n` scalar
    /// value entries of the joint GEK system (holding out $y_i$ while keeping
    /// all other observations).
    #[must_use]
    pub fn leave_one_out_values(&self) -> Vec<GpPrediction> {
        let stride = self.dim + 1;
        let m = self.n_points * stride;
        let mut out = Vec::with_capacity(self.n_points);
        let mut e = vec![0.0_f64; m];
        let mut v = vec![0.0_f64; m];

        for i in 0..self.n_points {
            let row = i * stride;
            e.fill(0.0);
            e[row] = 1.0;

            solve_lower(m, &self.chol_l, &e, &mut v);

            let k_inv_ii: f64 = v.iter().map(|&x| x * x).sum();
            let y_i = self.observations[row] + self.prior_mean;
            let mean = y_i - self.alpha[row] / k_inv_ii;
            let variance = (1.0 / k_inv_ii).max(0.0);

            out.push(GpPrediction {
                mean,
                variance,
                std_dev: variance.sqrt(),
            });
        }

        out
    }
}

/// Observations for one fidelity level supplied to [`MultiFidelityGek`].
#[derive(Clone, Copy, Debug)]
pub struct FidelityObservations<'a> {
    /// Sample locations (`len == n`, each slice of length `dim`).
    pub points: &'a [&'a [f64]],
    /// Scalar objective values (`len == n`).
    pub values: &'a [f64],
    /// Optional exact gradients (`len == n`, each slice of length `dim`).
    /// Pass `None` for value-only observations at this fidelity level.
    pub gradients: Option<&'a [&'a [f64]]>,
    /// Value observation noise variance ($\sigma_n^2 \ge 0$).
    pub value_noise: f64,
    /// Gradient observation noise variance ($\sigma_g^2 \ge 0$; ignored when `gradients` is `None`).
    pub grad_noise: f64,
}

impl<'a> FidelityObservations<'a> {
    /// Construct value-only observations for one fidelity level.
    #[inline]
    #[must_use]
    pub const fn values_only(points: &'a [&'a [f64]], values: &'a [f64], value_noise: f64) -> Self {
        Self {
            points,
            values,
            gradients: None,
            value_noise,
            grad_noise: 0.0,
        }
    }

    /// Construct joint value + exact gradient observations for one fidelity level.
    #[inline]
    #[must_use]
    pub const fn with_gradients(
        points: &'a [&'a [f64]],
        values: &'a [f64],
        gradients: &'a [&'a [f64]],
        value_noise: f64,
        grad_noise: f64,
    ) -> Self {
        Self {
            points,
            values,
            gradients: Some(gradients),
            value_noise,
            grad_noise,
        }
    }
}

/// Configuration for maximum-marginal-likelihood fitting of [`MultiFidelityGek`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MultiFidelityFitOptions {
    /// Shared kernel hyperparameter bounds, stopping tolerances, and noise options.
    pub base: GpFitOptions,
    /// Whether to jointly optimize the autoregressive scaling factor $\rho$ (default `true`).
    pub optimize_rho: bool,
    /// Lower bound on $\rho$ when `optimize_rho` is `true` (default `-10.0`).
    pub min_rho: f64,
    /// Upper bound on $\rho$ when `optimize_rho` is `true` (default `10.0`).
    pub max_rho: f64,
}

impl Default for MultiFidelityFitOptions {
    fn default() -> Self {
        Self {
            base: GpFitOptions::default(),
            optimize_rho: true,
            min_rho: -10.0,
            max_rho: 10.0,
        }
    }
}

impl MultiFidelityFitOptions {
    /// Set base GP fitting options.
    #[must_use]
    pub const fn with_base(mut self, base: GpFitOptions) -> Self {
        self.base = base;
        self
    }

    /// Enable or disable joint optimization of $\rho$ with bounds `[min_rho, max_rho]`.
    #[must_use]
    pub const fn with_rho_bounds(mut self, optimize_rho: bool, min_rho: f64, max_rho: f64) -> Self {
        self.optimize_rho = optimize_rho;
        self.min_rho = min_rho;
        self.max_rho = max_rho;
        self
    }

    fn validate(&self) -> Result<(), Error> {
        self.base.validate()?;

        if self.optimize_rho
            && (!self.min_rho.is_finite()
                || !self.max_rho.is_finite()
                || self.min_rho > self.max_rho)
        {
            return Err(Error::NonFinite);
        }

        Ok(())
    }
}

/// Exact analytical gradient of the profiled multi-fidelity log marginal
/// likelihood $\log p(\mathbf{y}_L, \mathbf{y}_H \mid X_L, X_H, \theta)$.
#[derive(Clone, Debug, PartialEq)]
pub struct MultiFidelityLmlGradient {
    /// $\partial \log p / \partial \rho$ (linear-space derivative with respect to $\rho$).
    pub d_rho: f64,
    /// Log-hyperparameter gradients for the low-fidelity kernel and low-fidelity noises.
    pub low: GpLmlGradient,
    /// Log-hyperparameter gradients for the discrepancy kernel and high-fidelity noises.
    pub discrepancy: GpLmlGradient,
}

/// Autoregressive Kennedy–O'Hagan Multi-Fidelity Gradient-Enhanced Kriging
/// (`Co-Kriging`) surrogate:
///
/// $$f_H(\mathbf{x}) = \rho \, f_L(\mathbf{x}) + \delta(\mathbf{x})$$
///
/// Fuses abundant low-fidelity evaluations (e.g. schematic / FastSPICE) with
/// scarce high-fidelity evaluations (e.g. post-layout PEX / 3D-EM) and optional
/// exact adjoint gradients at either or both fidelity levels, using GLS-profiled
/// prior means $(\hat{\mu}_L, \hat{\mu}_\delta)$ and exact block-structured SPD
/// covariance.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct MultiFidelityGek {
    dim: usize,
    n_low: usize,
    n_high: usize,
    low_has_grad: bool,
    high_has_grad: bool,
    rho: f64,
    low_kernel: GpKernel,
    discrepancy_kernel: GpKernel,
    low_value_noise: f64,
    low_grad_noise: f64,
    high_value_noise: f64,
    high_grad_noise: f64,
    low_prior_mean: f64,
    discrepancy_prior_mean: f64,
    low_points: Vec<f64>,
    high_points: Vec<f64>,
    raw_observations: Vec<f64>,
    chol_l: Vec<f64>,
    alpha: Vec<f64>,
    log_marginal_likelihood: f64,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for MultiFidelityGek {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(serde::Deserialize)]
        struct RawMfGek {
            dim: usize,
            n_low: usize,
            n_high: usize,
            low_has_grad: bool,
            high_has_grad: bool,
            rho: f64,
            low_kernel: GpKernel,
            discrepancy_kernel: GpKernel,
            low_value_noise: f64,
            low_grad_noise: f64,
            high_value_noise: f64,
            high_grad_noise: f64,
            low_prior_mean: f64,
            discrepancy_prior_mean: f64,
            low_points: Vec<f64>,
            high_points: Vec<f64>,
            raw_observations: Vec<f64>,
            chol_l: Vec<f64>,
            alpha: Vec<f64>,
            log_marginal_likelihood: f64,
        }

        let raw = RawMfGek::deserialize(deserializer)?;

        if raw.dim == 0
            || raw.n_low == 0
            || raw.n_high == 0
            || !raw.rho.is_finite()
            || !raw.low_value_noise.is_finite()
            || raw.low_value_noise < 0.0
            || !raw.low_grad_noise.is_finite()
            || raw.low_grad_noise < 0.0
            || !raw.high_value_noise.is_finite()
            || raw.high_value_noise < 0.0
            || !raw.high_grad_noise.is_finite()
            || raw.high_grad_noise < 0.0
            || !raw.low_prior_mean.is_finite()
            || !raw.discrepancy_prior_mean.is_finite()
            || !raw.log_marginal_likelihood.is_finite()
        {
            return Err(serde::de::Error::custom(
                "invalid MultiFidelityGek dimensions or scalar parameters",
            ));
        }

        raw.low_kernel
            .validate(raw.dim)
            .map_err(|_| serde::de::Error::custom("invalid MultiFidelityGek low_kernel"))?;
        raw.discrepancy_kernel
            .validate(raw.dim)
            .map_err(|_| serde::de::Error::custom("invalid MultiFidelityGek discrepancy_kernel"))?;

        let s_low = if raw.low_has_grad {
            raw.dim
                .checked_add(1)
                .ok_or_else(|| serde::de::Error::custom("dimension overflow"))?
        } else {
            1
        };
        let s_high = if raw.high_has_grad {
            raw.dim
                .checked_add(1)
                .ok_or_else(|| serde::de::Error::custom("dimension overflow"))?
        } else {
            1
        };
        let m_low = raw
            .n_low
            .checked_mul(s_low)
            .ok_or_else(|| serde::de::Error::custom("low observation count overflow"))?;
        let m_high = raw
            .n_high
            .checked_mul(s_high)
            .ok_or_else(|| serde::de::Error::custom("high observation count overflow"))?;
        let m_total = m_low
            .checked_add(m_high)
            .ok_or_else(|| serde::de::Error::custom("total observation count overflow"))?;
        let expected_low_pts = raw
            .n_low
            .checked_mul(raw.dim)
            .ok_or_else(|| serde::de::Error::custom("low points overflow"))?;
        let expected_high_pts = raw
            .n_high
            .checked_mul(raw.dim)
            .ok_or_else(|| serde::de::Error::custom("high points overflow"))?;
        let expected_mat = m_total
            .checked_mul(m_total)
            .ok_or_else(|| serde::de::Error::custom("covariance size overflow"))?;

        if raw.low_points.len() != expected_low_pts
            || raw.high_points.len() != expected_high_pts
            || raw.raw_observations.len() != m_total
            || raw.chol_l.len() != expected_mat
            || raw.alpha.len() != m_total
        {
            return Err(serde::de::Error::custom(
                "MultiFidelityGek buffer length mismatch",
            ));
        }

        if !raw.low_points.iter().all(|v| v.is_finite())
            || !raw.high_points.iter().all(|v| v.is_finite())
            || !raw.raw_observations.iter().all(|v| v.is_finite())
            || !raw.chol_l.iter().all(|v| v.is_finite())
            || !raw.alpha.iter().all(|v| v.is_finite())
        {
            return Err(serde::de::Error::custom(
                "non-finite entry in MultiFidelityGek state",
            ));
        }

        for i in 0..m_total {
            if raw.chol_l[i * m_total + i] <= 0.0 {
                return Err(serde::de::Error::custom(
                    "non-positive Cholesky diagonal in MultiFidelityGek",
                ));
            }
        }

        Ok(Self {
            dim: raw.dim,
            n_low: raw.n_low,
            n_high: raw.n_high,
            low_has_grad: raw.low_has_grad,
            high_has_grad: raw.high_has_grad,
            rho: raw.rho,
            low_kernel: raw.low_kernel,
            discrepancy_kernel: raw.discrepancy_kernel,
            low_value_noise: raw.low_value_noise,
            low_grad_noise: raw.low_grad_noise,
            high_value_noise: raw.high_value_noise,
            high_grad_noise: raw.high_grad_noise,
            low_prior_mean: raw.low_prior_mean,
            discrepancy_prior_mean: raw.discrepancy_prior_mean,
            low_points: raw.low_points,
            high_points: raw.high_points,
            raw_observations: raw.raw_observations,
            chol_l: raw.chol_l,
            alpha: raw.alpha,
            log_marginal_likelihood: raw.log_marginal_likelihood,
        })
    }
}

impl MultiFidelityGek {
    /// Fit a [`MultiFidelityGek`] surrogate to low- and high-fidelity observations
    /// using fixed hyperparameters `(low_kernel, discrepancy_kernel, rho)`.
    ///
    /// # Errors
    ///
    /// Rejects empty or dimension-mismatched observations, non-finite inputs,
    /// invalid kernels or negative noises, or a non-SPD joint block covariance.
    pub fn fit(
        low: FidelityObservations<'_>,
        high: FidelityObservations<'_>,
        low_kernel: GpKernel,
        discrepancy_kernel: GpKernel,
        rho: f64,
    ) -> Result<Self, Error> {
        if !rho.is_finite()
            || !low.value_noise.is_finite()
            || low.value_noise < 0.0
            || !low.grad_noise.is_finite()
            || low.grad_noise < 0.0
            || !high.value_noise.is_finite()
            || high.value_noise < 0.0
            || !high.grad_noise.is_finite()
            || high.grad_noise < 0.0
        {
            return Err(Error::NonFinite);
        }

        let n_low = low.points.len();
        let n_high = high.points.len();

        if n_low == 0 || n_high == 0 {
            return Err(Error::Shape);
        }

        if low.values.len() != n_low {
            return Err(Error::SampleCount {
                expected: n_low,
                actual: low.values.len(),
            });
        }

        if high.values.len() != n_high {
            return Err(Error::SampleCount {
                expected: n_high,
                actual: high.values.len(),
            });
        }

        let dim = low.points[0].len();

        if dim == 0 {
            return Err(Error::Shape);
        }

        low_kernel.validate(dim)?;
        discrepancy_kernel.validate(dim)?;

        if let Some(lg) = low.gradients
            && lg.len() != n_low
        {
            return Err(Error::SampleCount {
                expected: n_low,
                actual: lg.len(),
            });
        }

        if let Some(hg) = high.gradients
            && hg.len() != n_high
        {
            return Err(Error::SampleCount {
                expected: n_high,
                actual: hg.len(),
            });
        }

        let low_has_grad = low.gradients.is_some();
        let high_has_grad = high.gradients.is_some();
        let s_low = if low_has_grad {
            dim.checked_add(1).ok_or(Error::Shape)?
        } else {
            1
        };
        let s_high = if high_has_grad {
            dim.checked_add(1).ok_or(Error::Shape)?
        } else {
            1
        };

        let m_low = n_low.checked_mul(s_low).ok_or(Error::Shape)?;
        let m_high = n_high.checked_mul(s_high).ok_or(Error::Shape)?;
        let m_total = m_low.checked_add(m_high).ok_or(Error::Shape)?;

        let mut low_points = Vec::with_capacity(n_low.checked_mul(dim).ok_or(Error::Shape)?);
        let mut high_points = Vec::with_capacity(n_high.checked_mul(dim).ok_or(Error::Shape)?);
        let mut raw_observations = Vec::with_capacity(m_total);

        for (i, (&pt, &val)) in low.points.iter().zip(low.values.iter()).enumerate() {
            if pt.len() != dim {
                return Err(Error::Shape);
            }

            if !val.is_finite() || !pt.iter().all(|c| c.is_finite()) {
                return Err(Error::NonFiniteSample { index: i });
            }

            low_points.extend_from_slice(pt);
            raw_observations.push(val);

            if let Some(lg) = low.gradients {
                let g = lg[i];

                if g.len() != dim {
                    return Err(Error::Shape);
                }

                if !g.iter().all(|c| c.is_finite()) {
                    return Err(Error::NonFiniteSample { index: i });
                }

                raw_observations.extend_from_slice(g);
            }
        }

        for (j, (&pt, &val)) in high.points.iter().zip(high.values.iter()).enumerate() {
            if pt.len() != dim {
                return Err(Error::Shape);
            }

            if !val.is_finite() || !pt.iter().all(|c| c.is_finite()) {
                return Err(Error::NonFiniteSample { index: n_low + j });
            }

            high_points.extend_from_slice(pt);
            raw_observations.push(val);

            if let Some(hg) = high.gradients {
                let g = hg[j];

                if g.len() != dim {
                    return Err(Error::Shape);
                }

                if !g.iter().all(|c| c.is_finite()) {
                    return Err(Error::NonFiniteSample { index: n_low + j });
                }

                raw_observations.extend_from_slice(g);
            }
        }

        Self::from_validated(
            dim,
            n_low,
            n_high,
            low_has_grad,
            high_has_grad,
            low_points,
            high_points,
            raw_observations,
            low_kernel,
            discrepancy_kernel,
            rho,
            low.value_noise,
            if low_has_grad { low.grad_noise } else { 0.0 },
            high.value_noise,
            if high_has_grad { high.grad_noise } else { 0.0 },
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn from_validated(
        dim: usize,
        n_low: usize,
        n_high: usize,
        low_has_grad: bool,
        high_has_grad: bool,
        low_points: Vec<f64>,
        high_points: Vec<f64>,
        raw_observations: Vec<f64>,
        low_kernel: GpKernel,
        discrepancy_kernel: GpKernel,
        rho: f64,
        low_value_noise: f64,
        low_grad_noise: f64,
        high_value_noise: f64,
        high_grad_noise: f64,
    ) -> Result<Self, Error> {
        let full_s = dim + 1;
        let s_low = if low_has_grad { full_s } else { 1 };
        let s_high = if high_has_grad { full_s } else { 1 };
        let m_low = n_low * s_low;
        let m_high = n_high * s_high;
        let m = m_low + m_high;

        let mut gram = vec![0.0_f64; m.checked_mul(m).ok_or(Error::Shape)?];
        let mut block_l = vec![0.0_f64; full_s * full_s];
        let mut block_d = vec![0.0_f64; full_s * full_s];
        let mut u_buf = vec![0.0_f64; dim];
        let mut g_buf = vec![0.0_f64; dim];
        let rho2 = rho * rho;

        // 1. Low-Low block: B_L(x_L, x_L) + low noise.
        for i in 0..n_low {
            let pi = &low_points[i * dim..(i + 1) * dim];
            let row0 = i * s_low;

            for j in i..n_low {
                let pj = &low_points[j * dim..(j + 1) * dim];
                let col0 = j * s_low;

                if low_has_grad {
                    low_kernel.eval_gek_block(pi, pj, &mut block_l, &mut u_buf, &mut g_buf);
                } else {
                    block_l[0] = low_kernel.eval(pi, pj);
                }

                if i == j {
                    for r in 0..s_low {
                        for c in 0..s_low {
                            let mut val = block_l[r * full_s + c];

                            if r == c {
                                val += if r == 0 {
                                    low_value_noise
                                } else {
                                    low_grad_noise
                                };
                            }

                            gram[(row0 + r) * m + (col0 + c)] = val;
                        }
                    }
                } else {
                    for r in 0..s_low {
                        for c in 0..s_low {
                            let val = block_l[r * full_s + c];
                            gram[(row0 + r) * m + (col0 + c)] = val;
                            gram[(col0 + c) * m + (row0 + r)] = val;
                        }
                    }
                }
            }
        }

        // 2. Low-High cross block (and High-Low transpose): rho * B_L(x_L, x_H).
        for i in 0..n_low {
            let pi = &low_points[i * dim..(i + 1) * dim];
            let row0 = i * s_low;

            for j in 0..n_high {
                let pj = &high_points[j * dim..(j + 1) * dim];
                let col0 = m_low + j * s_high;

                if low_has_grad || high_has_grad {
                    low_kernel.eval_gek_block(pi, pj, &mut block_l, &mut u_buf, &mut g_buf);
                } else {
                    block_l[0] = low_kernel.eval(pi, pj);
                }

                for r in 0..s_low {
                    for c in 0..s_high {
                        let val = rho * block_l[r * full_s + c];
                        gram[(row0 + r) * m + (col0 + c)] = val;
                        gram[(col0 + c) * m + (row0 + r)] = val;
                    }
                }
            }
        }

        // 3. High-High block: rho^2 * B_L(x_H, x_H) + B_delta(x_H, x_H) + high noise.
        for i in 0..n_high {
            let pi = &high_points[i * dim..(i + 1) * dim];
            let row0 = m_low + i * s_high;

            for j in i..n_high {
                let pj = &high_points[j * dim..(j + 1) * dim];
                let col0 = m_low + j * s_high;

                if high_has_grad {
                    low_kernel.eval_gek_block(pi, pj, &mut block_l, &mut u_buf, &mut g_buf);
                    discrepancy_kernel.eval_gek_block(pi, pj, &mut block_d, &mut u_buf, &mut g_buf);
                } else {
                    block_l[0] = low_kernel.eval(pi, pj);
                    block_d[0] = discrepancy_kernel.eval(pi, pj);
                }

                if i == j {
                    for r in 0..s_high {
                        for c in 0..s_high {
                            let idx = r * full_s + c;
                            let mut val = rho2 * block_l[idx] + block_d[idx];

                            if r == c {
                                val += if r == 0 {
                                    high_value_noise
                                } else {
                                    high_grad_noise
                                };
                            }

                            gram[(row0 + r) * m + (col0 + c)] = val;
                        }
                    }
                } else {
                    for r in 0..s_high {
                        for c in 0..s_high {
                            let idx = r * full_s + c;
                            let val = rho2 * block_l[idx] + block_d[idx];
                            gram[(row0 + r) * m + (col0 + c)] = val;
                            gram[(col0 + c) * m + (row0 + r)] = val;
                        }
                    }
                }
            }
        }

        let chol_l = cholesky_lower(m, &gram)?;

        // Generalized least squares (GLS) exact profiled prior means (mu_L, mu_delta):
        // H = [h0, h1], where h0 = [1 on low values, rho on high values], h1 = [1 on high values].
        let mut h0 = vec![0.0_f64; m];
        let mut h1 = vec![0.0_f64; m];

        for i in 0..n_low {
            h0[i * s_low] = 1.0;
        }

        for j in 0..n_high {
            let idx = m_low + j * s_high;
            h0[idx] = rho;
            h1[idx] = 1.0;
        }

        let mut u0 = vec![0.0_f64; m];
        let mut u1 = vec![0.0_f64; m];
        let mut uy = vec![0.0_f64; m];

        solve_lower(m, &chol_l, &h0, &mut u0);
        solve_lower(m, &chol_l, &h1, &mut u1);
        solve_lower(m, &chol_l, &raw_observations, &mut uy);

        let a00: f64 = u0.iter().map(|&v| v * v).sum();
        let a01: f64 = u0.iter().zip(&u1).map(|(&x, &y)| x * y).sum();
        let a11: f64 = u1.iter().map(|&v| v * v).sum();
        let b0: f64 = u0.iter().zip(&uy).map(|(&x, &y)| x * y).sum();
        let b1: f64 = u1.iter().zip(&uy).map(|(&x, &y)| x * y).sum();

        let det = a00 * a11 - a01 * a01;

        if !det.is_finite() || det <= 0.0 {
            return Err(Error::Shape);
        }

        let low_prior_mean = (a11 * b0 - a01 * b1) / det;
        let discrepancy_prior_mean = (a00 * b1 - a01 * b0) / det;

        // tmp = L^{-1} (y - mu_L h0 - mu_delta h1) = uy - mu_L u0 - mu_delta u1.
        let mut tmp = vec![0.0_f64; m];

        for i in 0..m {
            tmp[i] = uy[i] - low_prior_mean * u0[i] - discrepancy_prior_mean * u1[i];
        }

        let mut alpha = vec![0.0_f64; m];
        solve_upper_transpose(m, &chol_l, &tmp, &mut alpha);

        let data_fit: f64 = tmp.iter().map(|&v| v * v).sum();
        let mut log_det_half = 0.0_f64;

        for i in 0..m {
            log_det_half += chol_l[i * m + i].ln();
        }

        let log_marginal_likelihood =
            -0.5 * data_fit - log_det_half - 0.5 * (m as f64) * core::f64::consts::TAU.ln();

        Ok(Self {
            dim,
            n_low,
            n_high,
            low_has_grad,
            high_has_grad,
            rho,
            low_kernel,
            discrepancy_kernel,
            low_value_noise,
            low_grad_noise,
            high_value_noise,
            high_grad_noise,
            low_prior_mean,
            discrepancy_prior_mean,
            low_points,
            high_points,
            raw_observations,
            chol_l,
            alpha,
            log_marginal_likelihood,
        })
    }

    /// Fit a [`MultiFidelityGek`] surrogate by maximizing the exact profiled joint
    /// log marginal likelihood over `(rho, low_kernel, discrepancy_kernel)` (and
    /// optionally observation noises) using bounded L-BFGS.
    ///
    /// # Errors
    ///
    /// Rejects invalid observations, options, initial kernels, or non-SPD initial covariance.
    pub fn fit_mle(
        low: FidelityObservations<'_>,
        high: FidelityObservations<'_>,
        initial_low_kernel: GpKernel,
        initial_discrepancy_kernel: GpKernel,
        initial_rho: f64,
        options: MultiFidelityFitOptions,
    ) -> Result<Self, Error> {
        options.validate()?;

        let initial = Self::fit(
            low,
            high,
            initial_low_kernel.clone(),
            initial_discrepancy_kernel.clone(),
            initial_rho,
        )?;

        let dim = initial.dim;
        let n_low = initial.n_low;
        let n_high = initial.n_high;
        let low_has_grad = initial.low_has_grad;
        let high_has_grad = initial.high_has_grad;
        let low_points = initial.low_points;
        let high_points = initial.high_points;
        let raw_observations = initial.raw_observations;
        let low_vn0 = initial.low_value_noise;
        let low_gn0 = initial.low_grad_noise;
        let high_vn0 = initial.high_value_noise;
        let high_gn0 = initial.high_grad_noise;

        let n_ls_low = initial_low_kernel.length_scale_count();
        let n_ls_disc = initial_discrepancy_kernel.length_scale_count();
        let opt_rho = options.optimize_rho;
        let opt_noise = options.base.optimize_noise;

        let mut theta = Vec::new();
        let mut lo = Vec::new();
        let mut hi = Vec::new();

        if opt_rho {
            theta.push(initial_rho);
            lo.push(options.min_rho);
            hi.push(options.max_rho);
        }

        // Low kernel: log(var), log(ls...).
        theta.push(initial_low_kernel.variance().ln());
        lo.push(options.base.min_variance.ln());
        hi.push(options.base.max_variance.ln());

        for m in 0..n_ls_low {
            theta.push(initial_low_kernel.length_scale_at(m).ln());
            lo.push(options.base.min_length_scale.ln());
            hi.push(options.base.max_length_scale.ln());
        }

        // Discrepancy kernel: log(var), log(ls...).
        theta.push(initial_discrepancy_kernel.variance().ln());
        lo.push(options.base.min_variance.ln());
        hi.push(options.base.max_variance.ln());

        for m in 0..n_ls_disc {
            theta.push(initial_discrepancy_kernel.length_scale_at(m).ln());
            lo.push(options.base.min_length_scale.ln());
            hi.push(options.base.max_length_scale.ln());
        }

        if opt_noise {
            theta.push(low_vn0.max(options.base.min_noise).ln());
            lo.push(options.base.min_noise.ln());
            hi.push(options.base.max_noise.ln());

            if low_has_grad {
                theta.push(low_gn0.max(options.base.min_noise).ln());
                lo.push(options.base.min_noise.ln());
                hi.push(options.base.max_noise.ln());
            }

            theta.push(high_vn0.max(options.base.min_noise).ln());
            lo.push(options.base.min_noise.ln());
            hi.push(options.base.max_noise.ln());

            if high_has_grad {
                theta.push(high_gn0.max(options.base.min_noise).ln());
                lo.push(options.base.min_noise.ln());
                hi.push(options.base.max_noise.ln());
            }
        }

        maximize_lml_lbfgs(theta, &lo, &hi, &options.base, |params| {
            let mut idx = 0_usize;

            let rho = if opt_rho {
                let r = params[idx];
                idx += 1;
                r
            } else {
                initial_rho
            };

            let low_var = params[idx].exp();
            idx += 1;
            let low_ls: Vec<f64> = params[idx..idx + n_ls_low]
                .iter()
                .map(|&v| v.exp())
                .collect();
            idx += n_ls_low;

            let disc_var = params[idx].exp();
            idx += 1;
            let disc_ls: Vec<f64> = params[idx..idx + n_ls_disc]
                .iter()
                .map(|&v| v.exp())
                .collect();
            idx += n_ls_disc;

            let (l_vn, l_gn, h_vn, h_gn) = if opt_noise {
                let lvn = params[idx].exp();
                idx += 1;

                let lgn = if low_has_grad {
                    let v = params[idx].exp();
                    idx += 1;
                    v
                } else {
                    0.0
                };

                let hvn = params[idx].exp();
                idx += 1;

                let hgn = if high_has_grad {
                    params[idx].exp()
                } else {
                    0.0
                };

                (lvn, lgn, hvn, hgn)
            } else {
                (low_vn0, low_gn0, high_vn0, high_gn0)
            };

            let lk = initial_low_kernel.with_params(low_var, &low_ls);
            let dk = initial_discrepancy_kernel.with_params(disc_var, &disc_ls);

            let model = Self::from_validated(
                dim,
                n_low,
                n_high,
                low_has_grad,
                high_has_grad,
                low_points.clone(),
                high_points.clone(),
                raw_observations.clone(),
                lk,
                dk,
                rho,
                l_vn,
                l_gn,
                h_vn,
                h_gn,
            )?;

            let lml = model.log_marginal_likelihood();
            let g = model.log_marginal_likelihood_gradient();
            let mut g_vec = Vec::with_capacity(params.len());

            if opt_rho {
                g_vec.push(g.d_rho);
            }

            g_vec.push(g.low.d_log_variance);
            g_vec.extend_from_slice(&g.low.d_log_length_scales);
            g_vec.push(g.discrepancy.d_log_variance);
            g_vec.extend_from_slice(&g.discrepancy.d_log_length_scales);

            if opt_noise {
                g_vec.push(g.low.d_log_noise_variance);

                if low_has_grad {
                    g_vec.push(g.low.d_log_grad_noise_variance);
                }

                g_vec.push(g.discrepancy.d_log_noise_variance);

                if high_has_grad {
                    g_vec.push(g.discrepancy.d_log_grad_noise_variance);
                }
            }

            Ok((model, lml, g_vec))
        })
    }

    /// Input space dimension `d`.
    #[inline]
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Number of low-fidelity training sites.
    #[inline]
    #[must_use]
    pub const fn low_len(&self) -> usize {
        self.n_low
    }

    /// Number of high-fidelity training sites.
    #[inline]
    #[must_use]
    pub const fn high_len(&self) -> usize {
        self.n_high
    }

    /// Whether low-fidelity gradient observations are conditioned on.
    #[inline]
    #[must_use]
    pub const fn has_low_gradients(&self) -> bool {
        self.low_has_grad
    }

    /// Whether high-fidelity gradient observations are conditioned on.
    #[inline]
    #[must_use]
    pub const fn has_high_gradients(&self) -> bool {
        self.high_has_grad
    }

    /// Autoregressive correlation scaling factor $\rho$.
    #[inline]
    #[must_use]
    pub const fn rho(&self) -> f64 {
        self.rho
    }

    /// Borrow the low-fidelity covariance kernel $k_L$.
    #[inline]
    #[must_use]
    pub const fn low_kernel(&self) -> &GpKernel {
        &self.low_kernel
    }

    /// Borrow the discrepancy covariance kernel $k_\delta$.
    #[inline]
    #[must_use]
    pub const fn discrepancy_kernel(&self) -> &GpKernel {
        &self.discrepancy_kernel
    }

    /// GLS-profiled low-fidelity prior mean $\hat{\mu}_L$.
    #[inline]
    #[must_use]
    pub const fn low_prior_mean(&self) -> f64 {
        self.low_prior_mean
    }

    /// GLS-profiled discrepancy prior mean $\hat{\mu}_\delta$.
    #[inline]
    #[must_use]
    pub const fn discrepancy_prior_mean(&self) -> f64 {
        self.discrepancy_prior_mean
    }

    /// Profiled joint log marginal likelihood $\log p(\mathbf{y}_L, \mathbf{y}_H \mid X_L, X_H)$.
    #[inline]
    #[must_use]
    pub const fn log_marginal_likelihood(&self) -> f64 {
        self.log_marginal_likelihood
    }

    /// Exact analytical gradient of the profiled multi-fidelity log marginal
    /// likelihood via the envelope theorem.
    #[must_use]
    pub fn log_marginal_likelihood_gradient(&self) -> MultiFidelityLmlGradient {
        let d = self.dim;
        let full_s = d + 1;
        let s_low = if self.low_has_grad { full_s } else { 1 };
        let s_high = if self.high_has_grad { full_s } else { 1 };
        let m_low = self.n_low * s_low;
        let m = m_low + self.n_high * s_high;

        let w = build_lml_weight_matrix(m, &self.chol_l, &self.alpha);
        let rho = self.rho;
        let rho2 = rho * rho;

        let low_is_ard = self.low_kernel.is_ard();
        let disc_is_ard = self.discrepancy_kernel.is_ard();
        let mut d_rho = 0.0_f64;
        let mut low_d_var = 0.0_f64;
        let mut low_d_ls = vec![0.0_f64; self.low_kernel.length_scale_count()];
        let mut low_d_vnoise = 0.0_f64;
        let mut low_d_gnoise = 0.0_f64;
        let mut disc_d_var = 0.0_f64;
        let mut disc_d_ls = vec![0.0_f64; self.discrepancy_kernel.length_scale_count()];
        let mut high_d_vnoise = 0.0_f64;
        let mut high_d_gnoise = 0.0_f64;

        let mut block = vec![0.0_f64; full_s * full_s];
        let mut dblock = vec![0.0_f64; full_s * full_s];
        let mut u_buf = vec![0.0_f64; d];
        let mut g_buf = vec![0.0_f64; d];

        // Envelope-theorem mean contribution to d(LML)/d(rho):
        // alpha^T (d(H mu_hat)/d(rho)) = mu_L * sum_{j in high values} alpha_j.
        let mut high_alpha_sum = 0.0_f64;

        for j in 0..self.n_high {
            high_alpha_sum += self.alpha[m_low + j * s_high];
        }

        let mean_d_rho = self.low_prior_mean * high_alpha_sum;

        // Noise diagonal terms.
        for i in 0..self.n_low {
            let row0 = i * s_low;
            low_d_vnoise += w[row0 * m + row0] * self.low_value_noise;

            for r in 1..s_low {
                let idx = row0 + r;
                low_d_gnoise += w[idx * m + idx] * self.low_grad_noise;
            }
        }

        for j in 0..self.n_high {
            let row0 = m_low + j * s_high;
            high_d_vnoise += w[row0 * m + row0] * self.high_value_noise;

            for r in 1..s_high {
                let idx = row0 + r;
                high_d_gnoise += w[idx * m + idx] * self.high_grad_noise;
            }
        }

        // 1. Low-Low contribution to low_kernel.
        for i in 0..self.n_low {
            let pi = &self.low_points[i * d..(i + 1) * d];
            let row0 = i * s_low;

            for j in i..self.n_low {
                let pj = &self.low_points[j * d..(j + 1) * d];
                let col0 = j * s_low;
                let sym = if i == j { 1.0 } else { 2.0 };

                self.low_kernel
                    .eval_gek_block(pi, pj, &mut block, &mut u_buf, &mut g_buf);

                let mut dot = 0.0_f64;

                for r in 0..s_low {
                    for c in 0..s_low {
                        dot += w[(row0 + r) * m + (col0 + c)] * block[r * full_s + c];
                    }
                }

                low_d_var += sym * dot;

                for axis_m in 0..d {
                    self.low_kernel
                        .eval_gek_block_d_log_l(pi, pj, axis_m, &mut dblock, &mut g_buf);

                    let mut ldot = 0.0_f64;

                    for r in 0..s_low {
                        for c in 0..s_low {
                            ldot += w[(row0 + r) * m + (col0 + c)] * dblock[r * full_s + c];
                        }
                    }

                    let slot = if low_is_ard { axis_m } else { 0 };
                    low_d_ls[slot] += sym * ldot;
                }
            }
        }

        // 2. Low-High (& symmetric High-Low) contribution to rho and low_kernel.
        for i in 0..self.n_low {
            let pi = &self.low_points[i * d..(i + 1) * d];
            let row0 = i * s_low;

            for j in 0..self.n_high {
                let pj = &self.high_points[j * d..(j + 1) * d];
                let col0 = m_low + j * s_high;

                self.low_kernel
                    .eval_gek_block(pi, pj, &mut block, &mut u_buf, &mut g_buf);

                let mut dot = 0.0_f64;

                for r in 0..s_low {
                    for c in 0..s_high {
                        dot += w[(row0 + r) * m + (col0 + c)] * block[r * full_s + c];
                    }
                }

                // Factor 2 accounts for both LH and HL blocks.
                d_rho += 2.0 * dot;
                low_d_var += 2.0 * rho * dot;

                for axis_m in 0..d {
                    self.low_kernel
                        .eval_gek_block_d_log_l(pi, pj, axis_m, &mut dblock, &mut g_buf);

                    let mut ldot = 0.0_f64;

                    for r in 0..s_low {
                        for c in 0..s_high {
                            ldot += w[(row0 + r) * m + (col0 + c)] * dblock[r * full_s + c];
                        }
                    }

                    let slot = if low_is_ard { axis_m } else { 0 };
                    low_d_ls[slot] += 2.0 * rho * ldot;
                }
            }
        }

        // 3. High-High contribution to rho, low_kernel, and discrepancy_kernel.
        for i in 0..self.n_high {
            let pi = &self.high_points[i * d..(i + 1) * d];
            let row0 = m_low + i * s_high;

            for j in i..self.n_high {
                let pj = &self.high_points[j * d..(j + 1) * d];
                let col0 = m_low + j * s_high;
                let sym = if i == j { 1.0 } else { 2.0 };

                // Low-kernel contribution inside HH (scaled by rho^2).
                self.low_kernel
                    .eval_gek_block(pi, pj, &mut block, &mut u_buf, &mut g_buf);

                let mut dot_l = 0.0_f64;

                for r in 0..s_high {
                    for c in 0..s_high {
                        dot_l += w[(row0 + r) * m + (col0 + c)] * block[r * full_s + c];
                    }
                }

                d_rho += sym * 2.0 * rho * dot_l;
                low_d_var += sym * rho2 * dot_l;

                for axis_m in 0..d {
                    self.low_kernel
                        .eval_gek_block_d_log_l(pi, pj, axis_m, &mut dblock, &mut g_buf);

                    let mut ldot = 0.0_f64;

                    for r in 0..s_high {
                        for c in 0..s_high {
                            ldot += w[(row0 + r) * m + (col0 + c)] * dblock[r * full_s + c];
                        }
                    }

                    let slot = if low_is_ard { axis_m } else { 0 };
                    low_d_ls[slot] += sym * rho2 * ldot;
                }

                // Discrepancy-kernel contribution inside HH.
                self.discrepancy_kernel
                    .eval_gek_block(pi, pj, &mut block, &mut u_buf, &mut g_buf);

                let mut dot_d = 0.0_f64;

                for r in 0..s_high {
                    for c in 0..s_high {
                        dot_d += w[(row0 + r) * m + (col0 + c)] * block[r * full_s + c];
                    }
                }

                disc_d_var += sym * dot_d;

                for axis_m in 0..d {
                    self.discrepancy_kernel.eval_gek_block_d_log_l(
                        pi,
                        pj,
                        axis_m,
                        &mut dblock,
                        &mut g_buf,
                    );

                    let mut ddot = 0.0_f64;

                    for r in 0..s_high {
                        for c in 0..s_high {
                            ddot += w[(row0 + r) * m + (col0 + c)] * dblock[r * full_s + c];
                        }
                    }

                    let slot = if disc_is_ard { axis_m } else { 0 };
                    disc_d_ls[slot] += sym * ddot;
                }
            }
        }

        for g in &mut low_d_ls {
            *g *= 0.5;
        }

        for g in &mut disc_d_ls {
            *g *= 0.5;
        }

        MultiFidelityLmlGradient {
            d_rho: 0.5 * d_rho + mean_d_rho,
            low: GpLmlGradient {
                d_log_variance: 0.5 * low_d_var,
                d_log_length_scales: low_d_ls,
                d_log_noise_variance: 0.5 * low_d_vnoise,
                d_log_grad_noise_variance: 0.5 * low_d_gnoise,
            },
            discrepancy: GpLmlGradient {
                d_log_variance: 0.5 * disc_d_var,
                d_log_length_scales: disc_d_ls,
                d_log_noise_variance: 0.5 * high_d_vnoise,
                d_log_grad_noise_variance: 0.5 * high_d_gnoise,
            },
        }
    }

    /// Predict the high-fidelity posterior mean $\hat{f}_H(\mathbf{x})$ only.
    ///
    /// # Errors
    ///
    /// Rejects wrong dimension or non-finite coordinates.
    pub fn predict_mean(&self, x: &[f64]) -> Result<f64, Error> {
        if x.len() != self.dim {
            return Err(Error::Shape);
        }

        if !x.iter().all(|v| v.is_finite()) {
            return Err(Error::NonFinite);
        }

        let d = self.dim;
        let full_s = d + 1;
        let s_low = if self.low_has_grad { full_s } else { 1 };
        let s_high = if self.high_has_grad { full_s } else { 1 };
        let m_low = self.n_low * s_low;
        let rho = self.rho;
        let rho2 = rho * rho;

        let mut grad_l = vec![0.0_f64; d];
        let mut grad_d = vec![0.0_f64; d];
        let mut mean = rho * self.low_prior_mean + self.discrepancy_prior_mean;

        for i in 0..self.n_low {
            let pi = &self.low_points[i * d..(i + 1) * d];
            let base = i * s_low;

            if self.low_has_grad {
                let k = self.low_kernel.eval_with_grad_a(x, pi, &mut grad_l);
                mean += rho * k * self.alpha[base];

                for q in 0..d {
                    mean += rho * (-grad_l[q]) * self.alpha[base + 1 + q];
                }
            } else {
                mean += rho * self.low_kernel.eval(x, pi) * self.alpha[base];
            }
        }

        for j in 0..self.n_high {
            let pj = &self.high_points[j * d..(j + 1) * d];
            let base = m_low + j * s_high;

            if self.high_has_grad {
                let kl = self.low_kernel.eval_with_grad_a(x, pj, &mut grad_l);
                let kd = self.discrepancy_kernel.eval_with_grad_a(x, pj, &mut grad_d);
                mean += (rho2 * kl + kd) * self.alpha[base];

                for q in 0..d {
                    mean += (rho2 * (-grad_l[q]) + (-grad_d[q])) * self.alpha[base + 1 + q];
                }
            } else {
                let k = rho2 * self.low_kernel.eval(x, pj) + self.discrepancy_kernel.eval(x, pj);
                mean += k * self.alpha[base];
            }
        }

        if mean.is_finite() {
            Ok(mean)
        } else {
            Err(Error::NonFinite)
        }
    }

    /// Predict the high-fidelity posterior mean, variance, and standard deviation at `x`.
    ///
    /// # Errors
    ///
    /// Rejects wrong dimension or non-finite coordinates.
    pub fn predict(&self, x: &[f64]) -> Result<GpPrediction, Error> {
        if x.len() != self.dim {
            return Err(Error::Shape);
        }

        if !x.iter().all(|v| v.is_finite()) {
            return Err(Error::NonFinite);
        }

        let d = self.dim;
        let full_s = d + 1;
        let s_low = if self.low_has_grad { full_s } else { 1 };
        let s_high = if self.high_has_grad { full_s } else { 1 };
        let m_low = self.n_low * s_low;
        let m = m_low + self.n_high * s_high;
        let rho = self.rho;
        let rho2 = rho * rho;

        let mut k_star = vec![0.0_f64; m];
        let mut grad_l = vec![0.0_f64; d];
        let mut grad_d = vec![0.0_f64; d];
        let mut mean = rho * self.low_prior_mean + self.discrepancy_prior_mean;

        for i in 0..self.n_low {
            let pi = &self.low_points[i * d..(i + 1) * d];
            let base = i * s_low;

            if self.low_has_grad {
                let k = self.low_kernel.eval_with_grad_a(x, pi, &mut grad_l);
                let v0 = rho * k;
                k_star[base] = v0;
                mean += v0 * self.alpha[base];

                for q in 0..d {
                    let vq = rho * (-grad_l[q]);
                    k_star[base + 1 + q] = vq;
                    mean += vq * self.alpha[base + 1 + q];
                }
            } else {
                let v0 = rho * self.low_kernel.eval(x, pi);
                k_star[base] = v0;
                mean += v0 * self.alpha[base];
            }
        }

        for j in 0..self.n_high {
            let pj = &self.high_points[j * d..(j + 1) * d];
            let base = m_low + j * s_high;

            if self.high_has_grad {
                let kl = self.low_kernel.eval_with_grad_a(x, pj, &mut grad_l);
                let kd = self.discrepancy_kernel.eval_with_grad_a(x, pj, &mut grad_d);
                let v0 = rho2 * kl + kd;
                k_star[base] = v0;
                mean += v0 * self.alpha[base];

                for q in 0..d {
                    let vq = rho2 * (-grad_l[q]) + (-grad_d[q]);
                    k_star[base + 1 + q] = vq;
                    mean += vq * self.alpha[base + 1 + q];
                }
            } else {
                let v0 = rho2 * self.low_kernel.eval(x, pj) + self.discrepancy_kernel.eval(x, pj);
                k_star[base] = v0;
                mean += v0 * self.alpha[base];
            }
        }

        let mut v = vec![0.0_f64; m];
        solve_lower(m, &self.chol_l, &k_star, &mut v);

        let prior_var = rho2 * self.low_kernel.variance() + self.discrepancy_kernel.variance();
        let v_norm_sq: f64 = v.iter().map(|&vi| vi * vi).sum();
        let variance = (prior_var - v_norm_sq).max(0.0);

        if !mean.is_finite() || !variance.is_finite() {
            return Err(Error::NonFinite);
        }

        Ok(GpPrediction {
            mean,
            variance,
            std_dev: variance.sqrt(),
        })
    }

    /// Predict the high-fidelity posterior mean, variance, standard deviation,
    /// and exact spatial gradients $\nabla_x \hat{f}_H(x)$ and $\nabla_x \sigma_H^2(x)$.
    ///
    /// # Errors
    ///
    /// Rejects wrong dimension or non-finite coordinates.
    pub fn predict_with_gradient(&self, x: &[f64]) -> Result<GpPredictionWithGradient, Error> {
        if x.len() != self.dim {
            return Err(Error::Shape);
        }

        if !x.iter().all(|v| v.is_finite()) {
            return Err(Error::NonFinite);
        }

        let d = self.dim;
        let full_s = d + 1;
        let s_low = if self.low_has_grad { full_s } else { 1 };
        let s_high = if self.high_has_grad { full_s } else { 1 };
        let m_low = self.n_low * s_low;
        let m = m_low + self.n_high * s_high;
        let rho = self.rho;
        let rho2 = rho * rho;

        let mut k_star = vec![0.0_f64; m];
        let mut dk_star = vec![0.0_f64; d * m];
        let mut block_l = vec![0.0_f64; full_s * full_s];
        let mut block_d = vec![0.0_f64; full_s * full_s];
        let mut u_buf = vec![0.0_f64; d];
        let mut g_buf = vec![0.0_f64; d];

        let mut mean = rho * self.low_prior_mean + self.discrepancy_prior_mean;
        let mut mean_grad = vec![0.0_f64; d];

        for i in 0..self.n_low {
            let pi = &self.low_points[i * d..(i + 1) * d];
            let base = i * s_low;

            self.low_kernel
                .eval_gek_block(x, pi, &mut block_l, &mut u_buf, &mut g_buf);

            for c in 0..s_low {
                let val = rho * block_l[c];
                k_star[base + c] = val;
                mean += val * self.alpha[base + c];
            }

            for p in 0..d {
                let mut acc = 0.0_f64;

                for c in 0..s_low {
                    let dv = rho * block_l[(p + 1) * full_s + c];
                    dk_star[p * m + base + c] = dv;
                    acc += dv * self.alpha[base + c];
                }

                mean_grad[p] += acc;
            }
        }

        for j in 0..self.n_high {
            let pj = &self.high_points[j * d..(j + 1) * d];
            let base = m_low + j * s_high;

            self.low_kernel
                .eval_gek_block(x, pj, &mut block_l, &mut u_buf, &mut g_buf);
            self.discrepancy_kernel
                .eval_gek_block(x, pj, &mut block_d, &mut u_buf, &mut g_buf);

            for c in 0..s_high {
                let val = rho2 * block_l[c] + block_d[c];
                k_star[base + c] = val;
                mean += val * self.alpha[base + c];
            }

            for p in 0..d {
                let mut acc = 0.0_f64;

                for c in 0..s_high {
                    let idx = (p + 1) * full_s + c;
                    let dv = rho2 * block_l[idx] + block_d[idx];
                    dk_star[p * m + base + c] = dv;
                    acc += dv * self.alpha[base + c];
                }

                mean_grad[p] += acc;
            }
        }

        let mut v = vec![0.0_f64; m];
        let mut k_inv_kstar = vec![0.0_f64; m];

        solve_lower(m, &self.chol_l, &k_star, &mut v);
        solve_upper_transpose(m, &self.chol_l, &v, &mut k_inv_kstar);

        let prior_var = rho2 * self.low_kernel.variance() + self.discrepancy_kernel.variance();
        let v_norm_sq: f64 = v.iter().map(|&vi| vi * vi).sum();
        let variance = (prior_var - v_norm_sq).max(0.0);

        let mut variance_grad = vec![0.0_f64; d];

        for p in 0..d {
            let row = &dk_star[p * m..(p + 1) * m];
            let dot: f64 = row.iter().zip(&k_inv_kstar).map(|(&a, &b)| a * b).sum();
            variance_grad[p] = -2.0 * dot;
        }

        if !mean.is_finite()
            || !variance.is_finite()
            || !mean_grad.iter().all(|g| g.is_finite())
            || !variance_grad.iter().all(|g| g.is_finite())
        {
            return Err(Error::NonFinite);
        }

        Ok(GpPredictionWithGradient {
            mean,
            variance,
            std_dev: variance.sqrt(),
            mean_grad,
            variance_grad,
        })
    }

    /// Predict the posterior of the low-fidelity latent process $f_L(\mathbf{x})$
    /// conditioned jointly on both low- and high-fidelity observations.
    ///
    /// # Errors
    ///
    /// Rejects wrong dimension or non-finite coordinates.
    pub fn predict_low(&self, x: &[f64]) -> Result<GpPrediction, Error> {
        if x.len() != self.dim {
            return Err(Error::Shape);
        }

        if !x.iter().all(|v| v.is_finite()) {
            return Err(Error::NonFinite);
        }

        let d = self.dim;
        let full_s = d + 1;
        let s_low = if self.low_has_grad { full_s } else { 1 };
        let s_high = if self.high_has_grad { full_s } else { 1 };
        let m_low = self.n_low * s_low;
        let m = m_low + self.n_high * s_high;
        let rho = self.rho;

        let mut k_star = vec![0.0_f64; m];
        let mut grad_l = vec![0.0_f64; d];
        let mut mean = self.low_prior_mean;

        for i in 0..self.n_low {
            let pi = &self.low_points[i * d..(i + 1) * d];
            let base = i * s_low;

            if self.low_has_grad {
                let k = self.low_kernel.eval_with_grad_a(x, pi, &mut grad_l);
                k_star[base] = k;
                mean += k * self.alpha[base];

                for q in 0..d {
                    let vq = -grad_l[q];
                    k_star[base + 1 + q] = vq;
                    mean += vq * self.alpha[base + 1 + q];
                }
            } else {
                let k = self.low_kernel.eval(x, pi);
                k_star[base] = k;
                mean += k * self.alpha[base];
            }
        }

        for j in 0..self.n_high {
            let pj = &self.high_points[j * d..(j + 1) * d];
            let base = m_low + j * s_high;

            if self.high_has_grad {
                let k = self.low_kernel.eval_with_grad_a(x, pj, &mut grad_l);
                let v0 = rho * k;
                k_star[base] = v0;
                mean += v0 * self.alpha[base];

                for q in 0..d {
                    let vq = rho * (-grad_l[q]);
                    k_star[base + 1 + q] = vq;
                    mean += vq * self.alpha[base + 1 + q];
                }
            } else {
                let v0 = rho * self.low_kernel.eval(x, pj);
                k_star[base] = v0;
                mean += v0 * self.alpha[base];
            }
        }

        let mut v = vec![0.0_f64; m];
        solve_lower(m, &self.chol_l, &k_star, &mut v);

        let v_norm_sq: f64 = v.iter().map(|&vi| vi * vi).sum();
        let variance = (self.low_kernel.variance() - v_norm_sq).max(0.0);

        if !mean.is_finite() || !variance.is_finite() {
            return Err(Error::NonFinite);
        }

        Ok(GpPrediction {
            mean,
            variance,
            std_dev: variance.sqrt(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_fn_6d(x: &[f64]) -> (f64, [f64; 6]) {
        // Smooth nonlinear 6-D benchmark representative of analog op-amp FoM:
        // coupled trig/exponential terms with distinct per-axis sensitivities.
        let (x0, x1, x2, x3, x4, x5) = (x[0], x[1], x[2], x[3], x[4], x[5]);
        let e3 = (-0.4 * x3).exp();
        let val = (1.2 * x0).sin() * (0.9 * x1).cos()
            + 0.7 * (0.8 * x2 + 0.5 * x3).cos()
            + 0.6 * e3 * (1.1 * x4).sin()
            + 0.5 * x0 * x5
            - 0.35 * x1 * x2
            + 0.25 * (x4 - x5) * (x4 - x5);

        let grad = [
            1.2 * (1.2 * x0).cos() * (0.9 * x1).cos() + 0.5 * x5,
            -0.9 * (1.2 * x0).sin() * (0.9 * x1).sin() - 0.35 * x2,
            -0.56 * (0.8 * x2 + 0.5 * x3).sin() - 0.35 * x1,
            -0.35 * (0.8 * x2 + 0.5 * x3).sin() - 0.24 * e3 * (1.1 * x4).sin(),
            0.66 * e3 * (1.1 * x4).cos() + 0.5 * (x4 - x5),
            0.5 * x0 - 0.5 * (x4 - x5),
        ];

        (val, grad)
    }

    /// Deterministic Halton sequence in `[0, 1]^D` for test point generation.
    fn halton_points<const D: usize>(n: usize, lo: f64, hi: f64) -> Vec<[f64; D]> {
        const PRIMES: [usize; 8] = [2, 3, 5, 7, 11, 13, 17, 19];
        let mut pts = Vec::with_capacity(n);

        for idx in 1..=n {
            let mut p = [0.0_f64; D];

            for (dim, slot) in p.iter_mut().enumerate() {
                let base = PRIMES[dim];
                let mut f = 1.0_f64;
                let mut r = 0.0_f64;
                let mut i = idx;

                while i > 0 {
                    f /= base as f64;
                    r += f * ((i % base) as f64);
                    i /= base;
                }

                *slot = lo + (hi - lo) * r;
            }

            pts.push(p);
        }

        pts
    }

    #[test]
    fn gp_kriging_uncertainty_and_exact_loocv_match_refit() {
        let mut pts_owned: Vec<[f64; 2]> = Vec::new();

        for i in 0..4 {
            for j in 0..4 {
                pts_owned.push([-1.0 + 2.0 * (i as f64) / 3.0, -1.0 + 2.0 * (j as f64) / 3.0]);
            }
        }

        let pts: Vec<&[f64]> = pts_owned.iter().map(|p| p.as_slice()).collect();
        let f = |x: f64, y: f64| (0.8 * x).cos() * (0.7 * y).sin() + 0.25 * x;
        let ys: Vec<f64> = pts_owned.iter().map(|&[x, y]| f(x, y)).collect();

        let kernel = GpKernel::Matern52 {
            length_scale: 1.2,
            variance: 1.0,
        };
        let gp = GaussianProcess::fit(&pts, &ys, kernel, 1e-10).unwrap();

        for (&pt, &y) in pts.iter().zip(ys.iter()) {
            let pred = gp.predict(pt).unwrap();

            assert!((pred.mean - y).abs() <= 1e-7);
            assert!(pred.variance <= 1e-8);
        }

        let near = gp.predict(&[0.0, 0.0]).unwrap();
        let far = gp.predict(&[4.0, 4.0]).unwrap();

        assert!(near.variance < far.variance);
        assert!(far.variance <= 1.0 + 1e-12);
        assert!((near.mean - f(0.0, 0.0)).abs() < 0.05);

        let loocv = gp.leave_one_out();
        let mut rmse_sq = 0.0_f64;

        for (i, pred) in loocv.iter().enumerate() {
            let err = pred.mean - ys[i];
            rmse_sq += err * err;
            assert!(pred.variance > 0.0);
        }

        let loocv_rmse = (rmse_sq / (ys.len() as f64)).sqrt();
        assert!(loocv_rmse < 0.15, "LOOCV RMSE too high: {loocv_rmse}");
        assert!(gp.log_marginal_likelihood().is_finite());

        for ard_kernel in [
            GpKernel::ArdSquaredExponential {
                length_scales: vec![1.0, 1.4],
                variance: 1.0,
            },
            GpKernel::ArdMatern32 {
                length_scales: vec![1.0, 1.4],
                variance: 1.0,
            },
            GpKernel::ArdMatern52 {
                length_scales: vec![1.0, 1.4],
                variance: 1.0,
            },
        ] {
            let ard = GaussianProcess::fit(&pts, &ys, ard_kernel, 1e-8).unwrap();
            let ard_pred = ard.predict(&[0.1, -0.2]).unwrap();
            assert!((ard_pred.mean - f(0.1, -0.2)).abs() < 0.06);
        }
    }

    #[test]
    fn gp_and_gek_analytical_lml_and_prediction_gradients_match_finite_differences() {
        let pts_owned = halton_points::<3>(8, -0.8, 0.8);
        let pts: Vec<&[f64]> = pts_owned.iter().map(|p| p.as_slice()).collect();

        let eval_f = |x: &[f64]| -> (f64, [f64; 3]) {
            let v = (0.9 * x[0]).sin() + 0.6 * (1.1 * x[1]).cos() * (0.7 * x[2]).exp();
            let g = [
                0.9 * (0.9 * x[0]).cos(),
                -0.66 * (1.1 * x[1]).sin() * (0.7 * x[2]).exp(),
                0.42 * (1.1 * x[1]).cos() * (0.7 * x[2]).exp(),
            ];
            (v, g)
        };

        let mut ys = Vec::new();
        let mut gs_owned = Vec::new();

        for p in &pts_owned {
            let (v, g) = eval_f(p);
            ys.push(v);
            gs_owned.push(g);
        }

        let gs: Vec<&[f64]> = gs_owned.iter().map(|g| g.as_slice()).collect();
        let h = 1e-6_f64;
        let query = [0.17, -0.23, 0.31];

        let kernels = [
            GpKernel::ArdSquaredExponential {
                length_scales: vec![0.8, 1.1, 1.5],
                variance: 1.3,
            },
            GpKernel::ArdMatern32 {
                length_scales: vec![0.8, 1.1, 1.5],
                variance: 1.3,
            },
            GpKernel::ArdMatern52 {
                length_scales: vec![0.8, 1.1, 1.5],
                variance: 1.3,
            },
            GpKernel::Matern52 {
                length_scale: 1.1,
                variance: 1.3,
            },
        ];

        for kernel in &kernels {
            let gp = GaussianProcess::fit(&pts, &ys, kernel.clone(), 1e-4).unwrap();
            let lml_g = gp.log_marginal_likelihood_gradient();

            // Check d(LML)/d(log var).
            let var_hi = kernel.with_params(
                kernel.variance() * h.exp(),
                &(0..kernel.length_scale_count())
                    .map(|m| kernel.length_scale_at(m))
                    .collect::<Vec<_>>(),
            );
            let var_lo = kernel.with_params(
                kernel.variance() * (-h).exp(),
                &(0..kernel.length_scale_count())
                    .map(|m| kernel.length_scale_at(m))
                    .collect::<Vec<_>>(),
            );
            let fd_var = (GaussianProcess::fit(&pts, &ys, var_hi, 1e-4)
                .unwrap()
                .log_marginal_likelihood()
                - GaussianProcess::fit(&pts, &ys, var_lo, 1e-4)
                    .unwrap()
                    .log_marginal_likelihood())
                / (2.0 * h);

            assert!(
                (lml_g.d_log_variance - fd_var).abs() < 1e-7,
                "GP d_log_var mismatch for {kernel:?}: {} vs {fd_var}",
                lml_g.d_log_variance
            );

            // Check d(LML)/d(log l_m).
            for m in 0..kernel.length_scale_count() {
                let mut ls_hi: Vec<f64> = (0..kernel.length_scale_count())
                    .map(|k| kernel.length_scale_at(k))
                    .collect();
                let mut ls_lo = ls_hi.clone();
                ls_hi[m] *= h.exp();
                ls_lo[m] *= (-h).exp();

                let fd_ls = (GaussianProcess::fit(
                    &pts,
                    &ys,
                    kernel.with_params(kernel.variance(), &ls_hi),
                    1e-4,
                )
                .unwrap()
                .log_marginal_likelihood()
                    - GaussianProcess::fit(
                        &pts,
                        &ys,
                        kernel.with_params(kernel.variance(), &ls_lo),
                        1e-4,
                    )
                    .unwrap()
                    .log_marginal_likelihood())
                    / (2.0 * h);

                assert!(
                    (lml_g.d_log_length_scales[m] - fd_ls).abs() < 1e-7,
                    "GP d_log_l[{m}] mismatch for {kernel:?}: {} vs {fd_ls}",
                    lml_g.d_log_length_scales[m]
                );
            }

            // Check d(LML)/d(log noise).
            let fd_noise = (GaussianProcess::fit(&pts, &ys, kernel.clone(), 1e-4 * h.exp())
                .unwrap()
                .log_marginal_likelihood()
                - GaussianProcess::fit(&pts, &ys, kernel.clone(), 1e-4 * (-h).exp())
                    .unwrap()
                    .log_marginal_likelihood())
                / (2.0 * h);

            assert!(
                (lml_g.d_log_noise_variance - fd_noise).abs() < 1e-7,
                "GP d_log_noise mismatch: {} vs {fd_noise}",
                lml_g.d_log_noise_variance
            );

            // Check predictive gradients of mean and variance.
            let pg = gp.predict_with_gradient(&query).unwrap();

            for axis in 0..3 {
                let mut qp = query;
                let mut qm = query;
                qp[axis] += h;
                qm[axis] -= h;

                let pp = gp.predict(&qp).unwrap();
                let pm = gp.predict(&qm).unwrap();
                let fd_mean = (pp.mean - pm.mean) / (2.0 * h);
                let fd_var_pred = (pp.variance - pm.variance) / (2.0 * h);

                assert!(
                    (pg.mean_grad[axis] - fd_mean).abs() < 1e-7,
                    "GP mean_grad[{axis}] mismatch: {} vs {fd_mean}",
                    pg.mean_grad[axis]
                );
                assert!(
                    (pg.variance_grad[axis] - fd_var_pred).abs() < 1e-7,
                    "GP var_grad[{axis}] mismatch: {} vs {fd_var_pred}",
                    pg.variance_grad[axis]
                );
            }

            // Check GEK LML gradients + predictive gradients for all kernels!
            let gek = GradientEnhancedGp::fit(&pts, &ys, &gs, kernel.clone(), 1e-4, 2e-4).unwrap();
            let gek_g = gek.log_marginal_likelihood_gradient();

            for m in 0..kernel.length_scale_count() {
                let mut ls_hi: Vec<f64> = (0..kernel.length_scale_count())
                    .map(|k| kernel.length_scale_at(k))
                    .collect();
                let mut ls_lo = ls_hi.clone();
                ls_hi[m] *= h.exp();
                ls_lo[m] *= (-h).exp();

                let fd_ls = (GradientEnhancedGp::fit(
                    &pts,
                    &ys,
                    &gs,
                    kernel.with_params(kernel.variance(), &ls_hi),
                    1e-4,
                    2e-4,
                )
                .unwrap()
                .log_marginal_likelihood()
                    - GradientEnhancedGp::fit(
                        &pts,
                        &ys,
                        &gs,
                        kernel.with_params(kernel.variance(), &ls_lo),
                        1e-4,
                        2e-4,
                    )
                    .unwrap()
                    .log_marginal_likelihood())
                    / (2.0 * h);

                assert!(
                    (gek_g.d_log_length_scales[m] - fd_ls).abs() < 1e-6,
                    "GEK d_log_l[{m}] mismatch for {kernel:?}: {} vs {fd_ls}",
                    gek_g.d_log_length_scales[m]
                );
            }

            let fd_gnoise =
                (GradientEnhancedGp::fit(&pts, &ys, &gs, kernel.clone(), 1e-4, 2e-4 * h.exp())
                    .unwrap()
                    .log_marginal_likelihood()
                    - GradientEnhancedGp::fit(
                        &pts,
                        &ys,
                        &gs,
                        kernel.clone(),
                        1e-4,
                        2e-4 * (-h).exp(),
                    )
                    .unwrap()
                    .log_marginal_likelihood())
                    / (2.0 * h);

            assert!(
                (gek_g.d_log_grad_noise_variance - fd_gnoise).abs() < 1e-6,
                "GEK d_log_gnoise mismatch: {} vs {fd_gnoise}",
                gek_g.d_log_grad_noise_variance
            );

            let gek_pg = gek.predict_with_gradient(&query).unwrap();

            for axis in 0..3 {
                let mut qp = query;
                let mut qm = query;
                qp[axis] += h;
                qm[axis] -= h;

                let pp = gek.predict(&qp).unwrap();
                let pm = gek.predict(&qm).unwrap();
                let fd_mean = (pp.mean - pm.mean) / (2.0 * h);
                let fd_var_pred = (pp.variance - pm.variance) / (2.0 * h);

                assert!(
                    (gek_pg.mean_grad[axis] - fd_mean).abs() < 1e-7,
                    "GEK mean_grad[{axis}] mismatch for {kernel:?}: {} vs {fd_mean}",
                    gek_pg.mean_grad[axis]
                );
                assert!(
                    (gek_pg.variance_grad[axis] - fd_var_pred).abs() < 1e-7,
                    "GEK var_grad[{axis}] mismatch for {kernel:?}: {} vs {fd_var_pred}",
                    gek_pg.variance_grad[axis]
                );
            }
        }
    }

    #[test]
    fn gek_beats_value_only_gp_by_at_least_5x_rmse_on_6d_benchmark() {
        let train_owned = halton_points::<6>(24, -1.0, 1.0);
        let test_owned = halton_points::<6>(64, -0.95, 0.95);

        let train_pts: Vec<&[f64]> = train_owned.iter().map(|p| p.as_slice()).collect();
        let mut train_y = Vec::with_capacity(train_owned.len());
        let mut train_g_owned = Vec::with_capacity(train_owned.len());

        for p in &train_owned {
            let (v, g) = test_fn_6d(p);
            train_y.push(v);
            train_g_owned.push(g);
        }

        let train_g: Vec<&[f64]> = train_g_owned.iter().map(|g| g.as_slice()).collect();

        let init_kernel = GpKernel::ArdMatern52 {
            length_scales: vec![1.5; 6],
            variance: 1.0,
        };
        let fit_opts = GpFitOptions::default().with_max_iters(50);

        let gp =
            GaussianProcess::fit_mle(&train_pts, &train_y, init_kernel.clone(), 1e-8, fit_opts)
                .unwrap();
        let gek = GradientEnhancedGp::fit_mle(
            &train_pts,
            &train_y,
            &train_g,
            init_kernel,
            1e-8,
            1e-8,
            fit_opts,
        )
        .unwrap();

        let mut gp_sq = 0.0_f64;
        let mut gek_sq = 0.0_f64;

        for p in &test_owned {
            let (truth, _) = test_fn_6d(p);
            let gp_err = gp.predict_mean(p).unwrap() - truth;
            let gek_err = gek.predict_mean(p).unwrap() - truth;
            gp_sq += gp_err * gp_err;
            gek_sq += gek_err * gek_err;
        }

        let gp_rmse = (gp_sq / (test_owned.len() as f64)).sqrt();
        let gek_rmse = (gek_sq / (test_owned.len() as f64)).sqrt();
        let ratio = gp_rmse / gek_rmse;

        assert!(
            ratio >= 5.0,
            "expected GEK to beat value-only GP by >= 5x RMSE on 6D benchmark, got GP={gp_rmse:.5}, GEK={gek_rmse:.5}, ratio={ratio:.2}x"
        );

        // Verify exact gradient interpolation at training points and Dubrule LOOCV finiteness.
        let pg0 = gek.predict_with_gradient(train_pts[0]).unwrap();

        assert!((pg0.mean - train_y[0]).abs() < 1e-5);

        for axis in 0..6 {
            assert!(
                (pg0.mean_grad[axis] - train_g[0][axis]).abs() < 1e-4,
                "GEK gradient at training point axis {axis}: {} vs {}",
                pg0.mean_grad[axis],
                train_g[0][axis]
            );
        }

        let loocv = gek.leave_one_out_values();
        assert_eq!(loocv.len(), train_pts.len());
        assert!(
            loocv
                .iter()
                .all(|p| p.mean.is_finite() && p.variance >= 0.0)
        );
    }

    #[test]
    fn gp_mle_improves_lml_and_detects_anisotropic_ard_relevance() {
        // Function strongly sensitive to x0, nearly flat in x1.
        let pts_owned = halton_points::<2>(20, -1.0, 1.0);
        let pts: Vec<&[f64]> = pts_owned.iter().map(|p| p.as_slice()).collect();
        let ys: Vec<f64> = pts_owned
            .iter()
            .map(|p| (2.5 * p[0]).sin() + 0.02 * p[1])
            .collect();

        let init = GpKernel::ArdSquaredExponential {
            length_scales: vec![1.0, 1.0],
            variance: 1.0,
        };
        let baseline = GaussianProcess::fit(&pts, &ys, init.clone(), 1e-6).unwrap();
        let fitted = GaussianProcess::fit_mle(
            &pts,
            &ys,
            init,
            1e-6,
            GpFitOptions::default().with_max_iters(80),
        )
        .unwrap();

        assert!(
            fitted.log_marginal_likelihood() > baseline.log_marginal_likelihood() + 5.0,
            "MLE did not significantly increase LML: {} vs {}",
            fitted.log_marginal_likelihood(),
            baseline.log_marginal_likelihood()
        );

        if let GpKernel::ArdSquaredExponential { length_scales, .. } = fitted.kernel() {
            assert!(
                length_scales[1] > 2.5 * length_scales[0],
                "ARD should assign a much larger length scale to the weak axis: {length_scales:?}"
            );
        } else {
            panic!("expected ArdSquaredExponential");
        }
    }

    #[test]
    fn multi_fidelity_gek_lml_and_prediction_gradients_match_finite_differences() {
        let low_owned = halton_points::<2>(6, -0.9, 0.9);
        let high_owned = halton_points::<2>(3, -0.8, 0.8);
        let low_pts: Vec<&[f64]> = low_owned.iter().map(|p| p.as_slice()).collect();
        let high_pts: Vec<&[f64]> = high_owned.iter().map(|p| p.as_slice()).collect();

        let f_low = |x: &[f64]| -> (f64, [f64; 2]) {
            let v = (1.3 * x[0]).sin() * (0.8 * x[1]).cos() + 0.4 * x[0] * x[1];
            let g = [
                1.3 * (1.3 * x[0]).cos() * (0.8 * x[1]).cos() + 0.4 * x[1],
                -0.8 * (1.3 * x[0]).sin() * (0.8 * x[1]).sin() + 0.4 * x[0],
            ];
            (v, g)
        };
        let f_high = |x: &[f64]| -> (f64, [f64; 2]) {
            let (vl, gl) = f_low(x);
            let vh = 1.65 * vl + 0.2 * x[0] - 0.15 * x[1] * x[1] + 0.3;
            let gh = [1.65 * gl[0] + 0.2, 1.65 * gl[1] - 0.3 * x[1]];
            (vh, gh)
        };

        let mut low_y = Vec::new();
        let mut low_g_owned = Vec::new();

        for p in &low_owned {
            let (v, g) = f_low(p);
            low_y.push(v);
            low_g_owned.push(g);
        }

        let mut high_y = Vec::new();
        let mut high_g_owned = Vec::new();

        for p in &high_owned {
            let (v, g) = f_high(p);
            high_y.push(v);
            high_g_owned.push(g);
        }

        let low_g: Vec<&[f64]> = low_g_owned.iter().map(|g| g.as_slice()).collect();
        let high_g: Vec<&[f64]> = high_g_owned.iter().map(|g| g.as_slice()).collect();

        let obs_l = FidelityObservations::with_gradients(&low_pts, &low_y, &low_g, 1e-4, 2e-4);
        let obs_h = FidelityObservations::with_gradients(&high_pts, &high_y, &high_g, 3e-4, 4e-4);

        let lk = GpKernel::ArdMatern52 {
            length_scales: vec![0.9, 1.3],
            variance: 1.2,
        };
        let dk = GpKernel::ArdSquaredExponential {
            length_scales: vec![1.6, 1.1],
            variance: 0.35,
        };
        let rho = 1.4;

        let mf = MultiFidelityGek::fit(obs_l, obs_h, lk.clone(), dk.clone(), rho).unwrap();
        let grad = mf.log_marginal_likelihood_gradient();
        let h = 1e-6_f64;

        // Check d(LML)/d(rho).
        let fd_rho = (MultiFidelityGek::fit(obs_l, obs_h, lk.clone(), dk.clone(), rho + h)
            .unwrap()
            .log_marginal_likelihood()
            - MultiFidelityGek::fit(obs_l, obs_h, lk.clone(), dk.clone(), rho - h)
                .unwrap()
                .log_marginal_likelihood())
            / (2.0 * h);

        assert!(
            (grad.d_rho - fd_rho).abs() < 1e-6,
            "MF-GEK d_rho mismatch: {} vs {fd_rho}",
            grad.d_rho
        );

        // Check d(LML)/d(log var_L) and d(LML)/d(log var_delta).
        let lk_p = lk.with_params(lk.variance() * h.exp(), &[0.9, 1.3]);
        let lk_m = lk.with_params(lk.variance() * (-h).exp(), &[0.9, 1.3]);
        let fd_lvar = (MultiFidelityGek::fit(obs_l, obs_h, lk_p, dk.clone(), rho)
            .unwrap()
            .log_marginal_likelihood()
            - MultiFidelityGek::fit(obs_l, obs_h, lk_m, dk.clone(), rho)
                .unwrap()
                .log_marginal_likelihood())
            / (2.0 * h);

        assert!(
            (grad.low.d_log_variance - fd_lvar).abs() < 1e-6,
            "MF-GEK low d_log_var mismatch: {} vs {fd_lvar}",
            grad.low.d_log_variance
        );

        let dk_p = dk.with_params(dk.variance() * h.exp(), &[1.6, 1.1]);
        let dk_m = dk.with_params(dk.variance() * (-h).exp(), &[1.6, 1.1]);
        let fd_dvar = (MultiFidelityGek::fit(obs_l, obs_h, lk.clone(), dk_p, rho)
            .unwrap()
            .log_marginal_likelihood()
            - MultiFidelityGek::fit(obs_l, obs_h, lk.clone(), dk_m, rho)
                .unwrap()
                .log_marginal_likelihood())
            / (2.0 * h);

        assert!(
            (grad.discrepancy.d_log_variance - fd_dvar).abs() < 1e-6,
            "MF-GEK disc d_log_var mismatch: {} vs {fd_dvar}",
            grad.discrepancy.d_log_variance
        );

        // Check low & discrepancy length-scale derivatives.
        for axis in 0..2 {
            let mut l_hi = [0.9, 1.3];
            let mut l_lo = [0.9, 1.3];
            l_hi[axis] *= h.exp();
            l_lo[axis] *= (-h).exp();

            let fd_lls = (MultiFidelityGek::fit(
                obs_l,
                obs_h,
                lk.with_params(lk.variance(), &l_hi),
                dk.clone(),
                rho,
            )
            .unwrap()
            .log_marginal_likelihood()
                - MultiFidelityGek::fit(
                    obs_l,
                    obs_h,
                    lk.with_params(lk.variance(), &l_lo),
                    dk.clone(),
                    rho,
                )
                .unwrap()
                .log_marginal_likelihood())
                / (2.0 * h);

            assert!(
                (grad.low.d_log_length_scales[axis] - fd_lls).abs() < 1e-6,
                "MF-GEK low d_log_ls[{axis}] mismatch: {} vs {fd_lls}",
                grad.low.d_log_length_scales[axis]
            );
        }

        // Check predictive gradients at an interior query point.
        let query = [0.22, -0.31];
        let pg = mf.predict_with_gradient(&query).unwrap();

        for axis in 0..2 {
            let mut qp = query;
            let mut qm = query;
            qp[axis] += h;
            qm[axis] -= h;

            let pp = mf.predict(&qp).unwrap();
            let pm = mf.predict(&qm).unwrap();
            let fd_mean = (pp.mean - pm.mean) / (2.0 * h);
            let fd_var = (pp.variance - pm.variance) / (2.0 * h);

            assert!(
                (pg.mean_grad[axis] - fd_mean).abs() < 1e-7,
                "MF-GEK mean_grad[{axis}]: {} vs {fd_mean}",
                pg.mean_grad[axis]
            );
            assert!(
                (pg.variance_grad[axis] - fd_var).abs() < 1e-7,
                "MF-GEK var_grad[{axis}]: {} vs {fd_var}",
                pg.variance_grad[axis]
            );
        }
    }

    #[test]
    fn multi_fidelity_gek_beats_single_fidelity_gek_by_over_5x_high_fidelity_budget() {
        // 4D nonlinear multi-fidelity analog-style benchmark:
        // f_low captures rich high-frequency nonlinear physics;
        // f_high = 1.75 * f_low + smooth quadratic/linear discrepancy (parasitics).
        fn f_low(x: &[f64]) -> (f64, [f64; 4]) {
            let (x0, x1, x2, x3) = (x[0], x[1], x[2], x[3]);
            let val = (2.1 * x0).sin() * (1.7 * x1).cos()
                + 0.9 * (1.8 * x2 - 1.2 * x3).cos()
                + 0.7 * (1.5 * x0 + 1.4 * x3).sin()
                - 0.6 * (1.6 * x1 * x2).sin();

            let grad = [
                2.1 * (2.1 * x0).cos() * (1.7 * x1).cos() + 1.05 * (1.5 * x0 + 1.4 * x3).cos(),
                -1.7 * (2.1 * x0).sin() * (1.7 * x1).sin() - 0.96 * x2 * (1.6 * x1 * x2).cos(),
                -1.62 * (1.8 * x2 - 1.2 * x3).sin() - 0.96 * x1 * (1.6 * x1 * x2).cos(),
                1.08 * (1.8 * x2 - 1.2 * x3).sin() + 0.98 * (1.5 * x0 + 1.4 * x3).cos(),
            ];

            (val, grad)
        }

        fn f_high(x: &[f64]) -> (f64, [f64; 4]) {
            let (vl, gl) = f_low(x);
            let vh = 1.75 * vl + 0.12 * (x[0] * x[0] - x[2]) + 0.08 * x[1] * x[3] + 0.25;
            let gh = [
                1.75 * gl[0] + 0.24 * x[0],
                1.75 * gl[1] + 0.08 * x[3],
                1.75 * gl[2] - 0.12,
                1.75 * gl[3] + 0.08 * x[1],
            ];

            (vh, gh)
        }

        fn eval_set(
            pts: &[[f64; 4]],
            f: fn(&[f64]) -> (f64, [f64; 4]),
        ) -> (Vec<f64>, Vec<[f64; 4]>) {
            let mut ys = Vec::with_capacity(pts.len());
            let mut gs = Vec::with_capacity(pts.len());

            for p in pts {
                let (v, g) = f(p);
                ys.push(v);
                gs.push(g);
            }

            (ys, gs)
        }

        let low_owned = halton_points::<4>(28, -1.0, 1.0);
        let high_small_owned = halton_points::<4>(4, -0.9, 0.9);
        let high_5x_owned = halton_points::<4>(20, -0.9, 0.9);
        let test_owned = halton_points::<4>(64, -0.95, 0.95);

        let (low_y, low_g_owned) = eval_set(&low_owned, f_low);
        let (high4_y, high4_g_owned) = eval_set(&high_small_owned, f_high);
        let (high20_y, high20_g_owned) = eval_set(&high_5x_owned, f_high);

        let low_pts: Vec<&[f64]> = low_owned.iter().map(|p| p.as_slice()).collect();
        let low_g: Vec<&[f64]> = low_g_owned.iter().map(|g| g.as_slice()).collect();
        let high4_pts: Vec<&[f64]> = high_small_owned.iter().map(|p| p.as_slice()).collect();
        let high4_g: Vec<&[f64]> = high4_g_owned.iter().map(|g| g.as_slice()).collect();
        let high20_pts: Vec<&[f64]> = high_5x_owned.iter().map(|p| p.as_slice()).collect();
        let high20_g: Vec<&[f64]> = high20_g_owned.iter().map(|g| g.as_slice()).collect();

        let init_low = GpKernel::ArdMatern52 {
            length_scales: vec![1.0; 4],
            variance: 1.5,
        };
        let init_disc = GpKernel::ArdMatern52 {
            length_scales: vec![2.5; 4],
            variance: 0.1,
        };
        let mf_opts = MultiFidelityFitOptions::default()
            .with_base(GpFitOptions::default().with_max_iters(45));

        let mf_4 = MultiFidelityGek::fit_mle(
            FidelityObservations::with_gradients(&low_pts, &low_y, &low_g, 1e-8, 1e-8),
            FidelityObservations::with_gradients(&high4_pts, &high4_y, &high4_g, 1e-8, 1e-8),
            init_low.clone(),
            init_disc,
            1.0,
            mf_opts,
        )
        .unwrap();

        // Single-fidelity GEK with 5x MORE high-fidelity evaluations (20 vs 4)!
        let sf_20 = GradientEnhancedGp::fit_mle(
            &high20_pts,
            &high20_y,
            &high20_g,
            init_low,
            1e-8,
            1e-8,
            GpFitOptions::default().with_max_iters(45),
        )
        .unwrap();

        let rmse = |pred_fn: &dyn Fn(&[f64]) -> f64| -> f64 {
            let mse: f64 = test_owned
                .iter()
                .map(|p| {
                    let (truth, _) = f_high(p);
                    let err = pred_fn(p) - truth;
                    err * err
                })
                .sum::<f64>()
                / (test_owned.len() as f64);
            mse.sqrt()
        };

        let mf4_rmse = rmse(&|p| mf_4.predict_mean(p).unwrap());
        let sf20_rmse = rmse(&|p| sf_20.predict_mean(p).unwrap());

        assert!(
            mf4_rmse < sf20_rmse,
            "expected MultiFidelityGek (4 HF pts) to beat single-fidelity GEK (20 HF pts = 5x budget), got MF4={mf4_rmse:.5} vs SF20={sf20_rmse:.5}"
        );
        assert!(
            (mf_4.rho() - 1.75).abs() < 0.2,
            "expected fitted rho near 1.75, got {}",
            mf_4.rho()
        );

        // Verify low-fidelity posterior prediction & small Miri-safe check.
        let low_pred = mf_4.predict_low(&test_owned[0]).unwrap();
        let (low_truth, _) = f_low(&test_owned[0]);
        assert!((low_pred.mean - low_truth).abs() < 0.25);
        assert!(low_pred.variance >= 0.0);
    }

    #[test]
    fn multi_fidelity_gek_small_smoke_miri() {
        let lp: [&[f64]; 3] = [&[0.0], &[0.5], &[1.0]];
        let ly = [0.0, 0.5, 1.0];
        let lg: [&[f64]; 3] = [&[1.0], &[1.0], &[1.0]];
        let hp: [&[f64]; 2] = [&[0.25], &[0.75]];
        let hy = [0.6, 1.6];
        let hg: [&[f64]; 2] = [&[2.0], &[2.0]];

        let mf = MultiFidelityGek::fit(
            FidelityObservations::with_gradients(&lp, &ly, &lg, 1e-6, 1e-6),
            FidelityObservations::with_gradients(&hp, &hy, &hg, 1e-6, 1e-6),
            GpKernel::Matern52 {
                length_scale: 1.0,
                variance: 1.0,
            },
            GpKernel::SquaredExponential {
                length_scale: 1.5,
                variance: 0.2,
            },
            2.0,
        )
        .unwrap();

        let pred = mf.predict(&[0.5]).unwrap();
        assert!((pred.mean - 1.1).abs() < 1e-2);
        assert!(pred.variance >= 0.0);
    }
}

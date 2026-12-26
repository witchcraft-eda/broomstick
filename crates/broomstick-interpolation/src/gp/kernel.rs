use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Arithmetic as _, Elementary as _, Float as _};

#[cfg(doc)]
use super::{GaussianProcess, GradientEnhancedGp};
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
pub(super) enum KernelFamily {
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
    pub(super) const fn family(&self) -> KernelFamily {
        match self {
            Self::SquaredExponential { .. } | Self::ArdSquaredExponential { .. } => {
                KernelFamily::SquaredExponential
            }
            Self::Matern32 { .. } | Self::ArdMatern32 { .. } => KernelFamily::Matern32,
            Self::Matern52 { .. } | Self::ArdMatern52 { .. } => KernelFamily::Matern52,
        }
    }

    #[inline]
    pub(super) const fn is_ard(&self) -> bool {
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
    pub(super) fn length_scale_at(&self, axis: usize) -> f64 {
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
    pub(super) fn with_params(&self, variance: f64, length_scales: &[f64]) -> Self {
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
    pub(super) fn inv_length_scales(&self, dim: usize) -> (Vec<f64>, Vec<f64>) {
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
    pub(super) fn eval_precomputed(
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
    pub(super) fn eval_gek_mean_contrib(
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
    pub(super) fn fill_gek_kstar_block(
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
    pub(super) fn eval_with_grad_a(&self, a: &[f64], b: &[f64], grad_a: &mut [f64]) -> f64 {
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
    pub(super) fn eval_d_log_length_scales(&self, a: &[f64], b: &[f64], out: &mut [f64]) {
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
    pub(super) fn eval_gek_block(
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
    pub(super) fn eval_gek_block_d_log_l(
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

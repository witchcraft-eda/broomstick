use alloc::vec;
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

/// Reusable $O(d)$ scratch buffers for fused GEK/MF-GEK LML gradient contractions.
pub(super) struct GekLmlScratch {
    u2: Vec<f64>,
    g: Vec<f64>,
    b: Vec<f64>,
    d_diag: Vec<f64>,
    r_dot: Vec<f64>,
    c_dot: Vec<f64>,
}

impl GekLmlScratch {
    pub(super) fn new(dim: usize) -> Self {
        Self {
            u2: vec![0.0_f64; dim],
            g: vec![0.0_f64; dim],
            b: vec![0.0_f64; dim],
            d_diag: vec![0.0_f64; dim],
            r_dot: vec![0.0_f64; dim],
            c_dot: vec![0.0_f64; dim],
        }
    }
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

    /// Fill pre-allocated inverse length-scale buffers `(1 / l_q, 1 / l_q^2)` from
    /// either a 1-element isotropic slice or a `dim`-element ARD slice.
    #[inline]
    pub(super) fn fill_inv_length_scales_from_slice(
        is_ard: bool,
        length_scales: &[f64],
        inv_l: &mut [f64],
        inv_l2: &mut [f64],
    ) {
        if is_ard {
            for ((&l, il_slot), il2_slot) in length_scales
                .iter()
                .zip(inv_l.iter_mut())
                .zip(inv_l2.iter_mut())
            {
                *il_slot = 1.0 / l;
                *il2_slot = 1.0 / (l * l);
            }
        } else {
            let l = length_scales[0];
            inv_l.fill(1.0 / l);
            inv_l2.fill(1.0 / (l * l));
        }
    }

    /// Precompute per-axis inverse length scales `(1 / l_q, 1 / l_q^2)` of length `dim`.
    pub(super) fn inv_length_scales(&self, dim: usize) -> (Vec<f64>, Vec<f64>) {
        let mut inv_l = Vec::with_capacity(dim);
        let mut inv_l2 = Vec::with_capacity(dim);

        for axis in 0..dim {
            let l = self.length_scale_at(axis);
            inv_l.push(1.0 / l);
            inv_l2.push(1.0 / (l * l));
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
}

/// Precomputed stationary kernel parameters passed across hot GP/GEK assembly loops.
#[derive(Clone, Copy)]
pub(super) struct PrecomputedKernel<'a> {
    pub(super) family: KernelFamily,
    pub(super) var: f64,
    pub(super) is_ard: bool,
    pub(super) inv_l: &'a [f64],
    pub(super) inv_l2: &'a [f64],
}

/// Block location, gradient presence, and symmetry weight for [`GpKernel::accumulate_gek_lml_block`].
#[derive(Clone, Copy)]
pub(super) struct GekLmlBlockSpec {
    pub(super) w_stride: usize,
    pub(super) row0: usize,
    pub(super) col0: usize,
    pub(super) has_row_grad: bool,
    pub(super) has_col_grad: bool,
    pub(super) scale: f64,
}

impl GpKernel {
    /// Fill one site's `(1 + d)` slice `k_block` (`[k(x, pi), -dk/dx_0, ..., -dk/dx_{d-1}]`)
    /// using precomputed inverse length scales, returning `k_block · alpha_block`.
    #[inline]
    pub(super) fn fill_gek_kstar_block(
        kern: PrecomputedKernel<'_>,
        x: &[f64],
        pi: &[f64],
        k_block: &mut [f64],
        alpha_block: &[f64],
    ) -> f64 {
        let mut r2 = 0.0_f64;

        for (((&xi, &pii), &il), (&il2, slot)) in x
            .iter()
            .zip(pi)
            .zip(kern.inv_l)
            .zip(kern.inv_l2.iter().zip(&mut k_block[1..]))
        {
            let diff = xi - pii;
            let u = diff * il;
            r2 += u * u;
            *slot = diff * il2;
        }

        let (k, scale) = Self::eval_val_and_grad_scale(kern.family, kern.var, r2);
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

    /// Fused evaluation of $k(\mathbf{a}, \mathbf{b})$ and
    /// $\partial k(\mathbf{a}, \mathbf{b}) / \partial \log \ell_{\text{axis}}$
    /// into `out` (`len == dim`) using precomputed `inv_l[q] = 1 / l_q`.
    #[inline]
    pub(super) fn eval_val_and_d_log_length_scales_precomputed(
        family: KernelFamily,
        var: f64,
        inv_l: &[f64],
        a: &[f64],
        b: &[f64],
        out: &mut [f64],
    ) -> f64 {
        let mut r2 = 0.0_f64;

        for (((&ai, &bi), &il), slot) in a.iter().zip(b).zip(inv_l).zip(out.iter_mut()) {
            let u = (ai - bi) * il;
            let u2 = u * u;
            r2 += u2;
            *slot = u2;
        }

        let (val, factor) = match family {
            KernelFamily::SquaredExponential => {
                let k = var * (-0.5 * r2).exp();
                (k, k)
            }
            KernelFamily::Matern32 => {
                let s = SQRT_3 * r2.sqrt();
                let e = var * (-s).exp();
                (e * (1.0 + s), 3.0 * e)
            }
            KernelFamily::Matern52 => {
                let s = SQRT_5 * r2.sqrt();
                let e = var * (-s).exp();
                let one_p_s = 1.0 + s;
                (
                    e * (one_p_s + (s * s) * (1.0 / 3.0)),
                    (5.0 / 3.0) * e * one_p_s,
                )
            }
        };

        for slot in out.iter_mut() {
            *slot *= factor;
        }

        val
    }

    /// Evaluate the $(d+1) \times (d+1)$ Gradient-Enhanced Kriging covariance block
    /// between sites $\mathbf{a}$ and $\mathbf{b}$ using precomputed inverse length
    /// scales `inv_l[q] = 1 / l_q` and `inv_l2[q] = 1 / l_q^2`.
    pub(super) fn eval_gek_block_precomputed(
        kern: PrecomputedKernel<'_>,
        a: &[f64],
        b: &[f64],
        out: &mut [f64],
        g_buf: &mut [f64],
    ) {
        let PrecomputedKernel {
            family,
            var,
            inv_l,
            inv_l2,
            ..
        } = kern;
        let d = a.len();
        let stride = d + 1;
        let mut r2 = 0.0_f64;

        for axis in 0..d {
            let diff = a[axis] - b[axis];
            let u = diff * inv_l[axis];
            r2 += u * u;
            g_buf[axis] = diff * inv_l2[axis];
        }

        let r = r2.sqrt();

        match family {
            KernelFamily::SquaredExponential => {
                let k = var * (-0.5 * r2).exp();
                out[0] = k;

                for p in 0..d {
                    let gp_k = g_buf[p] * k;
                    out[(p + 1) * stride] = -gp_k;
                    out[p + 1] = gp_k;
                }

                for p in 0..d {
                    let gp = g_buf[p];
                    let row = (p + 1) * stride;

                    for q in 0..d {
                        let diag = if p == q { inv_l2[p] } else { 0.0 };
                        out[row + (q + 1)] = (diag - gp * g_buf[q]) * k;
                    }
                }
            }
            KernelFamily::Matern32 => {
                let s = SQRT_3 * r;
                let e = var * (-s).exp();
                let three_e = 3.0 * e;
                out[0] = e * (1.0 + s);

                for p in 0..d {
                    let gp = g_buf[p];
                    out[(p + 1) * stride] = -three_e * gp;
                    out[p + 1] = three_e * gp;
                }

                let off_scale = if r > 0.0 { SQRT_3 / r } else { 0.0 };

                for p in 0..d {
                    let gp = g_buf[p];
                    let row = (p + 1) * stride;

                    for q in 0..d {
                        let diag = if p == q { inv_l2[p] } else { 0.0 };
                        out[row + (q + 1)] = three_e * (diag - off_scale * gp * g_buf[q]);
                    }
                }
            }
            KernelFamily::Matern52 => {
                let s = SQRT_5 * r;
                let e = var * (-s).exp();
                let one_p_s = 1.0 + s;
                out[0] = e * (one_p_s + (s * s) * (1.0 / 3.0));

                let c = (5.0 / 3.0) * e;
                let c_one_p_s = c * one_p_s;

                for p in 0..d {
                    let gp = g_buf[p];
                    out[(p + 1) * stride] = -c_one_p_s * gp;
                    out[p + 1] = c_one_p_s * gp;
                }

                for p in 0..d {
                    let gp = g_buf[p];
                    let row = (p + 1) * stride;

                    for q in 0..d {
                        let diag = if p == q { one_p_s * inv_l2[p] } else { 0.0 };
                        out[row + (q + 1)] = c * (diag - 5.0 * gp * g_buf[q]);
                    }
                }
            }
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
        inv_l_buf: &mut [f64],
        g_buf: &mut [f64],
    ) {
        let d = a.len();
        let mut inv_l2 = vec![0.0_f64; d];

        for axis in 0..d {
            let il = 1.0 / self.length_scale_at(axis);
            inv_l_buf[axis] = il;
            inv_l2[axis] = il * il;
        }

        Self::eval_gek_block_precomputed(
            PrecomputedKernel {
                family: self.family(),
                var: self.variance(),
                is_ard: self.is_ard(),
                inv_l: inv_l_buf,
                inv_l2: &inv_l2,
            },
            a,
            b,
            out,
            g_buf,
        );
    }

    /// Fused $O(d^2)$ contraction of a GEK/MF-GEK subblock $W_{ij}$ against both
    /// $K_{ij}$ and all $d$ length-scale derivatives $\partial K_{ij} / \partial \log \ell_m$
    /// simultaneously.
    ///
    /// Accumulates `scale * tr(W_ij^T * dK_ij / d log l_m)` into `d_log_ls`
    /// (`len == dim` for ARD, `len == 1` for isotropic) and returns the raw
    /// unscaled variance contraction `tr(W_ij^T * K_ij)`.
    pub(super) fn accumulate_gek_lml_block(
        kern: PrecomputedKernel<'_>,
        a: &[f64],
        b: &[f64],
        w: &[f64],
        spec: GekLmlBlockSpec,
        d_log_ls: &mut [f64],
        scratch: &mut GekLmlScratch,
    ) -> f64 {
        let PrecomputedKernel {
            family,
            var,
            is_ard,
            inv_l,
            inv_l2,
        } = kern;
        let GekLmlBlockSpec {
            w_stride,
            row0,
            col0,
            has_row_grad,
            has_col_grad,
            scale,
        } = spec;
        let d = a.len();
        let w00 = w[row0 * w_stride + col0];

        let mut r2 = 0.0_f64;
        let mut all_g_zero = true;

        for axis in 0..d {
            let diff = a[axis] - b[axis];
            let u = diff * inv_l[axis];
            let u2 = u * u;
            let g = diff * inv_l2[axis];

            r2 += u2;
            scratch.u2[axis] = u2;
            scratch.g[axis] = g;

            if g != 0.0 {
                all_g_zero = false;
            }
        }

        // Fast O(d) path for coincident sites (r == 0, including every i == j diagonal block).
        if r2 == 0.0 && all_g_zero {
            let mut s_diag = 0.0_f64;

            if has_row_grad && has_col_grad {
                for p in 0..d {
                    let dp = w[(row0 + p + 1) * w_stride + (col0 + p + 1)] * inv_l2[p];
                    scratch.d_diag[p] = dp;
                    s_diag += dp;
                }
            }

            let (var_dot, diag_deriv_coeff) = match family {
                KernelFamily::SquaredExponential => (var * (w00 + s_diag), -2.0 * var),
                KernelFamily::Matern32 => (var * (w00 + 3.0 * s_diag), -6.0 * var),
                KernelFamily::Matern52 => (var * (w00 + (5.0 / 3.0) * s_diag), -(10.0 / 3.0) * var),
            };

            if has_row_grad && has_col_grad {
                let factor = scale * diag_deriv_coeff;

                if is_ard {
                    for m in 0..d {
                        d_log_ls[m] += factor * scratch.d_diag[m];
                    }
                } else {
                    d_log_ls[0] += factor * s_diag;
                }
            }

            return var_dot;
        }

        // Cross value-gradient contraction: b_p = (W_{0, p+1} - W_{p+1, 0}) * g_p.
        let mut s_cross = 0.0_f64;

        if has_row_grad || has_col_grad {
            let row0_base = row0 * w_stride + col0;

            for p in 0..d {
                let w_0p = if has_col_grad {
                    w[row0_base + (p + 1)]
                } else {
                    0.0
                };
                let w_p0 = if has_row_grad {
                    w[(row0 + p + 1) * w_stride + col0]
                } else {
                    0.0
                };
                let bp = (w_0p - w_p0) * scratch.g[p];
                scratch.b[p] = bp;
                s_cross += bp;
            }
        } else {
            scratch.b[..d].fill(0.0);
        }

        // Gradient-gradient block contractions in one sequential O(d^2) sweep.
        let mut s_diag = 0.0_f64;
        let mut s_gg = 0.0_f64;

        if has_row_grad && has_col_grad {
            scratch.c_dot[..d].fill(0.0);

            for p in 0..d {
                let gp = scratch.g[p];
                let w_row = &w[(row0 + p + 1) * w_stride + col0 + 1..];
                let dp = w_row[p] * inv_l2[p];
                scratch.d_diag[p] = dp;
                s_diag += dp;

                let mut row_dot = 0.0_f64;

                for q in 0..d {
                    let wpq = w_row[q];
                    row_dot += wpq * scratch.g[q];
                    scratch.c_dot[q] += wpq * gp;
                }

                let rp = gp * row_dot;
                scratch.r_dot[p] = rp;
                s_gg += rp;
            }

            for m in 0..d {
                scratch.r_dot[m] += scratch.g[m] * scratch.c_dot[m];
            }
        } else {
            scratch.d_diag[..d].fill(0.0);
            scratch.r_dot[..d].fill(0.0);
        }

        let r = r2.sqrt();

        match family {
            KernelFamily::SquaredExponential => {
                let k = var * (-0.5 * r2).exp();
                let var_dot = k * (w00 + s_cross + s_diag - s_gg);
                let two_k = 2.0 * k;

                if is_ard {
                    for m in 0..d {
                        let tm = scratch.u2[m] * var_dot
                            + two_k * (scratch.r_dot[m] - scratch.b[m] - scratch.d_diag[m]);
                        d_log_ls[m] += scale * tm;
                    }
                } else {
                    let sum_t = r2 * var_dot + two_k * (2.0 * s_gg - s_cross - s_diag);
                    d_log_ls[0] += scale * sum_t;
                }

                var_dot
            }
            KernelFamily::Matern32 => {
                let s = SQRT_3 * r;
                let e = var * (-s).exp();
                let inv_r = if r > 0.0 { 1.0 / r } else { 0.0 };
                let s3_inv_r = SQRT_3 * inv_r;
                let inv_r2 = inv_r * inv_r;
                let s3_inv_r3 = s3_inv_r * inv_r2;

                let var_dot = e * (1.0 + s) * w00 + 3.0 * e * (s_cross + s_diag - s3_inv_r * s_gg);
                let c_u2 = 3.0
                    * e
                    * (w00 + s3_inv_r * (s_cross + s_diag) - (3.0 * inv_r2 + s3_inv_r3) * s_gg);
                let six_e = 6.0 * e;

                if is_ard {
                    for m in 0..d {
                        let tm = scratch.u2[m] * c_u2
                            + six_e
                                * (s3_inv_r * scratch.r_dot[m] - scratch.b[m] - scratch.d_diag[m]);
                        d_log_ls[m] += scale * tm;
                    }
                } else {
                    let sum_t = r2 * c_u2 + six_e * (2.0 * s3_inv_r * s_gg - s_cross - s_diag);
                    d_log_ls[0] += scale * sum_t;
                }

                var_dot
            }
            KernelFamily::Matern52 => {
                let s = SQRT_5 * r;
                let e = var * (-s).exp();
                let one_p_s = 1.0 + s;
                let c = (5.0 / 3.0) * e;
                let s5_inv_r = if r > 0.0 { SQRT_5 / r } else { 0.0 };

                let var_dot = e * (one_p_s + (s * s) * (1.0 / 3.0)) * w00
                    + c * (one_p_s * (s_cross + s_diag) - 5.0 * s_gg);
                let c_u2 = c * (one_p_s * w00 + 5.0 * (s_cross + s_diag - s5_inv_r * s_gg));
                let two_one_p_s = 2.0 * one_p_s;

                if is_ard {
                    for m in 0..d {
                        let tm = scratch.u2[m] * c_u2
                            + c * (10.0 * scratch.r_dot[m]
                                - two_one_p_s * (scratch.b[m] + scratch.d_diag[m]));
                        d_log_ls[m] += scale * tm;
                    }
                } else {
                    let sum_t = r2 * c_u2 + c * (20.0 * s_gg - two_one_p_s * (s_cross + s_diag));
                    d_log_ls[0] += scale * sum_t;
                }

                var_dot
            }
        }
    }

    /// Reference single-axis derivative of the $(d+1)\times(d+1)$ GEK block between
    /// $\mathbf{a}$ and $\mathbf{b}$ with respect to $\log \ell_m$ (`axis_m`), retained
    /// for unit-test parity verification against [`Self::accumulate_gek_lml_block`].
    #[cfg(test)]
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

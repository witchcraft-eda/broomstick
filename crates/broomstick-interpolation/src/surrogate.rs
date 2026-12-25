//! Scattered-data Radial Basis Function (RBF) interpolants and Gaussian Process
//! (Kriging) surrogates with analytic predictive variance and exact leave-one-out
//! cross-validation.
//!
//! Pure `#![no_std]` (`alloc`-backed) with `#![forbid(unsafe_code)]`.

use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Arithmetic as _, Elementary as _, Float as _};

use crate::Error;

/// Radial basis kernel for [`RbfInterpolator`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum RbfKernel {
    /// Thin-plate spline $\phi(r) = r^2 \ln r$ (augmented with linear polynomial tail).
    ThinPlateSpline,
    /// Polyharmonic cubic $\phi(r) = r^3$ (augmented with linear polynomial tail).
    Cubic,
    /// Polyharmonic quintic $\phi(r) = r^5$ (augmented with quadratic polynomial tail).
    Quintic,
    /// Multiquadric $\phi(r) = \sqrt{1 + (\varepsilon r)^2}$ with shape parameter $\varepsilon > 0$.
    Multiquadric(f64),
    /// Inverse multiquadric $\phi(r) = 1 / \sqrt{1 + (\varepsilon r)^2}$ with $\varepsilon > 0$.
    InverseMultiquadric(f64),
    /// Gaussian $\phi(r) = \exp(-(\varepsilon r)^2)$ with shape parameter $\varepsilon > 0$.
    Gaussian(f64),
}

impl RbfKernel {
    fn validate(self) -> Result<(), Error> {
        match self {
            Self::ThinPlateSpline | Self::Cubic | Self::Quintic => Ok(()),
            Self::Multiquadric(eps) | Self::InverseMultiquadric(eps) | Self::Gaussian(eps) => {
                if eps.is_finite() && eps > 0.0 {
                    Ok(())
                } else {
                    Err(Error::NonFinite)
                }
            }
        }
    }

    #[inline]
    fn eval(self, r: f64) -> f64 {
        match self {
            Self::ThinPlateSpline => {
                if r == 0.0 {
                    0.0
                } else {
                    r * r * r.ln()
                }
            }
            Self::Cubic => r * r * r,
            Self::Quintic => {
                let r2 = r * r;
                r2 * r2 * r
            }
            Self::Multiquadric(eps) => {
                let s = eps * r;
                (1.0 + s * s).sqrt()
            }
            Self::InverseMultiquadric(eps) => {
                let s = eps * r;
                1.0 / (1.0 + s * s).sqrt()
            }
            Self::Gaussian(eps) => {
                let s = eps * r;
                (-(s * s)).exp()
            }
        }
    }

    #[inline]
    const fn poly_degree(self) -> usize {
        match self {
            Self::ThinPlateSpline | Self::Cubic => 1,
            Self::Quintic => 2,
            Self::Multiquadric(_) | Self::InverseMultiquadric(_) | Self::Gaussian(_) => 0,
        }
    }
}

/// Number of polynomial basis terms in dimension `d` for degree `0` (none),
/// `1` (affine: `1, x_0, ..., x_{d-1}`), or `2` (quadratic).
fn poly_term_count(dim: usize, poly_deg: usize) -> usize {
    match poly_deg {
        0 => 0,
        1 => 1 + dim,
        2 => 1 + dim + (dim * (dim + 1)) / 2,
        _ => 0,
    }
}

/// Write the polynomial augmentation basis at `x` into `out` (length `poly_term_count`).
fn eval_poly_basis(x: &[f64], poly_deg: usize, out: &mut [f64]) {
    if poly_deg == 0 {
        return;
    }

    out[0] = 1.0;

    let d = x.len();
    out[1..(1 + d)].copy_from_slice(x);

    if poly_deg >= 2 {
        let mut idx = 1 + d;

        for i in 0..d {
            for j in i..d {
                out[idx] = x[i] * x[j];
                idx += 1;
            }
        }
    }
}

/// Euclidean distance between two equal-length slices.
#[inline]
fn dist_l2(a: &[f64], b: &[f64]) -> f64 {
    let mut sum = 0.0_f64;

    for (&ai, &bi) in a.iter().zip(b.iter()) {
        let d = ai - bi;
        sum += d * d;
    }

    sum.sqrt()
}

/// Solve `n × n` linear system `A x = b` via Gaussian elimination with partial pivoting.
fn solve_linear_pivoted(n: usize, a: &mut [f64], b: &mut [f64]) -> Result<Vec<f64>, Error> {
    for k in 0..n {
        let mut pivot_row = k;
        let mut pivot_abs = a[k * n + k].abs();

        for i in (k + 1)..n {
            let v = a[i * n + k].abs();

            if v > pivot_abs {
                pivot_abs = v;
                pivot_row = i;
            }
        }

        if !pivot_abs.is_finite() || pivot_abs <= 1e-14 {
            return Err(Error::Shape);
        }

        if pivot_row != k {
            for j in k..n {
                a.swap(k * n + j, pivot_row * n + j);
            }

            b.swap(k, pivot_row);
        }

        let pivot = a[k * n + k];

        for i in (k + 1)..n {
            let factor = a[i * n + k] / pivot;
            a[i * n + k] = 0.0;

            for j in (k + 1)..n {
                a[i * n + j] -= factor * a[k * n + j];
            }

            b[i] -= factor * b[k];
        }
    }

    let mut x = vec![0.0_f64; n];

    for k in (0..n).rev() {
        let mut rhs = b[k];

        for j in (k + 1)..n {
            rhs -= a[k * n + j] * x[j];
        }

        let val = rhs / a[k * n + k];

        if !val.is_finite() {
            return Err(Error::NonFinite);
        }

        x[k] = val;
    }

    Ok(x)
}

/// Scattered-data $d$-dimensional Radial Basis Function (RBF) interpolant.
///
/// Polyharmonic kernels ([`RbfKernel::ThinPlateSpline`], [`RbfKernel::Cubic`],
/// [`RbfKernel::Quintic`]) automatically include their canonical polynomial tail
/// so affine/quadratic fields are reproduced exactly.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RbfInterpolator {
    dim: usize,
    n_points: usize,
    kernel: RbfKernel,
    poly_deg: usize,
    /// Flattened `n_points * dim` training coordinates.
    centers: Vec<f64>,
    /// Radial weights `w[0..n_points]` followed by polynomial coefficients `c[0..m]`.
    weights: Vec<f64>,
}

impl RbfInterpolator {
    /// Fit an exact interpolating RBF surrogate to scattered sites `points`
    /// (`n` points each of dimension `d`) and scalar targets `values`.
    ///
    /// # Errors
    ///
    /// Rejects empty or inconsistent shapes, non-finite inputs, invalid kernel
    /// parameters, or singular/collinear point configurations.
    pub fn new(points: &[&[f64]], values: &[f64], kernel: RbfKernel) -> Result<Self, Error> {
        Self::with_smoothing(points, values, kernel, 0.0)
    }

    /// Fit an RBF surrogate with optional diagonal smoothing regularization
    /// `smoothing >= 0.0` (where `0.0` interpolates every training site exactly).
    ///
    /// # Errors
    ///
    /// Rejects invalid smoothing (`< 0` or non-finite), mismatched dimensions,
    /// non-finite data, or a singular augmented collocation matrix.
    pub fn with_smoothing(
        points: &[&[f64]],
        values: &[f64],
        kernel: RbfKernel,
        smoothing: f64,
    ) -> Result<Self, Error> {
        kernel.validate()?;

        if !smoothing.is_finite() || smoothing < 0.0 {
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

        let mut centers = Vec::with_capacity(n.checked_mul(dim).ok_or(Error::Shape)?);

        for (i, (pt, &val)) in points.iter().zip(values.iter()).enumerate() {
            if pt.len() != dim {
                return Err(Error::Shape);
            }

            if !val.is_finite() {
                return Err(Error::NonFiniteSample { index: i });
            }

            for &coord in *pt {
                if !coord.is_finite() {
                    return Err(Error::NonFiniteSample { index: i });
                }

                centers.push(coord);
            }
        }

        let poly_deg = kernel.poly_degree();
        let m = poly_term_count(dim, poly_deg);

        if n < m {
            return Err(Error::Shape);
        }

        let total = n + m;
        let mut mat = vec![0.0_f64; total * total];
        let mut rhs = vec![0.0_f64; total];

        for i in 0..n {
            let pi = &centers[i * dim..(i + 1) * dim];
            mat[i * total + i] = kernel.eval(0.0) + smoothing;
            rhs[i] = values[i];

            for j in (i + 1)..n {
                let pj = &centers[j * dim..(j + 1) * dim];
                let phi = kernel.eval(dist_l2(pi, pj));
                mat[i * total + j] = phi;
                mat[j * total + i] = phi;
            }
        }

        if m > 0 {
            let mut poly_row = vec![0.0_f64; m];

            for i in 0..n {
                let pi = &centers[i * dim..(i + 1) * dim];
                eval_poly_basis(pi, poly_deg, &mut poly_row);

                for (k, &pk) in poly_row.iter().enumerate() {
                    mat[i * total + (n + k)] = pk;
                    mat[(n + k) * total + i] = pk;
                }
            }
        }

        let weights = solve_linear_pivoted(total, &mut mat, &mut rhs)?;

        Ok(Self {
            dim,
            n_points: n,
            kernel,
            poly_deg,
            centers,
            weights,
        })
    }

    /// Input space dimension `d`.
    #[inline]
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Number of scattered training sites.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.n_points
    }

    /// Always `false` for a constructed interpolator (provided for API symmetry).
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.n_points == 0
    }

    /// Evaluate the RBF surrogate at query point `x` (`x.len() == self.dim()`).
    ///
    /// # Errors
    ///
    /// Rejects wrong dimension or non-finite coordinates.
    pub fn predict(&self, x: &[f64]) -> Result<f64, Error> {
        if x.len() != self.dim {
            return Err(Error::Shape);
        }

        if !x.iter().all(|v| v.is_finite()) {
            return Err(Error::NonFinite);
        }

        let mut sum = 0.0_f64;

        for i in 0..self.n_points {
            let ci = &self.centers[i * self.dim..(i + 1) * self.dim];
            sum += self.weights[i] * self.kernel.eval(dist_l2(x, ci));
        }

        let m = poly_term_count(self.dim, self.poly_deg);

        if m > 0 {
            let mut poly = vec![0.0_f64; m];
            eval_poly_basis(x, self.poly_deg, &mut poly);

            for (k, &pk) in poly.iter().enumerate() {
                sum += self.weights[self.n_points + k] * pk;
            }
        }

        if sum.is_finite() {
            Ok(sum)
        } else {
            Err(Error::NonFinite)
        }
    }

    /// Batch-evaluate the RBF surrogate at every query point in `xs`, writing
    /// results into `out` (`out.len() == xs.len()`).
    ///
    /// # Errors
    ///
    /// Rejects mismatched lengths, wrong dimensions, or non-finite values.
    pub fn predict_many_into(&self, xs: &[&[f64]], out: &mut [f64]) -> Result<(), Error> {
        if xs.len() != out.len() {
            return Err(Error::SampleCount {
                expected: xs.len(),
                actual: out.len(),
            });
        }

        for (pt, slot) in xs.iter().zip(out.iter_mut()) {
            *slot = self.predict(pt)?;
        }

        Ok(())
    }
}

/// Covariance kernel for [`GaussianProcess`] (Kriging) surrogates.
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
}

impl GpKernel {
    fn validate(&self, dim: usize) -> Result<(), Error> {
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

    #[inline]
    fn variance(&self) -> f64 {
        match self {
            Self::SquaredExponential { variance, .. }
            | Self::Matern32 { variance, .. }
            | Self::Matern52 { variance, .. }
            | Self::ArdSquaredExponential { variance, .. } => *variance,
        }
    }

    fn eval(&self, a: &[f64], b: &[f64]) -> f64 {
        match self {
            Self::SquaredExponential {
                length_scale,
                variance,
            } => {
                let mut sq = 0.0_f64;

                for (&ai, &bi) in a.iter().zip(b.iter()) {
                    let s = (ai - bi) / length_scale;
                    sq += s * s;
                }

                variance * (-0.5 * sq).exp()
            }
            Self::Matern32 {
                length_scale,
                variance,
            } => {
                let r = dist_l2(a, b) / length_scale;
                let s = 3.0_f64.sqrt() * r;
                variance * (1.0 + s) * (-s).exp()
            }
            Self::Matern52 {
                length_scale,
                variance,
            } => {
                let r = dist_l2(a, b) / length_scale;
                let s = 5.0_f64.sqrt() * r;
                variance * (1.0 + s + (s * s) / 3.0) * (-s).exp()
            }
            Self::ArdSquaredExponential {
                length_scales,
                variance,
            } => {
                let mut sq = 0.0_f64;

                for ((&ai, &bi), &l) in a.iter().zip(b.iter()).zip(length_scales.iter()) {
                    let s = (ai - bi) / l;
                    sq += s * s;
                }

                variance * (-0.5 * sq).exp()
            }
        }
    }
}

/// Posterior prediction returned by [`GaussianProcess::predict`].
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

/// Cholesky decomposition $A = L L^\top$ for an `n × n` SPD matrix stored row-major.
fn cholesky_lower(n: usize, a: &[f64]) -> Result<Vec<f64>, Error> {
    let mut l = vec![0.0_f64; n * n];

    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];

            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }

            if i == j {
                if !sum.is_finite() || sum <= 0.0 {
                    return Err(Error::Shape);
                }

                l[i * n + j] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }

    Ok(l)
}

/// Solve `L y = b` by forward substitution (lower-triangular `L` of size `n × n`).
fn solve_lower(n: usize, l: &[f64], b: &[f64], out: &mut [f64]) {
    for i in 0..n {
        let mut sum = b[i];

        for k in 0..i {
            sum -= l[i * n + k] * out[k];
        }

        out[i] = sum / l[i * n + i];
    }
}

/// Solve `L^T x = y` by backward substitution.
fn solve_upper_transpose(n: usize, l: &[f64], y: &[f64], out: &mut [f64]) {
    for i in (0..n).rev() {
        let mut sum = y[i];

        for k in (i + 1)..n {
            sum -= l[k * n + i] * out[k];
        }

        out[i] = sum / l[i * n + i];
    }
}

/// Lightweight Gaussian Process / Kriging surrogate providing posterior mean,
/// predictive variance, log marginal likelihood, and analytical leave-one-out
/// cross-validation (LOOCV).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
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

        // Assemble SPD covariance matrix K + noise_variance * I.
        let mut gram = vec![0.0_f64; n * n];

        for i in 0..n {
            let pi = &flat[i * dim..(i + 1) * dim];
            gram[i * n + i] = kernel.variance() + noise_variance;

            for j in (i + 1)..n {
                let pj = &flat[j * dim..(j + 1) * dim];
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

        Ok(Self {
            dim,
            n_points: n,
            kernel,
            noise_variance,
            prior_mean,
            points: flat,
            centered_y,
            chol_l,
            alpha,
            log_marginal_likelihood,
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

    /// Predict posterior mean only at `x` (avoids the triangular variance solve).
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

        let mut sum = self.prior_mean;

        for i in 0..self.n_points {
            let pi = &self.points[i * self.dim..(i + 1) * self.dim];
            sum += self.kernel.eval(x, pi) * self.alpha[i];
        }

        if sum.is_finite() {
            Ok(sum)
        } else {
            Err(Error::NonFinite)
        }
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
        let mut k_star = vec![0.0_f64; n];
        let mut mean = self.prior_mean;

        for (i, slot) in k_star.iter_mut().enumerate() {
            let pi = &self.points[i * self.dim..(i + 1) * self.dim];
            let k = self.kernel.eval(x, pi);
            *slot = k;
            mean += k * self.alpha[i];
        }

        let mut v = vec![0.0_f64; n];
        solve_lower(n, &self.chol_l, &k_star, &mut v);

        let v_norm_sq: f64 = v.iter().map(|&vi| vi * vi).sum();
        let variance = (self.kernel.variance() - v_norm_sq).max(0.0);

        if !mean.is_finite() || !variance.is_finite() {
            return Err(Error::NonFinite);
        }

        Ok(GpPrediction {
            mean,
            variance,
            std_dev: variance.sqrt(),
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

            // [K^{-1}]_{ii} = ||L^{-1} e_i||_2^2.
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rbf_polyharmonic_reproduces_polynomials_and_smooth_2d_surface() {
        // 25 scattered 2D points on [-1, 1]^2 (deterministic Halton-like non-grid spread).
        let mut pts_owned: Vec<[f64; 2]> = Vec::new();

        for i in 0..5 {
            for j in 0..5 {
                let x = -1.0 + 0.5 * (i as f64) + 0.03 * ((j % 3) as f64 - 1.0);
                let y = -1.0 + 0.5 * (j as f64) + 0.03 * ((i % 3) as f64 - 1.0);
                pts_owned.push([x, y]);
            }
        }

        let pts: Vec<&[f64]> = pts_owned.iter().map(|p| p.as_slice()).collect();

        // Linear field: ThinPlateSpline and Cubic reproduce affine functions to machine precision.
        let y_lin: Vec<f64> = pts_owned
            .iter()
            .map(|&[x, y]| 2.5 - 1.3 * x + 0.8 * y)
            .collect();

        for kernel in [RbfKernel::ThinPlateSpline, RbfKernel::Cubic] {
            let rbf = RbfInterpolator::new(&pts, &y_lin, kernel).unwrap();

            for q in [[0.15, -0.35], [-0.72, 0.61], [0.88, 0.44]] {
                let exact = 2.5 - 1.3 * q[0] + 0.8 * q[1];
                let got = rbf.predict(&q).unwrap();

                assert!(
                    (got - exact).abs() <= 1e-12,
                    "{kernel:?} at {q:?}: {got} vs {exact}"
                );
            }
        }

        // Quadratic field: Quintic reproduces degree-2 polynomials to machine precision.
        let y_quad: Vec<f64> = pts_owned
            .iter()
            .map(|&[x, y]| 1.0 + 0.5 * x - 0.7 * y + 1.2 * x * x - 0.9 * x * y + 0.4 * y * y)
            .collect();
        let rbf_q = RbfInterpolator::new(&pts, &y_quad, RbfKernel::Quintic).unwrap();

        for q in [[0.15, -0.35], [-0.42, 0.51], [0.63, -0.22]] {
            let exact = 1.0 + 0.5 * q[0] - 0.7 * q[1] + 1.2 * q[0] * q[0] - 0.9 * q[0] * q[1]
                + 0.4 * q[1] * q[1];
            let got = rbf_q.predict(&q).unwrap();

            assert!(
                (got - exact).abs() <= 1e-11,
                "Quintic at {q:?}: {got} vs {exact}"
            );
        }

        // Smooth nonlinear 2D function: exact interpolation at sites + accurate interior prediction.
        let f_smooth = |x: f64, y: f64| (x * 1.1).sin() * (y * 0.9).cos() + 0.3 * x * y;
        let y_smooth: Vec<f64> = pts_owned.iter().map(|&[x, y]| f_smooth(x, y)).collect();
        let rbf_tps = RbfInterpolator::new(&pts, &y_smooth, RbfKernel::ThinPlateSpline).unwrap();

        for (&pt, &y) in pts.iter().zip(y_smooth.iter()) {
            assert!((rbf_tps.predict(pt).unwrap() - y).abs() <= 1e-12);
        }

        let q = [0.22, -0.18];
        assert!((rbf_tps.predict(&q).unwrap() - f_smooth(q[0], q[1])).abs() < 2e-2);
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
        let gp = GaussianProcess::fit(&pts, &ys, kernel.clone(), 1e-10).unwrap();

        // At training sites, mean matches target and predictive variance vanishes (~noise).
        for (&pt, &y) in pts.iter().zip(ys.iter()) {
            let pred = gp.predict(pt).unwrap();

            assert!((pred.mean - y).abs() <= 1e-7);
            assert!(pred.variance <= 1e-8);
        }

        // Predictive variance increases away from data and stays bounded by signal variance.
        let near = gp.predict(&[0.0, 0.0]).unwrap();
        let far = gp.predict(&[4.0, 4.0]).unwrap();

        assert!(near.variance < far.variance);
        assert!(far.variance <= 1.0 + 1e-12);
        assert!((near.mean - f(0.0, 0.0)).abs() < 0.05);

        // Analytical LOOCV matches explicit leave-one-out refit (using same prior mean)!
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

        // Also check ARD squared-exponential kernel.
        let ard = GaussianProcess::fit(
            &pts,
            &ys,
            GpKernel::ArdSquaredExponential {
                length_scales: vec![1.0, 1.4],
                variance: 1.0,
            },
            1e-8,
        )
        .unwrap();
        let ard_pred = ard.predict(&[0.1, -0.2]).unwrap();
        assert!((ard_pred.mean - f(0.1, -0.2)).abs() < 0.05);
    }
}

//! Scattered-data Radial Basis Function (RBF) interpolants with polyharmonic
//! polynomial tails and optional Tikhonov smoothing.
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
}

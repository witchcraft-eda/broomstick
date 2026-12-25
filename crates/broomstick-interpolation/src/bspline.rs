//! Parametric B-spline curves, tensor-product B-spline surfaces, and rational
//! NURBS curves with Cox–de Boor evaluation, analytic derivatives, Boehm knot
//! insertion, and Householder QR least-squares spline fitting.
//!
//! All algorithms are `#![no_std]` (`alloc`-backed) and `#![forbid(unsafe_code)]`.

use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Arithmetic as _, Elementary as _, Float as _};

use crate::Error;

/// Locate knot span index `span` (`degree <= span < num_ctrl`) such that
/// `knots[span] <= u < knots[span + 1]`, mapping the exact right endpoint
/// `u == knots[num_ctrl]` to `num_ctrl - 1` (Piegl & Tiller Algorithm A2.1).
fn find_span(num_ctrl: usize, degree: usize, u: f64, knots: &[f64]) -> usize {
    let n = num_ctrl - 1;

    if u >= knots[n + 1] {
        // Handle repeated trailing interior knots cleanly if any precede n + 1.
        let mut s = n;
        while s > degree && knots[s] >= knots[n + 1] {
            s -= 1;
        }
        return s;
    }

    if u <= knots[degree] {
        let mut s = degree;
        while s < n && knots[s + 1] <= knots[degree] {
            s += 1;
        }
        return s;
    }

    let mut low = degree;
    let mut high = n + 1;
    let mut mid = low + (high - low) / 2;

    while u < knots[mid] || u >= knots[mid + 1] {
        if u < knots[mid] {
            high = mid;
        } else {
            low = mid;
        }

        mid = low + (high - low) / 2;
    }

    mid
}

/// Evaluate all `degree + 1` non-vanishing B-spline basis functions
/// $N_{\text{span}-p, p}(u), \dots, N_{\text{span}, p}(u)$ via Cox–de Boor
/// recurrence (Piegl & Tiller Algorithm A2.2).
fn basis_funs(span: usize, u: f64, degree: usize, knots: &[f64]) -> Vec<f64> {
    let mut n_vals = vec![0.0_f64; degree + 1];
    let mut left = vec![0.0_f64; degree + 1];
    let mut right = vec![0.0_f64; degree + 1];

    n_vals[0] = 1.0;

    for j in 1..=degree {
        left[j] = u - knots[span + 1 - j];
        right[j] = knots[span + j] - u;

        let mut saved = 0.0_f64;

        for r in 0..j {
            let denom = right[r + 1] + left[j - r];
            let temp = if denom == 0.0 { 0.0 } else { n_vals[r] / denom };

            n_vals[r] = saved + right[r + 1] * temp;
            saved = left[j - r] * temp;
        }

        n_vals[j] = saved;
    }

    n_vals
}

/// Evaluate B-spline basis functions and their derivatives up to `order`
/// (Piegl & Tiller Algorithm A2.3). Returns `ders[k][j] = d^k/du^k N_{span - p + j, p}(u)`
/// for `0 <= k <= order` and `0 <= j <= degree`.
fn ders_basis_funs(
    span: usize,
    u: f64,
    degree: usize,
    order: usize,
    knots: &[f64],
) -> Vec<Vec<f64>> {
    let k_max = order.min(degree);
    let p1 = degree + 1;

    let mut ndu = vec![vec![0.0_f64; p1]; p1];
    let mut left = vec![0.0_f64; p1];
    let mut right = vec![0.0_f64; p1];

    ndu[0][0] = 1.0;

    for j in 1..=degree {
        left[j] = u - knots[span + 1 - j];
        right[j] = knots[span + j] - u;

        let mut saved = 0.0_f64;

        for r in 0..j {
            ndu[j][r] = right[r + 1] + left[j - r];
            let denom = ndu[j][r];
            let temp = if denom == 0.0 {
                0.0
            } else {
                ndu[r][j - 1] / denom
            };

            ndu[r][j] = saved + right[r + 1] * temp;
            saved = left[j - r] * temp;
        }

        ndu[j][j] = saved;
    }

    let mut ders = vec![vec![0.0_f64; p1]; order + 1];

    for j in 0..=degree {
        ders[0][j] = ndu[j][degree];
    }

    let mut a = [vec![0.0_f64; p1], vec![0.0_f64; p1]];

    for r in 0..=degree {
        let mut s1 = 0_usize;
        let mut s2 = 1_usize;
        a[0][0] = 1.0;

        for k in 1..=k_max {
            let mut d = 0.0_f64;
            let rk = r as isize - k as isize;
            let pk = (degree - k) as isize;

            if r >= k {
                let denom = ndu[(pk + 1) as usize][rk as usize];
                a[s2][0] = if denom == 0.0 { 0.0 } else { a[s1][0] / denom };
                d = a[s2][0] * ndu[rk as usize][pk as usize];
            }

            let j1 = if rk >= -1 { 1_usize } else { (-rk) as usize };
            let j2 = if (r as isize - 1) <= pk {
                k - 1
            } else {
                degree - r
            };

            for j in j1..=j2 {
                let idx = (rk + j as isize) as usize;
                let denom = ndu[(pk + 1) as usize][idx];
                a[s2][j] = if denom == 0.0 {
                    0.0
                } else {
                    (a[s1][j] - a[s1][j - 1]) / denom
                };
                d += a[s2][j] * ndu[idx][pk as usize];
            }

            if r <= (pk as usize) {
                let denom = ndu[(pk + 1) as usize][r];
                a[s2][k] = if denom == 0.0 {
                    0.0
                } else {
                    -a[s1][k - 1] / denom
                };
                d += a[s2][k] * ndu[r][pk as usize];
            }

            ders[k][r] = d;
            core::mem::swap(&mut s1, &mut s2);
        }
    }

    // Multiply through by the descending factorial factors p! / (p - k)!.
    let mut factor = degree as f64;

    for (k, row) in ders.iter_mut().enumerate().take(k_max + 1).skip(1) {
        for slot in row {
            *slot *= factor;
        }

        factor *= (degree - k) as f64;
    }

    ders
}

/// Validate a B-spline knot vector for `num_ctrl` control points and `degree`.
fn validate_knots(axis: usize, degree: usize, knots: &[f64], num_ctrl: usize) -> Result<(), Error> {
    if num_ctrl < degree + 1 {
        return Err(Error::Shape);
    }

    if knots.len() != num_ctrl + degree + 1 {
        return Err(Error::Shape);
    }

    for (i, &t) in knots.iter().enumerate() {
        if !t.is_finite() {
            return Err(Error::NonFiniteKnot { axis, index: i });
        }

        if i > 0 && t < knots[i - 1] {
            return Err(Error::NonIncreasing { axis, index: i });
        }
    }

    let u_min = knots[degree];
    let u_max = knots[num_ctrl];

    if u_min >= u_max || !(u_max - u_min).is_finite() {
        return Err(Error::AxisTooWide { axis });
    }

    Ok(())
}

/// Solve an overdetermined linear least-squares system $\min_c \|A c - b\|_2$
/// (`m` rows × `n` cols, `m >= n`) via in-place Householder QR decomposition.
fn solve_least_squares_qr(
    m: usize,
    n: usize,
    a: &mut [f64],
    b: &mut [f64],
) -> Result<Vec<f64>, Error> {
    if m < n || a.len() != m * n || b.len() != m {
        return Err(Error::Shape);
    }

    for k in 0..n {
        let mut norm_sq = 0.0_f64;

        for i in k..m {
            let v = a[i * n + k];
            norm_sq += v * v;
        }

        let norm = norm_sq.sqrt();

        if !norm.is_finite() || norm <= 1e-14 {
            return Err(Error::Shape);
        }

        let x0 = a[k * n + k];
        let alpha = if x0 >= 0.0 { -norm } else { norm };
        let v0 = x0 - alpha;

        // Normalize Householder vector v (with v[k] = 1 implicitly, stored in a[i*n + k] for i > k).
        let mut beta_denom = 1.0_f64;

        for i in (k + 1)..m {
            let vi = a[i * n + k] / v0;
            a[i * n + k] = vi;
            beta_denom += vi * vi;
        }

        let beta = 2.0 / beta_denom;
        a[k * n + k] = alpha;

        // Apply reflector to trailing columns j = k+1..n.
        for j in (k + 1)..n {
            let mut dot = a[k * n + j];

            for i in (k + 1)..m {
                dot += a[i * n + k] * a[i * n + j];
            }

            let scale = beta * dot;
            a[k * n + j] -= scale;

            for i in (k + 1)..m {
                a[i * n + j] -= scale * a[i * n + k];
            }
        }

        // Apply reflector to right-hand side b.
        let mut dot_b = b[k];

        for i in (k + 1)..m {
            dot_b += a[i * n + k] * b[i];
        }

        let scale_b = beta * dot_b;
        b[k] -= scale_b;

        for i in (k + 1)..m {
            b[i] -= scale_b * a[i * n + k];
        }
    }

    // Back-substitution on upper triangular R.
    let mut x = vec![0.0_f64; n];

    for k in (0..n).rev() {
        let diag = a[k * n + k];

        if !diag.is_finite() || diag.abs() <= 1e-14 {
            return Err(Error::Shape);
        }

        let mut rhs = b[k];

        for j in (k + 1)..n {
            rhs -= a[k * n + j] * x[j];
        }

        let val = rhs / diag;

        if !val.is_finite() {
            return Err(Error::NonFinite);
        }

        x[k] = val;
    }

    Ok(x)
}

/// Scalar univariate B-spline curve $C(u) = \sum_{i=0}^{n-1} N_{i,p}(u) c_i$.
///
/// Supports arbitrary non-decreasing knot vectors (clamped, open, or general),
/// Cox–de Boor evaluation, analytic derivatives of any order, Boehm knot
/// insertion, and Householder QR least-squares fitting.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BSplineCurve {
    degree: usize,
    knots: Vec<f64>,
    control_points: Vec<f64>,
}

impl BSplineCurve {
    /// Construct a B-spline curve from degree `p`, non-decreasing knot vector
    /// of length `control_points.len() + p + 1`, and control points.
    ///
    /// # Errors
    ///
    /// Rejects non-finite knots or control points, decreasing knots, mismatched
    /// lengths, or a degenerate parameter domain.
    pub fn new(degree: usize, knots: Vec<f64>, control_points: Vec<f64>) -> Result<Self, Error> {
        validate_knots(0, degree, &knots, control_points.len())?;

        for (index, &c) in control_points.iter().enumerate() {
            if !c.is_finite() {
                return Err(Error::NonFiniteSample { index });
            }
        }

        Ok(Self {
            degree,
            knots,
            control_points,
        })
    }

    /// Construct an open clamped B-spline with uniform interior knots over `[a, b]`.
    ///
    /// # Errors
    ///
    /// Rejects invalid bounds (`!(a < b)`), too few control points (`< degree + 1`),
    /// or non-finite control points.
    pub fn clamped_uniform(
        degree: usize,
        control_points: Vec<f64>,
        domain: (f64, f64),
    ) -> Result<Self, Error> {
        let (a, b) = domain;

        if !a.is_finite() || !b.is_finite() || a >= b || !(b - a).is_finite() {
            return Err(Error::AxisTooWide { axis: 0 });
        }

        let n = control_points.len();

        if n < degree + 1 {
            return Err(Error::Shape);
        }

        let m = n + degree + 1;
        let interior = n - degree - 1;
        let mut knots = Vec::with_capacity(m);

        for _ in 0..=degree {
            knots.push(a);
        }

        for k in 1..=interior {
            let frac = (k as f64) / ((interior + 1) as f64);
            knots.push(a + frac * (b - a));
        }

        for _ in 0..=degree {
            knots.push(b);
        }

        Self::new(degree, knots, control_points)
    }

    /// Fit a clamped B-spline of degree `degree` with the given sorted interior
    /// knots to scattered 1D data `(x, y)` in the least-squares sense using
    /// Householder QR factorization.
    ///
    /// The domain is `[min(x), max(x)]` and every interior knot must lie strictly
    /// inside `(min(x), max(x))` in non-decreasing order (with multiplicity at
    /// most `degree`). Requires `x.len() == y.len() >= interior_knots.len() + degree + 1`.
    ///
    /// # Errors
    ///
    /// Rejects mismatched or underdetermined data, non-finite inputs, invalid
    /// interior knots, or a rank-deficient collocation matrix.
    pub fn fit_least_squares(
        x: &[f64],
        y: &[f64],
        degree: usize,
        interior_knots: &[f64],
    ) -> Result<Self, Error> {
        if x.len() != y.len() {
            return Err(Error::SampleCount {
                expected: x.len(),
                actual: y.len(),
            });
        }

        let num_ctrl = interior_knots.len() + degree + 1;

        if x.len() < num_ctrl {
            return Err(Error::Shape);
        }

        let mut x_min = f64::INFINITY;
        let mut x_max = f64::NEG_INFINITY;

        for (i, (&xi, &yi)) in x.iter().zip(y.iter()).enumerate() {
            if !xi.is_finite() {
                return Err(Error::NonFiniteKnot { axis: 0, index: i });
            }

            if !yi.is_finite() {
                return Err(Error::NonFiniteSample { index: i });
            }

            if xi < x_min {
                x_min = xi;
            }

            if xi > x_max {
                x_max = xi;
            }
        }

        if x_min >= x_max || !(x_max - x_min).is_finite() {
            return Err(Error::AxisTooWide { axis: 0 });
        }

        let mut knots = Vec::with_capacity(num_ctrl + degree + 1);

        for _ in 0..=degree {
            knots.push(x_min);
        }

        for (i, &t) in interior_knots.iter().enumerate() {
            if !t.is_finite() {
                return Err(Error::NonFiniteKnot { axis: 0, index: i });
            }

            if t <= x_min || t >= x_max {
                return Err(Error::Outside);
            }

            if i > 0 && t < interior_knots[i - 1] {
                return Err(Error::NonIncreasing { axis: 0, index: i });
            }

            knots.push(t);
        }

        for _ in 0..=degree {
            knots.push(x_max);
        }

        // Assemble m × num_ctrl collocation matrix B_{r, j} = N_{j, p}(x_r).
        let m = x.len();
        let mut mat = vec![0.0_f64; m * num_ctrl];
        let mut rhs = y.to_vec();

        for (r, &xr) in x.iter().enumerate() {
            let span = find_span(num_ctrl, degree, xr, &knots);
            let basis = basis_funs(span, xr, degree, &knots);
            let base = span - degree;

            for (j, &b_val) in basis.iter().enumerate() {
                mat[r * num_ctrl + base + j] = b_val;
            }
        }

        let control_points = solve_least_squares_qr(m, num_ctrl, &mut mat, &mut rhs)?;

        Self::new(degree, knots, control_points)
    }

    /// Polynomial degree `p`.
    #[inline]
    #[must_use]
    pub const fn degree(&self) -> usize {
        self.degree
    }

    /// Knot vector of length `control_points.len() + degree + 1`.
    #[inline]
    #[must_use]
    pub fn knots(&self) -> &[f64] {
        &self.knots
    }

    /// Control point coefficients.
    #[inline]
    #[must_use]
    pub fn control_points(&self) -> &[f64] {
        &self.control_points
    }

    /// Active parameter domain `[knots[degree], knots[control_points.len()]]`.
    #[inline]
    #[must_use]
    pub fn domain(&self) -> (f64, f64) {
        (
            self.knots[self.degree],
            self.knots[self.control_points.len()],
        )
    }

    /// Evaluate the `degree + 1` non-vanishing Cox–de Boor basis functions at `u`,
    /// returning `(first_control_index, weights)`.
    ///
    /// # Errors
    ///
    /// Rejects non-finite `u` or `u` outside [`Self::domain`].
    pub fn basis_at(&self, u: f64) -> Result<(usize, Vec<f64>), Error> {
        let (u_min, u_max) = self.domain();

        if !u.is_finite() {
            return Err(Error::NonFinite);
        }

        if u < u_min || u > u_max {
            return Err(Error::Outside);
        }

        let span = find_span(self.control_points.len(), self.degree, u, &self.knots);
        let weights = basis_funs(span, u, self.degree, &self.knots);

        Ok((span - self.degree, weights))
    }

    /// Evaluate the B-spline curve $C(u)$.
    ///
    /// # Errors
    ///
    /// Rejects non-finite `u` or `u` outside [`Self::domain`].
    pub fn sample(&self, u: f64) -> Result<f64, Error> {
        let (base, weights) = self.basis_at(u)?;
        let mut sum = 0.0_f64;

        for (j, &w) in weights.iter().enumerate() {
            sum += w * self.control_points[base + j];
        }

        if sum.is_finite() {
            Ok(sum)
        } else {
            Err(Error::NonFinite)
        }
    }

    /// Evaluate the first derivative $C'(u)$.
    ///
    /// # Errors
    ///
    /// Rejects non-finite `u` or `u` outside [`Self::domain`].
    pub fn derivative(&self, u: f64) -> Result<f64, Error> {
        let ds = self.derivatives(u, 1)?;
        Ok(ds[1])
    }

    /// Evaluate `[C(u), C'(u), ..., C^(max_order)(u)]` analytically using
    /// Cox–de Boor basis derivatives. Derivatives of order `> degree` are zero.
    ///
    /// # Errors
    ///
    /// Rejects non-finite `u` or `u` outside [`Self::domain`].
    pub fn derivatives(&self, u: f64, max_order: usize) -> Result<Vec<f64>, Error> {
        let (u_min, u_max) = self.domain();

        if !u.is_finite() {
            return Err(Error::NonFinite);
        }

        if u < u_min || u > u_max {
            return Err(Error::Outside);
        }

        let span = find_span(self.control_points.len(), self.degree, u, &self.knots);
        let ders = ders_basis_funs(span, u, self.degree, max_order, &self.knots);
        let base = span - self.degree;
        let mut out = vec![0.0_f64; max_order + 1];

        for (k, slot) in out
            .iter_mut()
            .enumerate()
            .take(max_order.min(self.degree) + 1)
        {
            let mut sum = 0.0_f64;

            for (j, &d) in ders[k].iter().enumerate() {
                sum += d * self.control_points[base + j];
            }

            if !sum.is_finite() {
                return Err(Error::NonFinite);
            }

            *slot = sum;
        }

        Ok(out)
    }

    /// Insert a single knot at `u` via Boehm's algorithm, returning a curve
    /// that evaluates to the exact same function everywhere on [`Self::domain`].
    ///
    /// # Errors
    ///
    /// Rejects non-finite `u` or `u` outside [`Self::domain`].
    pub fn insert_knot(&self, u: f64) -> Result<Self, Error> {
        let (u_min, u_max) = self.domain();

        if !u.is_finite() {
            return Err(Error::NonFinite);
        }

        if u < u_min || u > u_max {
            return Err(Error::Outside);
        }

        let p = self.degree;
        let n = self.control_points.len();
        let k = find_span(n, p, u, &self.knots);

        let mut new_knots = Vec::with_capacity(self.knots.len() + 1);
        new_knots.extend_from_slice(&self.knots[..=k]);
        new_knots.push(u);
        new_knots.extend_from_slice(&self.knots[(k + 1)..]);

        let mut new_ctrl = vec![0.0_f64; n + 1];

        for (i, slot) in new_ctrl.iter_mut().enumerate() {
            if i <= k - p {
                *slot = self.control_points[i];
            } else if i > k {
                *slot = self.control_points[i - 1];
            } else {
                let denom = self.knots[i + p] - self.knots[i];
                let alpha = if denom == 0.0 {
                    0.0
                } else {
                    (u - self.knots[i]) / denom
                };

                *slot = alpha * self.control_points[i] + (1.0 - alpha) * self.control_points[i - 1];
            }
        }

        Self::new(p, new_knots, new_ctrl)
    }
}

/// Tensor-product B-spline surface
/// $S(u, v) = \sum_{i=0}^{n_u-1} \sum_{j=0}^{n_v-1} N_{i,p}(u) N_{j,q}(v) P_{i,j}$.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BSplineSurface {
    degree_u: usize,
    degree_v: usize,
    knots_u: Vec<f64>,
    knots_v: Vec<f64>,
    nu: usize,
    nv: usize,
    control_points: Vec<f64>,
}

impl BSplineSurface {
    /// Construct a tensor-product B-spline surface from degrees `(degree_u, degree_v)`,
    /// knot vectors `(knots_u, knots_v)`, and row-major control grid of length
    /// `nu * nv` where `nu = knots_u.len() - degree_u - 1` and `nv = knots_v.len() - degree_v - 1`.
    ///
    /// # Errors
    ///
    /// Rejects invalid knot vectors, mismatched control point counts, or non-finite values.
    pub fn new(
        degree_u: usize,
        degree_v: usize,
        knots_u: Vec<f64>,
        knots_v: Vec<f64>,
        control_points: Vec<f64>,
    ) -> Result<Self, Error> {
        let nu = knots_u
            .len()
            .checked_sub(degree_u + 1)
            .ok_or(Error::Shape)?;
        let nv = knots_v
            .len()
            .checked_sub(degree_v + 1)
            .ok_or(Error::Shape)?;

        validate_knots(0, degree_u, &knots_u, nu)?;
        validate_knots(1, degree_v, &knots_v, nv)?;

        let expected = nu.checked_mul(nv).ok_or(Error::Shape)?;

        if control_points.len() != expected {
            return Err(Error::SampleCount {
                expected,
                actual: control_points.len(),
            });
        }

        for (index, &c) in control_points.iter().enumerate() {
            if !c.is_finite() {
                return Err(Error::NonFiniteSample { index });
            }
        }

        Ok(Self {
            degree_u,
            degree_v,
            knots_u,
            knots_v,
            nu,
            nv,
            control_points,
        })
    }

    /// Active parameter domain `((u_min, u_max), (v_min, v_max))`.
    #[inline]
    #[must_use]
    pub fn domain(&self) -> ((f64, f64), (f64, f64)) {
        (
            (self.knots_u[self.degree_u], self.knots_u[self.nu]),
            (self.knots_v[self.degree_v], self.knots_v[self.nv]),
        )
    }

    /// Evaluate the surface value $S(u, v)$.
    ///
    /// # Errors
    ///
    /// Rejects non-finite coordinates or `(u, v)` outside [`Self::domain`].
    pub fn sample(&self, u: f64, v: f64) -> Result<f64, Error> {
        let ((u_min, u_max), (v_min, v_max)) = self.domain();

        if !u.is_finite() || !v.is_finite() {
            return Err(Error::NonFinite);
        }

        if u < u_min || u > u_max || v < v_min || v > v_max {
            return Err(Error::Outside);
        }

        let span_u = find_span(self.nu, self.degree_u, u, &self.knots_u);
        let span_v = find_span(self.nv, self.degree_v, v, &self.knots_v);
        let bu = basis_funs(span_u, u, self.degree_u, &self.knots_u);
        let bv = basis_funs(span_v, v, self.degree_v, &self.knots_v);

        let base_u = span_u - self.degree_u;
        let base_v = span_v - self.degree_v;
        let mut total = 0.0_f64;

        for (iu, &wu) in bu.iter().enumerate() {
            let row = (base_u + iu) * self.nv;
            let mut row_sum = 0.0_f64;

            for (iv, &wv) in bv.iter().enumerate() {
                row_sum += wv * self.control_points[row + base_v + iv];
            }

            total += wu * row_sum;
        }

        if total.is_finite() {
            Ok(total)
        } else {
            Err(Error::NonFinite)
        }
    }

    /// Evaluate `(S(u, v), [∂S/∂u, ∂S/∂v])` analytically in one pass.
    ///
    /// # Errors
    ///
    /// Rejects non-finite coordinates or `(u, v)` outside [`Self::domain`].
    pub fn sample_with_gradient(&self, u: f64, v: f64) -> Result<(f64, [f64; 2]), Error> {
        let ((u_min, u_max), (v_min, v_max)) = self.domain();

        if !u.is_finite() || !v.is_finite() {
            return Err(Error::NonFinite);
        }

        if u < u_min || u > u_max || v < v_min || v > v_max {
            return Err(Error::Outside);
        }

        let span_u = find_span(self.nu, self.degree_u, u, &self.knots_u);
        let span_v = find_span(self.nv, self.degree_v, v, &self.knots_v);
        let du = ders_basis_funs(span_u, u, self.degree_u, 1, &self.knots_u);
        let dv = ders_basis_funs(span_v, v, self.degree_v, 1, &self.knots_v);

        let base_u = span_u - self.degree_u;
        let base_v = span_v - self.degree_v;

        let mut val = 0.0_f64;
        let mut d_u = 0.0_f64;
        let mut d_v = 0.0_f64;

        for iu in 0..=self.degree_u {
            let row = (base_u + iu) * self.nv;
            let mut row_v = 0.0_f64;
            let mut row_dv = 0.0_f64;

            for iv in 0..=self.degree_v {
                let p = self.control_points[row + base_v + iv];
                row_v += dv[0][iv] * p;
                row_dv += dv[1][iv] * p;
            }

            val += du[0][iu] * row_v;
            d_u += du[1][iu] * row_v;
            d_v += du[0][iu] * row_dv;
        }

        if val.is_finite() && d_u.is_finite() && d_v.is_finite() {
            Ok((val, [d_u, d_v]))
        } else {
            Err(Error::NonFinite)
        }
    }
}

/// Rational Non-Uniform B-Spline (NURBS) curve in $\mathbb{R}^D$:
///
/// $$C(u) = \frac{\sum_{i=0}^{n-1} N_{i,p}(u) w_i P_i}{\sum_{i=0}^{n-1} N_{i,p}(u) w_i}$$
///
/// Exactly represents conic sections (circles, ellipses, hyperbolas, parabolas)
/// as well as free-form parametric curves, with analytic rational derivatives
/// and homogeneous Boehm knot insertion.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct NurbsCurve<const D: usize = 2> {
    degree: usize,
    knots: Vec<f64>,
    /// Flattened `num_ctrl * D` Euclidean control point coordinates.
    control_points: Vec<f64>,
    weights: Vec<f64>,
}

impl<const D: usize> NurbsCurve<D> {
    /// Construct a `D`-dimensional NURBS curve from `degree`, `knots`,
    /// Euclidean `control_points`, and strictly positive `weights`.
    ///
    /// # Errors
    ///
    /// Rejects `D == 0`, invalid knots, mismatched lengths, non-finite coordinates,
    /// or non-positive/non-finite weights.
    pub fn new(
        degree: usize,
        knots: Vec<f64>,
        control_points: &[[f64; D]],
        weights: Vec<f64>,
    ) -> Result<Self, Error> {
        if D == 0 {
            return Err(Error::Shape);
        }

        let n = control_points.len();

        if weights.len() != n {
            return Err(Error::SampleCount {
                expected: n,
                actual: weights.len(),
            });
        }

        validate_knots(0, degree, &knots, n)?;

        let mut flat = Vec::with_capacity(n.checked_mul(D).ok_or(Error::Shape)?);

        for (i, (pt, &w)) in control_points.iter().zip(weights.iter()).enumerate() {
            if !w.is_finite() || w <= 0.0 {
                return Err(Error::NonFiniteSample { index: i });
            }

            for &coord in pt {
                if !coord.is_finite() {
                    return Err(Error::NonFiniteSample { index: i });
                }

                flat.push(coord);
            }
        }

        Ok(Self {
            degree,
            knots,
            control_points: flat,
            weights,
        })
    }

    /// Polynomial degree `p`.
    #[inline]
    #[must_use]
    pub const fn degree(&self) -> usize {
        self.degree
    }

    /// Number of control points.
    #[inline]
    #[must_use]
    pub fn num_control_points(&self) -> usize {
        self.weights.len()
    }

    /// Knot vector.
    #[inline]
    #[must_use]
    pub fn knots(&self) -> &[f64] {
        &self.knots
    }

    /// Strictly positive control-point weights.
    #[inline]
    #[must_use]
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// Control point `i` in Euclidean coordinates.
    #[inline]
    #[must_use]
    pub fn control_point(&self, i: usize) -> [f64; D] {
        let mut pt = [0.0_f64; D];
        pt.copy_from_slice(&self.control_points[i * D..(i + 1) * D]);
        pt
    }

    /// Active parameter domain `[knots[degree], knots[num_control_points]]`.
    #[inline]
    #[must_use]
    pub fn domain(&self) -> (f64, f64) {
        (self.knots[self.degree], self.knots[self.weights.len()])
    }

    /// Evaluate the point $C(u) \in \mathbb{R}^D$.
    ///
    /// # Errors
    ///
    /// Rejects non-finite `u` or `u` outside [`Self::domain`].
    pub fn sample(&self, u: f64) -> Result<[f64; D], Error> {
        let (u_min, u_max) = self.domain();

        if !u.is_finite() {
            return Err(Error::NonFinite);
        }

        if u < u_min || u > u_max {
            return Err(Error::Outside);
        }

        let span = find_span(self.weights.len(), self.degree, u, &self.knots);
        let basis = basis_funs(span, u, self.degree, &self.knots);
        let base = span - self.degree;

        let mut num = [0.0_f64; D];
        let mut den = 0.0_f64;

        for (j, &b) in basis.iter().enumerate() {
            let idx = base + j;
            let bw = b * self.weights[idx];
            den += bw;

            for (d, slot) in num.iter_mut().enumerate() {
                *slot += bw * self.control_points[idx * D + d];
            }
        }

        if !den.is_finite() || den == 0.0 {
            return Err(Error::NonFinite);
        }

        for slot in &mut num {
            *slot /= den;

            if !slot.is_finite() {
                return Err(Error::NonFinite);
            }
        }

        Ok(num)
    }

    /// Evaluate the analytic tangent vector $C'(u) \in \mathbb{R}^D$.
    ///
    /// # Errors
    ///
    /// Rejects non-finite `u` or `u` outside [`Self::domain`].
    pub fn derivative(&self, u: f64) -> Result<[f64; D], Error> {
        let ds = self.derivatives(u, 1)?;
        Ok(ds[1])
    }

    /// Evaluate rational derivatives `[C(u), C'(u), ..., C^(max_order)(u)]` using
    /// Piegl & Tiller Algorithm A4.2 (Leibniz quotient recursion on homogeneous
    /// curve derivatives).
    ///
    /// # Errors
    ///
    /// Rejects non-finite `u` or `u` outside [`Self::domain`].
    pub fn derivatives(&self, u: f64, max_order: usize) -> Result<Vec<[f64; D]>, Error> {
        let (u_min, u_max) = self.domain();

        if !u.is_finite() {
            return Err(Error::NonFinite);
        }

        if u < u_min || u > u_max {
            return Err(Error::Outside);
        }

        let span = find_span(self.weights.len(), self.degree, u, &self.knots);
        let ders = ders_basis_funs(span, u, self.degree, max_order, &self.knots);
        let base = span - self.degree;

        // Compute homogeneous derivatives A^(k)(u) and W^(k)(u).
        let mut a_ders = vec![[0.0_f64; D]; max_order + 1];
        let mut w_ders = vec![0.0_f64; max_order + 1];

        for k in 0..=max_order.min(self.degree) {
            for (j, &db) in ders[k].iter().enumerate() {
                let idx = base + j;
                let bw = db * self.weights[idx];
                w_ders[k] += bw;

                for d in 0..D {
                    a_ders[k][d] += bw * self.control_points[idx * D + d];
                }
            }
        }

        let w0 = w_ders[0];

        if !w0.is_finite() || w0 == 0.0 {
            return Err(Error::NonFinite);
        }

        let mut ck = vec![[0.0_f64; D]; max_order + 1];

        for k in 0..=max_order {
            let mut v = a_ders[k];
            let mut binom = 1.0_f64;

            for i in 1..=k {
                binom = binom * ((k - i + 1) as f64) / (i as f64);
                let factor = binom * w_ders[i];

                for (d, slot) in v.iter_mut().enumerate() {
                    *slot -= factor * ck[k - i][d];
                }
            }

            for slot in &mut v {
                *slot /= w0;

                if !slot.is_finite() {
                    return Err(Error::NonFinite);
                }
            }

            ck[k] = v;
        }

        Ok(ck)
    }

    /// Insert a knot at `u` via homogeneous Boehm knot insertion, preserving the
    /// rational curve identically across its parameter domain.
    ///
    /// # Errors
    ///
    /// Rejects non-finite `u` or `u` outside [`Self::domain`].
    pub fn insert_knot(&self, u: f64) -> Result<Self, Error> {
        let (u_min, u_max) = self.domain();

        if !u.is_finite() {
            return Err(Error::NonFinite);
        }

        if u < u_min || u > u_max {
            return Err(Error::Outside);
        }

        let p = self.degree;
        let n = self.weights.len();
        let k = find_span(n, p, u, &self.knots);

        let mut new_knots = Vec::with_capacity(self.knots.len() + 1);
        new_knots.extend_from_slice(&self.knots[..=k]);
        new_knots.push(u);
        new_knots.extend_from_slice(&self.knots[(k + 1)..]);

        let mut new_pts = Vec::with_capacity(n + 1);
        let mut new_weights = Vec::with_capacity(n + 1);

        for i in 0..=n {
            if i <= k - p {
                new_pts.push(self.control_point(i));
                new_weights.push(self.weights[i]);
            } else if i > k {
                new_pts.push(self.control_point(i - 1));
                new_weights.push(self.weights[i - 1]);
            } else {
                let denom = self.knots[i + p] - self.knots[i];
                let alpha = if denom == 0.0 {
                    0.0
                } else {
                    (u - self.knots[i]) / denom
                };

                let w_hi = self.weights[i];
                let w_lo = self.weights[i - 1];
                let w_new = alpha * w_hi + (1.0 - alpha) * w_lo;
                let mut pt = [0.0_f64; D];

                for (d, slot) in pt.iter_mut().enumerate() {
                    let h_hi = w_hi * self.control_points[i * D + d];
                    let h_lo = w_lo * self.control_points[(i - 1) * D + d];
                    *slot = (alpha * h_hi + (1.0 - alpha) * h_lo) / w_new;
                }

                new_pts.push(pt);
                new_weights.push(w_new);
            }
        }

        Self::new(p, new_knots, &new_pts, new_weights)
    }
}

impl NurbsCurve<2> {
    /// Construct an exact quadratic NURBS representation of the 2D unit circle
    /// $x^2 + y^2 = 1$ over $u \in [0, 1]$ using 9 control points.
    #[must_use]
    pub fn unit_circle() -> Self {
        let w = core::f64::consts::FRAC_1_SQRT_2;
        let knots = vec![
            0.0, 0.0, 0.0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 1.0, 1.0, 1.0,
        ];
        let ctrl = [
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
            [-1.0, 1.0],
            [-1.0, 0.0],
            [-1.0, -1.0],
            [0.0, -1.0],
            [1.0, -1.0],
            [1.0, 0.0],
        ];
        let weights = vec![1.0, w, 1.0, w, 1.0, w, 1.0, w, 1.0];

        Self::new(2, knots, &ctrl, weights).expect("canonical unit circle NURBS is valid")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bspline_partition_of_unity_derivatives_and_knot_insertion() {
        let ctrl = vec![0.2, 1.4, -0.5, 2.3, 0.8, 1.9, -0.3];
        let curve = BSplineCurve::clamped_uniform(3, ctrl, (-1.0, 3.0)).unwrap();

        for i in 0..=40 {
            let u = -1.0 + 4.0 * (i as f64) / 40.0;
            let (_, weights) = curve.basis_at(u).unwrap();
            let sum: f64 = weights.iter().sum();

            assert!(
                (sum - 1.0).abs() <= 4.0 * f64::EPSILON,
                "POU at u={u}: {sum}"
            );
            assert!(weights.iter().all(|&w| w >= -1e-15));
        }

        // Exact knot insertion preserves values and derivatives identically.
        let refined = curve
            .insert_knot(0.35)
            .unwrap()
            .insert_knot(1.75)
            .unwrap()
            .insert_knot(0.35)
            .unwrap();

        for i in 0..=40 {
            let u = -1.0 + 4.0 * (i as f64) / 40.0;
            let d_orig = curve.derivatives(u, 3).unwrap();
            let d_ref = refined.derivatives(u, 3).unwrap();

            for k in 0..=3 {
                assert!(
                    (d_orig[k] - d_ref[k]).abs() <= 1e-12 * d_orig[k].abs().max(1.0),
                    "u={u}, order={k}: {} vs {}",
                    d_orig[k],
                    d_ref[k]
                );
            }
        }

        // Analytic derivatives match central finite differences.
        let h = 1e-6;

        for u in [-0.4, 0.5, 1.3, 2.4] {
            let ds = curve.derivatives(u, 2).unwrap();
            let fd1 = (curve.sample(u + h).unwrap() - curve.sample(u - h).unwrap()) / (2.0 * h);
            let fd2 =
                (curve.derivative(u + h).unwrap() - curve.derivative(u - h).unwrap()) / (2.0 * h);

            assert!((ds[1] - fd1).abs() <= 1e-8);
            assert!((ds[2] - fd2).abs() <= 1e-7);
        }
    }

    #[test]
    fn bspline_least_squares_recovers_cubic_polynomial_and_smooth_function() {
        let xs: Vec<f64> = (0..41).map(|i| -2.0 + 4.0 * (i as f64) / 40.0).collect();
        let ys_poly: Vec<f64> = xs
            .iter()
            .map(|&x| 0.5 * x * x * x - 1.2 * x * x + 0.7 * x + 2.0)
            .collect();

        let fit_poly =
            BSplineCurve::fit_least_squares(&xs, &ys_poly, 3, &[-1.0, 0.0, 1.0]).unwrap();

        for (&x, &y) in xs.iter().zip(ys_poly.iter()) {
            assert!((fit_poly.sample(x).unwrap() - y).abs() <= 1e-12);
        }

        let ys_sin: Vec<f64> = xs.iter().map(|&x| x.sin()).collect();
        let fit_sin = BSplineCurve::fit_least_squares(
            &xs,
            &ys_sin,
            3,
            &[-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5],
        )
        .unwrap();

        for (&x, &y) in xs.iter().zip(ys_sin.iter()) {
            assert!((fit_sin.sample(x).unwrap() - y).abs() <= 1e-4);
        }
    }

    #[test]
    fn bspline_surface_values_and_gradients_are_exact() {
        // Bilinear/biquadratic surface on [0, 1] x [0, 2].
        let ku = vec![0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0];
        let kv = vec![0.0, 0.0, 0.0, 1.0, 2.0, 2.0, 2.0];
        let ctrl = vec![
            0.0, 0.4, 1.2, 0.9, // u row 0
            0.3, 1.1, 2.0, 1.5, // u row 1
            0.8, 1.6, 1.2, 0.7, // u row 2
            1.4, 0.9, 0.5, 0.2, // u row 3
        ];

        let surf = BSplineSurface::new(2, 2, ku, kv, ctrl).unwrap();
        let h = 1e-6;

        for (u, v) in [(0.2, 0.3), (0.65, 1.4), (0.85, 0.75)] {
            let (z, [du, dv]) = surf.sample_with_gradient(u, v).unwrap();
            let z_only = surf.sample(u, v).unwrap();
            let fd_u =
                (surf.sample(u + h, v).unwrap() - surf.sample(u - h, v).unwrap()) / (2.0 * h);
            let fd_v =
                (surf.sample(u, v + h).unwrap() - surf.sample(u, v - h).unwrap()) / (2.0 * h);

            assert!((z - z_only).abs() <= 1e-15);
            assert!((du - fd_u).abs() <= 1e-8);
            assert!((dv - fd_v).abs() <= 1e-8);
        }
    }

    #[test]
    fn nurbs_unit_circle_is_exact_with_orthogonal_tangents_and_knot_invariance() {
        let circle = NurbsCurve::<2>::unit_circle();
        let refined = circle
            .insert_knot(0.125)
            .unwrap()
            .insert_knot(0.625)
            .unwrap();

        for i in 0..=100 {
            let u = (i as f64) / 100.0;
            let p = circle.sample(u).unwrap();
            let p_ref = refined.sample(u).unwrap();
            let r2 = p[0] * p[0] + p[1] * p[1];

            assert!(
                (r2 - 1.0).abs() <= 1e-14,
                "unit circle radius error at u={u}: r^2={r2}"
            );
            assert!((p[0] - p_ref[0]).abs() <= 1e-14);
            assert!((p[1] - p_ref[1]).abs() <= 1e-14);

            // Tangent vector on a circle is strictly orthogonal to position vector: p · p' == 0.
            let t = circle.derivative(u).unwrap();
            let dot = p[0] * t[0] + p[1] * t[1];

            assert!(dot.abs() <= 1e-13, "orthogonality error at u={u}: {dot}");

            // Curvature / second derivative identity: p · p'' + |p'|^2 == 0.
            let ds = circle.derivatives(u, 2).unwrap();
            let radial_accel = p[0] * ds[2][0] + p[1] * ds[2][1] + t[0] * t[0] + t[1] * t[1];

            assert!(
                radial_accel.abs() <= 1e-12,
                "second-derivative circle identity failed at u={u}: {radial_accel}"
            );
        }
    }
}

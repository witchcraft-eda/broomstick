use alloc::vec;
use alloc::vec::Vec;

use broomstick_core::poly::chebyshev_eval_on;
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Arithmetic as _, Elementary as _, Float as _};

use crate::Error;

use super::linalg::{
    lobatto_unit_node, map_unit_to_domain, validate_interval, values_to_cheb_coeffs,
};

/// Adaptive 2D Chebyshev tensor spectral surface
/// $f(x, y) = \sum_{i=0}^{n_x - 1} \sum_{j=0}^{n_y - 1} c_{ij} T_i(t_x) T_j(t_y)$
/// over $[a_x, b_x] \times [a_y, b_y]$.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct ChebFun2D {
    x_domain: (f64, f64),
    y_domain: (f64, f64),
    nx: usize,
    ny: usize,
    /// Row-major `nx * ny` Chebyshev coefficients (`coeffs[i * ny + j]` = $c_{ij}$).
    coeffs: Vec<f64>,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for ChebFun2D {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        struct Raw {
            x_domain: (f64, f64),
            y_domain: (f64, f64),
            nx: usize,
            ny: usize,
            coeffs: Vec<f64>,
        }

        let raw = Raw::deserialize(deserializer)?;

        Self::from_coeffs(raw.x_domain, raw.y_domain, raw.nx, raw.ny, raw.coeffs)
            .map_err(serde::de::Error::custom)
    }
}

/// Convert an `nx × ny` grid of values at ascending 2D Chebyshev–Lobatto nodes
/// into the `nx × ny` 2D Chebyshev coefficient matrix via separable 1D DCT-I.
pub(super) fn values_2d_to_cheb_coeffs(nx: usize, ny: usize, vals: &[f64]) -> Vec<f64> {
    let mut tmp = vec![0.0_f64; nx * ny];

    // 1D DCT-I along every row (y-axis).
    for ix in 0..nx {
        let row_c = values_to_cheb_coeffs(&vals[ix * ny..(ix + 1) * ny]);
        tmp[ix * ny..(ix + 1) * ny].copy_from_slice(&row_c);
    }

    // 1D DCT-I along every column (x-axis).
    let mut coeffs = vec![0.0_f64; nx * ny];
    let mut col_buf = vec![0.0_f64; nx];

    for jy in 0..ny {
        for ix in 0..nx {
            col_buf[ix] = tmp[ix * ny + jy];
        }

        let col_c = values_to_cheb_coeffs(&col_buf);

        for ix in 0..nx {
            coeffs[ix * ny + jy] = col_c[ix];
        }
    }

    coeffs
}

impl ChebFun2D {
    /// Construct directly from a row-major `nx × ny` Chebyshev coefficient matrix.
    ///
    /// # Errors
    ///
    /// Rejects invalid domains, zero dimensions, mismatched lengths, or non-finite entries.
    pub fn from_coeffs(
        x_domain: (f64, f64),
        y_domain: (f64, f64),
        nx: usize,
        ny: usize,
        coeffs: Vec<f64>,
    ) -> Result<Self, Error> {
        validate_interval(x_domain.0, x_domain.1)?;
        validate_interval(y_domain.0, y_domain.1)?;

        if nx == 0 || ny == 0 {
            return Err(Error::Shape);
        }

        let expected = nx.checked_mul(ny).ok_or(Error::Shape)?;

        if coeffs.len() != expected {
            return Err(Error::SampleCount {
                expected,
                actual: coeffs.len(),
            });
        }

        if let Some(index) = coeffs.iter().position(|c| !c.is_finite()) {
            return Err(Error::NonFiniteSample { index });
        }

        Ok(Self {
            x_domain,
            y_domain,
            nx,
            ny,
            coeffs,
        })
    }

    /// Adaptively construct a 2D Chebyshev surface approximating `f(x, y)` on
    /// `x_domain × y_domain` to relative tolerance `tol`, automatically refining
    /// $n_x$ and $n_y$ independently and chopping trailing modes.
    ///
    /// # Errors
    ///
    /// Rejects invalid domains, `tol <= 0`, or non-finite samples.
    pub fn from_fn(
        x_domain: (f64, f64),
        y_domain: (f64, f64),
        tol: f64,
        mut f: impl FnMut(f64, f64) -> f64,
    ) -> Result<Self, Error> {
        validate_interval(x_domain.0, x_domain.1)?;
        validate_interval(y_domain.0, y_domain.1)?;

        if !tol.is_finite() || tol <= 0.0 {
            return Err(Error::NonFinite);
        }

        let mut mx = 8_usize;
        let mut my = 8_usize;
        let max_m = 128_usize;

        let (final_coeffs, final_nx, final_ny) = loop {
            let nx = mx + 1;
            let ny = my + 1;
            let mut vals = vec![0.0_f64; nx * ny];

            for ix in 0..nx {
                let x = map_unit_to_domain(x_domain.0, x_domain.1, lobatto_unit_node(ix, nx));

                for jy in 0..ny {
                    let y = map_unit_to_domain(y_domain.0, y_domain.1, lobatto_unit_node(jy, ny));
                    let v = f(x, y);

                    if !v.is_finite() {
                        return Err(Error::NonFiniteSample {
                            index: ix * ny + jy,
                        });
                    }

                    vals[ix * ny + jy] = v;
                }
            }

            let coeffs = values_2d_to_cheb_coeffs(nx, ny, &vals);
            let vscale = coeffs
                .iter()
                .fold(0.0_f64, |acc, &c| acc.max(c.abs()))
                .max(1.0);

            // Check tail decay along x (last 2 rows) and y (last 2 cols) independently.
            let x_tail = coeffs[(nx - 2) * ny..]
                .iter()
                .fold(0.0_f64, |acc, &c| acc.max(c.abs()));
            let mut y_tail = 0.0_f64;

            for ix in 0..nx {
                y_tail = y_tail
                    .max(coeffs[ix * ny + (ny - 2)].abs())
                    .max(coeffs[ix * ny + (ny - 1)].abs());
            }

            let x_ok = x_tail <= tol * vscale || mx >= max_m;
            let y_ok = y_tail <= tol * vscale || my >= max_m;

            if x_ok && y_ok {
                break (coeffs, nx, ny);
            }

            if !x_ok {
                mx *= 2;
            }

            if !y_ok {
                my *= 2;
            }
        };

        // Trim insignificant trailing x-rows and y-columns.
        let vscale = final_coeffs
            .iter()
            .fold(0.0_f64, |acc, &c| acc.max(c.abs()))
            .max(1e-300);
        let cutoff = tol * vscale;

        let mut trim_nx = final_nx;

        while trim_nx > 1
            && final_coeffs[(trim_nx - 1) * final_ny..trim_nx * final_ny]
                .iter()
                .all(|&c| c.abs() <= cutoff)
        {
            trim_nx -= 1;
        }

        let mut trim_ny = final_ny;

        while trim_ny > 1
            && (0..trim_nx).all(|ix| final_coeffs[ix * final_ny + (trim_ny - 1)].abs() <= cutoff)
        {
            trim_ny -= 1;
        }

        let mut trimmed = Vec::with_capacity(trim_nx * trim_ny);

        for ix in 0..trim_nx {
            trimmed.extend_from_slice(&final_coeffs[ix * final_ny..ix * final_ny + trim_ny]);
        }

        Self::from_coeffs(x_domain, y_domain, trim_nx, trim_ny, trimmed)
    }

    /// X-axis domain `(ax, bx)`.
    #[inline]
    #[must_use]
    pub const fn x_domain(&self) -> (f64, f64) {
        self.x_domain
    }

    /// Y-axis domain `(ay, by)`.
    #[inline]
    #[must_use]
    pub const fn y_domain(&self) -> (f64, f64) {
        self.y_domain
    }

    /// Number of Chebyshev modes `(nx, ny)` along x and y.
    #[inline]
    #[must_use]
    pub const fn shape(&self) -> (usize, usize) {
        (self.nx, self.ny)
    }

    /// Borrow raw row-major `nx * ny` Chebyshev coefficients.
    #[inline]
    #[must_use]
    pub fn coefficients(&self) -> &[f64] {
        &self.coeffs
    }

    /// Evaluate $f(x, y)$ via nested 2D Clenshaw recurrence without heap allocation.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonFinite`] for non-finite inputs and [`Error::Outside`] if outside domain.
    pub fn eval(&self, x: f64, y: f64) -> Result<f64, Error> {
        if !x.is_finite() || !y.is_finite() {
            return Err(Error::NonFinite);
        }

        if x < self.x_domain.0 || x > self.x_domain.1 || y < self.y_domain.0 || y > self.y_domain.1
        {
            return Err(Error::Outside);
        }

        // Clenshaw along x where each coefficient is evaluated along y via Clenshaw.
        let (ax, bx) = self.x_domain;
        let (ay, by) = self.y_domain;
        let tx = (2.0 * x - (ax + bx)) / (bx - ax);
        let two_tx = 2.0 * tx;

        let mut b_k1 = 0.0_f64;
        let mut b_k2 = 0.0_f64;

        for ix in (1..self.nx).rev() {
            let row = &self.coeffs[ix * self.ny..(ix + 1) * self.ny];
            let c_ix = chebyshev_eval_on(row, ay, by, y);
            let b_k = two_tx.mul_add(b_k1, c_ix - b_k2);
            b_k2 = b_k1;
            b_k1 = b_k;
        }

        let c0 = chebyshev_eval_on(&self.coeffs[0..self.ny], ay, by, y);

        Ok(tx.mul_add(b_k1, c0 - b_k2))
    }

    /// Exact partial derivative $\partial f / \partial x$.
    #[must_use]
    pub fn diff_x(&self) -> Self {
        if self.nx <= 1 {
            return Self {
                x_domain: self.x_domain,
                y_domain: self.y_domain,
                nx: 1,
                ny: 1,
                coeffs: vec![0.0],
            };
        }

        let scale = 2.0 / (self.x_domain.1 - self.x_domain.0);
        let out_nx = self.nx - 1;
        let mut out = vec![0.0_f64; out_nx * self.ny];

        for jy in 0..self.ny {
            out[(out_nx - 1) * self.ny + jy] =
                2.0 * ((self.nx - 1) as f64) * self.coeffs[(self.nx - 1) * self.ny + jy];

            for k in (1..=(self.nx - 2)).rev() {
                let next2 = if k + 1 < out_nx {
                    out[(k + 1) * self.ny + jy]
                } else {
                    0.0
                };
                out[(k - 1) * self.ny + jy] =
                    next2 + 2.0 * (k as f64) * self.coeffs[k * self.ny + jy];
            }

            out[jy] *= 0.5;
        }

        for c in &mut out {
            *c *= scale;
        }

        Self {
            x_domain: self.x_domain,
            y_domain: self.y_domain,
            nx: out_nx,
            ny: self.ny,
            coeffs: out,
        }
    }

    /// Exact partial derivative $\partial f / \partial y$.
    #[must_use]
    pub fn diff_y(&self) -> Self {
        if self.ny <= 1 {
            return Self {
                x_domain: self.x_domain,
                y_domain: self.y_domain,
                nx: 1,
                ny: 1,
                coeffs: vec![0.0],
            };
        }

        let scale = 2.0 / (self.y_domain.1 - self.y_domain.0);
        let out_ny = self.ny - 1;
        let mut out = vec![0.0_f64; self.nx * out_ny];

        for ix in 0..self.nx {
            let row = &self.coeffs[ix * self.ny..(ix + 1) * self.ny];
            let out_row = &mut out[ix * out_ny..(ix + 1) * out_ny];

            out_row[out_ny - 1] = 2.0 * ((self.ny - 1) as f64) * row[self.ny - 1];

            for k in (1..=(self.ny - 2)).rev() {
                let next2 = if k + 1 < out_ny { out_row[k + 1] } else { 0.0 };
                out_row[k - 1] = next2 + 2.0 * (k as f64) * row[k];
            }

            out_row[0] *= 0.5;
        }

        for c in &mut out {
            *c *= scale;
        }

        Self {
            x_domain: self.x_domain,
            y_domain: self.y_domain,
            nx: self.nx,
            ny: out_ny,
            coeffs: out,
        }
    }

    /// Exact 2D spectral Laplacian $\nabla^2 f = f_{xx} + f_{yy}$.
    #[must_use]
    pub fn laplacian(&self) -> Self {
        let fxx = self.diff_x().diff_x();
        let fyy = self.diff_y().diff_y();
        let nx = fxx.nx.max(fyy.nx);
        let ny = fxx.ny.max(fyy.ny);
        let mut coeffs = vec![0.0_f64; nx * ny];

        for ix in 0..fxx.nx {
            for jy in 0..fxx.ny {
                coeffs[ix * ny + jy] += fxx.coeffs[ix * fxx.ny + jy];
            }
        }

        for ix in 0..fyy.nx {
            for jy in 0..fyy.ny {
                coeffs[ix * ny + jy] += fyy.coeffs[ix * fyy.ny + jy];
            }
        }

        Self {
            x_domain: self.x_domain,
            y_domain: self.y_domain,
            nx,
            ny,
            coeffs,
        }
    }

    /// Exact 2D definite integral $\int_{a_x}^{b_x} \int_{a_y}^{b_y} f(x, y) \, dy \, dx$.
    #[must_use]
    pub fn integrate_2d(&self) -> f64 {
        let half_x = 0.5 * (self.x_domain.1 - self.x_domain.0);
        let half_y = 0.5 * (self.y_domain.1 - self.y_domain.0);
        let mut total = 0.0_f64;

        for ix in (0..self.nx).step_by(2) {
            let ixf = ix as f64;
            let wx = 2.0 / (1.0 - ixf * ixf);
            let mut row_sum = 0.0_f64;

            for jy in (0..self.ny).step_by(2) {
                let jyf = jy as f64;
                let wy = 2.0 / (1.0 - jyf * jyf);
                row_sum += self.coeffs[ix * self.ny + jy] * wy;
            }

            total += wx * row_sum;
        }

        half_x * half_y * total
    }
}

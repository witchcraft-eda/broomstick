use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::Arithmetic as _;

use crate::cell::locate;
use crate::cubic::slopes as pchip_1d;
use crate::{Axis, Boundary, Cursor, Data, Error, Samples, finite, validate};

use super::{
    Monotone2dConfig, compute_monotone_2d_derivatives, enforce_bernstein_edge_slopes,
    hermite_basis, hermite_basis_deriv,
};

/// Strictly shape-preserving $C^1$ 3D monotone tricubic Hermite lookup table
/// with exact analytical gradients `[∂f/∂x, ∂f/∂y, ∂f/∂z]` and optional strict
/// positivity enforcement ($f \ge 0$ everywhere).
///
/// Flattened sample layout uses axis 2 varying fastest:
/// `idx(i, j, k) = (i * ny + j) * nz + k`.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct MonotoneTricubicGrid {
    data: Data<3>,
    fx: Vec<f64>,
    fy: Vec<f64>,
    fz: Vec<f64>,
    fxy: Vec<f64>,
    fxz: Vec<f64>,
    fyz: Vec<f64>,
    enforce_positivity: bool,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for MonotoneTricubicGrid {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        struct RawMonotone3d {
            data: Data<3>,
            fx: Vec<f64>,
            fy: Vec<f64>,
            fz: Vec<f64>,
            fxy: Vec<f64>,
            fxz: Vec<f64>,
            fyz: Vec<f64>,
            enforce_positivity: bool,
        }

        let raw = RawMonotone3d::deserialize(deserializer)?;
        validate(&raw.data).map_err(serde::de::Error::custom)?;

        if raw.enforce_positivity && raw.data.values.iter().any(|&v| v < 0.0) {
            return Err(serde::de::Error::custom(
                "MonotoneTricubicGrid with enforce_positivity contains negative sample",
            ));
        }

        let expected = raw.data.values.len();
        let all_valid = [&raw.fx, &raw.fy, &raw.fz, &raw.fxy, &raw.fxz, &raw.fyz]
            .iter()
            .all(|buf| buf.len() == expected && buf.iter().all(|v| v.is_finite()));

        if !all_valid {
            return Err(serde::de::Error::custom(
                "MonotoneTricubicGrid derivative tables are invalid or non-finite",
            ));
        }

        Ok(Self {
            data: raw.data,
            fx: raw.fx,
            fy: raw.fy,
            fz: raw.fz,
            fxy: raw.fxy,
            fxz: raw.fxz,
            fyz: raw.fyz,
            enforce_positivity: raw.enforce_positivity,
        })
    }
}

impl MonotoneTricubicGrid {
    /// Construct a shape-preserving 3D monotone tricubic Hermite table.
    ///
    /// Computes Bernstein-monotone 1st partials `(fx, fy, fz)` along all 3 axes
    /// and face-clamped 2nd mixed partials `(fxy, fxz, fyz)` on every 2D face
    /// slice (with `fxyz = 0` for clean 3D shape preservation without interior
    /// oscillation).
    ///
    /// # Errors
    ///
    /// Rejects invalid axes, mismatched sample counts, non-finite values, open
    /// periodic seams, or negative samples when `enforce_positivity` is `true`.
    pub fn new(axes: [Axis; 3], values: Vec<f64>, enforce_positivity: bool) -> Result<Self, Error> {
        let data = Data { axes, values };
        validate(&data)?;

        if enforce_positivity && let Some(index) = data.values.iter().position(|&v| v < 0.0) {
            return Err(Error::NonFiniteSample { index });
        }

        let nx = data.count(0);
        let ny = data.count(1);
        let nz = data.count(2);
        let total = nx * ny * nz;
        let idx = |i: usize, j: usize, k: usize| (i * ny + j) * nz + k;

        let px = data.boundary(0) == Boundary::Periodic;
        let py = data.boundary(1) == Boundary::Periodic;
        let pz = data.boundary(2) == Boundary::Periodic;

        let mut fx = vec![0.0_f64; total];
        let mut fy = vec![0.0_f64; total];
        let mut fz = vec![0.0_f64; total];
        let mut fxy = vec![0.0_f64; total];
        let mut fxz = vec![0.0_f64; total];
        let mut fyz = vec![0.0_f64; total];

        // Compute monotone 1st partials along x, y, z.
        for j in 0..ny {
            for k in 0..nz {
                let mut col = pchip_1d(nx, |i| data.knot(0, i), |i| data.value(idx(i, j, k)), px)?;
                enforce_bernstein_edge_slopes(
                    |i| data.knot(0, i),
                    |i| data.value(idx(i, j, k)),
                    nx,
                    &mut col,
                    enforce_positivity,
                );

                for (i, &s) in col.iter().enumerate() {
                    fx[idx(i, j, k)] = s;
                }
            }
        }

        for i in 0..nx {
            for k in 0..nz {
                let mut col = pchip_1d(ny, |j| data.knot(1, j), |j| data.value(idx(i, j, k)), py)?;
                enforce_bernstein_edge_slopes(
                    |j| data.knot(1, j),
                    |j| data.value(idx(i, j, k)),
                    ny,
                    &mut col,
                    enforce_positivity,
                );

                for (j, &s) in col.iter().enumerate() {
                    fy[idx(i, j, k)] = s;
                }
            }
        }

        for i in 0..nx {
            for j in 0..ny {
                let mut col = pchip_1d(nz, |k| data.knot(2, k), |k| data.value(idx(i, j, k)), pz)?;
                enforce_bernstein_edge_slopes(
                    |k| data.knot(2, k),
                    |k| data.value(idx(i, j, k)),
                    nz,
                    &mut col,
                    enforce_positivity,
                );

                for (k, &s) in col.iter().enumerate() {
                    fz[idx(i, j, k)] = s;
                }
            }
        }

        // Compute face-clamped 2nd mixed partials on every (x, y), (x, z), and (y, z) slice.
        for k in 0..nz {
            let slice_xy = compute_monotone_2d_derivatives(
                Monotone2dConfig {
                    nx,
                    ny,
                    periodic_x: px,
                    periodic_y: py,
                    enforce_positivity,
                },
                |i| data.knot(0, i),
                |j| data.knot(1, j),
                |i, j| data.value(idx(i, j, k)),
            )?
            .fxy;

            for i in 0..nx {
                for j in 0..ny {
                    fxy[idx(i, j, k)] = slice_xy[i * ny + j];
                }
            }
        }

        for j in 0..ny {
            let slice_xz = compute_monotone_2d_derivatives(
                Monotone2dConfig {
                    nx,
                    ny: nz,
                    periodic_x: px,
                    periodic_y: pz,
                    enforce_positivity,
                },
                |i| data.knot(0, i),
                |k| data.knot(2, k),
                |i, k| data.value(idx(i, j, k)),
            )?
            .fxy;

            for i in 0..nx {
                for k in 0..nz {
                    fxz[idx(i, j, k)] = slice_xz[i * nz + k];
                }
            }
        }

        for i in 0..nx {
            let slice_yz = compute_monotone_2d_derivatives(
                Monotone2dConfig {
                    nx: ny,
                    ny: nz,
                    periodic_x: py,
                    periodic_y: pz,
                    enforce_positivity,
                },
                |j| data.knot(1, j),
                |k| data.knot(2, k),
                |j, k| data.value(idx(i, j, k)),
            )?
            .fxy;

            for j in 0..ny {
                for k in 0..nz {
                    fyz[idx(i, j, k)] = slice_yz[j * nz + k];
                }
            }
        }

        Ok(Self {
            data,
            fx,
            fy,
            fz,
            fxy,
            fxz,
            fyz,
            enforce_positivity,
        })
    }

    /// Borrow underlying 3D sample data.
    #[inline]
    #[must_use]
    pub const fn data(&self) -> &Data<3> {
        &self.data
    }

    /// Inclusive `(min, max)` knot range for each axis.
    #[inline]
    #[must_use]
    pub fn domains(&self) -> [(f64, f64); 3] {
        [
            (
                self.data.knot(0, 0),
                self.data.knot(0, self.data.count(0) - 1),
            ),
            (
                self.data.knot(1, 0),
                self.data.knot(1, self.data.count(1) - 1),
            ),
            (
                self.data.knot(2, 0),
                self.data.knot(2, self.data.count(2) - 1),
            ),
        ]
    }

    /// Interpolate the 3D table value at `[x, y, z]` with zero heap allocation.
    ///
    /// # Errors
    ///
    /// Rejects non-finite coordinates or out-of-domain queries under `Boundary::Reject`.
    #[inline]
    pub fn sample(&self, point: [f64; 3]) -> Result<f64, Error> {
        self.eval_hint(point, &mut [0; 3])
    }

    /// Alias for [`Self::sample`]: interpolate the 3D table value at `[x, y, z]`.
    ///
    /// # Errors
    ///
    /// Rejects non-finite coordinates or out-of-domain queries under `Boundary::Reject`.
    #[inline]
    pub fn eval(&self, point: [f64; 3]) -> Result<f64, Error> {
        self.sample(point)
    }

    /// Interpolate at `[x, y, z]` using a caller-owned cached cell hint `[ix, iy, iz]`.
    ///
    /// Checks `hint[axis]` and adjacent cells `hint[axis] ± 1` in $O(1)$ before
    /// falling back to binary search, updating `hint` in place with strictly
    /// zero heap allocations and bit-identical output to [`Self::eval`].
    ///
    /// # Errors
    ///
    /// Rejects non-finite coordinates or out-of-domain queries under `Boundary::Reject`.
    #[inline]
    pub fn eval_hint(&self, point: [f64; 3], hint: &mut [usize; 3]) -> Result<f64, Error> {
        let (val, _) = self.evaluate::<false>(point, hint)?;
        finite(val)
    }

    /// Interpolate at `[x, y, z]`, reusing a 3D cell cursor.
    ///
    /// # Errors
    ///
    /// Rejects non-finite coordinates or out-of-domain queries under `Boundary::Reject`.
    #[inline]
    pub fn sample_with_cursor(
        &self,
        point: [f64; 3],
        cursor: &mut Cursor<3>,
    ) -> Result<f64, Error> {
        self.eval_hint(point, &mut cursor.0)
    }

    /// Evaluate `(value, [∂f/∂x, ∂f/∂y, ∂f/∂z])` analytically at `[x, y, z]`.
    ///
    /// # Errors
    ///
    /// Rejects non-finite coordinates or out-of-domain queries under `Boundary::Reject`.
    #[inline]
    pub fn sample_with_gradient(&self, point: [f64; 3]) -> Result<(f64, [f64; 3]), Error> {
        self.eval_with_grad_hint(point, &mut [0; 3])
    }

    /// Alias for [`Self::sample_with_gradient`]: evaluate `(value, [∂f/∂x, ∂f/∂y, ∂f/∂z])`.
    ///
    /// # Errors
    ///
    /// Rejects non-finite coordinates or out-of-domain queries under `Boundary::Reject`.
    #[inline]
    pub fn eval_with_grad(&self, point: [f64; 3]) -> Result<(f64, [f64; 3]), Error> {
        self.sample_with_gradient(point)
    }

    /// Evaluate `(value, [∂f/∂x, ∂f/∂y, ∂f/∂z])` analytically using a caller-owned
    /// cached cell hint `[ix, iy, iz]`.
    ///
    /// Checks `hint[axis]` and adjacent cells `hint[axis] ± 1` in $O(1)$ before
    /// falling back to binary search, updating `hint` in place with strictly
    /// zero heap allocations and bit-identical output to [`Self::eval_with_grad`].
    ///
    /// # Errors
    ///
    /// Rejects non-finite coordinates or out-of-domain queries under `Boundary::Reject`.
    #[inline]
    pub fn eval_with_grad_hint(
        &self,
        point: [f64; 3],
        hint: &mut [usize; 3],
    ) -> Result<(f64, [f64; 3]), Error> {
        let (val, grad) = self.evaluate::<true>(point, hint)?;

        if !grad[0].is_finite() || !grad[1].is_finite() || !grad[2].is_finite() {
            return Err(Error::NonFinite);
        }

        Ok((finite(val)?, grad))
    }

    /// Evaluate `(value, [∂f/∂x, ∂f/∂y, ∂f/∂z])` analytically, reusing a 3D cursor.
    ///
    /// # Errors
    ///
    /// Rejects non-finite coordinates or out-of-domain queries under `Boundary::Reject`.
    #[inline]
    pub fn sample_with_gradient_and_cursor(
        &self,
        point: [f64; 3],
        cursor: &mut Cursor<3>,
    ) -> Result<(f64, [f64; 3]), Error> {
        self.eval_with_grad_hint(point, &mut cursor.0)
    }

    #[inline]
    fn evaluate<const GRAD: bool>(
        &self,
        point: [f64; 3],
        hint: &mut [usize; 3],
    ) -> Result<(f64, [f64; 3]), Error> {
        let cx = locate(&self.data, 0, point[0], &mut hint[0])?;
        let cy = locate(&self.data, 1, point[1], &mut hint[1])?;
        let cz = locate(&self.data, 2, point[2], &mut hint[2])?;

        let ny = self.data.count(1);
        let nz = self.data.count(2);
        let hx = cx.h;
        let hy = cy.h;
        let hz = cz.h;

        let (u, ru) = cx.unit_pair();
        let (v, rv) = cy.unit_pair();
        let (w, rw) = cz.unit_pair();

        let hu = hermite_basis(u, ru);
        let hv = hermite_basis(v, rv);
        let hw = hermite_basis(w, rw);
        let dhu = hermite_basis_deriv(u, ru);
        let dhv = hermite_basis_deriv(v, rv);
        let dhw = hermite_basis_deriv(w, rw);

        // Build 4×4×4 Hermite coefficient tensor C[a][b][c] where index 0,1 = corner value,
        // 2,3 = corner scaled derivative along that axis (fxyz = 0 on 8 corner-cube terms).
        let mut c_val = 0.0_f64;
        let mut c_dx = 0.0_f64;
        let mut c_dy = 0.0_f64;
        let mut c_dz = 0.0_f64;

        for a in 0..4 {
            let ix = cx.i + (a & 1);
            let is_dx = a >= 2;
            let wa = hu[a];
            let dwa = dhu[a];

            for b in 0..4 {
                let iy = cy.i + (b & 1);
                let is_dy = b >= 2;
                let wb = hv[b];
                let dwb = dhv[b];

                for c in 0..4 {
                    let iz = cz.i + (c & 1);
                    let is_dz = c >= 2;
                    let flat = (ix * ny + iy) * nz + iz;

                    let coeff = match (is_dx, is_dy, is_dz) {
                        (false, false, false) => self.data.value(flat),
                        (true, false, false) => hx * self.fx[flat],
                        (false, true, false) => hy * self.fy[flat],
                        (false, false, true) => hz * self.fz[flat],
                        (true, true, false) => hx * hy * self.fxy[flat],
                        (true, false, true) => hx * hz * self.fxz[flat],
                        (false, true, true) => hy * hz * self.fyz[flat],
                        (true, true, true) => 0.0,
                    };

                    let wc = hw[c];
                    c_val += coeff * wa * wb * wc;

                    if GRAD || cx.extension_offset().is_some() {
                        c_dx += coeff * dwa * wb * wc;
                    }

                    if GRAD || cy.extension_offset().is_some() {
                        c_dy += coeff * wa * dwb * wc;
                    }

                    if GRAD || cz.extension_offset().is_some() {
                        c_dz += coeff * wa * wb * dhw[c];
                    }
                }
            }
        }

        let mut gx = c_dx / hx;
        let mut gy = c_dy / hy;
        let mut gz = c_dz / hz;

        if let Some(dx) = cx.extension_offset() {
            c_val = dx.mul_add(gx, c_val);
        }

        if let Some(dy) = cy.extension_offset() {
            c_val = dy.mul_add(gy, c_val);
        }

        if let Some(dz) = cz.extension_offset() {
            c_val = dz.mul_add(gz, c_val);
        }

        if cx.clamped {
            gx = 0.0;
        }

        if cy.clamped {
            gy = 0.0;
        }

        if cz.clamped {
            gz = 0.0;
        }

        let _ = self.enforce_positivity;

        Ok((c_val, [gx, gy, gz]))
    }
}

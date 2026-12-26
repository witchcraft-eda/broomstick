//! Shape-preserving 2D/3D/4D monotone Hermite tables ([`MonotoneBicubicGrid`],
//! [`MonotoneTricubicGrid`], [`MonotoneQuadricubicGrid`]) and compressed Smolyak
//! sparse-grid Chebyshev interpolation ([`SparseChebyshevGrid`]) for 2D–8D smooth
//! parametric surfaces.
//!
//! - [`MonotoneBicubicGrid`], [`MonotoneTricubicGrid`], and
//!   [`MonotoneQuadricubicGrid`] enforce **Carlson–Fritsch / Bernstein–Bézier**
//!   monotonicity and cell-range convex-hull bounds on all partial and mixed
//!   cross-derivatives, guaranteeing **$C^1$ smoothness**, **exact analytical
//!   gradients**, **zero overshoot/undershoot** on monotone data, and optional
//!   **strict positivity** ($f \ge 0$ everywhere) — ideal for Verilog-A
//!   `table_model`, `.lib` NLDM/CCS timing tables, and 4D foundry `gm/Id` LUTs
//!   $(L, V_{gs}, V_{ds}, V_{sb})$.
//! - [`SparseChebyshevGrid`] uses the exact Smolyak combination technique over nested
//!   1D Chebyshev–Gauss–Lobatto grids to interpolate 2D–8D smooth surfaces (e.g. PVT
//!   corners $V_{DD} \times T \times L \times W$) with dramatically fewer evaluations
//!   than a full tensor grid and exact analytical gradients.
//!
//! Pure `#![no_std]` (`alloc`-backed) with `#![forbid(unsafe_code)]`.

use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Arithmetic as _, Elementary as _, Float as _};

use super::cell::locate;
use super::cubic::slopes as pchip_1d;
use super::{Axis, Boundary, Cursor, Data, Error, Samples, finite, validate};

#[inline]
fn hermite_basis(t: f64, r: f64) -> [f64; 4] {
    let t2 = t * t;
    let r2 = r * r;
    [(1.0 + 2.0 * t) * r2, t2 * (1.0 + 2.0 * r), t * r2, -t2 * r]
}

#[inline]
fn hermite_basis_deriv(t: f64, r: f64) -> [f64; 4] {
    let s = 6.0 * t * r;
    [-s, s, r * (1.0 - 3.0 * t), t * (3.0 * t - 2.0)]
}

#[inline]
fn dot4(a: [f64; 4], b: [f64; 4]) -> f64 {
    a[0].mul_add(b[0], a[1].mul_add(b[1], a[2].mul_add(b[2], a[3] * b[3])))
}

#[inline]
fn mat_vec4(m: &[[f64; 4]; 4], v: [f64; 4]) -> [f64; 4] {
    [dot4(m[0], v), dot4(m[1], v), dot4(m[2], v), dot4(m[3], v)]
}

/// Tighten 1D PCHIP slopes along one grid slice so that every edge's Bernstein
/// control points satisfy $b_0 \le b_1 \le b_2 \le b_3$ (for increasing segments)
/// or $b_0 \ge b_1 \ge b_2 \ge b_3$ (for decreasing segments), i.e. $\alpha + \beta \le 3$,
/// and optionally satisfy strict positivity ($b_1 \ge 0, b_2 \ge 0$).
fn enforce_bernstein_edge_slopes(
    knots: impl Fn(usize) -> f64,
    vals: impl Fn(usize) -> f64,
    n: usize,
    slopes: &mut [f64],
    enforce_positivity: bool,
) {
    // First pass: clamp each segment's endpoints so (d0 + d1) / secant <= 3 (convex-hull
    // monotone Bézier control polygon b_0 <= b_1 <= b_2 <= b_3).
    for i in 0..(n - 1) {
        let h = knots(i + 1) - knots(i);
        let f0 = vals(i);
        let f1 = vals(i + 1);
        let df = f1 - f0;

        if df == 0.0 {
            slopes[i] = 0.0;
            slopes[i + 1] = 0.0;
            continue;
        }

        let sec = df / h;

        if slopes[i] * sec < 0.0 {
            slopes[i] = 0.0;
        }

        if slopes[i + 1] * sec < 0.0 {
            slopes[i + 1] = 0.0;
        }

        let a = slopes[i] / sec;
        let b = slopes[i + 1] / sec;
        let sum = a + b;

        if sum > 3.0 {
            let scale = 3.0 / sum;
            slopes[i] *= scale;
            slopes[i + 1] *= scale;
        }

        if enforce_positivity {
            // b1 = f0 + (h/3)*s0 >= 0 => s0 >= -3*f0/h; b2 = f1 - (h/3)*s1 >= 0 => s1 <= 3*f1/h.
            let min_s0 = -3.0 * f0 / h;
            let max_s1 = 3.0 * f1 / h;

            if slopes[i] < min_s0 {
                slopes[i] = min_s0;
            }

            if slopes[i + 1] > max_s1 {
                slopes[i + 1] = max_s1;
            }
        }
    }
}

/// Intersect the feasible Bernstein interval `[lo, hi]` for the mixed derivative
/// $f_{uv}$ at one corner of a 2D cell `[0, hx] × [0, hy]` so that the interior
/// Bézier control point $b_{\text{int}}$ preserves both cell monotonicity and
/// convex-hull range bounds (and positivity when requested).
#[allow(clippy::too_many_arguments)]
fn clamp_2d_corner_twist(
    f00: f64,
    f10: f64,
    f01: f64,
    f11: f64,
    fx00: f64,
    fy00: f64,
    fx10: f64,
    fy01: f64,
    hx: f64,
    hy: f64,
    sign_x: f64,
    sign_y: f64,
    enforce_positivity: bool,
    lo: &mut f64,
    hi: &mut f64,
) {
    // At corner (0, 0) in local oriented coordinates (sign_x, sign_y in {-1, +1}):
    // Let p00 = f00, p10 = f00 + (hx/3)*sign_x*fx00, p01 = f00 + (hy/3)*sign_y*fy00.
    // The interior Bézier control point is:
    //   b_int = p10 + p01 - p00 + (hx * hy / 9) * (sign_x * sign_y) * fxy.
    let p10 = f00 + (hx / 3.0) * sign_x * fx00;
    let p01 = f00 + (hy / 3.0) * sign_y * fy00;
    let p20 = f10 - (hx / 3.0) * sign_x * fx10;
    let p02 = f01 - (hy / 3.0) * sign_y * fy01;
    let base = p10 + p01 - f00;

    let mut b_min = f00.min(f10).min(f01).min(f11);
    let mut b_max = f00.max(f10).max(f01).max(f11);

    if enforce_positivity {
        b_min = b_min.max(0.0);
    }

    // If both x-edges of the cell share the same monotonicity direction:
    let dx0 = f10 - f00;
    let dx1 = f11 - f01;

    if dx0 >= 0.0 && dx1 >= 0.0 {
        b_min = b_min.max(p01);
        b_max = b_max.min(f11.max(p20));
    } else if dx0 <= 0.0 && dx1 <= 0.0 {
        b_max = b_max.min(p01);
        b_min = b_min.min(b_max).max(f11.min(p20));
    }

    // If both y-edges of the cell share the same monotonicity direction:
    let dy0 = f01 - f00;
    let dy1 = f11 - f10;

    if dy0 >= 0.0 && dy1 >= 0.0 {
        b_min = b_min.max(p10);
        b_max = b_max.min(f11.max(p02));
    } else if dy0 <= 0.0 && dy1 <= 0.0 {
        b_max = b_max.min(p10);
        b_min = b_min.min(b_max).max(f11.min(p02));
    }

    // Also constrain b_int against the midpoint average of opposite edge control points
    // so neighboring interior control points (b11, b21) and (b11, b12) stay ordered!
    if dx0 >= 0.0 && dx1 >= 0.0 && dy0 >= 0.0 && dy1 >= 0.0 {
        // Monotone increasing in both axes: require b11 <= 0.5 * (b01 + b31) and <= 0.5 * (b10 + b13),
        // or tightly inside [max(p10, p01), min(p20 + dy1/3, p02 + dx1/3, f11)].
        let upper_x = p20 + (f11 - f10) / 3.0;
        let upper_y = p02 + (f11 - f01) / 3.0;
        b_max = b_max.min(upper_x.max(b_min)).min(upper_y.max(b_min));
    } else if dx0 <= 0.0 && dx1 <= 0.0 && dy0 <= 0.0 && dy1 <= 0.0 {
        let lower_x = p20 + (f11 - f10) / 3.0;
        let lower_y = p02 + (f11 - f01) / 3.0;
        b_min = b_min.max(lower_x.min(b_max)).max(lower_y.min(b_max));
    }

    let coeff = (hx * hy / 9.0) * (sign_x * sign_y);

    if coeff > 0.0 {
        *lo = (*lo).max((b_min - base) / coeff);
        *hi = (*hi).min((b_max - base) / coeff);
    } else {
        *lo = (*lo).max((b_max - base) / coeff);
        *hi = (*hi).min((b_min - base) / coeff);
    }
}

struct Monotone2dDerivs {
    fx: Vec<f64>,
    fy: Vec<f64>,
    fxy: Vec<f64>,
}

/// Compute strictly shape-preserving `(fx, fy, fxy)` on a 2D slice of shape `nx × ny`.
#[allow(clippy::too_many_arguments)]
fn compute_monotone_2d_derivatives(
    nx: usize,
    ny: usize,
    kx: impl Fn(usize) -> f64,
    ky: impl Fn(usize) -> f64,
    val: impl Fn(usize, usize) -> f64,
    periodic_x: bool,
    periodic_y: bool,
    enforce_positivity: bool,
) -> Result<Monotone2dDerivs, Error> {
    let total = nx * ny;
    let mut fx = vec![0.0_f64; total];
    let mut fy = vec![0.0_f64; total];

    for j in 0..ny {
        let mut col = pchip_1d(nx, &kx, |i| val(i, j), periodic_x)?;
        enforce_bernstein_edge_slopes(&kx, |i| val(i, j), nx, &mut col, enforce_positivity);

        for (i, &s) in col.iter().enumerate() {
            fx[i * ny + j] = s;
        }
    }

    for i in 0..nx {
        let mut row = pchip_1d(ny, &ky, |j| val(i, j), periodic_y)?;
        enforce_bernstein_edge_slopes(&ky, |j| val(i, j), ny, &mut row, enforce_positivity);
        fy[i * ny..(i + 1) * ny].copy_from_slice(&row);
    }

    // Symmetrized cross-derivative candidate: average of PCHIP d/dy(fx) and d/dx(fy).
    let mut fxy_y = vec![0.0_f64; total];

    for i in 0..nx {
        let row = pchip_1d(ny, &ky, |j| fx[i * ny + j], periodic_y)?;
        fxy_y[i * ny..(i + 1) * ny].copy_from_slice(&row);
    }

    let mut fxy = vec![0.0_f64; total];

    for j in 0..ny {
        let col = pchip_1d(nx, &kx, |i| fy[i * ny + j], periodic_x)?;

        for (i, &s) in col.iter().enumerate() {
            let idx = i * ny + j;
            fxy[idx] = fxy_y[idx].midpoint(s);
        }
    }

    // Clamp every knot's mixed derivative fxy[i, j] into the intersection of its
    // incident cells' Bernstein monotonicity & range boxes.
    for i in 0..nx {
        for j in 0..ny {
            let idx = i * ny + j;
            let mut lo = f64::NEG_INFINITY;
            let mut hi = f64::INFINITY;

            // Cell (i, j) -> (+1, +1)
            if i + 1 < nx && j + 1 < ny {
                clamp_2d_corner_twist(
                    val(i, j),
                    val(i + 1, j),
                    val(i, j + 1),
                    val(i + 1, j + 1),
                    fx[idx],
                    fy[idx],
                    fx[(i + 1) * ny + j],
                    fy[i * ny + (j + 1)],
                    kx(i + 1) - kx(i),
                    ky(j + 1) - ky(j),
                    1.0,
                    1.0,
                    enforce_positivity,
                    &mut lo,
                    &mut hi,
                );
            }

            // Cell (i - 1, j) -> (-1, +1)
            if i > 0 && j + 1 < ny {
                clamp_2d_corner_twist(
                    val(i, j),
                    val(i - 1, j),
                    val(i, j + 1),
                    val(i - 1, j + 1),
                    fx[idx],
                    fy[idx],
                    fx[(i - 1) * ny + j],
                    fy[i * ny + (j + 1)],
                    kx(i) - kx(i - 1),
                    ky(j + 1) - ky(j),
                    -1.0,
                    1.0,
                    enforce_positivity,
                    &mut lo,
                    &mut hi,
                );
            }

            // Cell (i, j - 1) -> (+1, -1)
            if i + 1 < nx && j > 0 {
                clamp_2d_corner_twist(
                    val(i, j),
                    val(i + 1, j),
                    val(i, j - 1),
                    val(i + 1, j - 1),
                    fx[idx],
                    fy[idx],
                    fx[(i + 1) * ny + j],
                    fy[i * ny + (j - 1)],
                    kx(i + 1) - kx(i),
                    ky(j) - ky(j - 1),
                    1.0,
                    -1.0,
                    enforce_positivity,
                    &mut lo,
                    &mut hi,
                );
            }

            // Cell (i - 1, j - 1) -> (-1, -1)
            if i > 0 && j > 0 {
                clamp_2d_corner_twist(
                    val(i, j),
                    val(i - 1, j),
                    val(i, j - 1),
                    val(i - 1, j - 1),
                    fx[idx],
                    fy[idx],
                    fx[(i - 1) * ny + j],
                    fy[i * ny + (j - 1)],
                    kx(i) - kx(i - 1),
                    ky(j) - ky(j - 1),
                    -1.0,
                    -1.0,
                    enforce_positivity,
                    &mut lo,
                    &mut hi,
                );
            }

            if lo <= hi {
                fxy[idx] = fxy[idx].clamp(lo, hi);
            } else {
                // Conflicting incident cells: fall back to midpoint / zero twist.
                fxy[idx] = 0.0;
            }
        }
    }

    if fxy.iter().any(|v| !v.is_finite()) {
        return Err(Error::NonFinite);
    }

    Ok(Monotone2dDerivs { fx, fy, fxy })
}

/// Strictly shape-preserving $C^1$ 2D monotone bicubic Hermite lookup table
/// (Carlson–Fritsch / Bernstein–Bézier clamped), with exact analytical gradients
/// and optional strict positivity enforcement ($f \ge 0$ everywhere).
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct MonotoneBicubicGrid {
    data: Data<2>,
    fx: Vec<f64>,
    fy: Vec<f64>,
    fxy: Vec<f64>,
    enforce_positivity: bool,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for MonotoneBicubicGrid {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        struct RawMonotone2d {
            data: Data<2>,
            fx: Vec<f64>,
            fy: Vec<f64>,
            fxy: Vec<f64>,
            enforce_positivity: bool,
        }

        let raw = RawMonotone2d::deserialize(deserializer)?;
        validate(&raw.data).map_err(serde::de::Error::custom)?;

        if raw.enforce_positivity && raw.data.values.iter().any(|&v| v < 0.0) {
            return Err(serde::de::Error::custom(
                "MonotoneBicubicGrid with enforce_positivity contains negative sample",
            ));
        }

        let expected = raw.data.values.len();

        if raw.fx.len() != expected
            || raw.fy.len() != expected
            || raw.fxy.len() != expected
            || !raw.fx.iter().all(|v| v.is_finite())
            || !raw.fy.iter().all(|v| v.is_finite())
            || !raw.fxy.iter().all(|v| v.is_finite())
        {
            return Err(serde::de::Error::custom(
                "MonotoneBicubicGrid derivative tables are invalid or non-finite",
            ));
        }

        Ok(Self {
            data: raw.data,
            fx: raw.fx,
            fy: raw.fy,
            fxy: raw.fxy,
            enforce_positivity: raw.enforce_positivity,
        })
    }
}

impl MonotoneBicubicGrid {
    /// Construct a shape-preserving 2D monotone bicubic Hermite table.
    ///
    /// When `enforce_positivity` is `true`, all sample values must be $\ge 0$,
    /// and every partial and mixed derivative is additionally clamped so the
    /// Bernstein control net stays non-negative everywhere.
    ///
    /// # Errors
    ///
    /// Rejects invalid axes, mismatched sample counts, non-finite values, open
    /// periodic seams, or negative samples when `enforce_positivity` is `true`.
    pub fn new(axes: [Axis; 2], values: Vec<f64>, enforce_positivity: bool) -> Result<Self, Error> {
        let data = Data { axes, values };
        validate(&data)?;

        if enforce_positivity && let Some(index) = data.values.iter().position(|&v| v < 0.0) {
            return Err(Error::NonFiniteSample { index });
        }

        let nx = data.count(0);
        let ny = data.count(1);
        let Monotone2dDerivs { fx, fy, fxy } = compute_monotone_2d_derivatives(
            nx,
            ny,
            |i| data.knot(0, i),
            |j| data.knot(1, j),
            |i, j| data.value(i * ny + j),
            data.boundary(0) == Boundary::Periodic,
            data.boundary(1) == Boundary::Periodic,
            enforce_positivity,
        )?;

        Ok(Self {
            data,
            fx,
            fy,
            fxy,
            enforce_positivity,
        })
    }

    /// Borrow underlying sample data.
    #[inline]
    #[must_use]
    pub const fn data(&self) -> &Data<2> {
        &self.data
    }

    /// Whether positivity clamping was enabled at construction.
    #[inline]
    #[must_use]
    pub const fn enforces_positivity(&self) -> bool {
        self.enforce_positivity
    }

    /// Inclusive `(min, max)` knot range for each axis.
    #[inline]
    #[must_use]
    pub fn domains(&self) -> [(f64, f64); 2] {
        [
            (
                self.data.knot(0, 0),
                self.data.knot(0, self.data.count(0) - 1),
            ),
            (
                self.data.knot(1, 0),
                self.data.knot(1, self.data.count(1) - 1),
            ),
        ]
    }

    /// Interpolate the 2D table value at `[x, y]` with zero heap allocation.
    ///
    /// # Errors
    ///
    /// Rejects non-finite coordinates or out-of-domain queries under `Boundary::Reject`.
    #[inline]
    pub fn sample(&self, point: [f64; 2]) -> Result<f64, Error> {
        self.sample_with_cursor(point, &mut Cursor::default())
    }

    /// Interpolate at `[x, y]`, reusing a 2D cell cursor.
    ///
    /// # Errors
    ///
    /// Rejects non-finite coordinates or out-of-domain queries under `Boundary::Reject`.
    #[inline]
    pub fn sample_with_cursor(
        &self,
        point: [f64; 2],
        cursor: &mut Cursor<2>,
    ) -> Result<f64, Error> {
        let (val, _) = self.evaluate::<false>(point, cursor)?;
        finite(val)
    }

    /// Evaluate `(value, [∂f/∂x, ∂f/∂y])` analytically at `[x, y]`.
    ///
    /// # Errors
    ///
    /// Rejects non-finite coordinates or out-of-domain queries under `Boundary::Reject`.
    #[inline]
    pub fn sample_with_gradient(&self, point: [f64; 2]) -> Result<(f64, [f64; 2]), Error> {
        self.sample_with_gradient_and_cursor(point, &mut Cursor::default())
    }

    /// Evaluate `(value, [∂f/∂x, ∂f/∂y])` analytically, reusing a 2D cell cursor.
    ///
    /// # Errors
    ///
    /// Rejects non-finite coordinates or out-of-domain queries under `Boundary::Reject`.
    #[inline]
    pub fn sample_with_gradient_and_cursor(
        &self,
        point: [f64; 2],
        cursor: &mut Cursor<2>,
    ) -> Result<(f64, [f64; 2]), Error> {
        let (val, grad) = self.evaluate::<true>(point, cursor)?;

        if !grad[0].is_finite() || !grad[1].is_finite() {
            return Err(Error::NonFinite);
        }

        Ok((finite(val)?, grad))
    }

    #[inline]
    fn evaluate<const GRAD: bool>(
        &self,
        point: [f64; 2],
        cursor: &mut Cursor<2>,
    ) -> Result<(f64, [f64; 2]), Error> {
        let cx = locate(&self.data, 0, point[0], &mut cursor.0[0])?;
        let cy = locate(&self.data, 1, point[1], &mut cursor.0[1])?;

        let ny = self.data.count(1);
        let i00 = cx.i * ny + cy.i;
        let i01 = i00 + 1;
        let i10 = (cx.i + 1) * ny + cy.i;
        let i11 = i10 + 1;

        let hx = cx.h;
        let hy = cy.h;

        let m = [
            [
                self.data.value(i00),
                self.data.value(i01),
                hy * self.fy[i00],
                hy * self.fy[i01],
            ],
            [
                self.data.value(i10),
                self.data.value(i11),
                hy * self.fy[i10],
                hy * self.fy[i11],
            ],
            [
                hx * self.fx[i00],
                hx * self.fx[i01],
                hx * hy * self.fxy[i00],
                hx * hy * self.fxy[i01],
            ],
            [
                hx * self.fx[i10],
                hx * self.fx[i11],
                hx * hy * self.fxy[i10],
                hx * hy * self.fxy[i11],
            ],
        ];

        let (u, ru) = cx.unit_pair();
        let (v, rv) = cy.unit_pair();
        let hu = hermite_basis(u, ru);
        let hv = hermite_basis(v, rv);
        let mv = mat_vec4(&m, hv);
        let mut val = dot4(hu, mv);

        let ext_x = cx.extension_offset();
        let ext_y = cy.extension_offset();

        if !GRAD && ext_x.is_none() && ext_y.is_none() {
            return Ok((val, [0.0, 0.0]));
        }

        let dhu = hermite_basis_deriv(u, ru);
        let dhv = hermite_basis_deriv(v, rv);
        let mdv = mat_vec4(&m, dhv);

        let mut gx = dot4(dhu, mv) / hx;
        let mut gy = dot4(hu, mdv) / hy;

        match (ext_x, ext_y) {
            (Some(dx), None) => {
                val = dx.mul_add(gx, val);

                if GRAD {
                    let gxy = dot4(dhu, mdv) / (hx * hy);
                    gy = dx.mul_add(gxy, gy);
                }
            }
            (None, Some(dy)) => {
                val = dy.mul_add(gy, val);

                if GRAD {
                    let gxy = dot4(dhu, mdv) / (hx * hy);
                    gx = dy.mul_add(gxy, gx);
                }
            }
            (Some(dx), Some(dy)) => {
                val = dy.mul_add(gy, dx.mul_add(gx, val));
            }
            (None, None) => {}
        }

        if cx.clamped {
            gx = 0.0;
        }

        if cy.clamped {
            gy = 0.0;
        }

        Ok((val, [gx, gy]))
    }
}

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
                nx,
                ny,
                |i| data.knot(0, i),
                |j| data.knot(1, j),
                |i, j| data.value(idx(i, j, k)),
                px,
                py,
                enforce_positivity,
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
                nx,
                nz,
                |i| data.knot(0, i),
                |k| data.knot(2, k),
                |i, k| data.value(idx(i, j, k)),
                px,
                pz,
                enforce_positivity,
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
                ny,
                nz,
                |j| data.knot(1, j),
                |k| data.knot(2, k),
                |j, k| data.value(idx(i, j, k)),
                py,
                pz,
                enforce_positivity,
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
        self.sample_with_cursor(point, &mut Cursor::default())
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
        let (val, _) = self.evaluate::<false>(point, cursor)?;
        finite(val)
    }

    /// Evaluate `(value, [∂f/∂x, ∂f/∂y, ∂f/∂z])` analytically at `[x, y, z]`.
    ///
    /// # Errors
    ///
    /// Rejects non-finite coordinates or out-of-domain queries under `Boundary::Reject`.
    #[inline]
    pub fn sample_with_gradient(&self, point: [f64; 3]) -> Result<(f64, [f64; 3]), Error> {
        self.sample_with_gradient_and_cursor(point, &mut Cursor::default())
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
        let (val, grad) = self.evaluate::<true>(point, cursor)?;

        if !grad[0].is_finite() || !grad[1].is_finite() || !grad[2].is_finite() {
            return Err(Error::NonFinite);
        }

        Ok((finite(val)?, grad))
    }

    #[inline]
    fn evaluate<const GRAD: bool>(
        &self,
        point: [f64; 3],
        cursor: &mut Cursor<3>,
    ) -> Result<(f64, [f64; 3]), Error> {
        let cx = locate(&self.data, 0, point[0], &mut cursor.0[0])?;
        let cy = locate(&self.data, 1, point[1], &mut cursor.0[1])?;
        let cz = locate(&self.data, 2, point[2], &mut cursor.0[2])?;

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

/// Evaluate one 4D corner's 11 non-zero Hermite terms (value, 4 first partials,
/// and 6 face mixed partials) against the four axes' `(value_weight, slope_weight)`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn eval_corner_4d(
    t: &[f64; 11],
    w0: f64,
    s0: f64,
    w1: f64,
    s1: f64,
    w2: f64,
    s2: f64,
    w3: f64,
    s3: f64,
) -> f64 {
    let w23 = w2 * w3;
    let w123 = w1 * w23;
    let w023 = w0 * w23;
    let w01 = w0 * w1;

    t[0] * (w0 * w123)
        + t[1] * (s0 * w123)
        + t[2] * (s1 * w023)
        + t[3] * (w01 * s2 * w3)
        + t[4] * (w01 * w2 * s3)
        + t[5] * (s0 * s1 * w23)
        + t[6] * (s0 * w1 * s2 * w3)
        + t[7] * (s0 * w1 * w2 * s3)
        + t[8] * (w0 * s1 * s2 * w3)
        + t[9] * (w0 * s1 * w2 * s3)
        + t[10] * (w01 * s2 * s3)
}

/// Strictly shape-preserving $C^1$ 4D monotone quadricubic Hermite lookup table
/// with exact analytical gradients `[∂f/∂x0, ∂f/∂x1, ∂f/∂x2, ∂f/∂x3]` and
/// optional strict positivity enforcement ($f \ge 0$ everywhere) — designed for
/// 4D foundry `gm/Id` device LUTs $(L, V_{gs}, V_{ds}, V_{sb})$ and Verilog-A
/// `$table_model` evaluation.
///
/// Flattened sample layout uses axis 3 varying fastest:
/// `idx(i0, i1, i2, i3) = ((i0 * n1 + i1) * n2 + i2) * n3 + i3`.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct MonotoneQuadricubicGrid {
    data: Data<4>,
    f0: Vec<f64>,
    f1: Vec<f64>,
    f2: Vec<f64>,
    f3: Vec<f64>,
    f01: Vec<f64>,
    f02: Vec<f64>,
    f03: Vec<f64>,
    f12: Vec<f64>,
    f13: Vec<f64>,
    f23: Vec<f64>,
    enforce_positivity: bool,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for MonotoneQuadricubicGrid {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        struct RawMonotone4d {
            data: Data<4>,
            f0: Vec<f64>,
            f1: Vec<f64>,
            f2: Vec<f64>,
            f3: Vec<f64>,
            f01: Vec<f64>,
            f02: Vec<f64>,
            f03: Vec<f64>,
            f12: Vec<f64>,
            f13: Vec<f64>,
            f23: Vec<f64>,
            enforce_positivity: bool,
        }

        let raw = RawMonotone4d::deserialize(deserializer)?;
        validate(&raw.data).map_err(serde::de::Error::custom)?;

        if raw.enforce_positivity && raw.data.values.iter().any(|&v| v < 0.0) {
            return Err(serde::de::Error::custom(
                "MonotoneQuadricubicGrid with enforce_positivity contains negative sample",
            ));
        }

        let expected = raw.data.values.len();
        let all_valid = [
            &raw.f0, &raw.f1, &raw.f2, &raw.f3, &raw.f01, &raw.f02, &raw.f03, &raw.f12, &raw.f13,
            &raw.f23,
        ]
        .iter()
        .all(|buf| buf.len() == expected && buf.iter().all(|v| v.is_finite()));

        if !all_valid {
            return Err(serde::de::Error::custom(
                "MonotoneQuadricubicGrid derivative tables are invalid or non-finite",
            ));
        }

        Ok(Self {
            data: raw.data,
            f0: raw.f0,
            f1: raw.f1,
            f2: raw.f2,
            f3: raw.f3,
            f01: raw.f01,
            f02: raw.f02,
            f03: raw.f03,
            f12: raw.f12,
            f13: raw.f13,
            f23: raw.f23,
            enforce_positivity: raw.enforce_positivity,
        })
    }
}

impl MonotoneQuadricubicGrid {
    /// Construct a shape-preserving 4D monotone quadricubic Hermite table.
    ///
    /// Computes Bernstein-monotone 1st partials `(f0, f1, f2, f3)` along all 4
    /// axes and face-clamped 2nd mixed partials `(f01, f02, f03, f12, f13, f23)`
    /// across all 6 coordinate planes (with 3rd/4th mixed partials set to `0`
    /// for oscillation-free shape preservation and fast zero-allocation lookup).
    ///
    /// # Errors
    ///
    /// Rejects invalid axes, mismatched sample counts, non-finite values, open
    /// periodic seams, or negative samples when `enforce_positivity` is `true`.
    pub fn new(axes: [Axis; 4], values: Vec<f64>, enforce_positivity: bool) -> Result<Self, Error> {
        let data = Data { axes, values };
        validate(&data)?;

        if enforce_positivity && let Some(index) = data.values.iter().position(|&v| v < 0.0) {
            return Err(Error::NonFiniteSample { index });
        }

        let n0 = data.count(0);
        let n1 = data.count(1);
        let n2 = data.count(2);
        let n3 = data.count(3);
        let total = n0 * n1 * n2 * n3;
        let idx = |i0: usize, i1: usize, i2: usize, i3: usize| ((i0 * n1 + i1) * n2 + i2) * n3 + i3;

        let p0 = data.boundary(0) == Boundary::Periodic;
        let p1 = data.boundary(1) == Boundary::Periodic;
        let p2 = data.boundary(2) == Boundary::Periodic;
        let p3 = data.boundary(3) == Boundary::Periodic;

        let mut f0 = vec![0.0_f64; total];
        let mut f1 = vec![0.0_f64; total];
        let mut f2 = vec![0.0_f64; total];
        let mut f3 = vec![0.0_f64; total];
        let mut f01 = vec![0.0_f64; total];
        let mut f02 = vec![0.0_f64; total];
        let mut f03 = vec![0.0_f64; total];
        let mut f12 = vec![0.0_f64; total];
        let mut f13 = vec![0.0_f64; total];
        let mut f23 = vec![0.0_f64; total];

        // 1st partials along axes 0, 1, 2, 3.
        for i1 in 0..n1 {
            for i2 in 0..n2 {
                for i3 in 0..n3 {
                    let mut col = pchip_1d(
                        n0,
                        |i| data.knot(0, i),
                        |i| data.value(idx(i, i1, i2, i3)),
                        p0,
                    )?;
                    enforce_bernstein_edge_slopes(
                        |i| data.knot(0, i),
                        |i| data.value(idx(i, i1, i2, i3)),
                        n0,
                        &mut col,
                        enforce_positivity,
                    );

                    for (i0, &s) in col.iter().enumerate() {
                        f0[idx(i0, i1, i2, i3)] = s;
                    }
                }
            }
        }

        for i0 in 0..n0 {
            for i2 in 0..n2 {
                for i3 in 0..n3 {
                    let mut col = pchip_1d(
                        n1,
                        |j| data.knot(1, j),
                        |j| data.value(idx(i0, j, i2, i3)),
                        p1,
                    )?;
                    enforce_bernstein_edge_slopes(
                        |j| data.knot(1, j),
                        |j| data.value(idx(i0, j, i2, i3)),
                        n1,
                        &mut col,
                        enforce_positivity,
                    );

                    for (i1, &s) in col.iter().enumerate() {
                        f1[idx(i0, i1, i2, i3)] = s;
                    }
                }
            }
        }

        for i0 in 0..n0 {
            for i1 in 0..n1 {
                for i3 in 0..n3 {
                    let mut col = pchip_1d(
                        n2,
                        |k| data.knot(2, k),
                        |k| data.value(idx(i0, i1, k, i3)),
                        p2,
                    )?;
                    enforce_bernstein_edge_slopes(
                        |k| data.knot(2, k),
                        |k| data.value(idx(i0, i1, k, i3)),
                        n2,
                        &mut col,
                        enforce_positivity,
                    );

                    for (i2, &s) in col.iter().enumerate() {
                        f2[idx(i0, i1, i2, i3)] = s;
                    }
                }
            }
        }

        for i0 in 0..n0 {
            for i1 in 0..n1 {
                for i2 in 0..n2 {
                    let mut col = pchip_1d(
                        n3,
                        |l| data.knot(3, l),
                        |l| data.value(idx(i0, i1, i2, l)),
                        p3,
                    )?;
                    enforce_bernstein_edge_slopes(
                        |l| data.knot(3, l),
                        |l| data.value(idx(i0, i1, i2, l)),
                        n3,
                        &mut col,
                        enforce_positivity,
                    );

                    for (i3, &s) in col.iter().enumerate() {
                        f3[idx(i0, i1, i2, i3)] = s;
                    }
                }
            }
        }

        // Face-clamped 2nd mixed partials on all 6 coordinate planes.
        for i2 in 0..n2 {
            for i3 in 0..n3 {
                let slice = compute_monotone_2d_derivatives(
                    n0,
                    n1,
                    |i| data.knot(0, i),
                    |j| data.knot(1, j),
                    |i, j| data.value(idx(i, j, i2, i3)),
                    p0,
                    p1,
                    enforce_positivity,
                )?
                .fxy;

                for i0 in 0..n0 {
                    for i1 in 0..n1 {
                        f01[idx(i0, i1, i2, i3)] = slice[i0 * n1 + i1];
                    }
                }
            }
        }

        for i1 in 0..n1 {
            for i3 in 0..n3 {
                let slice = compute_monotone_2d_derivatives(
                    n0,
                    n2,
                    |i| data.knot(0, i),
                    |k| data.knot(2, k),
                    |i, k| data.value(idx(i, i1, k, i3)),
                    p0,
                    p2,
                    enforce_positivity,
                )?
                .fxy;

                for i0 in 0..n0 {
                    for i2 in 0..n2 {
                        f02[idx(i0, i1, i2, i3)] = slice[i0 * n2 + i2];
                    }
                }
            }
        }

        for i1 in 0..n1 {
            for i2 in 0..n2 {
                let slice = compute_monotone_2d_derivatives(
                    n0,
                    n3,
                    |i| data.knot(0, i),
                    |l| data.knot(3, l),
                    |i, l| data.value(idx(i, i1, i2, l)),
                    p0,
                    p3,
                    enforce_positivity,
                )?
                .fxy;

                for i0 in 0..n0 {
                    for i3 in 0..n3 {
                        f03[idx(i0, i1, i2, i3)] = slice[i0 * n3 + i3];
                    }
                }
            }
        }

        for i0 in 0..n0 {
            for i3 in 0..n3 {
                let slice = compute_monotone_2d_derivatives(
                    n1,
                    n2,
                    |j| data.knot(1, j),
                    |k| data.knot(2, k),
                    |j, k| data.value(idx(i0, j, k, i3)),
                    p1,
                    p2,
                    enforce_positivity,
                )?
                .fxy;

                for i1 in 0..n1 {
                    for i2 in 0..n2 {
                        f12[idx(i0, i1, i2, i3)] = slice[i1 * n2 + i2];
                    }
                }
            }
        }

        for i0 in 0..n0 {
            for i2 in 0..n2 {
                let slice = compute_monotone_2d_derivatives(
                    n1,
                    n3,
                    |j| data.knot(1, j),
                    |l| data.knot(3, l),
                    |j, l| data.value(idx(i0, j, i2, l)),
                    p1,
                    p3,
                    enforce_positivity,
                )?
                .fxy;

                for i1 in 0..n1 {
                    for i3 in 0..n3 {
                        f13[idx(i0, i1, i2, i3)] = slice[i1 * n3 + i3];
                    }
                }
            }
        }

        for i0 in 0..n0 {
            for i1 in 0..n1 {
                let slice = compute_monotone_2d_derivatives(
                    n2,
                    n3,
                    |k| data.knot(2, k),
                    |l| data.knot(3, l),
                    |k, l| data.value(idx(i0, i1, k, l)),
                    p2,
                    p3,
                    enforce_positivity,
                )?
                .fxy;

                for i2 in 0..n2 {
                    for i3 in 0..n3 {
                        f23[idx(i0, i1, i2, i3)] = slice[i2 * n3 + i3];
                    }
                }
            }
        }

        Ok(Self {
            data,
            f0,
            f1,
            f2,
            f3,
            f01,
            f02,
            f03,
            f12,
            f13,
            f23,
            enforce_positivity,
        })
    }

    /// Borrow underlying 4D sample data.
    #[inline]
    #[must_use]
    pub const fn data(&self) -> &Data<4> {
        &self.data
    }

    /// Whether positivity clamping was enabled at construction.
    #[inline]
    #[must_use]
    pub const fn enforces_positivity(&self) -> bool {
        self.enforce_positivity
    }

    /// Inclusive `(min, max)` knot range for each axis.
    #[inline]
    #[must_use]
    pub fn domains(&self) -> [(f64, f64); 4] {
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
            (
                self.data.knot(3, 0),
                self.data.knot(3, self.data.count(3) - 1),
            ),
        ]
    }

    /// Interpolate the 4D table value at `[x0, x1, x2, x3]` with zero heap allocation.
    ///
    /// # Errors
    ///
    /// Rejects non-finite coordinates or out-of-domain queries under `Boundary::Reject`.
    #[inline]
    pub fn sample(&self, point: [f64; 4]) -> Result<f64, Error> {
        self.sample_with_cursor(point, &mut Cursor::default())
    }

    /// Interpolate at `[x0, x1, x2, x3]`, reusing a 4D cell cursor.
    ///
    /// # Errors
    ///
    /// Rejects non-finite coordinates or out-of-domain queries under `Boundary::Reject`.
    #[inline]
    pub fn sample_with_cursor(
        &self,
        point: [f64; 4],
        cursor: &mut Cursor<4>,
    ) -> Result<f64, Error> {
        let (val, _) = self.evaluate::<false>(point, cursor)?;
        finite(val)
    }

    /// Evaluate `(value, [∂f/∂x0, ∂f/∂x1, ∂f/∂x2, ∂f/∂x3])` analytically at `[x0, x1, x2, x3]`.
    ///
    /// # Errors
    ///
    /// Rejects non-finite coordinates or out-of-domain queries under `Boundary::Reject`.
    #[inline]
    pub fn sample_with_gradient(&self, point: [f64; 4]) -> Result<(f64, [f64; 4]), Error> {
        self.sample_with_gradient_and_cursor(point, &mut Cursor::default())
    }

    /// Evaluate `(value, [∂f/∂x0, ∂f/∂x1, ∂f/∂x2, ∂f/∂x3])` analytically, reusing a 4D cursor.
    ///
    /// # Errors
    ///
    /// Rejects non-finite coordinates or out-of-domain queries under `Boundary::Reject`.
    #[inline]
    pub fn sample_with_gradient_and_cursor(
        &self,
        point: [f64; 4],
        cursor: &mut Cursor<4>,
    ) -> Result<(f64, [f64; 4]), Error> {
        let (val, grad) = self.evaluate::<true>(point, cursor)?;

        if grad.iter().any(|g| !g.is_finite()) {
            return Err(Error::NonFinite);
        }

        Ok((finite(val)?, grad))
    }

    #[inline]
    fn evaluate<const GRAD: bool>(
        &self,
        point: [f64; 4],
        cursor: &mut Cursor<4>,
    ) -> Result<(f64, [f64; 4]), Error> {
        let c0 = locate(&self.data, 0, point[0], &mut cursor.0[0])?;
        let c1 = locate(&self.data, 1, point[1], &mut cursor.0[1])?;
        let c2 = locate(&self.data, 2, point[2], &mut cursor.0[2])?;
        let c3 = locate(&self.data, 3, point[3], &mut cursor.0[3])?;

        let n1 = self.data.count(1);
        let n2 = self.data.count(2);
        let n3 = self.data.count(3);

        let h0 = c0.h;
        let h1 = c1.h;
        let h2 = c2.h;
        let h3 = c3.h;

        let (u0, r0) = c0.unit_pair();
        let (u1, r1) = c1.unit_pair();
        let (u2, r2) = c2.unit_pair();
        let (u3, r3) = c3.unit_pair();

        let hb0 = hermite_basis(u0, r0);
        let hb1 = hermite_basis(u1, r1);
        let hb2 = hermite_basis(u2, r2);
        let hb3 = hermite_basis(u3, r3);

        let dhb0 = hermite_basis_deriv(u0, r0);
        let dhb1 = hermite_basis_deriv(u1, r1);
        let dhb2 = hermite_basis_deriv(u2, r2);
        let dhb3 = hermite_basis_deriv(u3, r3);

        let need_g0 = GRAD || c0.extension_offset().is_some();
        let need_g1 = GRAD || c1.extension_offset().is_some();
        let need_g2 = GRAD || c2.extension_offset().is_some();
        let need_g3 = GRAD || c3.extension_offset().is_some();

        let mut acc_val = 0.0_f64;
        let mut acc_d0 = 0.0_f64;
        let mut acc_d1 = 0.0_f64;
        let mut acc_d2 = 0.0_f64;
        let mut acc_d3 = 0.0_f64;

        for b0 in 0..2 {
            let i0 = c0.i + b0;
            let w0 = hb0[b0];
            let s0 = hb0[2 + b0];
            let dw0 = dhb0[b0];
            let ds0 = dhb0[2 + b0];

            for b1 in 0..2 {
                let i1 = c1.i + b1;
                let w1 = hb1[b1];
                let s1 = hb1[2 + b1];
                let dw1 = dhb1[b1];
                let ds1 = dhb1[2 + b1];

                for b2 in 0..2 {
                    let i2 = c2.i + b2;
                    let w2 = hb2[b2];
                    let s2 = hb2[2 + b2];
                    let dw2 = dhb2[b2];
                    let ds2 = dhb2[2 + b2];

                    for b3 in 0..2 {
                        let i3 = c3.i + b3;
                        let w3 = hb3[b3];
                        let s3 = hb3[2 + b3];
                        let dw3 = dhb3[b3];
                        let ds3 = dhb3[2 + b3];

                        let flat = ((i0 * n1 + i1) * n2 + i2) * n3 + i3;
                        let t = [
                            self.data.value(flat),
                            h0 * self.f0[flat],
                            h1 * self.f1[flat],
                            h2 * self.f2[flat],
                            h3 * self.f3[flat],
                            h0 * h1 * self.f01[flat],
                            h0 * h2 * self.f02[flat],
                            h0 * h3 * self.f03[flat],
                            h1 * h2 * self.f12[flat],
                            h1 * h3 * self.f13[flat],
                            h2 * h3 * self.f23[flat],
                        ];

                        acc_val += eval_corner_4d(&t, w0, s0, w1, s1, w2, s2, w3, s3);

                        if need_g0 {
                            acc_d0 += eval_corner_4d(&t, dw0, ds0, w1, s1, w2, s2, w3, s3);
                        }

                        if need_g1 {
                            acc_d1 += eval_corner_4d(&t, w0, s0, dw1, ds1, w2, s2, w3, s3);
                        }

                        if need_g2 {
                            acc_d2 += eval_corner_4d(&t, w0, s0, w1, s1, dw2, ds2, w3, s3);
                        }

                        if need_g3 {
                            acc_d3 += eval_corner_4d(&t, w0, s0, w1, s1, w2, s2, dw3, ds3);
                        }
                    }
                }
            }
        }

        let mut g0 = acc_d0 / h0;
        let mut g1 = acc_d1 / h1;
        let mut g2 = acc_d2 / h2;
        let mut g3 = acc_d3 / h3;

        if let Some(d) = c0.extension_offset() {
            acc_val = d.mul_add(g0, acc_val);
        }

        if let Some(d) = c1.extension_offset() {
            acc_val = d.mul_add(g1, acc_val);
        }

        if let Some(d) = c2.extension_offset() {
            acc_val = d.mul_add(g2, acc_val);
        }

        if let Some(d) = c3.extension_offset() {
            acc_val = d.mul_add(g3, acc_val);
        }

        if c0.clamped {
            g0 = 0.0;
        }

        if c1.clamped {
            g1 = 0.0;
        }

        if c2.clamped {
            g2 = 0.0;
        }

        if c3.clamped {
            g3 = 0.0;
        }

        let _ = self.enforce_positivity;

        Ok((acc_val, [g0, g1, g2, g3]))
    }
}

/// Number of nested Chebyshev–Gauss–Lobatto nodes at 1D Smolyak level `level >= 1`:
/// $m(1) = 1$, $m(l) = 2^{l - 1} + 1$ for $l \ge 2$.
#[inline]
const fn cgl_count(level: usize) -> usize {
    if level <= 1 {
        1
    } else {
        (1_usize << (level - 1)) + 1
    }
}

/// Nested 1D CGL node in `[-1, 1]` at level `level >= 1` and index `j`.
#[inline]
fn cgl_unit_node(level: usize, j: usize) -> f64 {
    let m = cgl_count(level);

    if m == 1 {
        0.0
    } else if j == 0 {
        -1.0
    } else if j + 1 == m {
        1.0
    } else {
        -(core::f64::consts::PI * (j as f64) / ((m - 1) as f64)).cos()
    }
}

/// Compute 1D Lagrange basis weights `w[j]` (and optionally derivatives `dw[j]`
/// with respect to unit coordinate `t ∈ [-1, 1]`) at Chebyshev–Gauss–Lobatto
/// nodes of `level >= 1` via exact barycentric weights.
fn cgl_lagrange_weights(level: usize, t: f64, w_out: &mut [f64], dw_out: Option<&mut [f64]>) {
    let m = cgl_count(level);

    if m == 1 {
        w_out[0] = 1.0;

        if let Some(dw) = dw_out {
            dw[0] = 0.0;
        }

        return;
    }

    // Check exact node match.
    for j in 0..m {
        let tj = cgl_unit_node(level, j);

        if (t - tj).abs() <= 1e-15 {
            w_out[..m].fill(0.0);
            w_out[j] = 1.0;

            if let Some(dw) = dw_out {
                let wj = barycentric_cgl_weight(j, m);
                let mut sum_j = 0.0_f64;

                for (k, slot) in dw.iter_mut().enumerate().take(m) {
                    if k != j {
                        let wk = barycentric_cgl_weight(k, m);
                        let term = (wk / wj) / (tj - cgl_unit_node(level, k));
                        *slot = term;
                        sum_j -= term;
                    }
                }

                dw[j] = sum_j;
            }

            return;
        }
    }

    // Barycentric evaluation: L_j(t) = (b_j / (t - t_j)) / sum_k (b_k / (t - t_k)).
    let mut denom = 0.0_f64;
    let mut denom_prime = 0.0_f64;

    for (j, slot) in w_out.iter_mut().enumerate().take(m) {
        let diff = t - cgl_unit_node(level, j);
        let bj = barycentric_cgl_weight(j, m);
        let q = bj / diff;
        *slot = q;
        denom += q;
        denom_prime -= q / diff;
    }

    let inv_d = 1.0 / denom;

    for slot in w_out.iter_mut().take(m) {
        *slot *= inv_d;
    }

    if let Some(dw) = dw_out {
        for (j, slot) in dw.iter_mut().enumerate().take(m) {
            let diff = t - cgl_unit_node(level, j);
            *slot = -w_out[j] * (1.0 / diff + denom_prime * inv_d);
        }
    }
}

#[inline]
fn barycentric_cgl_weight(j: usize, m: usize) -> f64 {
    let sign = if j.is_multiple_of(2) { 1.0 } else { -1.0 };

    if j == 0 || j + 1 == m {
        0.5 * sign
    } else {
        sign
    }
}

/// Binomial coefficient `C(n, k)` for small `n <= 16`.
const fn binom(n: usize, k: usize) -> i64 {
    if k > n {
        return 0;
    }

    let mut num = 1_i64;
    let mut den = 1_i64;
    let mut i = 0;

    while i < k {
        num *= (n - i) as i64;
        den *= (i + 1) as i64;
        i += 1;
    }

    num / den
}

/// One tensor sub-grid in the Smolyak combination sum.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct SmolyakSubgrid {
    levels: Vec<usize>,
    coeff: f64,
    /// Indices into the deduplicated master `node_values` table.
    value_indices: Vec<usize>,
}

/// Compressed Smolyak sparse-grid interpolant over nested Chebyshev–Gauss–Lobatto
/// nodes for 2D–8D smooth parametric surfaces (e.g., PVT corners
/// $V_{DD} \times T \times L \times W$).
///
/// Uses the Smolyak combination technique with full deduplication of nested
/// sample evaluations, providing spectral accuracy with far fewer samples than
/// a full tensor grid plus exact analytical gradients (`sample_with_gradient`).
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct SparseChebyshevGrid {
    dim: usize,
    level: usize,
    domains: Vec<(f64, f64)>,
    node_values: Vec<f64>,
    subgrids: Vec<SmolyakSubgrid>,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for SparseChebyshevGrid {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        struct RawSparseGrid {
            dim: usize,
            level: usize,
            domains: Vec<(f64, f64)>,
            node_values: Vec<f64>,
            subgrids: Vec<SmolyakSubgrid>,
        }

        let raw = RawSparseGrid::deserialize(deserializer)?;

        if raw.dim == 0
            || raw.dim > 8
            || raw.level == 0
            || raw.level > 8
            || raw.domains.len() != raw.dim
            || raw.node_values.is_empty()
            || raw.subgrids.is_empty()
        {
            return Err(serde::de::Error::custom(
                "SparseChebyshevGrid has invalid dimension, level, or empty tables",
            ));
        }

        for &(a, b) in &raw.domains {
            if !a.is_finite() || !b.is_finite() || b <= a || !(b - a).is_finite() {
                return Err(serde::de::Error::custom(
                    "SparseChebyshevGrid contains invalid domain bounds",
                ));
            }
        }

        if !raw.node_values.iter().all(|v| v.is_finite()) {
            return Err(serde::de::Error::custom(
                "SparseChebyshevGrid contains non-finite node values",
            ));
        }

        let n_vals = raw.node_values.len();

        for sg in &raw.subgrids {
            if !sg.coeff.is_finite()
                || sg.levels.len() != raw.dim
                || sg.levels.iter().any(|&l| l == 0 || l > raw.level)
            {
                return Err(serde::de::Error::custom(
                    "SparseChebyshevGrid contains invalid subgrid levels or weight",
                ));
            }

            let expected_pts: usize = sg.levels.iter().map(|&l| cgl_count(l)).product();

            if sg.value_indices.len() != expected_pts
                || sg.value_indices.iter().any(|&idx| idx >= n_vals)
            {
                return Err(serde::de::Error::custom(
                    "SparseChebyshevGrid subgrid value indices out of bounds",
                ));
            }
        }

        Ok(Self {
            dim: raw.dim,
            level: raw.level,
            domains: raw.domains,
            node_values: raw.node_values,
            subgrids: raw.subgrids,
        })
    }
}

impl SparseChebyshevGrid {
    /// Construct a Smolyak sparse-grid Chebyshev interpolant of dimension
    /// `domains.len()` (`1..=8`) and Smolyak level `level >= 1` (`1..=8`),
    /// calling `f` **at most once** per unique sparse-grid node.
    ///
    /// # Errors
    ///
    /// Rejects unsupported dimension (`0` or `> 8`), invalid level (`0` or `> 8`),
    /// invalid/non-increasing domain bounds, or any non-finite value from `f`.
    pub fn from_fn(
        domains: &[(f64, f64)],
        level: usize,
        mut f: impl FnMut(&[f64]) -> f64,
    ) -> Result<Self, Error> {
        let d = domains.len();

        if d == 0 || d > 8 || level == 0 || level > 8 {
            return Err(Error::Shape);
        }

        for (axis, &(a, b)) in domains.iter().enumerate() {
            if !a.is_finite() {
                return Err(Error::NonFiniteKnot { axis, index: 0 });
            }

            if !b.is_finite() {
                return Err(Error::NonFiniteKnot { axis, index: 1 });
            }

            if b <= a {
                return Err(Error::NonIncreasing { axis, index: 1 });
            }

            if !(b - a).is_finite() {
                return Err(Error::AxisTooWide { axis });
            }
        }

        let q = level + d - 1;
        let min_sum = d.max(q.saturating_sub(d - 1));
        let max_1d_grid = 1_usize << (level - 1);

        // Enumerate all multi-indices i = (i_1, ..., i_d) with i_k >= 1 and min_sum <= sum(i) <= q.
        let mut multi_indices: Vec<Vec<usize>> = Vec::new();
        let mut current = vec![1_usize; d];
        enumerate_multi_indices(d, 0, min_sum, q, 0, &mut current, &mut multi_indices);

        // Map each unique dyadic grid key (scaled integer index in 0..=max_1d_grid per axis)
        // to an index in `node_values` so `f` is never called twice at the same point.
        let mut unique_keys: Vec<Vec<usize>> = Vec::new();
        let mut node_values: Vec<f64> = Vec::new();
        let mut subgrids: Vec<SmolyakSubgrid> = Vec::with_capacity(multi_indices.len());
        let mut x_buf = vec![0.0_f64; d];
        let mut key_buf = vec![0_usize; d];

        for levels in multi_indices {
            let sum_i: usize = levels.iter().sum();
            let diff = q - sum_i;
            let sign = if diff.is_multiple_of(2) { 1.0 } else { -1.0 };
            let coeff = sign * (binom(d - 1, diff) as f64);

            if coeff == 0.0 {
                continue;
            }

            let counts: Vec<usize> = levels.iter().map(|&l| cgl_count(l)).collect();
            let total_pts: usize = counts.iter().product();
            let mut value_indices = Vec::with_capacity(total_pts);

            for flat in 0..total_pts {
                let mut rem = flat;

                for axis in (0..d).rev() {
                    let c = counts[axis];
                    let j = rem % c;
                    rem /= c;

                    // Convert local index j on level l to canonical dyadic index in 0..=max_1d_grid.
                    key_buf[axis] = if levels[axis] == 1 {
                        max_1d_grid / 2
                    } else {
                        let stride = max_1d_grid / (c - 1);
                        j * stride
                    };

                    let t = cgl_unit_node(levels[axis], j);
                    let (a, b) = domains[axis];
                    x_buf[axis] = (0.5 * (b - a)).mul_add(t, a.midpoint(b)).clamp(a, b);
                }

                // Look up or evaluate unique sparse-grid point.
                let val_idx = if let Some(pos) = unique_keys.iter().position(|k| *k == key_buf) {
                    pos
                } else {
                    let y = f(&x_buf);

                    if !y.is_finite() {
                        return Err(Error::NonFiniteSample {
                            index: node_values.len(),
                        });
                    }

                    let pos = node_values.len();
                    unique_keys.push(key_buf.clone());
                    node_values.push(y);
                    pos
                };

                value_indices.push(val_idx);
            }

            subgrids.push(SmolyakSubgrid {
                levels,
                coeff,
                value_indices,
            });
        }

        Ok(Self {
            dim: d,
            level,
            domains: domains.to_vec(),
            node_values,
            subgrids,
        })
    }

    /// Surface dimension $d$.
    #[inline]
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Smolyak accuracy level $L$.
    #[inline]
    #[must_use]
    pub const fn level(&self) -> usize {
        self.level
    }

    /// Total number of unique sparse-grid evaluations stored.
    #[inline]
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.node_values.len()
    }

    /// Domain intervals `[(a_0, b_0), ..., (a_{d-1}, b_{d-1})]`.
    #[inline]
    #[must_use]
    pub fn domains(&self) -> &[(f64, f64)] {
        &self.domains
    }

    /// Evaluate the sparse-grid interpolant at `point` (`point.len() == dim`).
    ///
    /// # Errors
    ///
    /// Rejects wrong dimension or non-finite coordinates.
    pub fn sample(&self, point: &[f64]) -> Result<f64, Error> {
        let (val, _) = self.eval_internal(point, false)?;
        finite(val)
    }

    /// Evaluate `(value, gradient)` analytically at `point` (`point.len() == dim`).
    ///
    /// # Errors
    ///
    /// Rejects wrong dimension or non-finite coordinates/results.
    pub fn sample_with_gradient(&self, point: &[f64]) -> Result<(f64, Vec<f64>), Error> {
        let (val, grad) = self.eval_internal(point, true)?;

        if grad.iter().any(|g| !g.is_finite()) {
            return Err(Error::NonFinite);
        }

        Ok((finite(val)?, grad))
    }

    fn eval_internal(&self, point: &[f64], need_grad: bool) -> Result<(f64, Vec<f64>), Error> {
        let d = self.dim;

        if point.len() != d {
            return Err(Error::Shape);
        }

        let max_nodes = cgl_count(self.level);
        // Precompute 1D Lagrange basis weights w[axis][lev - 1][j] and derivatives dw.
        let mut w_table = vec![0.0_f64; d * self.level * max_nodes];
        let mut dw_table = if need_grad {
            vec![0.0_f64; d * self.level * max_nodes]
        } else {
            Vec::new()
        };
        let mut inv_half = vec![0.0_f64; d];

        for axis in 0..d {
            let x = point[axis];

            if !x.is_finite() {
                return Err(Error::NonFinite);
            }

            let (a, b) = self.domains[axis];
            let half = 0.5 * (b - a);
            let t = (x - a.midpoint(b)) / half;
            inv_half[axis] = 1.0 / half;

            for lev in 1..=self.level {
                let off = (axis * self.level + (lev - 1)) * max_nodes;
                let w_slice = &mut w_table[off..(off + max_nodes)];

                if need_grad {
                    let dw_slice = &mut dw_table[off..(off + max_nodes)];
                    cgl_lagrange_weights(lev, t, w_slice, Some(dw_slice));
                } else {
                    cgl_lagrange_weights(lev, t, w_slice, None);
                }
            }
        }

        let mut total_val = 0.0_f64;
        let mut grad = if need_grad {
            vec![0.0_f64; d]
        } else {
            Vec::new()
        };
        let mut idx_coords = vec![0_usize; d];

        for sg in &self.subgrids {
            let mut sub_val = 0.0_f64;
            let mut sub_grad = [0.0_f64; 8];

            for (flat, &val_idx) in sg.value_indices.iter().enumerate() {
                let y = self.node_values[val_idx];
                let mut rem = flat;

                for axis in (0..d).rev() {
                    let c = cgl_count(sg.levels[axis]);
                    idx_coords[axis] = rem % c;
                    rem /= c;
                }

                let mut prod = 1.0_f64;

                for axis in 0..d {
                    let lev = sg.levels[axis];
                    let off = (axis * self.level + (lev - 1)) * max_nodes;
                    prod *= w_table[off + idx_coords[axis]];
                }

                sub_val += y * prod;

                if need_grad {
                    for (g_axis, sg_slot) in sub_grad.iter_mut().enumerate().take(d) {
                        let mut g_prod = 1.0_f64;

                        for axis in 0..d {
                            let lev = sg.levels[axis];
                            let off = (axis * self.level + (lev - 1)) * max_nodes;

                            if axis == g_axis {
                                g_prod *= dw_table[off + idx_coords[axis]] * inv_half[axis];
                            } else {
                                g_prod *= w_table[off + idx_coords[axis]];
                            }
                        }

                        *sg_slot += y * g_prod;
                    }
                }
            }

            total_val += sg.coeff * sub_val;

            if need_grad {
                for axis in 0..d {
                    grad[axis] += sg.coeff * sub_grad[axis];
                }
            }
        }

        Ok((total_val, grad))
    }
}

fn enumerate_multi_indices(
    d: usize,
    axis: usize,
    min_sum: usize,
    max_sum: usize,
    acc_sum: usize,
    current: &mut [usize],
    out: &mut Vec<Vec<usize>>,
) {
    if axis == d {
        if acc_sum >= min_sum && acc_sum <= max_sum {
            out.push(current.to_vec());
        }

        return;
    }

    let remaining_axes = d - axis - 1;
    let max_val = max_sum.saturating_sub(acc_sum + remaining_axes);

    for v in 1..=max_val {
        current[axis] = v;
        enumerate_multi_indices(d, axis + 1, min_sum, max_sum, acc_sum + v, current, out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn monotone_bicubic_preserves_positivity_non_overshoot_and_exact_gradients() {
        // MOSFET-like step-plateau monotone I_ds(V_gs, V_ds) >= 0 table.
        let vgs = vec![0.0, 0.3, 0.4, 0.5, 0.8, 1.2];
        let vds = vec![0.0, 0.05, 0.2, 0.5, 1.0, 1.2];
        let mut ids = Vec::with_capacity(vgs.len() * vds.len());

        for &vg in &vgs {
            for &vd in &vds {
                let vov = (vg - 0.4_f64).max(0.0);
                let val = if vov == 0.0 {
                    0.0
                } else {
                    vov * vov * (vd / (vd + 0.15))
                };
                ids.push(val);
            }
        }

        let grid = MonotoneBicubicGrid::new(
            [
                Axis::new(vgs.clone(), Boundary::Clamp),
                Axis::new(vds.clone(), Boundary::Clamp),
            ],
            ids,
            true,
        )
        .unwrap();

        // Dense interior check: strict positivity, zero overshoot, non-negative partial derivatives!
        for i in 0..=40 {
            let x = 1.2 * (i as f64) / 40.0;
            let mut prev_y_val = -1.0_f64;

            for j in 0..=40 {
                let y = 1.2 * (j as f64) / 40.0;
                let (v, g) = grid.sample_with_gradient([x, y]).unwrap();

                assert!(v >= -1e-15, "positivity violated at ({x}, {y}): v={v}");
                assert!(
                    v >= prev_y_val - 1e-13,
                    "y-monotonicity violated at ({x}, {y})"
                );
                assert!(g[0] >= -1e-12, "gx < 0 at ({x}, {y}): gx={}", g[0]);
                assert!(g[1] >= -1e-12, "gy < 0 at ({x}, {y}): gy={}", g[1]);
                prev_y_val = v;
            }
        }

        // Verify analytical gradient matches central finite differences on smooth interior cells.
        let h = 1e-6;

        for pt in [[0.62, 0.31], [0.95, 0.72], [0.46, 0.12]] {
            let (_, g) = grid.sample_with_gradient(pt).unwrap();
            let fx = (grid.sample([pt[0] + h, pt[1]]).unwrap()
                - grid.sample([pt[0] - h, pt[1]]).unwrap())
                / (2.0 * h);
            let fy = (grid.sample([pt[0], pt[1] + h]).unwrap()
                - grid.sample([pt[0], pt[1] - h]).unwrap())
                / (2.0 * h);

            assert!((g[0] - fx).abs() < 1e-7 * g[0].abs().max(1.0));
            assert!((g[1] - fy).abs() < 1e-7 * g[1].abs().max(1.0));
        }
    }

    #[test]
    fn monotone_tricubic_preserves_monotonicity_positivity_and_exact_3d_gradients() {
        // 3D monotone non-negative table f(x, y, z) = max(0, x - 0.2)^2 * y / (y + 0.3) * (1 + 0.5 z).
        let xs = vec![0.0, 0.2, 0.5, 1.0];
        let ys = vec![0.0, 0.2, 0.6, 1.0];
        let zs = vec![0.0, 0.4, 1.0];
        let mut vals = Vec::with_capacity(xs.len() * ys.len() * zs.len());

        for &x in &xs {
            for &y in &ys {
                for &z in &zs {
                    let s = (x - 0.2_f64).max(0.0);
                    vals.push(s * s * (y / (y + 0.3)) * (1.0 + 0.5 * z));
                }
            }
        }

        let grid = MonotoneTricubicGrid::new(
            [
                Axis::new(xs, Boundary::Clamp),
                Axis::new(ys, Boundary::Clamp),
                Axis::new(zs, Boundary::Clamp),
            ],
            vals,
            true,
        )
        .unwrap();

        let h = 1e-6;

        for pt in [[0.35, 0.4, 0.2], [0.75, 0.8, 0.7], [0.1, 0.5, 0.5]] {
            let (v, g) = grid.sample_with_gradient(pt).unwrap();

            assert!(v >= -1e-15);
            assert!(g[0] >= -1e-12 && g[1] >= -1e-12 && g[2] >= -1e-12);

            let fd_x = (grid.sample([pt[0] + h, pt[1], pt[2]]).unwrap()
                - grid.sample([pt[0] - h, pt[1], pt[2]]).unwrap())
                / (2.0 * h);
            let fd_y = (grid.sample([pt[0], pt[1] + h, pt[2]]).unwrap()
                - grid.sample([pt[0], pt[1] - h, pt[2]]).unwrap())
                / (2.0 * h);
            let fd_z = (grid.sample([pt[0], pt[1], pt[2] + h]).unwrap()
                - grid.sample([pt[0], pt[1], pt[2] - h]).unwrap())
                / (2.0 * h);

            assert!((g[0] - fd_x).abs() < 1e-7 * g[0].abs().max(1.0));
            assert!((g[1] - fd_y).abs() < 1e-7 * g[1].abs().max(1.0));
            assert!((g[2] - fd_z).abs() < 1e-7 * g[2].abs().max(1.0));
        }
    }

    #[test]
    fn sparse_chebyshev_grid_achieves_spectral_accuracy_in_4d_with_few_nodes() {
        // 4D PVT corner surface: Vdd in [0.7, 1.1], Temp in [-40, 125], L in [14, 28], W in [50, 200].
        let domains = [(0.7, 1.1), (-40.0, 125.0), (14.0, 28.0), (50.0, 200.0)];
        let truth = |p: &[f64]| {
            let v = (p[0] - 0.9) / 0.2;
            let t = (p[1] - 42.5) / 82.5;
            let l = (p[2] - 21.0) / 7.0;
            let w = (p[3] - 125.0) / 75.0;
            (0.4 * v + 0.15 * t).exp() + 0.3 * (0.6 * l).cos() * (1.0 + 0.2 * w * v)
        };

        let sg = SparseChebyshevGrid::from_fn(&domains, 4, truth).unwrap();
        let sg5 = SparseChebyshevGrid::from_fn(&domains, 5, truth).unwrap();

        // Far fewer nodes than a full 9^4 = 6,561 (or 17^4 = 83,521) tensor grid!
        assert!(sg.node_count() < 200, "node_count={}", sg.node_count());
        assert!(sg5.node_count() < 500, "node_count5={}", sg5.node_count());

        let q = [0.83, 27.0, 18.5, 110.0];
        let (val, grad) = sg.sample_with_gradient(&q).unwrap();
        let val5 = sg5.sample(&q).unwrap();
        let exact = truth(&q);

        assert!((val - exact).abs() < 5e-6, "val={val}, exact={exact}");
        assert!((val5 - exact).abs() < 5e-8, "val5={val5}, exact={exact}");

        // Analytic gradient matches central finite differences on the interpolant to < 1e-8.
        let h = 1e-6;

        for axis in 0..4 {
            let mut qp = q;
            let mut qm = q;
            qp[axis] += h;
            qm[axis] -= h;
            let fd = (sg.sample(&qp).unwrap() - sg.sample(&qm).unwrap()) / (2.0 * h);

            assert!(
                (grad[axis] - fd).abs() < 1e-7 * grad[axis].abs().max(1.0),
                "axis={axis}: grad={}, fd={fd}",
                grad[axis]
            );
        }
    }

    #[test]
    fn monotone_quadricubic_4d_gm_id_table_preserves_shape_positivity_and_exact_4d_partials() {
        // Foundry 4D MOSFET I_ds(L, V_gs, V_ds, V_sb) >= 0 LUT:
        // Strictly decreasing in L and V_sb (body effect), strictly increasing in V_gs and V_ds.
        let ls = vec![0.18, 0.35, 0.70, 1.40];
        let vgs_ax = vec![0.0, 0.35, 0.55, 0.85, 1.20];
        let vds_ax = vec![0.0, 0.08, 0.30, 0.75, 1.20];
        let vsb_ax = vec![0.0, 0.25, 0.60];

        let mut ids = Vec::with_capacity(ls.len() * vgs_ax.len() * vds_ax.len() * vsb_ax.len());

        for &l in &ls {
            for &vg in &vgs_ax {
                for &vd in &vds_ax {
                    for &vsb in &vsb_ax {
                        let vth = 0.35_f64 + 0.12 * vsb;
                        let vov = (vg - vth).max(0.0);
                        let val = (vov * vov / l) * (vd / (vd + 0.15));
                        ids.push(val);
                    }
                }
            }
        }

        let grid = MonotoneQuadricubicGrid::new(
            [
                Axis::new(ls, Boundary::Clamp),
                Axis::new(vgs_ax, Boundary::Clamp),
                Axis::new(vds_ax, Boundary::Clamp),
                Axis::new(vsb_ax, Boundary::Clamp),
            ],
            ids,
            true,
        )
        .unwrap();

        assert!(grid.enforces_positivity());

        // Verify strict positivity, monotonicity signs, and exact 4D partial derivatives
        // against central finite differences across interior test points.
        let h = 1e-6;
        let mut cursor = Cursor::default();

        for pt in [
            [0.26, 0.70, 0.45, 0.15],
            [0.52, 1.02, 0.90, 0.40],
            [1.05, 0.48, 0.18, 0.10],
            [0.40, 0.20, 0.50, 0.30],
        ] {
            let (v, g) = grid
                .sample_with_gradient_and_cursor(pt, &mut cursor)
                .unwrap();
            let v_only = grid.sample(pt).unwrap();

            assert!((v - v_only).abs() <= 1e-14);
            assert!(v >= -1e-15, "positivity violated at {pt:?}: v={v}");
            assert!(g[0] <= 1e-12, "dI/dL > 0 at {pt:?}: {}", g[0]);
            assert!(g[1] >= -1e-12, "dI/dVgs < 0 at {pt:?}: {}", g[1]);
            assert!(g[2] >= -1e-12, "dI/dVds < 0 at {pt:?}: {}", g[2]);
            assert!(g[3] <= 1e-12, "dI/dVsb > 0 at {pt:?}: {}", g[3]);

            for axis in 0..4 {
                let mut pp = pt;
                let mut pm = pt;
                pp[axis] += h;
                pm[axis] -= h;
                let fd = (grid.sample(pp).unwrap() - grid.sample(pm).unwrap()) / (2.0 * h);

                assert!(
                    (g[axis] - fd).abs() < 1e-7 * g[axis].abs().max(1.0),
                    "4D axis={axis} pt={pt:?}: grad={}, fd={fd}",
                    g[axis]
                );
            }
        }

        // Dense 1D sweeps along Vgs and Vds verify zero overshoot / monotonicity.
        let mut prev = -1.0_f64;

        for k in 0..=50 {
            let vg = 1.2 * (k as f64) / 50.0;
            let val = grid.sample([0.45, vg, 0.60, 0.20]).unwrap();
            assert!(val >= -1e-15);
            assert!(val >= prev - 1e-13, "Vgs overshoot at vg={vg}");
            prev = val;
        }
    }

    #[cfg(feature = "serde")]
    #[test]
    fn phase3_and_4_grids_round_trip_and_reject_corrupt_serde_payloads() {
        let g2 = MonotoneBicubicGrid::new(
            [
                Axis::new(vec![0.0, 1.0], Boundary::Clamp),
                Axis::new(vec![0.0, 1.0], Boundary::Clamp),
            ],
            vec![0.0, 1.0, 2.0, 4.0],
            true,
        )
        .unwrap();
        let json2 = serde_json::to_string(&g2).unwrap();
        let back2: MonotoneBicubicGrid = serde_json::from_str(&json2).unwrap();
        assert!(
            (g2.sample([0.4, 0.7]).unwrap() - back2.sample([0.4, 0.7]).unwrap()).abs() <= 1e-15
        );

        let g3 = MonotoneTricubicGrid::new(
            [
                Axis::new(vec![0.0, 1.0], Boundary::Clamp),
                Axis::new(vec![0.0, 1.0], Boundary::Clamp),
                Axis::new(vec![0.0, 1.0], Boundary::Clamp),
            ],
            vec![0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0],
            true,
        )
        .unwrap();
        let back3: MonotoneTricubicGrid =
            serde_json::from_str(&serde_json::to_string(&g3).unwrap()).unwrap();
        assert!(
            (g3.sample([0.3, 0.6, 0.2]).unwrap() - back3.sample([0.3, 0.6, 0.2]).unwrap()).abs()
                <= 1e-15
        );

        let g4 = MonotoneQuadricubicGrid::new(
            [
                Axis::new(vec![0.0, 1.0], Boundary::Clamp),
                Axis::new(vec![0.0, 1.0], Boundary::Clamp),
                Axis::new(vec![0.0, 1.0], Boundary::Clamp),
                Axis::new(vec![0.0, 1.0], Boundary::Clamp),
            ],
            (0..16).map(|i| i as f64).collect(),
            true,
        )
        .unwrap();
        let back4: MonotoneQuadricubicGrid =
            serde_json::from_str(&serde_json::to_string(&g4).unwrap()).unwrap();
        assert!(
            (g4.sample([0.2, 0.4, 0.6, 0.8]).unwrap()
                - back4.sample([0.2, 0.4, 0.6, 0.8]).unwrap())
            .abs()
                <= 1e-15
        );

        let sg =
            SparseChebyshevGrid::from_fn(&[(0.0, 1.0), (0.0, 1.0)], 3, |p| p[0] + p[1]).unwrap();
        let back_sg: SparseChebyshevGrid =
            serde_json::from_str(&serde_json::to_string(&sg).unwrap()).unwrap();
        assert!(
            (sg.sample(&[0.3, 0.7]).unwrap() - back_sg.sample(&[0.3, 0.7]).unwrap()).abs() <= 1e-15
        );

        // Corrupt payload (truncated derivative buffer) must be rejected on deserialize.
        let mut corrupt: serde_json::Value = serde_json::from_str(&json2).unwrap();
        corrupt["fxy"] = serde_json::json!([0.0]);
        assert!(serde_json::from_value::<MonotoneBicubicGrid>(corrupt).is_err());
    }
}

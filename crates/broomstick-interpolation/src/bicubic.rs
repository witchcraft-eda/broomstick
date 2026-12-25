//! 2D bicubic Hermite surface interpolation with analytical gradients.

use alloc::vec;
use alloc::vec::Vec;
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::Arithmetic as _;

use super::cell::locate;
use super::cubic::slopes as pchip_1d;
use super::spline::{SplineBoundary, spline_slopes};
use super::{Axis, Boundary, Cursor, Data, Error, Samples, SliceAxis, SliceData, finite, validate};

/// 2D tensor-product bicubic Hermite interpolant over a rectilinear grid.
///
/// Stores knot partial derivatives `fx`, `fy`, and mixed cross-derivatives
/// `fxy` computed during construction, then evaluates values and analytical
/// gradients `(∂f/∂x, ∂f/∂y)` with zero heap allocation using [`Cursor<2>`].
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct BicubicGrid<D = Data<2>> {
    data: D,
    fx: Vec<f64>,
    fy: Vec<f64>,
    fxy: Vec<f64>,
}

#[cfg(feature = "serde")]
impl<'de, D> serde::Deserialize<'de> for BicubicGrid<D>
where
    D: Samples<2> + serde::Deserialize<'de>,
{
    fn deserialize<De: serde::Deserializer<'de>>(deserializer: De) -> Result<Self, De::Error> {
        #[derive(serde::Deserialize)]
        #[serde(rename = "BicubicGrid")]
        struct BicubicGridWire<D> {
            data: D,
            fx: Vec<f64>,
            fy: Vec<f64>,
            fxy: Vec<f64>,
        }

        let wire = BicubicGridWire::<D>::deserialize(deserializer)?;

        Self::from_derivatives(wire.data, wire.fx, wire.fy, wire.fxy)
            .map_err(serde::de::Error::custom)
    }
}

impl BicubicGrid {
    /// Construct a $C^1$ shape-preserving bicubic Hermite grid using PCHIP
    /// partial and cross derivatives.
    ///
    /// # Errors
    ///
    /// Rejects invalid axes, mismatched sample counts, nonfinite values, and open periodic seams.
    pub fn new(axes: [Axis; 2], values: Vec<f64>) -> Result<Self, Error> {
        Self::from_data(Data { axes, values })
    }

    /// Construct a bicubic Hermite grid using $C^2$ cubic spline partial and
    /// cross derivatives with the given [`SplineBoundary`] condition.
    ///
    /// With [`SplineBoundary::NotAKnot`] on a grid of at least `4 × 4` knots,
    /// all bicubic polynomials `x^i * y^j` (`0 <= i, j <= 3`) and their
    /// analytical gradients are reproduced to machine precision.
    ///
    /// # Errors
    ///
    /// Rejects invalid axes, mismatched sample counts, nonfinite values, and open periodic seams.
    pub fn with_spline(
        axes: [Axis; 2],
        values: Vec<f64>,
        boundary: SplineBoundary,
    ) -> Result<Self, Error> {
        Self::from_data_with_spline(Data { axes, values }, boundary)
    }
}

impl<'a> BicubicGrid<SliceData<'a, 2>> {
    /// Borrow axis knots and flattened sample values directly and prepare $C^1$
    /// PCHIP bicubic derivatives.
    ///
    /// # Errors
    ///
    /// Rejects invalid axes, mismatched sample counts, nonfinite values, and open periodic seams.
    pub fn from_slices(axes: [SliceAxis<'a>; 2], values: &'a [f64]) -> Result<Self, Error> {
        Self::from_data(SliceData { axes, values })
    }

    /// Borrow axis knots and flattened sample values directly and prepare $C^2$
    /// cubic spline bicubic derivatives.
    ///
    /// # Errors
    ///
    /// Rejects invalid axes, mismatched sample counts, nonfinite values, and open periodic seams.
    pub fn from_slices_with_spline(
        axes: [SliceAxis<'a>; 2],
        values: &'a [f64],
        boundary: SplineBoundary,
    ) -> Result<Self, Error> {
        Self::from_data_with_spline(SliceData { axes, values }, boundary)
    }
}

impl<D> BicubicGrid<D> {
    /// Borrow the underlying 2D sample source.
    pub fn data(&self) -> &D {
        &self.data
    }
}

impl<D: Samples<2>> BicubicGrid<D> {
    /// Build a $C^1$ bicubic Hermite surface over a custom 2D sample source
    /// using PCHIP partial and mixed derivatives.
    ///
    /// # Errors
    ///
    /// Rejects invalid axes, mismatched sample counts, nonfinite values, and open periodic seams.
    pub fn from_data(data: D) -> Result<Self, Error> {
        Self::build(data, None)
    }

    /// Build a bicubic Hermite surface over a custom 2D sample source using
    /// $C^2$ cubic spline partial and mixed derivatives.
    ///
    /// # Errors
    ///
    /// Rejects invalid axes, mismatched sample counts, nonfinite values, and open periodic seams.
    pub fn from_data_with_spline(data: D, boundary: SplineBoundary) -> Result<Self, Error> {
        Self::build(data, Some(boundary))
    }

    /// Build a bicubic Hermite surface from caller-supplied partial derivatives
    /// `fx`, `fy`, and mixed cross-derivatives `fxy` (flattened in the same
    /// row-major order as `data`, with axis 1 varying fastest).
    ///
    /// # Errors
    ///
    /// Rejects invalid grids, length mismatches, or nonfinite derivative values.
    pub fn from_derivatives(
        data: D,
        fx: Vec<f64>,
        fy: Vec<f64>,
        fxy: Vec<f64>,
    ) -> Result<Self, Error> {
        validate(&data)?;

        let expected = data.sample_count();

        for buf in [&fx, &fy, &fxy] {
            if buf.len() != expected {
                return Err(Error::SampleCount {
                    expected,
                    actual: buf.len(),
                });
            }

            if let Some(index) = buf.iter().position(|v| !v.is_finite()) {
                return Err(Error::NonFiniteSample { index });
            }
        }

        Ok(Self { data, fx, fy, fxy })
    }

    fn build(data: D, spline: Option<SplineBoundary>) -> Result<Self, Error> {
        validate(&data)?;

        let nx = data.count(0);
        let ny = data.count(1);
        let total = nx * ny;
        let periodic_x = data.boundary(0) == Boundary::Periodic;
        let periodic_y = data.boundary(1) == Boundary::Periodic;

        let compute_1d = |n: usize,
                          knot: &dyn Fn(usize) -> f64,
                          val: &dyn Fn(usize) -> f64,
                          periodic: bool|
         -> Result<Vec<f64>, Error> {
            match spline {
                None => pchip_1d(n, knot, val, periodic),
                Some(boundary) => spline_slopes(n, knot, val, boundary, periodic),
            }
        };

        let mut fx = vec![0.0; total];

        for j in 0..ny {
            let col = compute_1d(
                nx,
                &|i| data.knot(0, i),
                &|i| data.value(i * ny + j),
                periodic_x,
            )?;

            for (i, &slope) in col.iter().enumerate() {
                fx[i * ny + j] = slope;
            }
        }

        let mut fy = vec![0.0; total];

        for i in 0..nx {
            let row = compute_1d(
                ny,
                &|j| data.knot(1, j),
                &|j| data.value(i * ny + j),
                periodic_y,
            )?;
            fy[i * ny..(i + 1) * ny].copy_from_slice(&row);
        }

        // Symmetrized cross-derivatives: average d/dy(fx) and d/dx(fy).
        let mut fxy_y = vec![0.0; total];

        for i in 0..nx {
            let row = compute_1d(ny, &|j| data.knot(1, j), &|j| fx[i * ny + j], periodic_y)?;
            fxy_y[i * ny..(i + 1) * ny].copy_from_slice(&row);
        }

        let mut fxy = vec![0.0; total];

        for j in 0..ny {
            let col = compute_1d(nx, &|i| data.knot(0, i), &|i| fy[i * ny + j], periodic_x)?;

            for (i, &slope) in col.iter().enumerate() {
                let idx = i * ny + j;
                fxy[idx] = fxy_y[idx].midpoint(slope);
            }
        }

        if fxy.iter().any(|v| !v.is_finite()) {
            return Err(Error::NonFinite);
        }

        Ok(Self { data, fx, fy, fxy })
    }

    /// Inclusive `(min, max)` knot range for each axis.
    #[inline]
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

    /// Interpolate the surface value at `[x, y]`.
    ///
    /// # Errors
    ///
    /// Rejects nonfinite coordinates or results and out-of-range queries under `Boundary::Reject`.
    #[inline]
    pub fn sample(&self, point: [f64; 2]) -> Result<f64, Error> {
        self.sample_with_cursor(point, &mut Cursor::default())
    }

    /// Interpolate the surface value at `[x, y]`, reusing a 2D cell cursor.
    ///
    /// # Errors
    ///
    /// Rejects nonfinite coordinates or results and out-of-range queries under `Boundary::Reject`.
    #[inline]
    pub fn sample_with_cursor(
        &self,
        point: [f64; 2],
        cursor: &mut Cursor<2>,
    ) -> Result<f64, Error> {
        let (val, _) = self.evaluate::<false>(point, cursor)?;
        finite(val)
    }

    /// Return the interpolated value and analytical gradient `[∂f/∂x, ∂f/∂y]`.
    ///
    /// # Errors
    ///
    /// Rejects invalid queries and nonfinite values or derivatives.
    #[inline]
    pub fn sample_with_gradient(&self, point: [f64; 2]) -> Result<(f64, [f64; 2]), Error> {
        self.sample_with_gradient_and_cursor(point, &mut Cursor::default())
    }

    /// Return the interpolated value and analytical gradient `[∂f/∂x, ∂f/∂y]`,
    /// reusing a 2D cell cursor.
    ///
    /// # Errors
    ///
    /// Rejects invalid queries and nonfinite values or derivatives.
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

    /// Interpolate a batch of 2D points into `out`, reusing a single 2D cursor
    /// without heap allocation.
    ///
    /// # Errors
    ///
    /// Returns [`Error::SampleCount`] if `points.len() != out.len()`, or any
    /// lookup error from [`Self::sample`].
    pub fn sample_many_into(&self, points: &[[f64; 2]], out: &mut [f64]) -> Result<(), Error> {
        if points.len() != out.len() {
            return Err(Error::SampleCount {
                expected: points.len(),
                actual: out.len(),
            });
        }

        let mut cursor = Cursor::default();

        for (&pt, dst) in points.iter().zip(out.iter_mut()) {
            *dst = self.sample_with_cursor(pt, &mut cursor)?;
        }

        Ok(())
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
        let mv = mat_vec(&m, hv);
        let mut val = dot4(hu, mv);

        let ext_x = cx.extension_offset();
        let ext_y = cy.extension_offset();

        if !GRAD && ext_x.is_none() && ext_y.is_none() {
            return Ok((val, [0.0, 0.0]));
        }

        let dhu = hermite_basis_deriv(u, ru);
        let dhv = hermite_basis_deriv(v, rv);
        let mdv = mat_vec(&m, dhv);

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
                // Linear tangent-plane extension beyond a corner.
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
fn mat_vec(m: &[[f64; 4]; 4], v: [f64; 4]) -> [f64; 4] {
    [dot4(m[0], v), dot4(m[1], v), dot4(m[2], v), dot4(m[3], v)]
}

#[inline]
fn dot4(a: [f64; 4], b: [f64; 4]) -> f64 {
    a[0].mul_add(b[0], a[1].mul_add(b[1], a[2].mul_add(b[2], a[3] * b[3])))
}

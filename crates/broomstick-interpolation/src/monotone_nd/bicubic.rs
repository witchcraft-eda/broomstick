use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::Arithmetic as _;

use crate::cell::locate;
use crate::{Axis, Boundary, Cursor, Data, Error, Samples, finite, validate};

use super::{
    Monotone2dConfig, Monotone2dDerivs, compute_monotone_2d_derivatives, dot4, hermite_basis,
    hermite_basis_deriv, mat_vec4,
};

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
            Monotone2dConfig {
                nx,
                ny,
                periodic_x: data.boundary(0) == Boundary::Periodic,
                periodic_y: data.boundary(1) == Boundary::Periodic,
                enforce_positivity,
            },
            |i| data.knot(0, i),
            |j| data.knot(1, j),
            |i, j| data.value(i * ny + j),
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
        self.eval_hint(point, &mut [0; 2])
    }

    /// Alias for [`Self::sample`]: interpolate the 2D table value at `[x, y]`.
    ///
    /// # Errors
    ///
    /// Rejects non-finite coordinates or out-of-domain queries under `Boundary::Reject`.
    #[inline]
    pub fn eval(&self, point: [f64; 2]) -> Result<f64, Error> {
        self.sample(point)
    }

    /// Interpolate at `[x, y]` using a caller-owned cached cell hint `[ix, iy]`.
    ///
    /// Checks `hint[axis]` and adjacent cells `hint[axis] ± 1` in $O(1)$ before
    /// falling back to binary search, updating `hint` in place with strictly
    /// zero heap allocations and bit-identical output to [`Self::eval`].
    ///
    /// # Errors
    ///
    /// Rejects non-finite coordinates or out-of-domain queries under `Boundary::Reject`.
    #[inline]
    pub fn eval_hint(&self, point: [f64; 2], hint: &mut [usize; 2]) -> Result<f64, Error> {
        let (val, _) = self.evaluate::<false>(point, hint)?;
        finite(val)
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
        self.eval_hint(point, &mut cursor.0)
    }

    /// Evaluate `(value, [∂f/∂x, ∂f/∂y])` analytically at `[x, y]`.
    ///
    /// # Errors
    ///
    /// Rejects non-finite coordinates or out-of-domain queries under `Boundary::Reject`.
    #[inline]
    pub fn sample_with_gradient(&self, point: [f64; 2]) -> Result<(f64, [f64; 2]), Error> {
        self.eval_with_grad_hint(point, &mut [0; 2])
    }

    /// Alias for [`Self::sample_with_gradient`]: evaluate `(value, [∂f/∂x, ∂f/∂y])`.
    ///
    /// # Errors
    ///
    /// Rejects non-finite coordinates or out-of-domain queries under `Boundary::Reject`.
    #[inline]
    pub fn eval_with_grad(&self, point: [f64; 2]) -> Result<(f64, [f64; 2]), Error> {
        self.sample_with_gradient(point)
    }

    /// Evaluate `(value, [∂f/∂x, ∂f/∂y])` analytically using a caller-owned
    /// cached cell hint `[ix, iy]`.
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
        point: [f64; 2],
        hint: &mut [usize; 2],
    ) -> Result<(f64, [f64; 2]), Error> {
        let (val, grad) = self.evaluate::<true>(point, hint)?;

        if !grad[0].is_finite() || !grad[1].is_finite() {
            return Err(Error::NonFinite);
        }

        Ok((finite(val)?, grad))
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
        self.eval_with_grad_hint(point, &mut cursor.0)
    }

    #[inline]
    fn evaluate<const GRAD: bool>(
        &self,
        point: [f64; 2],
        hint: &mut [usize; 2],
    ) -> Result<(f64, [f64; 2]), Error> {
        let cx = locate(&self.data, 0, point[0], &mut hint[0])?;
        let cy = locate(&self.data, 1, point[1], &mut hint[1])?;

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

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

/// Evaluate one 4D corner's 11 non-zero Hermite terms (value, 4 first partials,
/// and 6 face mixed partials) against the four axes' `(value_weight, slope_weight)`.
#[inline(always)]
fn eval_corner_4d(t: &[f64; 11], w: [f64; 4], s: [f64; 4]) -> f64 {
    let [w0, w1, w2, w3] = w;
    let [s0, s1, s2, s3] = s;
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
                    Monotone2dConfig {
                        nx: n0,
                        ny: n1,
                        periodic_x: p0,
                        periodic_y: p1,
                        enforce_positivity,
                    },
                    |i| data.knot(0, i),
                    |j| data.knot(1, j),
                    |i, j| data.value(idx(i, j, i2, i3)),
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
                    Monotone2dConfig {
                        nx: n0,
                        ny: n2,
                        periodic_x: p0,
                        periodic_y: p2,
                        enforce_positivity,
                    },
                    |i| data.knot(0, i),
                    |k| data.knot(2, k),
                    |i, k| data.value(idx(i, i1, k, i3)),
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
                    Monotone2dConfig {
                        nx: n0,
                        ny: n3,
                        periodic_x: p0,
                        periodic_y: p3,
                        enforce_positivity,
                    },
                    |i| data.knot(0, i),
                    |l| data.knot(3, l),
                    |i, l| data.value(idx(i, i1, i2, l)),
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
                    Monotone2dConfig {
                        nx: n1,
                        ny: n2,
                        periodic_x: p1,
                        periodic_y: p2,
                        enforce_positivity,
                    },
                    |j| data.knot(1, j),
                    |k| data.knot(2, k),
                    |j, k| data.value(idx(i0, j, k, i3)),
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
                    Monotone2dConfig {
                        nx: n1,
                        ny: n3,
                        periodic_x: p1,
                        periodic_y: p3,
                        enforce_positivity,
                    },
                    |j| data.knot(1, j),
                    |l| data.knot(3, l),
                    |j, l| data.value(idx(i0, j, i2, l)),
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
                    Monotone2dConfig {
                        nx: n2,
                        ny: n3,
                        periodic_x: p2,
                        periodic_y: p3,
                        enforce_positivity,
                    },
                    |k| data.knot(2, k),
                    |l| data.knot(3, l),
                    |k, l| data.value(idx(i0, i1, k, l)),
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
        self.eval_hint(point, &mut [0; 4])
    }

    /// Alias for [`Self::sample`]: interpolate the 4D table value at `[x0, x1, x2, x3]`.
    ///
    /// # Errors
    ///
    /// Rejects non-finite coordinates or out-of-domain queries under `Boundary::Reject`.
    #[inline]
    pub fn eval(&self, point: [f64; 4]) -> Result<f64, Error> {
        self.sample(point)
    }

    /// Interpolate at `[x0, x1, x2, x3]` using a caller-owned cached cell hint
    /// `[i0, i1, i2, i3]`.
    ///
    /// Checks `hint[axis]` and adjacent cells `hint[axis] ± 1` in $O(1)$ before
    /// falling back to binary search, updating `hint` in place with strictly
    /// zero heap allocations and bit-identical output to [`Self::eval`].
    ///
    /// # Errors
    ///
    /// Rejects non-finite coordinates or out-of-domain queries under `Boundary::Reject`.
    #[inline]
    pub fn eval_hint(&self, point: [f64; 4], hint: &mut [usize; 4]) -> Result<f64, Error> {
        let (val, _) = self.evaluate::<false>(point, hint)?;
        finite(val)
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
        self.eval_hint(point, &mut cursor.0)
    }

    /// Evaluate `(value, [∂f/∂x0, ∂f/∂x1, ∂f/∂x2, ∂f/∂x3])` analytically at `[x0, x1, x2, x3]`.
    ///
    /// # Errors
    ///
    /// Rejects non-finite coordinates or out-of-domain queries under `Boundary::Reject`.
    #[inline]
    pub fn sample_with_gradient(&self, point: [f64; 4]) -> Result<(f64, [f64; 4]), Error> {
        self.eval_with_grad_hint(point, &mut [0; 4])
    }

    /// Alias for [`Self::sample_with_gradient`]: evaluate `(value, [∂f/∂x0, ∂f/∂x1, ∂f/∂x2, ∂f/∂x3])`.
    ///
    /// # Errors
    ///
    /// Rejects non-finite coordinates or out-of-domain queries under `Boundary::Reject`.
    #[inline]
    pub fn eval_with_grad(&self, point: [f64; 4]) -> Result<(f64, [f64; 4]), Error> {
        self.sample_with_gradient(point)
    }

    /// Evaluate `(value, [∂f/∂x0, ∂f/∂x1, ∂f/∂x2, ∂f/∂x3])` analytically using a
    /// caller-owned cached cell hint `[i0, i1, i2, i3]`.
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
        point: [f64; 4],
        hint: &mut [usize; 4],
    ) -> Result<(f64, [f64; 4]), Error> {
        let (val, grad) = self.evaluate::<true>(point, hint)?;

        if grad.iter().any(|g| !g.is_finite()) {
            return Err(Error::NonFinite);
        }

        Ok((finite(val)?, grad))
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
        self.eval_with_grad_hint(point, &mut cursor.0)
    }

    #[inline]
    fn evaluate<const GRAD: bool>(
        &self,
        point: [f64; 4],
        hint: &mut [usize; 4],
    ) -> Result<(f64, [f64; 4]), Error> {
        let c0 = locate(&self.data, 0, point[0], &mut hint[0])?;
        let c1 = locate(&self.data, 1, point[1], &mut hint[1])?;
        let c2 = locate(&self.data, 2, point[2], &mut hint[2])?;
        let c3 = locate(&self.data, 3, point[3], &mut hint[3])?;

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

                        acc_val += eval_corner_4d(&t, [w0, w1, w2, w3], [s0, s1, s2, s3]);

                        if need_g0 {
                            acc_d0 += eval_corner_4d(&t, [dw0, w1, w2, w3], [ds0, s1, s2, s3]);
                        }

                        if need_g1 {
                            acc_d1 += eval_corner_4d(&t, [w0, dw1, w2, w3], [s0, ds1, s2, s3]);
                        }

                        if need_g2 {
                            acc_d2 += eval_corner_4d(&t, [w0, w1, dw2, w3], [s0, s1, ds2, s3]);
                        }

                        if need_g3 {
                            acc_d3 += eval_corner_4d(&t, [w0, w1, w2, dw3], [s0, s1, s2, ds3]);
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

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

use super::Error;
use super::cubic::slopes as pchip_1d;

mod bicubic;
mod quadricubic;
mod sparse;
#[cfg(test)]
mod tests;
mod tricubic;

pub use bicubic::MonotoneBicubicGrid;
pub use quadricubic::MonotoneQuadricubicGrid;
pub use sparse::SparseChebyshevGrid;
pub use tricubic::MonotoneTricubicGrid;

#[inline]
pub(super) fn hermite_basis(t: f64, r: f64) -> [f64; 4] {
    let t2 = t * t;
    let r2 = r * r;
    [(1.0 + 2.0 * t) * r2, t2 * (1.0 + 2.0 * r), t * r2, -t2 * r]
}

#[inline]
pub(super) fn hermite_basis_deriv(t: f64, r: f64) -> [f64; 4] {
    let s = 6.0 * t * r;
    [-s, s, r * (1.0 - 3.0 * t), t * (3.0 * t - 2.0)]
}

#[inline]
pub(super) fn dot4(a: [f64; 4], b: [f64; 4]) -> f64 {
    a[0].mul_add(b[0], a[1].mul_add(b[1], a[2].mul_add(b[2], a[3] * b[3])))
}

#[inline]
pub(super) fn mat_vec4(m: &[[f64; 4]; 4], v: [f64; 4]) -> [f64; 4] {
    [dot4(m[0], v), dot4(m[1], v), dot4(m[2], v), dot4(m[3], v)]
}

/// Tighten 1D PCHIP slopes along one grid slice so that every edge's Bernstein
/// control points satisfy $b_0 \le b_1 \le b_2 \le b_3$ (for increasing segments)
/// or $b_0 \ge b_1 \ge b_2 \ge b_3$ (for decreasing segments), i.e. $\alpha + \beta \le 3$,
/// and optionally satisfy strict positivity ($b_1 \ge 0, b_2 \ge 0$).
pub(super) fn enforce_bernstein_edge_slopes(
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

#[derive(Clone, Copy)]
struct CornerTwistCell {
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
}

/// Intersect the feasible Bernstein interval `[lo, hi]` for the mixed derivative
/// $f_{uv}$ at one corner of a 2D cell `[0, hx] × [0, hy]` so that the interior
/// Bézier control point $b_{\text{int}}$ preserves both cell monotonicity and
/// convex-hull range bounds (and positivity when requested).
fn clamp_2d_corner_twist(cell: CornerTwistCell, lo: &mut f64, hi: &mut f64) {
    let CornerTwistCell {
        f00,
        f10,
        f01,
        f11,
        fx00,
        fy00,
        fx10,
        fy01,
        hx,
        hy,
        sign_x,
        sign_y,
        enforce_positivity,
    } = cell;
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

#[derive(Clone, Copy)]
pub(super) struct Monotone2dConfig {
    pub(super) nx: usize,
    pub(super) ny: usize,
    pub(super) periodic_x: bool,
    pub(super) periodic_y: bool,
    pub(super) enforce_positivity: bool,
}

pub(super) struct Monotone2dDerivs {
    pub(super) fx: Vec<f64>,
    pub(super) fy: Vec<f64>,
    pub(super) fxy: Vec<f64>,
}

/// Compute strictly shape-preserving `(fx, fy, fxy)` on a 2D slice of shape `nx × ny`.
pub(super) fn compute_monotone_2d_derivatives(
    cfg: Monotone2dConfig,
    kx: impl Fn(usize) -> f64,
    ky: impl Fn(usize) -> f64,
    val: impl Fn(usize, usize) -> f64,
) -> Result<Monotone2dDerivs, Error> {
    let Monotone2dConfig {
        nx,
        ny,
        periodic_x,
        periodic_y,
        enforce_positivity,
    } = cfg;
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
                    CornerTwistCell {
                        f00: val(i, j),
                        f10: val(i + 1, j),
                        f01: val(i, j + 1),
                        f11: val(i + 1, j + 1),
                        fx00: fx[idx],
                        fy00: fy[idx],
                        fx10: fx[(i + 1) * ny + j],
                        fy01: fy[i * ny + (j + 1)],
                        hx: kx(i + 1) - kx(i),
                        hy: ky(j + 1) - ky(j),
                        sign_x: 1.0,
                        sign_y: 1.0,
                        enforce_positivity,
                    },
                    &mut lo,
                    &mut hi,
                );
            }

            // Cell (i - 1, j) -> (-1, +1)
            if i > 0 && j + 1 < ny {
                clamp_2d_corner_twist(
                    CornerTwistCell {
                        f00: val(i, j),
                        f10: val(i - 1, j),
                        f01: val(i, j + 1),
                        f11: val(i - 1, j + 1),
                        fx00: fx[idx],
                        fy00: fy[idx],
                        fx10: fx[(i - 1) * ny + j],
                        fy01: fy[i * ny + (j + 1)],
                        hx: kx(i) - kx(i - 1),
                        hy: ky(j + 1) - ky(j),
                        sign_x: -1.0,
                        sign_y: 1.0,
                        enforce_positivity,
                    },
                    &mut lo,
                    &mut hi,
                );
            }

            // Cell (i, j - 1) -> (+1, -1)
            if i + 1 < nx && j > 0 {
                clamp_2d_corner_twist(
                    CornerTwistCell {
                        f00: val(i, j),
                        f10: val(i + 1, j),
                        f01: val(i, j - 1),
                        f11: val(i + 1, j - 1),
                        fx00: fx[idx],
                        fy00: fy[idx],
                        fx10: fx[(i + 1) * ny + j],
                        fy01: fy[i * ny + (j - 1)],
                        hx: kx(i + 1) - kx(i),
                        hy: ky(j) - ky(j - 1),
                        sign_x: 1.0,
                        sign_y: -1.0,
                        enforce_positivity,
                    },
                    &mut lo,
                    &mut hi,
                );
            }

            // Cell (i - 1, j - 1) -> (-1, -1)
            if i > 0 && j > 0 {
                clamp_2d_corner_twist(
                    CornerTwistCell {
                        f00: val(i, j),
                        f10: val(i - 1, j),
                        f01: val(i, j - 1),
                        f11: val(i - 1, j - 1),
                        fx00: fx[idx],
                        fy00: fy[idx],
                        fx10: fx[(i - 1) * ny + j],
                        fy01: fy[i * ny + (j - 1)],
                        hx: kx(i) - kx(i - 1),
                        hy: ky(j) - ky(j - 1),
                        sign_x: -1.0,
                        sign_y: -1.0,
                        enforce_positivity,
                    },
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

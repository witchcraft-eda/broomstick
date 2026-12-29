//! Dense-output cubic Hermite event root-finder (`HermiteEventLocator`) for
//! ODE/DAE zero-crossing detection over step intervals `[t0, t1]`.
//!
//! Evaluates the exact cubic Hermite interpolant given `(y0, dy0, y1, dy1)` and
//! refines any bracketed sign change $g(t, y(t)) = 0$ (with optional
//! rising/falling/either direction filtering and multi-event earliest-crossing
//! selection) via a safeguarded Brent/Illinois scalar root-finder in `2–8`
//! scalar evaluations with **zero heap allocations** in the search loop.
//!
//! Pure `#![no_std]` (`alloc`-backed for multi-dimensional workspaces) with
//! `#![forbid(unsafe_code)]`.

#[cfg(feature = "alloc")]
use alloc::vec;
#[cfg(feature = "alloc")]
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::Arithmetic as _;

#[cfg(feature = "alloc")]
use crate::Error;

/// Zero-crossing direction filter for event detection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CrossingDirection {
    /// Trigger only on negative-to-positive crossings ($g$ increasing through `0`).
    Rising,
    /// Trigger only on positive-to-negative crossings ($g$ decreasing through `0`).
    Falling,
    /// Trigger on crossings in either direction.
    Either,
}

#[cfg(feature = "alloc")]
impl CrossingDirection {
    #[inline]
    const fn matches(self, observed: Self) -> bool {
        match self {
            Self::Either => true,
            Self::Rising => matches!(observed, Self::Rising),
            Self::Falling => matches!(observed, Self::Falling),
        }
    }
}

/// Located zero-crossing event on a Hermite dense-output interval `[t0, t1]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EventCrossing {
    /// Located crossing time $t^* \in [t_0, t_1]$.
    pub time: f64,
    /// Event function residual $g(t^*, y(t^*))$ at `time`.
    pub residual: f64,
    /// Observed direction of the crossing (`Rising` or `Falling`).
    pub direction: CrossingDirection,
    /// Index of the winning event (`0` for single-event searches).
    pub event_index: usize,
    /// Number of scalar event evaluations performed during bracketing and refinement.
    pub evaluations: usize,
}

/// Evaluate a scalar cubic Hermite interpolant on `[t0, t1]` at time `t` given
/// endpoint values `(y0, y1)` and derivatives `(dy0, dy1)`.
#[inline]
#[must_use]
pub fn hermite_eval_scalar(t0: f64, t1: f64, y0: f64, dy0: f64, y1: f64, dy1: f64, t: f64) -> f64 {
    if t == t0 {
        return y0;
    }

    if t == t1 {
        return y1;
    }

    let h = t1 - t0;
    let theta = (t - t0) / h;
    let r = 1.0 - theta;
    let s = theta * theta * (3.0 - 2.0 * theta);
    let base = (1.0 - s) * y0 + s * y1;

    (theta * r * h).mul_add(r * dy0 - theta * dy1, base)
}

/// Evaluate a scalar cubic Hermite interpolant and its exact time derivative
/// `(y(t), dy/dt(t))` on `[t0, t1]` at time `t`.
#[inline]
#[must_use]
pub fn hermite_eval_with_deriv_scalar(
    t0: f64,
    t1: f64,
    y0: f64,
    dy0: f64,
    y1: f64,
    dy1: f64,
    t: f64,
) -> (f64, f64) {
    if t == t0 {
        return (y0, dy0);
    }

    if t == t1 {
        return (y1, dy1);
    }

    let h = t1 - t0;
    let theta = (t - t0) / h;
    let r = 1.0 - theta;
    let s = theta * theta * (3.0 - 2.0 * theta);
    let base = (1.0 - s) * y0 + s * y1;
    let val = (theta * r * h).mul_add(r * dy0 - theta * dy1, base);

    let sec = (y1 - y0) / h;
    let deriv =
        6.0 * theta * r * sec + r * (1.0 - 3.0 * theta) * dy0 + theta * (3.0 * theta - 2.0) * dy1;

    (val, deriv)
}

/// Check whether `(g0, g1)` defines a directional zero crossing on `(t0, t1]`.
///
/// Follows standard ODE event semantics: `g0 == 0.0` at the left step boundary
/// does not re-trigger an event from the previous step, whereas hitting zero at
/// the right endpoint `g1 == 0.0` with nonzero `g0` triggers cleanly.
#[cfg(feature = "alloc")]
#[inline]
fn classify_sign_change(g0: f64, g1: f64) -> Option<CrossingDirection> {
    if g0 < 0.0 && g1 >= 0.0 {
        Some(CrossingDirection::Rising)
    } else if g0 > 0.0 && g1 <= 0.0 {
        Some(CrossingDirection::Falling)
    } else {
        None
    }
}

/// Exact cancellation-free forward quadratic interpolant root in `(a, b)`
/// through bracket endpoints `(a, fa)`, `(b, fb)` (`fa * fb < 0`, `a < b`) and
/// a third distinct point `(c, fc)`.
///
/// Because `P(a) = fa` and `P(b) = fb` have opposite signs, the interpolating
/// quadratic is mathematically guaranteed to have a unique simple root strictly
/// inside `(a, b)` — unlike inverse quadratic interpolation, it never suffers
/// from vertical-tangent blowup near flat inflections.
#[cfg(feature = "alloc")]
#[inline]
fn forward_quadratic_candidate(
    (a, fa): (f64, f64),
    (b, fb): (f64, f64),
    (c, fc): (f64, f64),
) -> Option<f64> {
    let h = b - a;
    let d_cb = c - b;
    let d_ca = c - a;

    if h <= 0.0 || d_cb == 0.0 || d_ca == 0.0 {
        return None;
    }

    let f_ab = (fb - fa) / h;
    let f_bc = (fc - fb) / d_cb;
    let qa = (f_bc - f_ab) / d_ca;
    let qb = f_ab - qa * h;
    let qc = fa;

    if !qa.is_finite() || !qb.is_finite() {
        return None;
    }

    let disc = qb * qb - 4.0 * qa * qc;

    if !disc.is_finite() || disc < 0.0 {
        return None;
    }

    #[cfg(not(feature = "std"))]
    use broomstick_core::Elementary as _;

    let s = disc.sqrt();
    let p_deriv = if fa < 0.0 { s } else { -s };

    let u = if (qb >= 0.0) == (p_deriv >= 0.0) {
        let denom = qb + p_deriv;

        if denom == 0.0 {
            return None;
        }

        -2.0 * qc / denom
    } else {
        if qa == 0.0 {
            return None;
        }

        (p_deriv - qb) / (2.0 * qa)
    };

    let cand = a + u;
    (cand.is_finite() && cand >= a && cand <= b).then_some(cand)
}

/// Four-point forward Newton cubic interpolant root in `(a, b)` seeded from the
/// exact forward quadratic root `t_init`.
///
/// Exact in a single step on any cubic polynomial (including every linear
/// threshold crossing on a cubic Hermite dense-output segment) and achieves
/// order ~1.93 on smooth nonlinear waveforms while never dividing by small
/// slopes like inverse polynomial interpolation.
#[cfg(feature = "alloc")]
#[inline]
fn forward_cubic_candidate(
    (x0, f0): (f64, f64),
    (x1, f1): (f64, f64),
    (x2, f2): (f64, f64),
    (x3, f3): (f64, f64),
    t_init: f64,
) -> Option<f64> {
    let dx01 = x1 - x0;
    let dx12 = x2 - x1;
    let dx23 = x3 - x2;
    let dx02 = x2 - x0;
    let dx13 = x3 - x1;
    let dx03 = x3 - x0;

    if dx01 == 0.0 || dx12 == 0.0 || dx23 == 0.0 || dx02 == 0.0 || dx13 == 0.0 || dx03 == 0.0 {
        return None;
    }

    let d01 = (f1 - f0) / dx01;
    let d12 = (f2 - f1) / dx12;
    let d23 = (f3 - f2) / dx23;
    let d012 = (d12 - d01) / dx02;
    let d123 = (d23 - d12) / dx13;
    let d0123 = (d123 - d012) / dx03;

    if !d0123.is_finite() {
        return None;
    }

    let mut t = t_init;
    let eps = 1e-15 * dx01;

    for _ in 0..8 {
        let u0 = t - x0;
        let u1 = t - x1;
        let u2 = t - x2;

        let p = f0 + u0 * (d01 + u1 * (d012 + u2 * d0123));
        let dp = d01 + d012 * (u0 + u1) + d0123 * (u0 * u1 + u0 * u2 + u1 * u2);

        if !p.is_finite() || !dp.is_finite() || dp == 0.0 {
            return None;
        }

        let step = p / dp;
        let next = t - step;

        if !next.is_finite() {
            return None;
        }

        if next < x0 || next > x1 {
            // Allow 1-ULP overshoot past an already-converged bracket endpoint.
            let clamped = next.clamp(x0, x1);

            if (next - clamped).abs() <= 4.0 * f64::EPSILON * dx01.max(1.0) {
                return Some(clamped);
            }

            return None;
        }

        t = next;

        if step.abs() <= eps {
            break;
        }
    }

    (t.is_finite() && t >= x0 && t <= x1).then_some(t)
}

/// Fast zero-allocation Illinois / Anderson–Björck + Brent / forward-cubic
/// scalar root refiner on an already-bracketed interval `(ta, fa)` to
/// `(tb, fb)` (`fa * fb <= 0`).
///
/// Combines 4-point forward Newton cubic and 3-point exact forward quadratic
/// interpolation with Anderson–Björck (Illinois-family) weighted secant,
/// Brent minimum-step bracket collapse, and guaranteed bisection fallback.
/// Converges to `tol_t = 1e-12` in `2–8` scalar evaluations on smooth cubic
/// and sinusoidal waveforms with zero heap allocations.
#[cfg(feature = "alloc")]
fn refine_bracket_fast(
    (ta, fa): (f64, f64),
    (tb, fb): (f64, f64),
    tol_t: f64,
    tol_g: f64,
    max_iters: usize,
    mut eval: impl FnMut(f64) -> Result<f64, Error>,
) -> Result<(f64, f64, usize), Error> {
    if fb == 0.0 || (tol_g > 0.0 && fb.abs() <= tol_g) {
        return Ok((tb, fb, 0));
    }

    if fa == 0.0 {
        return Ok((ta, fa, 0));
    }

    // Maintain enclosing bracket [a, b] with a < b and weighted Illinois values (wa, wb).
    let (mut a, mut fa_cur, mut b, mut fb_cur) = if ta < tb {
        (ta, fa, tb, fb)
    } else {
        (tb, fb, ta, fa)
    };
    let mut wa = fa_cur;
    let mut wb = fb_cur;

    // Track the two most recently displaced points for forward cubic / quadratic interpolation.
    let mut prev: Option<(f64, f64)> = None;
    let mut prev2: Option<(f64, f64)> = None;
    let mut last_side: i8 = 0; // -1 = left replaced, +1 = right replaced
    let mut same_side_streak = 0_usize;
    let mut stalled_steps = 0_usize;
    let mut width_anchor = b - a;
    let mut evals = 0_usize;

    for _ in 0..max_iters {
        let (best_x, best_f, other_x) = if fa_cur.abs() <= fb_cur.abs() {
            (a, fa_cur, b)
        } else {
            (b, fb_cur, a)
        };

        let tol_step = 2.0 * f64::EPSILON * best_x.abs() + 0.5 * tol_t;

        if (b - a) <= 2.0 * tol_step || best_f == 0.0 || (tol_g > 0.0 && best_f.abs() <= tol_g) {
            return Ok((best_x, best_f, evals));
        }

        // Choose candidate:
        // - If neither bracket width nor residual magnitude improved for 4 steps,
        //   bisect for guaranteed O(log(1/tol)) worst-case convergence.
        // - Prefer 4-point forward cubic seeded from the exact 3-point forward
        //   quadratic root, falling back to Anderson–Björck (Illinois) secant.
        let mut candidate = if stalled_steps >= 4 {
            stalled_steps = 0;
            width_anchor = b - a;
            a.midpoint(b)
        } else {
            let allow_poly = same_side_streak < 3 || stalled_steps == 0;
            let quad = if allow_poly {
                prev.and_then(|p| forward_quadratic_candidate((a, fa_cur), (b, fb_cur), p))
            } else {
                None
            };

            let poly = quad.map(|x_quad| {
                prev.zip(prev2)
                    .and_then(|(p1, p2)| {
                        forward_cubic_candidate((a, fa_cur), (b, fb_cur), p1, p2, x_quad)
                    })
                    .unwrap_or(x_quad)
            });

            if let Some(x_poly) = poly {
                x_poly
            } else {
                let denom = wb - wa;

                if denom == 0.0 || !denom.is_finite() {
                    a.midpoint(b)
                } else {
                    let sec = if wa.abs() <= wb.abs() {
                        a - (wa / denom) * (b - a)
                    } else {
                        b - (wb / denom) * (b - a)
                    };

                    if sec >= a && sec <= b {
                        sec
                    } else {
                        a.midpoint(b)
                    }
                }
            }
        };

        // Brent minimum-step collapse: if the interpolation point lands within
        // `1.9 * tol_step` of `best_x`, step across the predicted root by
        // `1.9 * tol_step` (< tol_t) toward `other_x` so a single evaluation
        // flips sign and certifies bracket width `<= tol_t`.
        let collapse_step = 1.9 * tol_step;

        if (candidate - best_x).abs() < collapse_step {
            let dir = if other_x > best_x { 1.0 } else { -1.0 };
            let nudged = best_x + dir * collapse_step;

            if nudged > a && nudged < b {
                candidate = nudged;
            }
        }

        if !(candidate > a && candidate < b) {
            candidate = a.midpoint(b);
        }

        if candidate == a || candidate == b {
            return Ok((best_x, best_f, evals));
        }

        let prev_best_abs = best_f.abs();
        let fc = eval(candidate)?;
        evals += 1;

        if !fc.is_finite() {
            return Err(Error::NonFinite);
        }

        if fc == 0.0 || (tol_g > 0.0 && fc.abs() <= tol_g) {
            return Ok((candidate, fc, evals));
        }

        // Update bracket and apply Anderson–Björck (Illinois-family) weighting
        // to the retained endpoint whenever the same side is replaced repeatedly.
        if (fc > 0.0) == (fa_cur > 0.0) {
            if last_side == -1 {
                same_side_streak += 1;
                let gamma = 1.0 - fc / fa_cur;
                let factor = if gamma > 0.0 && gamma.is_finite() {
                    gamma
                } else {
                    0.5
                };
                wb *= factor;
            } else {
                last_side = -1;
                same_side_streak = 1;
                wb = fb_cur;
            }

            prev2 = prev;
            prev = Some((a, fa_cur));
            a = candidate;
            fa_cur = fc;
            wa = fc;
        } else {
            if last_side == 1 {
                same_side_streak += 1;
                let gamma = 1.0 - fc / fb_cur;
                let factor = if gamma > 0.0 && gamma.is_finite() {
                    gamma
                } else {
                    0.5
                };
                wa *= factor;
            } else {
                last_side = 1;
                same_side_streak = 1;
                wa = fa_cur;
            }

            prev2 = prev;
            prev = Some((b, fb_cur));
            b = candidate;
            fb_cur = fc;
            wb = fc;
        }

        if (b - a) <= 0.5 * width_anchor || fc.abs() <= 0.5 * prev_best_abs {
            if (b - a) <= 0.5 * width_anchor {
                width_anchor = b - a;
            }
            stalled_steps = 0;
        } else {
            stalled_steps += 1;
        }
    }

    let (best_x, best_f) = if fa_cur.abs() <= fb_cur.abs() {
        (a, fa_cur)
    } else {
        (b, fb_cur)
    };

    Err(Error::NoConvergence {
        iterations: max_iters,
        estimate: best_x,
        residual: best_f,
    })
}

/// Reusable zero-warm-allocation dense-output cubic Hermite event root-finder.
///
/// Pre-allocates the state interpolation workspace once for state dimension
/// `dim`; every call to [`Self::locate_crossing`],
/// [`Self::locate_crossing_with_endpoints`], and
/// [`Self::locate_earliest_crossing`] executes with **zero heap allocations**.
#[cfg(feature = "alloc")]
#[derive(Clone, Debug)]
pub struct HermiteEventLocator {
    dim: usize,
    tol_t: f64,
    tol_g: f64,
    max_iterations: usize,
    subintervals: usize,
    y_buf: Vec<f64>,
    dy_buf: Vec<f64>,
}

#[cfg(feature = "alloc")]
impl HermiteEventLocator {
    /// Create a pre-allocated Hermite event locator for state dimension `dim`
    /// and crossing-time tolerance `tol_t > 0`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidTolerance`] if `dim == 0` or `tol_t` is
    /// non-finite or non-positive.
    pub fn new(dim: usize, tol_t: f64) -> Result<Self, Error> {
        if dim == 0 || !tol_t.is_finite() || tol_t <= 0.0 {
            return Err(Error::InvalidTolerance);
        }

        Ok(Self {
            dim,
            tol_t,
            tol_g: 0.0,
            max_iterations: 64,
            subintervals: 1,
            y_buf: vec![0.0_f64; dim],
            dy_buf: vec![0.0_f64; dim],
        })
    }

    /// Set an optional early-stop event residual tolerance (`0.0` disables early
    /// stopping on residual magnitude so convergence is controlled solely by `tol_t`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidTolerance`] if `tol_g` is negative or non-finite.
    pub fn with_tol_g(mut self, tol_g: f64) -> Result<Self, Error> {
        if !tol_g.is_finite() || tol_g < 0.0 {
            return Err(Error::InvalidTolerance);
        }

        self.tol_g = tol_g;
        Ok(self)
    }

    /// Set the maximum scalar refinement iterations per bracket (default `64`).
    #[must_use]
    pub const fn with_max_iterations(mut self, max_iterations: usize) -> Self {
        self.max_iterations = max_iterations;
        self
    }

    /// Subdivide `[t0, t1]` into `subintervals >= 1` uniform probes to detect
    /// interior sign changes even when `g(t0)` and `g(t1)` have the same sign
    /// (default `1`, checking `[t0, t1]` directly).
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidBounds`] if `subintervals == 0`.
    pub fn with_subintervals(mut self, subintervals: usize) -> Result<Self, Error> {
        if subintervals == 0 {
            return Err(Error::InvalidBounds);
        }

        self.subintervals = subintervals;
        Ok(self)
    }

    /// State vector dimension.
    #[inline]
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Configured crossing-time tolerance.
    #[inline]
    #[must_use]
    pub const fn tol_t(&self) -> f64 {
        self.tol_t
    }

    /// Interpolate the cubic Hermite state $y(t)$ into `out` at time `t` on
    /// `[t0, t1]` given `(y0, dy0, y1, dy1)`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidBounds`] for invalid interval/slice dimensions or
    /// [`Error::NonFinite`] if `t0`, `t1`, or `t` is non-finite.
    #[allow(clippy::too_many_arguments)]
    pub fn interpolate_into(
        t0: f64,
        t1: f64,
        y0: &[f64],
        dy0: &[f64],
        y1: &[f64],
        dy1: &[f64],
        t: f64,
        out: &mut [f64],
    ) -> Result<(), Error> {
        let dim = y0.len();

        if !t0.is_finite() || !t1.is_finite() || !t.is_finite() {
            return Err(Error::NonFinite);
        }

        if dim == 0
            || dy0.len() != dim
            || y1.len() != dim
            || dy1.len() != dim
            || out.len() != dim
            || t1 <= t0
        {
            return Err(Error::InvalidBounds);
        }

        eval_hermite_slice(t0, t1, y0, dy0, y1, dy1, t, out);
        Ok(())
    }

    /// Interpolate both the cubic Hermite state $y(t)$ and derivative $\dot{y}(t)$
    /// into `(y_out, dy_out)` at time `t` on `[t0, t1]`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidBounds`] for invalid interval/slice dimensions or
    /// [`Error::NonFinite`] if `t0`, `t1`, or `t` is non-finite.
    #[allow(clippy::too_many_arguments)]
    pub fn interpolate_with_deriv_into(
        t0: f64,
        t1: f64,
        y0: &[f64],
        dy0: &[f64],
        y1: &[f64],
        dy1: &[f64],
        t: f64,
        y_out: &mut [f64],
        dy_out: &mut [f64],
    ) -> Result<(), Error> {
        let dim = y0.len();

        if !t0.is_finite() || !t1.is_finite() || !t.is_finite() {
            return Err(Error::NonFinite);
        }

        if dim == 0
            || dy0.len() != dim
            || y1.len() != dim
            || dy1.len() != dim
            || y_out.len() != dim
            || dy_out.len() != dim
            || t1 <= t0
        {
            return Err(Error::InvalidBounds);
        }

        for i in 0..dim {
            let (yv, dyv) = hermite_eval_with_deriv_scalar(t0, t1, y0[i], dy0[i], y1[i], dy1[i], t);
            y_out[i] = yv;
            dy_out[i] = dyv;
        }

        Ok(())
    }

    /// Access the internal interpolated state buffer populated at the latest
    /// located crossing (length `dim`).
    #[inline]
    #[must_use]
    pub fn last_state(&self) -> &[f64] {
        &self.y_buf
    }

    /// Evaluate and return the interpolated derivative $\dot{y}(t)$ into the
    /// internal buffer and borrow it (zero allocation).
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidBounds`] or [`Error::NonFinite`] on invalid inputs.
    #[allow(clippy::too_many_arguments)]
    pub fn eval_derivative_at(
        &mut self,
        t0: f64,
        t1: f64,
        y0: &[f64],
        dy0: &[f64],
        y1: &[f64],
        dy1: &[f64],
        t: f64,
    ) -> Result<&[f64], Error> {
        Self::interpolate_with_deriv_into(
            t0,
            t1,
            y0,
            dy0,
            y1,
            dy1,
            t,
            &mut self.y_buf,
            &mut self.dy_buf,
        )?;
        Ok(&self.dy_buf)
    }

    /// Locate a single zero crossing of `event_fn(t, y(t)) = 0` over `[t0, t1]`
    /// matching `direction`, with **zero heap allocations**.
    ///
    /// Returns `Ok(None)` when no matching sign change is bracketed on `[t0, t1]`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidBounds`] on slice mismatch or `t1 <= t0`,
    /// [`Error::NonFinite`] on non-finite coordinates/values, or
    /// [`Error::NoConvergence`] if `max_iterations` is exhausted.
    #[allow(clippy::too_many_arguments)]
    pub fn locate_crossing(
        &mut self,
        t0: f64,
        t1: f64,
        y0: &[f64],
        dy0: &[f64],
        y1: &[f64],
        dy1: &[f64],
        direction: CrossingDirection,
        mut event_fn: impl FnMut(f64, &[f64]) -> f64,
    ) -> Result<Option<EventCrossing>, Error> {
        self.validate_inputs(t0, t1, y0, dy0, y1, dy1)?;

        let g0 = event_fn(t0, y0);
        let g1 = event_fn(t1, y1);

        if !g0.is_finite() || !g1.is_finite() {
            return Err(Error::NonFinite);
        }

        let Some(mut crossing) = self.locate_crossing_inner(
            t0,
            t1,
            g0,
            g1,
            y0,
            dy0,
            y1,
            dy1,
            direction,
            0,
            &mut event_fn,
        )?
        else {
            return Ok(None);
        };

        crossing.evaluations += 2;
        Ok(Some(crossing))
    }

    /// Locate a single zero crossing when the endpoint event values
    /// `g0 = g(t0, y0)` and `g1 = g(t1, y1)` are already known, avoiding
    /// redundant endpoint evaluations and performing **zero heap allocations**.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidBounds`], [`Error::NonFinite`], or
    /// [`Error::NoConvergence`].
    #[allow(clippy::too_many_arguments)]
    pub fn locate_crossing_with_endpoints(
        &mut self,
        t0: f64,
        t1: f64,
        g0: f64,
        g1: f64,
        y0: &[f64],
        dy0: &[f64],
        y1: &[f64],
        dy1: &[f64],
        direction: CrossingDirection,
        mut event_fn: impl FnMut(f64, &[f64]) -> f64,
    ) -> Result<Option<EventCrossing>, Error> {
        self.validate_inputs(t0, t1, y0, dy0, y1, dy1)?;

        if !g0.is_finite() || !g1.is_finite() {
            return Err(Error::NonFinite);
        }

        self.locate_crossing_inner(
            t0,
            t1,
            g0,
            g1,
            y0,
            dy0,
            y1,
            dy1,
            direction,
            0,
            &mut event_fn,
        )
    }

    /// Evaluate multiple event functions (`0..directions.len()`) over `[t0, t1]`
    /// and return the **earliest** matching zero crossing in `[t0, t1]` with
    /// **zero heap allocations**.
    ///
    /// Each event `idx` is evaluated through `event_fn(idx, t, y)`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidBounds`], [`Error::NonFinite`], or
    /// [`Error::NoConvergence`].
    #[allow(clippy::too_many_arguments)]
    pub fn locate_earliest_crossing(
        &mut self,
        t0: f64,
        t1: f64,
        y0: &[f64],
        dy0: &[f64],
        y1: &[f64],
        dy1: &[f64],
        directions: &[CrossingDirection],
        mut event_fn: impl FnMut(usize, f64, &[f64]) -> f64,
    ) -> Result<Option<EventCrossing>, Error> {
        self.validate_inputs(t0, t1, y0, dy0, y1, dy1)?;

        if directions.is_empty() {
            return Ok(None);
        }

        let mut earliest: Option<EventCrossing> = None;
        let mut total_evals = 0_usize;

        for (event_idx, &direction) in directions.iter().enumerate() {
            let g0 = event_fn(event_idx, t0, y0);
            let g1 = event_fn(event_idx, t1, y1);
            total_evals += 2;

            if !g0.is_finite() || !g1.is_finite() {
                return Err(Error::NonFinite);
            }

            let found = self.locate_crossing_inner(
                t0,
                t1,
                g0,
                g1,
                y0,
                dy0,
                y1,
                dy1,
                direction,
                event_idx,
                &mut |t, y| event_fn(event_idx, t, y),
            )?;

            if let Some(mut crossing) = found {
                total_evals += crossing.evaluations;
                let is_earlier = match earliest {
                    None => true,
                    Some(prev) => crossing.time < prev.time,
                };

                if is_earlier {
                    crossing.evaluations = total_evals;
                    earliest = Some(crossing);
                }
            }
        }

        if let Some(ref mut win) = earliest {
            win.evaluations = total_evals;
            eval_hermite_slice(t0, t1, y0, dy0, y1, dy1, win.time, &mut self.y_buf);
        }

        Ok(earliest)
    }

    fn validate_inputs(
        &self,
        t0: f64,
        t1: f64,
        y0: &[f64],
        dy0: &[f64],
        y1: &[f64],
        dy1: &[f64],
    ) -> Result<(), Error> {
        if !t0.is_finite()
            || !t1.is_finite()
            || !y0.iter().all(|v| v.is_finite())
            || !dy0.iter().all(|v| v.is_finite())
            || !y1.iter().all(|v| v.is_finite())
            || !dy1.iter().all(|v| v.is_finite())
        {
            return Err(Error::NonFinite);
        }

        if y0.len() != self.dim
            || dy0.len() != self.dim
            || y1.len() != self.dim
            || dy1.len() != self.dim
            || t1 <= t0
        {
            return Err(Error::InvalidBounds);
        }

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn locate_crossing_inner(
        &mut self,
        t0: f64,
        t1: f64,
        g0: f64,
        g1: f64,
        y0: &[f64],
        dy0: &[f64],
        y1: &[f64],
        dy1: &[f64],
        direction: CrossingDirection,
        event_index: usize,
        event_fn: &mut impl FnMut(f64, &[f64]) -> f64,
    ) -> Result<Option<EventCrossing>, Error> {
        let mut probe_evals = 0_usize;

        // Locate the earliest subinterval bracket matching `direction`.
        let bracket = if self.subintervals == 1 {
            classify_sign_change(g0, g1)
                .filter(|&obs| direction.matches(obs))
                .map(|obs| (t0, g0, t1, g1, obs))
        } else {
            let n_sub = self.subintervals;
            let h_sub = (t1 - t0) / (n_sub as f64);
            let mut prev_t = t0;
            let mut prev_g = g0;
            let mut found = None;

            for k in 1..=n_sub {
                let curr_t = if k == n_sub {
                    t1
                } else {
                    t0 + (k as f64) * h_sub
                };
                let curr_g = if k == n_sub {
                    g1
                } else {
                    eval_hermite_slice(t0, t1, y0, dy0, y1, dy1, curr_t, &mut self.y_buf);
                    probe_evals += 1;
                    let val = event_fn(curr_t, &self.y_buf);

                    if !val.is_finite() {
                        return Err(Error::NonFinite);
                    }

                    val
                };

                if let Some(obs) = classify_sign_change(prev_g, curr_g)
                    && direction.matches(obs)
                {
                    found = Some((prev_t, prev_g, curr_t, curr_g, obs));
                    break;
                }

                prev_t = curr_t;
                prev_g = curr_g;
            }

            found
        };

        let Some((ta, fa, tb, fb, observed_dir)) = bracket else {
            return Ok(None);
        };

        let tol_t = self.tol_t;
        let tol_g = self.tol_g;
        let max_iters = self.max_iterations;
        let y_buf = &mut self.y_buf;

        let (root_t, root_g, refine_evals) =
            refine_bracket_fast((ta, fa), (tb, fb), tol_t, tol_g, max_iters, |t| {
                eval_hermite_slice(t0, t1, y0, dy0, y1, dy1, t, y_buf);
                Ok(event_fn(t, y_buf))
            })?;

        eval_hermite_slice(t0, t1, y0, dy0, y1, dy1, root_t, &mut self.y_buf);

        Ok(Some(EventCrossing {
            time: root_t,
            residual: root_g,
            direction: observed_dir,
            event_index,
            evaluations: probe_evals + refine_evals,
        }))
    }
}

#[cfg(feature = "alloc")]
#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_hermite_slice(
    t0: f64,
    t1: f64,
    y0: &[f64],
    dy0: &[f64],
    y1: &[f64],
    dy1: &[f64],
    t: f64,
    out: &mut [f64],
) {
    if t == t0 {
        out.copy_from_slice(y0);
        return;
    }

    if t == t1 {
        out.copy_from_slice(y1);
        return;
    }

    let h = t1 - t0;
    let theta = (t - t0) / h;
    let r = 1.0 - theta;
    let s = theta * theta * (3.0 - 2.0 * theta);
    let one_minus_s = 1.0 - s;
    let tr_h = theta * r * h;

    for i in 0..out.len() {
        let base = one_minus_s * y0[i] + s * y1[i];
        out[i] = tr_h.mul_add(r * dy0[i] - theta * dy1[i], base);
    }
}

#[cfg(all(test, feature = "alloc"))]
mod tests {
    use super::*;

    #[test]
    fn hermite_event_locator_hits_exact_cubic_crossing_to_1e_12_in_few_evals() {
        // Exact cubic: y(t) = t^3 + 0.25*t - 0.5 on [0.0, 1.0].
        // Exact real root solved via Cardano: t^3 + 0.25*t - 0.5 = 0.
        let poly = |t: f64| t * t * t + 0.25 * t - 0.5;
        let dpoly = |t: f64| 3.0 * t * t + 0.25;
        let p = 0.25_f64;
        let q = -0.5_f64;
        let disc = (0.5 * q) * (0.5 * q) + (p / 3.0).powi(3);
        let exact_t = (-0.5 * q + disc.sqrt()).cbrt() + (-0.5 * q - disc.sqrt()).cbrt();

        let t0 = 0.0;
        let t1 = 1.0;
        let y0 = [poly(t0)];
        let dy0 = [dpoly(t0)];
        let y1 = [poly(t1)];
        let dy1 = [dpoly(t1)];

        let mut locator = HermiteEventLocator::new(1, 1e-12).unwrap();

        // Rising crossing matches Rising and Either, rejected by Falling.
        let rising = locator
            .locate_crossing(
                t0,
                t1,
                &y0,
                &dy0,
                &y1,
                &dy1,
                CrossingDirection::Rising,
                |_, y| y[0],
            )
            .unwrap()
            .unwrap();

        let falling = locator
            .locate_crossing(
                t0,
                t1,
                &y0,
                &dy0,
                &y1,
                &dy1,
                CrossingDirection::Falling,
                |_, y| y[0],
            )
            .unwrap();

        assert!(falling.is_none());
        assert_eq!(rising.direction, CrossingDirection::Rising);
        assert!(
            (rising.time - exact_t).abs() < 1e-12,
            "cubic crossing error {:e}",
            (rising.time - exact_t).abs()
        );
        assert!(
            (2..=8).contains(&rising.evaluations),
            "expected 2..=8 evals, got {}",
            rising.evaluations
        );
    }

    #[test]
    fn hermite_event_locator_handles_sinusoidal_waveforms_and_earliest_event_selection() {
        // 2-channel sinusoidal dense-output step [t0, t1] with h = 0.0025 where
        // cubic Hermite interpolation error (h^4 / 384) is < 1.1e-13:
        // Channel 0: sin(t) crosses 0.503 rising at asin(0.503) ~ 0.527149.
        // Channel 1: cos(t) crosses 0.865 falling at acos(0.865) ~ 0.525587 (EARLIER!).
        let t0 = 0.525_f64;
        let t1 = 0.5275_f64;
        let exact_t0 = 0.503_f64.asin();
        let exact_t1 = 0.865_f64.acos();

        assert!(t0 < exact_t1 && exact_t1 < exact_t0 && exact_t0 < t1);

        let y0 = [t0.sin(), t0.cos()];
        let dy0 = [t0.cos(), -t0.sin()];
        let y1 = [t1.sin(), t1.cos()];
        let dy1 = [t1.cos(), -t1.sin()];

        let mut locator = HermiteEventLocator::new(2, 1e-12).unwrap();

        // Single-event rising check on channel 0.
        let ev0 = locator
            .locate_crossing(
                t0,
                t1,
                &y0,
                &dy0,
                &y1,
                &dy1,
                CrossingDirection::Rising,
                |_, y| y[0] - 0.503,
            )
            .unwrap()
            .unwrap();

        assert!(
            (ev0.time - exact_t0).abs() < 1e-12,
            "sinusoidal crossing error {:e}",
            (ev0.time - exact_t0).abs()
        );
        assert!(
            (2..=8).contains(&ev0.evaluations),
            "expected 2..=8 evals, got {}",
            ev0.evaluations
        );

        // Multi-event earliest-crossing selection picks event 1 (falling cos) first!
        let dirs = [CrossingDirection::Rising, CrossingDirection::Falling];
        let earliest = locator
            .locate_earliest_crossing(t0, t1, &y0, &dy0, &y1, &dy1, &dirs, |idx, _, y| match idx {
                0 => y[0] - 0.503,
                _ => y[1] - 0.865,
            })
            .unwrap()
            .unwrap();

        assert_eq!(earliest.event_index, 1);
        assert_eq!(earliest.direction, CrossingDirection::Falling);
        assert!(
            (earliest.time - exact_t1).abs() < 1e-12,
            "earliest sinusoidal crossing error {:e}",
            (earliest.time - exact_t1).abs()
        );

        // If event 1 is filtered to Rising only, event 0 becomes the earliest match.
        let dirs_rising_only = [CrossingDirection::Rising, CrossingDirection::Rising];
        let second = locator
            .locate_earliest_crossing(
                t0,
                t1,
                &y0,
                &dy0,
                &y1,
                &dy1,
                &dirs_rising_only,
                |idx, _, y| match idx {
                    0 => y[0] - 0.503,
                    _ => y[1] - 0.865,
                },
            )
            .unwrap()
            .unwrap();

        assert_eq!(second.event_index, 0);
        assert!((second.time - exact_t0).abs() < 1e-12);

        // Wide-interval exact sinusoidal event function g(t, y) = sin(t) - 0.5 on [0, 1].
        let wide = locator
            .locate_crossing(
                0.0,
                1.0,
                &[0.0, 0.0],
                &[0.0, 0.0],
                &[0.0, 0.0],
                &[0.0, 0.0],
                CrossingDirection::Rising,
                |t, _| t.sin() - 0.5,
            )
            .unwrap()
            .unwrap();

        assert!((wide.time - core::f64::consts::FRAC_PI_6).abs() < 1e-12);
        assert!(
            (2..=8).contains(&wide.evaluations),
            "wide sinusoidal expected 2..=8 evals, got {}",
            wide.evaluations
        );
    }

    #[test]
    fn hermite_event_locator_subintervals_detect_same_sign_interior_pulse() {
        // Quadratic pulse y(t) = 0.25 - (t - 0.5)^2 over [0, 1] is negative at
        // both endpoints (y(0) = y(1) = 0? Use 0.16 - (t - 0.5)^2: -0.09 at 0, 1;
        // rises through 0 at t = 0.1 and falls through 0 at t = 0.9!).
        let y = |t: f64| 0.16 - (t - 0.5) * (t - 0.5);
        let dy = |t: f64| -2.0 * (t - 0.5);

        let mut locator = HermiteEventLocator::new(1, 1e-12)
            .unwrap()
            .with_subintervals(4)
            .unwrap();

        let rise = locator
            .locate_crossing(
                0.0,
                1.0,
                &[y(0.0)],
                &[dy(0.0)],
                &[y(1.0)],
                &[dy(1.0)],
                CrossingDirection::Rising,
                |_, s| s[0],
            )
            .unwrap()
            .unwrap();

        let fall = locator
            .locate_crossing(
                0.0,
                1.0,
                &[y(0.0)],
                &[dy(0.0)],
                &[y(1.0)],
                &[dy(1.0)],
                CrossingDirection::Falling,
                |_, s| s[0],
            )
            .unwrap()
            .unwrap();

        assert!((rise.time - 0.1).abs() < 1e-12);
        assert!((fall.time - 0.9).abs() < 1e-12);
    }
}

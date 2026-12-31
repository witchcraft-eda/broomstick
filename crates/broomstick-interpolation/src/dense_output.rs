//! Stack-allocated, zero-allocation continuous-output polynomial evaluator
//! ([`DenseOutputPoly`]) for adaptive ODE/DAE integrators and event locators.
//!
//! Supports direct scaled Taylor/monomial coefficients on
//! $\theta = (t - t_0)/h \in [0, 1]$, cubic Hermite endpoints matching
//! `broomstick_roots::HermiteEventLocator`, Nordsieck history arrays
//! $[y_n, h y'_n, \frac{h^2}{2!} y''_n, \dots, \frac{h^q}{q!} y^{(q)}_n]$,
//! and Newton divided differences, with simultaneous Horner evaluation of
//! value, 1st derivative, and 2nd derivative (`eval`, `eval_deriv`,
//! `eval_deriv2`, `eval_jet`), plus zero-allocation level-crossing location
//! and Hermite endpoint hooks.
//!
//! Pure `#![no_std]`, zero-allocation (`Copy`), `#![forbid(unsafe_code)]`.

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Arithmetic as _, Magnitude as _};

use super::Error;

/// Direction filter for level-crossing event location on a [`DenseOutputPoly`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum CrossingDirection {
    /// Trigger only on rising crossings ($P(t)$ crossing from `< target` to
    /// `>= target` along the step direction from `t0` to `t1`).
    Rising,
    /// Trigger only on falling crossings ($P(t)$ crossing from `> target` to
    /// `<= target` along the step direction from `t0` to `t1`).
    Falling,
    /// Trigger on crossings in either direction.
    Either,
}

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

#[inline]
fn classify_crossing(fa: f64, fb: f64) -> Option<CrossingDirection> {
    if fa < 0.0 && fb >= 0.0 {
        Some(CrossingDirection::Rising)
    } else if fa > 0.0 && fb <= 0.0 {
        Some(CrossingDirection::Falling)
    } else {
        None
    }
}

/// Stack-backed continuous-output polynomial $P(t) = \sum_{k=0}^{d} c_k \theta^k$
/// in scaled coordinate $\theta = (t - t_0) / h$ ($h = t_1 - t_0 \ne 0$).
///
/// The const generic `MAX_COEFFS` sets the maximum number of polynomial
/// coefficients (default `8`, supporting up to degree `7` — sufficient for
/// cubic/quintic Hermite, BDF-5/6 Nordsieck history, and DOP853 dense output).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DenseOutputPoly<const MAX_COEFFS: usize = 8> {
    t0: f64,
    t1: f64,
    h: f64,
    len: usize,
    coeffs: [f64; MAX_COEFFS],
}

impl<const MAX_COEFFS: usize> DenseOutputPoly<MAX_COEFFS> {
    /// Construct from direct scaled monomial coefficients
    /// $P(t) = \sum_{k=0}^{d} c_k ((t - t_0)/(t_1 - t_0))^k$ on `[t0, t1]`.
    ///
    /// Supports both forward ($t_1 > t_0$) and backward ($t_1 < t_0$) steps.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonFinite`] if `t0`, `t1`, or `t1 - t0` is non-finite or
    /// `t1 == t0`, [`Error::Shape`] if `coeffs` is empty or exceeds `MAX_COEFFS`,
    /// or [`Error::NonFiniteSample`] if any coefficient is non-finite.
    pub fn from_monomial(t0: f64, t1: f64, coeffs: &[f64]) -> Result<Self, Error> {
        if !t0.is_finite() || !t1.is_finite() {
            return Err(Error::NonFinite);
        }

        let h = t1 - t0;

        if !h.is_finite() || h == 0.0 {
            return Err(Error::NonFinite);
        }

        if coeffs.is_empty() || coeffs.len() > MAX_COEFFS {
            return Err(Error::Shape);
        }

        if let Some(index) = coeffs.iter().position(|v| !v.is_finite()) {
            return Err(Error::NonFiniteSample { index });
        }

        let mut buf = [0.0_f64; MAX_COEFFS];
        buf[..coeffs.len()].copy_from_slice(coeffs);

        Ok(Self {
            t0,
            t1,
            h,
            len: coeffs.len(),
            coeffs: buf,
        })
    }

    /// Construct the exact cubic Hermite dense-output polynomial on `[t0, t1]`
    /// from endpoint values `(y0, y1)` and derivatives `(dy0, dy1)`, matching
    /// `broomstick_roots::HermiteEventLocator`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Shape`] if `MAX_COEFFS < 4`, or [`Error::NonFinite`] if
    /// any input is non-finite or `t1 == t0`.
    pub fn from_hermite_cubic(
        t0: f64,
        t1: f64,
        y0: f64,
        dy0: f64,
        y1: f64,
        dy1: f64,
    ) -> Result<Self, Error> {
        if MAX_COEFFS < 4 {
            return Err(Error::Shape);
        }

        if !t0.is_finite()
            || !t1.is_finite()
            || !y0.is_finite()
            || !dy0.is_finite()
            || !y1.is_finite()
            || !dy1.is_finite()
        {
            return Err(Error::NonFinite);
        }

        let h = t1 - t0;

        if !h.is_finite() || h == 0.0 {
            return Err(Error::NonFinite);
        }

        let m0 = h * dy0;
        let m1 = h * dy1;
        let delta = y1 - y0;

        let c0 = y0;
        let c1 = m0;
        let c2 = 3.0 * delta - 2.0 * m0 - m1;
        let c3 = -2.0 * delta + m0 + m1;

        Self::from_monomial(t0, t1, &[c0, c1, c2, c3])
    }

    /// Construct from a Nordsieck history array
    /// $\mathbf{z}_n = [y_n,\; h y'_n,\; \frac{h^2}{2!} y''_n,\; \dots,\; \frac{h^q}{q!} y^{(q)}_n]$
    /// centered at `t_n` with step scale `h != 0`.
    ///
    /// Evaluates $P(t) = \sum_{k=0}^{q} z_k \left(\frac{t - t_n}{h}\right)^k$
    /// cleanly for any $t$ (both forward $[t_n, t_n + h]$ and backward
    /// $[t_n - h, t_n]$).
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonFinite`] if `t_n` or `h` is non-finite or `h == 0`,
    /// [`Error::Shape`] if `history` is empty or exceeds `MAX_COEFFS`, or
    /// [`Error::NonFiniteSample`] if any entry of `history` is non-finite.
    pub fn from_nordsieck(t_n: f64, h: f64, history: &[f64]) -> Result<Self, Error> {
        if !t_n.is_finite() || !h.is_finite() || h == 0.0 {
            return Err(Error::NonFinite);
        }

        let t1 = t_n + h;

        if !t1.is_finite() {
            return Err(Error::NonFinite);
        }

        Self::from_monomial(t_n, t1, history)
    }

    /// Construct on `[t_prev, t_curr]` from a Nordsieck history array anchored
    /// at the right endpoint `t_curr` with step $h = t_{\text{curr}} - t_{\text{prev}}$,
    /// shifting via Pascal's binomial identity so $\theta = (t - t_{\text{prev}})/h \in [0, 1]$.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonFinite`] if endpoints are non-finite or equal,
    /// [`Error::Shape`] if `history` is empty or exceeds `MAX_COEFFS`, or
    /// [`Error::NonFiniteSample`] if any entry is non-finite.
    pub fn from_nordsieck_backward(
        t_prev: f64,
        t_curr: f64,
        history_at_curr: &[f64],
    ) -> Result<Self, Error> {
        if !t_prev.is_finite() || !t_curr.is_finite() {
            return Err(Error::NonFinite);
        }

        let h = t_curr - t_prev;

        if !h.is_finite() || h == 0.0 {
            return Err(Error::NonFinite);
        }

        let n = history_at_curr.len();

        if n == 0 || n > MAX_COEFFS {
            return Err(Error::Shape);
        }

        if let Some(index) = history_at_curr.iter().position(|v| !v.is_finite()) {
            return Err(Error::NonFiniteSample { index });
        }

        // Shift sum_{k=0}^{n-1} z_k (theta - 1)^k into monomial basis in theta.
        let mut coeffs = [0.0_f64; MAX_COEFFS];

        for k in (0..n).rev() {
            // Multiply current poly by (theta - 1) and add z_k.
            let deg = n - 1 - k;

            for j in (1..=deg).rev() {
                coeffs[j] = coeffs[j - 1] - coeffs[j];
            }

            coeffs[0] = history_at_curr[k] - coeffs[0];
        }

        Self::from_monomial(t_prev, t_curr, &coeffs[..n])
    }

    /// Construct the unique interpolating polynomial through distinct sample
    /// pairs `(nodes[i], values[i])` using normalized Newton divided differences
    /// with strictly zero heap allocation.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Shape`] if `nodes` is empty, exceeds `MAX_COEFFS`, or
    /// `nodes.len() != values.len()`; [`Error::NonFiniteKnot`] or
    /// [`Error::NonFiniteSample`] on non-finite inputs; or [`Error::NonIncreasing`]
    /// if any two nodes coincide.
    pub fn from_divided_diffs(nodes: &[f64], values: &[f64]) -> Result<Self, Error> {
        let n = nodes.len();

        if n == 0 || n > MAX_COEFFS || values.len() != n {
            return Err(Error::Shape);
        }

        if let Some(index) = nodes.iter().position(|v| !v.is_finite()) {
            return Err(Error::NonFiniteKnot { axis: 0, index });
        }

        if let Some(index) = values.iter().position(|v| !v.is_finite()) {
            return Err(Error::NonFiniteSample { index });
        }

        if n == 1 {
            return Self::from_monomial(nodes[0], nodes[0] + 1.0, &[values[0]]);
        }

        let mut t_min = nodes[0];
        let mut t_max = nodes[0];

        for &x in &nodes[1..] {
            if x < t_min {
                t_min = x;
            }

            if x > t_max {
                t_max = x;
            }
        }

        let h = t_max - t_min;

        if !h.is_finite() || h == 0.0 {
            return Err(Error::NonIncreasing { axis: 0, index: 1 });
        }

        // Normalize nodes into [0, 1] for conditioning independent of step size h.
        let mut u = [0.0_f64; MAX_COEFFS];
        let mut dd = [0.0_f64; MAX_COEFFS];

        for i in 0..n {
            u[i] = (nodes[i] - t_min) / h;
            dd[i] = values[i];
        }

        for k in 1..n {
            for i in (k..n).rev() {
                let du = u[i] - u[i - k];

                if du == 0.0 {
                    return Err(Error::NonIncreasing { axis: 0, index: i });
                }

                dd[i] = (dd[i] - dd[i - 1]) / du;

                if !dd[i].is_finite() {
                    return Err(Error::NonFinite);
                }
            }
        }

        // Convert Newton form sum_k dd[k] * prod_{j<k}(theta - u[j]) to monomials.
        let mut coeffs = [0.0_f64; MAX_COEFFS];
        coeffs[0] = dd[n - 1];

        for k in (0..(n - 1)).rev() {
            let deg = n - 1 - k;
            let uk = u[k];

            for j in (1..=deg).rev() {
                coeffs[j] = (-uk).mul_add(coeffs[j], coeffs[j - 1]);
            }

            coeffs[0] = (-uk).mul_add(coeffs[0], dd[k]);
        }

        Self::from_monomial(t_min, t_max, &coeffs[..n])
    }

    /// Interval start coordinate $t_0$.
    #[inline]
    #[must_use]
    pub const fn t0(&self) -> f64 {
        self.t0
    }

    /// Interval end coordinate $t_1$.
    #[inline]
    #[must_use]
    pub const fn t1(&self) -> f64 {
        self.t1
    }

    /// Step width $h = t_1 - t_0$.
    #[inline]
    #[must_use]
    pub const fn step_size(&self) -> f64 {
        self.h
    }

    /// Polynomial degree $d = \text{coeffs.len()} - 1$.
    #[inline]
    #[must_use]
    pub const fn degree(&self) -> usize {
        self.len - 1
    }

    /// Active scaled monomial coefficients `[c_0, ..., c_d]`.
    #[inline]
    #[must_use]
    pub fn coeffs(&self) -> &[f64] {
        &self.coeffs[..self.len]
    }

    /// Evaluate $P(t)$ at normalized coordinate $\theta = (t - t_0) / h$ via
    /// Horner's scheme with zero heap allocation.
    ///
    /// Useful for shared-$\theta$ batch strobe evaluation across many channels
    /// sharing the same step `[t0, t1]` without repeating `(t - t0) / h`.
    #[inline]
    #[must_use]
    pub fn eval_theta(&self, theta: f64) -> f64 {
        let d = self.len - 1;
        let mut p = self.coeffs[d];

        for k in (0..d).rev() {
            p = theta.mul_add(p, self.coeffs[k]);
        }

        p
    }

    /// Simultaneously evaluate the physical 2-jet `(P(t), P'(t), P''(t))` at
    /// normalized coordinate $\theta = (t - t_0) / h$ in a single Horner sweep
    /// with zero heap allocation.
    #[inline]
    #[must_use]
    pub fn eval_theta_jet(&self, theta: f64) -> (f64, f64, f64) {
        let d = self.len - 1;
        let mut p = self.coeffs[d];
        let mut dp = 0.0_f64;
        let mut d2p = 0.0_f64;

        for k in (0..d).rev() {
            d2p = theta.mul_add(d2p, dp);
            dp = theta.mul_add(dp, p);
            p = theta.mul_add(p, self.coeffs[k]);
        }

        let inv_h = 1.0 / self.h;

        (p, dp * inv_h, (2.0 * d2p) * (inv_h * inv_h))
    }

    /// Evaluate $P(t)$ via Horner's scheme with zero heap allocation.
    #[inline]
    #[must_use]
    pub fn eval(&self, t: f64) -> f64 {
        self.eval_theta((t - self.t0) / self.h)
    }

    /// Evaluate the exact first derivative $P'(t)$ via Horner's scheme.
    #[inline]
    #[must_use]
    pub fn eval_deriv(&self, t: f64) -> f64 {
        let d = self.len - 1;

        if d == 0 {
            return 0.0;
        }

        let theta = (t - self.t0) / self.h;
        let mut p = self.coeffs[d];
        let mut dp = 0.0_f64;

        for k in (0..d).rev() {
            dp = theta.mul_add(dp, p);
            p = theta.mul_add(p, self.coeffs[k]);
        }

        dp / self.h
    }

    /// Evaluate the exact second derivative $P''(t)$ via Horner's scheme.
    #[inline]
    #[must_use]
    pub fn eval_deriv2(&self, t: f64) -> f64 {
        self.eval_jet(t).2
    }

    /// Simultaneously evaluate the 2-jet `(P(t), P'(t), P''(t))` in a single
    /// Horner sweep with zero heap allocation.
    #[inline]
    #[must_use]
    pub fn eval_jet(&self, t: f64) -> (f64, f64, f64) {
        self.eval_theta_jet((t - self.t0) / self.h)
    }

    /// Return `(t0, t1, y0, dy0, y1, dy1)` endpoint data directly compatible
    /// with `broomstick_roots::HermiteEventLocator` and `hermite_eval_scalar`.
    #[inline]
    #[must_use]
    pub fn hermite_endpoints(&self) -> (f64, f64, f64, f64, f64, f64) {
        let (y0, dy0, _) = self.eval_jet(self.t0);
        let (y1, dy1, _) = self.eval_jet(self.t1);

        (self.t0, self.t1, y0, dy0, y1, dy1)
    }

    /// Locate the earliest root $t^* \in [t_0, t_1]$ (ordered along the step
    /// direction from `t0` to `t1`) satisfying $P(t^*) = \text{level}$ within
    /// tolerance `tol > 0` using safeguarded Newton–bisection with zero heap
    /// allocation.
    ///
    /// Subdivides `[t0, t1]` into `max(degree, 1)` uniform sub-brackets so
    /// interior non-monotone crossings are also detected.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonFinite`] if `level` or `tol` is non-finite or
    /// `tol <= 0.0`.
    pub fn locate_crossing(&self, level: f64, tol: f64) -> Result<Option<f64>, Error> {
        self.locate_crossing_dir(level, CrossingDirection::Either, tol)
    }

    /// Locate the earliest directional level crossing $t^* \in (t_0, t_1]$
    /// (ordered along the step direction from `t0` to `t1`) satisfying
    /// $P(t^*) = \text{target}$ matching `direction` within tolerance `tol > 0`,
    /// with zero heap allocation.
    ///
    /// Subdivides `[t0, t1]` into `max(degree, 1)` uniform sub-brackets.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonFinite`] if `target` or `tol` is non-finite or
    /// `tol <= 0.0`.
    pub fn locate_crossing_dir(
        &self,
        target: f64,
        direction: CrossingDirection,
        tol: f64,
    ) -> Result<Option<f64>, Error> {
        let mut out = [0.0_f64; 1];
        let found =
            self.locate_all_crossings_into(target, direction, tol, self.degree().max(1), &mut out)?;

        Ok((found > 0).then_some(out[0]))
    }

    /// Scan `subintervals >= 1` uniform sub-brackets across `[t0, t1]` (ordered
    /// from `t0` to `t1`) and write up to `out.len()` matching directional
    /// crossings of $P(t) = \text{target}$ into `out` with **zero heap
    /// allocations**, returning the number of crossings written.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonFinite`] if `target` or `tol` is non-finite or
    /// `tol <= 0.0`, or [`Error::Shape`] if `subintervals == 0`.
    pub fn locate_all_crossings_into(
        &self,
        target: f64,
        direction: CrossingDirection,
        tol: f64,
        subintervals: usize,
        out: &mut [f64],
    ) -> Result<usize, Error> {
        if !target.is_finite() || !tol.is_finite() || tol <= 0.0 {
            return Err(Error::NonFinite);
        }

        if subintervals == 0 {
            return Err(Error::Shape);
        }

        if out.is_empty() {
            return Ok(0);
        }

        let mut count = 0_usize;
        let mut a = self.t0;
        let mut fa = self.eval(a) - target;

        for s in 1..=subintervals {
            let b = if s == subintervals {
                self.t1
            } else {
                self.t0 + ((s as f64) / (subintervals as f64)) * self.h
            };
            let fb = self.eval(b) - target;

            if let Some(observed) = classify_crossing(fa, fb)
                && direction.matches(observed)
            {
                let root = if fb == 0.0 {
                    b
                } else {
                    self.refine_level_root(a, fa, b, fb, target, tol)
                };

                out[count] = root;
                count += 1;

                if count == out.len() {
                    return Ok(count);
                }
            }

            a = b;
            fa = fb;
        }

        Ok(count)
    }

    fn refine_level_root(
        &self,
        mut a: f64,
        mut fa: f64,
        mut b: f64,
        mut fb: f64,
        level: f64,
        tol: f64,
    ) -> f64 {
        let mut t = a.midpoint(b);
        let lo = a.min(b);
        let hi = a.max(b);

        for _ in 0..80 {
            let (val, deriv, _) = self.eval_jet(t);
            let ft = val - level;

            if ft.abs() <= tol || (b - a).abs() <= tol * (1.0 + t.abs()) {
                return t;
            }

            if (fa < 0.0 && ft < 0.0) || (fa > 0.0 && ft > 0.0) {
                a = t;
                fa = ft;
            } else {
                b = t;
                fb = ft;
            }

            let mid = a.midpoint(b);
            let cur_lo = a.min(b);
            let cur_hi = a.max(b);

            let newton = if deriv != 0.0 && deriv.is_finite() {
                let cand = t - ft / deriv;
                if cand > cur_lo && cand < cur_hi {
                    cand
                } else {
                    mid
                }
            } else {
                mid
            };

            let _ = (lo, hi, fb);
            t = newton;
        }

        a.midpoint(b)
    }
}

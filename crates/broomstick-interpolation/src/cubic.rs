use alloc::vec;
use alloc::vec::Vec;
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Arithmetic as _, Float as _, Magnitude as _};

use super::{Error, lerp, secant};

fn interior(a: f64, b: f64, h: f64, k: f64) -> f64 {
    if a == 0. || b == 0. || a.is_sign_negative() != b.is_sign_negative() {
        return 0.;
    }

    // Normalize by the smaller secant to avoid overflowing its reciprocal.
    let w = (1. + k / (h + k)) / 3.;

    if a.abs() <= b.abs() {
        a / (w + (1. - w) * (a / b))
    } else {
        b / ((1. - w) + w * (b / a))
    }
}

fn endpoint_unscaled(a: f64, b: f64, w: f64) -> f64 {
    let m = if a.signum() == b.signum() {
        a + w * (a - b)
    } else {
        a + (w * a - w * b)
    };

    if m.signum() != a.signum() {
        0.
    } else if a.signum() != b.signum() && m.abs() > 3. * a.abs() {
        3. * a
    } else {
        m
    }
}

fn endpoint(a: f64, b: f64, h: f64, k: f64) -> f64 {
    if !a.is_finite() || !b.is_finite() {
        return f64::NAN;
    }

    if a == 0. {
        return 0.;
    }

    let w = h / (h + k);

    if a.abs().max(b.abs()) <= f64::MAX / 4. {
        return endpoint_unscaled(a, b, w);
    }

    // Power-of-two scaling avoids intermediate overflow in `3 * a` and
    // `a + w * (a - b)` without rounding the significands. If the clamped
    // PCHIP tangent still exceeds MAX, saturating to ±MAX preserves
    // monotonicity because 1 <= |m / a| <= 3.
    let m = endpoint_unscaled(a * 0.25, b * 0.25, w) * 4.;

    if m.is_finite() {
        m
    } else {
        f64::MAX.copysign(a)
    }
}

/// First derivatives of a shape-preserving cubic on a strictly increasing grid.
/// An empty trace has no slopes and a singleton has slope zero.
///
/// # Errors
///
/// Rejects unequal lengths, nonfinite samples, invalid knots and unrepresentable slopes.
#[doc(alias = "PCHIP")]
pub fn pchip_slopes(x: &[f64], y: &[f64]) -> Result<Vec<f64>, Error> {
    super::validate_values(x.len(), y.len(), |i| y[i])?;

    if x.len() < 2 {
        if x.first().is_some_and(|v| !v.is_finite()) {
            return Err(Error::NonFiniteKnot { axis: 0, index: 0 });
        }

        return Ok(vec![0.; x.len()]);
    }

    super::validate_knots(0, x.len(), |i| x[i])?;

    slopes(x.len(), |i| x[i], |i| y[i], false)
}

pub(super) fn slopes(
    n: usize,
    x: impl Fn(usize) -> f64,
    y: impl Fn(usize) -> f64,
    periodic: bool,
) -> Result<Vec<f64>, Error> {
    let h = |i| x(i + 1) - x(i);
    let d = |i| secant(y(i), y(i + 1), h(i));
    let mut tangents = vec![d(0); n];

    if n > 2 {
        for (i, t) in tangents.iter_mut().enumerate().take(n - 1).skip(1) {
            *t = interior(d(i - 1), d(i), h(i - 1), h(i));
        }

        let j = n - 2;

        if periodic {
            tangents[0] = interior(d(j), d(0), h(j), h(0));
            tangents[n - 1] = tangents[0];
        } else {
            tangents[0] = endpoint(d(0), d(1), h(0), h(1));
            tangents[n - 1] = endpoint(d(j), d(j - 1), h(j), h(j - 1));
        }
    }

    if tangents.iter().any(|m| !m.is_finite()) {
        return Err(Error::NonFinite);
    }

    Ok(tangents)
}

/// First derivatives of the Modified Akima (`makima`) piecewise cubic
/// interpolant on a strictly increasing grid.
///
/// Reduces overshoot compared to classical Akima splines on flat plateaus and
/// step-like transitions while producing smoother curves than PCHIP.
/// An empty trace has no slopes and a singleton has slope zero.
///
/// # Errors
///
/// Rejects unequal lengths, nonfinite samples, invalid knots, and unrepresentable slopes.
#[doc(alias = "makima")]
pub fn makima_slopes(x: &[f64], y: &[f64]) -> Result<Vec<f64>, Error> {
    super::validate_values(x.len(), y.len(), |i| y[i])?;

    if x.len() < 2 {
        if x.first().is_some_and(|v| !v.is_finite()) {
            return Err(Error::NonFiniteKnot { axis: 0, index: 0 });
        }

        return Ok(vec![0.; x.len()]);
    }

    super::validate_knots(0, x.len(), |i| x[i])?;

    makima_1d(x.len(), |i| x[i], |i| y[i], false)
}

pub(super) fn makima_1d(
    n: usize,
    x: impl Fn(usize) -> f64,
    y: impl Fn(usize) -> f64,
    periodic: bool,
) -> Result<Vec<f64>, Error> {
    let m_len = n - 1;
    let mut delta = Vec::with_capacity(m_len + 4);

    // Reserve two leading extrapolated/wrapped secants.
    delta.push(0.0);
    delta.push(0.0);

    for i in 0..m_len {
        let s = secant(y(i), y(i + 1), x(i + 1) - x(i));

        if !s.is_finite() {
            return Err(Error::NonFinite);
        }

        delta.push(s);
    }

    if n == 2 {
        return Ok(vec![delta[2]; 2]);
    }

    if periodic {
        let d_last = delta[m_len + 1];
        let d_prev = delta[m_len];
        let d_first = delta[2];
        let d_second = delta[3];

        delta[1] = d_last;
        delta[0] = d_prev;
        delta.push(d_first);
        delta.push(d_second);
    } else {
        // Akima linear secant extensions at both boundaries:
        // d_{-1} = 2*d_0 - d_1, d_{-2} = 2*d_{-1} - d_0 = 3*d_0 - 2*d_1.
        let d0 = delta[2];
        let d1 = delta[3];
        let dm1 = 2.0 * d0 - d1;
        let dm2 = 2.0 * dm1 - d0;

        delta[1] = dm1;
        delta[0] = dm2;

        let dn_1 = delta[m_len + 1];
        let dn_2 = delta[m_len];
        let dp1 = 2.0 * dn_1 - dn_2;
        let dp2 = 2.0 * dp1 - dn_1;

        delta.push(dp1);
        delta.push(dp2);
    }

    let mut tangents = Vec::with_capacity(n);

    for i in 0..n {
        let d_m2 = delta[i];
        let d_m1 = delta[i + 1];
        let d_0 = delta[i + 2];
        let d_p1 = delta[i + 3];

        // Modified Akima weights: w1 = |d_{i+1} - d_i| + 0.5 * |d_{i+1} + d_i|.
        let w1 = (d_p1 - d_0).abs() + 0.5 * (d_p1 + d_0).abs();
        let w2 = (d_m1 - d_m2).abs() + 0.5 * (d_m1 + d_m2).abs();
        let w_max = w1.max(w2);

        let slope = if w_max == 0.0 {
            0.0
        } else if !w_max.is_finite() {
            return Err(Error::NonFinite);
        } else {
            let nw1 = w1 / w_max;
            let nw2 = w2 / w_max;

            (nw1 * d_m1 + nw2 * d_0) / (nw1 + nw2)
        };

        if !slope.is_finite() {
            return Err(Error::NonFinite);
        }

        tangents.push(slope);
    }

    if periodic {
        tangents[n - 1] = tangents[0];
    }

    Ok(tangents)
}

/// Evaluate a cubic and derivative at relative position t in a segment of width h.
#[must_use]
pub fn hermite(t: f64, h: f64, a: f64, b: f64, m: f64, k: f64) -> (f64, f64) {
    evaluate_hermite::<true>(t, h, a, b, m, k)
}

#[inline]
pub(super) fn evaluate_hermite<const SLOPE: bool>(
    t: f64,
    h: f64,
    a: f64,
    b: f64,
    m: f64,
    k: f64,
) -> (f64, f64) {
    if t == 0. {
        return (a, m);
    }
    if t == 1. {
        return (b, k);
    }

    // Preserve straight segments (including plateaus) without cancellation
    // between the cubic basis functions.
    if m == k && m == secant(a, b, h) && m * h == b - a {
        return (lerp(a, b, t), m);
    }

    let r = 1. - t;
    let s = t * t * (3. - 2. * t);
    let base = lerp(a, b, s);
    let hm = h * m;
    let hk = h * k;
    let scaled_slope = r * hm - t * hk;
    let value = if hm.is_finite() && hk.is_finite() && scaled_slope.is_finite() {
        (t * r).mul_add(scaled_slope, base)
    } else {
        (h * t * r).mul_add(r * m - t * k, base)
    };

    if !SLOPE {
        return (value, 0.);
    }

    let delta = secant(a, b, h);
    let derivative = |d: f64, left: f64, right: f64| {
        6. * t * r * d + r * (1. - 3. * t) * left + t * (3. * t - 2.) * right
    };

    let slope = derivative(delta, m, k);

    // Individual terms can exceed MAX before cancellation.
    let slope = if slope.is_finite() {
        slope
    } else {
        4. * derivative(delta * 0.25, m * 0.25, k * 0.25)
    };

    (value, slope)
}

/// Clamp endpoint slopes `(m0, m1)` on `[0, dt]` using the Fritsch-Carlson (1980)
/// monotonicity circle (`alpha >= 0, beta >= 0, alpha^2 + beta^2 <= 9`) so the
/// Hermite cubic interpolant is guaranteed monotone with no overshoot or phantom roots.
#[inline]
#[must_use]
pub fn clamp_hermite_slopes(dt: f64, y0: f64, y1: f64, m0: f64, m1: f64) -> (f64, f64) {
    if dt <= 0.0 || !dt.is_finite() {
        return (0.0, 0.0);
    }

    let delta = secant(y0, y1, dt);

    if delta == 0.0 || !delta.is_finite() {
        return (0.0, 0.0);
    }

    // Work in slope units. Dividing a large supplied slope by a tiny
    // secant can overflow before the monotonicity constraint is applied.
    let compatible = |m: f64| {
        if !m.is_finite() {
            delta
        } else if m.is_sign_negative() == delta.is_sign_negative() {
            m
        } else {
            0.
        }
    };

    let (a, b) = (compatible(m0), compatible(m1));
    let scale = a.abs().max(b.abs());

    if scale == 0. {
        return (0., 0.);
    }

    let (u, v) = (a / scale, b / scale);
    let radius = u.hypot(v);

    if scale / delta.abs() <= 3. / radius {
        (a, b)
    } else {
        (
            delta.abs() * (3. * u / radius),
            delta.abs() * (3. * v / radius),
        )
    }
}

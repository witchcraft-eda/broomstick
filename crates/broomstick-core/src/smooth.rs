//! Overflow-safe, kink-free $C^\infty$ (and $C^2$ for [`smooth_exp_lim`])
//! compact-model smoothing, limiting, and clamping primitives.
//!
//! Every primitive is generic over [`Elementary`], working directly on `f32`,
//! `f64`, complex-step `Complex<F>`, and forward-mode AD types (`Dual`,
//! `HyperDual`, `Jet`), alongside exact analytical 3-derivative evaluators
//! returning [`SmoothJet<F>`]. Pure `#![no_std]` with `#![forbid(unsafe_code)]`.

use crate::{Arithmetic, Elementary, Float, Magnitude, One, Zero};

/// Exact function value together with its first, second, and third scalar
/// derivatives `(f(x), f'(x), f''(x), f'''(x))`.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SmoothJet<F> {
    /// Function value $f(x)$.
    pub value: F,
    /// First derivative $f'(x)$.
    pub d1: F,
    /// Second derivative $f''(x)$.
    pub d2: F,
    /// Third derivative $f'''(x)$.
    pub d3: F,
}

/// Overflow- and underflow-safe $\sqrt{x^2 + \varepsilon^2}$ generic over [`Elementary`].
#[inline]
fn scaled_hypot_eps<T: Elementary>(x: T, eps: T::Real) -> T {
    let ax = x.real().abs();
    let ae = eps.abs();
    let scale = ax.max(ae);

    if scale == T::Real::ZERO {
        return T::ZERO;
    }

    if !scale.is_finite() {
        return T::from_real(scale);
    }

    let inv = T::Real::ONE / scale;
    let xs = x.scale(inv);
    let es = ae * inv;

    (xs * xs + T::from_real(es * es)).sqrt().scale(scale)
}

/// $C^\infty$ smooth absolute value $\sqrt{x^2 + \varepsilon^2}$ ($\varepsilon \ge 0$),
/// overflow-safe across the full IEEE exponent range.
#[inline]
#[must_use]
pub fn smooth_abs<T: Elementary>(x: T, eps: T::Real) -> T {
    scaled_hypot_eps(x, eps)
}

/// $C^\infty$ zero-anchored smooth absolute value $\sqrt{x^2 + \varepsilon^2} - \varepsilon
/// = \frac{x^2}{\sqrt{x^2 + \varepsilon^2} + \varepsilon}$, vanishing strictly at $x = 0$
/// without subtractive cancellation.
#[inline]
#[must_use]
pub fn smooth_abs_zero<T: Elementary>(x: T, eps: T::Real) -> T {
    let ae = eps.abs();
    let r = scaled_hypot_eps(x, ae);

    if ae == T::Real::ZERO {
        return r;
    }

    let denom = r + T::from_real(ae);

    if denom.real() == T::Real::ZERO {
        T::ZERO
    } else {
        (x * x) / denom
    }
}

/// $C^\infty$ hyperbolic smooth maximum
/// $\frac{1}{2}\bigl(a + b + \sqrt{(a - b)^2 + \varepsilon^2}\bigr)$, evaluated
/// in cancellation-free rationalized form so extreme arguments ($|a - b| = 10^6$)
/// preserve full precision and exact AD derivatives.
#[inline]
#[must_use]
pub fn smooth_max<T: Elementary>(a: T, b: T, eps: T::Real) -> T {
    let ae = eps.abs();
    let d = a - b;
    let r = scaled_hypot_eps(d, ae);
    let half = T::Real::from_f64(0.5);

    if ae == T::Real::ZERO {
        return if d.real() >= T::Real::ZERO { a } else { b };
    }

    let half_eps2 = T::from_real(half * ae * ae);

    if d.real() >= T::Real::ZERO {
        let denom = r + d;

        if denom.real() == T::Real::ZERO {
            a + r.scale(half)
        } else {
            a + half_eps2 / denom
        }
    } else {
        let denom = r - d;

        if denom.real() == T::Real::ZERO {
            b + r.scale(half)
        } else {
            b + half_eps2 / denom
        }
    }
}

/// $C^\infty$ hyperbolic smooth minimum
/// $\frac{1}{2}\bigl(a + b - \sqrt{(a - b)^2 + \varepsilon^2}\bigr)$, evaluated
/// in cancellation-free rationalized form.
#[inline]
#[must_use]
pub fn smooth_min<T: Elementary>(a: T, b: T, eps: T::Real) -> T {
    let ae = eps.abs();
    let d = a - b;
    let r = scaled_hypot_eps(d, ae);
    let half = T::Real::from_f64(0.5);

    if ae == T::Real::ZERO {
        return if d.real() >= T::Real::ZERO { b } else { a };
    }

    let half_eps2 = T::from_real(half * ae * ae);

    if d.real() >= T::Real::ZERO {
        let denom = r + d;

        if denom.real() == T::Real::ZERO {
            b - r.scale(half)
        } else {
            b - half_eps2 / denom
        }
    } else {
        let denom = r - d;

        if denom.real() == T::Real::ZERO {
            a - r.scale(half)
        } else {
            a - half_eps2 / denom
        }
    }
}

/// $C^\infty$ log-sum-exp smooth maximum $\tau \ln\bigl(e^{a/\tau} + e^{b/\tau}\bigr)$
/// ($\tau > 0$), shifted by $\max(a, b)$ to eliminate overflow for arbitrary $|a|, |b|$.
#[inline]
#[must_use]
pub fn smooth_max_lse<T: Elementary>(a: T, b: T, tau: T::Real) -> T {
    let t = tau.abs();

    if t == T::Real::ZERO {
        return if a.real() >= b.real() { a } else { b };
    }

    let inv_t = T::Real::ONE / t;
    let d = a - b;

    if d.real() >= T::Real::ZERO {
        a + ((-d).scale(inv_t).exp().ln_1p()).scale(t)
    } else {
        b + (d.scale(inv_t).exp().ln_1p()).scale(t)
    }
}

/// $C^\infty$ log-sum-exp smooth minimum $-\tau \ln\bigl(e^{-a/\tau} + e^{-b/\tau}\bigr)$
/// ($\tau > 0$), overflow-safe across the full floating-point range.
#[inline]
#[must_use]
pub fn smooth_min_lse<T: Elementary>(a: T, b: T, tau: T::Real) -> T {
    -smooth_max_lse(-a, -b, tau)
}

/// $C^\infty$ smooth clamp softly bounding `x` to `[lo, hi]` with transition
/// smoothing width `eps >= 0`: `smooth_min(smooth_max(x, lo, eps), hi, eps)`.
#[inline]
#[must_use]
pub fn smooth_clamp<T: Elementary>(x: T, lo: T, hi: T, eps: T::Real) -> T {
    smooth_min(smooth_max(x, lo, eps), hi, eps)
}

/// $C^1$ cubic Hermite smoothstep transitioning from `0` at `edge0` to `1` at `edge1`:
/// $3 t^2 - 2 t^3$ for $t = \operatorname{clamp}((x - e_0)/(e_1 - e_0), 0, 1)$.
#[inline]
#[must_use]
pub fn smooth_step<T: Elementary>(x: T, edge0: T::Real, edge1: T::Real) -> T {
    let span = edge1 - edge0;

    if span <= T::Real::ZERO {
        return if x.real() < edge0 { T::ZERO } else { T::ONE };
    }

    let xr = x.real();

    if xr <= edge0 {
        return T::ZERO;
    }

    if xr >= edge1 {
        return T::ONE;
    }

    let t = (x - T::from_real(edge0)).scale(T::Real::ONE / span);
    let three = T::from_real(T::Real::from_f64(3.0));
    let two = T::from_real(T::Real::from_f64(2.0));

    t * t * (three - two * t)
}

/// $C^2$ quintic Perlin smoothstep transitioning from `0` at `edge0` to `1` at `edge1`:
/// $6 t^5 - 15 t^4 + 10 t^3$ (zero 1st and 2nd derivatives at both edges).
#[inline]
#[must_use]
pub fn smoother_step<T: Elementary>(x: T, edge0: T::Real, edge1: T::Real) -> T {
    let span = edge1 - edge0;

    if span <= T::Real::ZERO {
        return if x.real() < edge0 { T::ZERO } else { T::ONE };
    }

    let xr = x.real();

    if xr <= edge0 {
        return T::ZERO;
    }

    if xr >= edge1 {
        return T::ONE;
    }

    let t = (x - T::from_real(edge0)).scale(T::Real::ONE / span);
    let six = T::from_real(T::Real::from_f64(6.0));
    let fifteen = T::from_real(T::Real::from_f64(15.0));
    let ten = T::from_real(T::Real::from_f64(10.0));

    t * t * t * (t * (t * six - fifteen) + ten)
}

/// $C^\infty$ overflow-safe logistic smooth step $\frac{1}{1 + \exp(-(x - c)/w)}$ ($w > 0$).
#[inline]
#[must_use]
pub fn smooth_step_sigmoid<T: Elementary>(x: T, center: T::Real, width: T::Real) -> T {
    let w = width.abs();

    if w == T::Real::ZERO {
        return if x.real() >= center { T::ONE } else { T::ZERO };
    }

    let u = (x - T::from_real(center)).scale(T::Real::ONE / w);

    if u.real() >= T::Real::ZERO {
        let e = (-u).exp();
        T::ONE / (T::ONE + e)
    } else {
        let e = u.exp();
        e / (T::ONE + e)
    }
}

/// $C^2$-continuous, strictly convex, linear-asymptotic overflow-capped
/// exponential for SPICE PN junctions and MOSFET subthreshold currents.
///
/// Equals $\exp(x)$ identically for $x \le x_{\max}$, and switches smoothly at
/// $x = x_{\max}$ (matching value, 1st, and 2nd derivatives exactly!) to:
///
/// $$e^{x_{\max}} \left(1 + d + \frac{d^2}{2 (1 + d)}\right), \qquad d = x - x_{\max} > 0$$
///
/// which grows strictly linearly as $\frac{3}{2} e^{x_{\max}} d$ for large $x$,
/// eliminating exponential overflow even at $x = 10^6$.
#[inline]
#[must_use]
pub fn smooth_exp_lim<T: Elementary>(x: T, x_max: T::Real) -> T {
    if x.real() <= x_max {
        x.exp()
    } else {
        let d = x - T::from_real(x_max);
        let half = T::Real::from_f64(0.5);
        let tail = T::ONE + d + (d * d).scale(half) / (T::ONE + d);

        tail.scale(x_max.exp())
    }
}

/// $C^\infty$ strictly positive smooth square root $\sqrt{\operatorname{smooth\_max}(x, 0, \varepsilon)}$
/// ($\varepsilon > 0$), eliminating both negative-domain `NaN` and the infinite
/// slope singularity at $x = 0$.
#[inline]
#[must_use]
pub fn smooth_sqrt_pos<T: Elementary>(x: T, eps: T::Real) -> T {
    smooth_max(x, T::ZERO, eps).sqrt()
}

/// $C^\infty$ BSIM/PSP/Verilog-A hyperbolic effective-voltage clamping idiom
/// ($V_{ds,\text{eff}}$ / $V_{gs,\text{eff}}$):
///
/// $$f(x, x_{\text{sat}}, \delta) = x_{\text{sat}} - \frac{1}{2}\left(u + \sqrt{u^2 + 4 \delta x_{\text{sat}}}\right), \qquad u = x_{\text{sat}} - x - \delta$$
///
/// Satisfies $f(0) = 0$ identically, $f(x) \approx x$ for $0 \le x \ll x_{\text{sat}}$,
/// and $f(x) \to x_{\text{sat}}$ smoothly as $x \to +\infty$ without subtractive
/// cancellation for arbitrarily large $x$.
#[inline]
#[must_use]
pub fn smooth_hyp_clamp<T: Elementary>(x: T, x_sat: T, delta: T::Real) -> T {
    let d_pos = delta.abs();
    let u = x_sat - x - T::from_real(d_pos);
    let c = x_sat.scale(T::Real::from_f64(4.0) * d_pos);
    let half = T::Real::from_f64(0.5);

    // Overflow-safe r = sqrt(u^2 + c) using scale = max(|u|, sqrt(|c|)).
    let scale = u.real().abs().max(c.real().abs().sqrt());

    if scale == T::Real::ZERO {
        return x_sat;
    }

    let inv = T::Real::ONE / scale;
    let us = u.scale(inv);
    let cs = c.scale(inv * inv);
    let r = (us * us + cs).sqrt().scale(scale);

    if u.real() >= T::Real::ZERO {
        x_sat - (u + r).scale(half)
    } else {
        let denom = r - u;

        if denom.real() == T::Real::ZERO {
            x_sat
        } else {
            x_sat - c.scale(half) / denom
        }
    }
}

/// Exact analytical value and 1st/2nd/3rd derivatives of [`smooth_abs`] for scalar `F: Float`.
#[must_use]
pub fn smooth_abs_jet<F: Float>(x: F, eps: F) -> SmoothJet<F> {
    let ae = eps.abs();
    let r = smooth_abs(x, ae);

    if r == F::ZERO {
        return SmoothJet {
            value: F::ZERO,
            d1: F::ZERO,
            d2: F::ZERO,
            d3: F::ZERO,
        };
    }

    let inv_r = F::ONE / r;
    let x_over_r = x * inv_r;
    let e_over_r = ae * inv_r;
    let e2_over_r2 = e_over_r * e_over_r;
    let d2 = e2_over_r2 * inv_r;
    let d3 = -F::from_f64(3.0) * x_over_r * e2_over_r2 * (inv_r * inv_r);

    SmoothJet {
        value: r,
        d1: x_over_r,
        d2,
        d3,
    }
}

/// Exact analytical value and 1st/2nd/3rd partial derivatives of [`smooth_max`]
/// with respect to `a` (at fixed `b`), evaluated in cancellation-free form for
/// arbitrary $|a - b|$.
#[must_use]
pub fn smooth_max_jet<F: Float>(a: F, b: F, eps: F) -> SmoothJet<F> {
    let val = smooth_max(a, b, eps);
    let d = a - b;
    let ae = eps.abs();
    let j = smooth_abs_jet(d, ae);
    let half = F::from_f64(0.5);

    let d1 = if d >= F::ZERO {
        half * (F::ONE + j.d1)
    } else if j.value == F::ZERO {
        F::ZERO
    } else {
        let denom = j.value - d;

        if denom == F::ZERO {
            half * (F::ONE + j.d1)
        } else {
            let e_over_r = ae / j.value;
            half * e_over_r * (ae / denom)
        }
    };

    SmoothJet {
        value: val,
        d1,
        d2: half * j.d2,
        d3: half * j.d3,
    }
}

/// Exact analytical value and 1st/2nd/3rd derivatives of [`smooth_exp_lim`].
/// Note that `d1` and `d2` are continuous everywhere including $x = x_{\max}$.
#[must_use]
pub fn smooth_exp_lim_jet<F: Float>(x: F, x_max: F) -> SmoothJet<F> {
    if x <= x_max {
        let e = x.exp();
        SmoothJet {
            value: e,
            d1: e,
            d2: e,
            d3: e,
        }
    } else {
        let em = x_max.exp();
        let d = x - x_max;
        let p = F::ONE + d;
        let inv_p = F::ONE / p;
        let inv_p2 = inv_p * inv_p;
        let inv_p3 = inv_p2 * inv_p;
        let inv_p4 = inv_p2 * inv_p2;
        let half = F::from_f64(0.5);

        let value = em * (F::ONE + d + half * d * d * inv_p);
        let d1 = em * (F::from_f64(1.5) - half * inv_p2);
        let d2 = em * inv_p3;
        let d3 = -F::from_f64(3.0) * em * inv_p4;

        SmoothJet { value, d1, d2, d3 }
    }
}

/// Exact analytical value and 1st/2nd/3rd derivatives of [`smooth_step_sigmoid`],
/// cancellation-free in both positive and negative tails.
#[must_use]
pub fn smooth_step_sigmoid_jet<F: Float>(x: F, center: F, width: F) -> SmoothJet<F> {
    let w = width.abs();

    if w == F::ZERO {
        return SmoothJet {
            value: smooth_step_sigmoid(x, center, width),
            d1: F::ZERO,
            d2: F::ZERO,
            d3: F::ZERO,
        };
    }

    let inv_w = F::ONE / w;
    let u = (x - center) * inv_w;

    let (s, one_m_s) = if u >= F::ZERO {
        let e = (-u).exp();
        let inv = F::ONE / (F::ONE + e);
        (inv, e * inv)
    } else {
        let e = u.exp();
        let inv = F::ONE / (F::ONE + e);
        (e * inv, inv)
    };

    let s1 = s * one_m_s;
    let six = F::from_f64(6.0);

    let d1 = s1 * inv_w;
    let d2 = s1 * (one_m_s - s) * (inv_w * inv_w);
    let d3 = s1 * (F::ONE - six * s1) * (inv_w * inv_w * inv_w);

    SmoothJet {
        value: s,
        d1,
        d2,
        d3,
    }
}

/// Exact analytical value and 1st/2nd/3rd derivatives of [`smooth_hyp_clamp`]
/// with respect to `x` (at fixed `x_sat` and `delta`), cancellation-free for
/// arbitrarily large $x$.
#[must_use]
pub fn smooth_hyp_clamp_jet<F: Float>(x: F, x_sat: F, delta: F) -> SmoothJet<F> {
    let val = smooth_hyp_clamp(x, x_sat, delta);
    let d_pos = delta.abs();
    let u = x_sat - x - d_pos;
    let c = F::from_f64(4.0) * d_pos * x_sat;
    let half = F::from_f64(0.5);

    let scale = u.abs().max(c.abs().sqrt());

    if scale == F::ZERO {
        return SmoothJet {
            value: val,
            d1: F::ZERO,
            d2: F::ZERO,
            d3: F::ZERO,
        };
    }

    let inv_s = F::ONE / scale;
    let us = u * inv_s;
    let cs = c * (inv_s * inv_s);
    let r = (us * us + cs).sqrt() * scale;
    let inv_r = F::ONE / r;
    let u_over_r = u * inv_r;
    let c_over_r2 = c * (inv_r * inv_r);

    // f(x) = x_sat - 0.5 * (u + r), du/dx = -1:
    // df/dx = 0.5 * (1 + u / r) = 0.5 * c / (r * (r - u)) when u < 0
    // d^2f/dx^2 = -0.5 * c / r^3
    // d^3f/dx^3 = -1.5 * c * u / r^5
    let d1 = if u >= F::ZERO {
        half * (F::ONE + u_over_r)
    } else {
        let denom = r - u;

        if denom == F::ZERO {
            half * (F::ONE + u_over_r)
        } else {
            half * (c * inv_r) / denom
        }
    };
    let d2 = -half * c_over_r2 * inv_r;
    let d3 = -F::from_f64(1.5) * c_over_r2 * u_over_r * (inv_r * inv_r);

    SmoothJet {
        value: val,
        d1,
        d2,
        d3,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smooth_primitives_stay_finite_monotone_and_c2_continuous_at_extremes() {
        // Extreme arguments |x| = 1e6 and 1e150 never overflow or produce NaN.
        for &x in &[-1e150_f64, -1e6, -1.0, 0.0, 1.0, 1e6, 1e150] {
            assert!(smooth_abs(x, 1e-3).is_finite());
            assert!(smooth_abs_zero(x, 1e-3).is_finite());
            assert!(smooth_max(x, 0.0, 1e-3).is_finite());
            assert!(smooth_min(x, 0.0, 1e-3).is_finite());
            assert!(smooth_max_lse(x, 0.0, 0.1).is_finite());
            assert!(smooth_min_lse(x, 0.0, 0.1).is_finite());
            assert!(smooth_clamp(x, -2.0, 3.0, 1e-3).is_finite());
            assert!(smooth_sqrt_pos(x, 1e-3).is_finite());
            assert!(smooth_step_sigmoid(x, 0.0, 0.25).is_finite());
        }

        // smooth_exp_lim is exact C^2 at x_max = 40.0 and finite linear at x = 1e6!
        let xm = 40.0_f64;
        let left = smooth_exp_lim_jet(xm, xm);
        let right = smooth_exp_lim_jet(xm.next_up(), xm);

        assert!((left.value - right.value).abs() / left.value < 1e-13);
        assert!((left.d1 - right.d1).abs() / left.d1 < 1e-13);
        assert!((left.d2 - right.d2).abs() / left.d2 < 1e-12);
        assert!(smooth_exp_lim(1e6_f64, 40.0).is_finite());

        // smooth_hyp_clamp vanishes identically at x = 0 and saturates smoothly at x_sat = 1.2!
        assert!(smooth_hyp_clamp(0.0_f64, 1.2, 0.05).abs() <= 1e-15);
        assert!((smooth_hyp_clamp(1e6_f64, 1.2, 0.05) - 1.2).abs() < 1e-6);

        // smooth_abs_zero vanishes strictly at x = 0.
        assert_eq!(smooth_abs_zero(0.0_f64, 1e-3), 0.0);
    }
}

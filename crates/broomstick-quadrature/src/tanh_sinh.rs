//! Tanh-sinh (double-exponential) callback quadrature.

use broomstick_core::Scaled;
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Magnitude as _};
use broomstick_sum::ScaledSum;

use crate::{AdaptiveOptions, AdaptiveReport, CallbackError};

/// Integrate `f` over `[a, b]` using tanh-sinh (double-exponential) quadrature
/// with [`AdaptiveOptions::default`].
///
/// Uses the substitution `x(t) = tanh((π/2) * sinh(t))` with stabilized
/// endpoint offsets `δ(t) = 2 * exp(-π * sinh(t)) / (1 + exp(-π * sinh(t)))`,
/// allowing integrals with integrable endpoint singularities (such as
/// `∫_0^1 x^(-1/2) dx = 2` and `∫_0^1 ln(x) dx = -1`) to converge accurately
/// without evaluating `f` at the singular endpoints.
///
/// # Errors
///
/// Rejects nonfinite bounds, samples, or totals.
pub fn tanh_sinh(
    a: f64,
    b: f64,
    f: impl FnMut(f64) -> f64,
) -> Result<AdaptiveReport, CallbackError> {
    tanh_sinh_with(a, b, AdaptiveOptions::default(), f)
}

/// Integrate a fallible callback `f` over `[a, b]` using tanh-sinh
/// (double-exponential) quadrature with [`AdaptiveOptions::default`].
///
/// # Errors
///
/// Propagates [`CallbackError::Evaluation`] and rejects nonfinite bounds,
/// samples, or totals.
pub fn try_tanh_sinh<E>(
    a: f64,
    b: f64,
    f: impl FnMut(f64) -> Result<f64, E>,
) -> Result<AdaptiveReport, CallbackError<E>> {
    try_tanh_sinh_with(a, b, AdaptiveOptions::default(), f)
}

/// Integrate `f` over `[a, b]` using tanh-sinh (double-exponential) quadrature
/// with explicit [`AdaptiveOptions`].
///
/// # Errors
///
/// Rejects negative or nonfinite tolerances and nonfinite bounds, samples, or totals.
pub fn tanh_sinh_with(
    a: f64,
    b: f64,
    opts: AdaptiveOptions,
    mut f: impl FnMut(f64) -> f64,
) -> Result<AdaptiveReport, CallbackError> {
    try_tanh_sinh_with(a, b, opts, |x| Ok(f(x)))
}

/// Integrate a fallible callback `f` over `[a, b]` using tanh-sinh
/// (double-exponential) quadrature with explicit [`AdaptiveOptions`].
///
/// # Errors
///
/// Propagates [`CallbackError::Evaluation`] and rejects invalid tolerances or
/// nonfinite bounds, samples, or totals.
pub fn try_tanh_sinh_with<E>(
    a: f64,
    b: f64,
    opts: AdaptiveOptions,
    mut f: impl FnMut(f64) -> Result<f64, E>,
) -> Result<AdaptiveReport, CallbackError<E>> {
    opts.validate()?;

    if !a.is_finite() || !b.is_finite() {
        return Err(CallbackError::NonFinite);
    }

    if a == b {
        return Ok(AdaptiveReport {
            value: 0.0,
            error: 0.0,
            evaluations: 0,
            subdivisions: 0,
            converged: true,
        });
    }

    let (lo, hi, sign) = if a < b { (a, b, 1.0) } else { (b, a, -1.0) };
    let mid = lo.midpoint(hi);
    let half_len = 0.5 * (hi - lo);

    if !mid.is_finite() || !half_len.is_finite() {
        return Err(CallbackError::NonFinite);
    }

    let mut evaluations = 0usize;
    let f_mid = f(mid).map_err(CallbackError::Evaluation)?;
    evaluations += 1;

    if !f_mid.is_finite() {
        return Err(CallbackError::NonFinite);
    }

    let tail_rel = (opts.rel_tol * 1e-4).clamp(1e-18, 1e-12);
    let tail_abs = (opts.abs_tol * 1e-4).min(1e-15);

    // Evaluate both symmetric tails at t = k * h (for k = 1, 2, ... on level 0,
    // or odd k = 1, 3, 5, ... on refined levels).
    let mut sum_tails = |h: f64, step_k: usize| -> Result<f64, CallbackError<E>> {
        let mut acc = ScaledSum::new();
        let mut mag_est = (core::f64::consts::FRAC_PI_2 * f_mid).abs();
        let mut left_active = true;
        let mut right_active = true;
        let mut left_small = 0u8;
        let mut right_small = 0u8;
        let mut k = 1usize;

        while left_active || right_active {
            let t = (k as f64) * h;
            let sh = t.sinh();
            let u = core::f64::consts::FRAC_PI_2 * sh;

            // q = exp(-2*u) underflows to 0 once 2*u > 745 (t > 6.15).
            let q = (-2.0 * u).exp();

            if q == 0.0 {
                break;
            }

            let one_plus_q = 1.0 + q;
            let delta = (2.0 * q) / one_plus_q;
            let weight = (core::f64::consts::TAU * t.cosh() * q) / (one_plus_q * one_plus_q);

            if weight == 0.0 || !weight.is_finite() {
                break;
            }

            let offset = half_len * delta;

            if left_active {
                let x_left = lo + offset;

                if x_left <= lo || x_left >= mid {
                    left_active = false;
                } else {
                    let y = f(x_left).map_err(CallbackError::Evaluation)?;
                    evaluations += 1;

                    if !y.is_finite() {
                        return Err(CallbackError::NonFinite);
                    }

                    let term = weight * y;

                    if !term.is_finite() {
                        return Err(CallbackError::NonFinite);
                    }

                    acc.add(Scaled::new(term));

                    let at = term.abs();
                    mag_est = mag_est.max(at);

                    if at <= tail_abs.max(tail_rel * mag_est) {
                        left_small += 1;

                        if left_small >= 2 {
                            left_active = false;
                        }
                    } else {
                        left_small = 0;
                    }
                }
            }

            if right_active {
                let x_right = hi - offset;

                if x_right >= hi || x_right <= mid {
                    right_active = false;
                } else {
                    let y = f(x_right).map_err(CallbackError::Evaluation)?;
                    evaluations += 1;

                    if !y.is_finite() {
                        return Err(CallbackError::NonFinite);
                    }

                    let term = weight * y;

                    if !term.is_finite() {
                        return Err(CallbackError::NonFinite);
                    }

                    acc.add(Scaled::new(term));

                    let at = term.abs();
                    mag_est = mag_est.max(at);

                    if at <= tail_abs.max(tail_rel * mag_est) {
                        right_small += 1;

                        if right_small >= 2 {
                            right_active = false;
                        }
                    } else {
                        right_small = 0;
                    }
                }
            }

            k += step_k;
        }

        let total = acc.total().rounded();

        if !total.is_finite() {
            return Err(CallbackError::NonFinite);
        }

        Ok(total)
    };

    // Level 0: h = 1.0, midpoint + all positive integer multiples k = 1, 2, ...
    let mut h = 1.0_f64;
    let t0 = sum_tails(h, 1)?;
    let mut prev = half_len * h * (core::f64::consts::FRAC_PI_2 * f_mid + t0);

    if !prev.is_finite() {
        return Err(CallbackError::NonFinite);
    }

    let max_levels = opts.max_subdivisions.min(12);
    let mut subdivisions = 0usize;
    let mut error = prev.abs();
    let mut converged = false;

    for _ in 0..max_levels {
        h *= 0.5;
        let odd_sum = sum_tails(h, 2)?;
        let next = 0.5 * prev + half_len * h * odd_sum;

        if !next.is_finite() {
            return Err(CallbackError::NonFinite);
        }

        subdivisions += 1;
        error = (next - prev).abs();
        prev = next;

        if error <= opts.tolerance_for(next) {
            converged = true;
            break;
        }
    }

    Ok(AdaptiveReport {
        value: sign * prev,
        error,
        evaluations,
        subdivisions,
        converged,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tanh_sinh_integrates_smooth_and_endpoint_singularity_integrals() {
        let opts = AdaptiveOptions::default()
            .with_abs_tol(1e-12)
            .with_rel_tol(1e-12);

        // Algebraic endpoint singularity: ∫_0^1 x^(-1/2) dx = 2
        let r_sqrt = opts.tanh_sinh(0.0, 1.0, |x| 1.0 / x.sqrt()).unwrap();

        assert!(r_sqrt.converged, "sqrt report: {r_sqrt:?}");
        assert!((r_sqrt.value - 2.0).abs() <= 1e-12, "got {}", r_sqrt.value);

        // Default top-level convenience matches AdaptiveOptions::default().
        let default_r = tanh_sinh(0.0, 1.0, |x| 1.0 / x.sqrt()).unwrap();

        assert_eq!(
            default_r,
            AdaptiveOptions::default()
                .tanh_sinh(0.0, 1.0, |x| 1.0 / x.sqrt())
                .unwrap()
        );
        assert_eq!(
            try_tanh_sinh(0.0, 1.0, |x| Ok::<_, ()>(1.0 / x.sqrt())).unwrap(),
            default_r
        );

        // Logarithmic endpoint singularity: ∫_0^1 ln(x) dx = -1
        let r_ln = tanh_sinh_with(0.0, 1.0, opts, f64::ln).unwrap();

        assert!(r_ln.converged, "ln report: {r_ln:?}");
        assert!((r_ln.value - (-1.0)).abs() <= 1e-12, "got {}", r_ln.value);

        // Smooth integral with reversed limits: ∫_1^0 exp(x) dx = 1 - e
        let r_exp = tanh_sinh_with(1.0, 0.0, opts, f64::exp).unwrap();

        assert!(r_exp.converged);
        assert!((r_exp.value - (1.0 - core::f64::consts::E)).abs() <= 1e-12);

        // Fallible callback error propagation
        assert_eq!(
            opts.try_tanh_sinh(0.0, 1.0, |_| Err::<f64, _>("boom")),
            Err(CallbackError::Evaluation("boom"))
        );
    }
}

//! Improper-domain adaptive quadrature over `[a, +∞)`, `(-∞, b]`, and `(-∞, +∞)`
//! via double-exponential (`exp-sinh` and `sinh-sinh`) variable transforms.

use broomstick_core::Scaled;
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Magnitude as _};
use broomstick_sum::ScaledSum;

use crate::{AdaptiveOptions, AdaptiveReport, CallbackError};

/// Evaluate $\int_0^{+\infty} g(u)\,du$ via the exp-sinh double-exponential transform
/// $u(t) = \exp(\frac{\pi}{2}\sinh(t))$, $du/dt = \frac{\pi}{2}\cosh(t)\,u(t)$.
fn try_exp_sinh<E>(
    opts: AdaptiveOptions,
    mut g: impl FnMut(f64) -> Result<f64, E>,
) -> Result<AdaptiveReport, CallbackError<E>> {
    opts.validate()?;

    let mut evaluations = 0usize;
    let g1 = g(1.0).map_err(CallbackError::Evaluation)?;
    evaluations += 1;

    if !g1.is_finite() {
        return Err(CallbackError::NonFinite);
    }

    let tail_rel = (opts.rel_tol * 1e-4).clamp(1e-18, 1e-12);
    let tail_abs = (opts.abs_tol * 1e-4).min(1e-15);

    let mut sum_tails = |h: f64, step_k: usize| -> Result<f64, CallbackError<E>> {
        let mut acc = ScaledSum::new();
        let mut mag_est = (core::f64::consts::FRAC_PI_2 * g1).abs();
        let mut pos_active = true;
        let mut neg_active = true;
        let mut pos_small = 0u8;
        let mut neg_small = 0u8;
        let mut pos_prev = f64::INFINITY;
        let mut neg_prev = f64::INFINITY;
        let mut k = 1usize;

        while pos_active || neg_active {
            let t = (k as f64) * h;
            let sh = t.sinh();
            let ch = t.cosh();
            let arg = core::f64::consts::FRAC_PI_2 * sh;

            if arg > 700.0 || !ch.is_finite() {
                break;
            }

            if pos_active {
                let u = arg.exp();
                let weight = core::f64::consts::FRAC_PI_2 * ch * u;

                if !u.is_finite() || !weight.is_finite() {
                    pos_active = false;
                } else {
                    let y = g(u).map_err(CallbackError::Evaluation)?;
                    evaluations += 1;

                    if !y.is_finite() {
                        return Err(CallbackError::NonFinite);
                    }

                    let term = if y == 0.0 { 0.0 } else { weight * y };

                    if !term.is_finite() {
                        return Err(CallbackError::NonFinite);
                    }

                    acc.add(Scaled::new(term));

                    let at = term.abs();
                    mag_est = mag_est.max(at);

                    if t >= 2.0 && at <= tail_abs.max(tail_rel * mag_est) && at <= pos_prev {
                        pos_small += 1;

                        if pos_small >= 3 {
                            pos_active = false;
                        }
                    } else {
                        pos_small = 0;
                    }

                    pos_prev = at;
                }
            }

            if neg_active {
                let u = (-arg).exp();
                let weight = core::f64::consts::FRAC_PI_2 * ch * u;

                if u == 0.0 || weight == 0.0 {
                    neg_active = false;
                } else {
                    let y = g(u).map_err(CallbackError::Evaluation)?;
                    evaluations += 1;

                    if !y.is_finite() {
                        return Err(CallbackError::NonFinite);
                    }

                    let term = if y == 0.0 { 0.0 } else { weight * y };

                    if !term.is_finite() {
                        return Err(CallbackError::NonFinite);
                    }

                    acc.add(Scaled::new(term));

                    let at = term.abs();
                    mag_est = mag_est.max(at);

                    if t >= 2.0 && at <= tail_abs.max(tail_rel * mag_est) && at <= neg_prev {
                        neg_small += 1;

                        if neg_small >= 3 {
                            neg_active = false;
                        }
                    } else {
                        neg_small = 0;
                    }

                    neg_prev = at;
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

    let mut h = 0.5_f64;
    let t0 = sum_tails(h, 1)?;
    let mut prev = h * (core::f64::consts::FRAC_PI_2 * g1 + t0);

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
        let next = 0.5 * prev + h * odd_sum;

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
        value: prev,
        error,
        evaluations,
        subdivisions,
        converged,
    })
}

/// Integrate `f` over `[a, +∞)` using adaptive exp-sinh double-exponential
/// quadrature with [`AdaptiveOptions::default`].
///
/// Handles both rapidly decaying tails (such as `exp(-x^2)`), slow algebraic
/// tails (such as `(1 + x^2)^-1`), and integrable endpoint singularities at `a`
/// (such as `(x - a)^(-1/2) * exp(-(x - a))`) without evaluating `f(a)`.
///
/// # Errors
///
/// Rejects non-finite `a`, samples, or totals.
pub fn integrate_semi_infinite_upper(
    a: f64,
    f: impl FnMut(f64) -> f64,
) -> Result<AdaptiveReport, CallbackError> {
    integrate_semi_infinite_upper_with(a, AdaptiveOptions::default(), f)
}

/// Fallible variant of [`integrate_semi_infinite_upper`] with default options.
///
/// # Errors
///
/// Propagates [`CallbackError::Evaluation`] and rejects non-finite bounds or results.
pub fn try_integrate_semi_infinite_upper<E>(
    a: f64,
    f: impl FnMut(f64) -> Result<f64, E>,
) -> Result<AdaptiveReport, CallbackError<E>> {
    try_integrate_semi_infinite_upper_with(a, AdaptiveOptions::default(), f)
}

/// Integrate `f` over `[a, +∞)` with explicit [`AdaptiveOptions`].
///
/// # Errors
///
/// Rejects invalid tolerances and non-finite bounds, samples, or totals.
pub fn integrate_semi_infinite_upper_with(
    a: f64,
    opts: AdaptiveOptions,
    mut f: impl FnMut(f64) -> f64,
) -> Result<AdaptiveReport, CallbackError> {
    try_integrate_semi_infinite_upper_with(a, opts, |x| Ok(f(x)))
}

/// Fallible integration of `f` over `[a, +∞)` with explicit [`AdaptiveOptions`].
///
/// # Errors
///
/// Propagates [`CallbackError::Evaluation`] and rejects invalid tolerances or non-finite values.
pub fn try_integrate_semi_infinite_upper_with<E>(
    a: f64,
    opts: AdaptiveOptions,
    mut f: impl FnMut(f64) -> Result<f64, E>,
) -> Result<AdaptiveReport, CallbackError<E>> {
    if !a.is_finite() {
        return Err(CallbackError::NonFinite);
    }

    try_exp_sinh(opts, move |u| f(a + u))
}

/// Integrate `f` over `(-∞, b]` using adaptive exp-sinh double-exponential
/// quadrature with [`AdaptiveOptions::default`].
///
/// # Errors
///
/// Rejects non-finite `b`, samples, or totals.
pub fn integrate_semi_infinite_lower(
    b: f64,
    f: impl FnMut(f64) -> f64,
) -> Result<AdaptiveReport, CallbackError> {
    integrate_semi_infinite_lower_with(b, AdaptiveOptions::default(), f)
}

/// Fallible variant of [`integrate_semi_infinite_lower`] with default options.
///
/// # Errors
///
/// Propagates [`CallbackError::Evaluation`] and rejects non-finite bounds or results.
pub fn try_integrate_semi_infinite_lower<E>(
    b: f64,
    f: impl FnMut(f64) -> Result<f64, E>,
) -> Result<AdaptiveReport, CallbackError<E>> {
    try_integrate_semi_infinite_lower_with(b, AdaptiveOptions::default(), f)
}

/// Integrate `f` over `(-∞, b]` with explicit [`AdaptiveOptions`].
///
/// # Errors
///
/// Rejects invalid tolerances and non-finite bounds, samples, or totals.
pub fn integrate_semi_infinite_lower_with(
    b: f64,
    opts: AdaptiveOptions,
    mut f: impl FnMut(f64) -> f64,
) -> Result<AdaptiveReport, CallbackError> {
    try_integrate_semi_infinite_lower_with(b, opts, |x| Ok(f(x)))
}

/// Fallible integration of `f` over `(-∞, b]` with explicit [`AdaptiveOptions`].
///
/// # Errors
///
/// Propagates [`CallbackError::Evaluation`] and rejects invalid tolerances or non-finite values.
pub fn try_integrate_semi_infinite_lower_with<E>(
    b: f64,
    opts: AdaptiveOptions,
    mut f: impl FnMut(f64) -> Result<f64, E>,
) -> Result<AdaptiveReport, CallbackError<E>> {
    if !b.is_finite() {
        return Err(CallbackError::NonFinite);
    }

    try_exp_sinh(opts, move |u| f(b - u))
}

/// Integrate `f` over `(-∞, +∞)` using adaptive sinh-sinh double-exponential
/// quadrature with [`AdaptiveOptions::default`].
///
/// Uses the symmetric substitution $x(t) = \sinh(\frac{\pi}{2}\sinh(t))$.
///
/// # Errors
///
/// Rejects non-finite samples or totals.
pub fn integrate_infinite(f: impl FnMut(f64) -> f64) -> Result<AdaptiveReport, CallbackError> {
    integrate_infinite_with(AdaptiveOptions::default(), f)
}

/// Fallible variant of [`integrate_infinite`] with default options.
///
/// # Errors
///
/// Propagates [`CallbackError::Evaluation`] and rejects non-finite samples or totals.
pub fn try_integrate_infinite<E>(
    f: impl FnMut(f64) -> Result<f64, E>,
) -> Result<AdaptiveReport, CallbackError<E>> {
    try_integrate_infinite_with(AdaptiveOptions::default(), f)
}

/// Integrate `f` over `(-∞, +∞)` with explicit [`AdaptiveOptions`].
///
/// # Errors
///
/// Rejects invalid tolerances and non-finite samples or totals.
pub fn integrate_infinite_with(
    opts: AdaptiveOptions,
    mut f: impl FnMut(f64) -> f64,
) -> Result<AdaptiveReport, CallbackError> {
    try_integrate_infinite_with(opts, |x| Ok(f(x)))
}

/// Fallible integration of `f` over `(-∞, +∞)` with explicit [`AdaptiveOptions`].
///
/// # Errors
///
/// Propagates [`CallbackError::Evaluation`] and rejects invalid tolerances or non-finite values.
pub fn try_integrate_infinite_with<E>(
    opts: AdaptiveOptions,
    mut f: impl FnMut(f64) -> Result<f64, E>,
) -> Result<AdaptiveReport, CallbackError<E>> {
    opts.validate()?;

    let mut evaluations = 0usize;
    let f0 = f(0.0).map_err(CallbackError::Evaluation)?;
    evaluations += 1;

    if !f0.is_finite() {
        return Err(CallbackError::NonFinite);
    }

    let tail_rel = (opts.rel_tol * 1e-4).clamp(1e-18, 1e-12);
    let tail_abs = (opts.abs_tol * 1e-4).min(1e-15);

    let mut sum_tails = |h: f64, step_k: usize| -> Result<f64, CallbackError<E>> {
        let mut acc = ScaledSum::new();
        let mut mag_est = (core::f64::consts::FRAC_PI_2 * f0).abs();
        let mut pos_active = true;
        let mut neg_active = true;
        let mut pos_small = 0u8;
        let mut neg_small = 0u8;
        let mut pos_prev = f64::INFINITY;
        let mut neg_prev = f64::INFINITY;
        let mut k = 1usize;

        while pos_active || neg_active {
            let t = (k as f64) * h;
            let sh = t.sinh();
            let ch = t.cosh();
            let arg = core::f64::consts::FRAC_PI_2 * sh;

            if arg > 700.0 || !ch.is_finite() {
                break;
            }

            let x = arg.sinh();
            let weight = core::f64::consts::FRAC_PI_2 * ch * arg.cosh();

            if !x.is_finite() || !weight.is_finite() {
                break;
            }

            if pos_active {
                let y = f(x).map_err(CallbackError::Evaluation)?;
                evaluations += 1;

                if !y.is_finite() {
                    return Err(CallbackError::NonFinite);
                }

                let term = if y == 0.0 { 0.0 } else { weight * y };

                if !term.is_finite() {
                    return Err(CallbackError::NonFinite);
                }

                acc.add(Scaled::new(term));

                let at = term.abs();
                mag_est = mag_est.max(at);

                if t >= 2.0 && at <= tail_abs.max(tail_rel * mag_est) && at <= pos_prev {
                    pos_small += 1;

                    if pos_small >= 3 {
                        pos_active = false;
                    }
                } else {
                    pos_small = 0;
                }

                pos_prev = at;
            }

            if neg_active {
                let y = f(-x).map_err(CallbackError::Evaluation)?;
                evaluations += 1;

                if !y.is_finite() {
                    return Err(CallbackError::NonFinite);
                }

                let term = if y == 0.0 { 0.0 } else { weight * y };

                if !term.is_finite() {
                    return Err(CallbackError::NonFinite);
                }

                acc.add(Scaled::new(term));

                let at = term.abs();
                mag_est = mag_est.max(at);

                if t >= 2.0 && at <= tail_abs.max(tail_rel * mag_est) && at <= neg_prev {
                    neg_small += 1;

                    if neg_small >= 3 {
                        neg_active = false;
                    }
                } else {
                    neg_small = 0;
                }

                neg_prev = at;
            }

            k += step_k;
        }

        let total = acc.total().rounded();

        if !total.is_finite() {
            return Err(CallbackError::NonFinite);
        }

        Ok(total)
    };

    let mut h = 0.5_f64;
    let t0 = sum_tails(h, 1)?;
    let mut prev = h * (core::f64::consts::FRAC_PI_2 * f0 + t0);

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
        let next = 0.5 * prev + h * odd_sum;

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
        value: prev,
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
    fn improper_integrators_match_exact_analytic_tails_and_singularities() {
        let opts = AdaptiveOptions::default()
            .with_abs_tol(1e-12)
            .with_rel_tol(1e-12);

        // ∫_0^∞ exp(-x^2) dx = sqrt(π) / 2
        let g = integrate_semi_infinite_upper_with(0.0, opts, |x| (-x * x).exp()).unwrap();

        assert!(g.converged, "g={g:?}");
        assert!((g.value - 0.5 * core::f64::consts::PI.sqrt()).abs() <= 1e-12);

        // Endpoint singularity + exponential tail: ∫_0^∞ x^(-1/2) * exp(-x) dx = Γ(1/2) = sqrt(π)
        let gam = integrate_semi_infinite_upper_with(0.0, opts, |x| (-x).exp() / x.sqrt()).unwrap();

        assert!(gam.converged, "gam={gam:?}");
        assert!((gam.value - core::f64::consts::PI.sqrt()).abs() <= 1e-11);

        // Shifted lower bound: ∫_1^∞ 1/x^2 dx = 1
        let inv_sq = integrate_semi_infinite_upper_with(1.0, opts, |x| 1.0 / (x * x)).unwrap();

        assert!(inv_sq.converged);
        assert!((inv_sq.value - 1.0).abs() <= 1e-12);

        // Lower semi-infinite: ∫_{-∞}^0 exp(x) dx = 1
        let lower = integrate_semi_infinite_lower_with(0.0, opts, f64::exp).unwrap();

        assert!(lower.converged);
        assert!((lower.value - 1.0).abs() <= 1e-12);

        // Full real line: ∫_{-∞}^∞ 1 / (1 + x^2) dx = π and ∫_{-∞}^∞ exp(-(x - 3)^2) dx = sqrt(π)
        let cauchy = integrate_infinite_with(opts, |x| 1.0 / (1.0 + x * x)).unwrap();

        assert!(cauchy.converged, "cauchy={cauchy:?}");
        assert!((cauchy.value - core::f64::consts::PI).abs() <= 1e-12);

        let shifted_gauss =
            integrate_infinite_with(opts, |x| (-(x - 3.0) * (x - 3.0)).exp()).unwrap();

        assert!(shifted_gauss.converged, "shifted_gauss={shifted_gauss:?}");
        assert!((shifted_gauss.value - core::f64::consts::PI.sqrt()).abs() <= 1e-11);

        // Non-finite bound rejected.
        assert_eq!(
            integrate_semi_infinite_upper(f64::INFINITY, |x| (-x).exp()),
            Err(CallbackError::NonFinite)
        );
        assert_eq!(
            try_integrate_infinite(|_| Err::<f64, _>("err")),
            Err(CallbackError::Evaluation("err"))
        );
    }
}

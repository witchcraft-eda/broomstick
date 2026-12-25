//! Globally adaptive Gauss–Kronrod `G7-K15` callback quadrature.

use alloc::collections::BinaryHeap;
use alloc::vec::Vec;
use core::cmp::Ordering;

use broomstick_core::Scaled;
use broomstick_sum::ScaledSum;

use crate::{AdaptiveOptions, AdaptiveReport, CallbackError};

/// Positive half of the 15-point Kronrod abscissae on `[-1, 1]` (`XGK[7] = 0`).
/// Odd indices `1, 3, 5, 7` are the 7-point Gauss–Legendre abscissae.
const XGK: [f64; 8] = [
    0.991_455_371_120_812_6,
    0.949_107_912_342_758_5,
    0.864_864_423_359_769_1,
    0.741_531_185_599_394_5,
    0.586_087_235_467_691_1,
    0.405_845_151_377_397_2,
    0.207_784_955_007_898_48,
    0.0,
];

/// Corresponding 15-point Kronrod weights.
const WGK: [f64; 8] = [
    0.022_935_322_010_529_224,
    0.063_092_092_629_978_56,
    0.104_790_010_322_250_18,
    0.140_653_259_715_525_92,
    0.169_004_726_639_267_9,
    0.190_350_578_064_785_42,
    0.204_432_940_075_298_9,
    0.209_482_141_084_727_82,
];

/// Corresponding 7-point Gauss–Legendre weights (at `XGK[1], XGK[3], XGK[5], XGK[7]`).
const WG: [f64; 4] = [
    0.129_484_966_168_869_7,
    0.279_705_391_489_276_64,
    0.381_830_050_505_118_9,
    0.417_959_183_673_469_4,
];

#[derive(Clone, Copy, Debug)]
struct Subinterval {
    a: f64,
    b: f64,
    value: f64,
    error: f64,
}

impl PartialEq for Subinterval {
    fn eq(&self, other: &Self) -> bool {
        self.error.to_bits() == other.error.to_bits()
    }
}

impl Eq for Subinterval {}

impl PartialOrd for Subinterval {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Subinterval {
    fn cmp(&self, other: &Self) -> Ordering {
        self.error.total_cmp(&other.error)
    }
}

fn eval_gk15<E>(
    a: f64,
    b: f64,
    f: &mut impl FnMut(f64) -> Result<f64, E>,
) -> Result<Subinterval, CallbackError<E>> {
    let center = a.midpoint(b);
    let half_len = 0.5 * (b - a);

    if !center.is_finite() || !half_len.is_finite() {
        return Err(CallbackError::NonFinite);
    }

    let fc = f(center).map_err(CallbackError::Evaluation)?;

    if !fc.is_finite() {
        return Err(CallbackError::NonFinite);
    }

    let mut res_g = WG[3] * fc;
    let mut res_k = WGK[7] * fc;

    for j in 0..7 {
        let abscissa = half_len * XGK[j];
        let f1 = f(center - abscissa).map_err(CallbackError::Evaluation)?;
        let f2 = f(center + abscissa).map_err(CallbackError::Evaluation)?;

        if !f1.is_finite() || !f2.is_finite() {
            return Err(CallbackError::NonFinite);
        }

        let fsum = f1 + f2;
        res_k += WGK[j] * fsum;

        if j % 2 == 1 {
            res_g += WG[j / 2] * fsum;
        }
    }

    let value = res_k * half_len;
    let gauss = res_g * half_len;
    let error = (value - gauss).abs();

    if !value.is_finite() || !error.is_finite() {
        return Err(CallbackError::NonFinite);
    }

    Ok(Subinterval { a, b, value, error })
}

/// Integrate `f` over `[a, b]` using globally adaptive Gauss–Kronrod `G7-K15`
/// with [`AdaptiveOptions::default`].
///
/// Supports reversed limits (`a > b` negates the integral) and equal limits
/// (`a == b` returns zero with zero evaluations).
///
/// # Errors
///
/// Rejects nonfinite bounds, samples, or totals.
pub fn gauss_kronrod(
    a: f64,
    b: f64,
    f: impl FnMut(f64) -> f64,
) -> Result<AdaptiveReport, CallbackError> {
    gauss_kronrod_with(a, b, AdaptiveOptions::default(), f)
}

/// Integrate a fallible callback `f` over `[a, b]` using globally adaptive
/// Gauss–Kronrod `G7-K15` with [`AdaptiveOptions::default`].
///
/// # Errors
///
/// Propagates [`CallbackError::Evaluation`] and rejects nonfinite bounds,
/// samples, or totals.
pub fn try_gauss_kronrod<E>(
    a: f64,
    b: f64,
    f: impl FnMut(f64) -> Result<f64, E>,
) -> Result<AdaptiveReport, CallbackError<E>> {
    try_gauss_kronrod_with(a, b, AdaptiveOptions::default(), f)
}

/// Integrate `f` over `[a, b]` using globally adaptive Gauss–Kronrod `G7-K15`
/// with explicit [`AdaptiveOptions`].
///
/// Supports reversed limits (`a > b` negates the integral) and equal limits
/// (`a == b` returns zero with zero evaluations).
///
/// # Errors
///
/// Rejects negative or nonfinite tolerances and nonfinite bounds, samples, or totals.
pub fn gauss_kronrod_with(
    a: f64,
    b: f64,
    opts: AdaptiveOptions,
    mut f: impl FnMut(f64) -> f64,
) -> Result<AdaptiveReport, CallbackError> {
    try_gauss_kronrod_with(a, b, opts, |x| Ok(f(x)))
}

/// Integrate a fallible callback `f` over `[a, b]` using globally adaptive
/// Gauss–Kronrod `G7-K15` with explicit [`AdaptiveOptions`].
///
/// Repeatedly bisects the subinterval with the largest estimated error using a
/// priority queue until `error <= max(abs_tol, rel_tol * |value|)` or
/// `max_subdivisions` is reached.
///
/// # Errors
///
/// Propagates [`CallbackError::Evaluation`] and rejects invalid tolerances or
/// nonfinite bounds, samples, or totals.
pub fn try_gauss_kronrod_with<E>(
    a: f64,
    b: f64,
    opts: AdaptiveOptions,
    f: impl FnMut(f64) -> Result<f64, E>,
) -> Result<AdaptiveReport, CallbackError<E>> {
    try_gauss_kronrod_breakpoints(a, b, &[], opts, f)
}

/// Integrate `f` over `[a, b]` using globally adaptive Gauss–Kronrod `G7-K15`
/// with explicit interior `breakpoints` (QUADPACK `QAGP`).
///
/// Breakpoints outside `(min(a, b), max(a, b))` are ignored; interior
/// breakpoints are sorted, deduplicated, and seeded into a single global
/// priority queue before adaptive subdivision begins.
///
/// # Errors
///
/// Rejects negative or nonfinite tolerances and nonfinite bounds, breakpoints,
/// samples, or totals.
pub fn gauss_kronrod_breakpoints(
    a: f64,
    b: f64,
    breakpoints: &[f64],
    opts: AdaptiveOptions,
    mut f: impl FnMut(f64) -> f64,
) -> Result<AdaptiveReport, CallbackError> {
    try_gauss_kronrod_breakpoints(a, b, breakpoints, opts, |x| Ok(f(x)))
}

/// Fallible variant of [`gauss_kronrod_breakpoints`].
///
/// # Errors
///
/// Propagates [`CallbackError::Evaluation`] and rejects invalid tolerances or
/// nonfinite bounds, breakpoints, samples, or totals.
pub fn try_gauss_kronrod_breakpoints<E>(
    a: f64,
    b: f64,
    breakpoints: &[f64],
    opts: AdaptiveOptions,
    mut f: impl FnMut(f64) -> Result<f64, E>,
) -> Result<AdaptiveReport, CallbackError<E>> {
    opts.validate()?;

    if !a.is_finite() || !b.is_finite() {
        return Err(CallbackError::NonFinite);
    }

    if breakpoints.iter().any(|p| !p.is_finite()) {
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

    let mut interior: Vec<f64> = breakpoints
        .iter()
        .copied()
        .filter(|&p| p > lo && p < hi)
        .collect();

    interior.sort_by(f64::total_cmp);
    interior.dedup();

    let mut evaluations = 0usize;
    let mut subdivisions = 0usize;
    let mut heap = BinaryHeap::with_capacity(interior.len() + 1);
    let mut unsplit_val = ScaledSum::new();
    let mut unsplit_err = ScaledSum::new();
    let mut init_val = ScaledSum::new();
    let mut init_err = ScaledSum::new();

    let mut prev = lo;

    for next in interior.into_iter().chain(core::iter::once(hi)) {
        let panel = eval_gk15(prev, next, &mut f)?;
        evaluations += 15;
        init_val.add(Scaled::new(panel.value));
        init_err.add(Scaled::new(panel.error));
        heap.push(panel);
        prev = next;
    }

    let mut running_val = init_val.total().rounded();
    let mut running_err = init_err.total().rounded().max(0.0);
    let mut converged = running_err <= opts.tolerance_for(running_val);

    while !converged && subdivisions < opts.max_subdivisions {
        let Some(top) = heap.pop() else {
            break;
        };

        let mid = top.a.midpoint(top.b);

        if mid == top.a || mid == top.b {
            unsplit_val.add(Scaled::new(top.value));
            unsplit_err.add(Scaled::new(top.error));
            continue;
        }

        let left = eval_gk15(top.a, mid, &mut f)?;
        let right = eval_gk15(mid, top.b, &mut f)?;
        evaluations += 30;
        subdivisions += 1;

        running_val += (left.value + right.value) - top.value;
        running_err += (left.error + right.error) - top.error;

        if running_err < 0.0 {
            running_err = 0.0;
        }

        heap.push(left);
        heap.push(right);

        // Periodically recompute exact compensated totals to eliminate drift.
        if running_err <= opts.tolerance_for(running_val) || subdivisions.is_multiple_of(32) {
            let mut vsum = unsplit_val;
            let mut esum = unsplit_err;

            for item in &heap {
                vsum.add(Scaled::new(item.value));
                esum.add(Scaled::new(item.error));
            }

            running_val = vsum.total().rounded();
            running_err = esum.total().rounded().max(0.0);
            converged = running_err <= opts.tolerance_for(running_val);
        }
    }

    let mut total_val = unsplit_val;
    let mut total_err = unsplit_err;

    for item in heap {
        total_val.add(Scaled::new(item.value));
        total_err.add(Scaled::new(item.error));
    }

    let value = sign * total_val.total().rounded();
    let error = total_err.total().rounded().max(0.0);

    if !value.is_finite() || !error.is_finite() {
        return Err(CallbackError::NonFinite);
    }

    converged = error <= opts.tolerance_for(value);

    Ok(AdaptiveReport {
        value,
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
    fn gk15_nodes_and_weights_satisfy_exact_polynomial_moments() {
        // K15 must be exact for all even powers up to x^22 (degree 23);
        // G7 must be exact for all even powers up to x^12 (degree 13).
        for p in (0_i32..=22).step_by(2) {
            let exact = 2.0 / f64::from(p + 1);
            let mut k_sum = WGK[7] * 0.0_f64.powi(p);

            for j in 0..7 {
                k_sum += 2.0 * WGK[j] * XGK[j].powi(p);
            }

            assert!(
                (k_sum - exact).abs() <= 4.0 * f64::EPSILON,
                "K15 moment deg={p}: {k_sum} vs {exact}"
            );

            if p <= 12 {
                let mut g_sum = WG[3] * 0.0_f64.powi(p);

                for j in 0..3 {
                    g_sum += 2.0 * WG[j] * XGK[2 * j + 1].powi(p);
                }

                assert!(
                    (g_sum - exact).abs() <= 4.0 * f64::EPSILON,
                    "G7 moment deg={p}: {g_sum} vs {exact}"
                );
            }
        }
    }

    #[test]
    fn gauss_kronrod_handles_smooth_sharp_peak_reversed_bounds_and_errors() {
        let opts = AdaptiveOptions::default()
            .with_abs_tol(1e-12)
            .with_rel_tol(1e-12);

        // Smooth integral: ∫_0^π sin(x) dx = 2 in 1 panel (15 evals).
        let r = opts
            .gauss_kronrod(0.0, core::f64::consts::PI, f64::sin)
            .unwrap();

        assert!(r.converged);
        assert!((r.value - 2.0).abs() <= 1e-13);
        assert_eq!(r.evaluations, 15);
        assert_eq!(r.subdivisions, 0);

        // Default top-level convenience matches AdaptiveOptions::default().
        let default_r = gauss_kronrod(0.0, core::f64::consts::PI, f64::sin).unwrap();

        assert_eq!(
            default_r,
            AdaptiveOptions::default()
                .gauss_kronrod(0.0, core::f64::consts::PI, f64::sin)
                .unwrap()
        );
        assert_eq!(
            try_gauss_kronrod(0.0, core::f64::consts::PI, |x| Ok::<_, ()>(x.sin())).unwrap(),
            default_r
        );

        // Sharp peak (Lorentzian): ∫_{-1}^{1} 1 / (1e-4 + x^2) dx = 200 * atan(100)
        let peak = gauss_kronrod_with(-1.0, 1.0, opts, |x| 1.0 / (1e-4 + x * x)).unwrap();
        let exact_peak = 200.0 * 100.0_f64.atan();

        assert!(peak.converged);
        assert!((peak.value - exact_peak).abs() <= 1e-10 * exact_peak);
        assert!(peak.subdivisions > 0);

        // Reversed bounds negate the integral; equal bounds evaluate zero times.
        let rev = gauss_kronrod_with(core::f64::consts::PI, 0.0, opts, f64::sin).unwrap();

        assert!((rev.value + 2.0).abs() <= 1e-13);

        let zero = gauss_kronrod_with(2.0, 2.0, opts, |_| panic!("must not evaluate")).unwrap();

        assert_eq!(zero.value, 0.0);
        assert_eq!(zero.evaluations, 0);
        assert!(zero.converged);

        // Fallible callback propagation & invalid tolerance / NaN detection.
        assert_eq!(
            opts.try_gauss_kronrod(0.0, 1.0, |_| Err::<f64, _>("domain")),
            Err(CallbackError::Evaluation("domain"))
        );
        assert_eq!(
            gauss_kronrod_with(0.0, 1.0, opts, |_| f64::NAN),
            Err(CallbackError::NonFinite)
        );
        assert_eq!(
            gauss_kronrod_with(0.0, f64::INFINITY, opts, |x| x),
            Err(CallbackError::NonFinite)
        );
        assert_eq!(
            gauss_kronrod_with(0.0, 1.0, opts.with_abs_tol(-1.0), |x| x),
            Err(CallbackError::InvalidTolerance)
        );

        // Breakpoint splitting integrates kinked functions |x - 0.3| + |x - 1.1| in 0 subdivisions.
        let bp = opts
            .with_breakpoints(&[1.1, 0.3, -5.0, 0.3, 99.0])
            .gauss_kronrod(0.0, 2.0, |x| (x - 0.3).abs() + (x - 1.1).abs())
            .unwrap();
        // ∫_0^2 |x - 0.3| dx = (0.3^2 + 1.7^2)/2 = 1.49; ∫_0^2 |x - 1.1| dx = (1.1^2 + 0.9^2)/2 = 1.01
        assert!(bp.converged);
        assert!((bp.value - 2.5).abs() <= 1e-13);
        assert_eq!(bp.subdivisions, 0);
        assert_eq!(bp.evaluations, 45);

        assert_eq!(
            opts.with_breakpoints(&[f64::NAN])
                .gauss_kronrod(0.0, 1.0, |x| x),
            Err(CallbackError::NonFinite)
        );
    }
}

//! Adaptive callback quadrature (Gauss–Kronrod `G7-K15`, tanh-sinh) and
//! non-uniform composite Simpson integration.

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::convert::Infallible;

use broomstick_core::Scaled;
use broomstick_sum::{LengthMismatch, ScaledSum};

use crate::{Error, finite};

/// Configuration for adaptive callback quadrature ([`gauss_kronrod`], [`tanh_sinh`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdaptiveOptions {
    /// Absolute error tolerance (`>= 0.0`, finite).
    pub abs_tol: f64,
    /// Relative error tolerance (`>= 0.0`, finite).
    pub rel_tol: f64,
    /// Maximum number of adaptive subdivisions (for Gauss–Kronrod) or
    /// refinement levels (for tanh-sinh).
    pub max_subdivisions: usize,
}

impl Default for AdaptiveOptions {
    #[inline]
    fn default() -> Self {
        Self {
            abs_tol: 1e-10,
            rel_tol: 1e-10,
            max_subdivisions: 200,
        }
    }
}

impl AdaptiveOptions {
    /// Set the absolute error tolerance.
    #[inline]
    #[must_use]
    pub fn with_abs_tol(mut self, abs_tol: f64) -> Self {
        self.abs_tol = abs_tol;
        self
    }

    /// Set the relative error tolerance.
    #[inline]
    #[must_use]
    pub fn with_rel_tol(mut self, rel_tol: f64) -> Self {
        self.rel_tol = rel_tol;
        self
    }

    /// Set the maximum number of subdivisions or refinement levels.
    #[inline]
    #[must_use]
    pub fn with_max_subdivisions(mut self, max_subdivisions: usize) -> Self {
        self.max_subdivisions = max_subdivisions;
        self
    }

    fn validate<E>(self) -> Result<(), CallbackError<E>> {
        if !self.abs_tol.is_finite()
            || self.abs_tol < 0.0
            || !self.rel_tol.is_finite()
            || self.rel_tol < 0.0
        {
            return Err(CallbackError::InvalidTolerance);
        }
        Ok(())
    }

    #[inline]
    fn tolerance_for(self, estimate: f64) -> f64 {
        self.abs_tol.max(self.rel_tol * estimate.abs())
    }
}

/// Summary returned by adaptive callback quadrature.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdaptiveReport {
    /// Estimated definite integral over `[a, b]`.
    pub value: f64,
    /// Conservative absolute error estimate (`>= 0.0`).
    pub error: f64,
    /// Total number of integrand evaluations performed.
    pub evaluations: usize,
    /// Number of subdivisions (Gauss–Kronrod) or refinement levels (tanh-sinh) performed.
    pub subdivisions: usize,
    /// Whether `error <= max(abs_tol, rel_tol * |value|)`.
    pub converged: bool,
}

/// Error returned by callback-based quadrature routines.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum CallbackError<E = Infallible> {
    /// A tolerance was negative or nonfinite.
    #[error("quadrature tolerances must be finite and nonnegative")]
    InvalidTolerance,
    /// An integration limit, integrand value, or accumulated result was infinite or NaN.
    #[error("non-finite integration bound, sample, or result")]
    NonFinite,
    /// The integrand callback returned an error.
    #[error("integrand evaluation failed ({0})")]
    Evaluation(#[source] E),
}

// ---------------------------------------------------------------------------
// Adaptive Gauss–Kronrod G7-K15 (QUADPACK dqk15 nodes & weights)
// ---------------------------------------------------------------------------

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

/// Integrate `f` over `[a, b]` using globally adaptive Gauss–Kronrod `G7-K15`.
///
/// Supports reversed limits (`a > b` negates the integral) and equal limits
/// (`a == b` returns zero with zero evaluations).
///
/// # Errors
///
/// Rejects negative or nonfinite tolerances and nonfinite bounds, samples, or totals.
pub fn gauss_kronrod(
    a: f64,
    b: f64,
    opts: AdaptiveOptions,
    mut f: impl FnMut(f64) -> f64,
) -> Result<AdaptiveReport, CallbackError> {
    try_gauss_kronrod(a, b, opts, |x| Ok(f(x)))
}

/// Integrate a fallible callback `f` over `[a, b]` using globally adaptive
/// Gauss–Kronrod `G7-K15`.
///
/// Repeatedly bisects the subinterval with the largest estimated error using a
/// priority queue until `error <= max(abs_tol, rel_tol * |value|)` or
/// `max_subdivisions` is reached.
///
/// # Errors
///
/// Propagates [`CallbackError::Evaluation`] and rejects invalid tolerances or
/// nonfinite bounds, samples, or totals.
pub fn try_gauss_kronrod<E>(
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

    let initial = eval_gk15(lo, hi, &mut f)?;
    let mut evaluations = 15usize;
    let mut subdivisions = 0usize;

    let mut heap = BinaryHeap::new();
    let mut unsplit_val = ScaledSum::new();
    let mut unsplit_err = ScaledSum::new();

    let mut running_val = initial.value;
    let mut running_err = initial.error;
    heap.push(initial);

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

// ---------------------------------------------------------------------------
// Tanh-Sinh (Double-Exponential) Quadrature
// ---------------------------------------------------------------------------

/// Integrate `f` over `[a, b]` using tanh-sinh (double-exponential) quadrature.
///
/// Uses the substitution `x(t) = tanh((π/2) * sinh(t))` with stabilized
/// endpoint offsets `δ(t) = 2 * exp(-π * sinh(t)) / (1 + exp(-π * sinh(t)))`,
/// allowing integrals with integrable endpoint singularities (such as
/// `∫_0^1 x^(-1/2) dx = 2` and `∫_0^1 ln(x) dx = -1`) to converge accurately
/// without evaluating `f` at the singular endpoints.
///
/// # Errors
///
/// Rejects negative or nonfinite tolerances and nonfinite bounds, samples, or totals.
pub fn tanh_sinh(
    a: f64,
    b: f64,
    opts: AdaptiveOptions,
    mut f: impl FnMut(f64) -> f64,
) -> Result<AdaptiveReport, CallbackError> {
    try_tanh_sinh(a, b, opts, |x| Ok(f(x)))
}

/// Integrate a fallible callback `f` over `[a, b]` using tanh-sinh
/// (double-exponential) quadrature.
///
/// # Errors
///
/// Propagates [`CallbackError::Evaluation`] and rejects invalid tolerances or
/// nonfinite bounds, samples, or totals.
pub fn try_tanh_sinh<E>(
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

// ---------------------------------------------------------------------------
// Non-uniform composite Simpson integration
// ---------------------------------------------------------------------------

/// Integrate sampled data `(x, y)` using non-uniform composite Simpson's rule.
///
/// Over each consecutive pair of intervals `[x_i, x_{i+1}, x_{i+2}]` with widths
/// `h0 = x_{i+1} - x_i` and `h1 = x_{i+2} - x_{i+1}`, integrates the exact
/// 3-point Lagrange quadratic interpolant:
///
/// `((h0 + h1) / 6) * [(2 - h1/h0) * y_i + ((h0 + h1)^2 / (h0 * h1)) * y_{i+1} + (2 - h0/h1) * y_{i+2}]`.
///
/// For an even number of points `n >= 4` (an odd number of intervals), the
/// trailing interval `[x_{n-2}, x_{n-1}]` is integrated using the exact 3-point
/// quadratic through the final three points `(x_{n-3}, x_{n-2}, x_{n-1})`, so
/// all quadratic polynomials `a*x^2 + b*x + c` are integrated to machine
/// precision for every `n >= 3` on arbitrary non-uniform grids.
///
/// Empty and single-sample inputs return `0.0`; two-point inputs use the
/// trapezoid rule. Accumulation uses [`ScaledSum`] in extended range.
///
/// # Errors
///
/// Rejects mismatched slice lengths, nonfinite coordinates or samples,
/// non-increasing `x` coordinates, and integrals overflowing `f64`.
pub fn simpson(x: &[f64], y: &[f64]) -> Result<f64, Error> {
    LengthMismatch::check(x.len(), y.len())?;

    if x.iter().any(|v| !v.is_finite()) || y.iter().any(|v| !v.is_finite()) {
        return Err(Error::NonFinite);
    }

    let n = x.len();
    if n < 2 {
        return Ok(0.0);
    }

    for w in x.windows(2) {
        if w[1] <= w[0] {
            return Err(Error::InvalidDomain);
        }
    }

    let mut sum = ScaledSum::new();

    if n == 2 {
        let width = Scaled::from(x[1]) - Scaled::from(x[0]);
        let half = width.shifted(-1);
        sum.add_product(half, Scaled::new(y[0]));
        sum.add_product(half, Scaled::new(y[1]));
        return finite(sum.total().rounded());
    }

    let two = Scaled::from(2.0);
    let three = Scaled::from(3.0);
    let six = Scaled::from(6.0);

    // Pair consecutive intervals: [0, 1, 2], [2, 3, 4], ...
    let mut i = 0usize;
    while i + 2 < n {
        let h0 = Scaled::from(x[i + 1]) - Scaled::from(x[i]);
        let h1 = Scaled::from(x[i + 2]) - Scaled::from(x[i + 1]);
        let h_sum = h0 + h1;
        let factor = h_sum / six;

        let w0 = factor * (two - h1 / h0);
        let w1 = factor * ((h_sum * h_sum) / (h0 * h1));
        let w2 = factor * (two - h0 / h1);

        sum.add_product(w0, Scaled::new(y[i]));
        sum.add_product(w1, Scaled::new(y[i + 1]));
        sum.add_product(w2, Scaled::new(y[i + 2]));

        i += 2;
    }

    // Trailing single interval when n is even (n >= 4): integrate the exact
    // 3-point Lagrange quadratic through (x[n-3], x[n-2], x[n-1]) over [x[n-2], x[n-1]].
    if i + 1 == n - 1 {
        let h0 = Scaled::from(x[n - 2]) - Scaled::from(x[n - 3]);
        let h1 = Scaled::from(x[n - 1]) - Scaled::from(x[n - 2]);
        let h_sum = h0 + h1;
        let h1_sq = h1 * h1;
        let three_h0_h1 = three * h0 * h1;

        let alpha = (two * h1_sq + three_h0_h1) / (six * h_sum);
        let beta = (h1_sq + three_h0_h1) / (six * h0);
        let gamma = (h1_sq * h1) / (six * h0 * h_sum);

        sum.add_product(-gamma, Scaled::new(y[n - 3]));
        sum.add_product(beta, Scaled::new(y[n - 2]));
        sum.add_product(alpha, Scaled::new(y[n - 1]));
    }

    finite(sum.total().rounded())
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
        let r = gauss_kronrod(0.0, core::f64::consts::PI, opts, f64::sin).unwrap();
        assert!(r.converged);
        assert!((r.value - 2.0).abs() <= 1e-13);
        assert_eq!(r.evaluations, 15);
        assert_eq!(r.subdivisions, 0);

        // Sharp peak (Lorentzian): ∫_{-1}^{1} 1 / (1e-4 + x^2) dx = 200 * atan(100)
        let peak = gauss_kronrod(-1.0, 1.0, opts, |x| 1.0 / (1e-4 + x * x)).unwrap();
        let exact_peak = 200.0 * 100.0_f64.atan();
        assert!(peak.converged);
        assert!((peak.value - exact_peak).abs() <= 1e-10 * exact_peak);
        assert!(peak.subdivisions > 0);

        // Reversed bounds negate the integral; equal bounds evaluate zero times.
        let rev = gauss_kronrod(core::f64::consts::PI, 0.0, opts, f64::sin).unwrap();
        assert!((rev.value + 2.0).abs() <= 1e-13);

        let zero = gauss_kronrod(2.0, 2.0, opts, |_| panic!("must not evaluate")).unwrap();
        assert_eq!(zero.value, 0.0);
        assert_eq!(zero.evaluations, 0);
        assert!(zero.converged);

        // Fallible callback propagation & invalid tolerance / NaN detection.
        assert_eq!(
            try_gauss_kronrod(0.0, 1.0, opts, |_| Err::<f64, _>("domain")),
            Err(CallbackError::Evaluation("domain"))
        );
        assert_eq!(
            gauss_kronrod(0.0, 1.0, opts, |_| f64::NAN),
            Err(CallbackError::NonFinite)
        );
        assert_eq!(
            gauss_kronrod(0.0, f64::INFINITY, opts, |x| x),
            Err(CallbackError::NonFinite)
        );
        assert_eq!(
            gauss_kronrod(0.0, 1.0, opts.with_abs_tol(-1.0), |x| x),
            Err(CallbackError::InvalidTolerance)
        );
    }

    #[test]
    fn tanh_sinh_integrates_smooth_and_endpoint_singularity_integrals() {
        let opts = AdaptiveOptions::default()
            .with_abs_tol(1e-12)
            .with_rel_tol(1e-12);

        // Algebraic endpoint singularity: ∫_0^1 x^(-1/2) dx = 2
        let r_sqrt = tanh_sinh(0.0, 1.0, opts, |x| 1.0 / x.sqrt()).unwrap();
        assert!(r_sqrt.converged, "sqrt report: {r_sqrt:?}");
        assert!((r_sqrt.value - 2.0).abs() <= 1e-12, "got {}", r_sqrt.value);

        // Logarithmic endpoint singularity: ∫_0^1 ln(x) dx = -1
        let r_ln = tanh_sinh(0.0, 1.0, opts, f64::ln).unwrap();
        assert!(r_ln.converged, "ln report: {r_ln:?}");
        assert!((r_ln.value - (-1.0)).abs() <= 1e-12, "got {}", r_ln.value);

        // Smooth integral with reversed limits: ∫_1^0 exp(x) dx = 1 - e
        let r_exp = tanh_sinh(1.0, 0.0, opts, f64::exp).unwrap();
        assert!(r_exp.converged);
        assert!((r_exp.value - (1.0 - core::f64::consts::E)).abs() <= 1e-12);

        // Fallible callback error propagation
        assert_eq!(
            try_tanh_sinh(0.0, 1.0, opts, |_| Err::<f64, _>("boom")),
            Err(CallbackError::Evaluation("boom"))
        );
    }

    #[test]
    fn nonuniform_simpson_is_exact_on_all_quadratics_for_odd_and_even_point_counts() {
        let quad = |x: f64| 2.5 * x * x - 1.75 * x + 3.25;
        let antideriv = |x: f64| (2.5 / 3.0) * x.powi(3) - 0.875 * x * x + 3.25 * x;

        let grids: [&[f64]; 4] = [
            &[-1.0, 0.2, 2.5],                         // n = 3 (odd)
            &[-1.0, -0.3, 0.8, 3.1],                   // n = 4 (even)
            &[0.0, 0.1, 0.45, 1.2, 2.8],               // n = 5 (odd)
            &[-2.0, -1.7, -0.5, 0.0, 0.3, 1.9, 4.2, 5.0], // n = 8 (even)
        ];

        for xs in grids {
            let ys: Vec<f64> = xs.iter().map(|&x| quad(x)).collect();
            let exact = antideriv(*xs.last().unwrap()) - antideriv(xs[0]);
            let got = simpson(xs, &ys).unwrap();
            assert!(
                (got - exact).abs() <= 1e-12 * (1.0 + exact.abs()),
                "n={}: got {got}, expected {exact}",
                xs.len()
            );
        }

        // Edge cases: empty, 1 point, 2 points, extreme scale, invalid domain/non-finite.
        assert_eq!(simpson(&[], &[]), Ok(0.0));
        assert_eq!(simpson(&[1.0], &[5.0]), Ok(0.0));
        assert_eq!(simpson(&[0.0, 2.0], &[1.0, 5.0]), Ok(6.0));

        // Extreme grid scaling (h0 * h1 would overflow raw f64)
        let big_x = [0.0, 1e200, 3e200];
        let big_y = [2.0, 2.0, 2.0];
        assert!((simpson(&big_x, &big_y).unwrap() / 6e200 - 1.0).abs() <= 2.0 * f64::EPSILON);

        assert_eq!(simpson(&[1.0, 1.0, 2.0], &[0.0; 3]), Err(Error::InvalidDomain));
        assert_eq!(simpson(&[0.0, 1.0], &[f64::NAN, 1.0]), Err(Error::NonFinite));
    }
}

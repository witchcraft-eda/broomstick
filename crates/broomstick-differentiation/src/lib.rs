#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]
#![deny(missing_docs)]

pub use broomstick_core::checked::perturb;
use broomstick_core::{Float, Scaled};

/// Failure to construct a finite numerical derivative.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    /// An offset was invalid or did not change its coordinate.
    #[error("step must produce distinct finite samples")]
    Step,
    /// Non-finite callback value or derivative.
    #[error("derivative outside representable range")]
    Range,
    /// Samples or step counts disagree.
    #[error("expected equal lengths and at least two samples")]
    Shape,
}

/// Compute `(b - a) / width` without narrowing the intermediate range.
/// Keep this representation when a subsequent change of scale may bring
/// a very large or very small derivative back into range.
pub fn secant<F: Float>(a: F, b: F, width: F) -> Scaled<F> {
    secant_scaled(a, b, Scaled::new(width))
}

fn secant_scaled<F: Float>(a: F, b: F, width: Scaled<F>) -> Scaled<F> {
    Scaled::new(b)
        .plus(Scaled::new(a).negative())
        .quotient(width)
}

/// Combine two neighboring secants on an uneven grid. The left slope
/// has the weight of the right interval, and vice versa.
pub fn three_point<F: Float>(
    left: Scaled<F>,
    right: Scaled<F>,
    h_left: F,
    h_right: F,
) -> Scaled<F> {
    three_point_scaled(left, right, Scaled::new(h_left), Scaled::new(h_right))
}

fn three_point_scaled<F: Float>(
    left: Scaled<F>,
    right: Scaled<F>,
    h_left: Scaled<F>,
    h_right: Scaled<F>,
) -> Scaled<F> {
    left.product(h_right)
        .plus(right.product(h_left))
        .quotient(h_left.plus(h_right))
}

fn checked(x: Scaled<f64>) -> Result<f64, Error> {
    let value = x.rounded();
    if value.is_finite() && (value != 0.0 || x.is_zero()) {
        Ok(value)
    } else {
        Err(Error::Range)
    }
}

/// One-sided derivative, using the actual representable displacement.
///
/// # Errors
/// Returns an error on an unresolved step, nonfinite sample or out-of-range result.
pub fn forward(f: impl Fn(f64) -> f64, x: f64, h: f64) -> Result<f64, Error> {
    let hi = perturb(x, h).map_err(|_| Error::Step)?;
    checked(secant(f(x), f(hi), hi - x))
}

/// Centered derivative using the actual left and right spacings.
///
/// # Errors
/// Returns an error on an invalid step, nonfinite sample or out-of-range result.
pub fn central(f: impl Fn(f64) -> f64, x: f64, h: f64) -> Result<f64, Error> {
    if h <= 0.0 {
        return Err(Error::Step);
    }
    let hi = perturb(x, h).map_err(|_| Error::Step)?;
    let lo = perturb(x, -h).map_err(|_| Error::Step)?;
    let mid = f(x);
    checked(three_point(
        secant(f(lo), mid, x - lo),
        secant(mid, f(hi), hi - x),
        x - lo,
        hi - x,
    ))
}

/// Derivatives at strictly increasing knots, with one-sided endpoints.
///
/// # Errors
/// Rejects invalid lengths, non-increasing knots and nonfinite or unrepresentable results.
pub fn sampled(x: &[f64], y: &[f64]) -> Result<Vec<f64>, Error> {
    if x.len() < 2 || x.len() != y.len() {
        return Err(Error::Shape);
    }
    let mut slopes = Vec::with_capacity(x.len());
    let mut previous = None;
    for (xx, yy) in x.windows(2).zip(y.windows(2)) {
        let h = xx[1] - xx[0];
        if !h.is_finite() || h <= 0.0 {
            return Err(Error::Step);
        }
        let d = secant(yy[0], yy[1], h);
        let slope = match previous {
            Some((width, prior)) => three_point(prior, d, width, h),
            None => d,
        };
        slopes.push(checked(slope)?);
        previous = Some((h, d));
    }
    let (_, last) = previous.ok_or(Error::Shape)?;
    slopes.push(checked(last)?);
    Ok(slopes)
}

/// Central directional derivative of a vector callback along `direction`,
/// using the actual representable left and right displacements.
///
/// # Errors
/// Rejects nonfinite, zero or unresolvable directions and invalid results.
pub fn directional<const N: usize, const M: usize>(
    f: impl Fn([f64; N]) -> [f64; M],
    x: [f64; N],
    direction: [f64; N],
    step: f64,
) -> Result<[f64; M], Error> {
    if !step.is_finite()
        || step <= 0.0
        || !direction.iter().all(|d| d.is_finite())
        || direction.iter().all(|&d| d == 0.0)
    {
        return Err(Error::Step);
    }
    let mut plus = x;
    let mut minus = x;
    let mut norm_sq = Scaled::new(0.0);
    let mut dot_plus = Scaled::new(0.0);
    let mut dot_minus = Scaled::new(0.0);
    let mut nonzero = 0usize;
    let mut single = (Scaled::new(0.0), Scaled::new(0.0), Scaled::new(0.0));
    for i in 0..N {
        if !x[i].is_finite() {
            return Err(Error::Range);
        }
        if direction[i] != 0. {
            let offset = Scaled::new(direction[i]).product(Scaled::new(step)).rounded();
            plus[i] = perturb(x[i], offset).map_err(|_| Error::Step)?;
            minus[i] = perturb(x[i], -offset).map_err(|_| Error::Step)?;
            let d = Scaled::new(direction[i]);
            let dp = Scaled::new(plus[i]).plus(Scaled::new(x[i]).negative());
            let dm = Scaled::new(x[i]).plus(Scaled::new(minus[i]).negative());
            nonzero += 1;
            if nonzero == 1 {
                single = (d, dm, dp);
            }
            norm_sq = norm_sq.plus(d.product(d));
            dot_plus = dot_plus.plus(dp.product(d));
            dot_minus = dot_minus.plus(dm.product(d));
        }
    }
    let (t_minus, t_plus) = if nonzero == 1 {
        (single.1.quotient(single.0), single.2.quotient(single.0))
    } else {
        (dot_minus.quotient(norm_sq), dot_plus.quotient(norm_sq))
    };
    let mid = f(x);
    let lo = f(minus);
    let mut hi = f(plus);
    for i in 0..M {
        let left = secant_scaled(lo[i], mid[i], t_minus);
        let right = secant_scaled(mid[i], hi[i], t_plus);
        hi[i] = checked(three_point_scaled(left, right, t_minus, t_plus))?;
    }
    Ok(hi)
}

/// Dense Jacobian in output-row, input-column order. Evaluates `f` once
/// at the center and twice per input coordinate.
///
/// # Errors
/// Rejects unresolved offsets and nonfinite samples or derivatives.
pub fn jacobian<const N: usize, const M: usize>(
    f: impl Fn([f64; N]) -> [f64; M],
    x: [f64; N],
    steps: [f64; N],
) -> Result<[[f64; N]; M], Error> {
    let center = f(x);
    let mut rows = [[0.0; N]; M];
    for j in 0..N {
        if steps[j] <= 0.0 {
            return Err(Error::Step);
        }
        let mut hi = x;
        let mut lo = x;
        hi[j] = perturb(x[j], steps[j]).map_err(|_| Error::Step)?;
        lo[j] = perturb(x[j], -steps[j]).map_err(|_| Error::Step)?;
        let (a, b) = (x[j] - lo[j], hi[j] - x[j]);
        let (left, right) = (f(lo), f(hi));
        for i in 0..M {
            rows[i][j] = checked(three_point(
                secant(left[i], center[i], a),
                secant(center[i], right[i], b),
                a,
                b,
            ))?;
        }
    }
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stencils_respect_spacing_and_range() {
        assert_eq!(sampled(&[0., 1., 3.], &[0., 1., 9.]).unwrap(), [1., 2., 4.]);
        assert_eq!(central(|x| x, 0., f64::MAX).unwrap(), 1.);
        assert_eq!(forward(|x| x, 1., 1e-30), Err(Error::Step));
        assert_eq!(secant(-f64::MAX, f64::MAX, 2.).rounded(), f64::MAX);
        assert_eq!(central(|_| f64::NAN, 1., 0.1), Err(Error::Range));
        let f = |[x, y]: [f64; 2]| [x * y, x + y];
        assert_eq!(
            jacobian(f, [2., 3.], [0.125; 2]).unwrap(),
            [[3., 2.], [1., 1.]]
        );
        assert_eq!(
            directional(f, [2., 3.], [1., -1.], 0.125).unwrap(),
            [1., 0.]
        );
    }

    #[test]
    fn directional_uses_actual_displacements_and_validates_direction() {
        // Near a binade boundary (x = 1.0), +1.5e-16 and -1.5e-16 round to
        // different spacings (2^-52 vs 2^-53).
        assert_eq!(
            directional(|[x]| [x], [1.0], [1.0], 1.5e-16).unwrap(),
            [1.0]
        );
        assert_eq!(
            directional(|[x]| [x], [1.0], [-2.0], 1.5e-16).unwrap(),
            [-2.0]
        );
        // Three-point weighting eliminates first-order bias on quadratics with
        // asymmetric representable displacements.
        assert_eq!(
            directional(|[x]| [1e16 * (x - 1.0).powi(2)], [1.0], [1.0], 1.5e-16).unwrap(),
            [0.0]
        );
        // Multi-component binade boundary.
        assert_eq!(
            directional(|[x, y]| [x - y, x + y], [1.0, 1.0], [1.0, -1.0], 1.5e-16).unwrap(),
            [2.0, 0.0]
        );
        // Large direction magnitudes must not overflow norm_sq.
        assert_eq!(
            directional(|[x, y]| [x - y], [0.0, 0.0], [1e200, -1e200], 1e-200).unwrap(),
            [2e200]
        );
        // Non-finite directions are rejected as Step errors even if x is non-finite.
        assert_eq!(
            directional(|[x]| [x], [f64::NAN], [f64::NAN], 0.1),
            Err(Error::Step)
        );
        assert_eq!(
            directional(|[x]| [x], [1.0], [f64::INFINITY], 0.1),
            Err(Error::Step)
        );
        assert_eq!(
            directional(|[x]| [x], [f64::NAN], [1.0], 0.1),
            Err(Error::Range)
        );
    }
}

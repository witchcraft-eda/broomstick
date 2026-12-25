//! $C^2$ cubic spline tangent computation via $O(n)$ tridiagonal solves.

use alloc::vec;
use alloc::vec::Vec;

use super::{Error, secant};

/// Endpoint condition for a $C^2$ cubic spline.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SplineBoundary {
    /// Natural spline: zero second derivative at both endpoints (`S''(x_0) = S''(x_{n-1}) = 0`).
    Natural,
    /// Not-a-knot spline: continuous third derivative across the first and last
    /// interior knots. Reproduces all cubic polynomials exactly for `n >= 4`,
    /// all quadratics for `n == 3`, and linear functions for `n == 2`.
    NotAKnot,
    /// Clamped spline: prescribed first derivatives `(left, right)` at the endpoints.
    Clamped(f64, f64),
}

/// Solve a tridiagonal system `a[i]*x[i-1] + b[i]*x[i] + c[i]*x[i+1] = rhs[i]`
/// in $O(n)$ using the Thomas algorithm. Returns `Err(Error::NonFinite)` if any
/// pivot vanishes or produces a non-finite value.
fn solve_tridiagonal(a: &[f64], b: &[f64], c: &[f64], rhs: &[f64]) -> Result<Vec<f64>, Error> {
    let n = b.len();
    let mut c_prime = vec![0.0; n];
    let mut d_prime = vec![0.0; n];

    let denom0 = b[0];

    if denom0 == 0.0 || !denom0.is_finite() {
        return Err(Error::NonFinite);
    }

    c_prime[0] = c[0] / denom0;
    d_prime[0] = rhs[0] / denom0;

    for i in 1..n {
        let denom = b[i] - a[i] * c_prime[i - 1];

        if denom == 0.0 || !denom.is_finite() {
            return Err(Error::NonFinite);
        }

        c_prime[i] = if i + 1 < n { c[i] / denom } else { 0.0 };
        d_prime[i] = (rhs[i] - a[i] * d_prime[i - 1]) / denom;
    }

    let mut x = vec![0.0; n];
    x[n - 1] = d_prime[n - 1];

    for i in (0..n - 1).rev() {
        x[i] = d_prime[i] - c_prime[i] * x[i + 1];
    }

    if x.iter().any(|v| !v.is_finite()) {
        return Err(Error::NonFinite);
    }

    Ok(x)
}

/// Solve a periodic $C^2$ cubic spline over `n` knots (`y[0] == y[n - 1]`)
/// using Sherman–Morrison over a strictly diagonally dominant tridiagonal core.
fn solve_periodic(h: &[f64], d: &[f64]) -> Result<Vec<f64>, Error> {
    let m = h.len(); // number of unique periodic knots = n - 1

    if m == 1 {
        return Ok(vec![0.0, 0.0]);
    }

    if m == 2 {
        let slope = (h[0] * d[1] + h[1] * d[0]) / (h[0] + h[1]);

        if !slope.is_finite() {
            return Err(Error::NonFinite);
        }

        return Ok(vec![slope, slope, slope]);
    }

    let mut a = vec![0.0; m];
    let mut b = vec![0.0; m];
    let mut c = vec![0.0; m];
    let mut rhs = vec![0.0; m];

    for i in 0..m {
        let prev = if i == 0 { m - 1 } else { i - 1 };

        a[i] = h[i];
        b[i] = 2.0 * (h[prev] + h[i]);
        c[i] = h[prev];
        rhs[i] = 3.0 * (h[i] * d[prev] + h[prev] * d[i]);
    }

    // Corner entries coupling row 0 to column m-1 (alpha) and row m-1 to column 0 (beta).
    let alpha = a[0];
    let beta = c[m - 1];
    a[0] = 0.0;
    c[m - 1] = 0.0;

    // Choose gamma = -b[0] / 2 so modified diagonals stay strictly diagonally dominant.
    let gamma = -0.5 * b[0];
    b[0] -= gamma;
    b[m - 1] -= alpha * beta / gamma;

    let mut u = vec![0.0; m];
    u[0] = gamma;
    u[m - 1] = beta;

    let y = solve_tridiagonal(&a, &b, &c, &rhs)?;
    let z = solve_tridiagonal(&a, &b, &c, &u)?;

    let v_dot_y = y[0] + (alpha / gamma) * y[m - 1];
    let v_dot_z = z[0] + (alpha / gamma) * z[m - 1];
    let factor = v_dot_y / (1.0 + v_dot_z);

    if !factor.is_finite() {
        return Err(Error::NonFinite);
    }

    let mut slopes = Vec::with_capacity(m + 1);

    for i in 0..m {
        let s = y[i] - factor * z[i];

        if !s.is_finite() {
            return Err(Error::NonFinite);
        }

        slopes.push(s);
    }

    slopes.push(slopes[0]);

    Ok(slopes)
}

/// Compute $C^2$ cubic spline knot tangents for `n >= 2` knots.
pub(super) fn spline_slopes(
    n: usize,
    x: impl Fn(usize) -> f64,
    y: impl Fn(usize) -> f64,
    boundary: SplineBoundary,
    periodic: bool,
) -> Result<Vec<f64>, Error> {
    if let SplineBoundary::Clamped(left, right) = boundary
        && (!left.is_finite() || !right.is_finite())
    {
        return Err(Error::NonFinite);
    }

    let mut h = Vec::with_capacity(n - 1);
    let mut d = Vec::with_capacity(n - 1);

    for i in 0..n - 1 {
        let hi = x(i + 1) - x(i);
        let di = secant(y(i), y(i + 1), hi);

        if !hi.is_finite() || !di.is_finite() {
            return Err(Error::NonFinite);
        }

        h.push(hi);
        d.push(di);
    }

    if periodic {
        return solve_periodic(&h, &d);
    }

    if n == 2 {
        return match boundary {
            SplineBoundary::Natural | SplineBoundary::NotAKnot => Ok(vec![d[0], d[0]]),
            SplineBoundary::Clamped(left, right) => Ok(vec![left, right]),
        };
    }

    if n == 3 && matches!(boundary, SplineBoundary::NotAKnot) {
        // Unique quadratic through 3 points has constant second derivative (zero third derivative).
        let denom = h[0] + h[1];
        let m1 = (h[1] * d[0] + h[0] * d[1]) / denom;
        let m0 = 2.0 * d[0] - m1;
        let m2 = 2.0 * d[1] - m1;
        let slopes = vec![m0, m1, m2];

        if slopes.iter().any(|m| !m.is_finite()) {
            return Err(Error::NonFinite);
        }

        return Ok(slopes);
    }

    let mut a = vec![0.0; n];
    let mut b = vec![0.0; n];
    let mut c = vec![0.0; n];
    let mut rhs = vec![0.0; n];

    // Interior C^2 continuity equations:
    // h[i]*m[i-1] + 2*(h[i-1] + h[i])*m[i] + h[i-1]*m[i+1] = 3*(h[i]*d[i-1] + h[i-1]*d[i])
    for i in 1..n - 1 {
        a[i] = h[i];
        b[i] = 2.0 * (h[i - 1] + h[i]);
        c[i] = h[i - 1];
        rhs[i] = 3.0 * (h[i] * d[i - 1] + h[i - 1] * d[i]);
    }

    match boundary {
        SplineBoundary::Natural => {
            b[0] = 2.0;
            c[0] = 1.0;
            rhs[0] = 3.0 * d[0];

            a[n - 1] = 1.0;
            b[n - 1] = 2.0;
            rhs[n - 1] = 3.0 * d[n - 2];
        }
        SplineBoundary::Clamped(left, right) => {
            b[0] = 1.0;
            c[0] = 0.0;
            rhs[0] = left;

            a[n - 1] = 0.0;
            b[n - 1] = 1.0;
            rhs[n - 1] = right;
        }
        SplineBoundary::NotAKnot => {
            // S_0''' = S_1''' combined with row 1 eliminates m_2 while preserving tridiagonality:
            // h[1]*m[0] + (h[0]+h[1])*m[1] = (h[1]*(3*h[0] + 2*h[1])*d[0] + h[0]^2*d[1]) / (h[0]+h[1])
            let s0 = h[0] + h[1];
            b[0] = h[1];
            c[0] = s0;
            rhs[0] = (h[1] * (3.0 * h[0] + 2.0 * h[1]) * d[0] + h[0] * h[0] * d[1]) / s0;

            let j = n - 2;
            let sj = h[j - 1] + h[j];
            a[n - 1] = sj;
            b[n - 1] = h[j - 1];
            rhs[n - 1] =
                (h[j] * h[j] * d[j - 1] + h[j - 1] * (2.0 * h[j - 1] + 3.0 * h[j]) * d[j]) / sj;
        }
    }

    solve_tridiagonal(&a, &b, &c, &rhs)
}

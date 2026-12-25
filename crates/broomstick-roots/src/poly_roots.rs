//! Complex polynomial root finding via the Aberth–Ehrlich method with
//! automatic root-radius scaling and Laguerre deflation fallback.
//!
//! Polynomial slices use **ascending power order** `[c0, c1, ..., cn]`,
//! representing $p(z) = c_0 + c_1 z + \dots + c_n z^n$, matching
//! `broomstick_core::poly`.

use alloc::vec;
use alloc::vec::Vec;

use broomstick_complex::Complex64;
use broomstick_core::scaled::scale_pow2;
use broomstick_core::{Arithmetic, DoubleDouble, Elementary, Float, Magnitude, Zero};

/// Failure modes for [`poly_roots`] and [`poly_roots_complex`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum PolyRootsError {
    /// A polynomial coefficient was `NaN` or infinite.
    #[error("polynomial coefficients must all be finite")]
    NonFinite,
    /// Iteration failed to converge for all roots within the iteration budget.
    #[error("polynomial root solver did not converge after {iterations} iterations")]
    NoConvergence {
        /// Number of Aberth–Ehrlich / Laguerre iterations attempted.
        iterations: usize,
    },
}

/// Evaluate `p(z)` and `p'(z)` plus the running Adams/Bini backward-error bound `B(|z|)`.
///
/// For `|z| > 1`, evaluates the reversed polynomial `q(u) = u^n p(1/u)` at `u = 1/z`
/// so high-degree Horner evaluation cannot overflow.
/// Returns `(newton_step, backward_converged)`.
fn eval_newton_step(coeffs: &[Complex64], z: Complex64) -> (Complex64, bool) {
    let n = coeffs.len() - 1;
    let abs_z = z.abs();

    if abs_z <= 1.0 {
        let mut p = coeffs[n];
        let mut dp = Complex64::ZERO;
        let mut err = p.abs() * 0.5;

        for &c in coeffs[..n].iter().rev() {
            dp = dp * z + p;
            p = p * z + c;
            err = err * abs_z + p.abs();
        }

        let converged = p.abs() <= 2.0 * f64::EPSILON * (2.0 * err - p.abs()).max(0.0);

        if converged || p.is_zero() {
            return (Complex64::ZERO, true);
        }

        if dp.is_zero() {
            return (Complex64::new(1.0, 0.0), false);
        }

        (p / dp, false)
    } else {
        let u = Complex64::ONE / z;
        let abs_u = u.abs();
        let mut q = coeffs[0];
        let mut dq = Complex64::ZERO;
        let mut err = q.abs() * 0.5;

        for &c in &coeffs[1..] {
            dq = dq * u + q;
            q = q * u + c;
            err = err * abs_u + q.abs();
        }

        let converged = q.abs() <= 2.0 * f64::EPSILON * (2.0 * err - q.abs()).max(0.0);

        if converged || q.is_zero() {
            return (Complex64::ZERO, true);
        }

        // p(z) / p'(z) = q(u) / (u * (n * q(u) - u * q'(u)))
        let denom = u * (q.scale(n as f64) - u * dq);

        if denom.is_zero() {
            return (Complex64::new(1.0, 0.0), false);
        }

        (q / denom, false)
    }
}

/// Evaluate `p(z)`, `p'(z)`, `p''(z)`, and backward-error convergence for Laguerre fallback.
fn eval_laguerre(coeffs: &[Complex64], z: Complex64) -> (Complex64, Complex64, Complex64, bool) {
    let n = coeffs.len() - 1;
    let abs_z = z.abs();
    let mut p = coeffs[n];
    let mut dp = Complex64::ZERO;
    let mut d2p = Complex64::ZERO;
    let mut bound = p.abs();

    for &c in coeffs[..n].iter().rev() {
        d2p = d2p * z + dp;
        dp = dp * z + p;
        p = p * z + c;
        bound = bound * abs_z + c.abs();
    }

    d2p = d2p.scale(2.0);

    let converged = p.abs() <= 16.0 * f64::EPSILON * (2.0 * n as f64 + 1.0) * bound;

    (p, dp, d2p, converged)
}

/// Refine a single root via Laguerre's method (robust for clustered and multiple roots).
fn laguerre_root(coeffs: &[Complex64], mut z: Complex64) -> Option<Complex64> {
    const MAX_ITERS: usize = 200;
    const FRACS: [f64; 8] = [0.5, 0.25, 0.75, 0.13, 0.38, 0.62, 0.88, 1.0];

    let n = (coeffs.len() - 1) as f64;
    let n_minus_1 = n - 1.0;

    for iter in 1..=MAX_ITERS {
        let (p, dp, d2p, converged) = eval_laguerre(coeffs, z);

        if converged || p.is_zero() {
            return Some(z);
        }

        let g = dp / p;
        let g2 = g * g;
        let h = g2 - d2p / p;
        let disc = (h.scale(n) - g2).scale(n_minus_1).sqrt();
        let gp = g + disc;
        let gm = g - disc;
        let denom = if gp.abs_sq() >= gm.abs_sq() { gp } else { gm };

        let step = if denom.is_zero() || !denom.is_finite() {
            let (s, c) = Elementary::sin_cos(iter as f64);
            Complex64::new(c, s).scale(z.abs().max(1.0))
        } else {
            Complex64::new(n, 0.0) / denom
        };

        let next = if iter % 10 == 0 {
            let frac = FRACS[(iter / 10) % FRACS.len()];
            z - step.scale(frac)
        } else {
            z - step
        };

        if !next.is_finite() {
            let (s, c) = Elementary::sin_cos(iter as f64 * 1.7);
            z = Complex64::new(c, s);
            continue;
        }

        if (next - z).abs() <= 4.0 * f64::EPSILON * z.abs().max(1.0) {
            return Some(next);
        }

        z = next;
    }

    None
}

/// Deflate `coeffs` by `(z - root)` using synthetic division (ascending order).
fn deflate(coeffs: &[Complex64], root: Complex64) -> Vec<Complex64> {
    let n = coeffs.len() - 1;
    let mut out = vec![Complex64::ZERO; n];
    let mut rem = coeffs[n];

    for k in (0..n).rev() {
        out[k] = rem;
        rem = rem * root + coeffs[k];
    }

    out
}

/// Solve quadratic `c0 + c1*z + c2*z^2 = 0` directly without overflow or cancellation.
fn solve_quadratic(c0: Complex64, c1: Complex64, c2: Complex64) -> (Complex64, Complex64) {
    let b = c1 / c2;
    let c = c0 / c2;
    let half_b = b.scale(0.5);
    let disc = (half_b * half_b - c).sqrt();

    // Pick the sign that avoids cancellation in -b/2 ± sqrt(disc).
    let dot_sign = half_b.re * disc.re + half_b.im * disc.im;
    let q = if dot_sign >= 0.0 {
        -(half_b + disc)
    } else {
        disc - half_b
    };

    if q.is_zero() {
        (Complex64::ZERO, Complex64::ZERO)
    } else {
        (q, c / q)
    }
}

/// Find all complex roots of a complex-coefficient polynomial
/// $p(z) = c_0 + c_1 z + \dots + c_n z^n$ (ascending power order `[c0, c1, ..., cn]`).
///
/// Uses the cubic-convergent Aberth–Ehrlich simultaneous iteration with automatic
/// geometric root-radius scaling, overflow-safe reverse Horner evaluation, and
/// Laguerre deflation fallback for clustered or high-multiplicity roots.
///
/// Trailing zero leading coefficients are stripped; constant or empty polynomials
/// return an empty `Vec`. Returned roots are sorted lexicographically by
/// `(re, im)`.
///
/// # Errors
///
/// Returns [`PolyRootsError::NonFinite`] if any coefficient is `NaN` or infinite,
/// or [`PolyRootsError::NoConvergence`] if the iteration budget is exhausted.
pub fn poly_roots_complex(coeffs: &[Complex64]) -> Result<Vec<Complex64>, PolyRootsError> {
    const MAX_ABERTH_ITERS: usize = 300;

    if coeffs.iter().any(|c| !c.is_finite()) {
        return Err(PolyRootsError::NonFinite);
    }

    // Strip trailing zero high-degree coefficients.
    let mut end = coeffs.len();

    while end > 0 && coeffs[end - 1].is_zero() {
        end -= 1;
    }

    if end <= 1 {
        return Ok(Vec::new());
    }

    // Strip leading zero constant coefficients (exact roots at z = 0).
    let mut start = 0usize;

    while start < end && coeffs[start].is_zero() {
        start += 1;
    }

    let mut roots = vec![Complex64::ZERO; start];
    let trimmed = &coeffs[start..end];
    let n = trimmed.len() - 1;

    if n == 0 {
        return Ok(roots);
    }

    if n == 1 {
        roots.push(-trimmed[0] / trimmed[1]);
        sort_roots(&mut roots);
        return Ok(roots);
    }

    if n == 2 {
        let (r1, r2) = solve_quadratic(trimmed[0], trimmed[1], trimmed[2]);
        roots.push(r1);
        roots.push(r2);
        sort_roots(&mut roots);
        return Ok(roots);
    }

    // Normalize monic: p(z) = a_0 + a_1 z + ... + z^n.
    let lead = trimmed[n];
    let mut monic: Vec<Complex64> = trimmed.iter().map(|&c| c / lead).collect();
    monic[n] = Complex64::ONE;

    if monic.iter().any(|c| !c.is_finite()) {
        return Err(PolyRootsError::NonFinite);
    }

    // Power-of-two geometric root-radius scaling z = 2^scale_exp * w keeps
    // |b_0| ≈ |b_n| = 1 while introducing ZERO rounding error into any coefficient.
    let c0_mag = monic[0].abs();
    let max_step = (400 / (n as i32).max(1)).max(1);
    let scale_exp = if c0_mag > 0.0 && c0_mag.is_finite() {
        (Float::round(Elementary::log2(c0_mag) / (n as f64)) as i32).clamp(-max_step, max_step)
    } else {
        0
    };

    let mut scaled = Vec::with_capacity(n + 1);

    for (k, &c) in monic.iter().enumerate() {
        let shift = (k as i32 - n as i32) * scale_exp;
        let factor = scale_pow2(1.0, shift);

        scaled.push(c.scale(factor));
    }

    scaled[n] = Complex64::ONE;

    // Centroid + Fujiwara-style initial radius with asymmetric phase offset.
    let center = -scaled[n - 1].scale(1.0 / (n as f64));
    let mut radius = 0.0_f64;

    for (k, c) in scaled[..n].iter().enumerate() {
        let mag = c.abs();

        if mag > 0.0 {
            let r = Elementary::powf(mag, 1.0 / ((n - k) as f64));

            if r > radius {
                radius = r;
            }
        }
    }

    let radius = (2.0 * radius).max(1.0);
    let mut z: Vec<Complex64> = (0..n)
        .map(|k| {
            let angle = (core::f64::consts::TAU * (k as f64) + 0.123_456) / (n as f64);
            let (s, c) = Elementary::sin_cos(angle);

            center + Complex64::new(c, s).scale(radius)
        })
        .collect();

    let mut converged = vec![false; n];

    for _iter in 0..MAX_ABERTH_ITERS {
        let mut all_done = true;

        for k in 0..n {
            if converged[k] {
                continue;
            }

            let (w, ok) = eval_newton_step(&scaled, z[k]);

            if ok {
                converged[k] = true;
                continue;
            }

            let mut sum = Complex64::ZERO;

            for (j, &zj) in z.iter().enumerate() {
                if j != k {
                    let diff = z[k] - zj;

                    if !diff.is_zero() {
                        sum += Complex64::ONE / diff;
                    }
                }
            }

            let denom = Complex64::ONE - w * sum;
            let step = if denom.is_zero() || !denom.is_finite() {
                w
            } else {
                w / denom
            };

            if step.is_finite() {
                z[k] -= step;

                if step.abs() <= 4.0 * f64::EPSILON * z[k].abs().max(1.0) {
                    converged[k] = true;
                } else {
                    all_done = false;
                }
            } else {
                all_done = false;
            }
        }

        if all_done {
            break;
        }
    }

    // Fallback to deflated Laguerre for any unconverged clustered/multiple roots.
    if converged.iter().any(|&ok| !ok) {
        let mut work = scaled.clone();
        let mut found = Vec::with_capacity(n);

        for k in 0..n {
            if converged[k] && work.len() > 2 {
                found.push(z[k]);
                work = deflate(&work, z[k]);
            }
        }

        while work.len() > 3 {
            let guess = z
                .iter()
                .zip(&converged)
                .find(|&(_, &ok)| !ok)
                .map_or(Complex64::new(0.1, 0.2), |(&val, _)| val);

            let Some(r) = laguerre_root(&work, guess) else {
                return Err(PolyRootsError::NoConvergence {
                    iterations: MAX_ABERTH_ITERS,
                });
            };

            // Polish against the original scaled polynomial when possible.
            let polished = laguerre_root(&scaled, r).unwrap_or(r);

            found.push(polished);
            work = deflate(&work, r);
        }

        if work.len() == 3 {
            let (r1, r2) = solve_quadratic(work[0], work[1], work[2]);
            found.push(r1);
            found.push(r2);
        } else if work.len() == 2 {
            found.push(-work[0] / work[1]);
        }

        z = found;
    }

    let scale = scale_pow2(1.0, scale_exp);

    for r in z {
        if !r.is_finite() {
            return Err(PolyRootsError::NoConvergence {
                iterations: MAX_ABERTH_ITERS,
            });
        }

        let unscaled = r.scale(scale);
        roots.push(polish_root_dd(trimmed, unscaled));
    }

    sort_roots(&mut roots);

    Ok(roots)
}

/// Find all complex roots of a real-coefficient polynomial
/// $p(z) = c_0 + c_1 z + \dots + c_n z^n$ (ascending power order `[c0, c1, ..., cn]`).
///
/// Wraps [`poly_roots_complex`] for real slices. Trailing zero leading
/// coefficients are stripped and exact roots at zero are preserved.
///
/// # Errors
///
/// Returns [`PolyRootsError::NonFinite`] if any coefficient is `NaN` or infinite,
/// or [`PolyRootsError::NoConvergence`] if the iteration budget is exhausted.
pub fn poly_roots(coeffs: &[f64]) -> Result<Vec<Complex64>, PolyRootsError> {
    let complex: Vec<Complex64> = coeffs.iter().map(|&c| Complex64::new(c, 0.0)).collect();

    poly_roots_complex(&complex)
}

/// Evaluate `p(z)` and `p'(z)` in double-double complex arithmetic (~106 bits)
/// so final Newton polishing removes ordinary `f64` Horner rounding error on
/// ill-conditioned polynomials such as Wilkinson's `W_n`.
fn eval_dd_complex(
    coeffs: &[Complex64],
    z: Complex64,
) -> ((DoubleDouble, DoubleDouble), (DoubleDouble, DoubleDouble)) {
    let zr = DoubleDouble::from(z.re);
    let zi = DoubleDouble::from(z.im);
    let n = coeffs.len() - 1;
    let mut pr = DoubleDouble::from(coeffs[n].re);
    let mut pi = DoubleDouble::from(coeffs[n].im);
    let mut dpr = DoubleDouble::ZERO;
    let mut dpi = DoubleDouble::ZERO;

    for &c in coeffs[..n].iter().rev() {
        let next_dpr = dpr * zr - dpi * zi + pr;
        let next_dpi = dpr * zi + dpi * zr + pi;
        let next_pr = pr * zr - pi * zi + DoubleDouble::from(c.re);
        let next_pi = pr * zi + pi * zr + DoubleDouble::from(c.im);

        dpr = next_dpr;
        dpi = next_dpi;
        pr = next_pr;
        pi = next_pi;
    }

    ((pr, pi), (dpr, dpi))
}

fn polish_root_dd(coeffs: &[Complex64], mut z: Complex64) -> Complex64 {
    let (mut p_dd, mut dp_dd) = eval_dd_complex(coeffs, z);
    let mut best_mag = Complex64::new(p_dd.0.rounded(), p_dd.1.rounded()).abs();

    if !best_mag.is_finite() || best_mag == 0.0 {
        return z;
    }

    for _ in 0..4 {
        let p = Complex64::new(p_dd.0.rounded(), p_dd.1.rounded());
        let dp = Complex64::new(dp_dd.0.rounded(), dp_dd.1.rounded());

        if dp.is_zero() || !dp.is_finite() {
            break;
        }

        let step = p / dp;

        if !step.is_finite() || step.is_zero() {
            break;
        }

        let next = z - step;

        if !next.is_finite() {
            break;
        }

        let (next_p_dd, next_dp_dd) = eval_dd_complex(coeffs, next);
        let next_mag = Complex64::new(next_p_dd.0.rounded(), next_p_dd.1.rounded()).abs();

        if next_mag < best_mag {
            z = next;
            p_dd = next_p_dd;
            dp_dd = next_dp_dd;
            best_mag = next_mag;

            if step.abs() <= 0.5 * f64::EPSILON * z.abs().max(1.0) {
                break;
            }
        } else {
            break;
        }
    }

    z
}

fn sort_roots(roots: &mut [Complex64]) {
    roots.sort_by(|a, b| a.re.total_cmp(&b.re).then_with(|| a.im.total_cmp(&b.im)));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn eval_poly(coeffs: &[f64], z: Complex64) -> Complex64 {
        let mut acc = Complex64::ZERO;

        for &c in coeffs.iter().rev() {
            acc = acc * z + Complex64::new(c, 0.0);
        }

        acc
    }

    #[test]
    fn poly_roots_handles_trivial_zero_complex_and_roots_of_unity() {
        assert_eq!(poly_roots(&[]).unwrap(), Vec::new());
        assert_eq!(poly_roots(&[5.0]).unwrap(), Vec::new());
        assert_eq!(poly_roots(&[0.0, 0.0, 0.0]).unwrap(), Vec::new());
        assert!(matches!(
            poly_roots(&[1.0, f64::NAN]),
            Err(PolyRootsError::NonFinite)
        ));

        // z^2 * (z - 3) = -3z^2 + z^3 -> roots 0, 0, 3.
        let r = poly_roots(&[0.0, 0.0, -3.0, 1.0]).unwrap();

        assert_eq!(r.len(), 3);
        assert_eq!(r[0], Complex64::ZERO);
        assert_eq!(r[1], Complex64::ZERO);
        assert!((r[2] - Complex64::new(3.0, 0.0)).abs() <= 1e-14);

        // 8th roots of unity: z^8 - 1 = 0.
        let unity = [-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        let u_roots = poly_roots(&unity).unwrap();

        assert_eq!(u_roots.len(), 8);

        for r in &u_roots {
            assert!(
                eval_poly(&unity, *r).abs() <= 1e-13,
                "residual too large for root {r:?}"
            );
        }

        // Complex-coefficient polynomial (z - (1 + 2i))(z - (-3 + i)) = (-5 - 5i) + (2 - 3i)z + z^2.
        let c_poly = [
            Complex64::new(-5.0, -5.0),
            Complex64::new(2.0, -3.0),
            Complex64::ONE,
        ];
        let cr = poly_roots_complex(&c_poly).unwrap();

        assert_eq!(cr.len(), 2);
        assert!((cr[0] - Complex64::new(-3.0, 1.0)).abs() <= 1e-14);
        assert!((cr[1] - Complex64::new(1.0, 2.0)).abs() <= 1e-14);
    }

    #[test]
    fn poly_roots_handles_multiple_clustered_and_high_degree_polynomials() {
        // Quadruple root (z - 2)^4 = 16 - 32z + 24z^2 - 8z^3 + z^4.
        let mult = [16.0, -32.0, 24.0, -8.0, 1.0];
        let m_roots = poly_roots(&mult).unwrap();

        assert_eq!(m_roots.len(), 4);

        for r in &m_roots {
            assert!(
                (r.re - 2.0).abs() <= 2e-3 && r.im.abs() <= 2e-3,
                "r = {r:?}"
            );
            assert!(eval_poly(&mult, *r).abs() <= 1e-12);
        }

        // Wilkinson W_12(x) = prod_{k=1}^{12} (x - k) (all coefficients exact in f64).
        let mut w12 = vec![1.0_f64];

        for k in 1..=12 {
            let kf = f64::from(k);
            let mut next = vec![0.0_f64; w12.len() + 1];

            for (i, &c) in w12.iter().enumerate() {
                next[i] -= c * kf;
                next[i + 1] += c;
            }

            w12 = next;
        }

        let w_roots = poly_roots(&w12).unwrap();

        assert_eq!(w_roots.len(), 12);

        for (k, r) in (1..=12).zip(&w_roots) {
            let expected = Complex64::new(f64::from(k), 0.0);

            assert!((*r - expected).abs() <= 1e-7, "W_12 root {k}: got {r:?}");
        }
    }
}

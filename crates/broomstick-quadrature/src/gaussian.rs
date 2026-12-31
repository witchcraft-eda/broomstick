//! Arbitrary-order weighted Gaussian quadrature via the **Golub–Welsch**
//! symmetric tridiagonal Jacobi eigenvalue algorithm (implicit QL with
//! Wilkinson shift).
//!
//! Supports arbitrary-order **Gauss–Legendre**, **Gauss–Hermite** (physicist's
//! and probabilist's), generalized **Gauss–Laguerre**, and **Gauss–Jacobi**
//! rules, exact to machine precision (`<= 1e-13`) for polynomials of degree
//! up to $2n - 1$.

use alloc::vec;
use alloc::vec::Vec;

use broomstick_core::special::lgamma;
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};
use broomstick_sum::{Neumaier, SumAlgorithm};

use crate::Error;

/// Weighted $n$-point Gaussian quadrature rule storing sorted abscissas
/// `nodes` and positive `weights`.
#[derive(Clone, Debug, PartialEq)]
pub struct GaussianRule {
    nodes: Vec<f64>,
    weights: Vec<f64>,
}

impl GaussianRule {
    pub(crate) fn from_raw(nodes: Vec<f64>, weights: Vec<f64>) -> Self {
        Self { nodes, weights }
    }

    /// Sorted quadrature abscissas $x_0 < x_1 < \dots < x_{n-1}$.
    #[inline]
    #[must_use]
    pub fn nodes(&self) -> &[f64] {
        &self.nodes
    }

    /// Corresponding positive quadrature weights $w_0, \dots, w_{n-1}$.
    #[inline]
    #[must_use]
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// Number of quadrature nodes $n$.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Whether the rule contains zero nodes.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Evaluate the weighted quadrature sum $\sum_{i=0}^{n-1} w_i f(x_i)$ using
    /// compensated summation.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonFinite`] if any function evaluation is non-finite, or
    /// [`Error::Overflow`] if the accumulated sum overflows `f64`.
    pub fn integrate(&self, mut f: impl FnMut(f64) -> f64) -> Result<f64, Error> {
        let mut sum = Neumaier::start::<f64>();

        for (&x, &w) in self.nodes.iter().zip(&self.weights) {
            let fx = f(x);

            if !fx.is_finite() {
                return Err(Error::NonFinite);
            }

            let term = w * fx;

            if !term.is_finite() {
                return Err(Error::Overflow);
            }

            Neumaier::add(&mut sum, term);
        }

        let total = Neumaier::total(sum);

        if total.is_finite() {
            Ok(total)
        } else {
            Err(Error::Overflow)
        }
    }
}

/// Generate an $n$-point Gaussian quadrature rule from its symmetric
/// tridiagonal Jacobi matrix (diagonal `diag` of length $n$, strictly positive
/// sub/super-diagonal `off_diag` of length $n - 1$) and zero-th weight moment
/// $\mu_0 = \int w(x)\,dx > 0$ using the Golub–Welsch implicit QL algorithm
/// with Wilkinson shift.
///
/// # Errors
///
/// Returns [`Error::InvalidDomain`] if `diag` is empty, `off_diag.len() + 1 != diag.len()`,
/// `mu0 <= 0`, any off-diagonal entry is negative, or the QR iteration fails to
/// converge; returns [`Error::NonFinite`] if any input is non-finite.
pub fn golub_welsch(diag: &[f64], off_diag: &[f64], mu0: f64) -> Result<GaussianRule, Error> {
    const MAX_QL_ITERS: usize = 64;

    let n = diag.len();

    if n == 0 || off_diag.len() + 1 != n || mu0 <= 0.0 {
        return Err(Error::InvalidDomain);
    }

    if !mu0.is_finite()
        || !diag.iter().all(|v| v.is_finite())
        || !off_diag.iter().all(|v| v.is_finite())
    {
        return Err(Error::NonFinite);
    }

    if off_diag.iter().any(|&v| v < 0.0) {
        return Err(Error::InvalidDomain);
    }

    if n == 1 {
        return Ok(GaussianRule {
            nodes: vec![diag[0]],
            weights: vec![mu0],
        });
    }

    let mut d = diag.to_vec();
    let mut e = Vec::with_capacity(n);
    e.extend_from_slice(off_diag);
    e.push(0.0);

    // Track only the first row of the orthogonal eigenvector matrix V (V[0, j]).
    let mut z = vec![0.0_f64; n];
    z[0] = 1.0;

    for l in 0..n {
        let mut iter = 0_usize;

        loop {
            // Find smallest m >= l such that subdiagonal e[m] is negligible.
            let mut m = l;

            while m + 1 < n {
                let scale = d[m].abs() + d[m + 1].abs();

                if e[m].abs() <= f64::EPSILON * scale {
                    break;
                }

                m += 1;
            }

            if m == l {
                break;
            }

            iter += 1;

            if iter > MAX_QL_ITERS {
                return Err(Error::InvalidDomain);
            }

            // Wilkinson shift from the leading 2x2 block of the active submatrix.
            let mut g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            let mut r = g.hypot(1.0);
            g = d[m] - d[l] + e[l] / (g + r.copysign(g));

            let mut s = 1.0_f64;
            let mut c = 1.0_f64;
            let mut p = 0.0_f64;
            let mut deflated = false;

            for i in (l..m).rev() {
                let f = s * e[i];
                let b = c * e[i];
                r = f.hypot(g);
                e[i + 1] = r;

                if r == 0.0 {
                    d[i + 1] -= p;
                    e[m] = 0.0;
                    deflated = true;
                    break;
                }

                s = f / r;
                c = g / r;
                g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;

                let z_ip1 = z[i + 1];
                z[i + 1] = s * z[i] + c * z_ip1;
                z[i] = c * z[i] - s * z_ip1;
            }

            if !deflated {
                d[l] -= p;
                e[l] = g;
                e[m] = 0.0;
            }
        }
    }

    let mut pairs: Vec<(f64, f64)> = d
        .into_iter()
        .zip(z)
        .map(|(node, z0)| (node, mu0 * z0 * z0))
        .collect();

    if !pairs.iter().all(|(x, w)| x.is_finite() && w.is_finite()) {
        return Err(Error::Overflow);
    }

    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut nodes = Vec::with_capacity(n);
    let mut weights = Vec::with_capacity(n);

    for (x, w) in pairs {
        nodes.push(x);
        weights.push(w);
    }

    Ok(GaussianRule { nodes, weights })
}

fn symmetrize(rule: &mut GaussianRule) {
    let n = rule.nodes.len();

    for i in 0..(n / 2) {
        let j = n - 1 - i;
        let x = 0.5 * (rule.nodes[j] - rule.nodes[i]);
        let w = f64::midpoint(rule.weights[i], rule.weights[j]);
        rule.nodes[i] = -x;
        rule.nodes[j] = x;
        rule.weights[i] = w;
        rule.weights[j] = w;
    }

    if n % 2 == 1 {
        rule.nodes[n / 2] = 0.0;
    }
}

/// Arbitrary-order $n$-point **Gauss–Legendre** rule on $[-1, 1]$ with weight
/// $w(x) = 1$, exact for polynomials of degree $\le 2n - 1$.
///
/// # Errors
///
/// Returns [`Error::InvalidDomain`] if `n == 0`.
pub fn gauss_legendre_rule(n: usize) -> Result<GaussianRule, Error> {
    if n == 0 {
        return Err(Error::InvalidDomain);
    }

    let diag = vec![0.0_f64; n];
    let mut off = Vec::with_capacity(n - 1);

    for k in 1..n {
        let kf = k as f64;
        off.push(kf / (4.0 * kf * kf - 1.0).sqrt());
    }

    let mut rule = golub_welsch(&diag, &off, 2.0)?;
    symmetrize(&mut rule);

    Ok(rule)
}

/// Arbitrary-order $n$-point physicist's **Gauss–Hermite** rule on
/// $(-\infty, \infty)$ with weight $w(x) = e^{-x^2}$, exact for polynomials of
/// degree $\le 2n - 1$.
///
/// # Errors
///
/// Returns [`Error::InvalidDomain`] if `n == 0`.
pub fn gauss_hermite_rule(n: usize) -> Result<GaussianRule, Error> {
    if n == 0 {
        return Err(Error::InvalidDomain);
    }

    let diag = vec![0.0_f64; n];
    let mut off = Vec::with_capacity(n - 1);

    for k in 1..n {
        off.push((0.5 * (k as f64)).sqrt());
    }

    let mu0 = core::f64::consts::PI.sqrt();
    let mut rule = golub_welsch(&diag, &off, mu0)?;
    symmetrize(&mut rule);

    Ok(rule)
}

/// Arbitrary-order $n$-point probabilist's **Gauss–Hermite** rule for standard
/// normal expectations $\mathbb{E}[f(Z)] = \frac{1}{\sqrt{2\pi}} \int_{-\infty}^{\infty} f(z) e^{-z^2 / 2}\,dz$,
/// exact for polynomials of degree $\le 2n - 1$.
///
/// # Errors
///
/// Returns [`Error::InvalidDomain`] if `n == 0`.
pub fn gauss_hermite_probabilist_rule(n: usize) -> Result<GaussianRule, Error> {
    let mut rule = gauss_hermite_rule(n)?;
    let inv_sqrt_pi = 1.0 / core::f64::consts::PI.sqrt();

    for x in &mut rule.nodes {
        *x *= core::f64::consts::SQRT_2;
    }

    for w in &mut rule.weights {
        *w *= inv_sqrt_pi;
    }

    Ok(rule)
}

/// Arbitrary-order $n$-point generalized **Gauss–Laguerre** rule on $[0, \infty)$
/// with weight $w(x) = x^\alpha e^{-x}$ ($\alpha > -1$), exact for polynomials
/// of degree $\le 2n - 1$.
///
/// Standard Gauss–Laguerre corresponds to `alpha = 0.0`.
///
/// # Errors
///
/// Returns [`Error::InvalidDomain`] if `n == 0` or `alpha <= -1.0`, or
/// [`Error::NonFinite`] if `alpha` is non-finite.
pub fn gauss_laguerre_rule(n: usize, alpha: f64) -> Result<GaussianRule, Error> {
    if !alpha.is_finite() {
        return Err(Error::NonFinite);
    }

    if n == 0 || alpha <= -1.0 {
        return Err(Error::InvalidDomain);
    }

    let mut diag = Vec::with_capacity(n);
    let mut off = Vec::with_capacity(n - 1);

    for k in 0..n {
        let kf = k as f64;
        diag.push(2.0 * kf + alpha + 1.0);

        if k + 1 < n {
            let m = kf + 1.0;
            off.push((m * (m + alpha)).sqrt());
        }
    }

    let mu0 = lgamma(alpha + 1.0).exp();

    if !mu0.is_finite() {
        return Err(Error::Overflow);
    }

    golub_welsch(&diag, &off, mu0)
}

/// Arbitrary-order $n$-point **Gauss–Jacobi** rule on $[-1, 1]$ with weight
/// $w(x) = (1 - x)^\alpha (1 + x)^\beta$ ($\alpha > -1, \beta > -1$), exact
/// for polynomials of degree $\le 2n - 1$.
///
/// # Errors
///
/// Returns [`Error::InvalidDomain`] if `n == 0`, `alpha <= -1.0`, or
/// `beta <= -1.0`, or [`Error::NonFinite`] if `alpha` or `beta` is non-finite.
pub fn gauss_jacobi_rule(n: usize, alpha: f64, beta: f64) -> Result<GaussianRule, Error> {
    if !alpha.is_finite() || !beta.is_finite() {
        return Err(Error::NonFinite);
    }

    if n == 0 || alpha <= -1.0 || beta <= -1.0 {
        return Err(Error::InvalidDomain);
    }

    let ab = alpha + beta;
    let b2_minus_a2 = beta * beta - alpha * alpha;
    let mut diag = Vec::with_capacity(n);
    let mut off = Vec::with_capacity(n - 1);

    diag.push((beta - alpha) / (ab + 2.0));

    for k in 1..n {
        let two_k_ab = 2.0 * (k as f64) + ab;
        diag.push(b2_minus_a2 / (two_k_ab * (two_k_ab + 2.0)));
    }

    if n >= 2 {
        off.push((2.0 / (ab + 2.0)) * (((alpha + 1.0) * (beta + 1.0)) / (ab + 3.0)).sqrt());

        for m in 2..n {
            let mf = m as f64;
            let two_m_ab = 2.0 * mf + ab;
            let num = mf * (mf + alpha) * (mf + beta) * (mf + ab);
            let den = (two_m_ab - 1.0) * (two_m_ab + 1.0);
            off.push((2.0 / two_m_ab) * (num / den).sqrt());
        }
    }

    let log_mu0 = (ab + 1.0) * core::f64::consts::LN_2 + lgamma(alpha + 1.0) + lgamma(beta + 1.0)
        - lgamma(ab + 2.0);
    let mu0 = log_mu0.exp();

    if !mu0.is_finite() {
        return Err(Error::Overflow);
    }

    let mut rule = golub_welsch(&diag, &off, mu0)?;

    if alpha == beta {
        symmetrize(&mut rule);
    }

    Ok(rule)
}

#[cfg(test)]
mod tests {
    use super::*;
    use broomstick_core::special::tgamma;

    #[test]
    fn golub_welsch_exact_polynomial_moments_degree_2n_minus_1() {
        let n = 12_usize;

        // 1. Gauss-Hermite: ∫ x^(2k) e^{-x^2} dx = Gamma(k + 1/2), odd moments = 0.
        let gh = gauss_hermite_rule(n).unwrap();
        assert_eq!(gh.len(), n);

        for deg in 0..(2 * n) {
            let got = gh.integrate(|x| x.powi(deg as i32)).unwrap();
            let exact = if deg % 2 == 1 {
                0.0
            } else {
                tgamma(0.5 * (deg as f64) + 0.5)
            };

            assert!(
                (got - exact).abs() <= 1e-13 * exact.abs().max(1.0),
                "Gauss-Hermite deg={deg}: got {got}, exact {exact}"
            );
        }

        // 2. Generalized Gauss-Laguerre (alpha = 0.75): ∫_0^inf x^(deg + alpha) e^{-x} dx = Gamma(deg + alpha + 1).
        let alpha_lag = 0.75_f64;
        let gl = gauss_laguerre_rule(n, alpha_lag).unwrap();

        for deg in 0..(2 * n) {
            let got = gl.integrate(|x| x.powi(deg as i32)).unwrap();
            let exact = tgamma((deg as f64) + alpha_lag + 1.0);

            assert!(
                (got - exact).abs() <= 1e-13 * exact.abs().max(1.0),
                "Gauss-Laguerre deg={deg}: got {got}, exact {exact}"
            );
        }

        // 3. Gauss-Jacobi (alpha = 0.5, beta = -0.25): ∫_{-1}^1 (1-x)^a (1+x)^b (1+x)^deg dx.
        let (a, b) = (0.5_f64, -0.25_f64);
        let gj = gauss_jacobi_rule(n, a, b).unwrap();

        for deg in 0..(2 * n) {
            let got = gj.integrate(|x| (1.0 + x).powi(deg as i32)).unwrap();
            let b_eff = b + (deg as f64);
            let exact = ((a + b_eff + 1.0) * core::f64::consts::LN_2
                + lgamma(a + 1.0)
                + lgamma(b_eff + 1.0)
                - lgamma(a + b_eff + 2.0))
            .exp();

            assert!(
                (got - exact).abs() <= 1e-13 * exact.abs().max(1.0),
                "Gauss-Jacobi deg={deg}: got {got}, exact {exact}"
            );
        }

        // 4. Gauss-Chebyshev edge case (alpha = -0.5, beta = -0.5 -> alpha + beta = -1).
        let gc = gauss_jacobi_rule(8, -0.5, -0.5).unwrap();
        let got_cheb = gc.integrate(|x| x.powi(14)).unwrap();
        // ∫_{-1}^1 x^{14} / sqrt(1 - x^2) dx = pi * (13!! / 14!!)
        let exact_cheb = core::f64::consts::PI * (1.0 * 3.0 * 5.0 * 7.0 * 9.0 * 11.0 * 13.0)
            / (2.0 * 4.0 * 6.0 * 8.0 * 10.0 * 12.0 * 14.0);
        assert!((got_cheb - exact_cheb).abs() < 1e-14);
    }
}

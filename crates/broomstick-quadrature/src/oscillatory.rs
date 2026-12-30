//! Highly oscillatory quadrature via **Filon–Clenshaw–Curtis** (linear phase
//! $e^{i\omega x}$) and **Levin Chebyshev collocation** (general nonlinear
//! phase $e^{i\omega g(x)}$).
//!
//! Both methods integrate $\int_a^b f(x) e^{i\omega g(x)}\,dx$ in $O(1)$
//! function evaluations independent of frequency $\omega$, achieving `< 1e-12`
//! accuracy at $\omega = 10^4$ and beyond without resolving individual cycles.

use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Elementary as _, Float as _};

use crate::Error;

/// Solve a strictly diagonally dominant tridiagonal system in-place using the
/// Thomas algorithm:
/// `sub[i] * x[i - 1] + diag[i] * x[i] + sup[i] * x[i + 1] = rhs[i]`.
fn solve_tridiagonal(sub: &[f64], diag: &[f64], sup: &[f64], rhs: &[f64]) -> Vec<f64> {
    let m = diag.len();

    if m == 0 {
        return Vec::new();
    }

    let mut c_prime = vec![0.0_f64; m];
    let mut d_prime = vec![0.0_f64; m];

    let inv0 = 1.0 / diag[0];
    c_prime[0] = sup[0] * inv0;
    d_prime[0] = rhs[0] * inv0;

    for i in 1..m {
        let denom = diag[i] - sub[i] * c_prime[i - 1];
        let inv = 1.0 / denom;
        c_prime[i] = sup[i] * inv;
        d_prime[i] = (rhs[i] - sub[i] * d_prime[i - 1]) * inv;
    }

    let mut x = vec![0.0_f64; m];
    x[m - 1] = d_prime[m - 1];

    for i in (0..(m - 1)).rev() {
        x[i] = d_prime[i] - c_prime[i] * x[i + 1];
    }

    x
}

/// Compute real signed Chebyshev oscillatory moments $\mu_0(\theta), \dots, \mu_n(\theta)$
/// such that:
/// - $\int_{-1}^{1} T_{2m}(t) e^{i\theta t}\,dt = \mu_{2m}(\theta)$ (purely real),
/// - $\int_{-1}^{1} T_{2m+1}(t) e^{i\theta t}\,dt = i \mu_{2m+1}(\theta)$ (purely imaginary).
///
/// Uses the Domínguez–Graham–Smyshlyaev (2011) hybrid forward-recurrence /
/// diagonally-dominant boundary-value tridiagonal solver so all moments are
/// accurate to full double precision across all $\theta \in (-\infty, \infty)$
/// (including $\theta = 0$, transitional $|\theta| \approx n$, and $\theta \gg n$).
pub(crate) fn chebyshev_oscillatory_moments(n: usize, theta: f64) -> Vec<f64> {
    let mut mu = vec![0.0_f64; n + 1];
    let abs_t = theta.abs();

    if abs_t == 0.0 {
        mu[0] = 2.0;

        for k in (2..=n).step_by(2) {
            let kf = k as f64;
            mu[k] = 2.0 / (1.0 - kf * kf);
        }

        return mu;
    }

    let (sin_t, cos_t) = theta.sin_cos();

    // Exact m = 0 moment: 2 * sin(theta) / theta with small-theta Taylor guard.
    mu[0] = if abs_t < 1e-4 {
        let t2 = theta * theta;
        2.0 * (1.0 - t2 / 6.0 + (t2 * t2) / 120.0 - (t2 * t2 * t2) / 5040.0)
    } else {
        2.0 * sin_t / theta
    };

    if n == 0 {
        return mu;
    }

    // Threshold separating stable forward recurrence (k <= |theta|) from
    // strictly diagonally-dominant tridiagonal solve (k > |theta|).
    let k_fwd = if abs_t < 2.0 {
        0_usize
    } else {
        let floor_t = abs_t.floor();
        let cap = if floor_t >= (n as f64) {
            n
        } else {
            (floor_t as usize).min(n)
        };
        cap.max(2).min(n)
    };

    if k_fwd >= 1 {
        mu[1] = if abs_t < 0.05 {
            let t2 = theta * theta;
            2.0 * theta * (1.0 / 3.0 - t2 / 30.0 + (t2 * t2) / 840.0 - (t2 * t2 * t2) / 45360.0)
        } else {
            2.0 * (sin_t - theta * cos_t) / (theta * theta)
        };
    }

    if k_fwd >= 2 {
        mu[2] = (2.0 * sin_t - 4.0 * mu[1]) / theta;

        for k in 2..k_fwd {
            let kf = k as f64;
            let k_minus = kf - 1.0;
            let k_plus = kf + 1.0;
            let denom_sq = kf * kf - 1.0;

            mu[k + 1] = if k % 2 == 0 {
                k_plus * (mu[k - 1] / k_minus + (2.0 / theta) * (mu[k] + 2.0 * cos_t / denom_sq))
            } else {
                k_plus * (mu[k - 1] / k_minus - (2.0 / theta) * (mu[k] + 2.0 * sin_t / denom_sq))
            };
        }
    }

    if k_fwd < n {
        // Solve the strictly diagonally dominant tridiagonal system for
        // k = k_start ..= m_end, padding sufficiently beyond n so the
        // homogeneous boundary truncation error is below 1e-18.
        let k_start = k_fwd + 1;
        let pad = 48_usize;
        let m_end = n + pad;
        let size = m_end - k_start + 1;

        let mut sub = vec![0.0_f64; size];
        let mut diag = vec![1.0_f64; size];
        let mut sup = vec![0.0_f64; size];
        let mut rhs = vec![0.0_f64; size];

        for idx in 0..size {
            let k = k_start + idx;

            if k == 1 {
                // Exact relation: mu_1 + (theta / 4) * mu_2 = sin(theta) / 2.
                diag[idx] = 1.0;
                sup[idx] = 0.25 * theta;
                rhs[idx] = 0.5 * sin_t;
            } else {
                let kf = k as f64;
                let a_low = 0.5 * theta / (kf - 1.0);
                let a_high = 0.5 * theta / (kf + 1.0);
                let denom_sq = kf * kf - 1.0;

                if k % 2 == 0 {
                    sub[idx] = a_low;
                    diag[idx] = 1.0;
                    sup[idx] = -a_high;
                    rhs[idx] = -2.0 * cos_t / denom_sq;
                } else {
                    sub[idx] = -a_low;
                    diag[idx] = 1.0;
                    sup[idx] = a_high;
                    rhs[idx] = -2.0 * sin_t / denom_sq;
                }
            }
        }

        // Incorporate known left boundary `mu[k_fwd]` when `k_start >= 2`.
        if k_start >= 2 {
            rhs[0] -= sub[0] * mu[k_fwd];
            sub[0] = 0.0;
        }

        sup[size - 1] = 0.0;

        let tail = solve_tridiagonal(&sub, &diag, &sup, &rhs);

        mu[k_start..=n].copy_from_slice(&tail[..=(n - k_start)]);
    }

    mu
}

/// Evaluate the oscillatory integral
///
/// $$\int_a^b f(x)\, e^{i \omega x}\,dx = \left(\int_a^b f(x)\cos(\omega x)\,dx,\; \int_a^b f(x)\sin(\omega x)\,dx\right)$$
///
/// using the $(n + 1)$-point **Filon–Clenshaw–Curtis** rule.
///
/// Achieves spectral accuracy in $n$ for smooth $f$ completely independent of
/// frequency $\omega$ (even at $\omega = 10^4$ or $10^8$).
///
/// # Errors
///
/// Returns [`Error::InvalidDomain`] if `n < 2`, [`Error::NonFinite`] if `a`, `b`,
/// `omega`, or any sample $f(x_j)$ is non-finite, or [`Error::Overflow`] if the
/// result overflows `f64`.
pub fn filon_clenshaw_curtis(
    mut f: impl FnMut(f64) -> f64,
    a: f64,
    b: f64,
    omega: f64,
    n: usize,
) -> Result<(f64, f64), Error> {
    if n < 2 {
        return Err(Error::InvalidDomain);
    }

    if !a.is_finite() || !b.is_finite() || !omega.is_finite() {
        return Err(Error::NonFinite);
    }

    if a == b {
        return Ok((0.0, 0.0));
    }

    let c = f64::midpoint(a, b);
    let h = 0.5 * (b - a);
    let theta = omega * h;

    if !c.is_finite() || !h.is_finite() || !theta.is_finite() {
        return Err(Error::Overflow);
    }

    let pi_over_n = core::f64::consts::PI / (n as f64);
    let mut vals = Vec::with_capacity(n + 1);

    for j in 0..=n {
        let t = ((j as f64) * pi_over_n).cos();
        let x = c + h * t;
        let fx = f(x);

        if !fx.is_finite() {
            return Err(Error::NonFinite);
        }

        vals.push(fx);
    }

    // DCT-I Chebyshev expansion coefficients a_k of f(c + h * t).
    let scale = 2.0 / (n as f64);
    let mut coeffs = vec![0.0_f64; n + 1];

    for (k, ak) in coeffs.iter_mut().enumerate() {
        let mut sum = 0.5 * vals[0] + 0.5 * (if k % 2 == 0 { vals[n] } else { -vals[n] });

        for (j, &fj) in vals.iter().enumerate().take(n).skip(1) {
            sum += fj * (((j * k) as f64) * pi_over_n).cos();
        }

        *ak = scale * sum;
    }

    let moments = chebyshev_oscillatory_moments(n, theta);
    let mut re_ref = 0.0_f64;
    let mut im_ref = 0.0_f64;

    for k in 0..=n {
        let w = if k == 0 || k == n { 0.5 } else { 1.0 };
        let term = w * coeffs[k] * moments[k];

        if k % 2 == 0 {
            re_ref += term;
        } else {
            im_ref += term;
        }
    }

    let (sin_wc, cos_wc) = (omega * c).sin_cos();
    let re = h * (re_ref * cos_wc - im_ref * sin_wc);
    let im = h * (re_ref * sin_wc + im_ref * cos_wc);

    if !re.is_finite() || !im.is_finite() {
        return Err(Error::Overflow);
    }

    Ok((re, im))
}

/// Evaluate $\int_a^b f(x) \cos(\omega x)\,dx$ using the $(n + 1)$-point
/// Filon–Clenshaw–Curtis rule.
///
/// # Errors
///
/// Propagates validation and evaluation errors from [`filon_clenshaw_curtis`].
pub fn filon_clenshaw_curtis_cos(
    f: impl FnMut(f64) -> f64,
    a: f64,
    b: f64,
    omega: f64,
    n: usize,
) -> Result<f64, Error> {
    Ok(filon_clenshaw_curtis(f, a, b, omega, n)?.0)
}

/// Evaluate $\int_a^b f(x) \sin(\omega x)\,dx$ using the $(n + 1)$-point
/// Filon–Clenshaw–Curtis rule.
///
/// # Errors
///
/// Propagates validation and evaluation errors from [`filon_clenshaw_curtis`].
pub fn filon_clenshaw_curtis_sin(
    f: impl FnMut(f64) -> f64,
    a: f64,
    b: f64,
    omega: f64,
    n: usize,
) -> Result<f64, Error> {
    Ok(filon_clenshaw_curtis(f, a, b, omega, n)?.1)
}

/// Dense partial-pivoting Gaussian elimination solving `m × m` system `a * x = b`.
fn solve_dense_lu(m: usize, a: &mut [f64], b: &mut [f64]) -> Option<Vec<f64>> {
    for k in 0..m {
        let mut piv_row = k;
        let mut piv_abs = a[k * m + k].abs();

        for i in (k + 1)..m {
            let v = a[i * m + k].abs();

            if v > piv_abs {
                piv_abs = v;
                piv_row = i;
            }
        }

        if !piv_abs.is_finite() || piv_abs <= 1e-15 {
            return None;
        }

        if piv_row != k {
            for j in k..m {
                a.swap(k * m + j, piv_row * m + j);
            }

            b.swap(k, piv_row);
        }

        let piv = a[k * m + k];

        for i in (k + 1)..m {
            let factor = a[i * m + k] / piv;
            a[i * m + k] = 0.0;

            for j in (k + 1)..m {
                a[i * m + j] -= factor * a[k * m + j];
            }

            b[i] -= factor * b[k];
        }
    }

    let mut x = vec![0.0_f64; m];

    for k in (0..m).rev() {
        let mut s = b[k];

        for j in (k + 1)..m {
            s -= a[k * m + j] * x[j];
        }

        let val = s / a[k * m + k];

        if !val.is_finite() {
            return None;
        }

        x[k] = val;
    }

    Some(x)
}

/// Evaluate the general nonlinear-phase oscillatory integral
///
/// $$\int_a^b f(x)\, e^{i \omega g(x)}\,dx$$
///
/// using $(n + 1)$-point **Levin Chebyshev–Lobatto collocation**, returning
/// `(re, im)`.
///
/// Requires a non-vanishing oscillator derivative $g'(x) \neq 0$ on $[a, b]$
/// (no stationary points). Accuracy improves as $\omega$ grows and stays
/// completely independent of the oscillation count. When $\omega = 0$, falls
/// back directly to Clenshaw–Curtis quadrature of $f$.
///
/// # Errors
///
/// Returns [`Error::InvalidDomain`] if `n < 2` or the collocation system is
/// singular (e.g. stationary point $g'(x) = 0$), [`Error::NonFinite`] if any
/// input or callback evaluation is non-finite, or [`Error::Overflow`] if the
/// result overflows `f64`.
pub fn levin_collocation(
    mut f: impl FnMut(f64) -> f64,
    g: impl FnMut(f64) -> f64,
    g_prime: impl FnMut(f64) -> f64,
    a: f64,
    b: f64,
    omega: f64,
    n: usize,
) -> Result<(f64, f64), Error> {
    levin_collocation_complex(|x| (f(x), 0.0), g, g_prime, a, b, omega, n)
}

/// Evaluate the general nonlinear-phase oscillatory integral
/// $\int_a^b (f_r(x) + i f_i(x))\, e^{i \omega g(x)}\,dx$ using $(n + 1)$-point
/// **Levin Chebyshev–Lobatto collocation**, returning `(re, im)`.
///
/// # Errors
///
/// Returns [`Error::InvalidDomain`] if `n < 2` or the collocation system is
/// singular, [`Error::NonFinite`] on non-finite inputs or samples, or
/// [`Error::Overflow`] on non-finite output.
pub fn levin_collocation_complex(
    mut f: impl FnMut(f64) -> (f64, f64),
    mut g: impl FnMut(f64) -> f64,
    mut g_prime: impl FnMut(f64) -> f64,
    a: f64,
    b: f64,
    omega: f64,
    n: usize,
) -> Result<(f64, f64), Error> {
    if n < 2 {
        return Err(Error::InvalidDomain);
    }

    if !a.is_finite() || !b.is_finite() || !omega.is_finite() {
        return Err(Error::NonFinite);
    }

    if a == b {
        return Ok((0.0, 0.0));
    }

    if omega == 0.0 {
        let mut fr_vals = Vec::with_capacity(n + 1);
        let mut fi_vals = Vec::with_capacity(n + 1);
        let c = f64::midpoint(a, b);
        let h = 0.5 * (b - a);
        let pi_over_n = core::f64::consts::PI / (n as f64);

        for j in 0..=n {
            let x = c + h * ((j as f64) * pi_over_n).cos();
            let (fr, fi) = f(x);

            if !fr.is_finite() || !fi.is_finite() {
                return Err(Error::NonFinite);
            }

            fr_vals.push(fr);
            fi_vals.push(fi);
        }

        let moments = chebyshev_oscillatory_moments(n, 0.0);
        let scale = 2.0 / (n as f64);
        let mut re_sum = 0.0_f64;
        let mut im_sum = 0.0_f64;

        for (k, &mk) in moments.iter().enumerate() {
            if k % 2 != 0 {
                continue;
            }

            let w = if k == 0 || k == n { 0.5 } else { 1.0 };
            let mut sr = f64::midpoint(fr_vals[0], fr_vals[n]);
            let mut si = f64::midpoint(fi_vals[0], fi_vals[n]);

            for j in 1..n {
                let cjk = (((j * k) as f64) * pi_over_n).cos();
                sr += fr_vals[j] * cjk;
                si += fi_vals[j] * cjk;
            }

            re_sum += w * scale * sr * mk;
            im_sum += w * scale * si * mk;
        }

        return Ok((h * re_sum, h * im_sum));
    }

    let c = f64::midpoint(a, b);
    let h = 0.5 * (b - a);
    let m = n + 1;
    let dim = 2 * m;
    let pi_over_n = core::f64::consts::PI / (n as f64);

    let mut nodes = Vec::with_capacity(m);

    for j in 0..m {
        nodes.push(((j as f64) * pi_over_n).cos());
    }

    // Build Chebyshev-Lobatto differentiation matrix D (m x m) using the
    // negative-sum diagonal identity for optimal numerical conditioning.
    let mut d_mat = vec![0.0_f64; m * m];

    for j in 0..m {
        let cj = if j == 0 || j == n { 2.0 } else { 1.0 };
        let mut row_sum = 0.0_f64;

        for k in 0..m {
            if j == k {
                continue;
            }

            let ck = if k == 0 || k == n { 2.0 } else { 1.0 };
            let sign = if (j + k) % 2 == 0 { 1.0 } else { -1.0 };
            let val = (cj / ck) * sign / (nodes[j] - nodes[k]);

            d_mat[j * m + k] = val;
            row_sum += val;
        }

        d_mat[j * m + j] = -row_sum;
    }

    // Assemble real 2m x 2m Levin collocation system:
    //   D * u - diag(omega * h * g'(x)) * v = h * f_r(x)
    //   diag(omega * h * g'(x)) * u + D * v = h * f_i(x)
    let mut mat = vec![0.0_f64; dim * dim];
    let mut rhs = vec![0.0_f64; dim];

    for j in 0..m {
        let x = c + h * nodes[j];
        let (fr, fi) = f(x);
        let gp = g_prime(x);

        if !fr.is_finite() || !fi.is_finite() || !gp.is_finite() {
            return Err(Error::NonFinite);
        }

        let wh_gp = omega * h * gp;

        if !wh_gp.is_finite() {
            return Err(Error::Overflow);
        }

        for k in 0..m {
            let djk = d_mat[j * m + k];
            mat[j * dim + k] = djk;
            mat[(m + j) * dim + (m + k)] = djk;
        }

        mat[j * dim + (m + j)] = -wh_gp;
        mat[(m + j) * dim + j] = wh_gp;
        rhs[j] = h * fr;
        rhs[m + j] = h * fi;
    }

    let sol = solve_dense_lu(dim, &mut mat, &mut rhs).ok_or(Error::InvalidDomain)?;

    // Endpoint evaluation: node 0 is t = +1 (x = b), node n is t = -1 (x = a).
    let gb = g(b);
    let ga = g(a);

    if !gb.is_finite() || !ga.is_finite() {
        return Err(Error::NonFinite);
    }

    let (sin_b, cos_b) = (omega * gb).sin_cos();
    let (sin_a, cos_a) = (omega * ga).sin_cos();

    let (ub, vb) = (sol[0], sol[m]);
    let (ua, va) = (sol[n], sol[m + n]);

    let re = (ub * cos_b - vb * sin_b) - (ua * cos_a - va * sin_a);
    let im = (ub * sin_b + vb * cos_b) - (ua * sin_a + va * cos_a);

    if !re.is_finite() || !im.is_finite() {
        return Err(Error::Overflow);
    }

    Ok((re, im))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filon_clenshaw_curtis_exact_at_omega_1e4_and_across_regimes() {
        // Exact integral: ∫_0^1 exp(x) * exp(i * w * x) dx
        //               = (exp(1 + i*w) - 1) / (1 + i*w).
        for &omega in &[0.0_f64, 1e-6, 0.5, 10.0, 31.7, 1e3, 1e4, 1e6] {
            let (re, im) = filon_clenshaw_curtis(f64::exp, 0.0, 1.0, omega, 24).unwrap();

            let e1 = 1.0_f64.exp();
            let (s, c) = omega.sin_cos();
            let num_r = e1 * c - 1.0;
            let num_i = e1 * s;
            let den = 1.0 + omega * omega;
            let exact_r = (num_r + num_i * omega) / den;
            let exact_i = (num_i - num_r * omega) / den;

            let err_r = (re - exact_r).abs();
            let err_i = (im - exact_i).abs();

            assert!(
                err_r < 1e-13 && err_i < 1e-13,
                "omega={omega}: got ({re}, {im}), exact ({exact_r}, {exact_i}), err=({err_r:e}, {err_i:e})"
            );
        }
    }

    #[test]
    fn levin_collocation_nonlinear_phase_at_omega_1e4() {
        // Exact integral with nonlinear phase g(x) = x^2 + x, g'(x) = 2x + 1:
        // Take f(x) = g'(x) * (1 + x) -> integrate by parts:
        // ∫_0^1 (1 + x) g'(x) e^{i w g(x)} dx
        //   = [(1 + x) e^{i w g(x)} / (i w)]_0^1 - (1 / (i w)) ∫_0^1 e^{i w g(x)} dx.
        // Even simpler closed-form exact oracle: choose p(x) = 1 / (1 + x^2),
        // then f(x) = p'(x) + i w g'(x) p(x), so ∫_0^1 f(x) e^{i w g(x)} dx
        // = p(1) e^{i w g(1)} - p(0) e^{i w g(0)} EXACTLY!
        let omega = 1e4_f64;
        let g = |x: f64| x * x + x;
        let gp = |x: f64| 2.0 * x + 1.0;
        let p = |x: f64| 1.0 / (1.0 + x * x);
        let pp = |x: f64| -2.0 * x / ((1.0 + x * x) * (1.0 + x * x));

        let (re, im) = levin_collocation_complex(
            |x| (pp(x), omega * gp(x) * p(x)),
            g,
            gp,
            0.0,
            1.0,
            omega,
            24,
        )
        .unwrap();

        let (sb, cb) = (omega * g(1.0)).sin_cos();
        let (sa, ca) = (omega * g(0.0)).sin_cos();
        let exact_r = p(1.0) * cb - p(0.0) * ca;
        let exact_i = p(1.0) * sb - p(0.0) * sa;

        assert!(
            (re - exact_r).abs() < 1e-12 && (im - exact_i).abs() < 1e-12,
            "Levin nonlinear phase mismatch: got ({re}, {im}) vs ({exact_r}, {exact_i})"
        );
    }
}

//! `Chebfun`-class adaptive 1D and 2D Chebyshev spectral calculus
//! (`ChebFun1D`, `ChebFun2D`), colleague-matrix global rootfinding with
//! automatic subdivision, and machine-precision 1D/2D boundary-value ODE/PDE
//! spectral collocation (`solve_bvp_1d`, `solve_nonlinear_bvp_1d`, `solve_bvp_2d`).
//!
//! Pure `#![no_std]` (`alloc`-backed) with `#![forbid(unsafe_code)]`.

use alloc::vec;
use alloc::vec::Vec;
use core::f64::consts::PI;

use broomstick_core::poly::{chebyshev_eval_on, chebyshev_eval_with_deriv_on};
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Arithmetic as _, Elementary as _, Float as _};

use crate::Error;

// ---------------------------------------------------------------------------
// Fast O(N log N) DCT-I for Chebyshev-Lobatto Nodes (N = 2^m + 1) & Linear Algebra
// ---------------------------------------------------------------------------

/// Validate a finite strictly increasing interval `(a, b)`.
fn validate_interval(a: f64, b: f64) -> Result<(), Error> {
    if !a.is_finite() {
        return Err(Error::NonFiniteKnot { axis: 0, index: 0 });
    }

    if !b.is_finite() {
        return Err(Error::NonFiniteKnot { axis: 0, index: 1 });
    }

    if b <= a {
        return Err(Error::NonIncreasing { axis: 0, index: 1 });
    }

    if !(b - a).is_finite() {
        return Err(Error::AxisTooWide { axis: 0 });
    }

    Ok(())
}

/// Ascending Chebyshev–Lobatto node $t_j = -\cos(\pi j / (n - 1)) \in [-1, 1]$.
#[inline]
fn lobatto_unit_node(j: usize, n: usize) -> f64 {
    if j == 0 {
        -1.0
    } else if j + 1 == n {
        1.0
    } else {
        -(PI * (j as f64) / ((n - 1) as f64)).cos()
    }
}

#[inline]
fn map_unit_to_domain(a: f64, b: f64, t: f64) -> f64 {
    let mid = a.midpoint(b);
    let half = 0.5 * (b - a);

    t.mul_add(half, mid).clamp(a, b)
}

/// In-place iterative radix-2 Cooley–Tukey complex FFT (`len` must be a power of 2).
fn radix2_fft(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();

    if n <= 1 {
        return;
    }

    // Bit-reversal permutation.
    let mut j = 0_usize;

    for i in 1..n {
        let mut bit = n >> 1;

        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }

        j ^= bit;

        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    let mut len = 2_usize;

    while len <= n {
        let half = len >> 1;
        let theta = -2.0 * PI / (len as f64);

        for start in (0..n).step_by(len) {
            for k in 0..half {
                let angle = theta * (k as f64);
                let (w_im, w_re) = angle.sin_cos();
                let u_re = re[start + k];
                let u_im = im[start + k];
                let v_re = re[start + k + half];
                let v_im = im[start + k + half];

                let t_re = w_re * v_re - w_im * v_im;
                let t_im = w_re * v_im + w_im * v_re;

                re[start + k] = u_re + t_re;
                im[start + k] = u_im + t_im;
                re[start + k + half] = u_re - t_re;
                im[start + k + half] = u_im - t_im;
            }
        }

        len <<= 1;
    }
}

/// Compute Chebyshev expansion coefficients `[c_0, ..., c_{n-1}]` from values
/// sampled at ascending Chebyshev–Lobatto nodes $t_j = -\cos(\pi j / (n - 1))$.
///
/// Uses an $O(n \log n)$ radix-2 even-extension FFT when `n - 1` is a power of
/// two, and exact direct DCT-I otherwise.
fn values_to_cheb_coeffs(values: &[f64]) -> Vec<f64> {
    let n = values.len();

    if n == 0 {
        return Vec::new();
    }

    if n == 1 {
        return vec![values[0]];
    }

    let m = n - 1;

    if m.is_power_of_two() && m >= 8 {
        // Mirror ascending values [f(t_0), ..., f(t_m)] into descending [f(cos(0)), ..., f(cos(pi))]
        // so the standard even periodic extension of length 2*m computes the exact DCT-I via FFT!
        let fft_n = 2 * m;
        let mut re = vec![0.0_f64; fft_n];
        let mut im = vec![0.0_f64; fft_n];

        for j in 0..=m {
            re[j] = values[m - j];
        }

        for j in 1..m {
            re[fft_n - j] = values[m - j];
        }

        radix2_fft(&mut re, &mut im);

        let inv_m = 1.0 / (m as f64);
        let mut coeffs = vec![0.0_f64; n];
        coeffs[0] = 0.5 * re[0] * inv_m;

        for k in 1..m {
            coeffs[k] = re[k] * inv_m;
        }

        coeffs[m] = 0.5 * re[m] * inv_m;

        return coeffs;
    }

    let m_f = m as f64;
    let mut coeffs = vec![0.0_f64; n];

    for (k, slot) in coeffs.iter_mut().enumerate() {
        let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
        let mut sum = 0.0_f64;

        for (j, &fj) in values.iter().enumerate() {
            let weight = if j == 0 || j == m { 0.5 } else { 1.0 };
            let angle = PI * ((k * j) as f64) / m_f;
            sum += weight * fj * angle.cos();
        }

        let scale = if k == 0 || k == m {
            1.0 / m_f
        } else {
            2.0 / m_f
        };

        *slot = sign * scale * sum;
    }

    coeffs
}

/// Chop insignificant trailing Chebyshev coefficients below `tol * vscale`.
fn chop_cheb_tail(coeffs: &mut Vec<f64>, tol: f64) {
    let vscale = coeffs
        .iter()
        .fold(0.0_f64, |acc, &c| acc.max(c.abs()))
        .max(1e-300);
    let cutoff = tol * vscale;

    while coeffs.len() > 1 && coeffs.last().copied().unwrap_or(0.0).abs() <= cutoff {
        coeffs.pop();
    }
}

/// Determine whether a Chebyshev series of length `n` has converged to `tol`
/// by examining the tail envelope of the highest modes.
fn is_cheb_resolved(coeffs: &[f64], tol: f64) -> bool {
    let n = coeffs.len();

    if n < 5 {
        return false;
    }

    let vscale = coeffs
        .iter()
        .fold(0.0_f64, |acc, &c| acc.max(c.abs()))
        .max(1.0);
    let tail_len = (n / 8).clamp(3, 16);
    let tail_max = coeffs[n - tail_len..]
        .iter()
        .fold(0.0_f64, |acc, &c| acc.max(c.abs()));

    tail_max <= tol * vscale
}

/// Dense Gaussian elimination with partial pivoting solving $A x = b$ (`n × n` row-major).
fn solve_linear_system(n: usize, a_in: &[f64], b_in: &[f64]) -> Result<Vec<f64>, Error> {
    let mut a = a_in.to_vec();
    let mut b = b_in.to_vec();

    for col in 0..n {
        let mut piv_row = col;
        let mut piv_val = a[col * n + col].abs();

        for r in (col + 1)..n {
            let v = a[r * n + col].abs();

            if v > piv_val {
                piv_val = v;
                piv_row = r;
            }
        }

        if !piv_val.is_finite() || piv_val <= 1e-15 {
            return Err(Error::Shape);
        }

        if piv_row != col {
            for c in col..n {
                a.swap(col * n + c, piv_row * n + c);
            }

            b.swap(col, piv_row);
        }

        let piv = a[col * n + col];

        for r in (col + 1)..n {
            let factor = a[r * n + col] / piv;
            a[r * n + col] = 0.0;

            for c in (col + 1)..n {
                a[r * n + c] -= factor * a[col * n + c];
            }

            b[r] -= factor * b[col];
        }
    }

    let mut x = vec![0.0_f64; n];

    for i in (0..n).rev() {
        let mut sum = b[i];

        for c in (i + 1)..n {
            sum -= a[i * n + c] * x[c];
        }

        let xi = sum / a[i * n + i];

        if !xi.is_finite() {
            return Err(Error::NonFinite);
        }

        x[i] = xi;
    }

    Ok(x)
}

/// Build the $n \times n$ Chebyshev–Lobatto spectral differentiation matrix $D_1$
/// for ascending nodes $t_j = -\cos(\pi j / (n - 1)) \in [-1, 1]$ (Trefethen Ch. 6)
/// scaled for physical domain `[a, b]`.
fn chebyshev_diff_matrix(n: usize, a: f64, b: f64) -> Vec<f64> {
    let nodes: Vec<f64> = (0..n).map(|j| lobatto_unit_node(j, n)).collect();
    let scale = 2.0 / (b - a);
    let mut d = vec![0.0_f64; n * n];

    for i in 0..n {
        let ci = if i == 0 || i + 1 == n { 2.0 } else { 1.0 };
        let mut row_sum = 0.0_f64;

        for j in 0..n {
            if i == j {
                continue;
            }

            let cj = if j == 0 || j + 1 == n { 2.0 } else { 1.0 };
            let sign = if (i + j) % 2 == 0 { 1.0 } else { -1.0 };
            let val = (ci / cj) * sign / (nodes[i] - nodes[j]);
            d[i * n + j] = val * scale;
            row_sum += val;
        }

        // Negative row-sum identity ensures D * 1 == 0 to machine precision.
        d[i * n + i] = -row_sum * scale;
    }

    d
}

/// Matrix product $C = A \cdot B$ for square $n \times n$ row-major matrices.
fn mat_mul_sq(n: usize, a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut c = vec![0.0_f64; n * n];

    for i in 0..n {
        for k in 0..n {
            let aik = a[i * n + k];

            if aik == 0.0 {
                continue;
            }

            for j in 0..n {
                c[i * n + j] += aik * b[k * n + j];
            }
        }
    }

    c
}

// ---------------------------------------------------------------------------
// Real Schur Decomposition (Householder Hessenberg + Francis Double-Shift QR)
// Powers BOTH Colleague-Matrix Rootfinding AND Bartels-Stewart 2D BVP Solver!
// ---------------------------------------------------------------------------

/// Compute the real Schur decomposition $A = Q T Q^\top$ of an $n \times n$
/// real matrix (`row-major`), returning `(T, Q)` where `T` is quasi-upper-triangular
/// ($1 \times 1$ and $2 \times 2$ diagonal blocks) and `Q` is orthogonal.
fn real_schur_decomposition(n: usize, a_in: &[f64]) -> Result<(Vec<f64>, Vec<f64>), Error> {
    let mut h = a_in.to_vec();
    let mut q = vec![0.0_f64; n * n];

    for i in 0..n {
        q[i * n + i] = 1.0;
    }

    if n <= 1 {
        return Ok((h, q));
    }

    // Step 1: Householder reduction to upper Hessenberg form H = Q^T A Q.
    for k in 0..n.saturating_sub(2) {
        let m = n - (k + 1);
        let mut norm_sq = 0.0_f64;

        for i in (k + 1)..n {
            let v = h[i * n + k];
            norm_sq += v * v;
        }

        let norm = norm_sq.sqrt();

        if norm <= 1e-300 {
            continue;
        }

        let x0 = h[(k + 1) * n + k];
        let alpha = if x0 >= 0.0 { -norm } else { norm };
        let mut v = vec![0.0_f64; m];
        v[0] = x0 - alpha;

        for i in 1..m {
            v[i] = h[(k + 1 + i) * n + k];
        }

        let v_norm_sq: f64 = v.iter().map(|&x| x * x).sum();

        if v_norm_sq <= 1e-300 {
            continue;
        }

        let beta = 2.0 / v_norm_sq;

        // Left multiply: H[k+1..n, k..n] -= beta * v * (v^T H[k+1..n, k..n]).
        for col in k..n {
            let mut dot = 0.0_f64;

            for i in 0..m {
                dot += v[i] * h[(k + 1 + i) * n + col];
            }

            let scale = beta * dot;

            for i in 0..m {
                h[(k + 1 + i) * n + col] -= scale * v[i];
            }
        }

        // Right multiply: H[0..n, k+1..n] -= beta * (H[0..n, k+1..n] v) * v^T.
        for row in 0..n {
            let mut dot = 0.0_f64;

            for i in 0..m {
                dot += h[row * n + (k + 1 + i)] * v[i];
            }

            let scale = beta * dot;

            for i in 0..m {
                h[row * n + (k + 1 + i)] -= scale * v[i];
            }
        }

        // Accumulate Q[0..n, k+1..n] -= beta * (Q[0..n, k+1..n] v) * v^T.
        for row in 0..n {
            let mut dot = 0.0_f64;

            for i in 0..m {
                dot += q[row * n + (k + 1 + i)] * v[i];
            }

            let scale = beta * dot;

            for i in 0..m {
                q[row * n + (k + 1 + i)] -= scale * v[i];
            }
        }

        // Zero exact sub-subdiagonal entries in column k.
        for i in (k + 2)..n {
            h[i * n + k] = 0.0;
        }
    }

    // Step 2: Implicit Francis double-shift QR iteration with deflation.
    let eps = f64::EPSILON;
    let mut hi = n - 1;
    let mut iter_count = 0_usize;
    let max_iters = 60 * n;

    while hi > 0 {
        if iter_count > max_iters {
            return Err(Error::NonFinite);
        }

        // Find active unreduced submatrix [lo..=hi].
        let mut lo = hi;

        while lo > 0 {
            let s = h[(lo - 1) * n + (lo - 1)].abs() + h[lo * n + lo].abs();
            let scale = if s == 0.0 { 1.0 } else { s };

            if h[lo * n + (lo - 1)].abs() <= eps * scale {
                h[lo * n + (lo - 1)] = 0.0;
                break;
            }

            lo -= 1;
        }

        if lo == hi {
            // 1x1 block converged.
            hi -= 1;
            continue;
        }

        if lo + 1 == hi {
            // Check if 2x2 block has real eigenvalues; if so, triangularize it with a Givens rotation!
            let a = h[lo * n + lo];
            let b = h[lo * n + hi];
            let c = h[hi * n + lo];
            let d = h[hi * n + hi];
            let half_diff = 0.5 * (a - d);
            let disc = half_diff * half_diff + b * c;

            if disc >= 0.0 {
                // Real eigenvalues: apply orthogonal Givens rotation to zero out subdiagonal c.
                let sqrt_disc = disc.sqrt();
                let lam = if half_diff >= 0.0 {
                    f64::midpoint(a, d) + sqrt_disc
                } else {
                    f64::midpoint(a, d) - sqrt_disc
                };

                // Eigenvector (x, y) of [a - lam, b; c, d - lam].
                let (vx, vy) = if (a - lam).abs() + b.abs() >= c.abs() + (d - lam).abs() {
                    (-b, a - lam)
                } else {
                    (d - lam, -c)
                };
                let r = vx.hypot(vy);

                if r > 0.0 {
                    let cs = vx / r;
                    let sn = vy / r;

                    // Left multiply rows lo, hi by G^T.
                    for col in lo..n {
                        let t1 = h[lo * n + col];
                        let t2 = h[hi * n + col];
                        h[lo * n + col] = cs * t1 + sn * t2;
                        h[hi * n + col] = -sn * t1 + cs * t2;
                    }

                    // Right multiply cols lo, hi by G.
                    for row in 0..=hi {
                        let t1 = h[row * n + lo];
                        let t2 = h[row * n + hi];
                        h[row * n + lo] = cs * t1 + sn * t2;
                        h[row * n + hi] = -sn * t1 + cs * t2;
                    }

                    for row in 0..n {
                        let t1 = q[row * n + lo];
                        let t2 = q[row * n + hi];
                        q[row * n + lo] = cs * t1 + sn * t2;
                        q[row * n + hi] = -sn * t1 + cs * t2;
                    }

                    h[hi * n + lo] = 0.0;
                }
            }

            if hi >= 2 {
                hi -= 2;
            } else {
                break;
            }

            continue;
        }

        // Perform one Francis double-shift QR sweep on active block [lo..=hi].
        iter_count += 1;
        let (tr, det) = if iter_count.is_multiple_of(15) {
            // Exceptional Wilkinson shift to break symmetric cycles (e.g., companion/colleague roots of unity).
            let s = h[hi * n + (hi - 1)].abs() + h[(hi - 1) * n + (hi - 2)].abs();
            (1.5 * s, s * s)
        } else {
            let h11 = h[(hi - 1) * n + (hi - 1)];
            let h12 = h[(hi - 1) * n + hi];
            let h21 = h[hi * n + (hi - 1)];
            let h22 = h[hi * n + hi];
            (h11 + h22, h11 * h22 - h12 * h21)
        };

        // First column of M = H^2 - tr * H + det * I on block [lo..=hi].
        let h00 = h[lo * n + lo];
        let h01 = h[lo * n + (lo + 1)];
        let h10 = h[(lo + 1) * n + lo];
        let h11 = h[(lo + 1) * n + (lo + 1)];
        let h21 = h[(lo + 2) * n + (lo + 1)];

        let mut x = h00 * h00 + h01 * h10 - tr * h00 + det;
        let mut y = h10 * (h00 + h11 - tr);
        let mut z = h10 * h21;

        for k in lo..=(hi - 1) {
            let is_2 = k == hi - 1;
            let len = if is_2 { 2 } else { 3 };
            let mut v = [x, y, if is_2 { 0.0 } else { z }];
            let norm = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();

            if norm > 1e-300 {
                let alpha = if v[0] >= 0.0 { -norm } else { norm };
                v[0] -= alpha;
                let v_sq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];

                if v_sq > 1e-300 {
                    let beta = 2.0 / v_sq;
                    let col_start = k.saturating_sub(1);

                    // Left Householder update on rows k..k+len, cols col_start..n.
                    for col in col_start..n {
                        let mut dot = 0.0_f64;

                        for i in 0..len {
                            dot += v[i] * h[(k + i) * n + col];
                        }

                        let sc = beta * dot;

                        for i in 0..len {
                            h[(k + i) * n + col] -= sc * v[i];
                        }
                    }

                    // Right Householder update on rows 0..=min(k+3, hi), cols k..k+len.
                    let row_end = (k + 3).min(hi);

                    for row in 0..=row_end {
                        let mut dot = 0.0_f64;

                        for i in 0..len {
                            dot += h[row * n + (k + i)] * v[i];
                        }

                        let sc = beta * dot;

                        for i in 0..len {
                            h[row * n + (k + i)] -= sc * v[i];
                        }
                    }

                    // Accumulate orthogonal Q.
                    for row in 0..n {
                        let mut dot = 0.0_f64;

                        for i in 0..len {
                            dot += q[row * n + (k + i)] * v[i];
                        }

                        let sc = beta * dot;

                        for i in 0..len {
                            q[row * n + (k + i)] -= sc * v[i];
                        }
                    }
                }
            }

            if k + 1 < hi {
                x = h[(k + 1) * n + k];
                y = h[(k + 2) * n + k];
                z = if k + 3 <= hi { h[(k + 3) * n + k] } else { 0.0 };
            }
        }
    }

    Ok((h, q))
}

/// Extract all real eigenvalues (within `imag_tol` of the real axis) from a
/// real Schur matrix `T`.
fn real_eigenvalues_from_schur(n: usize, t: &[f64]) -> Vec<f64> {
    let mut eigs = Vec::new();
    let mut i = 0_usize;

    while i < n {
        if i + 1 < n
            && t[(i + 1) * n + i].abs()
                > 1e-13 * (t[i * n + i].abs() + t[(i + 1) * n + (i + 1)].abs() + 1.0)
        {
            // 2x2 diagonal block: check if nearly real.
            let a = t[i * n + i];
            let b = t[i * n + (i + 1)];
            let c = t[(i + 1) * n + i];
            let d = t[(i + 1) * n + (i + 1)];
            let mean = f64::midpoint(a, d);
            let half_diff = 0.5 * (a - d);
            let disc = half_diff * half_diff + b * c;

            if disc >= 0.0 {
                let s = disc.sqrt();
                eigs.push(mean + s);
                eigs.push(mean - s);
            } else if (-disc).sqrt() < 1e-7 {
                eigs.push(mean);
            }

            i += 2;
        } else {
            eigs.push(t[i * n + i]);
            i += 1;
        }
    }

    eigs
}

// ---------------------------------------------------------------------------
// ChebFun1D: Adaptive 1D Chebyshev Spectral Calculus & Global Rootfinding
// ---------------------------------------------------------------------------

/// Adaptive 1D Chebyshev spectral function $f(x) = \sum_{k=0}^{n-1} c_k T_k(t)$
/// over a finite closed interval $[a, b]$ (`Chebfun`-class representation).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct ChebFun1D {
    domain: (f64, f64),
    coeffs: Vec<f64>,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for ChebFun1D {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        struct Raw {
            domain: (f64, f64),
            coeffs: Vec<f64>,
        }

        let raw = Raw::deserialize(deserializer)?;

        Self::from_coeffs(raw.domain.0, raw.domain.1, raw.coeffs).map_err(serde::de::Error::custom)
    }
}

impl ChebFun1D {
    /// Construct a constant `ChebFun1D` over `[a, b]`.
    ///
    /// # Errors
    ///
    /// Rejects invalid domains or non-finite values.
    pub fn constant(a: f64, b: f64, value: f64) -> Result<Self, Error> {
        validate_interval(a, b)?;

        if !value.is_finite() {
            return Err(Error::NonFinite);
        }

        Ok(Self {
            domain: (a, b),
            coeffs: vec![value],
        })
    }

    /// Construct the identity function $f(x) = x$ on `[a, b]`.
    ///
    /// # Errors
    ///
    /// Rejects invalid domains.
    pub fn identity(a: f64, b: f64) -> Result<Self, Error> {
        validate_interval(a, b)?;

        let mid = a.midpoint(b);
        let half = 0.5 * (b - a);

        Ok(Self {
            domain: (a, b),
            coeffs: vec![mid, half],
        })
    }

    /// Construct directly from Chebyshev series coefficients `[c_0, ..., c_{n-1}]` on `[a, b]`.
    ///
    /// # Errors
    ///
    /// Rejects invalid domains, empty coefficients, or non-finite coefficients.
    pub fn from_coeffs(a: f64, b: f64, coeffs: Vec<f64>) -> Result<Self, Error> {
        validate_interval(a, b)?;

        if coeffs.is_empty() {
            return Err(Error::Shape);
        }

        if let Some(index) = coeffs.iter().position(|c| !c.is_finite()) {
            return Err(Error::NonFiniteSample { index });
        }

        Ok(Self {
            domain: (a, b),
            coeffs,
        })
    }

    /// Adaptively construct a `ChebFun1D` approximating `f` on `[a, b]` to relative
    /// tolerance `tol` (typically `1e-14`), automatically doubling the nested
    /// Chebyshev–Lobatto grid up to `max_degree = 2048` and chopping trailing noise.
    ///
    /// # Errors
    ///
    /// Rejects invalid domains, invalid tolerances (`<= 0`), or non-finite samples.
    pub fn from_fn(a: f64, b: f64, tol: f64, f: impl FnMut(f64) -> f64) -> Result<Self, Error> {
        Self::from_fn_with_max_degree(a, b, tol, 2_048, f)
    }

    /// Adaptively construct a `ChebFun1D` with an explicit upper bound on polynomial degree.
    ///
    /// # Errors
    ///
    /// Rejects invalid domains, `tol <= 0`, `max_degree < 2`, or non-finite samples.
    pub fn from_fn_with_max_degree(
        a: f64,
        b: f64,
        tol: f64,
        max_degree: usize,
        mut f: impl FnMut(f64) -> f64,
    ) -> Result<Self, Error> {
        validate_interval(a, b)?;

        if !tol.is_finite() || tol <= 0.0 || max_degree < 2 {
            return Err(Error::NonFinite);
        }

        // Start at m = 16 (n = 17 nested Chebyshev-Lobatto points) and double m each pass,
        // reusing all previous function evaluations!
        let mut m = 16_usize.min(max_degree.next_power_of_two());
        let mut values = Vec::with_capacity(m + 1);

        for j in 0..=m {
            let x = map_unit_to_domain(a, b, lobatto_unit_node(j, m + 1));
            let y = f(x);

            if !y.is_finite() {
                return Err(Error::NonFiniteSample { index: j });
            }

            values.push(y);
        }

        let mut coeffs = values_to_cheb_coeffs(&values);

        while !is_cheb_resolved(&coeffs, tol) && m * 2 <= max_degree {
            let next_m = m * 2;
            let mut next_vals = vec![0.0_f64; next_m + 1];

            // Even indices reuse exact existing grid samples!
            for j in 0..=m {
                next_vals[2 * j] = values[j];
            }

            // Odd indices are the newly interleaved Chebyshev-Lobatto nodes.
            for j in (1..next_m).step_by(2) {
                let x = map_unit_to_domain(a, b, lobatto_unit_node(j, next_m + 1));
                let y = f(x);

                if !y.is_finite() {
                    return Err(Error::NonFiniteSample { index: j });
                }

                next_vals[j] = y;
            }

            m = next_m;
            values = next_vals;
            coeffs = values_to_cheb_coeffs(&values);
        }

        chop_cheb_tail(&mut coeffs, tol);

        Ok(Self {
            domain: (a, b),
            coeffs,
        })
    }

    /// Domain interval `(a, b)`.
    #[inline]
    #[must_use]
    pub const fn domain(&self) -> (f64, f64) {
        self.domain
    }

    /// Polynomial degree `coeffs.len() - 1`.
    #[inline]
    #[must_use]
    pub fn degree(&self) -> usize {
        self.coeffs.len().saturating_sub(1)
    }

    /// Borrow the Chebyshev coefficients `[c_0, ..., c_{n-1}]`.
    #[inline]
    #[must_use]
    pub fn coefficients(&self) -> &[f64] {
        &self.coeffs
    }

    /// Evaluate $f(x)$ at `x ∈ [a, b]` using exact Clenshaw recurrence.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonFinite`] for non-finite `x` and [`Error::Outside`] if `x ∉ [a, b]`.
    pub fn eval(&self, x: f64) -> Result<f64, Error> {
        let (a, b) = self.domain;

        if !x.is_finite() {
            return Err(Error::NonFinite);
        }

        if x < a || x > b {
            return Err(Error::Outside);
        }

        Ok(chebyshev_eval_on(&self.coeffs, a, b, x))
    }

    /// Evaluate `(f(x), f'(x))` simultaneously at `x ∈ [a, b]`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonFinite`] for non-finite `x` and [`Error::Outside`] if `x ∉ [a, b]`.
    pub fn eval_with_deriv(&self, x: f64) -> Result<(f64, f64), Error> {
        let (a, b) = self.domain;

        if !x.is_finite() {
            return Err(Error::NonFinite);
        }

        if x < a || x > b {
            return Err(Error::Outside);
        }

        Ok(chebyshev_eval_with_deriv_on(&self.coeffs, a, b, x))
    }

    /// Scale by a finite constant `c * self`.
    ///
    /// # Errors
    ///
    /// Rejects non-finite scalars.
    pub fn scale(&self, factor: f64) -> Result<Self, Error> {
        if !factor.is_finite() {
            return Err(Error::NonFinite);
        }

        let mut coeffs: Vec<f64> = self.coeffs.iter().map(|&c| c * factor).collect();
        chop_cheb_tail(&mut coeffs, 1e-15);

        Ok(Self {
            domain: self.domain,
            coeffs,
        })
    }

    /// Pointwise sum `self + other` on matching domains.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Shape`] if domains differ.
    pub fn add(&self, other: &Self) -> Result<Self, Error> {
        if self.domain != other.domain {
            return Err(Error::Shape);
        }

        let len = self.coeffs.len().max(other.coeffs.len());
        let mut coeffs = vec![0.0_f64; len];

        for (i, &c) in self.coeffs.iter().enumerate() {
            coeffs[i] += c;
        }

        for (i, &c) in other.coeffs.iter().enumerate() {
            coeffs[i] += c;
        }

        chop_cheb_tail(&mut coeffs, 1e-15);

        Ok(Self {
            domain: self.domain,
            coeffs,
        })
    }

    /// Pointwise difference `self - other` on matching domains.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Shape`] if domains differ.
    pub fn sub(&self, other: &Self) -> Result<Self, Error> {
        if self.domain != other.domain {
            return Err(Error::Shape);
        }

        let len = self.coeffs.len().max(other.coeffs.len());
        let mut coeffs = vec![0.0_f64; len];

        for (i, &c) in self.coeffs.iter().enumerate() {
            coeffs[i] += c;
        }

        for (i, &c) in other.coeffs.iter().enumerate() {
            coeffs[i] -= c;
        }

        chop_cheb_tail(&mut coeffs, 1e-15);

        Ok(Self {
            domain: self.domain,
            coeffs,
        })
    }

    /// Exact algebraic product `self * other` via Chebyshev product identity
    /// $T_j T_k = \frac{1}{2}(T_{j+k} + T_{|j-k|})$ with tail chopping.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Shape`] if domains differ.
    pub fn mul(&self, other: &Self) -> Result<Self, Error> {
        if self.domain != other.domain {
            return Err(Error::Shape);
        }

        let n1 = self.coeffs.len();
        let n2 = other.coeffs.len();
        let mut coeffs = vec![0.0_f64; n1 + n2 - 1];

        for (j, &a) in self.coeffs.iter().enumerate() {
            if a == 0.0 {
                continue;
            }

            for (k, &b) in other.coeffs.iter().enumerate() {
                if b == 0.0 {
                    continue;
                }

                let p = 0.5 * a * b;
                coeffs[j + k] += p;
                coeffs[j.abs_diff(k)] += p;
            }
        }

        chop_cheb_tail(&mut coeffs, 1e-15);

        Ok(Self {
            domain: self.domain,
            coeffs,
        })
    }

    /// Adaptively compose `g(self(x))` on `self.domain()` to tolerance `tol`.
    ///
    /// # Errors
    ///
    /// Propagates sampling or tolerance errors from [`Self::from_fn`].
    pub fn map(&self, tol: f64, mut g: impl FnMut(f64) -> f64) -> Result<Self, Error> {
        let (a, b) = self.domain;
        Self::from_fn(a, b, tol, |x| g(chebyshev_eval_on(&self.coeffs, a, b, x)))
    }

    /// Exact spectral derivative $f'(x)$ via the three-term Chebyshev derivative recurrence.
    #[must_use]
    pub fn diff(&self) -> Self {
        let n = self.coeffs.len();

        if n <= 1 {
            return Self {
                domain: self.domain,
                coeffs: vec![0.0],
            };
        }

        let (a, b) = self.domain;
        let scale = 2.0 / (b - a);
        let mut d = vec![0.0_f64; n - 1];

        d[n - 2] = 2.0 * ((n - 1) as f64) * self.coeffs[n - 1];

        for k in (1..=(n - 2)).rev() {
            let next2 = if k + 1 < n - 1 { d[k + 1] } else { 0.0 };
            d[k - 1] = next2 + 2.0 * (k as f64) * self.coeffs[k];
        }

        d[0] *= 0.5;

        for c in &mut d {
            *c *= scale;
        }

        chop_cheb_tail(&mut d, 1e-15);

        Self {
            domain: self.domain,
            coeffs: d,
        }
    }

    /// Exact definite integral $\int_a^b f(x) \, dx$ via exact Chebyshev-series quadrature.
    #[inline]
    #[must_use]
    pub fn integrate(&self) -> f64 {
        let (a, b) = self.domain;
        let half = 0.5 * (b - a);
        let mut sum = 0.0_f64;

        for (k, &ck) in self.coeffs.iter().enumerate().step_by(2) {
            let kf = k as f64;
            sum += ck * (2.0 / (1.0 - kf * kf));
        }

        half * sum
    }

    /// Exact spectral indefinite antiderivative $F(x) = \int_a^x f(s) \, ds$ with $F(a) = 0$.
    #[must_use]
    pub fn cumsum(&self) -> Self {
        let n = self.coeffs.len();
        let (a, b) = self.domain;
        let half = 0.5 * (b - a);
        let mut big_c = vec![0.0_f64; n + 1];

        if n == 1 {
            big_c[1] = half * self.coeffs[0];
        } else {
            let c2 = if n > 2 { self.coeffs[2] } else { 0.0 };
            big_c[1] = half * (self.coeffs[0] - 0.5 * c2);

            for k in 2..=n {
                let cm1 = self.coeffs[k - 1];
                let cp1 = if k + 1 < n { self.coeffs[k + 1] } else { 0.0 };
                big_c[k] = half * (cm1 - cp1) / (2.0 * (k as f64));
            }
        }

        // Enforce F(a) = F(t = -1) = sum_k (-1)^k C_k = 0.
        let mut val_at_neg1 = 0.0_f64;

        for (k, &ck) in big_c.iter().enumerate().skip(1) {
            val_at_neg1 += if k % 2 == 0 { ck } else { -ck };
        }

        big_c[0] = -val_at_neg1;
        chop_cheb_tail(&mut big_c, 1e-15);

        Self {
            domain: self.domain,
            coeffs: big_c,
        }
    }

    /// Find ALL real roots of $f(x) = 0$ inside $[a, b]$ using Boyd / Chebfun
    /// recursive subdivision paired with Good–Specht colleague-matrix eigenvalues
    /// and safeguarded Newton polishing to machine precision.
    ///
    /// # Errors
    ///
    /// Propagates Schur eigenvalue or numerical errors.
    pub fn roots(&self) -> Result<Vec<f64>, Error> {
        let mut raw_roots = Vec::new();
        self.roots_recursive(
            self.domain.0,
            self.domain.1,
            &self.coeffs,
            0,
            &mut raw_roots,
        )?;

        raw_roots.sort_by(f64::total_cmp);

        // Polish every candidate root with safeguarded Newton on the full ChebFun1D and deduplicate.
        let (a, b) = self.domain;
        let span = b - a;
        let mut polished: Vec<f64> = Vec::with_capacity(raw_roots.len());

        for mut r in raw_roots {
            r = r.clamp(a, b);

            for _ in 0..5 {
                let (fv, dfv) = chebyshev_eval_with_deriv_on(&self.coeffs, a, b, r);

                if fv.abs() <= 1e-15 * span.max(1.0) || dfv.abs() <= 1e-15 {
                    break;
                }

                let step = fv / dfv;
                let cand = (r - step).clamp(a, b);

                if (cand - r).abs() <= 1e-15 * (1.0 + r.abs()) {
                    r = cand;
                    break;
                }

                r = cand;
            }

            let fv = chebyshev_eval_on(&self.coeffs, a, b, r);
            let scale = self
                .coeffs
                .iter()
                .fold(0.0_f64, |acc, &c| acc.max(c.abs()))
                .max(1.0);

            if fv.abs() <= 1e-7 * scale {
                if let Some(&prev) = polished.last()
                    && (r - prev).abs() <= 1e-9 * span.max(1.0)
                {
                    continue;
                }

                polished.push(r);
            }
        }

        Ok(polished)
    }

    fn roots_recursive(
        &self,
        a: f64,
        b: f64,
        coeffs: &[f64],
        depth: usize,
        out: &mut Vec<f64>,
    ) -> Result<(), Error> {
        let vscale = coeffs.iter().fold(0.0_f64, |acc, &c| acc.max(c.abs()));

        if vscale == 0.0 {
            return Ok(());
        }

        // Trim tiny leading coefficients relative to vscale.
        let mut d = coeffs.len() - 1;

        while d > 0 && coeffs[d].abs() <= 1e-14 * vscale {
            d -= 1;
        }

        if d == 0 {
            return Ok(());
        }

        if d == 1 {
            let t = -coeffs[0] / coeffs[1];

            if (-1.0 - 1e-9..=1.0 + 1e-9).contains(&t) {
                out.push(map_unit_to_domain(a, b, t.clamp(-1.0, 1.0)));
            }

            return Ok(());
        }

        // Boyd subdivision for high-degree polynomials (keeps colleague matrices <= 40x40!).
        if d > 40 && depth < 12 {
            let mid = a.midpoint(b);

            for &(sub_a, sub_b) in &[(a, mid), (mid, b)] {
                let sub =
                    ChebFun1D::from_fn_with_max_degree(sub_a, sub_b, 1e-14, d.max(32), |x| {
                        chebyshev_eval_on(coeffs, a, b, x)
                    })?;
                self.roots_recursive(sub_a, sub_b, &sub.coeffs, depth + 1, out)?;
            }

            return Ok(());
        }

        // Build Good–Specht d x d colleague matrix in row-major order.
        let mut col_mat = vec![0.0_f64; d * d];
        col_mat[1] = 1.0; // row 0, col 1

        for row in 1..(d - 1) {
            col_mat[row * d + (row - 1)] = 0.5;
            col_mat[row * d + (row + 1)] = 0.5;
        }

        col_mat[(d - 1) * d + (d - 2)] = 0.5;

        let inv_2cd = 0.5 / coeffs[d];

        for j in 0..d {
            col_mat[(d - 1) * d + j] -= coeffs[j] * inv_2cd;
        }

        let (schur_t, _) = real_schur_decomposition(d, &col_mat)?;
        let eigs = real_eigenvalues_from_schur(d, &schur_t);

        for t in eigs {
            if (-1.0 - 1e-7..=1.0 + 1e-7).contains(&t) {
                out.push(map_unit_to_domain(a, b, t.clamp(-1.0, 1.0)));
            }
        }

        Ok(())
    }
}

// ---------------------------------------------------------------------------
// 1D Spectral Boundary-Value ODE Collocation (Linear & Nonlinear)
// ---------------------------------------------------------------------------

/// General linear Robin / Dirichlet / Neumann boundary condition
/// $\alpha \, u(x_b) + \beta \, u'(x_b) = \gamma$.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RobinBc {
    /// Coefficient $\alpha$ multiplying $u(x_b)$.
    pub alpha: f64,
    /// Coefficient $\beta$ multiplying $u'(x_b)$.
    pub beta: f64,
    /// Boundary right-hand side $\gamma$.
    pub gamma: f64,
}

impl RobinBc {
    /// Dirichlet condition $u(x_b) = \text{value}$.
    #[inline]
    #[must_use]
    pub const fn dirichlet(value: f64) -> Self {
        Self {
            alpha: 1.0,
            beta: 0.0,
            gamma: value,
        }
    }

    /// Neumann condition $u'(x_b) = \text{slope}$.
    #[inline]
    #[must_use]
    pub const fn neumann(slope: f64) -> Self {
        Self {
            alpha: 0.0,
            beta: 1.0,
            gamma: slope,
        }
    }

    /// General Robin condition $\alpha \, u(x_b) + \beta \, u'(x_b) = \gamma$.
    #[inline]
    #[must_use]
    pub const fn robin(alpha: f64, beta: f64, gamma: f64) -> Self {
        Self { alpha, beta, gamma }
    }

    fn validate(&self) -> Result<(), Error> {
        if !self.alpha.is_finite()
            || !self.beta.is_finite()
            || !self.gamma.is_finite()
            || (self.alpha == 0.0 && self.beta == 0.0)
        {
            return Err(Error::NonFinite);
        }

        Ok(())
    }
}

/// Solve a linear second-order 1D boundary-value ODE on $[a, b]$ to spectral
/// precision `tol` via adaptive Chebyshev–Lobatto collocation:
///
/// $$p_2(x) u''(x) + p_1(x) u'(x) + p_0(x) u(x) = f(x)$$
///
/// subject to `bc_left` at $x = a$ and `bc_right` at $x = b$.
///
/// # Errors
///
/// Rejects invalid domains, boundary conditions, tolerances, or singular operators.
#[allow(clippy::too_many_arguments)]
pub fn solve_bvp_1d(
    a: f64,
    b: f64,
    bc_left: RobinBc,
    bc_right: RobinBc,
    tol: f64,
    mut p2: impl FnMut(f64) -> f64,
    mut p1: impl FnMut(f64) -> f64,
    mut p0: impl FnMut(f64) -> f64,
    mut rhs: impl FnMut(f64) -> f64,
) -> Result<ChebFun1D, Error> {
    validate_interval(a, b)?;
    bc_left.validate()?;
    bc_right.validate()?;

    if !tol.is_finite() || tol <= 0.0 {
        return Err(Error::NonFinite);
    }

    let mut last_coeffs = Vec::new();

    for &m in &[16_usize, 32, 64, 128, 256] {
        let n = m + 1;
        let d1 = chebyshev_diff_matrix(n, a, b);
        let d2 = mat_mul_sq(n, &d1, &d1);
        let mut mat = vec![0.0_f64; n * n];
        let mut vec_b = vec![0.0_f64; n];

        // Interior collocation equations (rows 1..n-1).
        for i in 1..(n - 1) {
            let x = map_unit_to_domain(a, b, lobatto_unit_node(i, n));
            let c2 = p2(x);
            let c1 = p1(x);
            let c0 = p0(x);
            let fi = rhs(x);

            if !c2.is_finite() || !c1.is_finite() || !c0.is_finite() || !fi.is_finite() {
                return Err(Error::NonFinite);
            }

            for j in 0..n {
                mat[i * n + j] = c2 * d2[i * n + j] + c1 * d1[i * n + j];
            }

            mat[i * n + i] += c0;
            vec_b[i] = fi;
        }

        // Left BC at row 0 (x = a): alpha_a u(a) + beta_a u'(a) = gamma_a.
        for j in 0..n {
            mat[j] = bc_left.beta * d1[j];
        }

        mat[0] += bc_left.alpha;
        vec_b[0] = bc_left.gamma;

        // Right BC at row n-1 (x = b): alpha_b u(b) + beta_b u'(b) = gamma_b.
        let last = n - 1;

        for j in 0..n {
            mat[last * n + j] = bc_right.beta * d1[last * n + j];
        }

        mat[last * n + last] += bc_right.alpha;
        vec_b[last] = bc_right.gamma;

        let u_vals = solve_linear_system(n, &mat, &vec_b)?;
        let mut coeffs = values_to_cheb_coeffs(&u_vals);

        if is_cheb_resolved(&coeffs, tol) {
            chop_cheb_tail(&mut coeffs, tol);
            return ChebFun1D::from_coeffs(a, b, coeffs);
        }

        last_coeffs = coeffs;
    }

    chop_cheb_tail(&mut last_coeffs, tol);

    ChebFun1D::from_coeffs(a, b, last_coeffs)
}

/// Solve a nonlinear second-order 1D boundary-value ODE on $[a, b]$ to spectral
/// precision `tol` via adaptive Newton–Kantorovich Chebyshev–Lobatto collocation:
///
/// $$u''(x) = g(x, u(x), u'(x))$$
///
/// `g_and_partials(x, u, du)` returns `(g, dg/du, dg/d(u'))`, and `initial_guess(x)`
/// seeds Newton's iteration on the coarsest grid (subsequent refined grids are
/// warm-started spectrally from the previous solution).
///
/// # Errors
///
/// Rejects invalid domains, boundary conditions, tolerances, or Newton divergence.
#[allow(clippy::too_many_arguments)]
pub fn solve_nonlinear_bvp_1d(
    a: f64,
    b: f64,
    bc_left: RobinBc,
    bc_right: RobinBc,
    tol: f64,
    max_newton_iters: usize,
    mut initial_guess: impl FnMut(f64) -> f64,
    mut g_and_partials: impl FnMut(f64, f64, f64) -> (f64, f64, f64),
) -> Result<ChebFun1D, Error> {
    validate_interval(a, b)?;
    bc_left.validate()?;
    bc_right.validate()?;

    if !tol.is_finite() || tol <= 0.0 || max_newton_iters == 0 {
        return Err(Error::NonFinite);
    }

    let mut prev_fun: Option<ChebFun1D> = None;

    for &m in &[16_usize, 32, 64, 128] {
        let n = m + 1;
        let d1 = chebyshev_diff_matrix(n, a, b);
        let d2 = mat_mul_sq(n, &d1, &d1);
        let nodes: Vec<f64> = (0..n)
            .map(|i| map_unit_to_domain(a, b, lobatto_unit_node(i, n)))
            .collect();

        let mut u: Vec<f64> = match &prev_fun {
            Some(pf) => nodes
                .iter()
                .map(|&x| chebyshev_eval_on(&pf.coeffs, a, b, x))
                .collect(),
            None => nodes.iter().map(|&x| initial_guess(x)).collect(),
        };

        if !u.iter().all(|v| v.is_finite()) {
            return Err(Error::NonFinite);
        }

        let mut du = vec![0.0_f64; n];
        let mut d2u = vec![0.0_f64; n];
        let mut res = vec![0.0_f64; n];
        let mut jac = vec![0.0_f64; n * n];
        let mut converged_newton = false;

        for _ in 0..max_newton_iters {
            // Compute du = D1 * u and d2u = D2 * u.
            for i in 0..n {
                let mut s1 = 0.0_f64;
                let mut s2 = 0.0_f64;

                for j in 0..n {
                    s1 += d1[i * n + j] * u[j];
                    s2 += d2[i * n + j] * u[j];
                }

                du[i] = s1;
                d2u[i] = s2;
            }

            // Assemble residual R(u) and exact Jacobian J(u).
            jac.fill(0.0);

            for i in 1..(n - 1) {
                let (g, dg_du, dg_ddu) = g_and_partials(nodes[i], u[i], du[i]);

                if !g.is_finite() || !dg_du.is_finite() || !dg_ddu.is_finite() {
                    return Err(Error::NonFinite);
                }

                res[i] = d2u[i] - g;

                for j in 0..n {
                    jac[i * n + j] = d2[i * n + j] - dg_ddu * d1[i * n + j];
                }

                jac[i * n + i] -= dg_du;
            }

            // Boundary rows.
            res[0] = bc_left.alpha * u[0] + bc_left.beta * du[0] - bc_left.gamma;

            for j in 0..n {
                jac[j] = bc_left.beta * d1[j];
            }

            jac[0] += bc_left.alpha;

            let last = n - 1;
            res[last] = bc_right.alpha * u[last] + bc_right.beta * du[last] - bc_right.gamma;

            for j in 0..n {
                jac[last * n + j] = bc_right.beta * d1[last * n + j];
            }

            jac[last * n + last] += bc_right.alpha;

            let res_norm = res.iter().fold(0.0_f64, |acc, &r| acc.max(r.abs()));

            if res_norm <= tol * 0.1 {
                converged_newton = true;
                break;
            }

            let neg_res: Vec<f64> = res.iter().map(|&r| -r).collect();
            let delta = solve_linear_system(n, &jac, &neg_res)?;
            let step_norm = delta.iter().fold(0.0_f64, |acc, &d| acc.max(d.abs()));

            for i in 0..n {
                u[i] += delta[i];
            }

            if step_norm <= tol * 0.1 * (1.0 + u.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()))) {
                converged_newton = true;
                break;
            }
        }

        if !converged_newton {
            return Err(Error::NonFinite);
        }

        let mut coeffs = values_to_cheb_coeffs(&u);

        if is_cheb_resolved(&coeffs, tol) {
            chop_cheb_tail(&mut coeffs, tol);
            return ChebFun1D::from_coeffs(a, b, coeffs);
        }

        prev_fun = Some(ChebFun1D::from_coeffs(a, b, coeffs)?);
    }

    let mut final_fun = prev_fun.ok_or(Error::Shape)?;
    chop_cheb_tail(&mut final_fun.coeffs, tol);

    Ok(final_fun)
}

// ---------------------------------------------------------------------------
// ChebFun2D: Adaptive 2D Chebyshev Surface & Bartels-Stewart 2D BVP Solver
// ---------------------------------------------------------------------------

/// Adaptive 2D Chebyshev tensor spectral surface
/// $f(x, y) = \sum_{i=0}^{n_x - 1} \sum_{j=0}^{n_y - 1} c_{ij} T_i(t_x) T_j(t_y)$
/// over $[a_x, b_x] \times [a_y, b_y]$.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct ChebFun2D {
    x_domain: (f64, f64),
    y_domain: (f64, f64),
    nx: usize,
    ny: usize,
    /// Row-major `nx * ny` Chebyshev coefficients (`coeffs[i * ny + j]` = $c_{ij}$).
    coeffs: Vec<f64>,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for ChebFun2D {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        struct Raw {
            x_domain: (f64, f64),
            y_domain: (f64, f64),
            nx: usize,
            ny: usize,
            coeffs: Vec<f64>,
        }

        let raw = Raw::deserialize(deserializer)?;

        Self::from_coeffs(raw.x_domain, raw.y_domain, raw.nx, raw.ny, raw.coeffs)
            .map_err(serde::de::Error::custom)
    }
}

/// Convert an `nx × ny` grid of values at ascending 2D Chebyshev–Lobatto nodes
/// into the `nx × ny` 2D Chebyshev coefficient matrix via separable 1D DCT-I.
fn values_2d_to_cheb_coeffs(nx: usize, ny: usize, vals: &[f64]) -> Vec<f64> {
    let mut tmp = vec![0.0_f64; nx * ny];

    // 1D DCT-I along every row (y-axis).
    for ix in 0..nx {
        let row_c = values_to_cheb_coeffs(&vals[ix * ny..(ix + 1) * ny]);
        tmp[ix * ny..(ix + 1) * ny].copy_from_slice(&row_c);
    }

    // 1D DCT-I along every column (x-axis).
    let mut coeffs = vec![0.0_f64; nx * ny];
    let mut col_buf = vec![0.0_f64; nx];

    for jy in 0..ny {
        for ix in 0..nx {
            col_buf[ix] = tmp[ix * ny + jy];
        }

        let col_c = values_to_cheb_coeffs(&col_buf);

        for ix in 0..nx {
            coeffs[ix * ny + jy] = col_c[ix];
        }
    }

    coeffs
}

impl ChebFun2D {
    /// Construct directly from a row-major `nx × ny` Chebyshev coefficient matrix.
    ///
    /// # Errors
    ///
    /// Rejects invalid domains, zero dimensions, mismatched lengths, or non-finite entries.
    pub fn from_coeffs(
        x_domain: (f64, f64),
        y_domain: (f64, f64),
        nx: usize,
        ny: usize,
        coeffs: Vec<f64>,
    ) -> Result<Self, Error> {
        validate_interval(x_domain.0, x_domain.1)?;
        validate_interval(y_domain.0, y_domain.1)?;

        if nx == 0 || ny == 0 {
            return Err(Error::Shape);
        }

        let expected = nx.checked_mul(ny).ok_or(Error::Shape)?;

        if coeffs.len() != expected {
            return Err(Error::SampleCount {
                expected,
                actual: coeffs.len(),
            });
        }

        if let Some(index) = coeffs.iter().position(|c| !c.is_finite()) {
            return Err(Error::NonFiniteSample { index });
        }

        Ok(Self {
            x_domain,
            y_domain,
            nx,
            ny,
            coeffs,
        })
    }

    /// Adaptively construct a 2D Chebyshev surface approximating `f(x, y)` on
    /// `x_domain × y_domain` to relative tolerance `tol`, automatically refining
    /// $n_x$ and $n_y$ independently and chopping trailing modes.
    ///
    /// # Errors
    ///
    /// Rejects invalid domains, `tol <= 0`, or non-finite samples.
    pub fn from_fn(
        x_domain: (f64, f64),
        y_domain: (f64, f64),
        tol: f64,
        mut f: impl FnMut(f64, f64) -> f64,
    ) -> Result<Self, Error> {
        validate_interval(x_domain.0, x_domain.1)?;
        validate_interval(y_domain.0, y_domain.1)?;

        if !tol.is_finite() || tol <= 0.0 {
            return Err(Error::NonFinite);
        }

        let mut mx = 8_usize;
        let mut my = 8_usize;
        let max_m = 128_usize;

        let (final_coeffs, final_nx, final_ny) = loop {
            let nx = mx + 1;
            let ny = my + 1;
            let mut vals = vec![0.0_f64; nx * ny];

            for ix in 0..nx {
                let x = map_unit_to_domain(x_domain.0, x_domain.1, lobatto_unit_node(ix, nx));

                for jy in 0..ny {
                    let y = map_unit_to_domain(y_domain.0, y_domain.1, lobatto_unit_node(jy, ny));
                    let v = f(x, y);

                    if !v.is_finite() {
                        return Err(Error::NonFiniteSample {
                            index: ix * ny + jy,
                        });
                    }

                    vals[ix * ny + jy] = v;
                }
            }

            let coeffs = values_2d_to_cheb_coeffs(nx, ny, &vals);
            let vscale = coeffs
                .iter()
                .fold(0.0_f64, |acc, &c| acc.max(c.abs()))
                .max(1.0);

            // Check tail decay along x (last 2 rows) and y (last 2 cols) independently.
            let x_tail = coeffs[(nx - 2) * ny..]
                .iter()
                .fold(0.0_f64, |acc, &c| acc.max(c.abs()));
            let mut y_tail = 0.0_f64;

            for ix in 0..nx {
                y_tail = y_tail
                    .max(coeffs[ix * ny + (ny - 2)].abs())
                    .max(coeffs[ix * ny + (ny - 1)].abs());
            }

            let x_ok = x_tail <= tol * vscale || mx >= max_m;
            let y_ok = y_tail <= tol * vscale || my >= max_m;

            if x_ok && y_ok {
                break (coeffs, nx, ny);
            }

            if !x_ok {
                mx *= 2;
            }

            if !y_ok {
                my *= 2;
            }
        };

        // Trim insignificant trailing x-rows and y-columns.
        let vscale = final_coeffs
            .iter()
            .fold(0.0_f64, |acc, &c| acc.max(c.abs()))
            .max(1e-300);
        let cutoff = tol * vscale;

        let mut trim_nx = final_nx;

        while trim_nx > 1
            && final_coeffs[(trim_nx - 1) * final_ny..trim_nx * final_ny]
                .iter()
                .all(|&c| c.abs() <= cutoff)
        {
            trim_nx -= 1;
        }

        let mut trim_ny = final_ny;

        while trim_ny > 1
            && (0..trim_nx).all(|ix| final_coeffs[ix * final_ny + (trim_ny - 1)].abs() <= cutoff)
        {
            trim_ny -= 1;
        }

        let mut trimmed = Vec::with_capacity(trim_nx * trim_ny);

        for ix in 0..trim_nx {
            trimmed.extend_from_slice(&final_coeffs[ix * final_ny..ix * final_ny + trim_ny]);
        }

        Self::from_coeffs(x_domain, y_domain, trim_nx, trim_ny, trimmed)
    }

    /// X-axis domain `(ax, bx)`.
    #[inline]
    #[must_use]
    pub const fn x_domain(&self) -> (f64, f64) {
        self.x_domain
    }

    /// Y-axis domain `(ay, by)`.
    #[inline]
    #[must_use]
    pub const fn y_domain(&self) -> (f64, f64) {
        self.y_domain
    }

    /// Number of Chebyshev modes `(nx, ny)` along x and y.
    #[inline]
    #[must_use]
    pub const fn shape(&self) -> (usize, usize) {
        (self.nx, self.ny)
    }

    /// Borrow raw row-major `nx * ny` Chebyshev coefficients.
    #[inline]
    #[must_use]
    pub fn coefficients(&self) -> &[f64] {
        &self.coeffs
    }

    /// Evaluate $f(x, y)$ via nested 2D Clenshaw recurrence without heap allocation.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonFinite`] for non-finite inputs and [`Error::Outside`] if outside domain.
    pub fn eval(&self, x: f64, y: f64) -> Result<f64, Error> {
        if !x.is_finite() || !y.is_finite() {
            return Err(Error::NonFinite);
        }

        if x < self.x_domain.0 || x > self.x_domain.1 || y < self.y_domain.0 || y > self.y_domain.1
        {
            return Err(Error::Outside);
        }

        // Clenshaw along x where each coefficient is evaluated along y via Clenshaw.
        let (ax, bx) = self.x_domain;
        let (ay, by) = self.y_domain;
        let tx = (2.0 * x - (ax + bx)) / (bx - ax);
        let two_tx = 2.0 * tx;

        let mut b_k1 = 0.0_f64;
        let mut b_k2 = 0.0_f64;

        for ix in (1..self.nx).rev() {
            let row = &self.coeffs[ix * self.ny..(ix + 1) * self.ny];
            let c_ix = chebyshev_eval_on(row, ay, by, y);
            let b_k = two_tx.mul_add(b_k1, c_ix - b_k2);
            b_k2 = b_k1;
            b_k1 = b_k;
        }

        let c0 = chebyshev_eval_on(&self.coeffs[0..self.ny], ay, by, y);

        Ok(tx.mul_add(b_k1, c0 - b_k2))
    }

    /// Exact partial derivative $\partial f / \partial x$.
    #[must_use]
    pub fn diff_x(&self) -> Self {
        if self.nx <= 1 {
            return Self {
                x_domain: self.x_domain,
                y_domain: self.y_domain,
                nx: 1,
                ny: 1,
                coeffs: vec![0.0],
            };
        }

        let scale = 2.0 / (self.x_domain.1 - self.x_domain.0);
        let out_nx = self.nx - 1;
        let mut out = vec![0.0_f64; out_nx * self.ny];

        for jy in 0..self.ny {
            out[(out_nx - 1) * self.ny + jy] =
                2.0 * ((self.nx - 1) as f64) * self.coeffs[(self.nx - 1) * self.ny + jy];

            for k in (1..=(self.nx - 2)).rev() {
                let next2 = if k + 1 < out_nx {
                    out[(k + 1) * self.ny + jy]
                } else {
                    0.0
                };
                out[(k - 1) * self.ny + jy] =
                    next2 + 2.0 * (k as f64) * self.coeffs[k * self.ny + jy];
            }

            out[jy] *= 0.5;
        }

        for c in &mut out {
            *c *= scale;
        }

        Self {
            x_domain: self.x_domain,
            y_domain: self.y_domain,
            nx: out_nx,
            ny: self.ny,
            coeffs: out,
        }
    }

    /// Exact partial derivative $\partial f / \partial y$.
    #[must_use]
    pub fn diff_y(&self) -> Self {
        if self.ny <= 1 {
            return Self {
                x_domain: self.x_domain,
                y_domain: self.y_domain,
                nx: 1,
                ny: 1,
                coeffs: vec![0.0],
            };
        }

        let scale = 2.0 / (self.y_domain.1 - self.y_domain.0);
        let out_ny = self.ny - 1;
        let mut out = vec![0.0_f64; self.nx * out_ny];

        for ix in 0..self.nx {
            let row = &self.coeffs[ix * self.ny..(ix + 1) * self.ny];
            let out_row = &mut out[ix * out_ny..(ix + 1) * out_ny];

            out_row[out_ny - 1] = 2.0 * ((self.ny - 1) as f64) * row[self.ny - 1];

            for k in (1..=(self.ny - 2)).rev() {
                let next2 = if k + 1 < out_ny { out_row[k + 1] } else { 0.0 };
                out_row[k - 1] = next2 + 2.0 * (k as f64) * row[k];
            }

            out_row[0] *= 0.5;
        }

        for c in &mut out {
            *c *= scale;
        }

        Self {
            x_domain: self.x_domain,
            y_domain: self.y_domain,
            nx: self.nx,
            ny: out_ny,
            coeffs: out,
        }
    }

    /// Exact 2D spectral Laplacian $\nabla^2 f = f_{xx} + f_{yy}$.
    #[must_use]
    pub fn laplacian(&self) -> Self {
        let fxx = self.diff_x().diff_x();
        let fyy = self.diff_y().diff_y();
        let nx = fxx.nx.max(fyy.nx);
        let ny = fxx.ny.max(fyy.ny);
        let mut coeffs = vec![0.0_f64; nx * ny];

        for ix in 0..fxx.nx {
            for jy in 0..fxx.ny {
                coeffs[ix * ny + jy] += fxx.coeffs[ix * fxx.ny + jy];
            }
        }

        for ix in 0..fyy.nx {
            for jy in 0..fyy.ny {
                coeffs[ix * ny + jy] += fyy.coeffs[ix * fyy.ny + jy];
            }
        }

        Self {
            x_domain: self.x_domain,
            y_domain: self.y_domain,
            nx,
            ny,
            coeffs,
        }
    }

    /// Exact 2D definite integral $\int_{a_x}^{b_x} \int_{a_y}^{b_y} f(x, y) \, dy \, dx$.
    #[must_use]
    pub fn integrate_2d(&self) -> f64 {
        let half_x = 0.5 * (self.x_domain.1 - self.x_domain.0);
        let half_y = 0.5 * (self.y_domain.1 - self.y_domain.0);
        let mut total = 0.0_f64;

        for ix in (0..self.nx).step_by(2) {
            let ixf = ix as f64;
            let wx = 2.0 / (1.0 - ixf * ixf);
            let mut row_sum = 0.0_f64;

            for jy in (0..self.ny).step_by(2) {
                let jyf = jy as f64;
                let wy = 2.0 / (1.0 - jyf * jyf);
                row_sum += self.coeffs[ix * self.ny + jy] * wy;
            }

            total += wx * row_sum;
        }

        half_x * half_y * total
    }
}

/// Solve the quasi-upper-triangular Sylvester equation $A X + X B^\top = C$
/// where `A` (`mx × mx`) and `B` (`my × my`) are real Schur matrices (Bartels–Stewart
/// backward substitution handling both $1 \times 1$ and $2 \times 2$ blocks).
fn solve_schur_sylvester(
    mx: usize,
    my: usize,
    a: &[f64],
    b: &[f64],
    c_in: &[f64],
) -> Result<Vec<f64>, Error> {
    let mut x = c_in.to_vec();

    let is_sub_nonzero = |n: usize, m: &[f64], idx: usize| -> bool {
        if idx == 0 {
            return false;
        }

        let s = m[(idx - 1) * n + (idx - 1)].abs() + m[idx * n + idx].abs() + 1.0;
        m[idx * n + (idx - 1)].abs() > 1e-13 * s
    };

    // Walk columns j of X from my-1 down to 0 (upper triangular B^T is lower triangular!).
    let mut j_hi = my;

    while j_hi > 0 {
        let jb = if j_hi >= 2 && is_sub_nonzero(my, b, j_hi - 1) {
            2
        } else {
            1
        };
        let j0 = j_hi - jb;

        // Walk rows i of X from mx-1 down to 0.
        let mut i_hi = mx;

        while i_hi > 0 {
            let ib = if i_hi >= 2 && is_sub_nonzero(mx, a, i_hi - 1) {
                2
            } else {
                1
            };
            let i0 = i_hi - ib;

            // Compute RHS for (ib x jb) block at (i0..i0+ib, j0..j0+jb).
            let mut rhs = [0.0_f64; 4];

            for r in 0..ib {
                for c in 0..jb {
                    let mut v = x[(i0 + r) * my + (j0 + c)];

                    for k in i_hi..mx {
                        v -= a[(i0 + r) * mx + k] * x[k * my + (j0 + c)];
                    }

                    for l in j_hi..my {
                        v -= x[(i0 + r) * my + l] * b[(j0 + c) * my + l];
                    }

                    rhs[r * jb + c] = v;
                }
            }

            let dim = ib * jb;

            if dim == 1 {
                let denom = a[i0 * mx + i0] + b[j0 * my + j0];

                if denom.abs() <= 1e-14 {
                    return Err(Error::Shape);
                }

                x[i0 * my + j0] = rhs[0] / denom;
            } else {
                // Build tiny (dim x dim) Kronecker linear system (dim in {2, 4}):
                // sum_p A[r, p] X[p, c] + sum_q X[r, q] B[c, q] = rhs[r, c].
                let mut k_mat = [0.0_f64; 16];

                for r in 0..ib {
                    for c in 0..jb {
                        let eq = r * jb + c;

                        for p in 0..ib {
                            let var = p * jb + c;
                            k_mat[eq * dim + var] += a[(i0 + r) * mx + (i0 + p)];
                        }

                        for q in 0..jb {
                            let var = r * jb + q;
                            k_mat[eq * dim + var] += b[(j0 + c) * my + (j0 + q)];
                        }
                    }
                }

                let sol = solve_linear_system(dim, &k_mat[..dim * dim], &rhs[..dim])?;

                for r in 0..ib {
                    for c in 0..jb {
                        x[(i0 + r) * my + (j0 + c)] = sol[r * jb + c];
                    }
                }
            }

            i_hi = i0;
        }

        j_hi = j0;
    }

    Ok(x)
}

/// Solve the 2D Dirichlet Helmholtz / Poisson boundary-value PDE on
/// `x_domain × y_domain` to spectral precision `tol` via Bartels–Stewart
/// Schur-Sylvester Chebyshev–Lobatto collocation in $O(N^3)$ time:
///
/// $$u_{xx}(x, y) + u_{yy}(x, y) + \lambda \, u(x, y) = f(x, y), \qquad u|_{\partial \Omega} = g(x, y)$$
///
/// Pass `lambda = 0.0` for the Poisson equation $\nabla^2 u = f$.
///
/// # Errors
///
/// Rejects invalid domains, non-finite `lambda`/`tol`, singular resonances
/// ($\lambda$ matching a Dirichlet Laplacian eigenvalue), or non-finite samples.
pub fn solve_bvp_2d(
    x_domain: (f64, f64),
    y_domain: (f64, f64),
    lambda: f64,
    tol: f64,
    mut rhs_f: impl FnMut(f64, f64) -> f64,
    mut boundary_g: impl FnMut(f64, f64) -> f64,
) -> Result<ChebFun2D, Error> {
    validate_interval(x_domain.0, x_domain.1)?;
    validate_interval(y_domain.0, y_domain.1)?;

    if !lambda.is_finite() || !tol.is_finite() || tol <= 0.0 {
        return Err(Error::NonFinite);
    }

    let mut last_result = None;

    for &m in &[12_usize, 20, 32, 48] {
        let n = m + 1;
        let mi = n - 2; // interior nodes per axis

        let d1x = chebyshev_diff_matrix(n, x_domain.0, x_domain.1);
        let d2x = mat_mul_sq(n, &d1x, &d1x);
        let d1y = chebyshev_diff_matrix(n, y_domain.0, y_domain.1);
        let d2y = mat_mul_sq(n, &d1y, &d1y);

        let x_nodes: Vec<f64> = (0..n)
            .map(|i| map_unit_to_domain(x_domain.0, x_domain.1, lobatto_unit_node(i, n)))
            .collect();
        let y_nodes: Vec<f64> = (0..n)
            .map(|j| map_unit_to_domain(y_domain.0, y_domain.1, lobatto_unit_node(j, n)))
            .collect();

        // Full grid u with boundary values populated on all 4 edges.
        let mut u_grid = vec![0.0_f64; n * n];

        for i in 0..n {
            for j in 0..n {
                if i == 0 || i + 1 == n || j == 0 || j + 1 == n {
                    let g = boundary_g(x_nodes[i], y_nodes[j]);

                    if !g.is_finite() {
                        return Err(Error::NonFinite);
                    }

                    u_grid[i * n + j] = g;
                }
            }
        }

        // Interior operators A = D2x_int + lambda * I, B = D2y_int.
        let mut a_int = vec![0.0_f64; mi * mi];
        let mut b_int = vec![0.0_f64; mi * mi];

        for i in 0..mi {
            for j in 0..mi {
                a_int[i * mi + j] = d2x[(i + 1) * n + (j + 1)];
                b_int[i * mi + j] = d2y[(i + 1) * n + (j + 1)];
            }

            a_int[i * mi + i] += lambda;
        }

        // Interior RHS adjusted for boundary Dirichlet contributions.
        let mut rhs_int = vec![0.0_f64; mi * mi];

        for i in 0..mi {
            let gi = i + 1;

            for j in 0..mi {
                let gj = j + 1;
                let fval = rhs_f(x_nodes[gi], y_nodes[gj]);

                if !fval.is_finite() {
                    return Err(Error::NonFinite);
                }

                let bx =
                    d2x[gi * n] * u_grid[gj] + d2x[gi * n + (n - 1)] * u_grid[(n - 1) * n + gj];
                let by =
                    d2y[gj * n] * u_grid[gi * n] + d2y[gj * n + (n - 1)] * u_grid[gi * n + (n - 1)];

                rhs_int[i * mi + j] = fval - bx - by;
            }
        }

        // Real Schur decompositions A = Qx Tx Qx^T, B = Qy Ty Qy^T.
        let (tx, qx) = real_schur_decomposition(mi, &a_int)?;
        let (ty, qy) = real_schur_decomposition(mi, &b_int)?;

        // Transform RHS: R_tilde = Qx^T * rhs_int * Qy.
        let mut tmp = vec![0.0_f64; mi * mi];

        for i in 0..mi {
            for k in 0..mi {
                let qki = qx[k * mi + i];

                for j in 0..mi {
                    tmp[i * mi + j] += qki * rhs_int[k * mi + j];
                }
            }
        }

        let mut rhs_tilde = vec![0.0_f64; mi * mi];

        for i in 0..mi {
            for k in 0..mi {
                let tik = tmp[i * mi + k];

                for j in 0..mi {
                    rhs_tilde[i * mi + j] += tik * qy[k * mi + j];
                }
            }
        }

        // Solve Tx * U_tilde + U_tilde * Ty^T = R_tilde.
        let u_tilde = solve_schur_sylvester(mi, mi, &tx, &ty, &rhs_tilde)?;

        // Transform back: U_int = Qx * U_tilde * Qy^T.
        tmp.fill(0.0);

        for i in 0..mi {
            for k in 0..mi {
                let qik = qx[i * mi + k];

                for j in 0..mi {
                    tmp[i * mi + j] += qik * u_tilde[k * mi + j];
                }
            }
        }

        for i in 0..mi {
            for j in 0..mi {
                let mut acc = 0.0_f64;

                for k in 0..mi {
                    acc += tmp[i * mi + k] * qy[j * mi + k];
                }

                u_grid[(i + 1) * n + (j + 1)] = acc;
            }
        }

        let coeffs = values_2d_to_cheb_coeffs(n, n, &u_grid);
        let vscale = coeffs
            .iter()
            .fold(0.0_f64, |acc, &c| acc.max(c.abs()))
            .max(1.0);
        let mut tail = 0.0_f64;

        for ix in 0..n {
            tail = tail
                .max(coeffs[ix * n + (n - 2)].abs())
                .max(coeffs[ix * n + (n - 1)].abs())
                .max(coeffs[(n - 2) * n + ix].abs())
                .max(coeffs[(n - 1) * n + ix].abs());
        }

        let fun = ChebFun2D::from_coeffs(x_domain, y_domain, n, n, coeffs)?;

        if tail <= tol * vscale {
            return Ok(fun);
        }

        last_result = Some(fun);
    }

    last_result.ok_or(Error::Shape)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chebfun1d_adaptive_calculus_and_colleague_global_roots() {
        // Oscillatory function f(x) = sin(12 x) + 0.3 cos(5 x) on [-1, 1].
        let f = ChebFun1D::from_fn(-1.0, 1.0, 1e-14, |x| {
            (12.0 * x).sin() + 0.3 * (5.0 * x).cos()
        })
        .unwrap();
        let g = ChebFun1D::from_fn(-1.0, 1.0, 1e-14, |x| (0.7 * x).exp()).unwrap();

        // Pointwise evaluation, derivative, integral, antiderivative, and product accuracy < 1e-13.
        let df = f.diff();
        let fg = f.mul(&g).unwrap();
        let int_f = f.integrate();
        let exact_int = 2.0 * 0.3 * (5.0_f64.sin() / 5.0);

        assert!((int_f - exact_int).abs() < 1e-14);

        let antideriv = f.cumsum();
        assert!(antideriv.eval(-1.0).unwrap().abs() < 1e-14);
        assert!((antideriv.eval(1.0).unwrap() - exact_int).abs() < 1e-14);

        for &x in &[-0.87_f64, -0.31, 0.14, 0.62, 0.95] {
            let exact_f = (12.0 * x).sin() + 0.3 * (5.0 * x).cos();
            let exact_df = 12.0 * (12.0 * x).cos() - 1.5 * (5.0 * x).sin();
            let exact_fg = exact_f * (0.7 * x).exp();

            assert!((f.eval(x).unwrap() - exact_f).abs() < 1e-13);
            assert!((df.eval(x).unwrap() - exact_df).abs() < 1e-12);
            assert!((fg.eval(x).unwrap() - exact_fg).abs() < 1e-13);
        }

        // Global colleague-matrix rootfinding on sin(25 x) over [-1, 1] (high-degree with subdivision!):
        // Exact roots are k * pi / 25 for k = -7..=7 -> 15 roots!
        let osc = ChebFun1D::from_fn(-1.0, 1.0, 1e-14, |x| (25.0 * x).sin()).unwrap();
        let roots = osc.roots().unwrap();

        assert_eq!(roots.len(), 15, "roots = {roots:?}");

        for (idx, &r) in roots.iter().enumerate() {
            let k = (idx as i32) - 7;
            let exact_r = (k as f64) * PI / 25.0;

            assert!(
                (r - exact_r).abs() < 1e-13,
                "root {idx}: got {r}, expected {exact_r}"
            );
        }
    }

    #[test]
    fn chebfun1d_solves_linear_and_nonlinear_bvps_to_1e_13() {
        // 1. Linear variable-coefficient Robin BVP on [0, 1]:
        //    u''(x) + x u'(x) - 2 u(x) = f(x) with exact u(x) = exp(x) * sin(2 x).
        let u_exact = |x: f64| x.exp() * (2.0 * x).sin();
        let du_exact = |x: f64| x.exp() * ((2.0 * x).sin() + 2.0 * (2.0 * x).cos());
        let d2u_exact = |x: f64| x.exp() * (-3.0 * (2.0 * x).sin() + 4.0 * (2.0 * x).cos());

        let bc_l = RobinBc::robin(1.0, 0.5, u_exact(0.0) + 0.5 * du_exact(0.0));
        let bc_r = RobinBc::dirichlet(u_exact(1.0));

        let sol_lin = solve_bvp_1d(
            0.0,
            1.0,
            bc_l,
            bc_r,
            1e-14,
            |_| 1.0,
            |x| x,
            |_| -2.0,
            |x| d2u_exact(x) + x * du_exact(x) - 2.0 * u_exact(x),
        )
        .unwrap();

        for i in 0..=20 {
            let x = (i as f64) / 20.0;
            let err = (sol_lin.eval(x).unwrap() - u_exact(x)).abs();
            assert!(err < 1e-13, "linear BVP error at x={x}: {err:.3e}");
        }

        // 2. Nonlinear Bratu / exponential BVP on [0, 1]:
        //    u'' = exp(u) - f(x) with exact manufactured solution u(x) = cos(pi x / 2) + 0.25 x^2.
        let un_exact = |x: f64| (0.5 * PI * x).cos() + 0.25 * x * x;
        let d2un_exact = |x: f64| -0.25 * PI * PI * (0.5 * PI * x).cos() + 0.5;

        let sol_nl = solve_nonlinear_bvp_1d(
            0.0,
            1.0,
            RobinBc::dirichlet(un_exact(0.0)),
            RobinBc::dirichlet(un_exact(1.0)),
            1e-13,
            25,
            |x| 1.0 - 0.75 * x,
            |x, u, _du| {
                let g = u.exp() + (d2un_exact(x) - un_exact(x).exp());
                (g, u.exp(), 0.0)
            },
        )
        .unwrap();

        for i in 0..=20 {
            let x = (i as f64) / 20.0;
            let err = (sol_nl.eval(x).unwrap() - un_exact(x)).abs();
            assert!(err < 1e-13, "nonlinear BVP error at x={x}: {err:.3e}");
        }
    }

    #[test]
    fn chebfun2d_calculus_and_helmholtz_bvp_to_1e_13() {
        // 1. Adaptive 2D surface calculus on [-1, 1] x [0, 2].
        let f2 = ChebFun2D::from_fn((-1.0, 1.0), (0.0, 2.0), 1e-14, |x, y| {
            (1.3 * x).sin() * (0.8 * y).cos() + 0.5 * x * x * y
        })
        .unwrap();

        let fx = f2.diff_x();
        let fy = f2.diff_y();
        let lap = f2.laplacian();

        let int_2d = f2.integrate_2d();
        // Integral of sin(1.3 x) on [-1, 1] is 0; integral of 0.5 x^2 y on [-1, 1] x [0, 2] = 0.5 * (2/3) * 2 = 2/3.
        assert!((int_2d - 2.0 / 3.0).abs() < 1e-13);

        let (qx, qy) = (0.37_f64, 1.23_f64);
        let exact_fx = 1.3 * (1.3 * qx).cos() * (0.8 * qy).cos() + qx * qy;
        let exact_fy = -0.8 * (1.3 * qx).sin() * (0.8 * qy).sin() + 0.5 * qx * qx;
        let exact_lap = (-1.69 - 0.64) * (1.3 * qx).sin() * (0.8 * qy).cos() + qy;

        assert!((fx.eval(qx, qy).unwrap() - exact_fx).abs() < 1e-12);
        assert!((fy.eval(qx, qy).unwrap() - exact_fy).abs() < 1e-12);
        assert!((lap.eval(qx, qy).unwrap() - exact_lap).abs() < 1e-11);

        // 2. 2D Dirichlet Helmholtz PDE: u_xx + u_yy + 2.5 u = f on [0, 1] x [-1, 1]
        //    Exact u(x, y) = exp(0.6 x) * sin(1.5 y) + 0.4 x^2 y.
        let lambda = 2.5_f64;
        let u_exact = |x: f64, y: f64| (0.6 * x).exp() * (1.5 * y).sin() + 0.4 * x * x * y;
        let lap_u = |x: f64, y: f64| (0.36 - 2.25) * (0.6 * x).exp() * (1.5 * y).sin() + 0.8 * y;

        let sol = solve_bvp_2d(
            (0.0, 1.0),
            (-1.0, 1.0),
            lambda,
            1e-13,
            |x, y| lap_u(x, y) + lambda * u_exact(x, y),
            u_exact,
        )
        .unwrap();

        for ix in 0..=8 {
            for jy in 0..=8 {
                let x = (ix as f64) / 8.0;
                let y = -1.0 + 2.0 * (jy as f64) / 8.0;
                let err = (sol.eval(x, y).unwrap() - u_exact(x, y)).abs();
                assert!(err < 1e-13, "2D BVP error at ({x}, {y}): {err:.3e}");
            }
        }
    }

    #[test]
    fn chebfun_small_smoke_miri() {
        let f = ChebFun1D::from_fn(-1.0, 1.0, 1e-12, |x| x * x - 0.25).unwrap();
        let roots = f.roots().unwrap();

        assert_eq!(roots.len(), 2);
        assert!((roots[0] + 0.5).abs() < 1e-12);
        assert!((roots[1] - 0.5).abs() < 1e-12);
        assert!((f.integrate() - (2.0 / 3.0 - 0.5)).abs() < 1e-13);
    }
}

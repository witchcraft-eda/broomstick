use alloc::vec;
use alloc::vec::Vec;
use core::f64::consts::PI;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Arithmetic as _, Elementary as _, Float as _};

use crate::Error;

// ---------------------------------------------------------------------------
// Fast O(N log N) DCT-I for Chebyshev-Lobatto Nodes (N = 2^m + 1) & Linear Algebra
// ---------------------------------------------------------------------------

/// Validate a finite strictly increasing interval `(a, b)`.
pub(super) fn validate_interval(a: f64, b: f64) -> Result<(), Error> {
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
pub(super) fn lobatto_unit_node(j: usize, n: usize) -> f64 {
    if j == 0 {
        -1.0
    } else if j + 1 == n {
        1.0
    } else {
        -(PI * (j as f64) / ((n - 1) as f64)).cos()
    }
}

#[inline]
pub(super) fn map_unit_to_domain(a: f64, b: f64, t: f64) -> f64 {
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
pub(super) fn values_to_cheb_coeffs(values: &[f64]) -> Vec<f64> {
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
pub(super) fn chop_cheb_tail(coeffs: &mut Vec<f64>, tol: f64) {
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
pub(super) fn is_cheb_resolved(coeffs: &[f64], tol: f64) -> bool {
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
pub(super) fn solve_linear_system(n: usize, a_in: &[f64], b_in: &[f64]) -> Result<Vec<f64>, Error> {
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
pub(super) fn chebyshev_diff_matrix(n: usize, a: f64, b: f64) -> Vec<f64> {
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
pub(super) fn mat_mul_sq(n: usize, a: &[f64], b: &[f64]) -> Vec<f64> {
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
pub(super) fn real_schur_decomposition(
    n: usize,
    a_in: &[f64],
) -> Result<(Vec<f64>, Vec<f64>), Error> {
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
pub(super) fn real_eigenvalues_from_schur(n: usize, t: &[f64]) -> Vec<f64> {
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

/// Solve the quasi-upper-triangular Sylvester equation $A X + X B^\top = C$
/// where `A` (`mx × mx`) and `B` (`my × my`) are real Schur matrices (Bartels–Stewart
/// backward substitution handling both $1 \times 1$ and $2 \times 2$ blocks).
pub(super) fn solve_schur_sylvester(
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

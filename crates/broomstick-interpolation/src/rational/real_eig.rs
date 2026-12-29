//! Zero-allocation in-place real unsymmetric eigenvalue solver via Householder
//! upper-Hessenberg reduction and Francis implicit double-shift QR iteration
//! (Golub & Van Loan, §7.5).
//!
//! Preserves exact real / complex-conjugate eigenvalue pairing without complex
//! matrix arithmetic and performs **zero heap allocations** using caller-owned
//! scratch buffers.

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::Elementary as _;

/// Compute all eigenvalues of an `n × n` real matrix `h` (row-major, overwritten
/// in place) using scratch buffer `v_buf` (`len >= n`), writing real parts into
/// `out_re[0..n]` and imaginary parts into `out_im[0..n]`.
///
/// Real eigenvalues have `out_im[i] == 0.0`; complex-conjugate pairs appear
/// consecutively as `(re, +im)` followed by `(re, -im)` with `im > 0.0`.
/// Returns `true` if all eigenvalues are finite.
pub(super) fn real_eigenvalues_in_place(
    n: usize,
    h: &mut [f64],
    v_buf: &mut [f64],
    out_re: &mut [f64],
    out_im: &mut [f64],
) -> bool {
    if n == 0 {
        return true;
    }

    if n == 1 {
        out_re[0] = h[0];
        out_im[0] = 0.0;
        return h[0].is_finite();
    }

    reduce_to_hessenberg(n, h, v_buf);
    francis_qr_eigenvalues(n, h, out_re, out_im)
}

/// Reduce real `n × n` matrix `h` in place to upper Hessenberg form via
/// orthogonal Householder similarity transformations.
fn reduce_to_hessenberg(n: usize, h: &mut [f64], v_buf: &mut [f64]) {
    for k in 0..n.saturating_sub(2) {
        let m = n - k - 1;
        let mut scale = 0.0_f64;

        for i in (k + 1)..n {
            scale = scale.max(h[i * n + k].abs());
        }

        if scale == 0.0 || !scale.is_finite() {
            continue;
        }

        let inv_scale = 1.0 / scale;
        let mut sq = 0.0_f64;

        for idx in 0..m {
            let val = h[(k + 1 + idx) * n + k] * inv_scale;
            v_buf[idx] = val;
            sq += val * val;
        }

        let norm = sq.sqrt();
        let alpha = if v_buf[0] >= 0.0 { -norm } else { norm };
        let v0 = v_buf[0] - alpha;
        v_buf[0] = v0;

        let v_sq = (sq - (v0 + alpha) * (v0 + alpha)) + v0 * v0;

        if v_sq == 0.0 || !v_sq.is_finite() {
            continue;
        }

        let tau = 2.0 / v_sq;

        // Column k transforms directly to [scale * alpha, 0, ..., 0]^T.
        h[(k + 1) * n + k] = scale * alpha;

        for i in (k + 2)..n {
            h[i * n + k] = 0.0;
        }

        // Left multiply H[k+1..n, k+1..n] <- (I - tau v v^T) H[k+1..n, k+1..n].
        for j in (k + 1)..n {
            let mut dot = 0.0_f64;

            for idx in 0..m {
                dot += v_buf[idx] * h[(k + 1 + idx) * n + j];
            }

            let fac = tau * dot;

            for idx in 0..m {
                h[(k + 1 + idx) * n + j] -= fac * v_buf[idx];
            }
        }

        // Right multiply H[0..n, k+1..n] <- H[0..n, k+1..n] (I - tau v v^T).
        for i in 0..n {
            let mut dot = 0.0_f64;

            for idx in 0..m {
                dot += h[i * n + (k + 1 + idx)] * v_buf[idx];
            }

            let fac = tau * dot;

            for idx in 0..m {
                h[i * n + (k + 1 + idx)] -= fac * v_buf[idx];
            }
        }
    }
}

/// Extract eigenvalues of an upper-Hessenberg real matrix `h` (`n × n`) using
/// Francis implicit double-shift QR with Wilkinson / LAPACK exceptional shifts.
fn francis_qr_eigenvalues(n: usize, h: &mut [f64], out_re: &mut [f64], out_im: &mut [f64]) -> bool {
    let mut hi = n;
    let mut out_pos = 0_usize;
    let mut iter_block = 0_usize;
    let max_iters = 120 * n;
    let eps = f64::EPSILON;

    while hi > 0 {
        if hi == 1 {
            out_re[out_pos] = h[0];
            out_im[out_pos] = 0.0;
            out_pos += 1;
            break;
        }

        let q = hi - 1;

        // Check 1×1 bottom deflation.
        let sub1 = h[q * n + (q - 1)].abs();
        let diag1 = h[(q - 1) * n + (q - 1)].abs() + h[q * n + q].abs();

        if sub1 <= eps * diag1.max(1e-300) || iter_block >= max_iters {
            out_re[out_pos] = h[q * n + q];
            out_im[out_pos] = 0.0;
            out_pos += 1;
            hi -= 1;
            iter_block = 0;
            continue;
        }

        // Check 2×2 bottom deflation.
        let deflate_2x2 = if hi == 2 {
            true
        } else {
            let sub2 = h[(q - 1) * n + (q - 2)].abs();
            let diag2 = h[(q - 2) * n + (q - 2)].abs() + h[(q - 1) * n + (q - 1)].abs();
            sub2 <= eps * diag2.max(1e-300)
        };

        if deflate_2x2 {
            let a = h[(q - 1) * n + (q - 1)];
            let b = h[(q - 1) * n + q];
            let c = h[q * n + (q - 1)];
            let d = h[q * n + q];

            let tr = f64::midpoint(a, d);
            let half_diff = 0.5 * (a - d);
            let disc = half_diff * half_diff + b * c;

            if disc >= 0.0 {
                let s = disc.sqrt();
                out_re[out_pos] = tr + s;
                out_im[out_pos] = 0.0;
                out_re[out_pos + 1] = tr - s;
                out_im[out_pos + 1] = 0.0;
            } else {
                let im = (-disc).sqrt();
                out_re[out_pos] = tr;
                out_im[out_pos] = im;
                out_re[out_pos + 1] = tr;
                out_im[out_pos + 1] = -im;
            }

            out_pos += 2;
            hi -= 2;
            iter_block = 0;
            continue;
        }

        // Find active unreduced submatrix H[lo..=q, lo..=q] (guaranteed q - lo >= 2).
        let mut lo = q - 1;

        while lo > 0 {
            let sub = h[lo * n + (lo - 1)].abs();
            let diag = h[(lo - 1) * n + (lo - 1)].abs() + h[lo * n + lo].abs();

            if sub <= eps * diag.max(1e-300) {
                h[lo * n + (lo - 1)] = 0.0;
                break;
            }

            lo -= 1;
        }

        // Double-shift parameters (s = trace, t = det) with LAPACK exceptional shifts.
        let (s, t) = if iter_block > 0 && iter_block.is_multiple_of(10) {
            let w = h[q * n + (q - 1)].abs() + h[(q - 1) * n + (q - 2)].abs();
            (1.5 * w, w * w)
        } else {
            let a = h[(q - 1) * n + (q - 1)];
            let b = h[(q - 1) * n + q];
            let c = h[q * n + (q - 1)];
            let d = h[q * n + q];
            (a + d, a * d - b * c)
        };

        // First column of M = H^2 - s H + t I at top of active block.
        let h00 = h[lo * n + lo];
        let h01 = h[lo * n + (lo + 1)];
        let h10 = h[(lo + 1) * n + lo];
        let h11 = h[(lo + 1) * n + (lo + 1)];
        let h21 = h[(lo + 2) * n + (lo + 1)];

        let mut x = (h00 - s) * h00 + h01 * h10 + t;
        let mut y = h10 * (h00 + h11 - s);
        let mut z = h10 * h21;

        // Implicit Francis double-shift bulge chase across 3×3 Householder reflectors.
        for k in lo..=(q - 2) {
            if k > lo {
                x = h[k * n + (k - 1)];
                y = h[(k + 1) * n + (k - 1)];
                z = h[(k + 2) * n + (k - 1)];
            }

            let scale = x.abs() + y.abs() + z.abs();

            if scale == 0.0 || !scale.is_finite() {
                continue;
            }

            let sx = x / scale;
            let sy = y / scale;
            let sz = z / scale;
            let norm = (sx * sx + sy * sy + sz * sz).sqrt();
            let alpha = if sx >= 0.0 { -norm } else { norm };

            let v0 = sx - alpha;
            let v1 = sy;
            let v2 = sz;
            let v_sq = v0 * v0 + v1 * v1 + v2 * v2;

            if v_sq == 0.0 {
                continue;
            }

            let tau = 2.0 / v_sq;

            if k > lo {
                h[k * n + (k - 1)] = scale * alpha;
                h[(k + 1) * n + (k - 1)] = 0.0;
                h[(k + 2) * n + (k - 1)] = 0.0;
            }

            // Left multiply rows (k, k + 1, k + 2) across columns k..=q.
            for j in k..=q {
                let r0 = h[k * n + j];
                let r1 = h[(k + 1) * n + j];
                let r2 = h[(k + 2) * n + j];
                let fac = tau * (v0 * r0 + v1 * r1 + v2 * r2);

                h[k * n + j] = r0 - fac * v0;
                h[(k + 1) * n + j] = r1 - fac * v1;
                h[(k + 2) * n + j] = r2 - fac * v2;
            }

            // Right multiply columns (k, k + 1, k + 2) across rows lo..=min(k + 3, q).
            let row_end = (k + 3).min(q);

            for i in lo..=row_end {
                let c0 = h[i * n + k];
                let c1 = h[i * n + (k + 1)];
                let c2 = h[i * n + (k + 2)];
                let fac = tau * (c0 * v0 + c1 * v1 + c2 * v2);

                h[i * n + k] = c0 - fac * v0;
                h[i * n + (k + 1)] = c1 - fac * v1;
                h[i * n + (k + 2)] = c2 - fac * v2;
            }
        }

        // Final 2×2 Householder reflector clearing H[q, q - 2].
        let fx = h[(q - 1) * n + (q - 2)];
        let fy = h[q * n + (q - 2)];
        let fscale = fx.abs() + fy.abs();

        if fscale > 0.0 && fscale.is_finite() {
            let sx = fx / fscale;
            let sy = fy / fscale;
            let norm = (sx * sx + sy * sy).sqrt();
            let alpha = if sx >= 0.0 { -norm } else { norm };

            let v0 = sx - alpha;
            let v1 = sy;
            let v_sq = v0 * v0 + v1 * v1;

            if v_sq > 0.0 {
                let tau = 2.0 / v_sq;

                h[(q - 1) * n + (q - 2)] = fscale * alpha;
                h[q * n + (q - 2)] = 0.0;

                for j in (q - 1)..=q {
                    let r0 = h[(q - 1) * n + j];
                    let r1 = h[q * n + j];
                    let fac = tau * (v0 * r0 + v1 * r1);

                    h[(q - 1) * n + j] = r0 - fac * v0;
                    h[q * n + j] = r1 - fac * v1;
                }

                for i in lo..=q {
                    let c0 = h[i * n + (q - 1)];
                    let c1 = h[i * n + q];
                    let fac = tau * (c0 * v0 + c1 * v1);

                    h[i * n + (q - 1)] = c0 - fac * v0;
                    h[i * n + q] = c1 - fac * v1;
                }
            }
        }

        iter_block += 1;
    }

    out_pos == n
        && out_re[..n].iter().all(|v| v.is_finite())
        && out_im[..n].iter().all(|v| v.is_finite())
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::*;

    #[test]
    fn francis_qr_recovers_mixed_real_and_complex_conjugate_eigenvalues() {
        // Construct a 5×5 real matrix with known eigenvalues:
        // -2.0, -5.0, -0.5 ± 3.0i, -1.25 via orthogonal similarity Q A Q^T.
        let n = 5_usize;
        let mut a = vec![0.0_f64; n * n];
        a[0] = -2.0;
        a[6] = -5.0;
        a[12] = -0.5;
        a[13] = 3.0;
        a[17] = -3.0;
        a[18] = -0.5;
        a[24] = -1.25;

        // Apply a nontrivial Householder similarity H A H with v = [1, 2, -1, 3, -2].
        let v = [1.0_f64, 2.0, -1.0, 3.0, -2.0];
        let tau = 2.0 / v.iter().map(|x| x * x).sum::<f64>();

        for j in 0..n {
            let dot: f64 = (0..n).map(|i| v[i] * a[i * n + j]).sum();

            for i in 0..n {
                a[i * n + j] -= tau * dot * v[i];
            }
        }

        for i in 0..n {
            let dot: f64 = (0..n).map(|j| a[i * n + j] * v[j]).sum();

            for j in 0..n {
                a[i * n + j] -= tau * dot * v[j];
            }
        }

        let mut v_buf = vec![0.0_f64; n];
        let mut re = vec![0.0_f64; n];
        let mut im = vec![0.0_f64; n];

        assert!(real_eigenvalues_in_place(
            n, &mut a, &mut v_buf, &mut re, &mut im
        ));

        let expected = [
            (-5.0_f64, 0.0_f64),
            (-2.0, 0.0),
            (-1.25, 0.0),
            (-0.5, 3.0),
            (-0.5, -3.0),
        ];

        for &(er, ei) in &expected {
            let best = (0..n)
                .map(|k| ((re[k] - er).powi(2) + (im[k] - ei).powi(2)).sqrt())
                .fold(f64::INFINITY, f64::min);

            assert!(
                best < 1e-12,
                "missing eigenvalue ({er}, {ei}), best err={best:e}"
            );
        }
    }
}

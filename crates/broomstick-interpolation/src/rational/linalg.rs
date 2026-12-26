use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Arithmetic as _, Elementary as _, Float as _};

use super::{C64, PoleResidue};

/// Smallest right singular vector of complex `m × n` matrix `a` (row-major),
/// computed via thin Householder QR (when `m > n`) followed by one-sided Jacobi SVD.
/// Avoids squaring $\kappa(A)$ and achieves full binary64 precision even on exact
/// rank-deficient rational Loewner matrices.
pub(crate) fn smallest_right_singular_vector(m: usize, n: usize, a_in: &[C64]) -> Vec<C64> {
    if n == 0 {
        return Vec::new();
    }

    if n == 1 {
        return vec![C64::ONE];
    }

    // Step 1: If m > n, reduce A to upper-triangular R (n × n) via Householder QR.
    let (rows, mut b) = if m > n {
        let mut work = a_in.to_vec();

        for k in 0..n {
            // Compute norm of column k below row k.
            let mut col_sq = 0.0_f64;

            for i in k..m {
                col_sq += work[i * n + k].abs_sq();
            }

            let norm = col_sq.sqrt();

            if norm == 0.0 || !norm.is_finite() {
                continue;
            }

            let x0 = work[k * n + k];
            let x0_abs = x0.abs();
            let alpha = if x0_abs == 0.0 {
                C64::from_re(-norm)
            } else {
                x0.scale(-norm / x0_abs)
            };

            let v0 = x0.sub(alpha);
            let mut v_sq = v0.abs_sq();

            for i in (k + 1)..m {
                v_sq += work[i * n + k].abs_sq();
            }

            if v_sq == 0.0 {
                continue;
            }

            let tau = 2.0 / v_sq;
            work[k * n + k] = alpha;

            for j in (k + 1)..n {
                let mut dot = v0.conj().mul(work[k * n + j]);

                for i in (k + 1)..m {
                    dot = dot.add(work[i * n + k].conj().mul(work[i * n + j]));
                }

                let factor = dot.scale(tau);
                work[k * n + j] = work[k * n + j].sub(v0.mul(factor));

                for i in (k + 1)..m {
                    let vi = work[i * n + k];
                    work[i * n + j] = work[i * n + j].sub(vi.mul(factor));
                }
            }

            for i in (k + 1)..m {
                work[i * n + k] = C64::ZERO;
            }
        }

        // Extract top n × n upper triangle R.
        let mut r_mat = vec![C64::ZERO; n * n];

        for i in 0..n {
            for j in i..n {
                r_mat[i * n + j] = work[i * n + j];
            }
        }

        (n, r_mat)
    } else {
        (m, a_in.to_vec())
    };

    // Step 2: One-sided Jacobi SVD on `rows × n` matrix `b`:
    // Maintain `b = R * V` and unitary `V` (`n × n`), orthogonalizing pairs of columns (p, q).
    let mut v = vec![C64::ZERO; n * n];

    for i in 0..n {
        v[i * n + i] = C64::ONE;
    }

    let max_sweeps = 40_usize;

    for _sweep in 0..max_sweeps {
        let mut converged = true;

        for p in 0..n {
            for q in (p + 1)..n {
                let mut app = 0.0_f64;
                let mut aqq = 0.0_f64;
                let mut apq = C64::ZERO;

                for i in 0..rows {
                    let bp = b[i * n + p];
                    let bq = b[i * n + q];
                    app += bp.abs_sq();
                    aqq += bq.abs_sq();
                    apq = apq.add(bp.conj().mul(bq));
                }

                let off = apq.abs();

                if off <= 1e-15 * (app * aqq).sqrt() {
                    continue;
                }

                converged = false;

                // Phase factor e^{i phi} = apq / |apq| makes off-diagonal real positive.
                let phase = apq.scale(1.0 / off);
                let tau = (aqq - app) / (2.0 * off);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                // Apply unitary 2×2 right rotation:
                // [bp', bq'] = [bp, bq] * [[c, s * phase], [-s * conj(phase), c]]
                let s_ph = phase.scale(s);
                let s_ph_conj = phase.conj().scale(s);

                for i in 0..rows {
                    let bp = b[i * n + p];
                    let bq = b[i * n + q];
                    b[i * n + p] = bp.scale(c).sub(bq.mul(s_ph_conj));
                    b[i * n + q] = bp.mul(s_ph).add(bq.scale(c));
                }

                for i in 0..n {
                    let vp = v[i * n + p];
                    let vq = v[i * n + q];
                    v[i * n + p] = vp.scale(c).sub(vq.mul(s_ph_conj));
                    v[i * n + q] = vp.mul(s_ph).add(vq.scale(c));
                }
            }
        }

        if converged {
            break;
        }
    }

    // Pick column of V corresponding to the smallest column norm of B.
    let mut best_col = 0_usize;
    let mut best_norm_sq = f64::INFINITY;

    for col in 0..n {
        let mut sq = 0.0_f64;

        for i in 0..rows {
            sq += b[i * n + col].abs_sq();
        }

        if sq < best_norm_sq {
            best_norm_sq = sq;
            best_col = col;
        }
    }

    let mut vec_out = vec![C64::ZERO; n];

    for i in 0..n {
        vec_out[i] = v[i * n + best_col];
    }

    // Normalize unit length.
    let norm = vec_out.iter().map(|c| c.abs_sq()).sum::<f64>().sqrt();

    if norm > 0.0 {
        for c in &mut vec_out {
            *c = c.scale(1.0 / norm);
        }
    }

    vec_out
}

/// Complex QR least-squares solver for overdetermined `m × n` system `A x ≈ rhs`
/// (`m >= n`), returning `None` if rank-deficient.
pub(super) fn solve_complex_ls(
    m: usize,
    n: usize,
    a_in: &[C64],
    rhs_in: &[C64],
) -> Option<Vec<C64>> {
    if n == 0 || m < n {
        return None;
    }

    let mut a = a_in.to_vec();
    let mut rhs = rhs_in.to_vec();

    for k in 0..n {
        let mut col_sq = 0.0_f64;

        for i in k..m {
            col_sq += a[i * n + k].abs_sq();
        }

        let norm = col_sq.sqrt();

        if !norm.is_finite() || norm <= 1e-300 {
            return None;
        }

        let x0 = a[k * n + k];
        let x0_abs = x0.abs();
        let alpha = if x0_abs == 0.0 {
            C64::from_re(-norm)
        } else {
            x0.scale(-norm / x0_abs)
        };

        let v0 = x0.sub(alpha);
        let mut v_sq = v0.abs_sq();

        for i in (k + 1)..m {
            v_sq += a[i * n + k].abs_sq();
        }

        if v_sq == 0.0 {
            continue;
        }

        let tau = 2.0 / v_sq;
        a[k * n + k] = alpha;

        for j in (k + 1)..n {
            let mut dot = v0.conj().mul(a[k * n + j]);

            for i in (k + 1)..m {
                dot = dot.add(a[i * n + k].conj().mul(a[i * n + j]));
            }

            let factor = dot.scale(tau);
            a[k * n + j] = a[k * n + j].sub(v0.mul(factor));

            for i in (k + 1)..m {
                let vi = a[i * n + k];
                a[i * n + j] = a[i * n + j].sub(vi.mul(factor));
            }
        }

        let mut rdot = v0.conj().mul(rhs[k]);

        for i in (k + 1)..m {
            rdot = rdot.add(a[i * n + k].conj().mul(rhs[i]));
        }

        let rfac = rdot.scale(tau);
        rhs[k] = rhs[k].sub(v0.mul(rfac));

        for i in (k + 1)..m {
            let vi = a[i * n + k];
            rhs[i] = rhs[i].sub(vi.mul(rfac));
        }

        for i in (k + 1)..m {
            a[i * n + k] = C64::ZERO;
        }
    }

    let mut x = vec![C64::ZERO; n];

    for k in (0..n).rev() {
        let diag = a[k * n + k];

        if diag.abs() <= 1e-14 {
            return None;
        }

        let mut s = rhs[k];

        for j in (k + 1)..n {
            s = s.sub(a[k * n + j].mul(x[j]));
        }

        let val = s.div(diag);

        if !val.is_finite() {
            return None;
        }

        x[k] = val;
    }

    Some(x)
}

/// All complex eigenvalues of an `n × n` matrix via Householder Hessenberg
/// reduction + shifted QR iteration with Wilkinson shifts.
fn complex_eigenvalues(n: usize, mat_in: &[C64]) -> Vec<C64> {
    if n == 0 {
        return Vec::new();
    }

    if n == 1 {
        return vec![mat_in[0]];
    }

    let mut h = mat_in.to_vec();

    // Step 1: Reduce H to upper Hessenberg form H <- Q^* H Q.
    for k in 0..(n.saturating_sub(2)) {
        let mut sq = 0.0_f64;

        for i in (k + 1)..n {
            sq += h[i * n + k].abs_sq();
        }

        let norm = sq.sqrt();

        if norm == 0.0 || !norm.is_finite() {
            continue;
        }

        let x0 = h[(k + 1) * n + k];
        let x0_abs = x0.abs();
        let alpha = if x0_abs == 0.0 {
            C64::from_re(-norm)
        } else {
            x0.scale(-norm / x0_abs)
        };

        let mut v = vec![C64::ZERO; n - k - 1];
        v[0] = x0.sub(alpha);

        for i in (k + 2)..n {
            v[i - k - 1] = h[i * n + k];
        }

        let v_sq: f64 = v.iter().map(|c| c.abs_sq()).sum();

        if v_sq == 0.0 {
            continue;
        }

        let tau = 2.0 / v_sq;

        // Left multiply H[k+1..n, k..n] <- (I - tau v v^*) H[k+1..n, k..n].
        for j in k..n {
            let mut dot = C64::ZERO;

            for (idx, &vi) in v.iter().enumerate() {
                dot = dot.add(vi.conj().mul(h[(k + 1 + idx) * n + j]));
            }

            let fac = dot.scale(tau);

            for (idx, &vi) in v.iter().enumerate() {
                let row = k + 1 + idx;
                h[row * n + j] = h[row * n + j].sub(vi.mul(fac));
            }
        }

        // Right multiply H[0..n, k+1..n] <- H[0..n, k+1..n] (I - tau v v^*).
        for i in 0..n {
            let mut dot = C64::ZERO;

            for (idx, &vi) in v.iter().enumerate() {
                dot = dot.add(h[i * n + (k + 1 + idx)].mul(vi));
            }

            let fac = dot.scale(tau);

            for (idx, &vi) in v.iter().enumerate() {
                let col = k + 1 + idx;
                h[i * n + col] = h[i * n + col].sub(fac.mul(vi.conj()));
            }
        }

        for i in (k + 2)..n {
            h[i * n + k] = C64::ZERO;
        }
    }

    // Step 2: Shifted Hessenberg QR iteration with deflation.
    let mut eigs = Vec::with_capacity(n);
    let mut hi = n;
    let mut iter_on_block = 0_usize;
    let max_iters = 60 * n;
    let mut cs = vec![0.0_f64; n];
    let mut sn = vec![C64::ZERO; n];

    while hi > 0 {
        if hi == 1 {
            eigs.push(h[0]);
            break;
        }

        // Check for deflation on subdiagonal h[hi - 1, hi - 2].
        let sub = h[(hi - 1) * n + (hi - 2)].abs();
        let diag_scale = h[(hi - 2) * n + (hi - 2)].abs() + h[(hi - 1) * n + (hi - 1)].abs();

        if sub <= 1e-14 * diag_scale.max(1e-300) || iter_on_block >= max_iters {
            eigs.push(h[(hi - 1) * n + (hi - 1)]);
            hi -= 1;
            iter_on_block = 0;
            continue;
        }

        // Find active unreduced block [lo..hi].
        let mut lo = hi - 1;

        while lo > 0 {
            let s = h[lo * n + (lo - 1)].abs();
            let d = h[(lo - 1) * n + (lo - 1)].abs() + h[lo * n + lo].abs();

            if s <= 1e-14 * d.max(1e-300) {
                h[lo * n + (lo - 1)] = C64::ZERO;
                break;
            }

            lo -= 1;
        }

        // Wilkinson shift: eigenvalue of trailing 2×2 closest to h[hi-1, hi-1].
        let shift = if iter_on_block > 0 && iter_on_block.is_multiple_of(15) {
            // Exceptional shift to break periodic symmetry cycles.
            let mag = h[(hi - 1) * n + (hi - 2)].abs() + h[(hi - 2) * n + (hi - 2)].abs() + 1.0;
            C64::new(0.75 * mag, 0.4375 * mag)
        } else {
            let a = h[(hi - 2) * n + (hi - 2)];
            let b = h[(hi - 2) * n + (hi - 1)];
            let c = h[(hi - 1) * n + (hi - 2)];
            let d = h[(hi - 1) * n + (hi - 1)];
            let tr = a.add(d);
            let diff = a.sub(d);
            let disc = diff.mul(diff).add(b.mul(c).scale(4.0)).sqrt();
            let l1 = tr.add(disc).scale(0.5);
            let l2 = tr.sub(disc).scale(0.5);

            if l1.sub(d).abs() <= l2.sub(d).abs() {
                l1
            } else {
                l2
            }
        };

        // Shift H[lo..hi, lo..hi] -= shift * I.
        for i in lo..hi {
            h[i * n + i] = h[i * n + i].sub(shift);
        }

        // Givens QR factorization of upper Hessenberg block [lo..hi].
        for k in lo..(hi - 1) {
            let x = h[k * n + k];
            let y = h[(k + 1) * n + k];
            let r = (x.abs_sq() + y.abs_sq()).sqrt();

            if r == 0.0 {
                cs[k] = 1.0;
                sn[k] = C64::ZERO;
                continue;
            }

            // Unitary Givens G = [[c, s], [-conj(s), c]] with real c >= 0:
            // G * [x; y] = [r * e^{i theta}; 0] where c = |x|/r, s = (x/|x|) * conj(y)/r.
            let x_abs = x.abs();

            let (c, s) = if x_abs == 0.0 {
                (0.0, y.conj().scale(1.0 / r))
            } else {
                let phase = x.scale(1.0 / x_abs);
                (x_abs / r, phase.mul(y.conj()).scale(1.0 / r))
            };

            cs[k] = c;
            sn[k] = s;

            // Left multiply rows (k, k+1) on columns k..hi.
            for j in k..hi {
                let hk = h[k * n + j];
                let hk1 = h[(k + 1) * n + j];
                h[k * n + j] = hk.scale(c).add(s.mul(hk1));
                h[(k + 1) * n + j] = hk1.scale(c).sub(s.conj().mul(hk));
            }

            h[(k + 1) * n + k] = C64::ZERO;
        }

        // Right multiply by G_k^* on columns (k, k+1) for rows lo..=min(k+2, hi-1).
        for k in lo..(hi - 1) {
            let c = cs[k];
            let s = sn[k];
            let row_end = (k + 2).min(hi - 1);

            for i in lo..=row_end {
                let hk = h[i * n + k];
                let hk1 = h[i * n + (k + 1)];
                h[i * n + k] = hk.scale(c).add(hk1.mul(s.conj()));
                h[i * n + (k + 1)] = hk1.scale(c).sub(hk.mul(s));
            }
        }

        // Restore shift H[lo..hi, lo..hi] += shift * I.
        for i in lo..hi {
            h[i * n + i] = h[i * n + i].add(shift);
        }

        iter_on_block += 1;
    }

    eigs
}

/// Evaluate general complex barycentric rational function
/// $r(z) = \frac{\sum \alpha_j / (z - s_j)}{\sum \beta_j / (z - s_j)}$ and its
/// exact Schneider–Werner derivative $r'(z)$.
pub(super) fn eval_barycentric_c64(
    nodes: &[C64],
    num_w: &[C64],
    den_w: &[C64],
    z: C64,
) -> (C64, C64) {
    let m = nodes.len();

    if m == 0 {
        return (C64::ZERO, C64::ZERO);
    }

    // Check for exact match with a support node s_k.
    for k in 0..m {
        if z.sub(nodes[k]).abs() == 0.0 {
            if den_w[k].abs() == 0.0 {
                return (C64::new(f64::NAN, f64::NAN), C64::new(f64::NAN, f64::NAN));
            }

            let val = num_w[k].div(den_w[k]);
            let mut sum = C64::ZERO;

            for j in 0..m {
                if j != k {
                    let diff = nodes[k].sub(nodes[j]);
                    sum = sum.add(num_w[j].sub(val.mul(den_w[j])).div(diff));
                }
            }

            let deriv = sum.div(den_w[k]);
            return (val, deriv);
        }
    }

    let mut num = C64::ZERO;
    let mut den = C64::ZERO;

    for j in 0..m {
        let inv = C64::ONE.div(z.sub(nodes[j]));
        num = num.add(num_w[j].mul(inv));
        den = den.add(den_w[j].mul(inv));
    }

    let val = num.div(den);
    let mut dnum = C64::ZERO;

    for j in 0..m {
        let inv = C64::ONE.div(z.sub(nodes[j]));
        let inv2 = inv.mul(inv);
        dnum = dnum.sub(num_w[j].sub(val.mul(den_w[j])).mul(inv2));
    }

    let deriv = dnum.div(den);

    (val, deriv)
}

/// Extract all finite simple poles and exact L'Hôpital residues of the
/// barycentric rational function $r(z) = \frac{\sum \alpha_j / (z - s_j)}{\sum \beta_j / (z - s_j)}$.
pub(super) fn extract_poles_residues_c64(
    nodes: &[C64],
    num_w: &[C64],
    den_w: &[C64],
) -> Vec<PoleResidue> {
    // Filter out zero denominator weights.
    let mut active_s = Vec::with_capacity(nodes.len());
    let mut active_b = Vec::with_capacity(nodes.len());
    let max_b = den_w.iter().map(|b| b.abs()).fold(0.0_f64, f64::max);

    if max_b == 0.0 {
        return Vec::new();
    }

    for (&s, &b) in nodes.iter().zip(den_w.iter()) {
        if b.abs() > 1e-15 * max_b {
            active_s.push(s);
            active_b.push(b);
        }
    }

    let m = active_s.len();

    if m < 2 {
        return Vec::new();
    }

    // Check sum of weights; if near zero, use a Möbius shift z = z0 + 1 / tau so
    // poles at infinity move cleanly to tau = 0 and sum(b_hat) != 0.
    let sum_b = active_b.iter().copied().fold(C64::ZERO, C64::add);
    let sum_abs_b: f64 = active_b.iter().map(|b| b.abs()).sum();
    let use_mobius = sum_b.abs() <= 1e-7 * sum_abs_b;

    let mut raw_poles = Vec::with_capacity(m - 1);

    if !use_mobius {
        let eigs = solve_barycentric_zero_matrix(&active_s, &active_b, sum_b);
        raw_poles.extend(eigs);
    } else {
        // Choose shift z0 well away from all support nodes where D(z0) != 0.
        let mean_s = active_s
            .iter()
            .copied()
            .fold(C64::ZERO, C64::add)
            .scale(1.0 / (m as f64));
        let diam = active_s
            .iter()
            .map(|&s| s.sub(mean_s).abs())
            .fold(1.0_f64, f64::max);
        let z0 = mean_s.add(C64::new(1.73 * diam + 1.0, 1.37 * diam + 0.5));

        let mut s_hat = Vec::with_capacity(m);
        let mut b_hat = Vec::with_capacity(m);

        for (&s, &b) in active_s.iter().zip(active_b.iter()) {
            let sh = C64::ONE.div(s.sub(z0));
            s_hat.push(sh);
            b_hat.push(b.mul(sh));
        }

        let sum_bh = b_hat.iter().copied().fold(C64::ZERO, C64::add);
        let max_sh = s_hat.iter().map(|s| s.abs()).fold(0.0_f64, f64::max);

        if sum_bh.abs() > 1e-14 * max_sh * sum_abs_b {
            let taus = solve_barycentric_zero_matrix(&s_hat, &b_hat, sum_bh);

            for tau in taus {
                if tau.abs() > 1e-11 * max_sh {
                    raw_poles.push(z0.add(C64::ONE.div(tau)));
                }
            }
        }
    }

    // Polish each finite pole with up to 3 Newton steps on D(p) = 0, then compute
    // exact L'Hôpital residue Res(r, p) = N(p) / D'(p).
    let mut out = Vec::with_capacity(raw_poles.len());

    for mut p in raw_poles {
        if !p.is_finite() {
            continue;
        }

        for _ in 0..3 {
            let mut d_val = C64::ZERO;
            let mut d_prime = C64::ZERO;
            let mut hit_node = false;

            for (&s, &b) in nodes.iter().zip(den_w.iter()) {
                let diff = p.sub(s);

                if diff.abs() == 0.0 {
                    hit_node = true;
                    break;
                }

                let inv = C64::ONE.div(diff);
                d_val = d_val.add(b.mul(inv));
                d_prime = d_prime.sub(b.mul(inv).mul(inv));
            }

            if hit_node || d_prime.abs() == 0.0 {
                break;
            }

            let step = d_val.div(d_prime);

            if !step.is_finite() {
                break;
            }

            p = p.sub(step);

            if step.abs() <= 1e-14 * p.abs().max(1.0) {
                break;
            }
        }

        // Evaluate N(p) and D'(p) at polished pole p.
        let mut num = C64::ZERO;
        let mut d_prime = C64::ZERO;
        let mut hit_node = false;

        for j in 0..nodes.len() {
            let diff = p.sub(nodes[j]);

            if diff.abs() == 0.0 {
                hit_node = true;
                break;
            }

            let inv = C64::ONE.div(diff);
            num = num.add(num_w[j].mul(inv));
            d_prime = d_prime.sub(den_w[j].mul(inv).mul(inv));
        }

        if hit_node || d_prime.abs() == 0.0 {
            continue;
        }

        let res = num.div(d_prime);

        if res.is_finite() {
            out.push(PoleResidue {
                pole_re: p.re,
                pole_im: p.im,
                res_re: res.re,
                res_im: res.im,
            });
        }
    }

    out
}

/// Deflate the trivial zero eigenvalue of $M = \operatorname{diag}(s) - \tilde{\beta} s^\top$
/// (where $\sum \tilde{\beta}_j = 1$) via one Householder reflection mapping $\mathbf{1}$
/// to $\sqrt{m} e_1$, returning the exact $m - 1$ eigenvalues of the deflated $(m - 1) \times (m - 1)$
/// trailing block.
pub(crate) fn solve_barycentric_zero_matrix(s: &[C64], b: &[C64], sum_b: C64) -> Vec<C64> {
    let m = s.len();
    let k = m - 1;
    let mut mat = vec![C64::ZERO; m * m];

    for i in 0..m {
        let bt = b[i].div(sum_b);

        for j in 0..m {
            let mut val = bt.mul(s[j]).neg();

            if i == j {
                val = val.add(s[i]);
            }

            mat[i * m + j] = val;
        }
    }

    // Real Householder reflection H = I - tau * v * v^T mapping (1, ..., 1)^T -> -sqrt(m) e_0.
    let sqrt_m = (m as f64).sqrt();
    let mut v = vec![1.0_f64; m];
    v[0] = 1.0 + sqrt_m;
    let v_sq: f64 = v.iter().map(|&x| x * x).sum();
    let tau = 2.0 / v_sq;

    // Left multiply mat <- H * mat.
    for j in 0..m {
        let mut dot = C64::ZERO;

        for (i, &vi) in v.iter().enumerate() {
            dot = dot.add(mat[i * m + j].scale(vi));
        }

        let fac = dot.scale(tau);

        for (i, &vi) in v.iter().enumerate() {
            mat[i * m + j] = mat[i * m + j].sub(fac.scale(vi));
        }
    }

    // Right multiply mat <- mat * H.
    for i in 0..m {
        let mut dot = C64::ZERO;

        for (j, &vj) in v.iter().enumerate() {
            dot = dot.add(mat[i * m + j].scale(vj));
        }

        let fac = dot.scale(tau);

        for (j, &vj) in v.iter().enumerate() {
            mat[i * m + j] = mat[i * m + j].sub(fac.scale(vj));
        }
    }

    // Extract bottom-right (m - 1) × (m - 1) block.
    let mut sub = vec![C64::ZERO; k * k];

    for i in 0..k {
        for j in 0..k {
            sub[i * k + j] = mat[(i + 1) * m + (j + 1)];
        }
    }

    complex_eigenvalues(k, &sub)
}

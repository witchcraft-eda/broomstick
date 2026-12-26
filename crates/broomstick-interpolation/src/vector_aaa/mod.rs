//! Set-Valued / Vector AAA shared-pole rational approximation for multi-port
//! complex frequency responses $H(s) \in \mathbb{C}^{P \times Q}$, with strict
//! LHP stability projection and convex passivity verification / enforcement.
//!
//! Fits all $P \times Q$ entries of a multi-port network (such as Touchstone
//! `.sNp` scattering or admittance matrices) using **one shared denominator**
//! and common pole set via stacked block-Loewner SVD (Lietaert, Meerbergen,
//! Pérez & Vandereycken 2022), then extracts a causal [`MatrixPoleResidueModel`]
//! and certifies or enforces passivity ($\|S(j\omega)\|_2 \le 1$ or
//! $\tfrac{1}{2}(Y(j\omega) + Y(j\omega)^*) \succeq 0$) via weighted convex
//! half-space projections.
//!
//! Pure `#![no_std]` (`alloc`-backed) with `#![forbid(unsafe_code)]`.

use alloc::vec;
use alloc::vec::Vec;

use broomstick_complex::Complex64;
#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use broomstick_core::{Arithmetic as _, Elementary as _, Float as _};

use super::rational::{C64, solve_barycentric_zero_matrix};

mod approximant;
mod passivity;
#[cfg(test)]
mod tests;

pub use approximant::VectorAaaApproximant;
pub use passivity::MatrixPoleResidueModel;

#[inline]
pub(super) fn to_c64(c: Complex64) -> C64 {
    C64::new(c.re, c.im)
}

#[inline]
pub(super) fn from_c64(c: C64) -> Complex64 {
    Complex64::new(c.re, c.im)
}

/// Physical network representation governing the passivity criterion.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum PassivityMode {
    /// Scattering (S-parameter) matrix: passive iff $\sigma_{\max}(S(j\omega)) \le 1$
    /// (equivalently $I - S(j\omega)^* S(j\omega) \succeq 0$).
    Scattering,
    /// Admittance or impedance (Y/Z-parameter) matrix: passive (positive-real) iff
    /// $\lambda_{\min}\bigl(\tfrac{1}{2}(H(j\omega) + H(j\omega)^*)\bigr) \ge 0$.
    Admittance,
}

/// Result of a frequency-sweep passivity verification on [`MatrixPoleResidueModel`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PassivityReport {
    /// Whether the network is passive at every checked frequency (`worst_margin >= 0.0`).
    pub is_passive: bool,
    /// Angular frequency $\omega$ where the passivity margin is smallest.
    pub worst_omega: f64,
    /// Smallest passivity margin across all checked frequencies:
    /// $1 - \sigma_{\max}(S(j\omega))$ for [`PassivityMode::Scattering`], or
    /// $\lambda_{\min}(\tfrac{1}{2}(H(j\omega) + H(j\omega)^*))$ for [`PassivityMode::Admittance`].
    pub worst_margin: f64,
}

/// Extract shared finite poles of scalar barycentric denominator
/// $D(z) = \sum_{j=1}^m w_j / (z - s_j)$ via Möbius-safeguarded rank-1 Schur
/// eigenproblem + Newton polishing.
pub(super) fn extract_shared_poles_c64(nodes: &[C64], den_w: &[C64]) -> Vec<C64> {
    let max_b = den_w.iter().map(|b| b.abs()).fold(0.0_f64, f64::max);

    if max_b == 0.0 {
        return Vec::new();
    }

    let mut active_s = Vec::with_capacity(nodes.len());
    let mut active_b = Vec::with_capacity(nodes.len());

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

    let sum_b = active_b.iter().copied().fold(C64::ZERO, C64::add);
    let sum_abs_b: f64 = active_b.iter().map(|b| b.abs()).sum();
    let use_mobius = sum_b.abs() <= 1e-7 * sum_abs_b;

    let mut raw_poles = Vec::with_capacity(m - 1);

    if !use_mobius {
        raw_poles.extend(solve_barycentric_zero_matrix(&active_s, &active_b, sum_b));
    } else {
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

    let mut polished = Vec::with_capacity(raw_poles.len());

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

        if p.is_finite() {
            polished.push(p);
        }
    }

    polished
}

/// Complex Householder QR factorization of `m × n` (`m >= n`) matrix `a_in`,
/// returning `(r_upper, solution)` for `nrhs` right-hand-side columns stored
/// in row-major `rhs_in` (`m × nrhs`, or empty when only `R` is needed).
pub(super) fn qr_factor_and_solve_multi(
    m: usize,
    n: usize,
    a_in: &[C64],
    nrhs: usize,
    rhs_in: &[C64],
) -> Option<(Vec<C64>, Vec<C64>)> {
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

            let fac = dot.scale(tau);
            a[k * n + j] = a[k * n + j].sub(v0.mul(fac));

            for i in (k + 1)..m {
                let vi = a[i * n + k];
                a[i * n + j] = a[i * n + j].sub(vi.mul(fac));
            }
        }

        for rcol in 0..nrhs {
            let mut rdot = v0.conj().mul(rhs[k * nrhs + rcol]);

            for i in (k + 1)..m {
                rdot = rdot.add(a[i * n + k].conj().mul(rhs[i * nrhs + rcol]));
            }

            let rfac = rdot.scale(tau);
            rhs[k * nrhs + rcol] = rhs[k * nrhs + rcol].sub(v0.mul(rfac));

            for i in (k + 1)..m {
                let vi = a[i * n + k];
                rhs[i * nrhs + rcol] = rhs[i * nrhs + rcol].sub(vi.mul(rfac));
            }
        }

        for i in (k + 1)..m {
            a[i * n + k] = C64::ZERO;
        }
    }

    let mut r_mat = vec![C64::ZERO; n * n];

    for i in 0..n {
        for j in i..n {
            r_mat[i * n + j] = a[i * n + j];
        }
    }

    if nrhs == 0 {
        return Some((r_mat, Vec::new()));
    }

    let mut sol = vec![C64::ZERO; n * nrhs];

    for rcol in 0..nrhs {
        for k in (0..n).rev() {
            let diag = r_mat[k * n + k];

            if diag.abs() <= 1e-14 {
                return None;
            }

            let mut s = rhs[k * nrhs + rcol];

            for j in (k + 1)..n {
                s = s.sub(r_mat[k * n + j].mul(sol[j * nrhs + rcol]));
            }

            let val = s.div(diag);

            if !val.is_finite() {
                return None;
            }

            sol[k * nrhs + rcol] = val;
        }
    }

    Some((r_mat, sol))
}

/// Complex Hermitian Jacobi eigendecomposition of an `n × n` Hermitian matrix `a_in`,
/// returning `(eigenvalues, eigenvectors)` where eigenvector `col` is stored in
/// column `col` of row-major `vecs` (`vecs[row * n + col]`).
pub(super) fn hermitian_eig_jacobi(n: usize, a_in: &[C64]) -> (Vec<f64>, Vec<C64>) {
    if n == 0 {
        return (Vec::new(), Vec::new());
    }

    if n == 1 {
        return (vec![a_in[0].re], vec![C64::ONE]);
    }

    let mut a = a_in.to_vec();
    let mut v = vec![C64::ZERO; n * n];

    for i in 0..n {
        v[i * n + i] = C64::ONE;
    }

    // Symmetrize strictly to Hermitian form.
    for i in 0..n {
        a[i * n + i] = C64::from_re(a[i * n + i].re);

        for j in (i + 1)..n {
            let avg = a[i * n + j].add(a[j * n + i].conj()).scale(0.5);
            a[i * n + j] = avg;
            a[j * n + i] = avg.conj();
        }
    }

    for _sweep in 0..50 {
        let mut max_off = 0.0_f64;

        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                let mag = apq.abs();

                if mag > max_off {
                    max_off = mag;
                }

                let app = a[p * n + p].re;
                let aqq = a[q * n + q].re;
                let scale = app.abs() + aqq.abs();

                if mag <= 1e-15 * scale.max(1e-300) {
                    continue;
                }

                // Unitary similarity A' = U^* A U with U = [[c, s * ph], [-s * conj(ph), c]]
                // where ph = apq / |apq| makes (U^* A U)_{pq} = 0.
                let ph = apq.scale(1.0 / mag);
                let tau = (aqq - app) / (2.0 * mag);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                let s_ph = ph.scale(s);
                let s_ph_conj = ph.conj().scale(s);

                // Update diagonal elements explicitly.
                a[p * n + p] = C64::from_re(app - t * mag);
                a[q * n + q] = C64::from_re(aqq + t * mag);
                a[p * n + q] = C64::ZERO;
                a[q * n + p] = C64::ZERO;

                // Update remaining off-diagonal rows/columns r != p, q.
                for r in 0..n {
                    if r == p || r == q {
                        continue;
                    }

                    let arp = a[r * n + p];
                    let arq = a[r * n + q];
                    let new_rp = arp.scale(c).sub(arq.mul(s_ph_conj));
                    let new_rq = arp.mul(s_ph).add(arq.scale(c));

                    a[r * n + p] = new_rp;
                    a[p * n + r] = new_rp.conj();
                    a[r * n + q] = new_rq;
                    a[q * n + r] = new_rq.conj();
                }

                // Accumulate eigenvectors V <- V * U.
                for r in 0..n {
                    let vrp = v[r * n + p];
                    let vrq = v[r * n + q];
                    v[r * n + p] = vrp.scale(c).sub(vrq.mul(s_ph_conj));
                    v[r * n + q] = vrp.mul(s_ph).add(vrq.scale(c));
                }
            }
        }

        if max_off <= 1e-15 {
            break;
        }
    }

    let vals = (0..n).map(|i| a[i * n + i].re).collect();

    (vals, v)
}
